"""
功能：VA AU 中频链路位宽 × 流数联合仿真测试（nbittrans_nport）
依据：GUI 用例「中频链路位宽变化+流数变化联合仿真」（与 test_all TC-08 一致）
主体：A=中频链路位宽 nbit_trans(16,14,12,10,8,6,5,4)，B=流数 n_port(1,2,4,6,8)，40 点；
      其余为 BASELINE 当前参数
实现：
  1. 复用 test_all.py 的链路执行与指标计算（_run_scan_combs / run_one_combo）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
用法：
  py -3 GUI/simu_case/nbittrans_nport.py      # 运行用例并生成报告、图与 PDF
作者：戴征坚
版本号：V1.0
修改日期：2026/11/07
"""

# region 导入库
import argparse
import copy
import json
import re
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if getattr(sys, "frozen", False):  # 打包后：脚本在 _MEIPASS/simu_case，项目根为 _MEIPASS
    ROOT = Path(getattr(sys, "_MEIPASS"))
else:  # 源码运行：脚本在 GUI/simu_case，项目根在上三级目录
    ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 本目录（simu_case），保证可导入 test_all
sys.path.insert(0, str(ROOT / "simu"))
sys.path.insert(0, str(ROOT / "lib" / "dLib"))

import test_all as ta
# endregion

# region 全局参数
CASE_NAME = "中频链路位宽变化+流数变化联合仿真"  # str，GUI 中文选项名（报告目录名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
NBIT_A = [16, 14, 12, 10, 8, 6, 5, 4]  # A=中频链路位宽默认遍历值
NPORT_B = [1, 2, 4, 6, 8]  # B=流数默认遍历值
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
# n_port 扫描方向池：(theta, phi) 度，取自 direction_detect.py 的 DIR_POOLS[64]
# 每行注释：流 SNR(dB)、功率 20·log10(|diag(C)|)(dB)、流间干扰矩阵行 20·log10(|c_norm|)(dB)
DIR_POOL = [  # 取自 direction_detect.py DIR_POOLS[32]（4×8×3=32 阵元的 8 流准正交方向池）
    (29.9, 87.9),  # 流1 SNR 57.5 dB, 功率 15.2 dB, 干扰[流1~8](dB): 0.0/-63.2/-65.3/-80.7/-83.6/-80.5/-82.3/-60.0
    (-56, -25.8),  # 流2 SNR 55.6 dB, 功率 20.4 dB, 干扰[流1~8](dB): -72.8/0.0/-69.6/-79.9/-73.3/-78.8/-82.0/-56.0
    (25.2, -124.7),  # 流3 SNR 62.0 dB, 功率 20.7 dB, 干扰[流1~8](dB): -75.5/-70.2/0.0/-99.7/-91.4/-74.6/-97.5/-63.2
    (46.2, -45),  # 流4 SNR 62.8 dB, 功率 14.5 dB, 干扰[流1~8](dB): -79.5/-69.2/-88.4/0.0/-87.7/-70.5/-65.9/-74.1
    (44.8, -134),  # 流5 SNR 56.3 dB, 功率 14.7 dB, 干扰[流1~8](dB): -82.8/-62.9/-80.4/-88.0/0.0/-81.7/-72.4/-57.6
    (55.7, 24),  # 流6 SNR 69.9 dB, 功率 21.0 dB, 干扰[流1~8](dB): -91.3/-80.0/-75.2/-82.5/-93.3/0.0/-93.2/-72.5
    (34.6, -62.8),  # 流7 SNR 62.6 dB, 功率 14.8 dB, 干扰[流1~8](dB): -81.7/-71.8/-86.7/-66.4/-72.6/-81.8/0.0/-67.5
    (24, -178.8),  # 流8 SNR 62.9 dB, 功率 24.6 dB, 干扰[流1~8](dB): -77.8/-64.2/-70.9/-93.1/-76.2/-79.5/-85.9/0.0
]
_MARKERS = ["*", ".", "^", "v", "s", "x", "o", "D"]  # list[str]，各流数曲线节点标记
# endregion


def _demote_headings(text: str):
    """只保留 "N. " 一级章节与 "N.M " 二级章节进大纲，其余标题改成加粗大字。

    Args:
        text (str): 原始 Markdown 文本。

    Returns:
        text_out (str): 处理后的 Markdown 文本。

    Author: 戴征坚
    """
    keep = re.compile(r"^(?:\d\.\s|\d\.\d\s)")
    out = []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m and not keep.match(m.group(2)):
            size = {1: 1.5, 2: 1.3}.get(len(m.group(1)), 1.2)
            out.append(f'<div style="font-size:{size:g}em;font-weight:bold;">{m.group(2)}</div>')
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _make_case():
    """构造 GUI「中频链路位宽变化+流数变化联合仿真」用例（与 test_all TC-08 一致）。

    Returns:
        case (dict): 用例注册表条目，供 ta.run_case 执行。

    Author: 戴征坚
    """
    return dict(
        id="TC-08", name="中频链路位宽变化+流数变化联合仿真", dir="08_nbittrans_nport", batch=1,
        desc="中频链路位宽与流数对 UE EVM/SNR 的影响",
        a=("TRANS", "nbit_trans", "nbit_trans"), a_values=NBIT_A,
        b=("MIMO", "n_port", "n_port"), b_values=NPORT_B, n_rand=1, fixed={},
        sec12_title="默认参数的测试效果",
        sec12_items=[
            "1. 默认参数 AAU 链路无失真。即：数字位宽足够，CFR、DPD 旁路，硬件链路理想，AC 残差为 0",
            "2. 无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            "3. nbit_trans遍历：[16,14,12,10,8,6,5,4]，nport遍历：[1,2,4,6,8]",
        ],
    )


def _plot_grid(fig_dir: Path, a_values: list, b_values: list, recs: list):
    """按流数分系列绘制随中频位宽变化的趋势图（3 幅）+ 空间功率热图。

    Args:
        fig_dir (Path): 图片目录。
        a_values (list): A 取值（中频位宽）。
        b_values (list): B 取值（流数）。
        recs (list): 指标记录二维列表 [iA][iB]。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    specs = [
        ("evm.png", "通道平均EVM", lambda r: r["evm_avg"], "EVM×100 (%)"),
        ("ue_evm.png", "UE平均EVM", lambda r: r["ue_evm_avg"], "EVM×100 (%)"),
        ("gain.png", "UE平均OTA收益", lambda r: r["ue_snr_avg"] - r["snr_avg"], "SNR 收益 (dB)"),
    ]
    figs = []
    for fname, name, getter, ylabel in specs:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for iB, b_val in enumerate(b_values):
            ys = [getter(recs[iA][iB]) for iA in range(len(a_values))]
            ax.plot(a_values, ys, "-", marker=_MARKERS[iB], label=f"流数={b_val}")
        ax.set_xlabel("中频链路位宽 (bit)"), ax.set_ylabel(ylabel)
        ax.invert_xaxis()  # 位宽由大到小排列，横轴按 16→4 展示
        ax.grid(True), ax.legend(fontsize=7, ncol=2)
        ax.set_title(f"{name} 随中频链路位宽的变化")
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)
        figs.append((fname, f"{name} 随中频链路位宽的变化（按流数）"))
    return figs


def _hw_setting_table(md, trans: dict, exclude=None):
    """传导硬件设置两列表（可排除 A 遍历参数键）。

    Args:
        md (TextIO): 报告文件句柄。
        trans (dict): 叠加用例固定项后的 TRANS 配置。
        exclude (set | None): 排除的 TRANS 键集合（A 遍历参数）。

    Author: 戴征坚
    """
    exclude = exclude or set()
    pairs = [
        ("CFR 门限 (dBFS)", "cfr_gate"),
        ("PA 失真 SNR (dB)", "dis_snr"),
        ("链路白噪声 SNR (dB)", "nois_snr"),
        ("中频链路位宽 (bit)", "nbit_trans"),
        ("trans 定标/功率（中频功率定标, dBFS）", "pwr_trans"),
        ("通道相同平坦度", "flat_same"),
        ("通道差异平坦度", "flat_diff"),
    ]
    pairs = [(cn, k) for cn, k in pairs if k not in exclude]
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else None
        rows.append([left[0], ta._fmt_cfg_val(trans[left[1]])] +
                    ([right[0], ta._fmt_cfg_val(trans[right[1]])] if right else ["", ""]))
    ta._two_col_table(md, "传导硬件设置", ["参数", "值", "参数", "值"], rows)


def _array_setting_table(md, cfg: dict):
    """阵列参数固定两列表：当前固定阵列与 BF 方位（不含遍历参数 nbit_trans/n_port）。

    Args:
        md (TextIO): 报告文件句柄。
        cfg (dict): 叠加用例固定项后的 BASELINE 配置。

    Author: 戴征坚
    """
    mimo = cfg["MIMO"]
    pairs = [
        ("阵子行数", mimo["n_row"]),
        ("PA 驱动行阵子数", mimo["n_sub_row"]),
        ("阵子列数", mimo["n_col"]),
        ("极化数", mimo["n_polar"]),
        ("列间距 (波长)", mimo["dx_wave"]),
        ("行间距 (波长)", mimo["dy_wave"]),
        ("BF 矩阵破零", mimo["zf_flag"]),
        ("破零算法正则化 SNR (dB)", mimo["snr_pinv"]),
    ]
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else ("", "")
        rows.append([left[0], ta._fmt_cfg_val(left[1]), right[0], ta._fmt_cfg_val(right[1])])
    ta._two_col_table(md, "阵列参数固定", ["参数", "值", "参数", "值"], rows)


def _dir_pool_table(md):
    """附录流方向池：方向池方位说明 + n_port 方向池表。

    Args:
        md (TextIO): 报告文件句柄。

    Author: 戴征坚
    """
    ta._out(f"\n方向池方位（破零 pinv {SNR_PINV:.0f}dB 时各流流间干扰均 > 50dB）：", md)
    ta._two_col_table(md, "n_port 方向池", ["索引", "theta(度)", "phi(度)"],
                      [[i, f"{d[0]:g}", f"{d[1]:g}"] for i, d in enumerate(DIR_POOL)])


def _write_detail(md, heading: str, b_values: list, recs_1d: list):
    """写单个外循环（中频位宽=*）的各流数平均指标明细（附录 4.3 起）。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 外循环标题（4.3 中频链路位宽=*）。
        b_values (list): B 取值（流数）。
        recs_1d (list): 沿 B 方向的指标记录一维列表 [iB]。

    Author: 戴征坚
    """
    ta._out(f"\n### {heading}", md)
    rows = [[b_val, f"{rec['snr_avg']:.2f}", f"{rec['evm_avg']:.2f}",
             f"{rec['ue_snr_avg']:.2f}", f"{rec['ue_evm_avg']:.2f}"]
            for b_val, rec in zip(b_values, recs_1d)]
    ta._table(md, "各流数通道/UE 平均指标（SNR：dB，EVM：%）",
              ["流数", "通道平均SNR", "通道平均EVM", "UE平均SNR", "UE平均EVM"],
              rows)


def _write_report(case, recs, trans):
    """写 nbittrans_nport 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        recs (list): 指标记录二维列表 [iA][iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    case_dir = REPORT_ROOT
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    a_label = case["a"][3] if len(case["a"]) == 4 else case["a"][2]
    b_label = case["b"][3] if len(case["b"]) == 4 else case["b"][2]
    a_values, b_values = case["a_values"], case["b_values"]
    a_cn = ta._AB_CN.get(a_label, a_label)
    b_cn = ta._AB_CN.get(b_label, b_label)
    a_h = "中频链路位宽"  # 表头不带单位（单位统一写在表格说明里）
    b_h = "流数"

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/07", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 主要仿真AAU中频链路定点位宽对 UE的EVM 的影响，并增加流数变化维度", md)
    ta._out("2. A/B两个参数循环仿真用例，A参数为nbit_trans，B参数为nport", md)
    ta._out('3. <span style="color:#1e88e5;font-family:SimHei;">'
            '预期测试结果：中频链路位宽量化接近于白噪声，能够获得较大的OTA收益，'
            '但是与理论收益存在差异，尤其对于位宽 < 8bit的情况。</span>', md)
    ta._out("\n### 遍历参数", md)
    ta._out(f"\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    total = len(a_values) * len(b_values) * case["n_rand"]
    ta._out("\n| 角色 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in a_values)} |", md)
    ta._out(f"| B（内循环） | {b_cn} | {', '.join(str(v) for v in b_values)} |", md)
    ta._out(f"| 循环次数 | - | {total} 点 |", md)
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans, exclude={"nbit_trans"})
    mimo = cfg_show["MIMO"]
    ta._out(f"\n2. **阵列参数固定，当前为**（{mimo['n_row']}×{mimo['n_col']}×{mimo['n_sub_row']}，"
            f"{mimo['n_row'] * mimo['n_col'] * mimo['n_sub_row']} 阵元/"
            f"{mimo['n_row'] * mimo['n_col'] * mimo['n_polar']} 通道；BF 俯仰/方位角由"
            f"流方向池给出，见附录：流方向池）：", md)
    _array_setting_table(md, cfg_show)
    ta._out("\n3. **无流间干扰**（基带 SNR 和流间干扰 SNR > 50dB）", md)
    ta._out("\n4. 其他用户设置的具体参数，见附录：用户设置详细数据。", md)

    # 2 仿真结果：汇总表 + 图（两幅一行）
    ta._out("\n## 2. 仿真结果", md)
    max_port = max(b_values)
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = [a_h, b_h, "通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            evm_rows.append([a_val, b_val, f"{rec['evm_avg']:.2f}"] + [
                f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)])
    ta._table(md, "通道平均EVM和UE解调EVM（EVM：%，中频位宽：bit）", evm_headers, evm_rows)

    snr_headers = [a_h, b_h, "通道平均SNR", "理论收益"] \
        + [f"UE{i} OTA收益" for i in range(max_port)]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            snr_rows.append([a_val, b_val, f"{rec['snr_avg']:.2f}",
                             f"{10 * np.log10(rec['n_ant'] / rec['n_port']):.2f}"] + [
                f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)])
    ta._table(md, "OTA的SNR收益值（SNR/收益：dB，中频位宽：bit）", snr_headers, snr_rows)

    figs = _plot_grid(fig_dir, a_values, b_values, recs)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：按 QAM EVM 门限统计满足的最小中频位宽
    qams = [("64QAM", 8.0), ("256QAM", 3.5), ("1024QAM", 2.5)]
    idx_asc = sorted(range(len(a_values)), key=lambda k: a_values[k])  # 位宽由小到大

    def _min_bit(metric, iB, th):
        for k in idx_asc:
            if metric(recs[k][iB]) <= th:
                return a_values[k]
        return None

    metric_ch = lambda r: r["evm_avg"]
    metric_ue = lambda r: float(np.max(r["ue_evm"][:r["n_port"]]))
    np_order = "/".join(str(v) for v in b_values)

    def _bits_seq(metric, th):
        vals = []
        for iB in range(len(b_values)):
            v = _min_bit(metric, iB, th)
            vals.append(f"{v}" if v is not None else "—")
        return "/".join(vals)

    data_items = ["1. EVM 门限：64QAM ≤ 8%、256QAM ≤ 3.5%、1024QAM ≤ 2.5%。",
                  f"2. 按通道平均EVM，满足门限的最小中频位宽（n_port={np_order}）："]
    for idx, (name, th) in enumerate(qams, 1):
        data_items.append(f"（{idx}）{name}(≤{th:g}%)：{_bits_seq(metric_ch, th)} bit")
    data_items.append(f"3. 按 UE EVM（所有 UE 均满足），满足门限的最小中频位宽（n_port={np_order}）：")
    for idx, (name, th) in enumerate(qams, 1):
        data_items.append(f"（{idx}）{name}(≤{th:g}%)：{_bits_seq(metric_ue, th)} bit")
    data_items.append("4. 说明：中频位宽量化噪声近似白噪声，位宽足够时 OTA 收益接近理论；"
                      "位宽 < 8bit 时量化噪声显著抬升 UE EVM、OTA 收益明显下降。")
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0][0], trans, cfg_show, data_items)

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 流方向池 / 4.3 各组合明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    ta._fixed_param_table(md, cfg_show, ta._excluded_keys(case["a"], case["b"]))
    ta._out("\n### 4.2 流方向池", md)
    _dir_pool_table(md)
    for iA, a_val in enumerate(a_values):
        _write_detail(md, f"4.{3 + iA} 中频链路位宽={a_val}bit", b_values,
                      [recs[iA][iB] for iB in range(len(b_values))])
    md.close()
    ta.finalize_report(report_path, case)
    report_path.write_text(_demote_headings(report_path.read_text(encoding="utf-8")), encoding="utf-8")
    outs = ta.emit_reports(report_path, case_dir, REPORT_NAME, not NO_PDF, WANT_HTML, WANT_MD,
                           _write_pdf, _write_html)
    report_path.unlink()  # 删除中间 md
    if not WANT_MD:  # 保留 md 时需保留 figs 图片目录
        shutil.rmtree(fig_dir, ignore_errors=True)
    if outs:
        print(f"[{case['id']}] 报告完成：{case_dir / outs[0]}（{'/'.join(outs)}）", flush=True)
    else:
        print(f"[{case['id']}] 未生成报告（未勾选任何输出格式）", flush=True)


def _write_html(report_path: Path, html_path: Path):
    """把 report.md 转成单文件网页 HTML（SimHei 中文字体，图片以 base64 内嵌）。

    Args:
        report_path (Path): report.md 路径。
        html_path (Path): 输出的 HTML 路径。

    Author: 戴征坚
    """
    import base64
    import markdown
    import re

    md_text = report_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    for m in re.finditer(r'src="(figs/[^"]+)"', html_body):
        img = report_path.parent / m.group(1)
        if img.exists():
            b64 = base64.b64encode(img.read_bytes()).decode("ascii")
            html_body = html_body.replace(
                m.group(0), f'src="data:image/{img.suffix[1:]};base64,{b64}"')
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{REPORT_NAME}</title><style>
body {{ font-family: SimHei, sans-serif; font-size: 10.5pt; line-height: 1.5; margin: 24px; }}
p {{ text-indent: 2em; }}
h1, h2, h3, h4, h5, h6 {{ font-family: SimHei; font-weight: bold; }}
h2 {{ font-size: 15.5pt; font-style: italic; }}
h3 {{ font-size: 13.5pt; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 4px 0; }}
th, td {{ border: 1px solid #999; padding: 3px 6px; font-size: 8.5pt; }}
th {{ background-color: #eee; }}
img {{ max-width: 100%; }}
</style></head><body>{html_body}</body></html>"""
    html_path.write_text(html, encoding="utf-8")
    print(f"[HTML] 网页完成：{html_path}", flush=True)


def _write_pdf(report_path: Path, pdf_path: Path):
    """把 report.md 转成 PDF（xhtml2pdf，SimHei 中文字体）。

    Args:
        report_path (Path): report.md 路径。
        pdf_path (Path): 输出的 PDF 路径。

    Author: 戴征坚
    """
    import markdown
    from xhtml2pdf import pisa
    from xhtml2pdf.config.resources import PERMISSIVE_POLICY

    md_text = report_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    fig_abs = (report_path.parent / "figs").as_posix()  # 图片绝对路径，供 xhtml2pdf 读取
    html_body = html_body.replace('src="figs/', f'src="{fig_abs}/')
    italic = ta.italic_font_path()
    face_css = ""
    head_family = "SimHei"
    if italic is not None:
        face_css = f"@font-face {{ font-family: SimHeiI; src: url('{italic.as_posix()}'); }}\n"
        head_family = "SimHeiI"
    html = f"""<html><head><meta charset="utf-8"><style>
{face_css}@font-face {{ font-family: SimHei; src: url('{FONT_TTF.as_posix()}'); }}
body {{ font-family: SimHei; font-size: 10.5pt; line-height: 1.4; -pdf-word-wrap: CJK; }}
p {{ text-indent: 2em; }}
h1, h2, h3, h4, h5, h6 {{ font-family: SimHei; font-weight: bold; }}
h2 {{ font-family: {head_family}; font-size: 15.5pt; font-style: italic; }}
h3 {{ font-family: {head_family}; font-size: 13.5pt; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 4px 0; }}
th, td {{ border: 1px solid #999; padding: 3px 6px; font-size: 8.5pt; }}
th {{ background-color: #eee; }}
img {{ max-width: 100%; }}
</style></head><body>{html_body}</body></html>"""
    with open(pdf_path, "wb") as f:
        pisa.CreatePDF(html, dest=f, encoding="utf-8", path=str(report_path.parent),
                       resource_policy=PERMISSIVE_POLICY)
    print(f"[PDF] 报告完成：{pdf_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="VA AU 中频链路位宽 × 流数联合仿真测试")
    parser.add_argument("--summary", action="store_true",
                        help="（已废弃）仅从既有 report.md 重建 summary.md，不再生成 summary")
    parser.add_argument("--outdir", type=str, default=None,
                        help="报告输出目录（默认 测试报告，直接输出到该目录）")
    parser.add_argument("--name", type=str, default=None,
                        help="报告文件名（不含扩展名，默认用用例中文名）")
    parser.add_argument("--html", action="store_true",
                        help="同时生成单文件网页 HTML（默认仅生成 PDF）")
    parser.add_argument("--md", action="store_true",
                        help="同时生成 .md 测试报告")
    parser.add_argument("--no-pdf", action="store_true",
                        help="不生成 PDF（如仅需网页）")
    parser.add_argument("--config", type=str, default=None,
                        help="参数覆盖 JSON（GUI 参数设置页导出，仅覆盖有改动的项）")
    parser.add_argument("--ab", type=str, default=None,
                        help="参数A覆盖：键=值1,值2,...（来自 GUI 参数A，仅数值类）")
    parser.add_argument("--ab-b", type=str, default=None,
                        help="参数B覆盖：键=值1,值2,...（来自 GUI 参数B，仅数值类）")
    args = parser.parse_args()

    if args.summary:
        print("--summary 已废弃：本用例不再生成 summary.md，直接运行即可", flush=True)
        sys.exit(0)
    if args.outdir:
        global REPORT_ROOT
        REPORT_ROOT = Path(args.outdir)
    if args.name:
        global REPORT_NAME
        REPORT_NAME = args.name
    global WANT_HTML, WANT_MD, NO_PDF
    WANT_HTML = args.html
    WANT_MD = args.md
    NO_PDF = args.no_pdf
    if args.config:
        with open(args.config, encoding="utf-8-sig") as _f:
            _over = json.load(_f)
        for _cat, _d in _over.items():
            ta.BASELINE[_cat].update(_d)

    ta.REPORT_ROOT = REPORT_ROOT
    ta.DIR_POOL = DIR_POOL  # 使用本文件自带的方向池（不依赖 test_all 的池）
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    case = _make_case()
    if args.ab:
        ta._apply_ab_override(case, "a", args.ab)
    if args.ab_b:
        ta._apply_ab_override(case, "b", args.ab_b)

    t_all = time.time()
    recs, trans = ta._run_scan_combs(case, 6)
    _write_report(case, recs, trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
