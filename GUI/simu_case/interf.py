"""
功能：VA AU 流间干扰影响仿真测试（interf）
依据：GUI 用例「流间干扰影响的仿真」（与 test_all TC-11 一致）
主体：A=破零算法正则化 SNR snr_pinv(35,15,0，BF 矩阵破零 True) + 单独点 (15, MRT False)，
      共 4 点单循环（无 AB 双循环）；
      阵列固定 4×8×3（n_row=4, n_sub_row=3, n_col=8，96 阵元/32 通道），流数固定 3，
      BF 方位固定 theta=[10,20,-15]、phi=[-45,35,-25]
实现：
  1. 复用 test_all.py 的链路执行与指标计算（run_one_combo / _apply_param / _apply_fixed）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
      （无 summary、无 channels.csv、无 details/ 子目录）
用法：
  py -3 GUI/simu_case/interf.py             # 运行用例并生成报告、图与 PDF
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
CASE_NAME = "流间干扰影响的仿真"  # str，GUI 中文选项名（报告目录名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
# A/B 遍历取值（与 GUI TC-11 默认一致）：A=破零正则化 SNR，B=BF 矩阵破零（ZF/MRT）
SNR_PINV_A = [35, 15, 0]  # list[float|int]，破零正则化 SNR 取值 (dB)
ZF_FLAG_B = [True, False]  # list[bool]，BF 矩阵破零标志取值
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
N_PORT = 3  # int，固定流数
N_ROW, N_SUB_ROW, N_COL = 4, 3, 8  # int，阵列固定参数（96 阵元/32 通道）
THETA = [10, 20, -15]  # list[float]，固定 BF 俯仰角（度）
PHI = [-45, 35, -25]  # list[float]，固定 BF 方位角（度）
_MARKERS = ["*", ".", "^", "v", "s", "x", "o", "D"]  # list[str]，各流曲线节点标记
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
    """构造 GUI「流间干扰影响的仿真」用例（与 test_all TC-11 一致，A/B 笛卡尔积）。

    Returns:
        case (dict): 用例注册表条目（a/b 为 snr_pinv × zf_flag）。

    Author: 戴征坚
    """
    return dict(
        id="TC-11", name="流间干扰影响的仿真", dir="11_interference", batch=5,
        desc="破零正则化强度与 ZF/MRT 选择对流间干扰和 UE EVM 的影响",
        a=("MIMO", "snr_pinv", "snr_pinv"), a_values=SNR_PINV_A,
        b=("MIMO", "zf_flag", "zf_flag"), b_values=ZF_FLAG_B, n_rand=1,
        fixed={"MIMO": {"n_port": N_PORT, "n_row": N_ROW, "n_sub_row": N_SUB_ROW,
                        "n_col": N_COL, "theta": THETA, "phi": PHI}},
        sec12_title="默认参数说明",
        sec12_items=[
            "1. 默认参数 AAU 链路无失真，通道 EVM 约 0.8%（SNR > 41dB）。"
            "即：数字位宽足够，CFR、DPD 旁路，硬件链路理想，AC 残差为 0",
            "2. 破零正则化的参数：SNR(dB)为[35, 15, 0, 不破零]",
        ],
    )


def _comb_points(case):
    """报告 4 个组合点：A 各正则化强度（破零）+ 1 个 MRT（不破零）。"""
    return [(v, True) for v in case["a_values"]] + [(0, False)]


def _comb_labels(case):
    """4 个组合点的首列/横轴标签：正则化参数值 + 'False(MRT)'。"""
    return [f"{v:g}" for v in case["a_values"]] + ["False(MRT)"]


def _run_combs(case, jobs):
    """运行 A/B 双循环（snr_pinv × zf_flag 笛卡尔积）。

    Args:
        case (dict): 用例注册表条目。
        jobs (int): 并行进程数。

    Returns:
        recs (list[dict]): 指标记录一维列表（每组合点一个，A 外层 × B 内层）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    recs = []
    for i, (a_val, b_val) in enumerate(_comb_points(case)):
        cfg = copy.deepcopy(ta.BASELINE)
        ta._apply_fixed(cfg, case["fixed"])
        ta._apply_param(cfg, case["a"], a_val)
        ta._apply_param(cfg, case["b"], b_val)
        np.random.seed((ta.run_seed() + 1000 * i) % 2**32)
        rec = ta.run_one_combo(cfg, pool)
        recs.append(rec)
        print(f"[{case['id']}] snr_pinv={a_val}_zf={b_val} 完成，"
              f"UE 平均 EVM {rec['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s", flush=True)
    if pool is not None:
        pool.shutdown()

    trans = copy.deepcopy(ta.BASELINE["TRANS"])
    for key, value in case["fixed"].get("TRANS", {}).items():
        trans[key] = value
    return recs, trans


def _plot_interf_one(path: Path, xs: list, recs_1d: list, title, x_title: str,
                     ylabel: str, data_key: str, labels: list):
    """单幅趋势图：通道平均 + 各流 UE + 理论流。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值（组合点索引）。
        recs_1d (list): 沿横轴方向的指标记录一维列表。
        title (str): 图标题。
        x_title (str): 横轴说明。
        ylabel (str): 纵轴说明。
        data_key (str): evm/snr。
        labels (list[str]): 组合点横轴标签（正则化参数 + False(MRT)）。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    clip = lambda y: np.clip(y, -10, 200)
    n_port = recs_1d[0]["n_port"]
    ax.plot(xs, clip([r[f"{data_key}_avg"] for r in recs_1d]), "k--", label="通道平均")
    for i in range(n_port):
        ax.plot(xs, clip([r[f"ue_{data_key}"][i] for r in recs_1d]), "-",
                marker=_MARKERS[i], label=f"UE{i}")
        ax.plot(xs, clip([r[f"th_{data_key}"][i] for r in recs_1d]), ":", label=f"理论流{i}")
    ax.set_xlabel(x_title), ax.set_ylabel(ylabel)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.grid(True, which="both"), ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_interf(fig_dir: Path, recs: list, labels: list):
    """绘制 EVM 图（横轴为组合点），返回 (文件名, 中文说明) 列表。

    Args:
        fig_dir (Path): 图片目录。
        recs (list): 指标记录一维列表（每组合点一个）。
        labels (list[str]): 组合点横轴标签（35/15/0/False(MRT)）。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表（一幅）。

    Author: 戴征坚
    """
    a_cn = "正则化参数(dB)"
    xs = list(range(len(recs)))
    figs = []
    _plot_interf_one(fig_dir / "evm.png", xs, recs,
                     "流间干扰影响：各流 UE EVM(%)", a_cn, "EVM×100 (%)", "evm", labels)
    figs.append(("evm.png", "各流 UE EVM(%) 随正则化参数的变化"))
    return figs


def _hw_setting_table(md, trans: dict):
    """传导硬件设置两列表：PA失真SNR/链路白噪声SNR/位宽/trans定标与功率/两个平坦度。

    Args:
        md (TextIO): 报告文件句柄。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    pairs = [
        ("PA 失真 SNR (dB)", trans["dis_snr"]),
        ("链路白噪声 SNR (dB)", trans["nois_snr"]),
        ("中频链路位宽 (bit)", trans["nbit_trans"]),
        ("trans 定标/功率（中频功率定标, dBFS）", trans["pwr_trans"]),
        ("通道相同平坦度", trans["flat_same"]),
        ("通道差异平坦度", trans["flat_diff"]),
    ]
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else ("", "")
        rows.append([left[0], ta._fmt_cfg_val(left[1]), right[0], ta._fmt_cfg_val(right[1])])
    ta._two_col_table(md, "传导硬件设置", ["参数", "值", "参数", "值"], rows)


def _array_setting_table(md, cfg: dict):
    """阵列参数固定两列表：当前固定阵列与 BF 方位（不含遍历参数 snr_pinv/zf_flag）。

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
        ("BF 俯仰角 (度)", mimo["theta"]),
        ("BF 方位角 (度)", mimo["phi"]),
    ]
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else ("", "")
        rows.append([left[0], ta._fmt_cfg_val(left[1]), right[0], ta._fmt_cfg_val(right[1])])
    ta._two_col_table(md, "阵列参数固定", ["参数", "值", "参数", "值"], rows)


def _dir_pool_table(md):
    """附录流方向池：固定 3 流 BF 方位表（本用例方向不由方向池保证）。

    Args:
        md (TextIO): 报告文件句柄。

    Author: 戴征坚
    """
    ta._out("\n方向池方位（本用例流间干扰由破零正则化 SNR 与 ZF/MRT 选择决定，"
            "方向固定为以下 3 流）：", md)
    ta._two_col_table(md, "n_port 方向池", ["流", "theta(度)", "phi(度)"],
                      [[i, f"{THETA[i]:g}", f"{PHI[i]:g}"] for i in range(N_PORT)])


def _write_detail(md, heading: str, rec: dict, trans: dict, zf_flag: bool):
    """写单个组合点（snr_pinv × zf_flag）的明细（附录 4.3 起）。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 明细标题（4.3 破零正则化 SNR=*）。
        rec (dict): 该组合点的指标记录。
        trans (dict): 叠加用例固定项后的 TRANS 配置。
        zf_flag (bool): 该点的 BF 矩阵破零标志。

    Author: 戴征坚
    """
    n_ch = len(rec["pwr_ch"])
    ta._out(f"\n### {heading}", md)

    # 通道功率
    p_headers = []
    for _ in range(4):
        p_headers += ["通道", "功率"]
    p_rows = []
    for start in range(0, n_ch, 4):
        block = []
        for k in range(start, min(start + 4, n_ch)):
            block += [f"ch{k}", f"{rec['pwr_ch'][k]:.1f}"]
        for _ in range(len(p_headers) // 2 - len(block) // 2):
            block += ["", ""]
        p_rows.append(block)
    ta._table(md, "通道功率(dBFS)", p_headers, p_rows)

    # 该点通道 SNR/EVM（不打印功率）
    s_headers = []
    for _ in range(4):
        s_headers += ["通道", "SNR/EVM"]
    s_rows = []
    for start in range(0, n_ch, 4):
        block = []
        for k in range(start, min(start + 4, n_ch)):
            block += [f"ch{k}", ta._se1(rec['snr_ch'][k], rec['evm_ch'][k])]
        for _ in range(len(s_headers) // 2 - len(block) // 2):
            block += ["", ""]
        s_rows.append(block)
    ta._table(md, f"BF 矩阵破零={zf_flag} 通道 SNR/EVM", s_headers, s_rows)


def _write_report(case, recs, trans):
    """写 interf 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        recs (list): 指标记录一维列表（每组合点一个）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    case_dir = REPORT_ROOT
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    a_cn = "破零算法正则化 SNR (dB)"
    b_cn = "BF 矩阵破零"
    combs = _comb_points(case)
    labels = _comb_labels(case)

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/07", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真流间干扰对UE接收业务性能的影响", md)
    ta._out("2. 通过调整破零算法的正则化强度来调节流间干扰", md)
    ta._out('3. <span style="color:#1e88e5;font-family:SimHei;">'
            '预期仿真结果：通过调整正则化参数，随着流间干扰的增大，UE解调EVM逐步恶化。</span>', md)
    ta._out("\n### 遍历参数", md)
    ta._out(f"\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    ta._out("\n| 组合点 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in case['a_values'])} |", md)
    ta._out(f"| B（内循环） | {b_cn} | {', '.join(str(v) for v in case['b_values'])} |", md)
    ta._out(f"| 循环次数 | - | {len(case['a_values']) * len(case['b_values'])} 点（A×B 笛卡尔积） |", md)
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    ta._out(f"\n2. **阵列参数固定，当前为**（{N_ROW}×{N_COL}×{N_SUB_ROW}，"
            f"{N_ROW * N_COL * N_SUB_ROW} 阵元/{N_ROW * N_COL} 通道；流数固定 {N_PORT}，"
            f"BF 俯仰/方位角固定，见附录：流方向池）：", md)
    _array_setting_table(md, cfg_show)
    ta._out("\n3. **流间干扰**由破零正则化 SNR 与 ZF/MRT 选择决定：snr_pinv 越小、"
            "或使用 MRT（zf_flag=False）时，流间干扰越大。", md)
    ta._out("\n4. 其他用户设置的具体参数，见附录：用户设置详细数据。", md)

    # 2 仿真结果：汇总表（EVM / 理论流间干扰 / OTA 收益）+ 曲线图
    ta._out("\n## 2. 仿真结果", md)
    max_port = max(rec["n_port"] for rec in recs)
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = ["正则化参数(dB)", "通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = [[lab, f"{rec['evm_avg']:.2f}"] + [
        f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
        for i in range(max_port)] for lab, rec in zip(labels, recs)]
    ta._table(md, "通道平均EVM和UE解调EVM（单位 %）", evm_headers, evm_rows)

    th_headers = ["正则化参数(dB)"] + [f"流{i} SNR/EVM" for i in range(max_port)]
    th_rows = [[lab] + [
        ta._se(rec['th_snr'][i], rec['th_evm'][i]) if i < rec["n_port"] else "-"
        for i in range(max_port)] for lab, rec in zip(labels, recs)]
    ta._table(md, "理论流间干扰SNR/EVM", th_headers, th_rows)

    figs = _plot_interf(fig_dir, recs, labels)
    sp = ta.plot_spatial_power(fig_dir, recs[0])
    if sp is not None:
        figs.append(sp)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：数据结论给出流间干扰 SNR 与 UE EVM/SNR 的关系
    data_items = []
    for k, (lab, rec) in enumerate(zip(labels, recs), 1):
        data_items.append(
            f"{k}. {lab}：理论流间干扰SNR {rec['th_snr_avg']:.2f} dB，"
            f"UE平均EVM {rec['ue_evm_avg']:.2f}%，UE平均SNR {rec['ue_snr_avg']:.2f} dB")
    i_best = min(range(len(recs)), key=lambda k: recs[k]["ue_evm_avg"])
    i_worst = max(range(len(recs)), key=lambda k: recs[k]["ue_evm_avg"])
    data_items.append(
        f"{len(data_items) + 1}. 关系：流间干扰越大（理论流间干扰 SNR 越低），"
        f"UE 解调 EVM 越大、UE SNR 越低；"
        f"{labels[i_best]} 时 UE 平均 EVM 最小（{recs[i_best]['ue_evm_avg']:.2f}%，"
        f"理论流间干扰 SNR {recs[i_best]['th_snr_avg']:.2f} dB），"
        f"{labels[i_worst]} 时最大（{recs[i_worst]['ue_evm_avg']:.2f}%，"
        f"理论流间干扰 SNR {recs[i_worst]['th_snr_avg']:.2f} dB）。")
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0], trans, cfg_show, data_items, skip_intf=True)

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 流方向池 / 4.3 各组合明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    ta._fixed_param_table(md, cfg_show, {"MIMO": ["snr_pinv", "zf_flag"]})
    ta._out("\n### 4.2 流方向池", md)
    _dir_pool_table(md)
    for i, ((a_val, b_val), rec) in enumerate(zip(combs, recs)):
        _write_detail(md, f"4.{3 + i} 破零正则化SNR={a_val}dB、BF矩阵破零={b_val}", rec, trans, b_val)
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
    parser = argparse.ArgumentParser(description="VA AU 流间干扰影响仿真测试")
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
    ta.DIR_POOL = None  # 本用例方向固定（theta/phi 由 fixed 给出），不依赖方向池
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    case = _make_case()
    if args.ab:
        ta._apply_ab_override(case, "a", args.ab)
    if args.ab_b:
        ta._apply_ab_override(case, "b", args.ab_b)

    t_all = time.time()
    recs, trans = _run_combs(case, 6)
    _write_report(case, recs, trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
