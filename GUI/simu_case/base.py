"""
功能：VA AU 基础 OTA 用例仿真测试（base）
依据：GUI 用例「基础OTA用例：单次执行当前参数的仿真」（与 test_all TC-00 一致）
主体：单次执行当前 BASELINE 参数（无 A/B 遍历，1 点），确认链路、指标与报告模板
实现：
  1. 复用 test_all.py 的链路执行与指标计算（_run_scan_combs / run_one_combo）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
      （无 summary、无 channels.csv、无 details/ 子目录）
用法：
  py -3 GUI/simu_case/base.py            # 运行用例并生成报告、图与 PDF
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
CASE_NAME = "基础OTA用例：单次执行当前参数的仿真"  # str，GUI 中文选项名（报告目录名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
# 流方向池：(theta, phi) 度，取自 direction_detect.py 的 DIR_POOLS[64]，按流数截取
# 每行注释：流 SNR(dB)、功率 20·log10(|diag(C)|)(dB)、流间干扰矩阵行 20·log10(|c_norm|)(dB)
DIR_POOL = [
    (8.2, -108.4),  # 流1 SNR 55.7 dB, 功率 27.0 dB, 干扰[流1~8](dB): 0.0/-57.2/-73.5/-77.7/-67.9/-65.1/-71.8/-67.3
    (26.5, -19.8),  # 流2 SNR 55.0 dB, 功率 26.9 dB, 干扰[流1~8](dB): -56.9/0.0/-71.5/-92.0/-80.4/-74.9/-59.8/-80.6
    (-31.8, -138.9),  # 流3 SNR 55.6 dB, 功率 23.8 dB, 干扰[流1~8](dB): -67.1/-65.3/0.0/-58.4/-63.2/-76.6/-66.8/-70.2
    (46.7, -25.8),  # 流4 SNR 58.7 dB, 功率 24.5 dB, 干扰[流1~8](dB): -72.7/-87.2/-59.7/0.0/-83.6/-78.0/-67.1/-81.5
    (20.1, -42.9),  # 流5 SNR 58.7 dB, 功率 26.0 dB, 干扰[流1~8](dB): -65.8/-78.5/-67.4/-86.6/0.0/-66.3/-69.9/-62.5
    (9.7, 133.8),  # 流6 SNR 62.8 dB, 功率 27.2 dB, 干扰[流1~8](dB): -65.4/-75.4/-83.3/-83.3/-68.7/0.0/-84.5/-72.3
    (53, -171.1),  # 流7 SNR 59.1 dB, 功率 27.1 dB, 干扰[流1~8](dB): -72.0/-60.3/-73.4/-72.3/-72.3/-84.5/0.0/-71.4
    (28.1, 137.4),  # 流8 SNR 56.4 dB, 功率 24.4 dB, 干扰[流1~8](dB): -62.1/-75.8/-71.5/-81.4/-59.5/-66.9/-66.1/0.0
]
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
    """构造 GUI「基础OTA用例：单次执行当前参数的仿真」用例（与 test_all TC-00 一致）。

    Returns:
        case (dict): 用例注册表条目，供 ta.run_case 执行。

    Author: 戴征坚
    """
    return dict(
        id="TC-00", name="基础OTA用例：单次执行当前参数的仿真", dir="00_base", batch=1,
        desc="在当前GUI界面设置参数下，单次基础测试用例的测试报告",
        a=None, b=None, n_rand=1, fixed={},
    )


def _hw_setting_table(md, trans: dict):
    """传导硬件设置两列表：CFR门限/PA失真SNR/链路白噪声SNR/位宽/trans定标与功率/两个平坦度。

    Args:
        md (TextIO): 报告文件句柄。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    pairs = [
        ("CFR 门限 (dBFS)", trans["cfr_gate"]),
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
    """阵列参数固定两列表：当前用户设置的阵列参数（BF 方位见附录流方向池）。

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


def _dir_pool_table(md, n_port: int):
    """附录流方向池：方向池方位说明 + 前 n_port 个方向。

    Args:
        md (TextIO): 报告文件句柄。
        n_port (int): 流数（只展示前 n_port 个方向）。

    Author: 戴征坚
    """
    ta._out(f"\n方向池方位（破零 pinv {SNR_PINV:.0f}dB 时各流流间干扰均 > 50dB）：", md)
    ta._two_col_table(md, "n_port 方向池", ["索引", "theta(度)", "phi(度)"],
                      [[i, f"{d[0]:g}", f"{d[1]:g}"] for i, d in enumerate(DIR_POOL[:n_port])])


def _plot_base(fig_dir: Path, rec: dict, trans: dict):
    """绘制单点诊断图（2 幅）：通道平均EVM与各UE解调EVM / OTA SNR收益。

    Args:
        fig_dir (Path): 图片目录。
        rec (dict): 指标记录（单点）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    n_port = rec["n_port"]
    figs = []

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(n_port + 1)
    vals = [rec["evm_avg"]] + [rec["ue_evm"][i] for i in range(n_port)]
    ax.bar(x, vals, color=["#1e88e5"] + ["steelblue"] * n_port)
    ax.set_xticks(x), ax.set_xticklabels(["通道平均"] + [f"UE{i}" for i in range(n_port)])
    ax.set_ylabel("EVM(%)")
    ax.grid(True, axis="y")
    ax.set_title("通道平均EVM与各UE解调EVM")
    fig.tight_layout()
    fig.savefig(fig_dir / "evm.png", dpi=150)
    plt.close(fig)
    figs.append(("evm.png", "通道平均EVM与各UE解调EVM"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    gains = [rec["ue_snr"][i] - rec["snr_avg"] for i in range(n_port)]
    ax.bar(range(n_port), gains, color="tomato")
    ax.set_xticks(range(n_port)), ax.set_xticklabels([f"UE{i}" for i in range(n_port)])
    ax.set_ylabel("SNR 收益 (dB)")
    ax.grid(True, axis="y")
    ax.set_title("各流 OTA SNR 收益(dB)")
    fig.tight_layout()
    fig.savefig(fig_dir / "gain.png", dpi=150)
    plt.close(fig)
    figs.append(("gain.png", "各流 UE OTA SNR 收益(dB)"))
    return figs


def _write_detail(md, rec: dict, trans: dict):
    """写单点明细（附录 4.3）：理论干扰、通道功率/SNR/EVM、干扰矩阵。

    Args:
        md (TextIO): 报告文件句柄。
        rec (dict): 指标记录（单点）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    n_port = rec["n_port"]
    n_ch = len(rec["pwr_ch"])

    c_db = rec["c_db"]
    ta._table(md, "流间干扰矩阵(dB)", ["流"] + [f"流{j}" for j in range(n_port)],
              [[f"流{i}"] + [f"{c_db[i, j]:.1f}" for j in range(n_port)] for i in range(n_port)])

    headers = []
    for _ in range(4):
        headers += ["通道", "功率", "SNR/EVM"]
    rows = []
    for start in range(0, n_ch, 4):
        block = []
        for k in range(start, min(start + 4, n_ch)):
            block += [f"ch{k}", f"{rec['pwr_ch'][k]:.1f}", ta._se1(rec['snr_ch'][k], rec['evm_ch'][k])]
        for _ in range(len(headers) // 3 - len(block) // 3):
            block += ["", "", ""]
        rows.append(block)
    avg_row = ["平均", f"{rec['pwr_avg']:.1f}", ta._se1(rec['snr_avg'], rec['evm_avg'])]
    for _ in range(3):
        avg_row += ["", "", ""]
    rows.append(avg_row)
    ta._table(md, "通道明细（功率：dBFS，SNR：dB，EVM：%）", headers, rows)


def _write_conclusions(md, rec: dict, trans: dict, cfg: dict):
    """写 3.2 结论：按当前配置条件化输出主要参数设置，并给出数据结论。

    Args:
        md (TextIO): 报告文件句柄。
        rec (dict): 指标记录（单点）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。
        cfg (dict): 叠加用例固定项后的 BASELINE 配置。

    Author: 戴征坚
    """
    mimo = cfg["MIMO"]
    n_port = rec["n_port"]
    if n_port > 1:  # 流间干扰最大值取干扰矩阵非对角元素的上限（dB，越接近 0 越差）
        intf_max = float(np.max(rec["c_db"][~np.eye(n_port, dtype=bool)]))
    else:
        intf_max = -np.inf
    ue_keys = ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi")
    ue_set = any(mimo.get(k) is not None for k in ue_keys)  # 任一 UE 参数填写即视为非理想空间信道
    ac_par = [mimo.get("ac_gain_ant", 0.0), mimo.get("ac_phi_ant", 0.0),
              mimo.get("ac_gain_re", 0.0), mimo.get("ac_phi_re", 0.0)]
    flat_diff = trans["flat_diff"]
    par = float(np.mean(rec["par_in"]))  # 削峰前信号峰均比 (dB)
    ue_gain_avg = rec["ue_snr_avg"] - rec["snr_avg"]  # UE 平均 OTA SNR 收益 (dB)

    nois = ("白噪声忽略" if trans["nois_snr"] > 46
            else f"通道白噪声信噪比 {trans['nois_snr']:g} dB")
    intf = ("无流间干扰" if intf_max <= -46
            else f"最大流间干扰值 {intf_max:.1f} dB")
    space = "非理想" if ue_set else "理想"
    cfr = ("未削峰" if trans["cfr_gate"] > -1
           else f"峰均比 {par:.2f} dB")
    dpd = ("无功放失真" if trans["dis_snr"] >= 60 else
           f"DPD失真 SNR {trans['dis_snr']:g} dB，通道失真相关性 "
           f"{100 * (1 - trans['dis_diff_ratio']):.0f}%")
    ac = ("无AC残差" if not any(ac_par) else
          f"天线间增益±{ac_par[0]:g} dB、相位±{ac_par[1]:g} 度；"
          f"RE级增益σ {ac_par[2]:g} dB、相位σ {ac_par[3]:g} 度")
    flat = ("各通道平坦度理想" if abs(flat_diff[0]) < 1e-3 and abs(flat_diff[1]) < 1e-3
            else f"通道差异平坦度 幅频 {flat_diff[0]:g} dB、群时延 {flat_diff[1]:g} sample")

    ta._out("\n当前仿真主要参数设置：\n", md)
    sub_items = [
        f"1. 通道的白噪声干扰信噪比：{nois}",
        f"2. 流间干扰：{intf}",
        f"3. 空间信道：{space}",
        f"4. CFR特性：{cfr}",
        f"5. DPD特性：{dpd}",
        f"6. AC特性：{ac}",
        f"7. 通道平坦度特性：{flat}",
    ]
    for item in sub_items:
        ta._out(f'<div style="margin-left:4em;">{item}</div>', md)
    ta._out("\n数据结论：\n", md)
    data_items = [
        f"1. 天线数为：{rec['n_ant']}，流数为：{rec['n_port']}",
        f"2. 通道平均EVM为：{rec['evm_avg']:.2f}%，UE平均EVM值为：{rec['ue_evm_avg']:.2f}%",
        f"3. UE平均OTA收益为：{ue_gain_avg:.2f} dB",
    ]
    for item in data_items:
        ta._out(f'<div style="margin-left:4em;">{item}</div>', md)


def _write_report(case, recs, trans):
    """写 base 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        recs (list): 指标记录二维列表（单点 [[rec]]）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    case_dir = REPORT_ROOT
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    rec = recs[0][0]
    n_port = rec["n_port"]
    max_port = n_port

    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/07", md)

    # 1 测试用例说明：目标 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out(f"{case['desc']}。", md)
    ta._out("\n### 主要参数和说明", md)
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    mimo = cfg_show["MIMO"]
    ta._out(f"\n2. **阵列参数固定，当前为**（{mimo['n_row']}×{mimo['n_col']}×{mimo['n_sub_row']}，"
            f"{mimo['n_row'] * mimo['n_col'] * mimo['n_sub_row']} 阵元/"
            f"{mimo['n_row'] * mimo['n_col'] * mimo['n_polar']} 通道；BF 俯仰/方位角由"
            f"流方向池给出，见附录：流方向池）：", md)
    _array_setting_table(md, cfg_show)
    ta._out("\n3. **无流间干扰**（基带 SNR 和流间干扰 SNR > 50dB）", md)
    ta._out("\n4. 其他用户设置的具体参数，见附录：用户设置详细数据。", md)

    # 2 仿真结果：2.1 EVM 和 SNR 仿真结果 / 2.2 曲线图
    ta._out("\n## 2. 仿真结果", md)
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = ["通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = [[f"{rec['evm_avg']:.2f}"] + [
        f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-" for i in range(max_port)]]
    ta._table(md, "通道平均EVM和UE解调EVM（单位 %）", evm_headers, evm_rows)

    th_gain = 10 * np.log10(rec["n_ant"] / rec["n_port"])
    snr_headers = ["通道平均SNR", "理论收益"] + [f"UE{i} OTA收益" for i in range(max_port)]
    snr_rows = [[f"{rec['snr_avg']:.2f}", f"{th_gain:.2f}"] + [
        f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec["n_port"] else "-"
        for i in range(max_port)]]
    ta._table(md, "OTA的SNR收益值（单位 dB）", snr_headers, snr_rows)

    figs = _plot_base(fig_dir, rec, trans)
    sp = ta.plot_spatial_power(fig_dir, rec)
    if sp is not None:
        figs.append(sp)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：3.1 数据分析说明 / 3.2 结论
    ta._out("\n## 3. 结论", md)
    ta._out("\n### 3.1 数据分析说明", md)
    ta._out("1. 分析硬件特性的影响，通常会将基带SNR、流间干扰、空口设置成理想信道，"
            "此时硬件的特性对业务影响是最直接、最准确、最敏感的", md)
    ta._out("2. 通道受限于实际的滤波器设计、数字中频处理等影响，平台仿真的极限 SNR约为 43dB"
            "（EVM 约为 0.7%），此时各个链路噪声趋近于白噪声，UE解调EVM能达到约 0.3%。"
            "实际仿真数据会有 > 5dB的OTA收益，因此：通道 SNR > 40dB（EVM<1%）的收益，"
            "实际系统是很难拿到的", md)
    ta._out("3. EVM和信噪比收益重点关注64QAM（8%）、256QAM（3.5%）和1024QAM（2.5%）"
            "的几个EVM指标临界门限。", md)
    ta._out("\n### 3.2 结论", md)
    _write_conclusions(md, rec, trans, cfg_show)

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 流方向池 / 4.3 明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    ta._fixed_param_table(md, cfg_show, ta._excluded_keys(case["a"], case["b"]))
    ta._out("\n### 4.2 流方向池", md)
    _dir_pool_table(md, n_port)
    ta._out("\n### 4.3 数据明细", md)
    _write_detail(md, rec, trans)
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
    parser = argparse.ArgumentParser(description="VA AU 基础 OTA 仿真测试")
    parser.add_argument("--summary", action="store_true",
                        help="（已废弃）不再生成 summary")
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

    t_all = time.time()
    recs, trans = ta._run_scan_combs(case, 1)  # 单点用例，无并行
    _write_report(case, recs, trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
