"""
功能：VA AU 各硬件通道平坦度变化随机仿真测试（flat_diff）
依据：GUI 用例「各个硬件通道平坦度变化随机时的仿真」（与 test_all TC-10 一致）
主体：A=通道差异平坦度幅频波动 flat_diff[0](7~0 dB)，无 B 遍历，8 点；其余为 BASELINE 当前参数
实现：
  1. 复用 test_all.py 的链路执行与指标计算（_run_scan_combs / run_one_combo）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
      （无 summary、无 channels.csv、无 details/ 子目录）
用法：
  py -3 GUI/simu_case/flat_diff.py          # 运行用例并生成报告、图与 PDF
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
CASE_NAME = "各个硬件通道平坦度变化随机时的仿真"  # str，GUI 中文选项名（报告目录名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
FLAT_A = [8, 6, 4, 2, 0]  # 通道差异平坦度幅频波动取值 (dB)：8/6/4/2/0
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
# n_port 方向池：(theta, phi) 度，取自 direction_detect.py 的 DIR_POOLS[64]；
# 本用例 n_port=BASELINE 默认 4，只取前 4 个方向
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
    """构造 GUI「基带位宽变化的仿真」用例（与 test_all TC-07 一致）。

    Returns:
        case (dict): 用例注册表条目，供 ta.run_case 执行。

    Author: 戴征坚
    """
    return dict(
        id="TC-10", name="各个硬件通道平坦度变化随机时的仿真", dir="10_flat_diff", batch=1,
        desc="各硬件通道平坦度变化随机导致的通道间失配",
        a=("TRANS", "flat_diff", 0, "flat_diff[0]"), a_values=FLAT_A, b=None, n_rand=4,
        fixed={"TRANS": {"flat_diff": [8.0, 0.0, 5], "flat_same": [0.0, 0.0, 5]}},
        sec12_title="默认参数说明",
        sec12_items=[
            "1. 默认参数 AAU 链路无失真，通道 EVM 约 0.8%（SNR > 41dB）。"
            "即：数字位宽足够，CFR、DPD 旁路，硬件链路理想，AC 残差为 0",
            "2. 无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            "3. 默认仅考虑增益平坦度变化（相频特性是类似效果）",
            "4. 增益平坦度波动为：[8,6,4,2,0] dB",
        ],
    )


def _plot_sweep(fig_dir: Path, a_values: list, recs: list, a_cn: str, th_gain: float):
    """绘制单变量扫描图（2 幅）：EVM 趋势 / OTA SNR 收益趋势。

    Args:
        fig_dir (Path): 图片目录。
        a_values (list): A 取值。
        recs (list): 指标记录二维列表 [iA][0]。
        a_cn (str): A 参数中文说明。
        th_gain (float): 理论 SNR 收益（dB），= 10·log10(n_ant/n_port)。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    recs_1d = [recs[iA][0] for iA in range(len(a_values))]
    n_port = recs_1d[0]["n_port"]
    figs = []

    fig, ax = plt.subplots(figsize=(7, 4.5))
    clip = lambda y: np.clip(y, -10, 200)
    ax.plot(a_values, clip([r["evm_avg"] for r in recs_1d]), "k--", label="通道平均")
    for i in range(n_port):
        ax.plot(a_values, clip([r["ue_evm"][i] for r in recs_1d]), "-",
                marker=_MARKERS[i], label=f"UE{i}")
    ax.set_xlabel(a_cn), ax.set_ylabel("EVM×100 (%)")
    ax.grid(True, which="both"), ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "evm.png", dpi=150)
    plt.close(fig)
    figs.append(("evm.png", f"各流 UE EVM(%) 随{a_cn}的变化"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    for i in range(n_port):
        ax.plot(a_values, [r["ue_snr"][i] - r["snr_avg"] for r in recs_1d], "-",
                marker=_MARKERS[i], label=f"UE{i}")
    ax.axhline(th_gain, color="k", linestyle="--", linewidth=1.2,
               label=f"理论 {th_gain:.2f} dB")
    ax.set_xlabel(a_cn), ax.set_ylabel("SNR 收益 (dB)")
    ax.grid(True), ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(fig_dir / "gain.png", dpi=150)
    plt.close(fig)
    figs.append(("gain.png", f"各流 UE OTA SNR 收益(dB) 随{a_cn}的变化"
                             f"（理论 {th_gain:.2f} dB）"))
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


def _write_detail_single(md, heading: str, rec: dict, trans: dict):
    """写单个 A 取值的明细（附录 4.3 起，单点版）。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 明细标题（4.3 基带位宽=*）。
        rec (dict): 指标记录（单点）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    n_port = rec["n_port"]
    n_ch = len(rec["pwr_ch"])
    ta._out(f"\n### {heading}", md)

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


_AVG_ARR = ("pwr_ch", "snr_ch", "evm_ch", "ue_evm", "ue_snr", "th_evm", "th_snr",
            "c_db", "par_in", "par_out", "r_ant")
_AVG_VAL = ("evm_avg", "snr_avg", "ue_evm_avg", "ue_snr_avg", "th_evm_avg",
            "th_snr_avg", "pwr_avg")


def _avg_rec(reps: list):
    """把多次随机仿真的指标记录取平均（数组逐元素、标量算术平均，其余取第 1 次）。

    Args:
        reps (list): 同一 A 取值的多次指标记录。

    Returns:
        rec (dict): 平均后的指标记录。

    Author: 戴征坚
    """
    out = {}
    for key, val in reps[0].items():
        if key in _AVG_ARR:
            out[key] = np.mean(np.array([r[key] for r in reps]), axis=0)
        elif key in _AVG_VAL:
            out[key] = float(np.mean([r[key] for r in reps]))
        else:  # n_port/n_ant/ant/bf_* 等非随机量，取第 1 次
            out[key] = val
    return out


def _run_avg(case, jobs: int):
    """每个 A 取值按不同随机种子连续运行 n_rand 次并取平均，供报告/绘图使用。

    Args:
        case (dict): 用例注册表条目（n_rand 为随机次数）。
        jobs (int): CFR 并行进程数。

    Returns:
        recs (list): 平均记录二维列表 [iA][0]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    from concurrent.futures import ProcessPoolExecutor

    a_values = case["a_values"]
    n_rep = int(case["n_rand"])
    base = ta.run_seed()  # 本次运行的随机基种子（SEED_RANDOM=False 时为固定值）
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    recs = []
    t0 = time.time()
    for iA, a_val in enumerate(a_values):
        reps = []
        for rep in range(n_rep):
            np.random.seed((base + 1000 * iA + 100 * rep + 7) % 2**32)  # 每次不同随机种子
            cfg = copy.deepcopy(ta.BASELINE)
            ta._apply_fixed(cfg, case["fixed"])
            ta._apply_param(cfg, case["a"], a_val)
            reps.append(ta.run_one_combo(cfg, pool))
        recs.append([_avg_rec(reps)])
        print(f"[{case['id']}] {a_val} dB 完成（{n_rep} 次平均），"
              f"UE 平均 EVM {recs[-1][0]['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s",
              flush=True)
    if pool is not None:
        pool.shutdown()
    trans = copy.deepcopy(ta.BASELINE["TRANS"])
    for key, value in case["fixed"].get("TRANS", {}).items():
        trans[key] = value
    return recs, trans


def _write_report(case, recs, trans):
    """写 nbit_phy 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        recs (list): 指标记录二维列表 [iA][0]（无 B）。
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
    a_values = case["a_values"]
    a_cn = ta._AB_CN.get(a_label, a_label)
    n_port = recs[0][0]["n_port"]

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/07", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真各硬件通道平坦度变化随机导致的接收UE性能指标变化", md)
    ta._out("2. 因为各通道平坦度采用随机曲线得到，因此仿真中连续做4次随机仿真，最后取平均作为结果", md)
    ta._out('3. <span style="color:#1e88e5;font-family:SimHei;">'
            '预期仿真结果：通道间各自有随机平坦度时，等效于AC的残差，OTA收益较低</span>', md)
    ta._out("\n### 遍历参数", md)
    ta._out(f"\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    total = len(a_values) * case["n_rand"]
    ta._out("\n| 角色 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in a_values)} |", md)
    ta._out(f"| 循环次数 | - | {total} 点 |", md)
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans, exclude={"flat_diff"})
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
    max_port = max(recs[iA][0]["n_port"] for iA in range(len(a_values)))
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = [a_cn, "通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = []
    for iA, a_val in enumerate(a_values):
        rec = recs[iA][0]
        evm_rows.append([a_val, f"{rec['evm_avg']:.2f}"] + [
            f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
            for i in range(max_port)])
    ta._table(md, "通道平均EVM和UE解调EVM（单位 %）", evm_headers, evm_rows)

    snr_headers = [a_cn, "通道平均SNR", "理论收益"] \
        + [f"UE{i} OTA收益" for i in range(max_port)]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        rec = recs[iA][0]
        snr_rows.append([a_val, f"{rec['snr_avg']:.2f}",
                         f"{10 * np.log10(rec['n_ant'] / rec['n_port']):.2f}"] + [
            f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec["n_port"] else "-"
            for i in range(max_port)])
    ta._table(md, "OTA的SNR收益值（单位 dB）", snr_headers, snr_rows)

    th_gain = 10 * np.log10(recs[0][0]["n_ant"] / recs[0][0]["n_port"])
    figs = _plot_sweep(fig_dir, a_values, recs, a_cn, th_gain)
    sp = ta.plot_spatial_power(fig_dir, recs[0][0])
    if sp is not None:
        figs.append(sp)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论
    lines, _, _ = ta._conclusions_scan(case, a_label, a_values, None, None, recs, trans)
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0][0], trans, cfg_show,
                 [f"{k}. {line}" for k, line in enumerate(lines, 1)], skip_flat=True)

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 流方向池 / 4.3 各组合明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    ta._fixed_param_table(md, cfg_show, ta._excluded_keys(case["a"], case["b"]))
    ta._out("\n### 4.2 流方向池", md)
    _dir_pool_table(md, n_port)
    for iA, a_val in enumerate(a_values):
        _write_detail_single(md, f"4.{3 + iA} {a_cn}={a_val}", recs[iA][0], trans)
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
    parser = argparse.ArgumentParser(description="VA AU 各硬件通道平坦度变化随机仿真测试")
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
    recs, trans = _run_avg(case, 6)
    _write_report(case, recs, trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
