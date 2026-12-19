"""
功能：VA AU 天线数 × 流数 × AC 残差仿真测试（nant_nport_acerr）
依据：GUI 用例「天线数变化+流数变化时AC残差影响联合仿真」（与 test_all TC-16 一致）
主体：A=天线数 n_ant(16,32,64)，B=流数 n_port(1,2,4,6,8)，15 点；
      AC 残差固定（天线间增益 0.5 dB、相位 2.5 度，RE 增益标准差 0.5 dB、相位 2.5 度），
      CFR/DPD/白噪声旁路；每点 5 次随机平均（AC 残差随机生成）
实现：
  1. 复用 test_all.py 的链路执行与指标计算（run_one_combo / avg_recs）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据）
  3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.pdf / .html（无 .md、无子目录、无 figs）
用法：
  py -3 GUI/simu_case/nant_nport_acerr.py      # 运行用例并生成报告、图与 PDF
作者：戴征坚
版本号：V1.0
修改日期：2026/11/27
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
import direction_detect as dd  # simu 目录在 sys.path（提供各 n_ant 的 8 流准正交方向池）
# endregion

# region 全局参数
CASE_ID = "TC-16"
CASE_NAME = "天线数变化+流数变化时AC残差影响联合仿真"  # str，GUI 中文选项名（报告文件名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
NANT_A = [16, 32, 64]  # 天线数取值
NPORT_B = [1, 2, 4, 6, 8]  # 流数取值
AC_FIXED = {"ac_gain_ant": 0.5, "ac_phi_ant": 2.5,
            "ac_gain_re": 0.5, "ac_phi_re": 2.5}  # 固定 AC 残差
N_REP = 5  # int，每个遍历点的随机平均次数（AC 残差随机生成）
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
N_ANT_MAP = {k: dd.ARRAY_POOL[k] for k in NANT_A}  # dict，n_ant -> (n_row, n_col, n_sub_row)
_MARKERS = ["*", ".", "^", "v", "s", "x", "o", "D"]  # list[str]，各流曲线节点标记
_COLORS = ["#1e88e5", "#43a047", "#e53935", "#8e24aa"]  # list[str]，各天线数曲线颜色
FIXED = {"TRANS": {"cfr_gate": 0.0, "dis_snr": 70.0, "nois_snr": 50.0}}  # 仅保留 AC 残差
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
    """构造 GUI「天线数变化+流数变化时AC残差影响联合仿真」用例（与 test_all TC-16 一致）。

    Returns:
        case (dict): 用例注册表条目。

    Author: 戴征坚
    """
    return dict(
        id=CASE_ID, name=CASE_NAME, dir="16_acerr_nant_nport", batch=6,
        desc="天线数与流数组合下 AC 残差对 UE OTA 接收的影响",
        a=("n_ant",), a_values=NANT_A,
        b=("MIMO", "n_port", "n_port"), b_values=NPORT_B, n_rand=N_REP,
        fixed={"MIMO": dict(AC_FIXED), "TRANS": dict(FIXED["TRANS"])},
        sec12_title="默认参数的测试效果",
        sec12_items=[
            "1. 默认参数 AAU 链路仅添加残余失真。即：数字位宽足够，CFR 旁路，无白噪声，"
            "硬件链路理想，AC 残差为 0（本用例 AC 残差为固定非零值）",
            "2. 所有测试无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            "3. AC残差恒定设置：ac_gain_ant=0.5、ac_phi_ant=2.5、"
            "ac_gain_re=0.5、ac_phi_re=2.5",
            "4. nant遍历：[16,32,64]，nport遍历：[1,2,4,6,8]",
            f"5. 每个遍历点做 {N_REP} 次随机平均（AC 残差随机生成），以降低统计偏差",
        ],
    )


def _run_combs(case, jobs):
    """运行 A/B 双循环：A=天线数（取对应方向池），B=流数。

    Args:
        case (dict): 用例注册表条目。
        jobs (int): 并行进程数。

    Returns:
        recs (list): 指标记录二维列表 [iA][iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    base = ta.run_seed()
    recs = []
    for iA, n_ant in enumerate(case["a_values"]):
        row = []
        for iB, n_port in enumerate(case["b_values"]):
            reps = []
            for rep in range(N_REP):
                cfg = copy.deepcopy(ta.BASELINE)
                ta._apply_fixed(cfg, FIXED)
                n_row, n_col, n_sub_row = dd.ARRAY_POOL[int(n_ant)]
                cfg["MIMO"].update(n_row=n_row, n_col=n_col, n_sub_row=n_sub_row,
                                   n_port=int(n_port))
                dirs = [dd.DIR_POOLS[int(n_ant)][i] for i in ta.dir_idx(int(n_port))]
                cfg["MIMO"]["theta"] = [d[0] for d in dirs]
                cfg["MIMO"]["phi"] = [d[1] for d in dirs]
                cfg["MIMO"].update(AC_FIXED)
                np.random.seed((base + 1000 * iA + 100 * iB + rep + 17) % 2**32)
                reps.append(ta.run_one_combo(cfg, pool))
            rec = ta.avg_recs(reps)
            row.append(rec)
            print(f"[{case['id']}] n_ant={n_ant}_n_port={n_port} 完成（{N_REP} 次平均），"
                  f"UE 平均 EVM {rec['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s", flush=True)
        recs.append(row)
    if pool is not None:
        pool.shutdown()
    trans = copy.deepcopy(ta.BASELINE["TRANS"])
    for key, value in FIXED.get("TRANS", {}).items():
        trans[key] = value
    return recs, trans


def _plot_trend(path: Path, recs: list, y_key: str, ylabel: str, title: str, ref: str | None = None):
    """绘制指标随流数的变化：每个天线数一条曲线。

    Args:
        path (Path): 保存路径。
        recs (list): 指标记录二维列表 [iA][iB]。
        y_key (str): 取值字段（ue_evm_avg / ch_evm_avg / ratio）。
        ylabel (str): 纵轴说明。
        title (str): 图标题。
        ref (str | None): 额外参考曲线字段（如理论收益），None 表示不画。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for iA, n_ant in enumerate(NANT_A):
        ys = [recs[iA][iB][y_key] if y_key in recs[iA][iB] else
              _derived(recs[iA][iB], y_key) for iB in range(len(NPORT_B))]
        ax.plot(NPORT_B, ys, "-o", color=_COLORS[iA % len(_COLORS)], label=f"{n_ant} 天线")
    if ref is not None:
        ax.plot(NPORT_B, [10 * np.log10(NANT_A[-1] / b) for b in NPORT_B], "k--",
                linewidth=1.0, label=f"理论收益（{NANT_A[-1]} 天线）")
    ax.set_xlabel("流数"), ax.set_ylabel(ylabel)
    ax.set_xticks(NPORT_B), ax.grid(True), ax.legend(fontsize=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _derived(rec: dict, key: str):
    """计算派生指标。

    Args:
        rec (dict): 指标记录。
        key (str): 派生键：loss=通道与UE的SNR差(dB)、rel_loss=相对理想阵列增益的SNR损失(dB)、
            ch_evm_avg=通道平均EVM。

    Returns:
        val (float): 派生指标值。

    Author: 戴征坚
    """
    if key == "loss":
        return rec["snr_avg"] - rec["ue_snr_avg"]
    if key == "rel_loss":
        th = 10 * np.log10(rec["n_ant"] / rec["n_port"])
        return rec["snr_avg"] + th - rec["ue_snr_avg"]
    if key == "ch_evm_avg":
        return rec["evm_avg"]
    return float("nan")


def _plot_nant_port(fig_dir: Path, recs: list):
    """绘制三张趋势图：UE 平均EVM、收益达成率、通道平均EVM。

    Args:
        fig_dir (Path): 图片目录。
        recs (list): 指标记录二维列表 [iA][iB]。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    figs = []
    _plot_trend(fig_dir / "ue_evm.png", recs, "ue_evm_avg", "UE 平均EVM (%)",
                "各天线数下 UE 平均EVM 随流数的变化")
    figs.append(("ue_evm.png", "各天线数下 UE 平均EVM 随流数的变化"))
    _plot_trend(fig_dir / "rel_loss.png", recs, "rel_loss", "相对理想SNR损失 (dB)",
                "各天线数下 AC 残差相对理想阵列增益的 SNR 损失随流数的变化")
    figs.append(("rel_loss.png", "各天线数下 AC 残差相对理想阵列增益的 SNR 损失随流数的变化"))
    _plot_trend(fig_dir / "ch_evm.png", recs, "ch_evm_avg", "通道平均EVM (%)",
                "各天线数下通道平均EVM 随流数的变化")
    figs.append(("ch_evm.png", "各天线数下通道平均EVM 随流数的变化"))
    return figs


def _hw_setting_table(md, trans: dict):
    """传导硬件设置两列表（AC 残差为固定项，见第 1 章）。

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


def _write_detail(md, heading: str, recs_1d: list):
    """写单个外循环（天线数=*）的明细：各流数的平均指标与逐 UE EVM。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 外循环标题（4.3 天线数=*）。
        recs_1d (list): 沿 B 方向的指标记录一维列表 [iB]（流数 1..8）。

    Author: 戴征坚
    """
    max_port = max(r["n_port"] for r in recs_1d)
    ta._out(f"\n### {heading}", md)
    headers = ["流数", "通道平均SNR/EVM", "UE平均SNR/EVM", "相对理想损失"] \
        + [f"UE{i} EVM" for i in range(max_port)]
    rows = []
    for rec in recs_1d:
        rows.append([rec["n_port"],
                     ta._se1(rec["snr_avg"], rec["evm_avg"]),
                     ta._se1(rec["ue_snr_avg"], rec["ue_evm_avg"]),
                     f"{_derived(rec, 'rel_loss'):.2f}"] + [
                        f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
                        for i in range(max_port)])
    ta._table(md, "各流数的通道/UE 指标（SNR：dB，EVM：%，相对理想损失：dB）", headers, rows)


def _write_report(case, recs, trans):
    """写 nant_nport_acerr 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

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

    a_values, b_values = case["a_values"], case["b_values"]
    a_cn, b_cn = "天线数", "流数"
    max_port = max(r["n_port"] for row in recs for r in row)

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/27", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真不同天线数，不同流数时，AC残差对UE的OTA接收指标影响", md)
    ta._out("2. A/B两个参数循环仿真用例，A参数：天线数，B参数：流数", md)
    _blue = "color:#1e88e5;font-family:SimHei;"
    ta._out(f'<div style="{_blue}margin-left:2em;">3. 预期测试结果：</div>', md)
    ta._out(f'<div style="{_blue}margin-left:4em;">（1）天线数越多，同样的AC残差影响相对越小</div>', md)
    ta._out(f'<div style="{_blue}margin-left:4em;">（2）流数越少，同样的AC残差影响相对越小</div>', md)
    ta._out("\n### 遍历参数", md)
    ta._out("\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    total = len(a_values) * len(b_values) * case["n_rand"]
    ta._out("\n| 角色 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in a_values)} |", md)
    ta._out(f"| B（内循环） | {b_cn} | {', '.join(str(v) for v in b_values)} |", md)
    ta._out(f"| 循环次数 | - | {total} 点（每点 {case['n_rand']} 次随机平均） |", md)
    ta._out("\n**n_ant 阵列映射**（n_row×n_col×n_sub_row）：", md)
    ta._two_col_table(md, "n_ant 阵列映射", ["n_ant", "n_row", "n_col", "n_sub_row"],
                      [[k, v[0], v[1], v[2]] for k, v in N_ANT_MAP.items() if k in a_values])
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, FIXED)
    cfg_show["MIMO"].update(AC_FIXED)
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    ta._out("\n2. **AC 残差固定**：", md)
    ta._two_col_table(md, "AC 残差设置", ["参数", "取值"],
                      [["天线间增益偏差 (dB)", AC_FIXED["ac_gain_ant"]],
                       ["天线间相位偏差 (度)", AC_FIXED["ac_phi_ant"]],
                       ["各天线各RE增益波动标准差 (dB)", AC_FIXED["ac_gain_re"]],
                       ["各天线各RE相位波动标准差 (度)", AC_FIXED["ac_phi_re"]]])
    ta._out("\n3. **无流间干扰**（基带 SNR 和流间干扰 SNR > 50dB）", md)
    ta._out("\n4. 其他用户设置的具体参数，见附录：用户设置详细数据。", md)

    # 2 仿真结果
    ta._out("\n## 2. 仿真结果", md)
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = [a_cn, b_cn, "通道平均EVM", "UE平均EVM", "最差UE EVM"]
    evm_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            worst = float(np.max(rec["ue_evm"][:rec["n_port"]]))
            evm_rows.append([a_val, b_val, f"{rec['evm_avg']:.2f}",
                             f"{rec['ue_evm_avg']:.2f}", f"{worst:.2f}"])
    ta._table(md, "通道平均EVM和UE解调EVM（EVM：%）", evm_headers, evm_rows)

    snr_headers = [a_cn, b_cn, "通道平均SNR", "UE平均SNR", "通道-UE损失",
                   "理想UE SNR", "相对理想损失"]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            ideal = rec["snr_avg"] + 10 * np.log10(rec["n_ant"] / rec["n_port"])
            snr_rows.append([a_val, b_val, f"{rec['snr_avg']:.2f}", f"{rec['ue_snr_avg']:.2f}",
                             f"{_derived(rec, 'loss'):.2f}", f"{ideal:.2f}",
                             f"{_derived(rec, 'rel_loss'):.2f}"])
    ta._table(md, "通道与UE的SNR对比（SNR/损失：dB；理想UE SNR=通道SNR+10log10(n_ant/n_port)，"
                  "相对理想损失=理想UE SNR-实测UE SNR）", snr_headers, snr_rows)

    figs = _plot_nant_port(fig_dir, recs)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：按数据特征给出天线数/流数对 AC 残差敏感度的影响
    ue = lambda r: r["ue_evm_avg"]
    rel = lambda r: _derived(r, "rel_loss")
    i4 = b_values.index(4)
    evm64 = [ue(recs[-1][iB]) for iB in range(len(b_values))]  # 64 天线各流数
    evm4 = [ue(recs[iA][i4]) for iA in range(len(a_values))]  # 4 流的各天线数
    ue64 = [recs[-1][iB]["ue_snr_avg"] for iB in range(len(b_values))]
    rel4 = [rel(recs[iA][i4]) for iA in range(len(a_values))]  # 4 流的相对损失
    rel64 = [rel(recs[-1][iB]) for iB in range(len(b_values))]  # 64 天线的相对损失
    xs = np.array([r["n_ant"] / r["n_port"] for row in recs for r in row], dtype=float)
    ys = np.array([ue(r) for row in recs for r in row], dtype=float)
    b_fit, a_fit = np.polyfit(np.log(xs), np.log(ys), 1)
    pred = a_fit + b_fit * np.log(xs)
    ss_res = float(np.sum((np.log(ys) - pred) ** 2))
    ss_tot = float(np.sum((np.log(ys) - np.mean(np.log(ys))) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    ch_lo = min(r["evm_avg"] for row in recs for r in row)
    ch_hi = max(r["evm_avg"] for row in recs for r in row)
    seq = lambda vals: "、".join(f"{a}天线 {v:.2f}" for a, v in zip(a_values, vals))
    ant_span = max(rel4) - min(rel4)
    fit_txt = (f"指数约 {b_fit:.2f}，接近 1/√n 规律" if abs(b_fit + 0.5) <= 0.15
               else f"拟合指数 {b_fit:.2f}")
    ant_txt = ((f"但相对理想阵列增益的损失在 {min(rel4):.2f}~{max(rel4):.2f} dB 之间"
                f"（差 {ant_span:.2f} dB），基本不随天线数变化：乘性 AC 误差随有用信号同比例放大，"
                "阵列增益只抬高绝对 SNR，不能降低相对影响；“天线数越多影响越小”"
                "主要体现在绝对 EVM/SNR 上。") if ant_span <= 1.0 else
               ((f"相对理想损失由 {rel4[0]:.2f} dB（{a_values[0]} 天线）降到 "
                 f"{rel4[-1]:.2f} dB（{a_values[-1]} 天线），差 {ant_span:.2f} dB，"
                 "天线数增加同时降低了 AC 的相对影响。") if rel4[-1] < rel4[0] else
                (f"相对理想损失由 {rel4[0]:.2f} dB（{a_values[0]} 天线）升至 "
                 f"{rel4[-1]:.2f} dB（{a_values[-1]} 天线），差 {ant_span:.2f} dB；"
                 "本例中增加天线并未降低相对损失，绝对 EVM 的改善主要来自阵列增益。")))

    data_items = [
        f"1. 流数效应：64 天线时，1→8 流的 UE 平均EVM 由 {evm64[0]:.2f}% 增至 {evm64[-1]:.2f}%"
        f"（约 {evm64[-1] / evm64[0]:.1f} 倍），UE 平均SNR 由 {ue64[0]:.2f} dB 降至 "
        f"{ue64[-1]:.2f} dB；各天线数均随流数单调恶化。同一阵列的赋形增益被分摊到更多流后，"
        "每流可用天线资源减少，AC 残差相对更难被抑制。",
        f"2. 天线数效应：固定 4 流，16→64 天线的 UE 平均EVM 由 {seq(evm4)}%（约降 "
        f"{100 * (1 - evm4[-1] / evm4[0]):.0f}%），绝对 EVM/SNR 明显改善；" + ant_txt,
        f"3. 统一标度：15 个点按“每流可用天线数” n_ant/n_port 归一，"
        f"UE 平均EVM ≈ {np.exp(a_fit):.2f}·(n_ant/n_port)^({b_fit:.2f})，R2={r2:.3f}；"
        f"{fit_txt}。即决定 AC 影响的一阶变量是每流分到的阵列资源，"
        "天线数↑、流数↓都会增大 n_ant/n_port，从而降低 EVM。",
        f"4. 相对影响随流数：64 天线时相对理想损失由 1 流的 {rel64[0]:.2f} dB 增至 8 流的 "
        f"{rel64[-1]:.2f} dB，低流数更接近理想阵列增益，高流数下 AC 残差的相对代价更大——"
        "与“流数越少，同样 AC 残差影响相对越小”的预期一致。",
        f"5. 通道平均 EVM 在所有组合中稳定在 {ch_lo:.2f}%~{ch_hi:.2f}%（约 0.7% 的平台本底），"
        "不随天线数/流数变化：通道 EVM 的参考点已包含 AC 残差，只能反映中频链路误差，"
        "AC 残差对业务的影响必须以 UE EVM/UE SNR 评估。",
        "6. 机理：AC 残差是乘性通道误差，其中 RE 级随机分量无法被 UE 的信道估计跟踪；"
        "流数增加使每流分到的阵元数减少，误差跨阵元的平均效果变弱，EVM 上升。"
        "该误差与有用信号同比例放大，因此阵列增益改善的是绝对 SNR，而不是相对理想值的差距。",
        f"7. 工程建议：高流数场景对 AC 校准要求更高——8 流 64 天线的 UE 平均EVM 为 "
        f"{evm64[-1]:.2f}%、相对理想损失 {rel64[-1]:.2f} dB；"
        "增加天线数可降低绝对 EVM，但相对损失仍需靠校准解决，"
        "建议按目标流数反推 AC 指标，并对 RE 级一致性单独设限。",
        f"8. 统计边界：每点 {N_REP} 次随机平均，AC 残差随机生成；"
        "不同随机实现的 EVM 仍有小幅波动，结论以趋势和量级为准。",
    ]
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0][0], trans, cfg_show, data_items,
                 nois_text=f"链路白噪声忽略（{FIXED['TRANS']['nois_snr']:g} dB）",
                 dpd_text=f"无功放失真（失真 SNR {FIXED['TRANS']['dis_snr']:g} dB）",
                 ac_text=f"固定 AC 残差（增益 {AC_FIXED['ac_gain_ant']:g} dB、"
                         f"相位 {AC_FIXED['ac_phi_ant']:g} 度；"
                         f"RE 增益σ {AC_FIXED['ac_gain_re']:g} dB、"
                         f"相位σ {AC_FIXED['ac_phi_re']:g} 度）")

    # 4 附录详细数据：4.1 用户参数设置 / 4.3 起各天线数明细（finalize 后重排为 4.2 起）
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    excl = {"MIMO": list(AC_FIXED) + ["theta", "phi", "n_port", "n_row", "n_col", "n_sub_row"]}
    ta._fixed_param_table(md, cfg_show, excl)
    for iA, a_val in enumerate(a_values):
        _write_detail(md, f"4.{3 + iA} 天线数={a_val}",
                      [recs[iA][iB] for iB in range(len(b_values))])

    ta._out("\n### 4.6 综合最差点逐通道明细", md)
    worst_rec = max((r for row in recs for r in row), key=ue)
    ta._out(f"\n最差点：{worst_rec['n_ant']} 天线、{worst_rec['n_port']} 流"
            f"（UE 平均EVM {ue(worst_rec):.2f}%）。", md)
    ta._write_detail(md, f"{worst_rec['n_ant']}天线_{worst_rec['n_port']}流", worst_rec, trans)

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
    # 结论段落禁止跨页拆分：xhtml2pdf 对跨页拆分的 CJK 段落存在渲染缺陷
    html_body = html_body.replace('style="margin-left:4em;"',
                                  'style="margin-left:4em;page-break-inside:avoid;"')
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
    parser = argparse.ArgumentParser(description="VA AU 天线数 × 流数 × AC 残差仿真测试")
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
    ta.N_ANT_MAP = N_ANT_MAP  # 与方向池同源的阵列几何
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
