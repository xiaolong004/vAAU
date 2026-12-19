"""
功能：VA AU AC 残差仿真测试（acerr）
依据：GUI 用例「各类AC残差变化对业务影响联合仿真」（与 test_all TC-15 一致）
主体：固定 4 流、64 天线（8×8×3），仅叠加 AC 残差（CFR/DPD/白噪声旁路）；
      流程1 单参数遍历（4 组×5 点）、流程2 天线级双循环（5×5）、
      流程3 RE 级双循环（5×5）、流程4 四参数同时变化（无AC + 5 档 = 6 点），共 76 点；
      每个遍历点做 5 次随机平均（AC 残差随机生成）
实现：
  1. 复用 test_all.py 的链路执行与指标计算（run_one_combo / avg_recs）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据）
  3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.pdf / .html（无 .md、无子目录、无 figs）
用法：
  py -3 GUI/simu_case/acerr.py                # 运行用例并生成报告、图与 PDF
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
import direction_detect as dd  # simu 目录在 sys.path（提供 64 天线准正交方向池）
# endregion

# region 全局参数
CASE_ID = "TC-15"
CASE_NAME = "各类AC残差变化对业务影响联合仿真"  # str，GUI 中文选项名（报告文件名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
N_PORT = 4  # int，固定流数
N_ROW, N_SUB_ROW, N_COL = 8, 3, 8  # int，阵列固定参数（192 阵元/64 通道）
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
GAIN_ANT_VALS = [0.125, 0.25, 0.5, 1.0, 2.0]  # 天线间增益偏差 (dB)
PHI_ANT_VALS = [0.65, 1.25, 2.5, 5.0, 10.0]  # 天线间相位偏差 (度)
GAIN_RE_VALS = [0.125, 0.25, 0.5, 1.0, 2.0]  # RE 级增益波动标准差 (dB)
PHI_RE_VALS = [0.65, 1.25, 2.5, 5.0, 10.0]  # RE 级相位波动标准差 (度)
N_REP = 5  # int，每个遍历点的随机平均次数
FLOW1_DEFS = [  # 流程1：单参数遍历（其余 AC 参数为 0）
    ("ac_gain_ant", "天线间增益偏差", "dB", GAIN_ANT_VALS),
    ("ac_phi_ant", "天线间相位偏差", "度", PHI_ANT_VALS),
    ("ac_gain_re", "各天线各RE增益波动标准差", "dB", GAIN_RE_VALS),
    ("ac_phi_re", "各天线各RE相位波动标准差", "度", PHI_RE_VALS),
]
AC_KEYS = ("ac_gain_ant", "ac_phi_ant", "ac_gain_re", "ac_phi_re")  # 四个 AC 残差参数
_DIRS = [dd.DIR_POOLS[64][i] for i in ta.dir_idx(N_PORT)]  # 4 流方向（64 天线方向池）
FIXED = {  # 固定配置：仅保留 AC 残差
    "MIMO": {"n_port": N_PORT, "n_row": N_ROW, "n_sub_row": N_SUB_ROW, "n_col": N_COL,
             "theta": [d[0] for d in _DIRS], "phi": [d[1] for d in _DIRS]},
    "TRANS": {"cfr_gate": 0.0, "dis_snr": 70.0, "nois_snr": 50.0},
}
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
    """构造 GUI「各类AC残差变化对业务影响联合仿真」用例（与 test_all TC-15 一致）。

    Returns:
        case (dict): 用例注册表条目（无 A/B 遍历，与 base 一致）。

    Author: 戴征坚
    """
    return dict(
        id=CASE_ID, name=CASE_NAME, dir="15_acerr", batch=6,
        desc="AC 残差四个参数对 UE OTA 接收 EVM 的影响",
        a=None, b=None, n_rand=N_REP, fixed=FIXED,
        sec12_title="默认参数的测试效果",
        sec12_items=[
            "1. 默认参数 AAU 链路仅添加AC残差。即：数字位宽足够，CFR 旁路，"
            "功放无失真，无白噪声，硬件链路理想",
            "2. 4流配置，64天线，无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            "3. 流程1 单参数遍历：天线间增益 [0.125,0.25,0.5,1,2] dB、天线间相位 "
            "[0.65,1.25,2.5,5,10] 度、RE增益 [0.125,0.25,0.5,1,2] dB、"
            "RE相位 [0.65,1.25,2.5,5,10] 度（每次仅一个参数非零）",
            "4. 流程2 天线级双循环：天线间增益×天线间相位（5×5）；"
            "流程3 RE级双循环：RE增益×RE相位（5×5）",
            "5. 流程4 四参数同时变化：无AC + 5 档（四参数取同档位），共 6 点",
            f"6. 每个遍历点做 {N_REP} 次随机平均（AC 残差随机生成），以降低统计偏差",
        ],
    )


def _ac(**kw):
    """构造 AC 参数字典：未指定的三项置 0。

    Args:
        kw (dict): AC 参数名与取值，如 ac_gain_ant=0.5。

    Returns:
        ac (dict): 四个 AC 参数的完整取值。

    Author: 戴征坚
    """
    out = {k: 0.0 for k in AC_KEYS}
    out.update({k: float(v) for k, v in kw.items()})
    return out


def _run_point(ac: dict, seed: int, pool):
    """运行一个 AC 组合点：N_REP 次随机平均。

    Args:
        ac (dict): 四个 AC 参数的取值。
        seed (int): 本点的随机种子基数。
        pool (ProcessPoolExecutor | None): CFR 并行进程池。

    Returns:
        rec (dict): 平均后的指标记录。

    Author: 戴征坚
    """
    reps = []
    for rep in range(N_REP):
        cfg = copy.deepcopy(ta.BASELINE)
        ta._apply_fixed(cfg, FIXED)
        cfg["MIMO"].update(ac)
        np.random.seed((seed + rep) % 2**32)
        reps.append(ta.run_one_combo(cfg, pool))
    return ta.avg_recs(reps)


def _run_all(jobs):
    """按流程1~4执行全部仿真点。

    Args:
        jobs (int): 并行进程数。

    Returns:
        flow1 (list[dict]): 单参数遍历 [{key, cn, unit, vals, recs}]。
        flow2 (list[list[dict]]): 天线级双循环记录 [iGain][iPhi]。
        flow3 (list[list[dict]]): RE级双循环记录 [iGain][iPhi]。
        flow4 (list[tuple[str, dict, dict]]): 四参数同时变化 [(名称, ac, rec)]。
        trans (dict): 叠加固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    base = ta.run_seed()

    flow1 = []
    for f, (key, cn, unit, vals) in enumerate(FLOW1_DEFS, 1):
        recs = []
        for i, v in enumerate(vals):
            rec = _run_point(_ac(**{key: v}), base + 1000 * f + 10 * i, pool)
            recs.append(rec)
            print(f"[{CASE_ID}] 流程1 {cn}={v:g} 完成，UE 平均 EVM {rec['ue_evm_avg']:.2f}%，"
                  f"耗时 {time.time() - t0:.0f}s", flush=True)
        flow1.append({"key": key, "cn": cn, "unit": unit, "vals": vals, "recs": recs})

    flow2 = []
    for i, g in enumerate(GAIN_ANT_VALS):
        row = []
        for j, p in enumerate(PHI_ANT_VALS):
            rec = _run_point(_ac(ac_gain_ant=g, ac_phi_ant=p), base + 5000 + 100 * i + 10 * j, pool)
            row.append(rec)
            print(f"[{CASE_ID}] 流程2 增益={g:g}dB_相位={p:g}度 完成，"
                  f"UE 平均 EVM {rec['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s", flush=True)
        flow2.append(row)

    flow3 = []
    for i, g in enumerate(GAIN_RE_VALS):
        row = []
        for j, p in enumerate(PHI_RE_VALS):
            rec = _run_point(_ac(ac_gain_re=g, ac_phi_re=p), base + 6000 + 100 * i + 10 * j, pool)
            row.append(rec)
            print(f"[{CASE_ID}] 流程3 RE增益={g:g}dB_RE相位={p:g}度 完成，"
                  f"UE 平均 EVM {rec['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s", flush=True)
        flow3.append(row)

    flow4 = [("无AC", _ac(), _run_point(_ac(), base + 7000, pool))]
    print(f"[{CASE_ID}] 流程4 无AC 完成，UE 平均 EVM {flow4[0][2]['ue_evm_avg']:.2f}%，"
          f"耗时 {time.time() - t0:.0f}s", flush=True)
    for k in range(5):
        ac = _ac(ac_gain_ant=GAIN_ANT_VALS[k], ac_phi_ant=PHI_ANT_VALS[k],
                 ac_gain_re=GAIN_RE_VALS[k], ac_phi_re=PHI_RE_VALS[k])
        rec = _run_point(ac, base + 7100 + 10 * k, pool)
        flow4.append((f"档位{k + 1}", ac, rec))
        print(f"[{CASE_ID}] 流程4 档位{k + 1} 完成，UE 平均 EVM {rec['ue_evm_avg']:.2f}%，"
              f"耗时 {time.time() - t0:.0f}s", flush=True)

    if pool is not None:
        pool.shutdown()
    trans = copy.deepcopy(ta.BASELINE["TRANS"])
    for key, value in FIXED.get("TRANS", {}).items():
        trans[key] = value
    return flow1, flow2, flow3, flow4, trans


def _plot_flow1(path: Path, flow1: list):
    """流程1 四参数单变量扫频：2×2 子图，通道平均与 UE 平均 EVM。

    Args:
        path (Path): 保存路径。
        flow1 (list[dict]): 单参数遍历记录。

    Author: 戴征坚
    """
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    for ax, d in zip(axs.ravel(), flow1):
        xs = d["vals"]
        ax.plot(xs, [r["evm_avg"] for r in d["recs"]], "k--o", label="通道平均")
        ax.plot(xs, [r["ue_evm_avg"] for r in d["recs"]], "-s", color="#1e88e5", label="UE平均")
        ax.set_xlabel(f"{d['cn']} ({d['unit']})"), ax.set_ylabel("EVM (%)")
        ax.set_title(d["cn"]), ax.grid(True), ax.legend(fontsize=8)
    fig.suptitle("流程1：各 AC 残差参数单独变化的 EVM")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_grid(path: Path, xs: list, ys: list, vals: list, xlabel: str, ylabel: str, title: str):
    """双循环 UE 平均 EVM 热图（行=ys，列=xs，格内标注数值）。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值。
        ys (list): 纵轴取值。
        vals (list[list[float]]): EVM 网格 [len(ys)][len(xs)]。
        xlabel (str): 横轴说明。
        ylabel (str): 纵轴说明。
        title (str): 图标题。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    im = ax.imshow(vals, origin="lower", aspect="auto", cmap="YlOrRd",
                   extent=(-0.5, len(xs) - 0.5, -0.5, len(ys) - 0.5))
    ax.set_xticks(range(len(xs))), ax.set_xticklabels([f"{v:g}" for v in xs])
    ax.set_yticks(range(len(ys))), ax.set_yticklabels([f"{v:g}" for v in ys])
    for i in range(len(ys)):
        for j in range(len(xs)):
            ax.text(j, i, f"{vals[i][j]:.2f}", ha="center", va="center", fontsize=8,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
    ax.set_xlabel(xlabel), ax.set_ylabel(ylabel), ax.set_title(title)
    fig.colorbar(im, ax=ax, label="UE 平均EVM (%)")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_flow4(path: Path, flow4: list):
    """流程4 四参数同时变化：通道平均与 UE 平均 EVM 柱状图。

    Args:
        path (Path): 保存路径。
        flow4 (list[tuple[str, dict, dict]]): 四参数组合与记录。

    Author: 戴征坚
    """
    labels = [x[0] for x in flow4]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.bar(x - w / 2, [r["evm_avg"] for _, _, r in flow4], w, label="通道平均")
    ax.bar(x + w / 2, [r["ue_evm_avg"] for _, _, r in flow4], w, label="UE平均")
    ax.set_xticks(x), ax.set_xticklabels(labels)
    ax.set_xlabel("AC 残差组合"), ax.set_ylabel("EVM (%)")
    ax.set_title("流程4：四参数同时变化的 EVM"), ax.grid(True, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_ac(fig_dir: Path, flow1: list, flow2: list, flow3: list, flow4: list):
    """绘制流程1~4 的影响图与两张空间功率热图。

    Args:
        fig_dir (Path): 图片目录。
        flow1 (list[dict]): 单参数遍历记录。
        flow2 (list[list[dict]]): 天线级双循环记录。
        flow3 (list[list[dict]]): RE级双循环记录。
        flow4 (list[tuple[str, dict, dict]]): 四参数同时变化记录。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    figs = []
    _plot_flow1(fig_dir / "flow1_sweep.png", flow1)
    figs.append(("flow1_sweep.png", "流程1：四个 AC 残差参数单独变化的通道/UE 平均EVM"))

    g2 = [[r["ue_evm_avg"] for r in row] for row in flow2]
    _plot_grid(fig_dir / "flow2_grid.png", PHI_ANT_VALS, GAIN_ANT_VALS, g2,
               "天线间相位偏差 (度)", "天线间增益偏差 (dB)",
               "流程2：天线级 AC 残差的 UE 平均EVM")
    figs.append(("flow2_grid.png", "流程2：天线级 AC 残差双循环的 UE 平均EVM 热图"))

    g3 = [[r["ue_evm_avg"] for r in row] for row in flow3]
    _plot_grid(fig_dir / "flow3_grid.png", PHI_RE_VALS, GAIN_RE_VALS, g3,
               "RE 相位波动标准差 (度)", "RE 增益波动标准差 (dB)",
               "流程3：RE 级 AC 残差的 UE 平均EVM")
    figs.append(("flow3_grid.png", "流程3：RE 级 AC 残差双循环的 UE 平均EVM 热图"))

    _plot_flow4(fig_dir / "flow4_bar.png", flow4)
    figs.append(("flow4_bar.png", "流程4：四参数同时变化时的通道/UE 平均EVM"))

    sp0 = ta.plot_spatial_power(fig_dir, flow4[0][2], "spatial_noac.png")
    if sp0 is not None:
        figs.append((sp0[0], "无 AC 残差：波束赋形后空间功率 2D 热图"))
    i_worst = max(range(1, len(flow4)), key=lambda k: flow4[k][2]["ue_evm_avg"])
    sp1 = ta.plot_spatial_power(fig_dir, flow4[i_worst][2], "spatial_worst.png")
    if sp1 is not None:
        figs.append((sp1[0], f"四参数同时取“{flow4[i_worst][0]}”：波束赋形后空间功率 2D 热图"))
    return figs


def _hw_setting_table(md, trans: dict):
    """传导硬件设置两列表（AC 残差为测试变量，不在本表展示）。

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


def _write_report(case, data, trans):
    """写 acerr 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        data (tuple): (flow1, flow2, flow3, flow4)。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    flow1, flow2, flow3, flow4 = data
    case_dir = REPORT_ROOT
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/27", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真多流场景下，不同AC残差时，对UE的OTA接收的影响", md)
    ta._out("2. 轮训AC残差中4个参数变化对业务的影响仿真：通道级的增益、相位，"
            "RE级的增益、相位", md)
    _blue = "color:#1e88e5;font-family:SimHei;"
    ta._out(f'<div style="{_blue}margin-left:2em;">3. 预期测试结果：AC残差越大，'
            '对UE的接收EVM影响越大</div>', md)
    ta._out("\n### 遍历参数", md)
    ta._out("\n> 本用例无界面参数A/B，流程1~4 由脚本固定执行", md)
    total = sum(len(d["vals"]) for d in flow1) + len(flow2) * len(flow2[0]) \
        + len(flow3) * len(flow3[0]) + len(flow4)
    ta._out("\n| 流程 | 中文说明 | 点数 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| 流程1 | 单参数遍历（4 个 AC 参数各 5 点） | "
            f"{sum(len(d['vals']) for d in flow1)} |", md)
    ta._out(f"| 流程2 | 天线级双循环（增益×相位） | {len(flow2) * len(flow2[0])} |", md)
    ta._out(f"| 流程3 | RE级双循环（增益×相位） | {len(flow3) * len(flow3[0])} |", md)
    ta._out(f"| 流程4 | 四参数同时变化（无AC + 5 档） | {len(flow4)} |", md)
    ta._out(f"| 合计 | 每点 {N_REP} 次随机平均 | {total} 点 |", md)
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, FIXED)
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    ta._out(f"\n2. **阵列参数固定**（{N_ROW}×{N_COL}×{N_SUB_ROW}，"
            f"{N_ROW * N_COL * N_SUB_ROW} 阵元/{N_ROW * N_COL} 通道，4 流）：", md)
    ta._out("\n3. **无流间干扰**（基带 SNR 和流间干扰 SNR > 50dB）", md)
    ta._out("\n4. AC 残差四个参数的遍历取值见第 2 章各流程表；"
            "其他用户设置的具体参数见附录 4.1。", md)

    # 2 仿真结果
    ta._out("\n## 2. 仿真结果", md)
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    headers = ["AC残差参数", "取值", "通道平均EVM", "UE平均EVM", "通道平均SNR", "UE平均SNR"]
    rows = []
    for d in flow1:
        for v, rec in zip(d["vals"], d["recs"]):
            rows.append([d["cn"], f"{v:g}", f"{rec['evm_avg']:.2f}", f"{rec['ue_evm_avg']:.2f}",
                         f"{rec['snr_avg']:.2f}", f"{rec['ue_snr_avg']:.2f}"])
    ta._table(md, "流程1 单参数遍历（EVM：%，SNR：dB；增益类参数单位 dB，相位类参数单位 度）",
              headers, rows)

    headers2 = ["天线间增益偏差 \\ 天线间相位偏差"] + [f"{p:g}" for p in PHI_ANT_VALS]
    rows2 = [[f"{g:g}"] + [f"{flow2[i][j]['ue_evm_avg']:.2f}" for j in range(len(PHI_ANT_VALS))]
             for i, g in enumerate(GAIN_ANT_VALS)]
    ta._table(md, "流程2 天线级 AC 残差双循环：UE 平均EVM（EVM：%；行=增益偏差 dB，列=相位偏差 度）",
              headers2, rows2)

    headers3 = ["RE增益波动标准差 \\ RE相位波动标准差"] + [f"{p:g}" for p in PHI_RE_VALS]
    rows3 = [[f"{g:g}"] + [f"{flow3[i][j]['ue_evm_avg']:.2f}" for j in range(len(PHI_RE_VALS))]
             for i, g in enumerate(GAIN_RE_VALS)]
    ta._table(md, "流程3 RE 级 AC 残差双循环：UE 平均EVM（EVM：%；行=增益标准差 dB，列=相位标准差 度）",
              headers3, rows3)

    headers4 = ["组合", "天线增益偏差", "天线相位偏差", "RE增益标准差", "RE相位标准差",
                "通道平均EVM", "UE平均EVM", "通道平均SNR", "UE平均SNR"]
    rows4 = []
    for name, ac, rec in flow4:
        rows4.append([name, f"{ac['ac_gain_ant']:g}", f"{ac['ac_phi_ant']:g}",
                      f"{ac['ac_gain_re']:g}", f"{ac['ac_phi_re']:g}",
                      f"{rec['evm_avg']:.2f}", f"{rec['ue_evm_avg']:.2f}",
                      f"{rec['snr_avg']:.2f}", f"{rec['ue_snr_avg']:.2f}"])
    ta._table(md, "流程4 四参数同时变化（EVM：%，SNR：dB；增益单位 dB，相位单位 度）",
              headers4, rows4)

    figs = _plot_ac(fig_dir, flow1, flow2, flow3, flow4)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：按数据特征给出 AC 残差灵敏度、门限、叠加性与工程建议
    ue = lambda r: r["ue_evm_avg"]
    e0 = ue(flow4[0][2])
    spans = []
    for d in flow1:
        y0, y1 = ue(d["recs"][0]), ue(d["recs"][-1])
        spans.append({"key": d["key"], "cn": d["cn"], "v0": d["vals"][0], "v1": d["vals"][-1],
                      "y0": y0, "y1": y1, "span": y1 - y0})
    ranked = sorted(spans, key=lambda t: -t["span"])
    rank_txt = "、".join(f"{t['cn']}（{t['y0']:.2f}%→{t['y1']:.2f}%，+{t['span']:.2f}%）"
                        for t in ranked)
    ant_keys = {"ac_gain_ant", "ac_phi_ant"}
    ant_span = max(t["span"] for t in spans if t["key"] in ant_keys)
    re_span = max(t["span"] for t in spans if t["key"] not in ant_keys)
    qams = [("64QAM", 8.0), ("256QAM", 3.5), ("1024QAM", 2.5)]

    def _max_ok(d, th):
        ok = [v for v, r in zip(d["vals"], d["recs"]) if ue(r) <= th]
        return max(ok) if ok else None

    tol_lines = []
    for d in flow1:
        segs = []
        for name, th in qams:
            v = _max_ok(d, th)
            segs.append(f"{name}(≤{th:g}%) " + (f"≤{v:g}" if v is not None else "遍历范围内均不满足"))
        tol_lines.append(f"（{len(tol_lines) + 1}）{d['cn']}：" + "，".join(segs))
    w2 = max(((i, j) for i in range(len(GAIN_ANT_VALS)) for j in range(len(PHI_ANT_VALS))),
             key=lambda ij: ue(flow2[ij[0]][ij[1]]))
    w3 = max(((i, j) for i in range(len(GAIN_RE_VALS)) for j in range(len(PHI_RE_VALS))),
             key=lambda ij: ue(flow3[ij[0]][ij[1]]))
    pred, meas = [], []
    for k in range(1, len(flow4)):
        acc = e0 ** 2
        for d in flow1:
            acc += max(ue(d["recs"][k - 1]) ** 2 - e0 ** 2, 0.0)
        pred.append(float(np.sqrt(acc)))
        meas.append(ue(flow4[k][2]))
    dev_max = max(abs(p - m) for p, m in zip(pred, meas))
    i_worst = max(range(1, len(flow4)), key=lambda k: ue(flow4[k][2]))

    data_items = [
        "1. 四个 AC 参数的灵敏度排序（取值从小到大，UE 平均EVM）：" + rank_txt
        + f"。其中 RE 级最大增量约 {re_span:.2f}%，天线级约 {ant_span:.2f}%；"
        + ("RE 级随机残差比天线级静态残差更敏感。" if re_span >= ant_span
           else "本例中天线级静态残差的影响反而更大。"),
        "2. 天线级（通道级）静态偏差是频域固定的：UE 可用 DMRS 做逐 RE 信道估计并均衡，"
        "固定增益/相位偏差会部分被有效信道吸收，主要表现为波束方向图变化与流间泄漏；"
        f"实测 UE 平均EVM 从 {e0:.2f}% 增至 {max(ue(x['recs'][-1]) for x in flow1 if x['key'] in ant_keys):.2f}%"
        "（取天线增益/相位各自最大档的较大值）。",
        "3. RE 级偏差逐 RE 随机，信道估计难以跟踪，直接体现为误差向量；"
        f"实测 UE 平均EVM 从 {e0:.2f}% 增至 "
        f"{max(ue(x['recs'][-1]) for x in flow1 if x['key'] not in ant_keys):.2f}%。"
        "因此 AC 校准的重点应放在频域（RE 级）的幅度/相位一致性，而不是只看通道级静态偏差。",
        "4. 按 UE 平均EVM 满足调制阶数门限，单参数在实测遍历范围内的最大可容忍值：",
        *tol_lines,
        f"5. 双循环最坏点：天线级为（增益 {GAIN_ANT_VALS[w2[0]]:g} dB，相位 "
        f"{PHI_ANT_VALS[w2[1]]:g} 度），UE 平均EVM {ue(flow2[w2[0]][w2[1]]):.2f}%；"
        f"RE 级为（增益 {GAIN_RE_VALS[w3[0]]:g} dB，相位 {PHI_RE_VALS[w3[1]]:g} 度），"
        f"UE 平均EVM {ue(flow3[w3[0]][w3[1]]):.2f}%。",
        "6. 口径说明：通道 EVM 以中频链路输入（已含 AC 残差）为参考，只反映中频链路本底，"
        "因此本用例中通道 EVM 基本不随 AC 残差变化（约 0.7%）；"
        "AC 残差对 OTA 接收的影响应以 UE EVM/UE SNR 为准。",
        "7. 流程4 四参数同时变化时，实测与“各分量按功率独立叠加”的预测（"
        + "、".join(f"{m:.2f}%" for m in meas) + " vs "
        + "、".join(f"{p:.2f}%" for p in pred) + f"）最大偏差 {dev_max:.2f} 个百分点，"
        "说明不同 AC 残差在功率域近似独立叠加，可按分项 EVM 预算做指标分解。",
        f"8. 空间热图对比（无 AC 与“{flow4[i_worst][0]}”）用于观察 AC 残差对波束形状的影响："
        "AC 残差是通道级误差，评估时不能只看单通道 EVM，还应结合空间功率图与多流隔离。",
        "9. 工程建议：以 256QAM（3.5%）为约束时，可按上表反推各 AC 参数的单参数容限作为校准目标；"
        "多参数同时存在时按功率叠加预留裕量。天线级静态偏差可由整机校准矩阵补偿，"
        "RE 级随机偏差则依赖通道频响一致性设计，二者应分别设定校准与设计指标。",
    ]
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, flow4[0][2], trans, cfg_show, data_items,
                 nois_text=f"链路白噪声忽略（{FIXED['TRANS']['nois_snr']:g} dB）",
                 dpd_text=f"无功放失真（失真 SNR {FIXED['TRANS']['dis_snr']:g} dB）",
                 ac_text="AC 残差遍历（天线级增益/相位、RE 级增益/相位）")

    # 4 附录详细数据：4.1 用户参数设置 / 4.3 起各流程明细（finalize 后重排为 4.2 起）
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    excl = {"MIMO": list(AC_KEYS)}  # AC 参数为遍历变量，不在固定参数表中展示
    ta._fixed_param_table(md, cfg_show, excl)

    ta._out("\n### 4.3 流程1 单参数遍历明细", md)
    for d in flow1:
        rows = [[f"{v:g}", ta._se1(rec['snr_avg'], rec['evm_avg']),
                 ta._se1(rec['ue_snr_avg'], rec['ue_evm_avg'])]
                for v, rec in zip(d["vals"], d["recs"])]
        ta._table(md, f"{d['cn']}（取值单位 {d['unit']}；SNR：dB，EVM：%）",
                  ["取值", "通道平均SNR/EVM", "UE平均SNR/EVM"], rows)

    ta._out("\n### 4.4 流程2 天线级双循环明细", md)
    ta._table(md, "天线级 AC 残差（增益偏差：dB，相位偏差：度；SNR：dB，EVM：%）",
              ["增益偏差", "相位偏差", "通道平均SNR/EVM", "UE平均SNR/EVM"],
              [[f"{g:g}", f"{p:g}", ta._se1(flow2[i][j]['snr_avg'], flow2[i][j]['evm_avg']),
                ta._se1(flow2[i][j]['ue_snr_avg'], flow2[i][j]['ue_evm_avg'])]
               for i, g in enumerate(GAIN_ANT_VALS) for j, p in enumerate(PHI_ANT_VALS)])

    ta._out("\n### 4.5 流程3 RE级双循环明细", md)
    ta._table(md, "RE 级 AC 残差（增益标准差：dB，相位标准差：度；SNR：dB，EVM：%）",
              ["增益标准差", "相位标准差", "通道平均SNR/EVM", "UE平均SNR/EVM"],
              [[f"{g:g}", f"{p:g}", ta._se1(flow3[i][j]['snr_avg'], flow3[i][j]['evm_avg']),
                ta._se1(flow3[i][j]['ue_snr_avg'], flow3[i][j]['ue_evm_avg'])]
               for i, g in enumerate(GAIN_RE_VALS) for j, p in enumerate(PHI_RE_VALS)])

    ta._out("\n### 4.6 流程4 四参数同时变化明细", md)
    ta._table(md, "四参数同时变化（增益：dB，相位：度；SNR：dB，EVM：%）",
              ["组合", "天线增益", "天线相位", "RE增益", "RE相位", "通道平均SNR/EVM", "UE平均SNR/EVM"],
              [[name, f"{ac['ac_gain_ant']:g}", f"{ac['ac_phi_ant']:g}",
                f"{ac['ac_gain_re']:g}", f"{ac['ac_phi_re']:g}",
                ta._se1(rec['snr_avg'], rec['evm_avg']),
                ta._se1(rec['ue_snr_avg'], rec['ue_evm_avg'])] for name, ac, rec in flow4])

    ta._out("\n### 4.7 综合最差点逐通道明细", md)
    worst_name, worst_ac, worst_rec = max(
        [(f"流程1 {d['cn']}={v:g}", {d['key']: v}, rec)
         for d in flow1 for v, rec in zip(d["vals"], d["recs"])]
        + [(f"流程2 增益{GAIN_ANT_VALS[i]:g}dB/相位{PHI_ANT_VALS[j]:g}度",
            {"ac_gain_ant": GAIN_ANT_VALS[i], "ac_phi_ant": PHI_ANT_VALS[j]}, flow2[i][j])
           for i in range(len(GAIN_ANT_VALS)) for j in range(len(PHI_ANT_VALS))]
        + [(f"流程3 RE增益{GAIN_RE_VALS[i]:g}dB/RE相位{PHI_RE_VALS[j]:g}度",
            {"ac_gain_re": GAIN_RE_VALS[i], "ac_phi_re": PHI_RE_VALS[j]}, flow3[i][j])
           for i in range(len(GAIN_RE_VALS)) for j in range(len(PHI_RE_VALS))]
        + [(f"流程4 {name}", ac, rec) for name, ac, rec in flow4],
        key=lambda x: x[2]["ue_evm_avg"])
    ta._out(f"\n最差点：{worst_name}（UE 平均EVM {ue(worst_rec):.2f}%）。", md)
    ta._write_detail(md, worst_name, worst_rec, trans)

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
    parser = argparse.ArgumentParser(description="VA AU AC 残差仿真测试")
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
    ta.DIR_POOL = [dd.DIR_POOLS[64][i] for i in range(8)]  # 本用例固定 64 天线方向池
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    case = _make_case()
    t_all = time.time()
    flow1, flow2, flow3, flow4, trans = _run_all(6)
    _write_report(case, (flow1, flow2, flow3, flow4), trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
