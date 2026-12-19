"""
功能：通道间隔离对 OTA 影响的普通情况仿真（干扰 AAU 各通道随机调相）
主要流程包括：
  1. 主 AAU 与 leak_worse_case 完全一致（32T、4 流、4 方位、额定功率）
  2. 干扰 AAU 公共参数与主 AAU 相同，功率比主 AAU 低 Δ dB（Δ = 15/25/35 dB）
  3. 干扰 AAU 的 32 个天线通道各乘 exp(jθ)（幅度 1、θ 随机），破坏其空间相干性
  4. 每个 Δ 做 50 次随机试验（每次完全随机种子），统计 EVM/SNR
  5. 同一 Δ 下再算一次零相位相干干扰作为 worse_case 对比线
  6. 输出 EVM/SNR 随试验次数的散点图与 Markdown 报告
作者：戴征坚
版本号：V1.0
修改日期：2026/12/04
"""

# region 导入库
import copy
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))  # 上级目录下 lib，保证可导入 vaau_lib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib" / "dLib"))  # 上级 lib 目录下的 dLib
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 本目录，保证可导入 leak_worse_case
import leak_worse_case as lw
import vaau_lib as vlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示

REPORT_ROOT = Path(__file__).resolve().parent.parent / "测试报告"  # 仿真结果输出目录（项目根）
REPORT_STEM = "隔离度影响仿真_普通情况"  # 报告文件名（不含扩展名），图片目录为 <REPORT_STEM>_figs
# endregion

# region 全局参数
DELTA_LIST = [15, 25, 35]  # list[int]，干扰 AAU 相对主 AAU 的功率降低量 (dB)
N_TRIAL = 50  # int，每个 Δ 的随机相位试验次数
NO_INT_LABEL = "无干扰"  # str，无干扰基线标签
# endregion

_MD_STREAM = None  # 当前 md 报告文件句柄；None 表示不写文件


def _emit(line: str):
    """同时输出到控制台与 md 文件。

    Args:
        line (str): 待输出的一行文本。

    Author: 戴征坚
    """
    print(line)
    if _MD_STREAM is not None:
        _MD_STREAM.write(line + "\n")


def _table(caption: str, headers: list, rows: list):
    """按 Markdown 表格格式输出，并在表前给出表格说明（含单位）。

    Args:
        caption (str): 表格说明（含物理单位）。
        headers (list): 表头（不含单位）。
        rows (list): 数据行。

    Author: 戴征坚
    """
    _emit(f"\n{caption}\n")
    _emit("| " + " | ".join(str(h) for h in headers) + " |")
    _emit("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        _emit("| " + " | ".join(str(c) for c in row) + " |")


def _fmt_e1(v: float):
    """EVM/SNR 格式化：1 位小数，inf 显示为 inf。"""
    return "inf" if np.isinf(v) else f"{v:.1f}"


def _metrics(main: dict, sig: np.ndarray):
    """计算一组天线域信号的通道/UE 的 EVM 与 SNR。

    Args:
        main (dict): 主 AAU 链路输出（提供理想参考、OFDM/MIMO/TRANS 与发端网格）。
        sig (ndarray): 天线域中频信号 [n_ant, N]（含干扰）。

    Returns:
        rec (dict): 通道与 UE 的 EVM/SNR 指标。

    Author: 戴征坚
    """
    up = int(main["trans"]["up0"]) * int(main["trans"]["up1"])
    evm_avg, snr_avg, evm_ch = lw._ch_metrics(sig, main["dif00"], up)
    bits_rx, ue_evm, grid_rx, _ = vlib.ue_recv(main["ofdm"], main["mimo"], main["trans"],
                                               sig, grid_tx=main["grid"])
    ue_snr = [-20 * np.log10(e / 100) if e > 0 else np.inf for e in ue_evm]
    return dict(evm_avg=evm_avg, snr_avg=snr_avg, evm_ch=evm_ch,
                ue_evm=[float(e) for e in ue_evm], ue_snr=[float(s) for s in ue_snr],
                ue_evm_avg=float(np.mean(ue_evm)), ue_snr_avg=float(np.mean(ue_snr)))


def _build_interf(delta: int):
    """生成干扰 AAU 链路（功率比主 AAU 低 delta dB）。

    Args:
        delta (int): 干扰 AAU 相对主 AAU 的功率降低量 (dB)。

    Returns:
        interf (dict): 干扰 AAU 链路输出（_build_aau 返回值）。

    Author: 戴征坚
    """
    ofdm_i, mimo_i, trans_i = copy.deepcopy(lw.OFDM), copy.deepcopy(lw.MIMO), copy.deepcopy(lw.TRANS)
    trans_i["pwr_trans"] = lw.TRANS["pwr_trans"] - delta  # 中频输出功率低 delta dB
    return lw._build_aau(ofdm_i, mimo_i, trans_i, lw.SEED_INT)


def _run_group(main: dict, delta: int):
    """对一个 Δ 执行 50 次随机相位试验，并计算 worse_case 相干基线。

    Args:
        main (dict): 主 AAU 链路输出。
        delta (int): 干扰 AAU 相对主 AAU 的功率降低量 (dB)。

    Returns:
        group (dict): delta、worse（零相位相干）、trials（50 次记录，含 seeds）等。

    Author: 戴征坚
    """
    interf = _build_interf(delta)
    worse = _metrics(main, main["dif_flat"] + interf["dif_flat"])  # 零相位（相干）作为 worse_case
    n_ant = interf["dif_flat"].shape[0]
    trials = []
    for k in range(N_TRIAL):
        seed = int(np.random.SeedSequence().entropy) % (2 ** 32)  # 完全随机种子（32 位，便于记录）
        rng = np.random.default_rng(seed)
        pha = rng.uniform(0.0, 2.0 * np.pi, n_ant)  # 32 通道随机相位
        sig = main["dif_flat"] + interf["dif_flat"] * np.exp(1j * pha)[:, None]
        rec = _metrics(main, sig)
        rec["seed"], rec["trial"] = seed, k + 1
        trials.append(rec)
        print(f"[Δ={delta:g} dB] 试验 {k + 1:2d}/{N_TRIAL}：UE平均EVM {rec['ue_evm_avg']:.2f}%、"
              f"UE平均SNR {rec['ue_snr_avg']:.2f} dB", flush=True)
    return dict(delta=delta, worse=worse, trials=trials)


def _stat(vals: list):
    """返回均值、标准差、最小值、最大值。"""
    arr = np.asarray(vals, dtype=float)
    return float(np.mean(arr)), float(np.std(arr)), float(np.min(arr)), float(np.max(arr))


def _plot_groups(groups: list, fig_dir: Path):
    """绘制各 Δ 下 50 次试验的 EVM/SNR 散点，并叠加 worse_case 水平线。

    Args:
        groups (list[dict]): _run_group 的结果列表。
        fig_dir (Path): 图片目录。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 图注) 列表。

    Author: 戴征坚
    """
    figs = []
    for key, ylabel, fname, cap, log_y in (
            ("ue_evm_avg", "UE平均EVM (%)", "01_evm_trials.png", "各次随机试验的 UE 平均 EVM", True),
            ("ue_snr_avg", "UE平均SNR (dB)", "02_snr_trials.png", "各次随机试验的 UE 平均 SNR", False)):
        fig, axes = plt.subplots(1, len(groups), figsize=(5 * len(groups), 4.2))
        axes = np.atleast_1d(axes)
        for ax, g in zip(axes, groups):
            vals = [t[key] for t in g["trials"]]
            xs = np.arange(1, len(vals) + 1)
            if log_y:
                ax.semilogy(xs, vals, "o", ms=4, color="#1e88e5", label="随机相位试验")
                ax.axhline(g["worse"][key], color="#d32f2f", ls="--", lw=2, label="worse_case")
            else:
                ax.plot(xs, vals, "o", ms=4, color="#1e88e5", label="随机相位试验")
                ax.axhline(g["worse"][key], color="#d32f2f", ls="--", lw=2, label="worse_case")
            ax.set_xlabel("试验次数"), ax.set_ylabel(ylabel)
            ax.set_title(f"干扰低 {g['delta']}dB")
            ax.grid(True, which="both" if log_y else "major")
            ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / fname, dpi=150)
        plt.close(fig)
        figs.append((fname, cap))
    return figs


def _write_report(base: dict, groups: list):
    """写普通情况仿真报告。

    Args:
        base (dict): 无干扰基线指标。
        groups (list[dict]): 各 Δ 的试验结果。

    Author: 戴征坚
    """
    _emit("# 隔离度影响仿真（普通情况）结果")
    _emit("\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/12/04")

    _emit("\n## 1. 测试用例说明")
    _emit("\n### 1.1 测试目标")
    _emit(f"\n仿真通道间隔离在普通情况下的影响：干扰 AAU 与主 AAU 阵列、流数、方位相同，"
          f"功率依次低 {DELTA_LIST[0]}~{DELTA_LIST[-1]} dB；干扰 AAU 的 32 个天线通道各乘 "
          f"exp(jθ)（幅度 1、相位随机），使其波束在空口失去相干性。每个 Δ 做 {N_TRIAL} 次"
          f"完全随机种子的试验，统计 EVM/SNR，并与零相位相干干扰（worse_case）对比。")

    _emit("\n### 1.2 默认参数的测试效果")
    _emit(f"\n无干扰时主 AAU 的通道平均 EVM 为 {base['evm_avg']:.2f}%，UE 平均 EVM 为 "
          f"{base['ue_evm_avg']:.2f}%，UE 平均 SNR 为 {base['ue_snr_avg']:.2f} dB。")
    _table("表1 无干扰基线的 EVM/SNR（EVM：%，SNR：dB）",
           ["UE", "解调EVM", "解调SNR"],
           [[f"UE{i}", f"{base['ue_evm'][i]:.2f}", _fmt_e1(base['ue_snr'][i])]
            for i in range(len(base['ue_evm']))])

    _emit("\n### 1.3 其他说明")
    _emit("\n1. 主 AAU 与 leak_worse_case 完全一致（同随机种子），保证两组仿真可直接对比。")
    _emit("\n2. 随机调相只改变干扰 AAU 各通道相位、不改变幅度，因此干扰总功率不变，"
          "但空口合成由相干变为非相干。")
    _emit("\n3. 每次试验使用完全随机种子（报告附录记录），因此不同次运行结果会有统计波动。")
    _emit("\n4. worse_case 为同一干扰信号零相位（32 通道同相）的相干叠加结果。")

    _emit("\n## 2. 仿真结果")
    _emit("\n### 2.1 EVM和SNR仿真结果")
    evm_rows, snr_rows = [], []
    for g in groups:
        m, s, lo, hi = _stat([t["ue_evm_avg"] for t in g["trials"]])
        ms, ss, los, his = _stat([t["ue_snr_avg"] for t in g["trials"]])
        evm_rows.append([f"低{g['delta']}dB", f"{g['worse']['ue_evm_avg']:.2f}", f"{m:.2f}",
                         f"{s:.2f}", f"{lo:.2f}", f"{hi:.2f}"])
        snr_rows.append([f"低{g['delta']}dB", _fmt_e1(g['worse']['ue_snr_avg']), f"{ms:.2f}",
                         f"{ss:.2f}", f"{los:.2f}", f"{his:.2f}"])
    _table("表2 随机调相试验的 UE 平均 EVM 统计（EVM：%）",
           ["干扰功率差", "worse_case", "均值", "标准差", "最小", "最大"], evm_rows)
    _table("表3 随机调相试验的 UE 平均 SNR 统计（SNR：dB）",
           ["干扰功率差", "worse_case", "均值", "标准差", "最小", "最大"], snr_rows)

    fig_dir = REPORT_ROOT / f"{REPORT_STEM}_figs"
    figs = _plot_groups(groups, fig_dir)
    _emit("\n### 2.2 曲线图")
    for fname, cap in figs:
        _emit(f"\n**{cap}**\n")
        _emit(f"![{cap}]({fig_dir.name}/{fname})")

    _emit("\n## 3. 结论")
    _emit("\n### 3.1 数据分析说明")
    _emit("\n1. 每个散点为一次随机相位试验的 UE 平均指标；红色虚线为同 Δ 下零相位相干干扰。")
    _emit("\n2. 随机调相破坏干扰 AAU 的波束相干性，空口合成功率显著低于相干叠加，"
          "因此普通情况的 UE EVM 明显低于 worse_case；但单通道干扰功率不变，"
          "通道平均 EVM 与 worse_case 基本一致。")
    _emit("\n3. 50 次试验的均值/标准差反映随机调相的统计特性，极值反映最不利的相位组合。")
    _emit("\n### 3.2 结论")
    _emit("\n数据结论：\n")
    items = [f"无干扰时 UE 平均 EVM {base['ue_evm_avg']:.2f}%、UE 平均 SNR "
             f"{base['ue_snr_avg']:.2f} dB"]
    for g in groups:
        m = float(np.mean([t["ue_evm_avg"] for t in g["trials"]]))
        w = float(g["worse"]["ue_evm_avg"])
        items.append(f"干扰低 {g['delta']}dB：随机调相 EVM 均值 {m:.2f}%（worse_case "
                     f"{w:.2f}%），改善 {20 * np.log10(w / m):.1f} dB")
    g0 = groups[0]
    ch_m = float(np.mean([t["evm_avg"] for t in g0["trials"]]))
    ue_m = float(np.mean([t["ue_evm_avg"] for t in g0["trials"]]))
    items.append(f"随机调相不改变单通道 EVM（{ch_m:.2f}% vs worse_case "
                 f"{g0['worse']['evm_avg']:.2f}%），UE 平均 EVM 由 "
                 f"{g0['worse']['ue_evm_avg']:.2f}% 降至 {ue_m:.2f}%（Δ={g0['delta']}dB）")
    for k, item in enumerate(items, 1):
        _emit(f'<div style="margin-left:4em;">{k}. {item}</div>')

    _emit("\n## 4. 附录详细数据")
    _emit("\n### 4.1 用户参数设置")
    _table("表4 仿真参数（功率：dBFS，频率/带宽：MHz）",
           ["参数", "值", "说明"],
           [["n_ant", f"{lw.MIMO['n_row']}×{lw.MIMO['n_col']}×{lw.MIMO['n_sub_row']}（32T）", "阵子行×列×子阵"],
            ["n_port", lw.MIMO["n_port"], "流数"],
            ["theta", lw.MIMO["theta"], "BF 俯仰角（度）"],
            ["phi", lw.MIMO["phi"], "BF 方位角（度）"],
            ["qam", lw.OFDM["qam"], "调制方式"],
            ["wb", lw.OFDM["wb"], "信号带宽"],
            ["pwr_trans(主)", lw.TRANS["pwr_trans"], "主 AAU 中频输出功率"],
            ["pwr_trans(干扰)", f"{lw.TRANS['pwr_trans']} - Δ（Δ={DELTA_LIST}）", "干扰 AAU 中频输出功率"],
            ["相位扰动", "每通道 exp(jθ)，θ~U(0,2π)", "幅度保持 1"],
            ["试验次数", N_TRIAL, "每个 Δ 的随机试验次数"]])

    _emit("\n### 4.2 各组合明细")
    rows = []
    for g in groups:
        for t in g["trials"]:
            rows.append([f"低{g['delta']}dB", t["trial"], t["seed"], f"{t['evm_avg']:.2f}",
                         f"{t['ue_evm_avg']:.2f}", _fmt_e1(t['snr_avg']), _fmt_e1(t['ue_snr_avg'])])
    _table("表5 各次随机试验明细（EVM：%，SNR：dB）",
           ["干扰功率差", "试验", "随机种子", "通道平均EVM", "UE平均EVM", "通道平均SNR", "UE平均SNR"], rows)


def main():
    """仿真主流程：主 AAU 一次生成，逐 Δ 做随机相位试验，最后输出报告。"""
    plt.ion()  # 画图交互
    global _MD_STREAM
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    fig_dir = REPORT_ROOT / f"{REPORT_STEM}_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):  # 仅保留本次运行图片
        old.unlink()

    main_aau = lw._build_aau(copy.deepcopy(lw.OFDM), copy.deepcopy(lw.MIMO),
                             copy.deepcopy(lw.TRANS), lw.SEED_MAIN)
    base = _metrics(main_aau, main_aau["dif_flat"])
    print(f"[{NO_INT_LABEL}] 通道EVM {base['evm_avg']:.2f}%、UE平均EVM "
          f"{base['ue_evm_avg']:.2f}%、UE平均SNR {base['ue_snr_avg']:.2f} dB", flush=True)
    groups = [_run_group(main_aau, d) for d in DELTA_LIST]

    _MD_STREAM = open(REPORT_ROOT / f"{REPORT_STEM}.md", "w", encoding="utf-8")
    try:
        _write_report(base, groups)
    finally:
        _MD_STREAM.close()
        _MD_STREAM = None
    print(f"报告完成：{REPORT_ROOT / (REPORT_STEM + '.md')}", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
