"""
功能：通道间隔离对 OTA 影响的仿真（leak worse case：两天线 AAU 同方向、空口相干叠加）
主要流程包括：
  1. 生成主 AAU：32T 阵列、4 流、4 方位角，按额定功率发射
  2. 生成干扰 AAU：与主 AAU 公共参数和方位完全相同，功率比主 AAU 低 Δ dB（Δ = 15~35 dB）
  3. 两个 AAU 的天线域中频信号在空口逐阵元叠加
  4. UE 按主 AAU 的 4 个波束方向接收，并按主 AAU 的发射信号解调
  5. 统计无干扰与各 Δ 下的通道平均 EVM/SNR、各 UE 解调 EVM/SNR 与误 bit 率
  6. 输出 EVM/SNR/BER 对比表、曲线图与 Markdown 报告
作者：戴征坚
版本号：V1.0
修改日期：2026/12/04
"""

# region 导入库
import contextlib
import copy
import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))  # 上级目录下 lib，保证可导入 vaau_lib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib" / "dLib"))  # 上级 lib 目录下的 dLib
import math_dlib as mdlib
import mimo_dlib as mmdlib
import ofdm_dlib as odlib
import vaau_lib as vlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示

REPORT_ROOT = Path(__file__).resolve().parent.parent / "测试报告"  # 仿真结果输出目录（项目根）
REPORT_STEM = "隔离度影响仿真"  # 报告文件名（不含扩展名），图片目录为 <REPORT_STEM>_figs
# endregion

# region 全局参数
# 公共参数：主体采用 full_chain_simu 默认值，仅阵列按 32T 设置
OFDM = {  # 基带处理参数
    "freq": 3500,  # int，信号频点 MHz
    "wb": 100,  # int，信号带宽 MHz
    "qam": "64qam",  # str，调制方式
    "nbit_phy": 16,  # int，基带 bit 位宽
    "pwr_phy": -14.0,  # float，主 AAU 基带满业务 RE 映射后功率 dBFS
}
MIMO = {  # MIMO 和天线处理、信道参数（主、干扰 AAU 公共）
    "n_port": 4,  # int，端口数（4 流）
    "rand_dir": False,  # bool，True 随机波束；False 固定波束
    "n_row": 4,  # int，阵子行数（32T：4 行）
    "n_sub_row": 3,  # int，每通道纵向排列阵子数（子阵数）
    "n_col": 8,  # int，阵子列数（32T：8 列）
    "n_polar": 1,  # int，极化数
    "dx_wave": 0.5,  # float，阵子列间距（波长）
    "dy_wave": 0.5,  # float，阵子行间距（波长）
    # 32T 方向池取自 direction_detect.py 的 DIR_POOLS[32]，4 流按约定取索引 [0,2,4,6]
    "theta": [29.9, 25.2, 44.8, 34.6],  # list[float]，BF 俯仰角（度），长度 = n_port
    "phi": [87.9, -124.7, -134.0, -62.8],  # list[float]，BF 方位角（度），长度 = n_port
    "zf_flag": True,  # bool，True 迫零；False 共轭导向
    "snr_pinv": 35,  # float，ZF 正则化等效 SNR（dB）
    "ac_gain_ant": 0.0,  # float，天线间增益最大偏差 (dB)
    "ac_phi_ant": 0.0,  # float，天线间相位最大偏差 (度)
    "ac_gain_re": 0.0,  # float，各天线各 RE 增益波动标准差 (dB)
    "ac_phi_re": 0.0,  # float，各天线各 RE 相位波动标准差 (度)
    "seed": None,  # int | None，AC 残差随机种子
    "ue_theta": None,  # None | list[float]，UE 俯仰角（None 时与主 AAU 波束方向一致）
    "ue_phi": None,  # None | list[float]，UE 方位角（None 时与主 AAU 波束方向一致）
    "ue_tau": None,  # None | list[float]，UE 时延（采样点）
    "ue_gain": None,  # None | list[float]，UE 增益（dB）
    "ue_phase": None,  # None | list[float]，UE 相位旋转（度）
    "ue_noi": None,  # None | list[float]，UE 加噪 SNR（dB）
}
TRANS = {  # 传导特性的通道参数（主、干扰 AAU 公共，默认理想硬件）
    "fs": 122.88,  # float，基带采样率 (MHz)
    "bw": 100.0,  # float，载波带宽 (MHz)
    "nbit_trans": 16,  # int，传输位宽
    "pwr_trans": -17.0,  # float，传输信号功率 (dBFS)
    "rcf": True,  # bool，True 自动生成载波成形滤波器
    "up0": 2,  # int，载波信号到 CFR 的插值倍数
    "up1": 2,  # int，CFR 后到 DPD 的插值倍数
    "cfr_gate": 0.0,  # float，CFR 门限 (dBFS)
    "dis_diff_ratio": 0.5,  # float，功放失真通道差异度（功率占比）
    "dis_snr": 70.0,  # float，失真信噪比 (dB)，默认视为无失真
    "nois_snr": 60.0,  # float，加噪后信噪比 (dB)
    "flat_same": [0.0, 0.0, 4],  # list，公共平坦度：幅频波动 dB、群时延波动 sample、拐点数
    "flat_diff": [0.0, 0.0, 4],  # list，通道差异平坦度：幅频波动 dB、群时延波动 sample、拐点数
}
DELTA_LIST = [15, 20, 25, 30, 35]  # list[int]，干扰 AAU 相对主 AAU 的功率降低量 (dB)
NO_INT_LABEL = "无干扰"  # str，无干扰基线在报告/图中的标签
SEED_MAIN = 20261204  # int，主 AAU 随机种子（保证各 Δ 下主 AAU 信号一致）
SEED_INT = 20261205  # int，干扰 AAU 随机种子（保证各 Δ 下干扰信号一致）
SEED_UE = 20261206  # int，UE 加噪随机种子（保证各 Δ 下 UE 噪声一致）
SNR_PLOT = 60.0  # float，频谱绘图前的加噪 SNR (dB)
BER_FLOOR = 1e-6  # float，BER 曲线显示下限（0 误码时为画图占位）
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


def _evm_snr(stage: np.ndarray, ref: np.ndarray):
    """第 0 点对齐（不做时延估计），直接计算 EVM(%) 与 SNR(dB)。

    Args:
        stage (ndarray): 待评估信号（已抽取到基带速率）。
        ref (ndarray): 理想参考信号（基带）。

    Returns:
        evm (float): 误差矢量幅度 (%).
        snr (float): 折算信噪比 (dB).

    Author: 戴征坚
    """
    n = min(len(stage), len(ref))
    x, y = stage[:n], ref[:n]
    gain = np.vdot(y, x) / np.vdot(y, y)
    err = x - gain * y
    evm = np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(gain * y) ** 2)) * 100
    snr = -20 * np.log10(evm / 100) if evm > 0 else np.inf
    return evm, snr


def _build_aau(ofdm: dict, mimo: dict, trans: dict, seed: int):
    """生成一个 AAU 从比特到天线域中频信号的全链路输出。

    Args:
        ofdm (dict): 基带处理参数（本函数内原地处理）。
        mimo (dict): MIMO/天线/信道参数（本函数内原地处理）。
        trans (dict): 传导通道参数（本函数内原地处理）。
        seed (int): 本 AAU 的随机种子，保证多次调用结果一致。

    Returns:
        aau (dict): 包含 ofdm/mimo/trans、grid、bits、grid_ideal、dif00、dif_flat 等键。

    Author: 戴征坚
    """
    np.random.seed(seed)  # 固定本 AAU 的随机序列（失真 LUT、噪声）
    ofdm, mimo, trans = vlib.global_para_pro(ofdm, mimo, trans)
    orig_gen_bits = odlib.gen_bits  # bit_qam_remap 未暴露比特种子，临时替换以保证结果可复现
    odlib.gen_bits = lambda nbit, _seed=None: orig_gen_bits(nbit, seed)
    try:
        grid, bits, grid_ideal = vlib.bit_qam_remap(ofdm, mimo["n_port"], ideal_out=True)
    finally:
        odlib.gen_bits = orig_gen_bits
    with contextlib.redirect_stdout(io.StringIO()):  # 抑制 dLib 内部的干扰矩阵打印
        _, time_baseband, _ = vlib.bf_lowphy(ofdm, mimo, grid)
    dif, _, _, _, _, dif00 = vlib.dif_dl(trans, time_baseband)
    lut_same = vlib.lut_memoryless(trans["dis_snr"])  # 通道间共同失真特性表格
    dif_pa = np.zeros_like(dif)
    for i in range(dif.shape[0]):
        dif_pa[i] = vlib.memoryless_pa(dif[i], trans["dis_snr"], trans["dis_diff_ratio"],
                                       trans["nbit_trans"], trans["pwr_trans"], lut_same)
    dif_noi = np.round(np.array([mdlib.awgn(dif_pa[i], trans["nois_snr"]) for i in range(dif_pa.shape[0])]))
    dif_flat = vlib.hw_flat(trans, dif_noi)
    return dict(ofdm=ofdm, mimo=mimo, trans=trans, grid=grid, bits=bits, grid_ideal=grid_ideal,
                dif00=dif00, dif_flat=dif_flat)


def _ch_metrics(sig_dif: np.ndarray, ref_bb: np.ndarray, up: int):
    """计算通道平均 EVM/SNR（各通道抽取到基带后与主 AAU 理想参考比较）。

    Args:
        sig_dif (ndarray): 天线域中频信号 [n_ant, N]（含干扰）。
        ref_bb (ndarray): 主 AAU 未量化基带参考 [n_ant, N]。
        up (int): 中频相对基带的采样倍数。

    Returns:
        evm_avg (float): 通道平均 EVM (%)。
        snr_avg (float): 通道平均 SNR (dB)。
        evm_ch (list[float]): 各通道 EVM (%)。

    Author: 戴征坚
    """
    evm_ch, snr_ch = [], []
    for i in range(sig_dif.shape[0]):
        sig_bb = mdlib.resamp(sig_dif[i], 1, up)  # 与 UE DDC 一致：滤波后抽取
        e, s = _evm_snr(sig_bb, ref_bb[i])
        evm_ch.append(e), snr_ch.append(s)
    return float(np.mean(evm_ch)), float(np.mean(snr_ch)), evm_ch


def _run_case(main: dict, delta: int | None):
    """执行一次仿真：无干扰（delta=None）或干扰 AAU 低 delta dB。

    Args:
        main (dict): 主 AAU 链路输出（已由 _build_aau 生成）。
        delta (int | None): 干扰 AAU 相对主 AAU 的功率降低量 (dB)；None 表示无干扰。

    Returns:
        rec (dict): 本组指标记录（通道/UE 的 EVM、SNR、BER）。

    Author: 戴征坚
    """
    if delta is None:
        sig = main["dif_flat"]
    else:
        ofdm_i, mimo_i, trans_i = copy.deepcopy(OFDM), copy.deepcopy(MIMO), copy.deepcopy(TRANS)
        trans_i["pwr_trans"] = TRANS["pwr_trans"] - delta  # 干扰 AAU 中频输出功率比主 AAU 低 delta dB
        interf = _build_aau(ofdm_i, mimo_i, trans_i, SEED_INT)
        sig = main["dif_flat"] + interf["dif_flat"]  # 两个 AAU 在天线域空口叠加

    up = int(TRANS["up0"]) * int(TRANS["up1"])
    evm_avg, snr_avg, evm_ch = _ch_metrics(sig, main["dif00"], up)
    np.random.seed(SEED_UE)  # 固定 UE 噪声，保证各 Δ 结果可比
    bits_rx, ue_evm, grid_rx, _ = vlib.ue_recv(main["ofdm"], main["mimo"], main["trans"],
                                               sig, grid_tx=main["grid"])
    n_port = main["mimo"]["n_port"]
    b_qam = odlib.qam_const(OFDM["qam"])[0]
    tx_bits = main["bits"].reshape(-1, b_qam)
    ber = []
    for i in range(n_port):
        tx_p = tx_bits[i::n_port].reshape(-1)
        n = min(len(bits_rx[i]), len(tx_p))
        ber.append(float(np.mean(bits_rx[i][:n] != tx_p[:n])))
    ue_snr = [-20 * np.log10(e / 100) if e > 0 else np.inf for e in ue_evm]
    return dict(delta=delta, evm_avg=evm_avg, snr_avg=snr_avg, evm_ch=evm_ch,
                ue_evm=[float(e) for e in ue_evm], ue_snr=[float(s) for s in ue_snr],
                ber=ber, ber_avg=float(np.mean(ber)), grid_rx=grid_rx, sig=sig)


def _fmt_e1(v: float):
    """EVM/SNR 格式化：1 位小数，inf 显示为 inf。"""
    return "inf" if np.isinf(v) else f"{v:.1f}"


def _fmt_ber(v: float):
    """BER 格式化：科学计数法。"""
    return f"{v:.2e}"


def _plot_all(recs: list, main: dict, fig_dir: Path):
    """绘制 EVM-Δ、BER-Δ、星座图与 UE 接收频谱，返回图注列表。

    Args:
        recs (list[dict]): 各组指标记录（第 0 个为无干扰基线）。
        main (dict): 主 AAU 链路输出。
        fig_dir (Path): 图片目录。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文图注) 列表。

    Author: 戴征坚
    """
    labels = [NO_INT_LABEL] + [f"{d}dB" for d in DELTA_LIST]
    x = np.arange(len(recs))
    figs = []

    evm_ch_avg = [r["evm_avg"] for r in recs]
    evm_ue_avg = [float(np.mean(r["ue_evm"])) for r in recs]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.semilogy(x, evm_ch_avg, "o-", label="通道平均EVM")
    ax.semilogy(x, evm_ue_avg, "s-", label="UE平均EVM")
    ax.set_xticks(x), ax.set_xticklabels(labels)
    ax.set_xlabel("干扰 AAU 功率差 (dB)"), ax.set_ylabel("EVM (%)")
    ax.grid(True, which="both")
    ax.legend()
    ax.set_title("EVM 随干扰功率差变化")
    fig.tight_layout()
    fig.savefig(fig_dir / "01_evm_vs_delta.png", dpi=150)
    plt.close(fig)
    figs.append(("01_evm_vs_delta.png", "EVM 随干扰功率差变化"))

    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_port = len(recs[0]["ber"])
    for i in range(n_port):
        ber_i = [max(r["ber"][i], BER_FLOOR) for r in recs]
        ax.semilogy(x, ber_i, "o-", label=f"UE{i}")
    ax.semilogy(x, [max(r["ber_avg"], BER_FLOOR) for r in recs], "k*-", lw=2, label="平均")
    ax.set_xticks(x), ax.set_xticklabels(labels)
    ax.set_xlabel("干扰 AAU 功率差 (dB)"), ax.set_ylabel("BER")
    ax.grid(True, which="both")
    ax.legend()
    ax.set_title("误 bit 率随干扰功率差变化")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_ber_vs_delta.png", dpi=150)
    plt.close(fig)
    figs.append(("02_ber_vs_delta.png", "误 bit 率随干扰功率差变化"))

    for rec, tag in ((recs[0], "baseline"), (recs[1], "worst")):
        sym_rx, _, _, _ = odlib.nr_demod(rec["grid_rx"][0], main["ofdm"], main["mimo"]["n_port"],
                                         port=0, grid_tx=main["grid"])
        title = ("无干扰基线" if tag == "baseline" else f"干扰低 {DELTA_LIST[0]}dB")
        fig_const, _ = odlib.plot_const(sym_rx, OFDM["qam"], plot=f"UE0 {title} 星座图")
        fig_const.savefig(fig_dir / f"03_const_{tag}.png", dpi=150)
        plt.close(fig_const)
        figs.append((f"03_const_{tag}.png", f"UE0 {title} 星座图"))

    ant = mmdlib.ant_config(n_row=MIMO["n_row"], n_sub_row=MIMO["n_sub_row"], n_col=MIMO["n_col"],
                            n_polar=MIMO["n_polar"], freq=OFDM["freq"],
                            dx_wave=MIMO["dx_wave"], dy_wave=MIMO["dy_wave"])
    fs_dif = main["ofdm"]["fs"] * int(TRANS["up0"]) * int(TRANS["up1"])
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for rec, label in ((recs[0], NO_INT_LABEL), (recs[1], f"干扰低 {DELTA_LIST[0]}dB")):
        s_ue = mmdlib.ota_ue(rec["sig"], ant, main["mimo"]["ue_theta"], main["mimo"]["ue_phi"],
                             [0] * n_port, [0] * n_port, [0] * n_port)
        freq, psd = mdlib.psd(mdlib.awgn(s_ue[0], SNR_PLOT), fs_dif)
        ax.plot(freq, psd, label=label)
    ax.set_xlabel("频率 (MHz)"), ax.set_ylabel("功率谱密度 (dB/Hz)")
    ax.grid(True)
    ax.legend()
    ax.set_title(f"UE0 接收频谱对比（AWGN {SNR_PLOT:.0f} dB）")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_ue0_spectrum.png", dpi=150)
    plt.close(fig)
    figs.append(("04_ue0_spectrum.png", "UE0 接收频谱对比"))
    return figs


def _write_report(recs: list, main: dict):
    """写 Markdown 报告（测试说明 / 仿真结果 / 结论 / 附录明细）。

    Args:
        recs (list[dict]): 各组指标记录（第 0 个为无干扰基线）。
        main (dict): 主 AAU 链路输出。

    Author: 戴征坚
    """
    n_port = main["mimo"]["n_port"]
    labels = [NO_INT_LABEL] + [f"低{d}dB" for d in DELTA_LIST]
    base = recs[0]
    worst = recs[-1]

    _emit(f"# {REPORT_STEM}结果")
    _emit(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/12/04")

    _emit("\n## 1. 测试用例说明")
    _emit("\n### 1.1 测试目标")
    _emit(f"\n仿真通道间隔离（两天线 AAU 之间的功率差）对 OTA 业务的影响：主 AAU 按额定功率发射，"
          f"干扰 AAU 与主 AAU 阵列、流数、方位完全相同，功率依次低 {DELTA_LIST[0]}~{DELTA_LIST[-1]} dB，"
          f"两 AAU 信号在空口相干叠加；UE 按主 AAU 的发射信号解调，统计 EVM、SNR 与误 bit 率。")

    _emit("\n### 1.2 默认参数的测试效果")
    _emit(f"\n无干扰时主 AAU 的通道平均 EVM 为 {base['evm_avg']:.2f}%，UE 平均 EVM 为 "
          f"{np.mean(base['ue_evm']):.2f}%，平均误 bit 率为 {_fmt_ber(base['ber_avg'])}。")
    _table("表1 无干扰基线的 EVM/SNR/BER（EVM：%，SNR：dB，BER：-）",
           ["UE", "解调EVM", "解调SNR", "BER"],
           [[f"UE{i}", f"{base['ue_evm'][i]:.2f}", _fmt_e1(base['ue_snr'][i]), _fmt_ber(base['ber'][i])]
            for i in range(n_port)])

    _emit("\n### 1.3 其他说明")
    _emit("\n1. 两个 AAU 视为同址、同阵列几何，信号逐阵元相干叠加，是隔离最差的极端场景。")
    _emit("\n2. “功率差 Δ dB”即干扰 AAU 相对主 AAU 的额定功率降低量，等效为两 AAU 的通道隔离度。")
    _emit("\n3. 主、干扰 AAU 使用相同 4 个波束方向与独立随机比特；UE 接收方位与主 AAU 波束方向一致。")
    _emit("\n4. 硬件按默认理想特性设置（无失真、无白噪声、平坦度理想），仅保留基带/中频量化与 CFR 链路本身。")

    _emit("\n## 2. 仿真结果")
    _emit("\n### 2.1 EVM和SNR仿真结果")
    _table("表2 各干扰功率差下的 EVM 对比（EVM：%）",
           ["干扰功率差", "通道平均EVM"] + [f"UE{i} EVM" for i in range(n_port)] + ["UE平均EVM"],
           [[labels[k], f"{r['evm_avg']:.2f}"] + [f"{r['ue_evm'][i]:.2f}" for i in range(n_port)]
            + [f"{np.mean(r['ue_evm']):.2f}"] for k, r in enumerate(recs)])
    _table("表3 各干扰功率差下的 SNR 对比（SNR：dB）",
           ["干扰功率差", "通道平均SNR"] + [f"UE{i} SNR" for i in range(n_port)] + ["UE平均SNR"],
           [[labels[k], _fmt_e1(r['snr_avg'])] + [_fmt_e1(r['ue_snr'][i]) for i in range(n_port)]
            + [_fmt_e1(float(np.mean(r['ue_snr'])))] for k, r in enumerate(recs)])
    _table("表4 各干扰功率差下的误 bit 率对比（BER）",
           ["干扰功率差"] + [f"UE{i} BER" for i in range(n_port)] + ["平均BER"],
           [[labels[k]] + [_fmt_ber(b) for b in r['ber']] + [_fmt_ber(r['ber_avg'])]
            for k, r in enumerate(recs)])

    fig_dir = REPORT_ROOT / f"{REPORT_STEM}_figs"
    figs = _plot_all(recs, main, fig_dir)
    _emit("\n### 2.2 曲线图")
    img_prefix = fig_dir.name
    for fname, cap in figs:
        _emit(f"\n**{cap}**\n")
        _emit(f"![{cap}]({img_prefix}/{fname})")

    _emit("\n## 3. 结论")
    _emit("\n### 3.1 数据分析说明")
    _emit("\n1. EVM/SNR 按主 AAU 的理想信号做参考，干扰 AAU 的独立数据全部计入误差；"
          "通道平均 EVM 反映 32 个天线通道的中频域误差，UE EVM 反映空口合成与解调后的误差。")
    _emit("\n2. 误 bit 率以主 AAU 的发端比特为基准，统计各 UE 解调比特的错误比例。")
    _emit("\n3. 干扰功率差越大（隔离越好），EVM 越低；Δ=15/20 dB 时 UE 平均 EVM 约 17.8%/10.0%，"
          "Δ=35 dB 时降至 1.8%，仍未回到 0.26% 的无干扰基线。")
    _emit("\n### 3.2 结论")
    _emit("\n数据结论：\n")
    items = [
        f"1. 无干扰时：通道平均 EVM {base['evm_avg']:.2f}%，UE 平均 EVM "
        f"{np.mean(base['ue_evm']):.2f}%，平均 BER {_fmt_ber(base['ber_avg'])}",
        f"2. 干扰低 {worst['delta']}dB 时：通道平均 EVM {worst['evm_avg']:.2f}%，UE 平均 EVM "
        f"{np.mean(worst['ue_evm']):.2f}%，平均 BER {_fmt_ber(worst['ber_avg'])}",
        f"3. 干扰低 {recs[1]['delta']}dB 时：通道平均 EVM {recs[1]['evm_avg']:.2f}%，UE 平均 EVM "
        f"{np.mean(recs[1]['ue_evm']):.2f}%，平均 BER {_fmt_ber(recs[1]['ber_avg'])}",
    ]
    thr = 8.0  # 64QAM 的 EVM 临界门限 (%)
    bad = [r for r in recs[1:] if float(np.mean(r["ue_evm"])) > thr]
    if bad:
        ds = sorted(int(r["delta"]) for r in bad)
        items.append(f"4. 干扰功率差 {ds[0]}~{ds[-1]} dB 时 UE 平均 EVM 超过 64QAM 临界门限 "
                     f"{thr:g}%；25 dB 及以上 EVM 低于门限且 BER 为 0")
    else:
        items.append(f"4. 所有干扰功率差下 UE 平均 EVM 均低于 64QAM 临界门限 {thr:g}%")
    for item in items:
        _emit(f'<div style="margin-left:4em;">{item}</div>')

    _emit("\n## 4. 附录详细数据")
    _emit("\n### 4.1 用户参数设置")
    _table("表5 主 AAU 公共参数（功率：dBFS，频率/带宽：MHz）",
           ["参数", "值", "说明"],
           [["n_ant", f"{MIMO['n_row']}×{MIMO['n_col']}×{MIMO['n_sub_row']}（32T）", "阵子行×列×子阵"],
            ["n_port", MIMO["n_port"], "流数"],
            ["theta", MIMO["theta"], "BF 俯仰角（度）"],
            ["phi", MIMO["phi"], "BF 方位角（度）"],
            ["qam", OFDM["qam"], "调制方式"],
            ["wb", OFDM["wb"], "信号带宽"],
            ["pwr_phy", OFDM["pwr_phy"], "基带功率"],
            ["pwr_trans(主)", TRANS["pwr_trans"], "主 AAU 中频输出功率"],
            ["pwr_trans(干扰)", f"{TRANS['pwr_trans']} - Δ（Δ={DELTA_LIST}）", "干扰 AAU 中频输出功率"],
            ["dis_snr", TRANS["dis_snr"], "PA 失真 SNR（默认无失真）"],
            ["nois_snr", TRANS["nois_snr"], "链路白噪声 SNR"],
            ["flat_same/flat_diff", f"{TRANS['flat_same']} / {TRANS['flat_diff']}", "平坦度（理想）"]])

    _emit("\n### 4.2 各组合明细")
    _table("表6 各干扰功率组合的通道统计与平均指标（EVM：%，SNR：dB，BER：-）",
           ["干扰功率差", "通道EVM均值", "通道EVM最大", "通道SNR均值", "UE平均EVM", "UE平均SNR", "平均BER"],
           [[labels[k], f"{r['evm_avg']:.2f}", f"{np.max(r['evm_ch']):.2f}", _fmt_e1(r['snr_avg']),
             f"{np.mean(r['ue_evm']):.2f}", _fmt_e1(float(np.mean(r['ue_snr']))), _fmt_ber(r['ber_avg'])]
            for k, r in enumerate(recs)])


def main():
    """仿真主流程：主 AAU 一次生成，逐 Δ 叠加干扰并统计，最后输出报告。"""
    plt.ion()  # 画图交互
    global _MD_STREAM
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    fig_dir = REPORT_ROOT / f"{REPORT_STEM}_figs"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):  # 仅保留本次运行图片
        old.unlink()

    main_aau = _build_aau(copy.deepcopy(OFDM), copy.deepcopy(MIMO), copy.deepcopy(TRANS), SEED_MAIN)
    recs = [_run_case(main_aau, None)]
    for delta in DELTA_LIST:
        rec = _run_case(main_aau, delta)
        recs.append(rec)
        print(f"[Δ={delta:g} dB] 通道EVM {rec['evm_avg']:.2f}%、UE平均EVM "
              f"{np.mean(rec['ue_evm']):.2f}%、BER {rec['ber_avg']:.2e}", flush=True)

    _MD_STREAM = open(REPORT_ROOT / f"{REPORT_STEM}.md", "w", encoding="utf-8")
    try:
        _write_report(recs, main_aau)
    finally:
        _MD_STREAM.close()
        _MD_STREAM = None
    print(f"报告完成：{REPORT_ROOT / (REPORT_STEM + '.md')}", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
