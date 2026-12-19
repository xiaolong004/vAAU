"""
功能：从基站发射 bit 流到 UE 接收 bit 的全链路仿真
主要流程包括：
  1. 全局参数处理：OFDM 派生参数、MIMO 随机波束与 UE 默认值、TRANS 一致性校验
  2. 比特流生成、QAM 调制、端口映射与 RE 映射
  3. 波束赋形：端口频域信号映射到天线
  4. OFDM 符号调制：IFFT + 加 CP
  5. 发射通道能量补偿：按 sqrt(n_ant/n_port) 补偿端口到天线的分配损失
  6. 通道功率统计与功率谱、时域模值、资源网格绘图
作者：戴征坚
版本号：V1.0
修改日期：2026/10/28
"""

# region 导入库
import contextlib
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
REPORT_STEM = Path(__file__).stem  # 本脚本名（full_chain_simu），用于结果文件命名
# endregion

# region 全局参数
OFDM = {  # 基带处理参数
    "freq": 3500,  # int，信号频点 MHz
    "wb": 100,  # int，信号带宽 MHz
    "qam": "64qam",  # str，调制方式
    "nbit_phy": 16,  # int，基带 bit 位宽
    "pwr_phy": -14.0,  # float，基带满业务 RE 映射后功率 dBFS
}
MIMO = {  # MIMO 和天线处理、信道参数
    "n_port": 4,  # int，端口数
    "rand_dir": False,  # bool，True 随机波束；False 固定波束，True时设置theta等值无效
    "n_row": 4,  # int，阵子行数
    "n_sub_row": 3,  # int，每通道纵向排列阵子数（子阵数）
    "n_col": 8,  # int，阵子列数
    "n_polar": 1,  # int，极化数
    "dx_wave": 0.5,  # float，阵子列间距（波长）
    "dy_wave": 0.5,  # float，阵子行间距（波长）
    # "theta": [10],  # list[float]，BF 俯仰角（度），长度 = n_port
    # "phi": [-45],  # list[float]，BF 方位角（度），与 theta 等长 
    "theta": [10, 20, -15,-25],  # list[float]，BF 俯仰角（度），长度 = n_port
    "phi": [-45, 35, -25, 20],  # list[float]，BF 方位角（度），与 theta 等长
    "zf_flag": True,  # bool，True 迫零；False 共轭导向
    "snr_pinv": 35,  # float，ZF 正则化等效 SNR（dB）
    "ac_gain_ant": 0.0,  # float，天线间增益最大偏差 (dB)，±范围，天线 0 为参考
    "ac_phi_ant": 0.0,  # float，天线间相位最大偏差 (度)，±范围，天线 0 为参考
    "ac_gain_re": 0.0,  # float，各天线各 RE 增益波动标准差 (dB)，高斯分布
    "ac_phi_re": 0.0,  # float，各天线各 RE 相位波动标准差 (度)，高斯分布
    "seed": None,  # int | None，AC 残差随机种子（None 随机，整数为固定种子号）
    "ue_theta": None,  # None | list[float]，UE 俯仰角（度）
    "ue_phi": None,  # None | list[float]，UE 方位角（度）
    "ue_tau": None,  # None | list[float]，UE 时延（采样点）
    "ue_gain": None,  # None | list[float]，UE 增益（dB）
    "ue_phase": None,  # None | list[float]，UE 相位旋转（度）
    "ue_noi": None,  # None | list[float]，UE 加噪 SNR（dB）
}
TRANS = {  # 传导特性的通道参数，当前仅支持单载波
    "fs": 122.88,  # float，基带采样率 (MHz)
    "bw": 100.0,  # float，载波带宽 (MHz)
    "nbit_trans": 16,  # int，传输位宽
    "pwr_trans": -17.0,  # float，传输信号功率 (dBFS)
    "rcf": True,  # bool，True 自动生成载波成形滤波器
    "up0": 2,  # int，载波信号到 CFR 的插值倍数
    "up1": 2,  # int，CFR 后到 DPD 的插值倍数
    "cfr_gate": 0.0,  # float，CFR 门限 (dBFS)
    "dis_diff_ratio": 0.5,  # float，功放失真通道差异度（功率占比）
    "dis_snr": 70.0,  # float，失真信噪比 (dB)
    "nois_snr": 60.0,  # float，加噪后信噪比 (dB)
    "flat_same": [0.0, 0.0, 4],  # list，公共平坦度：幅频波动 dB、群时延波动 sample、拐点数
    "flat_diff": [0.0, 0.0, 4],  # list，通道差异平坦度：幅频波动 dB、群时延波动 sample、拐点数
}
# endregion

_PARA_DESC = {
    "OFDM": {
        "freq": "信号频点 (MHz)",
        "wb": "信号带宽 (MHz)",
        "qam": "调制方式",
        "nbit_phy": "基带 bit 位宽",
        "pwr_phy": "基带满业务 RE 映射后功率 (dBFS)",
    },
    "MIMO": {
        "n_port": "端口数",
        "rand_dir": "是否随机波束",
        "n_row": "阵子行数",
        "n_sub_row": "每通道子阵数",
        "n_col": "阵子列数",
        "n_polar": "极化数",
        "dx_wave": "列间距 (波长)",
        "dy_wave": "行间距 (波长)",
        "theta": "BF 俯仰角 (度)",
        "phi": "BF 方位角 (度)",
        "zf_flag": "True 迫零 / False 共轭导向",
        "snr_pinv": "ZF 正则化等效 SNR (dB)",
        "ac_gain_ant": "天线间增益最大偏差 (dB)",
        "ac_phi_ant": "天线间相位最大偏差 (度)",
        "ac_gain_re": "各 RE 增益波动标准差 (dB)",
        "ac_phi_re": "各 RE 相位波动标准差 (度)",
        "seed": "AC 随机种子（空=随机，整数=固定种子号）",
        "ue_theta": "UE 俯仰角 (度)",
        "ue_phi": "UE 方位角 (度)",
        "ue_tau": "UE 时延 (采样点)",
        "ue_gain": "UE 增益 (dB)",
        "ue_phase": "UE 相位旋转 (度)",
        "ue_noi": "UE 加噪 SNR (dB)",
    },
    "TRANS": {
        "fs": "基带采样率 (MHz)",
        "bw": "载波带宽 (MHz)",
        "nbit_trans": "传输位宽",
        "pwr_trans": "传输信号功率 (dBFS)",
        "rcf": "载波成形滤波器开关",
        "up0": "到 CFR 的插值倍数",
        "up1": "CFR 到 DPD 的插值倍数",
        "cfr_gate": "CFR 门限 (dBFS)",
        "dis_diff_ratio": "功放失真通道差异度（功率占比）",
        "dis_snr": "失真信噪比 (dB)",
        "nois_snr": "加噪后 SNR (dB)",
        "flat_same": "公共平坦度 [幅频, 群时延, 拐点数]",
        "flat_diff": "通道差异平坦度 [幅频, 群时延, 拐点数]",
    },
}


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


def _print_md_table(title: str, headers: list, rows: list):
    """按 Markdown 表格格式打印。

    Args:
        title (str): 表格标题。
        headers (list): 表头。
        rows (list): 数据行。

    Author: 戴征坚
    """
    _emit(f"\n### {title}")
    _emit("| " + " | ".join(str(h) for h in headers) + " |")
    _emit("|" + "|".join(["---"] * len(headers)) + "|")
    for row in rows:
        _emit("| " + " | ".join(str(c) for c in row) + " |")


def _evm_snr(stage: np.ndarray, ref: np.ndarray):
    """第 0 点对齐（不做事后时延估计），直接计算 EVM(%) 与 SNR(dB)。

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


if __name__ == "__main__":
    plt.ion()  # 画图交互
    # 1. 全局参数处理
    OFDM, MIMO, TRANS = vlib.global_para_pro(OFDM, MIMO, TRANS)
    lut_same = vlib.lut_memoryless(TRANS["dis_snr"])  # 通道间共同失真特性表格
    # 2. 生成频域资源网格
    grid, bits, grid_ideal = vlib.bit_qam_remap(OFDM, MIMO["n_port"], ideal_out=True)
    # 3. 波束赋形 + OFDM 符号调制
    with contextlib.redirect_stdout(io.StringIO()):  # 抑制 dLib 内部的干扰矩阵打印
        freq_baseband, time_baseband, w = vlib.bf_lowphy(OFDM, MIMO, grid)
    ant = mmdlib.ant_config(n_row=MIMO["n_row"], n_sub_row=MIMO["n_sub_row"], n_col=MIMO["n_col"],
                            n_polar=MIMO["n_polar"], freq=OFDM["freq"],
                            dx_wave=MIMO["dx_wave"], dy_wave=MIMO["dy_wave"])
    C = vlib.bf_interference(ant, MIMO, w)  # 流间响应矩阵 [n_port, n_port]
    # 4. 下行数字中频处理
    dif, dif_cfr, dif1, dif_rcf, dif0, dif00 = vlib.dif_dl(TRANS, time_baseband)
    # 5. PA 处理
    dif_pa = np.zeros_like(dif)
    for i in range(dif.shape[0]):
        dif_pa[i] = vlib.memoryless_pa(dif[i], TRANS["dis_snr"], TRANS["dis_diff_ratio"],
                                       TRANS["nbit_trans"], TRANS["pwr_trans"], lut_same)
    # 6. 随机噪声
    dif_noi = np.array([mdlib.awgn(dif_pa[i], TRANS["nois_snr"]) for i in range(dif_pa.shape[0])])
    dif_noi = np.round(dif_noi)  # 加噪后取整
    # 7. 各通道随机平坦度
    dif_flat = vlib.hw_flat(TRANS, dif_noi)
    # 8. UE 接收处理
    bits_rx, evm, grid_rx, tau_rx = vlib.ue_recv(OFDM, MIMO, TRANS, dif_flat, grid_ideal)
    
    # region 9. 统一打印（Markdown 表格，便于生成报告）
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)  # 确保结果输出目录存在
    _MD_STREAM = open(REPORT_ROOT / f"{REPORT_STEM}.md", "w", encoding="utf-8")
    _MD_STREAM.write("<style>\n")
    _MD_STREAM.write("table th, table td { text-transform: none !important; }\n")
    _MD_STREAM.write("</style>\n\n")
    _emit(f"# {Path(__file__).stem} 仿真结果")
    for name, cfg in (("OFDM", OFDM), ("MIMO", MIMO), ("TRANS", TRANS)):
        rows = [[key, cfg.get(key), desc] for key, desc in _PARA_DESC[name].items() if key in cfg]
        _print_md_table(f"全局参数：{name}", ["参数", "值", "说明"], rows)

    shape_rows = [
        ["grid", grid.shape, "端口频域资源网格 [n_port, N_sc, N_symb]"],
        ["freq_baseband", freq_baseband.shape, "赋形后的天线频域信号"],
        ["time_baseband", time_baseband.shape, "天线时域 OFDM 信号（基带）"],
        ["dif0", dif0.shape, "DFE 增益对齐后的基带信号"],
        ["dif_rcf", dif_rcf.shape, "RCF 成形后的基带信号"],
        ["dif1", dif1.shape, "up0 插值后的信号"],
        ["dif_cfr", dif_cfr.shape, "CFR 削峰后的信号"],
        ["dif", dif.shape, "up1 插值后的 DIF 输出"],
        ["dif_pa", dif_pa.shape, "PA 处理后的信号"],
        ["dif_noi", dif_noi.shape, "加噪后的信号"],
        ["dif_flat", dif_flat.shape, "随机平坦度处理后的信号"],
        ["bits_rx", bits_rx.shape, "各 UE 解调比特"],
        ["grid_rx", grid_rx.shape, "各 UE 接收频域网格"],
    ]
    _print_md_table("信号形状", ["信号", "形状", "说明"], shape_rows)

    n_sc_report = OFDM["N_rb"] * OFDM["N_sc_rb"]
    full_phy = 2 ** (OFDM["nbit_phy"] - 1)
    grid_rows = []
    for p in range(MIMO["n_port"]):
        data = grid[p][grid[p] != 0]
        pwr_grid_p = 10 * np.log10(np.mean(np.abs(data) ** 2) / full_phy ** 2)
        pwr_phy_p = pwr_grid_p + 10 * np.log10(n_sc_report / OFDM["N_fft"])
        grid_rows.append([p, f"{pwr_grid_p:.2f}", f"{pwr_phy_p:.2f}", f"{OFDM['pwr_phy']:.2f}"])
    _print_md_table("资源网格端口功率",
                    ["端口", "网格功率(dBFS)", "频谱扩展修正后(dBFS)", "pwr_phy(dBFS)"], grid_rows)

    full_dfe = 2 ** (TRANS["nbit_trans"] - 1)
    pwr_rows = []
    for i in range(time_baseband.shape[0]):
        p_bb = 10 * np.log10(np.mean(np.abs(time_baseband[i]) ** 2) / full_phy ** 2)
        p_dif = 10 * np.log10(np.mean(np.abs(dif[i]) ** 2) / full_dfe ** 2)
        pwr_rows.append([i, f"{p_bb:.2f}", f"{p_dif:.2f}"])
    _print_md_table("通道功率", ["通道", "time_baseband(dBFS)", "dif(dBFS)"], pwr_rows)

    cfr_rows = []
    for i in range(dif1.shape[0]):
        rms_in = np.sqrt(np.mean(np.abs(dif1[i]) ** 2))
        rms_out = np.sqrt(np.mean(np.abs(dif_cfr[i]) ** 2))
        par_in = 20 * np.log10(np.max(np.abs(dif1[i])) / rms_in)
        par_out = 20 * np.log10(np.max(np.abs(dif_cfr[i])) / rms_out)
        cfr_rows.append([i, f"{par_in:.2f}", f"{par_out:.2f}",
                         f"{np.max(np.abs(dif1[i])):.0f}", f"{np.max(np.abs(dif_cfr[i])):.0f}"])
    _print_md_table("CFR 前后峰均比与最大峰值",
                    ["通道", "PAR入(dB)", "PAR出(dB)", "峰值入", "峰值出"], cfr_rows)

    diag_c = np.diag(C)
    c_norm = C / diag_c[:, None]
    c_db = 20 * np.log10(np.abs(c_norm) + np.finfo(float).eps)
    np.fill_diagonal(c_db, 0.0)
    w_rows = [[f"流{i}"] + [f"{c_db[i, j]:.2f}" for j in range(C.shape[1])] for i in range(C.shape[0])]
    _print_md_table("W 流间干扰矩阵(dB)", ["流"] + [f"流{j}" for j in range(C.shape[1])], w_rows)
    gain_rows = [[f"流{i}", f"{20 * np.log10(np.abs(diag_c[i])):.2f}"] for i in range(len(diag_c))]
    _print_md_table("各流绝对增益", ["流", "增益(dB)"], gain_rows)

    up_total = int(TRANS["up0"]) * int(TRANS["up1"])
    tau_rows = []
    for i in range(MIMO["n_port"]):
        tau_set = np.atleast_1d(MIMO["ue_tau"])[i]
        tau_rows.append([f"UE{i}", f"{tau_set:.2f}", f"{tau_set / up_total:.2f}", int(tau_rx[i])])
    _print_md_table("UE 时延估计",
                    ["UE", "设置tau(DIF采样)", "折算基带采样", "估计tau(基带)"], tau_rows)

    up0, up1 = int(TRANS["up0"]), int(TRANS["up1"])
    up_tot = up0 * up1  # 最终 DIF 采样率相对基带的倍数
    # 各级采样率：dif_rcf/dif0 基带 fs；dif1/dif_cfr 为 fs·up0；dif/dif_pa/dif_noi/dif_flat 为 fs·up0·up1。
    # 速率不同时，按 UE 的 DDC 方式（抗混叠滤波后抽取）降到基带采样率，再与未定点化基带参考 dif00 比较。
    stage_defs = [("dif_rcf", dif_rcf, 1), ("dif1", dif1, up0),
                  ("dif_cfr", dif_cfr, up0), ("dif", dif, up_tot),
                  ("dif_pa", dif_pa, up_tot), ("dif_noi", dif_noi, up_tot),
                  ("dif_flat", dif_flat, up_tot)]
    evm_mat, snr_mat = [], []
    for _, stage, decim in stage_defs:
        evm_row, snr_row = [], []
        for i in range(stage.shape[0]):
            sig = stage[i] if decim == 1 else mdlib.resamp(stage[i], 1, decim)  # 滤波后抽取（与 UE DDC 一致）
            e, s = _evm_snr(sig, dif00[i])
            evm_row.append(e), snr_row.append(s)
        evm_mat.append(evm_row), snr_mat.append(snr_row)
    evm_mat, snr_mat = np.array(evm_mat), np.array(snr_mat)
    n_ch_report = evm_mat.shape[1]
    evm_rows = [[stage_defs[k][0]] + [f"{evm_mat[k, i]:.2f}" for i in range(n_ch_report)]
                + [f"{np.mean(evm_mat[k]):.2f}"] for k in range(len(stage_defs))]
    _print_md_table("各级 EVM(%)",
                    ["处理级"] + [f"ch{i}" for i in range(n_ch_report)] + ["平均"], evm_rows)
    snr_rows = [[stage_defs[k][0]] + [f"{snr_mat[k, i]:.2f}" for i in range(n_ch_report)]
                + [f"{np.mean(snr_mat[k]):.2f}"] for k in range(len(stage_defs))]
    _print_md_table("各级 SNR(dB)",
                    ["处理级"] + [f"ch{i}" for i in range(n_ch_report)] + ["平均"], snr_rows)
    end_rows = [[f"ch{i}", f"{evm_mat[-1, i]:.2f}", f"{snr_mat[-1, i]:.2f}"]
                for i in range(n_ch_report)]
    end_rows.append(["平均", f"{np.mean(evm_mat[-1]):.2f}", f"{np.mean(snr_mat[-1]):.2f}"])
    _print_md_table("dif00→dif_flat 端到端 EVM/SNR", ["通道", "EVM(%)", "SNR(dB)"], end_rows)

    evm_w = np.sqrt(np.sum(np.abs(c_norm - np.diag(np.diag(c_norm))) ** 2, axis=1)) * 100
    b_qam = odlib.qam_const(OFDM["qam"])[0]
    tx_bits = bits.reshape(-1, b_qam)
    ue_rows = []
    for i in range(MIMO["n_port"]):
        tx_p = tx_bits[i::MIMO["n_port"]].reshape(-1)
        ber = np.mean(bits_rx[i][:len(tx_p)] != tx_p)
        snr_demod = -20 * np.log10(evm[i] / 100)
        snr_w = -20 * np.log10(evm_w[i] / 100) if evm_w[i] > 0 else np.inf
        ue_rows.append([f"UE{i}", f"{evm[i]:.2f}", f"{snr_demod:.2f}",
                        f"{evm_w[i]:.2f}", f"{snr_w:.2f}", f"{ber:.2e}"])
    _print_md_table("UE 解调、干扰与误码",
                    ["UE", "解调EVM(%)", "解调SNR(dB)", "干扰EVM(%)", "干扰SNR(dB)", "BER"], ue_rows)
    _MD_STREAM.close()
    _MD_STREAM = None
    # endregion

    # region 10. 绘图
    theta_max, phi_max, theta_step, phi_step = 60.0, 60.0, 2.0, 2.0  # theta/phi 范围 ±上限及步进（度）
    snr_plot = 60.0  # 频谱绘图前的加噪 SNR (dB)
    fs_dif = OFDM["fs"] * int(TRANS["up0"]) * int(TRANS["up1"])  # DIF 采样率 (MHz)
    fig_dir = REPORT_ROOT / f"{REPORT_STEM}_figs"  # 图片目录
    fig_dir.mkdir(parents=True, exist_ok=True)
    for old_png in fig_dir.glob("*.png"):  # 仅保留本次运行图片
        old_png.unlink()

    # 10.1 第 0 端口资源网格
    fig_grid, _ = odlib.nr_plot_grid(grid[0], plot="第 0 端口资源网格")
    fig_grid.savefig(fig_dir / "01_grid.png", dpi=150)

    # 10.2 dif 第 0 通道时域/频域
    freq_dif, psd_dif = mdlib.psd(mdlib.awgn(dif[0], snr_plot), fs_dif)
    fig, ax = plt.subplots(2, 1)
    ax[0].plot(freq_dif, psd_dif, label="dif")
    ax[0].set_xlabel("频率 (MHz)"), ax[0].set_ylabel("功率谱密度 (dB/Hz)")
    ax[0].grid(True), ax[0].legend(), ax[0].set_title(f"dif 第 0 通道频域（AWGN {snr_plot:.0f} dB）")
    ax[1].plot(np.abs(dif[0][:16384]), label="模值")
    ax[1].set_xlabel("采样点"), ax[1].set_ylabel("模值")
    ax[1].grid(True), ax[1].legend(), ax[1].set_title("dif 第 0 通道时域（前 16384 点）")
    fig.tight_layout()
    fig.savefig(fig_dir / "02_dif_time_freq.png", dpi=150)

    # 10.3 dif / dif_pa / dif_noi 频谱对比（第 0 通道）
    fig, ax = plt.subplots()
    for sig, label in ((dif, "dif"), (dif_pa, "dif_pa"), (dif_noi, "dif_noi")):
        freq_i, psd_i = mdlib.psd(mdlib.awgn(sig[0], snr_plot), fs_dif)
        ax.plot(freq_i, psd_i, label=label)
    ax.set_xlabel("频率 (MHz)"), ax.set_ylabel("功率谱密度 (dB/Hz)")
    ax.grid(True), ax.legend(), ax.set_title(f"第 0 通道频谱对比（AWGN {snr_plot:.0f} dB）")
    fig.tight_layout()
    fig.savefig(fig_dir / "03_dif_spectrum.png", dpi=150)

    # 10.4 波束赋形后空间功率 2D 热图（扫描范围覆盖全部预置方位，避免坐标超出后留白）
    phis, thetas = np.atleast_1d(MIMO["phi"]), np.atleast_1d(MIMO["theta"])
    phi_max = min(180.0, max(phi_max, np.ceil(np.max(np.abs(phis)) / phi_step) * phi_step))
    theta_max = min(90.0, max(theta_max, np.ceil(np.max(np.abs(thetas)) / theta_step) * theta_step))
    phi = np.arange(-phi_max, phi_max + 1e-9, phi_step)
    theta = np.arange(-theta_max, theta_max + 1e-9, theta_step)
    phi_g, theta_g = np.meshgrid(phi, theta)
    a_all = mmdlib._steer(ant, np.deg2rad(theta_g.ravel()), np.deg2rad(phi_g.ravel()))  # [M, n_ant]
    r_ant = time_baseband @ time_baseband.conj().T / time_baseband.shape[1]  # 天线协方差
    pwr_spatial = np.sum((a_all @ r_ant) * a_all.conj(), axis=1).real  # 各方向空间功率（线性，aᵀRa*）
    pwr_spatial = pwr_spatial.reshape(theta_g.shape)
    fig, ax = plt.subplots()
    mesh = ax.pcolormesh(phi, theta, pwr_spatial, shading="auto", cmap="jet")
    ax.set_xlabel("phi (deg)"), ax.set_ylabel("theta (deg)")
    ax.set_title("波束赋形后空间功率 2D 热图")
    ax.scatter(MIMO["phi"], MIMO["theta"], s=120, marker="x", color="k", linewidths=2.5, label="预置方向")
    for p, (ph, th) in enumerate(zip(MIMO["phi"], MIMO["theta"])):
        ax.annotate(f"流{p}", (ph, th), xytext=(6, 6), textcoords="offset points", color="k")
    ax.legend(loc="upper right")
    fig.colorbar(mesh, ax=ax, label="空间功率（线性）")
    fig.tight_layout()
    fig.savefig(fig_dir / "04_spatial_power.png", dpi=150)

    # 10.5 第 0 通道 EVM 星座图
    sym_rx, evm_ch0, _, _ = odlib.nr_demod(grid_rx[0], OFDM, MIMO["n_port"], port=0, grid_tx=grid)
    fig_const, _ = odlib.plot_const(sym_rx, OFDM["qam"], plot=f"第 0 通道（UE0/port0）EVM={evm_ch0:.2f}% 星座图")
    fig_const.savefig(fig_dir / "05_evm_constellation.png", dpi=150)

    # 图片写入 md
    md_path = REPORT_ROOT / f"{REPORT_STEM}.md"
    img_prefix = fig_dir.name
    with open(md_path, "a", encoding="utf-8") as f_md:
        f_md.write("\n## 绘图\n\n")
        f_md.write("### 第 0 端口资源网格\n\n")
        f_md.write(f"![第 0 端口资源网格]({img_prefix}/01_grid.png)\n\n")
        f_md.write("### dif 第 0 通道时域/频域\n\n")
        f_md.write(f"![dif 第 0 通道时域/频域]({img_prefix}/02_dif_time_freq.png)\n\n")
        f_md.write("### 第 0 通道频谱对比\n\n")
        f_md.write(f"![第 0 通道频谱对比]({img_prefix}/03_dif_spectrum.png)\n\n")
        f_md.write("### 波束赋形后空间功率 2D 热图\n\n")
        f_md.write(f"![波束赋形后空间功率 2D 热图]({img_prefix}/04_spatial_power.png)\n\n")
        f_md.write("### 第 0 通道 EVM 星座图\n\n")
        f_md.write(f"![第 0 通道 EVM 星座图]({img_prefix}/05_evm_constellation.png)\n\n")
    # endregion
    print("Good luck!!!")

