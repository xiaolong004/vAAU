"""
VA AU 仿真链路库：
  1. 按 ofdm 参数完成从比特流到天线时域 OFDM 信号的发射处理
  2. 包含 QAM/RE 映射、波束赋形（含权值补偿）、OFDM 调制、下行数字中频与简化 DPD+PA 模型；不含完整 DFE
  作者：戴征坚
  修改说明（V1.0）：时间：2026/10/26
  修改内容：新建库，新增 bit_qam_remap 子函数
  修改说明（V1.1）：时间：2026/11/18
  修改内容：新增 lut_memoryless、lut_sig、memoryless_pa 子函数（无记忆残余失真查找表、过表与 DPD+PA 失真）
  修改说明（V1.2）：时间：2026/11/19
  修改内容：新增 rcf_fir 子函数，dif_dl 与 test_all 的并行 CFR 实现共用同一 RCF 设计
  修改说明（V1.3）：时间：2026/11/20
  修改内容：新增 gen_ac_err 子函数（通道间增益/相位/频点波动 AC 残差）
  子函数说明：
    global_para_pro：全局参数处理（ofdm 派生、mimo 随机波束与 UE 默认值、trans 一致性校验）
    bit_qam_remap：比特流 -> QAM 调制 -> 端口映射 -> RE 映射 -> 功率定标
    bf_lowphy：端口频域信号波束赋形（含权值补偿）到天线，并做 OFDM 符号调制（IFFT + 加 CP）
    bf_interference：计算波束权值的流间响应矩阵 C = A·w
    rcf_fir：按 trans 的采样率和带宽设计 RCF 成形滤波器（dif_dl 与 test_all 共用）
    dif_dl：下行数字中频处理（增益对齐、RCF 成形、up0 插值、CFR 削峰、up1 插值）
    hw_flat：按 trans 平坦度参数为各通道生成随机频响并滤波
    gen_ac_err：生成通道间 AC 残差（天线级增益/相位偏差 + 频点级随机波动）
    simp_pa：最简 DPD+PA 模型（理论非线性 + 线性滤波，Wiener 结构）
    lut_memoryless：生成无记忆非线性残余失真查找表（随机 AM-AM/AM-PM 曲线，按 dis_snr 缩放）
    lut_sig：按包络功率查表（+10 dB 硬削峰、取整索引），输出过表后的信号 s+s_dis
    memoryless_pa：无记忆 DPD+PA 失真模型（公共 LUT 与各通道差异 LUT 加权混合后过表）
    ue_recv：UE 接收处理（OTA 空口、加噪、DDC、OFDM 解调）
"""

# region 导入库
import sys
from pathlib import Path
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray

sys.path.insert(0, str(Path(__file__).resolve().parent / "dLib"))  # 同目录下 dLib，保证脚本可独立运行
import carry_sig_dlib as csdlib
import math_dlib as mdlib
import mimo_dlib as mmdlib
import ofdm_dlib as odlib
# endregion

Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名


def global_para_pro(ofdm: dict, mimo: dict, trans: dict):
    """全局参数处理：ofdm 派生、mimo 随机波束与 UE 默认值、trans 一致性校验。

    Args:
        ofdm (dict): 基带处理参数字典，须含 freq、wb、qam、nbit_phy、pwr_phy。
        mimo (dict): MIMO/天线/信道参数字典，须含 n_port、theta、phi；rand_dir 与 ue_* 可选。
        trans (dict): 传导通道参数字典，须含 fs、bw。

    Returns:
        ofdm (dict): 补齐派生变量后的基带参数（即入参 ofdm，原地修改后同名返回）。
        mimo (dict): 补齐随机波束与 UE 默认参数后的 MIMO 参数（即入参 mimo，原地修改后同名返回）。
        trans (dict): 校验通过并同步 nbit_phy/pwr_phy 的传导参数（即入参 trans，原地修改后同名返回）。

    Note:
        rand_dir=True 时按 n_port 生成 -60°~60° 的随机 theta/phi；
        ue_* 为 None 或缺失时由 mimo_para_pro 补齐（theta/phi 沿用波束方向，
        时延/增益/相位为 0，ue_noi 默认 100 dB）；trans 的 fs/bw 必须与 ofdm 的 fs/wb 一致，
        并同步 ofdm 的 nbit_phy/pwr_phy 供 dif_dl 做理论增益对齐。

    Author: 戴征坚
    """
    n_port = mimo["n_port"]  # 端口数
    ofdm = odlib.phy_para_pro(ofdm, n_port)  # 原地补齐基带派生参数

    if mimo.get("rand_dir", False):  # 随机波束方向
        mimo["theta"] = np.random.uniform(-60, 60, n_port).tolist()
        mimo["phi"] = np.random.uniform(-60, 60, n_port).tolist()
    if len(np.atleast_1d(mimo["theta"])) != n_port or len(np.atleast_1d(mimo["phi"])) != n_port:
        raise ValueError("theta/phi 长度必须等于 n_port={:d}！".format(n_port))
    if mimo.get("ue_noi") is None:  # UE 噪声默认 100 dB
        mimo["ue_noi"] = [100.0] * n_port

    for key in ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi"):
        if mimo.get(key) is None:  # None 视为未指定，交由 mimo_para_pro 补默认值
            mimo.pop(key, None)
    mimo = mmdlib.mimo_para_pro(mimo)  # 原地补齐 UE 接收参数
    if not ofdm.get("est_dly", False) and np.any(np.atleast_1d(mimo["ue_tau"]) != 0):
        raise ValueError("est_dly=False（无时延估计）时 ue_tau 必须全为 0！")

    if not np.isclose(trans["fs"], ofdm["fs"]):
        raise ValueError("trans['fs']={:g} 与 ofdm['fs']={:g} 不一致！".format(trans["fs"], ofdm["fs"]))
    if not np.isclose(trans["bw"], ofdm["wb"]):
        raise ValueError("trans['bw']={:g} 与 ofdm['wb']={:g} 不一致！".format(trans["bw"], ofdm["wb"]))
    trans["nbit_phy"] = ofdm["nbit_phy"]  # 供 dif_dl 理论增益对齐
    trans["pwr_phy"] = ofdm["pwr_phy"]
    return ofdm, mimo, trans


def bit_qam_remap(ofdm: dict, n_port: int, ideal_out: bool = False):
    """生成比特流并完成 QAM 调制、端口映射、RE 映射与功率定标。

    Args:
        ofdm (dict): 物理层参数字典，须已由 global_para_pro 补齐派生变量（N_rb、N_sc_rb、
            N_fft、N_symb_slot 等），并含 qam、nbit_phy、pwr_phy（基带满业务 RE 映射后功率，
            频谱扩展后口径）；不含 N_layer。
        n_port (int): 端口数，取值 1~8，由外部输入。
        ideal_out (bool): 是否额外返回未量化的理想网格（供 UE EVM 作参考），默认 False。

    Returns:
        grid (ndarray): 定标并定点量化后的频域资源网格 [n_port, N_sc, N_symb]。
        bits (Vector): 发射比特流（用于 BER 统计）。
        grid_ideal (ndarray): 未量化的理想网格，仅 ideal_out=True 时作为第三个返回值给出。

    Note:
        QAM 星座已能量归一（平均功率 0 dB）。pwr_phy 按频谱扩展后口径定义；nr_ofdm_mod 的
        sqrt(N_sc)·ifft 使时域功率 = 网格功率·(N_sc/N_fft)^2，故网格定标按
        20log10(N_sc/N_fft) 修正（网格功率 = pwr_phy - 20log10(N_sc/N_fft)），
        使频谱扩展后的时域总功率与 pwr_phy 对齐；最后取整模拟定点量化。
        grid_ideal 保留取整前的精度，作 EVM 参考以体现基带量化误差。

    Author: 戴征坚
    """
    if not 1 <= n_port <= 8:
        raise ValueError("n_port 仅支持 1~8！")
    if "N_rb" not in ofdm:  # 依赖 global_para_pro 的派生结果
        raise ValueError("ofdm 未做全局参数处理，请先调用 global_para_pro！")

    n_bit, _ = odlib.nr_bit_num(ofdm, n_port)  # 可承载比特数
    bits = odlib.gen_bits(n_bit)  # 生成随机码字
    sym = odlib.qam_mod(bits, ofdm["qam"])  # QAM 调制，平均功率 0 dB
    sig_port = odlib.nr_port_map(sym, n_port)  # 端口信号 [n_port, n_col]
    grid, _ = odlib.nr_re_map(ofdm, sig_port)  # RE 映射 [n_port, N_sc, N_symb]

    n_sc = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 有效子载波数
    pwr_grid = ofdm["pwr_phy"] - 20 * np.log10(n_sc / ofdm["N_fft"])  # 频谱扩展修正后的网格功率
    full_scale = 2 ** (ofdm["nbit_phy"] - 1)  # 满幅幅度（0 dBFS）
    scale = full_scale * 10 ** (pwr_grid / 20)  # QAM 0 dB -> 网格功率
    grid_ideal = grid * scale  # 未量化理想网格，作 UE EVM 的参考
    grid = np.round(grid_ideal)  # 功率定标并取整，模拟定点量化
    if ideal_out:
        return grid, bits, grid_ideal
    return grid, bits


def bf_lowphy(ofdm: dict, mimo: dict, grid: ndarray):
    """用 mimo 参数生成赋形权值，将端口频域信号映射到天线并做 OFDM 符号调制。

    Args:
        ofdm (dict): 物理层参数字典，含 freq、N_fft、N_rb、N_sc_rb、N_symb_slot、scs。
        mimo (dict): MIMO/天线参数字典，含 n_port、n_row、n_sub_row、n_col、n_polar、
            dx_wave、dy_wave、theta、phi、zf_flag、snr_pinv，以及 AC 残差参数
            ac_gain_ant、ac_phi_ant、ac_gain_re、ac_phi_re、seed。
        grid (ndarray): RE 映射后的端口频域信号 [n_port, N_sc, N_symb]。

    Returns:
        freq_baseband (ndarray): 基带频域信号 [n_ant, N_sc, N_symb]（已叠加 AC 残差）。
        time_baseband (ndarray): 基带时域 OFDM 信号 [n_ant, N_total]。
        w (ndarray): 波束权值 [n_ant, n_port]（含权值补偿）。

    Note:
        先由 mimo 生成波束权值 w，并按 sqrt(n_ant/n_port) 做权值补偿；
        freq_ant[a] = Σ_p w[a, p]·grid[p]；
        再用 gen_ac_err 生成 [n_ant, n_re] 的 AC 残差因子，按 RE 乘到 freq_ant 上，
        同一 RE 的所有符号共用同一残差；四项 AC 参数全 0 时跳过；
        最后按 IFFT + 加 CP 得到 time_ant。

    Author: 戴征坚
    """
    grid = np.asarray(grid)
    if grid.ndim != 3:
        raise ValueError("grid 必须为三维 [n_port, N_sc, N_symb]！")
    n_port, n_sc, n_symb = grid.shape
    if mimo["n_port"] != n_port:
        raise ValueError("mimo['n_port']={:d} 与 grid 端口数 {:d} 不一致！".format(mimo["n_port"], n_port))

    ant = mmdlib.ant_config(n_row=mimo["n_row"], n_sub_row=mimo["n_sub_row"], n_col=mimo["n_col"],
                            n_polar=mimo["n_polar"], freq=ofdm["freq"],
                            dx_wave=mimo["dx_wave"], dy_wave=mimo["dy_wave"])  # 阵列配置
    theta_rad, phi_rad = np.deg2rad(mimo["theta"]), np.deg2rad(mimo["phi"])
    w = mmdlib.ant_bf_w(ant, theta_rad, phi_rad, zf_flag=mimo["zf_flag"],
                        snr_pinv=mimo["snr_pinv"]).T  # [n_ant, n_port]
    gain = np.sqrt(w.shape[0] / n_port)  # 端口到天线的功率分配补偿系数
    w *= gain  # 权值补偿

    freq_baseband = mmdlib.bf_apply(grid.reshape(n_port, -1), w).reshape(-1, n_sc, n_symb)  # 频域天线信号
    ac_par = [mimo.get("ac_gain_ant", 0.0), mimo.get("ac_phi_ant", 0.0),
              mimo.get("ac_gain_re", 0.0), mimo.get("ac_phi_re", 0.0)]  # 通道 AC 残差参数
    if any(ac_par):  # 四项全 0 时 gen_ac_err 返回零矩阵，不能直接相乘，直接跳过
        ac_err = gen_ac_err(freq_baseband.shape[0], freq_baseband.shape[1],
                            gain_ant=ac_par[0], phi_ant=ac_par[1],
                            gain_re=ac_par[2], phi_re=ac_par[3],
                            seed=mimo.get("seed"))  # 通道间 AC 残差因子
        freq_baseband = freq_baseband * ac_err[:, :, None]  # 同一 RE 的所有符号共用
    time_baseband = odlib.nr_ofdm_mod(freq_baseband, ofdm)  # 时域 OFDM 调制（IFFT + 加 CP）
    return freq_baseband, time_baseband, w


def bf_interference(ant: dict, mimo: dict, w: ndarray):
    """计算波束权值的流间响应矩阵 C = A·w。

    Args:
        ant (dict): 阵列配置字典。
        mimo (dict): MIMO/波束参数字典，含 theta、phi（度）。
        w (ndarray): 波束权值 [n_ant, n_port]。

    Returns:
        C (ndarray): 流间响应矩阵 [n_port, n_port]。

    Author: 戴征坚
    """
    A = mmdlib._steer(ant, np.deg2rad(mimo["theta"]), np.deg2rad(mimo["phi"]))
    return A @ w


def rcf_fir(trans: dict):
    """按 trans 的采样率和带宽设计 RCF 成形滤波器。

    Args:
        trans (dict): 传导通道参数字典，含 fs、bw。

    Returns:
        h (Vector): RCF 成形滤波器系数。

    Note:
        该函数是 dif_dl 与 test_all 并行 CFR 实现的唯一 RCF 设计来源，
        避免两份实现参数漂移。

    Author: 戴征坚
    """
    h = mdlib.eqr_fir(trans["fs"], trans["bw"] * 0.5, trans["bw"] * 0.55, ap=0.005, astop=35)
    return h


def dif_dl(trans: dict, time_baseband: ndarray):
    """下行数字中频处理：增益对齐、RCF 成形、up0 插值、CFR 削峰、up1 插值。

    Args:
        trans (dict): 传导通道参数字典，含 nbit_trans、pwr_trans、fs、bw、up0、up1、cfr_gate，
            以及由 global_para_pro 同步的 nbit_phy、pwr_phy。
        time_baseband (ndarray): 基带输入信号 [n_ch, N]（一维输入按 [1, N] 处理）。

    Returns:
        dif (ndarray): up1 插值后的最终信号 [n_ch, N*up0*up1]。
        dif_cfr (ndarray): CFR 削峰后的信号 [n_ch, N*up0]。
        dif1 (ndarray): up0 插值后的信号 [n_ch, N*up0]。
        dif_rcf (ndarray): RCF 成形后的信号 [n_ch, N]。
        dif0 (ndarray): 增益对齐并定点化后的信号 [n_ch, N]。
        dif00 (ndarray): 增益对齐但未定点化的信号 [n_ch, N]（通道级 EVM 的理想参考）。

    Note:
        增益按理论公式 gain = 2^(nbit_trans-nbit_phy)·10^((pwr_trans-pwr_phy)/20) 计算；
        RCF 由 rcf_fir 统一设计：eqr_fir(fs, 0.5·bw, 0.55·bw, ap=0.005, astop=35)；
        CFR 门限按 cfr_gate 与 pwr_trans 的相对关系逐通道计算；
        cfr_gate > -1 时视为关闭 CFR，dif_cfr 直接取 dif1，以节省运算量；
        各处理级输出均按 np.round 取整，模拟定点信号。

    Author: 戴征坚
    """
    if "nbit_phy" not in trans or "pwr_phy" not in trans:
        raise ValueError("trans 缺少 nbit_phy/pwr_phy，请先调用 global_para_pro！")
    s = np.atleast_2d(time_baseband)
    n_ch = s.shape[0]
    up0, up1 = int(trans["up0"]), int(trans["up1"])
    gain = 2 ** (trans["nbit_trans"] - trans["nbit_phy"]) * 10 ** ((trans["pwr_trans"] - trans["pwr_phy"]) / 20)
    dif00 = s * gain  # 未定点化（保留精度）信号，作通道级 EVM 的理想参考
    dif0 = np.round(dif00)  # 定点化（含量化损失）信号

    h_rcf = rcf_fir(trans)  # RCF 设计由 rcf_fir 统一提供
    dif_rcf = np.round(np.array([np.convolve(row, h_rcf, "same") for row in dif0]))  # RCF 成形并取整
    dif1 = np.round(np.array([mdlib.resamp(row, up0, 1) for row in dif_rcf]))  # up0 插值并取整

    if trans["cfr_gate"] > -1:  # 门限高于 -1 dB 视为关闭 CFR
        dif_cfr = dif1.copy()  # 跳过 CFR，节省运算量
    else:
        cpg_fil = csdlib.gen_cpf_fil(trans["fs"] * up0, [trans["bw"]], [0], [0])  # 单载波 CPG
        dif_cfr = np.zeros_like(dif1)
        for i in range(n_ch):
            gate = np.sqrt(np.mean(np.abs(dif1[i]) ** 2)) * 10 ** ((trans["cfr_gate"] - trans["pwr_trans"]) / 20)
            cfr_out, _ = csdlib.cfr(dif1[i], cpg_fil, gate)  # CFR 削峰
            dif_cfr[i] = np.round(cfr_out)  # 削峰后取整
    dif = np.round(np.array([mdlib.resamp(row, up1, 1) for row in dif_cfr]))  # up1 插值并取整
    return dif, dif_cfr, dif1, dif_rcf, dif0, dif00


def hw_flat(trans: dict, time_in: ndarray):
    """按 trans 的公共/通道差异平坦度参数生成随机频响，并分别滤波。

    Args:
        trans (dict): 传导通道参数字典，含 fs、bw、flat_same、flat_diff；
            flat_same/flat_diff 均为 [幅频波动 dB, 群时延波动 sample, 波动拐点数]。
        time_in (ndarray): 输入信号 [n_ch, N]（一维输入按 [1, N] 处理）。

    Returns:
        time_out (ndarray): 各通道经过“公共 + 自身”随机频响后的信号 [n_ch, N]。

    Note:
        公共滤波器按 flat_same 生成一次，所有通道共用；每个通道再按 flat_diff
        独立生成一组，两者级联后作用于该通道（"same" 卷积）。
        幅频波动与群时延波动均 < 1e-3 时视为理想，不做滤波；输出按 np.round 取整。

    Author: 戴征坚
    """
    s = np.atleast_2d(time_in)
    flat_same, flat_diff = trans["flat_same"], trans["flat_diff"]
    if (abs(flat_same[0]) < 1e-3 and abs(flat_same[1]) < 1e-3
            and abs(flat_diff[0]) < 1e-3 and abs(flat_diff[1]) < 1e-3):
        return np.round(s.copy())  # 公共与差异平坦度均理想，取整后直接返回
    bw_norm = trans["bw"] / trans["fs"]  # 关心带宽（归一化）

    def _flat_fir(flat: list):
        """按 [幅频波动, 群时延波动, 拐点数] 生成一组随机 FIR。"""
        if abs(flat[0]) < 1e-3 and abs(flat[1]) < 1e-3:  # 该级平坦度可忽略
            return np.array([1])
        g_dlt, gd_dlt, porder = flat
        return mdlib.gen_rand_fir(bw=bw_norm, g_dlt=g_dlt, gd_dlt=gd_dlt, porder=porder)

    h_same = _flat_fir(flat_same)  # 各通道统一的公共频响
    time_out = np.zeros_like(s)
    for i in range(s.shape[0]):
        h_diff = _flat_fir(flat_diff)  # 当前通道的独立频响
        time_out[i] = np.convolve(s[i], np.convolve(h_same, h_diff), "same")
    return np.round(time_out)  # 输出取整


def gen_ac_err(n_ant: int, n_re: int, gain_ant: float = 0.0, phi_ant: float = 0.0,
               gain_re: float = 0.0, phi_re: float = 0.0, seed: int | None = None):
    """生成通道间 AC 残差（天线级增益/相位偏差 + 频点级随机波动）。

    Args:
        n_ant (int): 天线数。
        n_re (int): 频域 RE 数（输出矩阵列数）。
        gain_ant (float): 天线间增益最大偏差 (dB)，以天线 0 为参考，其余天线均匀分布于 ±gain_ant。
        phi_ant (float): 天线间相位最大偏差 (度)，以天线 0 为参考，其余天线均匀分布于 ±phi_ant。
        gain_re (float): 各天线各 RE 的增益波动标准差 (dB)，高斯分布。
        phi_re (float): 各天线各 RE 的相位波动标准差 (度)，高斯分布。
        seed (int | None): 随机种子；None 每次随机，整数作为固定种子号（四路派生 s、s+1、s+2、s+3）。

    Returns:
        ac_err (ndarray): 复数 AC 残差矩阵 [n_ant, n_re]，
            第 i 行 = 天线 i 的固定复偏差 × 该天线各 RE 的随机复波动。

    Note:
        天线 0 为参考：固定增益/相位偏差为 0 dB/0°；n_ant=1 时无天线级偏差。
        增益因子 10^(g/20)，相位因子 e^(j·p·π/180)；RE 间波动独立，无频率相关性。
        使用独立的 default_rng，不污染全局 np.random；n_re 为输出所需参数，原需求未列出，此处补充为必填。
        Author: 陈兴宇，戴征坚
    """
    if n_ant <= 0 or n_re <= 0:
        raise ValueError("n_ant 和 n_re 必须为正整数！")
    for name, val in (("gain_ant", gain_ant), ("phi_ant", phi_ant), ("gain_re", gain_re), ("phi_re", phi_re)):
        if val < 0:
            raise ValueError(f"{name} 不能为负！")
    if gain_ant + phi_ant + gain_re + phi_re == 0:  # 四项全为 0：直接返回零矩阵
        return np.zeros((n_ant, n_re), dtype=complex)

    if seed is None:  # 每次调用独立随机
        rng_g_ant, rng_p_ant, rng_g_re, rng_p_re = [np.random.default_rng() for _ in range(4)]
    else:  # 整数种子：四路随机信号使用互不相同的派生种子
        base = int(seed)
        rng_g_ant, rng_p_ant, rng_g_re, rng_p_re = [np.random.default_rng(base + k) for k in range(4)]

    g_ant = np.zeros(n_ant)  # 天线级增益偏差，天线 0 为参考
    p_ant = np.zeros(n_ant)  # 天线级相位偏差，天线 0 为参考
    if n_ant > 1:  # 其余天线在 ±范围 内均匀分布
        g_ant[1:] = rng_g_ant.uniform(-gain_ant, gain_ant, n_ant - 1)
        p_ant[1:] = rng_p_ant.uniform(-phi_ant, phi_ant, n_ant - 1)
    c_ant = 10.0 ** (g_ant / 20.0) * np.exp(1j * p_ant * np.pi / 180.0)  # 天线级复偏差

    g_re = rng_g_re.normal(0.0, gain_re, (n_ant, n_re)) if gain_re > 0 else np.zeros((n_ant, n_re))
    p_re = rng_p_re.normal(0.0, phi_re, (n_ant, n_re)) if phi_re > 0 else np.zeros((n_ant, n_re))
    ac_err = 10.0 ** (g_re / 20.0) * np.exp(1j * p_re * np.pi / 180.0)  # RE 级复波动
    ac_err = ac_err * c_ant[:, np.newaxis]  # 每个天线叠加天线级复偏差
    return ac_err


def simp_pa(s_ind: Vector, snr_val: float, dis_coef: list, h: Vector = np.array([1])):
    """最简 DPD+PA 模型：理论非线性叠加后接线性滤波（Wiener 模型）。

    Args:
        s_ind (Vector): 输入复信号（已按满量程定标）。
        snr_val (float): 失真信号与输入信号的信噪比 (dB)。
        dis_coef (list): 各阶失真系数，依次对应 3、5、7… 阶。
        h (Vector): 非线性之后的线性滤波器系数，默认 [1]（不滤波）。

    Returns:
        s_dpdpa (Vector): 叠加失真后的输出信号。

    Note:
        输入先按 RMS 归一，逐阶叠加 c_i·s·|s|^(2i+2) 形成非线性失真，再按 snr_val
        对齐失真功率，经 h 线性滤波并取整；最终叠加输出再取整。输入需已按定点满量程
        缩放，取整才有物理意义。
        snr_val >= 70 dB 时旁路失真，直接返回取整后的 s_ind，以节省运算量。

    Author: 戴征坚
    """
    if snr_val >= 60:  # 失真 SNR 足够高，旁路失真
        return np.round(s_ind.copy())
    rms = np.sqrt(np.mean(np.abs(s_ind) ** 2))  # 输入信号 RMS
    if rms == 0:  # 全零输入直接返回
        return np.round(s_ind.copy())
    s1 = s_ind / rms  # 功率归一
    p2 = s1 * s1.conj()  # |s1|²
    s_dis = np.zeros_like(s1)  # 纯失真信号
    for i, coef in enumerate(dis_coef):  # 3/5/7… 阶失真
        s_dis += coef * s1 * p2 ** (i + 1)

    rms_dis = np.sqrt(np.mean(np.abs(s_dis) ** 2))  # 失真信号 RMS
    if rms_dis == 0:  # 失真为零（系数全 0）时直接返回
        return np.round(s_ind.copy())
    s_dis = rms / rms_dis * 10 ** (-snr_val / 20) * s_dis  # 失真功率按 SNR 对齐
    s_dis = np.round(np.convolve(s_dis, h, "same"))  # 非线性后接线性滤波 + 定点取整
    s_dpdpa = np.round(s_dis + s_ind)  # 叠加失真并对输出取整
    return s_dpdpa


def lut_memoryless(dis_snr: float = 30.0, porder: int = 5, lut_long: int = 4096, plot: bool = False):
    """生成无记忆非线性失真的复数查找表，用于模拟 DPD 改善后的残余失真特性。

    先随机生成 AM-AM（dB）与 AM-PM（度）多项式曲线，按
    lut=1-10^(am/20)·e^(j·pm·π/180) 得到残余失真表；再按瑞利包络功率分布
    **去掉残余的加权平均**，最后按剩余波动功率定标，使增益对齐后的失真功率比等于 dis_snr。

    Args:
        dis_snr (float): 过表后信号与失真分量的信噪比 (dB)。
        porder (int): 随机曲线的多项式拟合阶数。
        lut_long (int): 查找表长度，索引 0~lut_long-1 对应包络功率 0~P_avg+10 dB。
        plot (bool): 画图标志，默认 False；True 时将 AM-AM 与 AM-PM 曲线画到同一张图。

    Returns:
        lut (Vector): 去均值并缩放后的复数查找表。

    Note:
        【为什么必须去加权平均】仿真中的 EVM/SNR 会先做复增益对齐（最小二乘拟合公共
        增益/相位），把随包络不变的残余 L̄=E[p·L]/E[p] 当作可补偿量吸收掉。若不去均值，
        LUT 定标的 P_s/P_dis=dis_snr 包含了这部分公共增益，而实际显示的 EVM 只反映
        L−L̄ 的波动，于是同一 dis_snr 下各通道、各次仿真的显示 SNR 会大幅离散（可达 10 dB）。
        为此生成表格时先令 L←L−L̄，使 E[p·(L−L̄)]=0，让 dis_snr 直接对应增益对齐后的
        失真功率；再按 E[p·|L−L̄|²]=∫p·|L−L̄|²·f(p)dp 做梯形积分定标。
        AM-AM（dB）与 AM-PM（度）曲线的抖动幅度固定为 3；曲线按 lut_long 点等分，
        索引上限相对平均功率为 +10 dB；输入信号按平均功率 1 归一化并服从瑞利包络分布。

    Author: 戴征坚
    """

    def _rand_curve(porder: int, dlt: float, n_lut: int):
        """生成随机多项式曲线：0~1 范围内峰谷差为 dlt，零均值、不强制首尾相等。"""
        n_pts = 2 * porder + 2  # 离散采样点数
        x_pts = np.linspace(0.0, 1.0, n_pts)  # 采样点横坐标
        y_pts = np.random.rand(n_pts)  # 离散随机点纵坐标
        coef = np.polyfit(x_pts, y_pts - np.mean(y_pts), porder)  # 多项式拟合系数
        x = np.linspace(0.0, 1.0, n_lut)  # 查找表归一化索引
        curv = np.polyval(coef, x)  # 在 0~1 上取曲线值
        curv = curv - np.mean(curv)  # 零均值
        span = np.max(curv) - np.min(curv)  # 当前跨度
        if span > 0:
            curv = curv / span * dlt  # 定标到指定抖动幅度
        return x, curv

    dlt = 3.0  # 曲线抖动幅度固定为 3（AM-AM 单位 dB，AM-PM 单位度）
    p_avg = 1.0  # 归一化信号平均功率（瑞利包络功率均值）
    x_lut, am_lut = _rand_curve(porder, dlt, lut_long)  # AM-AM 失真曲线，单位 dB
    _, pm_lut = _rand_curve(porder, dlt, lut_long)  # AM-PM 失真曲线，单位度
    lut = 1.0 - 10.0 ** (am_lut / 20.0) * np.exp(1j * pm_lut * np.pi / 180.0)  # 复数残余失真查找表

    p_max = p_avg * 10.0  # 索引上限：平均功率 + 10 dB
    p_grid = np.linspace(0.0, p_max, lut_long)  # 各索引对应的包络功率
    pdf_p = np.exp(-p_grid / p_avg) / p_avg  # 瑞利包络功率（指数分布）概率密度

    # 去加权平均：EVM 的复增益对齐会吸收公共残余 L̄=E[p·L]/E[p]，
    # 先减去 L̄，使 dis_snr 直接对应“增益对齐后”的失真功率，避免显示 SNR 大幅离散。
    wgt = p_grid * pdf_p  # 加权项 p·f(p)
    mean_int = np.sum(0.5 * (wgt[1:] * lut[1:] + wgt[:-1] * lut[:-1]) * np.diff(p_grid))  # ∫p·L·f(p)dp
    lut_mean = mean_int / p_avg  # 加权平均残余 L̄
    lut = lut - lut_mean  # 去掉随包络不变的公共复增益/相位

    integrand = p_grid * np.abs(lut) ** 2 * pdf_p  # 剩余波动功率积分项 p·|L−L̄|²·f(p)
    p_dis0 = float(np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(p_grid)))  # 梯形积分
    # 按波动功率定标：E[p·|L−L̄|²]/p_avg = 10^(−dis_snr/10)
    scale = np.sqrt(p_avg / (p_dis0 * 10.0 ** (dis_snr / 10.0)))  # 使增益对齐后 P_s/P_dis=dis_snr
    lut = lut * scale  # 缩放查找表

    if plot:  # AM-AM 与 AM-PM 画到同一张图（双纵轴）
        fig, ax = plt.subplots()
        ln_am, = ax.plot(x_lut, am_lut, "b-", label="AM-AM 失真")
        ax.set_xlabel("归一化包络功率"), ax.set_ylabel("AM-AM 失真 (dB)", color="b")
        ax2 = ax.twinx()
        ln_pm, = ax2.plot(x_lut, pm_lut, "r-", label="AM-PM 失真")
        ax2.set_ylabel("AM-PM 失真 (度)", color="r")
        ax.grid(True)
        ax.legend([ln_am, ln_pm], [ln_am.get_label(), ln_pm.get_label()], loc="best")
        ax.set_title(f"无记忆残余失真（porder={porder}，抖动=3 dB / 3°，dis_snr={dis_snr:g} dB）")
        fig.tight_layout()
    return lut


def lut_sig(s: Vector, lut: Vector, nbit: int = 16, pwr: float = -15.0):
    """按包络功率查表（平均功率 +10 dB 硬削峰、取整索引），返回过表后的信号 s+s_dis。

    输入 s 的包络功率在 p_avg+10 dB 处硬削峰，再按 lut 长度量化并就近取整索引，
    直接读取复数查找表得到失真分量 s_dis=s·LUT[idx]，输出 y=s+s_dis。

    Args:
        s (Vector): 输入复信号，功率尺度按 nbit 定点满量程（LSB）计。
        lut (Vector): 复数查找表，索引 0~N-1 对应包络功率 0~P_avg+10 dB。
        nbit (int): 信号 bit 位宽，决定满量程幅度 2^(nbit-1)。
        pwr (float): 信号功率 (dBFS)。

    Returns:
        y (Vector): 过表后的信号 y=s+s_dis，其中 s_dis 为失真分量。

    Note:
        平均功率 p_avg=2^(2(nbit-1))·10^(pwr/10)（pwr 为负 dBFS 时低于满量程）；查表不做插值。

    Author: 戴征坚
    """
    p_avg = 2.0 ** (2 * (nbit - 1)) * 10.0 ** (pwr / 10.0)  # 信号平均功率（满量程功率按 dBFS 折算）
    p_max = p_avg * 10.0  # 索引上限：平均功率 + 10 dB
    idx_f = np.clip(np.abs(s) ** 2 / p_max, 0.0, 1.0)  # 包络功率缩放并硬削峰到 [0, 1]
    idx = np.rint(idx_f * (lut.size - 1)).astype(int)  # 量化到 lut 长度并就近取整索引
    s_dis = s * lut[idx]  # 失真分量
    y = s + s_dis  # 过表后的信号
    return y


def memoryless_pa(x: Vector, dis_snr: float, dis_diff_ratio: float, nbit: int, pwr: float,
                  lut_same: Vector | None = None):
    """无记忆 DPD+PA 失真模型：公共 LUT 与各通道差异 LUT 加权混合后过表。

    用于 full_chain_simu 等仿真中替代 simp_pa 的 DPD+PA 失真：先用 lut_memoryless
    生成一组差异化残余失真 LUT（除 dis_snr 外均用默认参数），再与各通道公共 LUT
    按功率比重开根号加权混合，最后用 lut_sig 对输入信号过表。
    不提供 lut_same 时仅在函数内部生成差异化 LUT（等效 dis_diff_ratio=1）。

    Args:
        x (Vector): 输入信号向量，功率尺度按 nbit 定点满量程（LSB）计。
        dis_snr (float): 差异化失真 LUT 的信噪比 (dB)。
        dis_diff_ratio (float): 各通道差异化失真所占比重，0~1；lut_same 为 None 时忽略。
        nbit (int): 信号 bit 位宽，决定满量程幅度 2^(nbit-1)。
        pwr (float): 信号功率 (dBFS)。
        lut_same (Vector | None): 各通道相同的失真 LUT；默认 None 表示不提供。

    Returns:
        s_dpdpa (Vector): 过表后的失真信号。

    Note:
        提供 lut_same 时 lut=sqrt(1-dis_diff_ratio)·lut_same+sqrt(dis_diff_ratio)·lut_diff；
        不提供时 lut=lut_diff（等效 dis_diff_ratio=1）。
        权重按功率比重开根号，两 LUT 功率相同时混合后功率保持为 dis_snr 对应值；
        查表按包络功率 +10 dB 硬削峰、取整索引，不做插值。

    Author: 戴征坚
    """
    lut_diff = lut_memoryless(dis_snr)  # 差异化失真 LUT，其余参数用默认值
    if lut_same is None:  # 未提供公共 LUT：仅用差异化 LUT，等效 dis_diff_ratio=1
        lut = lut_diff
    else:
        if not 0.0 <= dis_diff_ratio <= 1.0:
            raise ValueError("dis_diff_ratio 必须在 0~1 之间！")
        if lut_same.size != lut_diff.size:
            raise ValueError("lut_same 与 lut_diff 长度必须一致！")
        w_same, w_diff = np.sqrt(1.0 - dis_diff_ratio), np.sqrt(dis_diff_ratio)  # 功率比重开根号
        lut = w_same * lut_same + w_diff * lut_diff  # 公共与差异失真加权混合
    s_dpdpa = lut_sig(x, lut, nbit, pwr)  # 过表得到失真后的信号
    return s_dpdpa


def ue_recv(ofdm: dict, mimo: dict, trans: dict, time_in: ndarray, grid_tx: ndarray | None = None):
    """UE 接收处理：OTA 空口、加噪、DDC 抽取与 OFDM 解调。

    Args:
        ofdm (dict): 物理层参数字典，含 N_fft、N_rb、N_sc_rb、N_symb_slot、N_dmrs、qam 等。
        mimo (dict): MIMO/天线参数字典，含阵列参数及 ue_theta/ue_phi/ue_tau/ue_gain/ue_phase/ue_noi。
        trans (dict): 传导通道参数字典，含 up0、up1（用于 DDC 抽取）。
        time_in (ndarray): 天线域输入信号 [n_ant, N]（DIF 速率）。
        grid_tx (ndarray | None): 发端端口网格 [n_port, N_sc, N_symb]；给出时 UE EVM 以发端真值符号为参考。

    Returns:
        bits_rx (ndarray): 各 UE 解调比特 [n_ue, n_bit]。
        evm (Vector): 各 UE 的 EVM (%)。
        grid_rx (ndarray): 各 UE 的接收频域网格 [n_ue, N_sc, N_symb]。
        tau_rx (Vector): 各 UE 的时延估计（采样点）。

    Note:
        先用 ota_ue 做多天线空间合成并按 ue_* 施加时延/增益/相位，再逐 UE 加噪、
        按 up0*up1 抽取回基带，最后调用 nr_ofdm_demod 完成 CP/FFT/DMRS 均衡/QAM 解调。
        ue_* 长度须等于端口数，第 i 个 UE 解调第 i 个 DMRS 端口。

    Author: 戴征坚
    """
    s = np.atleast_2d(time_in)
    ant = mmdlib.ant_config(n_row=mimo["n_row"], n_sub_row=mimo["n_sub_row"], n_col=mimo["n_col"],
                            n_polar=mimo["n_polar"], freq=ofdm["freq"],
                            dx_wave=mimo["dx_wave"], dy_wave=mimo["dy_wave"])
    if s.shape[0] != ant["n_row"] * ant["n_col"]:
        raise ValueError("输入通道数必须等于阵元数！")

    ue_keys = ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi")
    if any(mimo.get(key) is None for key in ue_keys):
        raise ValueError("mimo UE 参数未初始化，请先调用 global_para_pro！")
    ue_theta = np.atleast_1d(mimo["ue_theta"])
    n_ue = len(ue_theta)
    if n_ue != mimo["n_port"]:
        raise ValueError("UE 数必须等于端口数！")
    for key in ("ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi"):
        if len(np.atleast_1d(mimo[key])) != n_ue:
            raise ValueError("{} 长度必须等于 UE 数 {:d}！".format(key, n_ue))

    s_ue = mmdlib.ota_ue(s, ant, ue_theta, np.atleast_1d(mimo["ue_phi"]), mimo["ue_tau"],
                         mimo["ue_gain"], mimo["ue_phase"])  # OTA 空口接收
    ue_noi = np.atleast_1d(mimo["ue_noi"])
    s_ue = np.array([mdlib.awgn(s_ue[i], ue_noi[i]) for i in range(n_ue)])  # 逐 UE 加噪
    up = int(trans["up0"]) * int(trans["up1"])
    s_bb = np.array([mdlib.resamp(s_ue[i], 1, up) for i in range(n_ue)])  # DDC 抽取到基带

    bits_rx, evm, grid_rx, tau_rx = [], [], [], []
    for i in range(n_ue):
        _, evm_i, bits_i, grid_i, tau_i = odlib.nr_ofdm_demod(s_bb[i], ofdm, mimo["n_port"], port=i, grid_tx=grid_tx)
        bits_rx.append(bits_i), evm.append(evm_i)
        grid_rx.append(grid_i), tau_rx.append(tau_i)
    return np.array(bits_rx), np.array(evm), np.array(grid_rx), np.array(tau_rx)


