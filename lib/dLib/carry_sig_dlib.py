"""
载波信号生成函数
  作者：戴征坚
  修改说明（V1.0）：时间：2026/6/06:修改人：戴征坚
  修改内容：重新整理库，并调试OK
  子函数说明：
  sig_calibration：按 bit 位宽与 dBFS 功率对复信号做增益定标并取整
  gen_cpf_fil：生成 CFR 的多载波原型滤波器（移频、功率加权、相加后归一化）
  gen_cpg：削峰 CPG 生成函数，得到滤波后的峰值抵消脉冲
  peak_search：峰值搜索，滑动窗范围内仅保留一个最大峰值
  cfr：实现约定的简单削峰功能，支持 0/2/4 倍插值的多相削峰，输出 EVM 恶化值
  dif_duc：完整的数字中频（载波插值、NCO 合路、CFR 削峰、CFR 后插值）
"""

# region 导入库
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray

import math_dlib as mlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名
# endregion


_DIF_DEFAULTS = {  # 用于dif_duc子函数的默认参数处理
    "fs": 122.88,  # float，基带采样率
    "nbit_dfe": 16,  # int，DFE的位宽
    "pwr_dfe": -17.0,  # float，DFE的信号功率，dBFS
    "rcf": np.array([1]),  # Vector，载波成形滤波器，默认bulvb
    "up0": 2,  # int,载波信号到NCO插值倍数
    "up1": 0,  # int,NCO合路信号到CFR的插值倍数
    "up3": 2,  # int,CFR后到DPD的插值倍数
    "cfr_gate": -9.0,  # float，CFR的门限值，dBFS（峰均比为门限-功率）
    "bw": [100],  # float，信号带宽
    "NCO": [0],  # list[float]，各个载波的频点
    "pwr": [0],  # float，各个载波功率比例（相对功率差dB）
}


def sig_calibration(s0: Vector, nbit: int, pwr: float):
    """按 bit 位宽与 dBFS 功率对复信号做增益定标并取整。

    Args:
        s0 (Vector): 输入信号向量（复信号）。
        nbit (int): bit 位宽。
        pwr (float): 定标后的信号功率 (dBFS)。

    Returns:
        s (Vector): 经增益调整并取整后的信号（复信号）。

    Author: 戴征坚
    """
    pwr1 = 2 ** (nbit - 1) * 10 ** (pwr / 20)  # 满量程折合的定标系数
    pwr2 = np.sqrt(np.mean(np.abs(s0) ** 2))  # 输入信号 RMS
    s = np.round(s0 * pwr1 / pwr2)  # 增益定标后取整（实部/虚部分别取整）
    return s


def gen_cpf_fil(fs: float, bw: list, nco: list, pwr: list):
    """生成 CFR 的多载波原型滤波器（CPF）。

    Args:
        fs (float): 基带采样率。
        bw (list): 信号带宽向量（各个载波的带宽）。
        nco (list): 信号频点向量（各个载波的频点）。
        pwr (list): 各个载波的相对功率差 (dB)。

    Returns:
        cpf_fil (Vector): 多载波 CFR 原型滤波器（最大幅度为 1）。

    Author: 戴征坚
    """
    nc = len(bw)  # 载波数
    # 各个载波的原型滤波器（按 2 倍速率使用：设计边缘取 0.4bw/2、0.5bw/2）
    fil_list = [mlib.eqr_fir(fs, b * 0.4 / 2, b * 0.5 / 2, ap=1, astop=35) for b in bw]
    n_fil = max(len(fil) for fil in fil_list)  # 统一滤波器长度
    cpf_fil = np.zeros(n_fil, complex)
    for i in range(nc):
        n_pad = n_fil - len(fil_list[i])  # 补零个数
        zp0 = np.zeros(n_pad // 2, complex)  # 左补零
        zp1 = np.zeros(n_pad - n_pad // 2, complex)  # 右补零
        tmp_fil = np.concatenate([zp0, fil_list[i], zp1])  # 补齐滤波器长度
        tmp_cpf = mlib.nco(tmp_fil, 2 * fs, nco[i]) * 10 ** (pwr[i] / 20)  # 搬到载波频点并按功率加权
        cpf_fil += tmp_cpf * np.exp(-1j * np.pi * nco[i] * (n_fil - 1) / (2 * fs))  # 补偿中心相位
    return cpf_fil / np.max(np.abs(cpf_fil))  # 最大值为 1


def gen_cpg(pp: Vector, ddc_posi: Vector, cpg_fil: Vector, n_cpg: int, n_up_samp: int):
    """得到滤波后的峰值抵消脉冲（CPG）。

    Args:
        pp (Vector): 待抵消的峰值。
        ddc_posi (Vector): 峰值抽取的位置。
        cpg_fil (Vector): 跟信号频谱相关的 CPG 滤波器。
        n_cpg (int): 总的 CPG 个数。
        n_up_samp (int): 削峰插值倍数。

    Returns:
        cpg (Vector): 滤波后的抵消脉冲。

    Author: 戴征坚
    """
    # CPG 滤波器处理，除了中心归一外，要使得 cpg_fil 系数为 4N+1
    cpg_fil = cpg_fil / max(abs(cpg_fil))  # CPG 滤波器中间的最大值必须为 1
    if np.mod((len(cpg_fil) - 1), 4) != 0:
        cpg_fil = np.concatenate([[0], cpg_fil, [0]])
    fil1 = cpg_fil[::2]  # 滤波器奇数项
    fil2 = np.hstack((0, cpg_fil[1::2]))  # 滤波器偶数项
    nf = int((len(fil1) - 1) / 2)  # 滤波器半长
    cal_cpg = 0  # CPG 使用计数
    cal_ovf = 0  # CPG 使用不够次数计数
    posi_cpg = np.zeros(n_cpg)  # CPG 位置，用于 CPG 的释放
    pad_zero = np.zeros(nf)  # 序列扩展加 0 处理，避免 CPG 的滤波点数不够
    pp = np.concatenate([pad_zero, pp, pad_zero])
    ddc_posi = np.concatenate([pad_zero, ddc_posi, pad_zero])
    cpg = np.zeros(len(pp), complex)
    for i0 in range(len(pp)):
        if abs(pp[i0]) > 0:  # 信号峰值所在
            if cal_cpg >= n_cpg:  # CPG 给占用
                if i0 - posi_cpg[n_cpg - 1] > 2 * nf:
                    cal_cpg = cal_cpg - 1  # 超过滤波器长度，释放 CPG
            if cal_cpg < n_cpg:  # 还有 CPG 空余
                # CPG 滤波，峰值抽取 0~3 的位置，只有位置 0 用 cpg_fil[::2]
                if np.mod(ddc_posi[i0], n_up_samp) == 1:
                    cpg[i0 - nf : i0 + nf + 1] += pp[i0] * fil1
                else:
                    cpg[i0 - nf : i0 + nf + 1] += pp[i0] * fil2
                cal_cpg += 1
                posi_cpg = np.hstack((i0, posi_cpg[:-1]))
            else:
                cal_ovf += 1
    cpg = cpg[nf:-nf]  # 信号截短
    return cpg


def peak_search(s_peak: Vector, win_len: int = 16):
    """峰值搜索：在滑动窗范围内仅保留一个最大峰值点。

    Args:
        s_peak (Vector): 峰值信号（已检测出的候选峰值）。
        win_len (int): 滑动窗口长度，默认 16 点。

    Returns:
        abs_peak (Vector): 筛选后的峰值信号（每个滑动窗内仅保留最大峰值）。

    Author: 戴征坚
    """
    n = len(s_peak)
    abs_peak = np.zeros(n)
    idx_peak = np.nonzero(s_peak > 0)[0]  # 所有非零峰值的位置
    npeak = len(idx_peak)
    if npeak == 0:
        return abs_peak
    if npeak == 1:
        return s_peak.copy()
    # 滑动窗口峰值搜索
    i = 0
    while i < npeak:
        curr_idx = idx_peak[i]  # 当前峰值位置
        max_val, max_pos = s_peak[curr_idx], i
        j = i + 1  # 向前搜索窗口内的峰值
        while j < npeak and idx_peak[j] - curr_idx < win_len:
            if s_peak[idx_peak[j]] > max_val:
                max_val, max_pos = s_peak[idx_peak[j]], j
            j += 1
        abs_peak[idx_peak[max_pos]] = max_val  # 仅保留窗口内的最大峰值
        i = j if j > i else i + 1  # 移动到下一个窗口的起始位置
    return abs_peak


def cfr(s: Vector, cpg_fil: Vector, gate: float, n_up: int = 2):
    """实现约定的简单削峰功能，支持 0/2/4 倍插值的多相削峰。

    Args:
        s (Vector): 待削峰信号，必须是向量。
        cpg_fil (Vector): 跟信号频谱相关的 CPG 滤波器，fs 是原始信号的 n_up 倍。
        gate (float): 削峰门限（信号幅度门限）。
        n_up (int): 削峰上采样倍数，支持 0/2/4 倍，默认 2。

    Returns:
        s_cfr (Vector): 削峰后输出的信号。
        evm (float): s 与 s_cfr 的 EVM 恶化值 (%)。

    Note:
        峰值搜索门限、peak window、CPG 个数、削峰级联、峰值窗、半带插值滤波器等均在该函数内设置。

    Author: 戴征坚
    """
    if n_up not in (0, 2, 4):
        raise TypeError("n_up 仅支持 0/2/4！")
    # 半带插值滤波器（eqr_fir 归一化设计，fs=2：fpass + fstop = fs/2 的半带对称）
    cfr_hb_coef0 = mlib.eqr_fir(2, 0.4, 0.6, ap=0.1, astop=50)  # 2 倍插值半带滤波器
    cfr_hb_coef1 = mlib.eqr_fir(2, 0.2, 0.8, ap=0.1, astop=50)  # 4 倍插值的第二级半带滤波器
    # 开始削峰主程序
    dect_th = np.array([0, 0, 0])  # 削峰搜索门限，通常第一级削峰门限可以比削峰门限更高一点
    win_peak = np.array([16, 8, 3]) * 1  # 峰值窗，每级所有的一定窗长内的峰值
    n_cpg = 12  # 每级削峰的 CPG 个数
    n_series = 3  # 削峰的级数
    n_win = n_up if n_up > 0 else 1  # 峰值抽取窗口（不插值时逐点抽取）
    s_cfr = s.copy()  # 削峰后信号
    cfr_gate = np.array([gate, gate, gate])
    # 多级削峰
    for i0 in range(n_series):
        # 信号插值：0 倍不插值；2 倍一级半带；4 倍两级半带
        if n_up == 0:
            s_up = s_cfr
        else:
            tmp = np.zeros(2 * len(s_cfr), complex)
            tmp[::2] = s_cfr * 2
            s_up = np.convolve(cfr_hb_coef0, tmp, "same")  # 第一级：2 倍插值
            if n_up == 4:
                tmp = np.zeros(2 * len(s_up), complex)
                tmp[::2] = s_up * 2
                s_up = np.convolve(cfr_hb_coef1, tmp, "same")  # 第二级：再 2 倍插值
        # 高速率下的峰值抽取
        nn = len(s_cfr)  # 原始数据点数
        mm = len(s_up)  # 插值后数据点数
        s_abs = abs(s_up)  # 模值
        s_phai = np.angle(s_up)  # 相位
        ddc_abs = np.zeros(nn)  # 峰值的模值
        ddc_phai = np.zeros(nn)  # 峰值的相位
        ddc_posi = np.zeros(nn)  # 峰值的位置
        # 得到高速率下的峰值
        for i1 in range(0, mm, n_win):
            max_p = int(np.argmax(s_abs[i1 : i1 + n_win]))  # 窗口内最大峰值位置（取第一个最大值）
            ddc_posi[int(i1 / n_win)] = max_p
            ddc_abs[int(i1 / n_win)] = s_abs[i1 + max_p]
            ddc_phai[int(i1 / n_win)] = s_phai[i1 + max_p]
        # 对高速率下抽取的峰值信号进行峰值搜索
        s_peak = np.zeros(nn)
        tmp0 = np.zeros(nn)  # 峰值脉冲
        tmp1 = ddc_abs - cfr_gate[i0] - dect_th[i0]  # 信号-削峰门限-峰值搜索门限
        idx_peak = np.where(tmp1 > 0)
        tmp0[idx_peak] = ddc_abs[idx_peak]
        for i1 in range(1, nn - 1):
            if np.logical_and(tmp0[i1] > tmp0[i1 - 1], tmp0[i1] >= tmp0[i1 + 1]):
                s_peak[i1] = tmp0[i1]
        # peak window 峰值搜索，在滑动的峰值窗长下找到最大峰值
        abs_peak = peak_search(s_peak, win_peak[i0])
        phai_peak = np.zeros(nn)
        idx_peak = np.nonzero(abs_peak > 0)[0]
        phai_peak[idx_peak] = ddc_phai[idx_peak]
        # 将噪声滤波后，去抵消峰值
        noi_peak = np.zeros(len(abs_peak))
        noi_peak[idx_peak] = abs_peak[idx_peak] - cfr_gate[i0]
        pp = noi_peak * np.exp(1j * phai_peak)
        cpg = gen_cpg(pp, ddc_posi, cpg_fil, n_cpg, n_win)
        s_cfr = s_cfr - cpg
    _, evm = mlib.cal_nmse(s_cfr, s)  # 削峰前后 EVM 恶化值 (%)
    return s_cfr, evm


def dif_duc(s: ndarray, dif: dict, plot: str | None = None):
    """完整的数字中频（DUC）：载波插值、NCO 合路、定标、CFR 削峰及 CFR 后插值。

    Args:
        s (ndarray): 基带信号矩阵（二维：载波数 × 信号长度，每行一个载波）。
        dif (dict): DUC 参数字典（fs、bw、NCO、pwr、up0、up1、up3、cfr_gate、pwr_dfe 等），
            缺省键取 _DIF_DEFAULTS。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        s_dpd (ndarray): CFR 后再插值 up3 倍的输出信号。
        s_cfr (ndarray): CFR 削峰后的信号。
        s_cfr_in (ndarray): CFR 输入信号（NCO 合路后插值 up1 倍）。

    Author: 戴征坚
    """
    dif = {**_DIF_DEFAULTS, **dif}  # 缺省键取默认值，输入键覆盖
    fs, up0, up1, up3 = dif["fs"], int(dif["up0"]), int(dif["up1"]), int(dif["up3"])
    bw, nco, pwr = dif["bw"], dif["NCO"], dif["pwr"]
    s = np.atleast_2d(s)  # 单载波时扩展成矩阵
    if s.shape[0] != len(bw):
        raise ValueError("s 的行数必须等于载波数！")
    # 1. 各载波插值 up0 倍，NCO 移频并按相对功率加权累加
    s0 = np.zeros(up0 * s.shape[1], complex)
    for i in range(s.shape[0]):
        tmp = mlib.resamp(s[i], up0, 1) * 10 ** (pwr[i] / 20)  # 插值并加权
        s0 += mlib.nco(tmp, fs * up0, nco[i])  # NCO 移频累加
    # 2. NCO 合路信号按位宽与 dBFS 功率定标
    s0 = sig_calibration(s0, dif["nbit_dfe"], dif["pwr_dfe"])
    # 3. 合路信号再插值 up1 倍，得到 CFR 输入
    s_cfr_in = mlib.resamp(s0, up1, 1)
    # 4. CFR 削峰：门限由 dBFS 门限与信号功率之差换算（par = cfr_gate - pwr_dfe）
    cpg_fil = gen_cpf_fil(fs * up0 * up1, bw, nco, pwr)  # CFR 原型滤波器
    gate = np.sqrt(np.mean(np.abs(s_cfr_in) ** 2)) * 10 ** ((dif["cfr_gate"] - dif["pwr_dfe"]) / 20)
    s_cfr, _ = cfr(s_cfr_in, cpg_fil, gate)  # 削峰后信号
    # 5. CFR 后插值 up3 倍，送入 DPD
    s_dpd = mlib.resamp(s_cfr, up3, 1)
    if plot is not None:
        # 各个节点信号的频谱
        mlib.psd(s0, fs * up0, plot=plot + "up0后NCO合路", legend="up0 后 NCO 合路")
        mlib.psd(s_cfr_in, fs * up0 * up1, plot=plot + "up1后CFR输入", legend="up1 后 CFR 输入")
        mlib.psd(s_cfr, fs * up0 * up1, plot=plot + "CFR输出", legend="CFR 输出")
        mlib.psd(s_dpd, fs * up0 * up1 * up3, plot=plot + "up3后DUC输出", legend="up3 后 DUC 输出")
        # CFR 输出与削峰误差的频谱画在一起
        mlib.psd(s_cfr, fs * up0 * up1, plot=plot + "CFR输出与误差", legend="CFR 输出")
        mlib.psd(s_cfr_in - s_cfr, fs * up0 * up1, plot=plot + "CFR输出与误差", legend="削峰误差")
        # CPG 滤波器特性（系数按 2 倍 CFR 速率使用）
        mlib.show_fir(cpg_fil, 2 * fs * up0 * up1, plot=plot + "CPG滤波器特性")
    return s_dpd, s_cfr, s_cfr_in

