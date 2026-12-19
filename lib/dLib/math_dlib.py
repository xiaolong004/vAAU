"""
中射频算法常用基础数学函数库
  作者：杨亮东、戴征坚
  修改说明（V1.0）：时间：2023/6/06:修改人：戴征坚，杨亮东
  修改内容：讨论和定稿V1.0版本，并调试OK
  修改说明（V2.0）：时间2025/12/01：修改人：戴征坚
  修改内容：重新整理和梳理函数
  修改说明（V3.0）：时间2026/10/14：修改人：戴征坚
  修改内容：AI优化和重构
  子函数说明：
  eqr_fir：等波纹低通滤波器设计，功能等效于 MATLAB 的 firpm
  show_fir：显示 FIR 滤波器频响特性
  rand_h：用多项式产生随机实数曲线（模拟随机幅频/群时延特性）
  gen_rand_fir：生成随机 FIR 滤波器系数（可控幅频与群时延波动）
  gen_h：根据已知幅频响应生成 FIR 滤波器系数（频域 LS / 频率采样法）
  eq：EQ 均衡滤波器系数求取（非因果对齐的奇数个复系数）
  gen_sig：生成一定带宽的宽带复信号（能量归一）
  psd：功率谱密度计算
  sig_sta：计算信号的统计特征（功率/最大幅度/峰均比）
  cal_nmse：归一化均方误差 NMSE 与 EVM 计算
  awgn：添加高斯白噪声（仅支持复数）
  cal_rho：计算信号相关系数 rho
  ccdf：画信号的 CCDF 曲线图
  add_win：对信号首尾加 blackman 窗
  nco：信号移频
  resamp：信号重采样（抛掉滤波器拖尾影响的点）
  hilb：信号希尔伯特分离成上下两个边带
  iq_comp：IQ 不平衡盲校准（含去直流，仅适用于不跨零频信号）
  zc_gen：生成采样率 fs、带宽 bw、长度 n 的时域 ZC 序列（频域/时域法）
  align_dly：x、y 的时延求取（y 滞后 x），返回时延值与对齐后的信号
"""
# region 导入函数库和一些全局处理
from pyexpat import model

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
from scipy import signal
import scipy.integrate as sitg
from typing import Optional, Annotated

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名
N_BAND = 512  # 随机曲线关心带宽内的固定点数（rand_h 与 gen_rand_fir 共用）

# endregion


def eqr_fir(fs: float, fpass: float, fstop: float, ap: float = 0.01, astop: float = 81, plot: str | None = None):
    """等波纹低通滤波器设计，功能等效于 MATLAB 的 firpm。

    Args:
        fs (float): 采样率。
        fpass (float): 通带截止频率。
        fstop (float): 阻带截止频率。
        ap (float): 通带波纹度 (dB)，范围 0.001~0.1。
        astop (float): 阻带衰减 (dB)。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        hfilt (Vector): FIR 滤波器系数。

    Example:
        hfilt = eqr_fir(fs=983.04, fpass=360, fstop=380, ap=0.005, astop=80, plot="FIR filter")

    Author: 杨亮东，戴征坚
    """
    # 检查参数，避免滤波器阶数过高
    if (fstop - fpass) / fs < 0.0005:
        raise TypeError("设计滤波器参数不合理，过渡带太窄了！")

    delta1 = (10 ** (ap / 20) - 1) / (10 ** (ap / 20) + 1)  # 通带波纹度容限值
    delta2 = (1 + delta1) * 10 ** (-astop / 20)  # 阻带波纹度容限值
    while True:
        M = int((-20 * np.log10(np.sqrt(delta1 * delta2)) - 13) / (14.6 * (fstop - fpass) / fs)) + 1
        if M % 2:  # 确保 M 为奇数
            break
        astop += 0.1
        delta2 = (1 + delta1) * 10 ** (-astop / 20)

    hfilt = signal.remez(numtaps=M, bands=[0, fpass, fstop, 0.5 * fs], desired=[1, 0], weight=[delta2, delta1], fs=fs)
    if plot is not None:
        freq, H = signal.freqz(hfilt, worN=2048, whole=True, fs=2)  # 滤波器频响
        freq = np.fft.fftshift(freq)
        freq[: len(freq) // 2] -= 2
        H = np.fft.fftshift(H)
        plt.figure(num=plot, tight_layout=True), plt.subplot(211)
        plt.stem(np.arange(len(hfilt)), hfilt, linefmt="-.", markerfmt="o", basefmt="-", label=f"FIR滤波器系数(ord={M})")
        plt.xlabel("阶数"), plt.ylabel("幅值"), plt.grid(True), plt.legend()
        plt.subplot(212)
        lab = f"Fpass={fpass}  Fstop={fstop}\nAp={ap}dB  As={round(astop, 1)}dB"
        plt.plot(freq * fs / 2, 20 * np.log10(np.abs(H)), lw=2, label=lab)
        plt.xlabel(f"频率 MHz (fs={fs})"), plt.ylabel("幅值 dB"), plt.grid(True), plt.legend(loc="lower left")
    return hfilt


def show_fir(filt: Vector, fs: float = 1, nfft: int = 2048, plot: str | None = None):
    """显示 FIR 滤波器频响特性。

    Args:
        filt (Vector): FIR 滤波器系数。
        fs (float): 采样率 MHz，默认 1。
        nfft (int): FFT 点数，默认 2048。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        freq (Vector): 频率响应。
        H (Vector): 相位响应。

    Author: 杨亮东，戴征坚
    """
    freq, H = signal.freqz(filt, worN=nfft, whole=True, fs=2)  # 滤波器频响
    freq = np.fft.fftshift(freq)
    freq[: len(freq) // 2] -= 2
    H = np.fft.fftshift(H)
    freq = freq * fs / 2
    if plot is not None:
        plt.figure(num=plot, tight_layout=True), plt.subplot(211)
        plt.plot(freq, 20 * np.log10(np.abs(H)), lw=2, label="Freq Response - Mag")
        plt.xlabel("频率 MHz"), plt.ylabel("幅值 dB"), plt.grid(True), plt.legend()
        plt.subplot(212)
        plt.plot(freq, np.angle(H), lw=2, label="Freq Response - Phase")
        plt.xlabel("频率 MHz"), plt.ylabel("相位 rad"), plt.grid(True), plt.legend()
    return freq, H


def rand_h(order: int, bw: float, dlt: float = 1, plot: str | None = None):
    """用多项式产生一定范围内的随机实数曲线，用于模拟随机幅频响应或群时延特性。

    整条曲线由同一个多项式在频点上取值得到：带内（带宽比例 bw，取中间部分）落在多项式取值
    区间的中部，带外是同一多项式的自然延伸，不做分段拼接，故全程连续、无段间折角。随后减去
    一个线性斜坡，使首尾两点取值相等（首尾相接）——斜坡只是一次项，不改变多项式阶数，整条
    曲线仍是同一个 order 阶多项式。最后零均值并按 dlt 定标，使关心带宽内的最大最小值之差
    恰为 dlt；若带外自然延伸的波动超过带内，则对超出带内范围的部分做限幅，保证带外最大
    波动不超过带内。

    Args:
        order (int): 多项式拟合的阶数，最小按 2 处理（1 阶是直线，带内无法既有起伏又首尾相等）。
        bw (float): 所关心的带宽（全带宽为 1，只关心中间部分，故 bw <= 1）。
        dlt (float): 关心带宽内曲线的最大最小值差异，默认 1。
        plot (str | None): 绘图名称，None 表示不画图（调试图：曲线 + 带内区域高亮）。

    Returns:
        curv (Vector): 随机曲线，长度由 bw 反推（带内固定 N_BAND 点且居中，全程为同一多项式）。

    Author: 戴征坚
    """
    order = max(2, int(order))  # 多项式最小阶数约定为 2：1 阶是直线，带内不可能有起伏
    n_freq = int(round(N_BAND / bw))  # 曲线总点数：带内占 bw 的比例，故全长由 bw 反推
    if (n_freq - N_BAND) % 2:
        n_freq += 1  # 保证带外左右点数相同，带内居中
    n_n = (n_freq - N_BAND) // 2  # 带外单侧点数
    y = np.random.rand(order * 2)  # 生成多倍多项式长度的随机点
    y = y / np.max(np.abs(y)) * dlt  # 强行将 delta 放大至要求范围
    coef = np.polyfit(np.arange(len(y)), y, order)  # 多项式系数
    curv = np.polyval(coef, np.linspace(1, len(y) - 1, n_freq))  # 整条曲线都取自同一个多项式
    curv = curv - (curv[0] - curv[-1]) / 2 * np.linspace(1.0, -1.0, n_freq)  # 减线性斜坡使首尾相接
    curv = curv - np.mean(curv[n_n:n_n + N_BAND])  # 带内均值为 0，不引入整体增益偏移
    band = curv[n_n:n_n + N_BAND]  # 关心带宽内的点
    span = np.max(band) - np.min(band)  # 带内最大最小值之差（拟合后会小于 y 的 dlt）
    if span > 0:  # 定标到 dlt；比例为正，定标后首尾相等与带内零均值都不受影响
        curv = curv / span * dlt
    band = curv[n_n:n_n + N_BAND]  # 定标后重新取带内点
    out_band = np.concatenate([curv[:n_n], curv[n_n + N_BAND:]])  # 带外点
    if out_band.size and (np.max(out_band) - np.min(out_band)) > dlt:  # 约束带外波动不超过带内
        curv = np.clip(curv, np.min(band), np.max(band))
    if plot is not None:  # 调试图：随机曲线 + 带内区域高亮
        plt.figure(plot, tight_layout=True), plt.plot(curv, "-b", label="random curve")
        plt.axvspan(n_n, n_n + N_BAND - 1, color="orange", alpha=0.2, label=f"band bw={bw:g}")
        plt.title(f"Random curve (order={order}, bw={bw:g}, dlt={dlt:g})")
        plt.xlabel("Frequency index"), plt.ylabel("Amplitude"), plt.grid(True), plt.legend()
    return curv


def gen_rand_fir(
    horder: int = 15,
    bw: float = 0.8,
    g_dlt: float = 3,
    gd_dlt: float = 0,
    porder: int = 5,
    plot: str | None = None,
):
    """生成随机 FIR 滤波器系数，可控制幅频响应和群时延波动。

    Args:
        horder (int): 时域滤波器的阶数，默认 15。
        bw (float): 关心的带宽（全带宽为 1），默认 0.8。
        g_dlt (float): 幅频响应波动范围 (dB)，默认 3。
        gd_dlt (float): 群时延波动范围 (sample)，默认 0。
        porder (int): 多项式拟合阶数（等效频响的拐点数），默认 5。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        h (Vector): FIR 滤波器系数。

    Author: 戴征坚
    """
    cal_snr = 30  # 加噪大小
    g = rand_h(porder, bw, g_dlt)  # 随机增益曲线
    gd = rand_h(porder, bw, gd_dlt)  # 随机群时延曲线
    nfft = len(g)  # 频域点数由曲线长度决定（g 与 gd 等长，带内恒为 N_BAND 点）
    ff = np.linspace(-np.pi, np.pi, nfft)  # 归一化频点
    p = -1 * sitg.cumulative_trapezoid(gd, ff, initial=0)  # 滤波器相频响应
    h_freq = 10 ** (g / 20) * np.exp(1j * p)  # 随机频响特性
    nn = (nfft - N_BAND) // 2  # 有效频率点范围标志（与 rand_h 的带内划分保持一致）
    vf, vh = ff[nn:nn + N_BAND], h_freq[nn:nn + N_BAND]  # 有效频点、有效频响
    r = np.zeros([len(vf), horder], complex)
    for i in range(horder):
        r[:, i] = np.exp(-1j * (i - horder // 2) * vf)  # 频率排序从正频开始
    rr = np.dot(r.conj().T, r)
    rz = np.dot(r.conj().T, vh)
    noi_val = np.max(np.abs(np.diag(rr))) * 10 ** (-cal_snr / 10)  # 加噪值
    rr += noi_val * np.eye(rr.shape[0], dtype=rr.dtype)  # 加噪
    rz[horder // 2] += noi_val
    h = np.dot(np.linalg.pinv(rr), rz)  # 频率 LS 求取时域 FIR 系数
    if plot is not None:
        H = np.exp(-1j * np.outer(ff, np.arange(horder) - horder // 2)) @ h  # 滤波器频响（中心化时基）
        gd_fir = -np.gradient(np.unwrap(np.angle(H)), ff)  # 滤波器群时延
        plt.figure(plot, tight_layout=True), plt.subplot(211)
        plt.plot(ff, g, label="原始随机增益 dB"), plt.plot(ff, 20 * np.log10(np.abs(H)), label="滤波器幅频 dB")
        plt.axvspan(-np.pi * bw, np.pi * bw, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
        plt.xlabel("角频率 rad"), plt.ylabel("幅度 dB"), plt.grid(True), plt.legend()
        plt.subplot(212)
        plt.plot(ff, gd, label="原始随机群时延 sample"), plt.plot(ff, gd_fir, label="滤波器群时延 sample")
        plt.axvspan(-np.pi * bw, np.pi * bw, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
        plt.xlabel("角频率 rad"), plt.ylabel("群时延 sample"), plt.grid(True), plt.legend()
    return h


def gen_h(h_freq: Vector, order: int, bw: float = 0.8, snr: float = 30, method: int = 0, plot: str | None = None):
    """根据已知幅频响应生成 FIR 滤波器系数。

    Args:
        h_freq (Vector): 幅频响应，按照 [-pi, pi] 的频率排列，为 2 的幂次方点，通常为链路的反特性。
        order (int): 拟合滤波器的阶数，必须为奇数。
        bw (float): 所关心的频率比例（全带宽为 1），默认 0.8。
        snr (float): 求取系数的加噪大小 (dB)，默认 30。
        method (int): 计算方法，0 频域 LS 法；1 频域采样法，默认 0。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        coef (Vector): 计算得到的均衡滤波器系数。

    Author: 戴征坚
    """
    nf = len(h_freq)  # 频域点数，为 2 的幂次方
    f = np.linspace(-np.pi, np.pi, nf)  # 频率归一化到 -pi~pi
    if method == 0:  # 频域 LS 法
        nn = int(nf * (1 - bw)) // 2  # 有效频率点范围标志
        vf, vh = f[nn:-nn], h_freq[nn:-nn]  # 有效频点、有效频响
        r = np.zeros([len(vf), order], complex)
        for i in range(order):
            r[:, i] = np.exp(-1j * (i - order // 2) * vf)  # 频率排序从正频开始
        rr = np.dot(r.conj().T, r)
        rz = np.dot(r.conj().T, vh)
        noi_val = np.max(np.abs(np.diag(rr))) * 10 ** (-snr / 10)  # 加噪值
        rr += noi_val * np.eye(rr.shape[0], dtype=rr.dtype)  # 加噪
        rz[order // 2] += noi_val
        coef = np.dot(np.linalg.pinv(rr), rz)
    elif method == 1:  # 频域采样法
        h = np.fft.ifftshift(np.fft.ifft(np.fft.fftshift(h_freq)))  # 频响转时域
        n0, n1 = nf // 2, order // 2
        coef = h[n0 - n1 : n0 + n1 + 1]  # 矩形窗截短到有效滤波器长度
    else:
        raise TypeError("method 仅支持 0/1！")
    if plot is not None:  # 结果观测
        ff, hh = show_fir(coef, nfft=nf)
        g = 20 * np.log10(np.abs(h_freq))  # 原始幅度
        p = np.unwrap(np.angle(h_freq))  # 原始相位
        gp = np.append(np.diff(-p)[0], np.diff(-p)) * nf / 2 / np.pi  # 原始群时延
        gg = 20 * np.log10(np.abs(hh))  # 拟合幅度
        pp = np.unwrap(np.angle(hh))  # 拟合相位
        gpp = np.append(np.diff(-pp)[0], np.diff(-pp)) * nf / 2 / np.pi - order // 2  # 拟合群时延
        plt.figure(plot + " 幅度拟合", tight_layout=True), plt.plot(ff, g, "-b", label="原始")
        plt.plot(ff, gg, label="FIR")
        plt.axvspan(-bw / 2, bw / 2, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
        plt.grid(True), plt.title("幅度拟合效果"), plt.legend()
        plt.figure(plot + " 群时延拟合", tight_layout=True), plt.plot(ff, gp, "-b", label="原始")
        plt.plot(ff, gpp, label="FIR")
        plt.axvspan(-bw / 2, bw / 2, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
        plt.grid(True), plt.title("群时延波动拟合效果"), plt.legend()
    return coef


def eq(z: Vector, x: Vector, order: int, noi: float = -30):
    """EQ 均衡滤波器系数求取，仅支持非因果对齐的奇数个复系数均衡。

    Args:
        z (Vector): 目标向量。
        x (Vector): 待均衡向量（指向 z）。
        order (int): 均衡滤波器阶数，必须为奇数。
        noi (float): 求取系数的加噪大小 (dB)，默认 -30。

    Returns:
        coef (Vector): 拟合的滤波器系数。

    Author: 戴征坚
    """
    order = order // 2 * 2 + 1  # 确保奇数
    n_row = len(z) - order + 1  # 处理信号的有效点数
    dly = order // 2  # 滤波器中心对称的点数
    z_t = z[dly:-dly]  # 抛掉滤波器阶数点的目标向量
    r = np.zeros([n_row, order], dtype=complex)
    for i in range(order):
        r[:, i] = x[order - 1 - i : order - 1 - i + n_row]
    rr = np.dot(r.conj().T, r)
    rz = np.dot(r.conj().T, z_t)
    noi_val = np.max(np.abs(np.diag(rr))) * 10 ** (noi / 10)  # 加噪值
    rr += noi_val * np.eye(rr.shape[0], dtype=rr.dtype)  # 加噪
    rz[dly] += noi_val
    coef = np.linalg.solve(rr, rz)
    return coef


def gen_sig(fs: float, bw: float, siglen: int):
    """生成一定带宽的宽带复信号，信号能量归一。

    Args:
        fs (float): 采样率。
        bw (float): 信号带宽。
        siglen (int): 信号长度。

    Returns:
        s (Vector): 生成的宽带信号。

    Author: 戴征坚
    """
    n = 1000  # 初始信号长度增加
    s0 = np.random.randn(siglen + n) + 1j * np.random.randn(siglen + n)
    h_filt = eqr_fir(fs, bw * 0.45, bw * 0.55, ap=0.05, astop=80)  # 低通滤波器系数
    s = signal.convolve(s0, h_filt, "same")[500 : 500 + siglen]  # 宽带信号（抛掉滤波器拖尾点）
    s = s / np.sqrt(np.mean(np.abs(s) ** 2))  # 能量归一
    return s


def psd(s: Vector, fs: float, nperseg: int = 1024, plot: str | None = None, legend: str | None = None):
    """功率谱密度。

    Args:
        s (Vector): 信号向量。
        fs (float): 采样率 (MHz)。
        nperseg (int): 分段求功率谱点数，983.04 速率应取 491.52 速率的 2 倍。
        plot (str | None): 绘图分组名，同一 plot 的多条曲线叠加到同一张图；None 表示不画图。
        legend (str | None): 曲线图例名称，None 时该曲线不进图例。

    Returns:
        freq (Vector): 频率，-fs/2~fs/2。
        psd (Vector): 功率谱密度 (dB/Hz)。

    Author: 戴征坚
    """
    # detrend=False：避免默认逐段去均值在带通信号 DC 处产生假谱线（段均值×窗和的泄漏）
    freq, psd = signal.welch(
        s, fs, window="blackman", nperseg=nperseg, noverlap=None, return_onesided=False, detrend=False
    )
    freq, psd = np.fft.fftshift(freq), np.fft.fftshift(psd)
    psd = 10 * np.log10(psd)
    if plot is not None:
        plt.figure(plot + " 功率谱密度"), plt.plot(freq, psd, label=legend if legend is not None else "_nolegend_")
        plt.xlabel("频率 MHz"), plt.ylabel("功率谱密度 dB/Hz"), plt.grid(True), plt.legend(), plt.xlim(-fs / 2, fs / 2)
    return freq, psd


def sig_sta(s: Vector, prt: str | None = None):
    """计算信号的统计特征：dB 功率、最大幅度、峰均比。

    Args:
        s (Vector): 信号向量。
        prt (str | None): print 标记，None 表示不打印。

    Returns:
        pwr_db (float): 信号平均功率 (dB)。
        s_max (float): 信号最大幅度。
        par (float): 峰值与平均功率的峰均比 (dB)。

    Author: 戴征坚
    """
    pwr = np.mean(np.abs(s) ** 2)  # 平均功率
    pwr_db = 10 * np.log10(pwr)
    s_max = np.max(np.abs(s))  # 最大幅度
    par = 10 * np.log10(np.max(np.abs(s) ** 2) / pwr)  # 峰均比
    if prt is not None:
        print(f"{prt}_PWR = {pwr_db:.2f}dB  MAX = {s_max:.2f}  PAR = {par:.2f}dB")
    return pwr_db, s_max, par


def cal_nmse(x: Vector, y: Vector, prt: str | None = None):
    """计算归一化均方误差 NMSE 与误差矢量幅度 EVM。

    Args:
        x (Vector): 信号向量。
        y (Vector): 参考信号向量。
        prt (str | None): print 标记，None 表示不打印。

    Returns:
        nmse (float): 归一化均方误差 NMSE (dB)。
        evm (float): 误差矢量幅度 EVM (%)。

    Author: 戴征坚
    """
    mse_ratio = np.sum(np.abs(x - y) ** 2) / np.sum(np.abs(y) ** 2)
    nmse = 10 * np.log10(mse_ratio)
    evm = np.sqrt(mse_ratio) * 100
    if prt is not None:
        print(f"{prt}_NMSE = {nmse:.2f}dB  EVM = {evm:.2f}%")
    return nmse, evm


def awgn(s: Vector, snr: float):
    """给复数信号添加高斯白噪声。

    Args:
        s (Vector): 待加入噪声的信号向量。
        snr (float): 加噪后的信噪比 (dB)。

    Returns:
        sn (Vector): 加噪后的信号向量。

    Author: 戴征坚
    """
    noi = np.random.randn(len(s)) + 1j * np.random.randn(len(s))
    s_pow, noi_pow = np.mean(np.abs(s) ** 2), np.mean(np.abs(noi) ** 2)
    sn = s + noi * 10 ** (-snr / 20) * np.sqrt(s_pow / noi_pow)
    return sn


def cal_rho(x: Vector, y: Vector, mode: str = "abs", prt: str | None = None):
    """计算信号相关系数 rho。

    Args:
        x (Vector): 信号向量。
        y (Vector): 信号向量。
        mode (str): 相关类型，'complex' 复数直接相关（不去均值）；'abs' 模值相关（去均值）。默认 'abs'。
        prt (str | None): print 标记，None 表示不打印。

    Returns:
        rho (float): 相关因子。

    Author: 戴征坚，杨亮东
    """
    if mode == "abs":
        data_x, data_y = np.abs(x) - np.mean(np.abs(x)), np.abs(y) - np.mean(np.abs(y))
    elif mode == "complex":
        data_x, data_y = x, y  # 直接相关：不去均值（非中心化）
    else:
        raise TypeError("mode must be 'complex' or 'abs'!")
    xy_std = np.sqrt(np.mean(np.abs(data_x) ** 2) * np.mean(np.abs(data_y) ** 2))
    rho = np.mean(data_x * data_y) / xy_std if mode == "abs" else np.abs(np.mean(data_x * data_y.conj()) / xy_std)
    if prt is not None:
        print(f"{prt}_{'模值' if mode == 'abs' else '复'}相关系数rho: {rho:.4f}")
    return rho


def ccdf(s: Vector, plot: str | None = None):
    """画信号的 CCDF 曲线图。

    Args:
        s (Vector): 输入信号向量。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        max_par (float): 最大峰值和均值比 (dB)。
        x (Vector): CCDF 曲线的 PAR 坐标。
        y (Vector): CCDF 曲线的概率坐标。

    Author: 戴征坚
    """
    ref_x = 512  # CCDF 概率分辨率
    s = np.reshape(s, (-1))  # 信号变成向量
    n = len(s)  # 信号点数
    p = abs(s) + 1e-10  # 信号模值
    pwr = np.mean(abs(p) ** 2)  # 信号平均功率
    par = 10 * np.log10(p**2) - 10 * np.log10(pwr)  # 信号峰均比
    max_par = max(par)  # 信号最大峰均比
    par_grid = np.round(par * ref_x / max_par)  # 将信号分成 ref_x 段
    y = np.zeros(ref_x)  # 概率
    for i in range(n):
        temp_p = int(par_grid[i])
        if temp_p > 0:
            y[:temp_p] += 1 / n
    x = np.arange(ref_x) * max_par / ref_x
    if plot is not None:
        plt.figure(), plt.xlabel("dB"), plt.ylabel("概率"), plt.title(plot)
        plt.semilogy(x, y, "-b."), plt.grid()
    return max_par, x, y


def add_win(s: Vector, n: int):
    """对信号首尾加 blackman 窗。

    Args:
        s (Vector): 输入信号向量。
        n (int): 窗长。

    Returns:
        s_win (Vector): 首尾加窗后数据。

    Author: 戴征坚
    """
    s_win = s.copy()  # 加窗后信号
    n2 = n // 2  # 窗长一半
    win_coef = np.blackman(n)  # blackman 窗系数
    s_win[:n2] = s_win[:n2] * win_coef[:n2]
    s_win[-n2:] = s_win[-n2:] * win_coef[n2:]
    return s_win


def nco(s: Vector, fs: float, f_nco: float):
    """信号移频。

    Args:
        s (Vector): 信号向量。
        fs (float): 信号采样率 (MHz)。
        f_nco (float): 移频频率 (MHz)。

    Returns:
        s_nco (Vector): 移频后信号。

    Author: 杨亮东
    """
    s_nco = s * np.exp(1j * 2 * np.pi * f_nco * (np.arange(len(s)) / fs))
    return s_nco


def resamp(s: Vector, up: int, down: int, h_fil: Vector | None = None):
    """信号重采样（抛掉滤波器拖尾影响的点）。

    Args:
        s (Vector): 待插值抽取信号向量。
        up (int): 插值倍数。
        down (int): 抽取倍数。
        h_fil (Vector | None): 滤波器系数，None 表示按 up/down 自动生成。

    Returns:
        s_out (Vector): 重采样后的信号。

    Author: 戴征坚
    """
    n = max(up, down)  # 最大插值抽取倍数，用于滤波器设计
    if h_fil is None:
        h_fil = eqr_fir(1, 0.40 / n, 0.50 / n, ap=0.01, astop=90)  # 低通滤波器系数
    s0 = np.zeros(up * len(s), complex)
    s0[::up] = s * up  # 插值
    s_out = np.convolve(s0, h_fil, mode="same")[::down]  # 滤波 + 抽取
    return s_out


def hilb(s: Vector):
    """信号希尔伯特分离成上下两个边带。

    Args:
        s (Vector): 信号向量。

    Returns:
        L (Vector): 输出的低边带信号。
        H (Vector): 输出的高边带信号。

    Author: 戴征坚
    """
    r_s, i_s = np.real(s), np.imag(s)
    r_s_hilb = np.imag(signal.hilbert(r_s))
    i_s_hilb = np.imag(signal.hilbert(i_s))
    L = awgn((r_s + i_s_hilb) / 2 + 1j * (i_s - r_s_hilb) / 2, 70)  # 加噪，频谱好看一点
    H = awgn((r_s - i_s_hilb) / 2 + 1j * (i_s + r_s_hilb) / 2, 70)
    return L, H


def iq_comp(x: Vector):
    """IQ 不平衡盲校准（含去直流），仅适用于不跨零频的信号。

    Args:
        x (Vector): 信号向量。

    Returns:
        y (Vector): 校准后的信号。

    Author: 戴征坚
    """
    y0 = x - np.mean(x)  # 去直流
    ii, qq = y0.real, y0.imag  # I/Q 分量
    gain = np.sqrt(np.mean(ii**2) / np.mean(qq**2))  # 增益不平衡
    y1 = ii + 1j * gain * qq
    ii, qq = y1.real, y1.imag
    phi = np.arcsin(2 * np.mean(ii * qq) / np.mean(abs(y1) ** 2))  # 相位不平衡
    y = ii + 1j * (qq - ii * np.sin(phi)) / np.cos(phi)
    return y


def zc_gen(fs: float, bw: float, n: int, u: int = 1, domain: str = "freq", plot: str | None = None):
    """生成采样率 fs、带宽 bw、长度 n 的时域 ZC 序列。

    Args:
        fs (float): 采样率 (MHz)。
        bw (float): 带宽 (MHz)。
        n (int): 时域序列长度（点数）。
        u (int): ZC 根指数，需与根序列长度互质，默认 1。
        domain (str): 生成方法，'freq' 频域法（默认）；'time' 时域法。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        zc (Vector): 时域 ZC 序列（长度 n，能量归一）。

    Author: 戴征坚
    """
    m = int(round(n * bw / fs))  # 带宽内占用的点数
    n_zc = m  # 根序列长度取不超过 m 的最大素数
    while n_zc > 2 and any(n_zc % d == 0 for d in range(2, int(np.sqrt(n_zc)) + 1)):
        n_zc -= 1
    kk = np.arange(n_zc)
    if domain == "time":
        zc_core = np.exp(-1j * np.pi * u * kk * (kk + 1) / n_zc)  # 时域 ZC 根序列
        zc = signal.resample(zc_core, n)  # 重采样到 n 点
    else:
        spec = np.zeros(n, complex)  # 频域法：根序列置于频谱中心带宽内
        spec[n // 2 - n_zc // 2 : n // 2 - n_zc // 2 + n_zc] = np.exp(1j * np.pi * u * kk * (kk + 1) / n_zc)
        zc = np.fft.ifft(np.fft.ifftshift(spec))
    zc = zc / np.sqrt(np.mean(np.abs(zc) ** 2))  # 能量归一
    if plot is not None:
        freq = np.fft.fftshift(np.fft.fftfreq(n, 1 / fs))
        amp = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft(zc))) / n + 1e-12)
        plt.figure(plot + " ZC 序列"), plt.subplot(211)
        plt.plot(np.arange(n), np.abs(zc)), plt.xlabel("点数"), plt.ylabel("幅值"), plt.grid(True)
        plt.subplot(212)
        plt.plot(freq, amp), plt.xlabel("频率 MHz"), plt.ylabel("频谱 dB"), plt.grid(True)
    return zc


def align_dly(
    x: Vector,
    y: Vector,
    search_len: int = 1024,
    rho_len: int = 8192,
    intp: int = 8,
    mode: str = "abs",
    plot: str | None = None,
):
    """计算 x、y 的时延差（y 滞后 x），并返回时延对齐后的信号。

    Args:
        x (Vector): 待求时延的信号 x。
        y (Vector): 待求时延的信号 y（相对 x 滞后）。
        search_len (int): 时延搜索长度，默认 1024 点。
        rho_len (int): 时延计算的相关点数，默认 8192 点。
        intp (int): 精时延插值倍数，默认 8。
        mode (str): 相关类型，'complex' 复相关；'abs' 模值相关。默认 'abs'。
        plot (str | None): 粗时延相关峰绘图名称，None 表示不画图。

    Returns:
        dly (float): 时延值（粗时延 + 精时延/intp）。
        x_dly (Vector): 时延对齐后的信号 x。
        y_dly (Vector): 时延对齐后的信号 y。

    Author: 戴征坚
    """
    n = min(len(x), len(y))  # 1. 长度按较短信号对齐，长信号取前面点
    x, y = np.asarray(x)[:n], np.asarray(y)[:n]
    gain = np.sqrt(np.mean(np.abs(x) ** 2) / np.mean(np.abs(y) ** 2))
    y = y * gain  # 2. y 对 x 做增益对齐
    crho = np.zeros(search_len)  # 3. 粗时延扫描（模值相关）
    above, used, i = False, search_len, 0
    while i < search_len:
        m = min(rho_len, n - i)
        crho[i] = cal_rho(x[:m], y[i:i + m], mode=mode)
        if crho[i] > 0.7:
            above = True
        elif above:  # 越过 0.7 后首次回落，峰值已过，再多算 25 点即停
            used = min(i + 25, search_len)
            break
        i += 1
    for k in range(i + 1, used):
        m = min(rho_len, n - k)
        crho[k] = cal_rho(x[:m], y[k:k + m], mode=mode)
    crho = crho[:used]
    cdly = int(np.argmax(crho))  # 3.4 最大值即粗时延
    print(f"最大相关 rho = {crho.max():.4f}")  # 3.5 打印最大 rho
    if plot is not None:  # 3.6 绘制有效搜索段的相关峰
        plt.figure(plot), plt.plot(np.arange(used), crho, "-b.", label="粗时延相关峰")
        plt.xlabel("时延点数"), plt.ylabel("相关值"), plt.grid(True), plt.legend()
    h_fil = eqr_fir(1, 0.40 / intp, 0.55 / intp, ap=0.01, astop=80)  # 4.1 插值滤波器
    nn = 3
    x_tmp = x[nn:]  # 4.2 按 dly-3 预对齐
    y_tmp = y[cdly:]
    y_intp = np.zeros(intp * len(y_tmp), complex)
    y_intp[::intp] = y_tmp * intp  # 4.3 y 插值
    y_intp = np.convolve(y_intp, h_fil, "same")
    srho = np.zeros(nn * intp * 2)  # 4.4 抽取 intp 倍后做 rho
    for k in range(nn * intp * 2):
        m = min(rho_len, len(x_tmp), (len(y_intp) - k) // intp)
        srho[k] = cal_rho(x_tmp[:m], y_intp[k:k + m * intp:intp], mode=mode)
    sdly = (np.argmax(srho) - intp * nn) / intp  # 4.5 精时延
    dly = cdly + sdly  # 6. dly = 粗时延 + 精时延/intp
    shift = max(int(round(dly)), 0)  # 5. 按 dly 对齐、点数对齐、y 增益还原
    x_dly = x[:n - shift]
    y_dly = y[shift:] / gain
    return dly, x_dly, y_dly


