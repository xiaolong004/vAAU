"""math_dlib 各子函数的 DEMO 例程
作者：戴征坚
修改说明（V1.0）：时间：2026/10/14:修改人：戴征坚
修改内容：建立 demo1/demo2... 架构，demo 各子函数，统一在 __main__ 中调用
"""

# region 导入函数库和一些全局处理
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.integrate as sitg

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 上级目录（dLib 根），保证拷贝整个文件夹后可运行
import math_dlib as mdlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


def demo1():
    """demo1：eqr_fir、show_fir、psd —— 滤波器设计、特性观测、滤波前后的功率谱"""
    fs, fpass, fstop, len_s = 245.76, 19, 21, 8192  # 1. 参数设置
    s = np.random.randn(len_s) + 1j * np.random.randn(len_s)  # 2. 随机信号
    h_filt = mdlib.eqr_fir(fs, fpass, fstop, plot="滤波器响应")  # 3. 设计滤波器（默认画图）
    mdlib.show_fir(h_filt, fs, plot="滤波器特性")  # 4. 观测滤波器特性
    s_filt = np.convolve(s, h_filt, "same")  # 5. 对信号 s 滤波
    mdlib.psd(s, fs, plot="滤波前后功率谱", legend="滤波前")  # 6. 滤波前功率谱
    mdlib.psd(s_filt, fs, plot="滤波前后功率谱", legend="滤波后")  # 6. 滤波后功率谱


def demo2():
    """demo2：gen_sig、gen_rand_fir、eq、psd —— 随机信道均衡及功率谱/模值对比"""
    fs, sig_len, order = 245.76, 8192, 35  # 1. 参数设置
    sig_bw = fs * 0.8  # 1. 信号带宽取采样率的 0.6
    horder, g_dlt, gd_dlt = 31, 10, 10  # 1. 随机 FIR 滤波器：阶数、幅频波动 dB、群时延波动 sample
    z = mdlib.gen_sig(fs, sig_bw, sig_len)  # 2. 生成长度为 sig_len 的宽带随机信号 z
    h_rand = mdlib.gen_rand_fir(horder=horder, g_dlt=g_dlt, gd_dlt=gd_dlt, plot="随机信道特性")  # 3. 生成随机 FIR 滤波器并画图
    x = np.convolve(z, h_rand, "same")  # 4. z 过随机 FIR 得到信道输出 x
    coef = mdlib.eq(z, x, order=order)  # 5. eq 求 x 向 z 拟合的均衡系数（order=33）
    y = np.convolve(x, coef, "same")  # 6. x 过系数为 coef 的 FIR 得到均衡输出 y
    mdlib.psd(z, fs, plot="均衡前后功率谱对比", legend="原始信号 z")  # 7. z、x、y 功率谱画到一张图
    mdlib.psd(x, fs, plot="均衡前后功率谱对比", legend="信道输出 x")
    mdlib.psd(y, fs, plot="均衡前后功率谱对比", legend="均衡输出 y")
    plt.figure("均衡前后模值对比"), plt.plot(np.abs(z), label="原始信号 z")  # 8. z、x、y 模值画到一张图
    plt.plot(np.abs(x), label="信道输出 x"), plt.plot(np.abs(y), label="均衡输出 y")
    plt.xlabel("样点"), plt.ylabel("幅度"), plt.grid(True), plt.legend()


def demo3():
    """demo3：sig_sta、cal_nmse、awgn、cal_rho、ccdf、add_win —— 加噪信号的统计特征与误差评估"""
    fs, sig_bw, sig_len = 245.76, 40, 8192  # 1. 参数设置
    snr_list, win_len = [30, 20, 10, 0], 1024  # 1. 信噪比序列、add_win 窗长
    s = mdlib.gen_sig(fs, sig_bw, sig_len)  # 2. 生成长度为 sig_len 的随机信号 s
    sn_list = [mdlib.awgn(s, snr) for snr in snr_list]  # 3. 循环对信号加不同信噪比的噪声
    mdlib.psd(s, fs, plot="信号频域图", legend="原始信号 s")  # 4. 绘制信号频域图（原始 + 各加噪信号）
    for snr, sn in zip(snr_list, sn_list):
        mdlib.psd(sn, fs, plot="信号频域图", legend=f"加噪 SNR={snr}dB")
    s_win = mdlib.add_win(s, win_len)  # 5. 对 s 首尾加 blackman 窗（add_win）
    plt.figure("加窗前后模值对比"), plt.plot(np.abs(s), label="未加窗 s")
    plt.plot(np.abs(s_win), label=f"加窗 {win_len} 点"), plt.xlabel("样点"), plt.ylabel("幅度")
    plt.grid(True), plt.legend()
    mdlib.ccdf(s, plot="CCDF：原始信号 s")  # 6. 绘制原始信号 s 的 CCDF 曲线图
    sta = [mdlib.sig_sta(x) for x in [s] + sn_list]  # 7. 计算信号的特征 sig_sta
    err = [(0.0, 0.0)] + [mdlib.cal_nmse(sn, s) for sn in sn_list]  # 8. 计算加噪信号的 cal_nmse（对 s）
    rho = [1.0] + [mdlib.cal_rho(sn, s) for sn in sn_list]  # 8. 计算加噪信号的 cal_rho（对 s）
    names = ["s"] + [f"{snr}dB" for snr in snr_list]  # 9. 最终结果打印成表格
    print(f"{'signal':>8s}{'PWR/dB':>10s}{'MAX':>10s}{'PAR/dB':>10s}{'NMSE/dB':>10s}{'EVM/%':>10s}{'rho':>10s}")
    print("-" * 68)
    for name, (pwr_db, s_max, par), (nmse, evm), r in zip(names, sta, err, rho):
        print(f"{name:>8s}{pwr_db:>10.2f}{s_max:>10.3f}{par:>10.2f}{nmse:>10.2f}{evm:>10.2f}{r:>10.4f}")


def demo4():
    """demo4：nco、resamp、hilb、iq_comp —— 移频、重采样、上下边带分离与 IQ 失衡校准"""
    fs, sig_bw, sig_len = 245.76, 40, 8192  # 1. 参数设置
    f_nco, up, down = 60, 2, 3  # 1. 移频频率 MHz、resamp 插值/抽取倍数
    g_imb, phi_imb, dc_i, dc_q = 0.2, 5 * np.pi / 180, 0.05, -0.03  # 1. IQ 失衡：增益、相位、直流
    s = mdlib.gen_sig(fs, sig_bw, sig_len)  # 2. 生成长度为 sig_len 的随机信号 s
    s_nco = mdlib.nco(s, fs, f_nco)  # 3. nco 移频至 40~80MHz（不跨零频）
    mdlib.psd(s, fs, plot="NCO 移频前后", legend="原始信号 s")
    mdlib.psd(s_nco, fs, plot="NCO 移频前后", legend=f"移频 {f_nco}MHz")
    s_back = mdlib.nco(s_nco, fs, -f_nco)  # 3. 反方向移频回来，验证往返精度
    mdlib.cal_nmse(s_back, s, prt="NCO 往返")
    s_rs = mdlib.resamp(s, up, down)  # 4. resamp 重采样（插 2 抽 3）
    mdlib.psd(s, fs, plot="resamp 重采样前后", legend="原始信号 s")  # 4. 原始信号按 fs 坐标绘制
    freq_rs, psd_rs = mdlib.psd(s_rs, fs * up / down)  # 4. 取回重采样频谱（不画图）
    freq_rs = freq_rs * down / up  # 4. 频域拉伸：折算回原始 fs 坐标，带宽随速率等比变化
    plt.figure("resamp 重采样前后 功率谱密度")  # 4. 拉伸后手动叠加到同一张图
    plt.plot(freq_rs, psd_rs, label=f"重采样 {fs * up / down:.2f}MHz"), plt.legend()
    L, H = mdlib.hilb(s)  # 5. hilb 分离上下边带
    mdlib.psd(L, fs, plot="hilb 上下边带分离", legend="低边带 L")
    mdlib.psd(H, fs, plot="hilb 上下边带分离", legend="高边带 H")
    mdlib.cal_nmse(L + H, s, prt="hilb 重建")
    i_tx = (1 + g_imb / 2) * s_nco.real + dc_i  # 6. 构造 IQ 失衡信号：I 路增益/直流
    q_tx = (1 - g_imb / 2) * (s_nco.imag * np.cos(phi_imb) + s_nco.real * np.sin(phi_imb)) + dc_q  # 6. Q 路
    x = i_tx + 1j * q_tx  # 6. 失衡信号 x
    y = mdlib.iq_comp(x)  # 6. iq_comp 盲校准（含去直流）
    mdlib.psd(s_nco, fs, plot="IQ 失衡校准对比", legend="理想信号")
    mdlib.psd(x, fs, plot="IQ 失衡校准对比", legend="失衡信号 x")
    mdlib.psd(y, fs, plot="IQ 失衡校准对比", legend="校准信号 y")
    mdlib.cal_rho(y, s_nco, mode="complex", prt="IQ 校准")


def demo5():
    """demo5：zc_gen、gen_sig、align_dly —— ZC 序列（复相关）与随机信号（abs 相关）的时延求取"""
    fs, sig_bw, sig_len = 245.76, 100, 8192  # 1. 参数设置
    dly_c, dly_f, up_i = 37, 37.5, 8  # 1. 粗时延样点、精时延原始样点、插值倍数
    s_list = [  # 1. 两组被测信号及各自的相关类型：ZC 用复相关、gen_sig 用 abs 相关
        ("ZC", mdlib.zc_gen(fs, sig_bw, sig_len), "complex"),
        ("gen_sig", mdlib.gen_sig(fs, sig_bw, sig_len), "abs"),
    ]
    for name, s, rho_mode in s_list:
        mdlib.psd(s, fs, plot=f"原始信号频谱（{name}）", legend=f"原始信号（{name}）")  # 2. 原始信号频谱图
        y = np.concatenate([np.zeros(dly_c, complex), s])[:sig_len]  # 2. 前补零延迟 dly_c 样点
        dly_c_get, _, _ = mdlib.align_dly(s, y, mode=rho_mode, plot=f"粗时延相关峰（{name}）")  # 2. 仅含粗时延的求取
        plt.figure(f"时域模值对比（粗时延，{name}）"), plt.plot(np.abs(s), label=f"原始信号（{name}）")
        plt.plot(np.abs(y), label=f"延迟 {dly_c} 样点"), plt.xlabel("样点"), plt.ylabel("幅度")
        plt.grid(True), plt.legend()
        print(f"[{name}] 粗时延求取 = {dly_c_get:.4f} 样点（设定 {dly_c}，{rho_mode} 相关）")  # 2. 打印
        s8 = mdlib.resamp(s, up_i, 1)  # 3. 对信号插值 8 倍，用于构造精时延
        y8 = np.concatenate([np.zeros(int(dly_f * up_i), complex), s8])[:len(s8)]  # 3. 8 倍速率下延迟 300 点（=37.5 原始样点）
        y_f = mdlib.resamp(y8, 1, up_i)  # 3. 降回原速率，得到含精时延的延迟信号
        dly_f_get, _, _ = mdlib.align_dly(s, y_f, mode=rho_mode, plot=f"精时延求取相关峰（{name}）")  # 3. 精时延求取
        plt.figure(f"时域模值对比（精时延，{name}）"), plt.plot(np.abs(s), label=f"原始信号（{name}）")
        plt.plot(np.abs(y_f), label=f"延迟 {dly_f} 原始样点"), plt.xlabel("样点"), plt.ylabel("幅度")
        plt.grid(True), plt.legend()
        print(f"[{name}] 精时延求取 = {dly_f_get:.4f} 原始样点（设定 {dly_f}，{rho_mode} 相关）")  # 3. 打印


def demo6():
    """demo6：rand_h、gen_h —— 随机曲线与两种拟合方法（频域 LS / 频率采样）的特性对比"""
    # 1. 参数设置
    bw, dlt, gd_dlt = 0.1, 10, 10  # 关心带宽、幅频波动 (dB)、群时延波动 (sample)
    porder, horder, snr = 5, 31, 30  # 多项式阶数、拟合滤波器阶数、加噪大小 (dB)
    plot = "rand_h 与 gen_h 对比"
    # 2. 生成随机幅频、群时延曲线及随机频响
    g = mdlib.rand_h(porder, bw, dlt)
    gd = mdlib.rand_h(porder, bw, gd_dlt)
    nfft = len(g)
    ff = np.linspace(-np.pi, np.pi, nfft)
    p = -sitg.cumulative_trapezoid(gd, ff, initial=0)  # 相频响应
    h_freq = 10 ** (g / 20) * np.exp(1j * p)  # 随机频响
    # 3. 两种方法拟合 FIR 系数
    h_ls = mdlib.gen_h(h_freq, horder, bw=bw, snr=snr, method=0)  # 频域 LS 法
    h_fs = mdlib.gen_h(h_freq, horder, bw=bw, snr=snr, method=1)  # 频率采样法
    # 4. 计算拟合频响与群时延
    basis = np.arange(horder) - horder // 2
    h_ls_freq = np.exp(-1j * np.outer(ff, basis)) @ h_ls
    h_fs_freq = np.exp(-1j * np.outer(ff, basis)) @ h_fs
    gd_ls = -np.gradient(np.unwrap(np.angle(h_ls_freq)), ff) - horder // 2
    gd_fs = -np.gradient(np.unwrap(np.angle(h_fs_freq)), ff) - horder // 2
    # 5. 画图：幅频、群时延特性对比
    plt.figure(plot + " 幅频", tight_layout=True), plt.plot(ff, g, "-b", label="rand_h 原始")
    plt.plot(ff, 20 * np.log10(np.abs(h_ls_freq)), "-r", label="gen_h 频域 LS")
    plt.plot(ff, 20 * np.log10(np.abs(h_fs_freq)), "-g", label="gen_h 频率采样")
    plt.axvspan(-np.pi * bw, np.pi * bw, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
    plt.xlabel("角频率 rad"), plt.ylabel("幅度 dB"), plt.grid(True), plt.legend()
    plt.figure(plot + " 群时延", tight_layout=True), plt.plot(ff, gd, "-b", label="rand_h 原始")
    plt.plot(ff, gd_ls, "-r", label="gen_h 频域 LS"), plt.plot(ff, gd_fs, "-g", label="gen_h 频率采样")
    plt.axvspan(-np.pi * bw, np.pi * bw, color="orange", alpha=0.12, label=f"关心带宽 bw={bw}")
    plt.xlabel("角频率 rad"), plt.ylabel("群时延 sample"), plt.grid(True), plt.legend()


if __name__ == "__main__":
    plt.ion()  # 画图交互
    demo1()  # demo1：eqr_fir / show_fir / psd
    # demo2()  # demo2：gen_sig / gen_rand_fir / eq / psd
    # demo3()  # demo3：sig_sta / cal_nmse / awgn / cal_rho / ccdf / add_win
    # demo4()  # demo4：nco / resamp / hilb / iq_comp
    # demo5()  # demo5：zc_gen / gen_sig / align_dly
    # demo6()  # demo6：rand_h / gen_h（频域 LS 与频率采样两种/拟合对比）
    print("Good luck!!!")
