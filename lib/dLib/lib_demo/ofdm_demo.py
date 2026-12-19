"""ofdm_dlib DEMO 程序
demo1：单流 OFDM 全流程（CW -> QAM -> RE 映射 -> OFDM -> 时域损伤 -> 解调）
作者：戴征坚
"""

# region 导入函数库和一些全局处理
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 上级目录（dLib 根），保证拷贝整个文件夹后可运行
import math_dlib as mdlib
import mimo_dlib as mmdlib
import ofdm_dlib as odlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


_OFDM_DEFAULTS = {  # ofdm 默认参数（仅物理层）
    "freq": 3500,  # 信号频点MHz
    "wb": 100,  # 信号带宽MHz
    "qam": "64qam",  # 调制方式
    "nbit_phy": 16,  # 基带bit位宽
    "pwr_phy": -17.0,  # 基带信号功率dBFS
    "est_dly": True,  # CP 时延估计标志（demo 模拟时延，须使能）
}


def demo1(snr: float = 30):
    """demo1：单流 OFDM 全流程（CW -> QAM -> RE 映射 -> OFDM -> 时域损伤 -> 解调）。"""
    # 1. 参数设置与派生（n_port=1，其余用默认参数）
    n_port = 1  # 端口数（单流）
    ofdm = odlib.phy_para_pro({**_OFDM_DEFAULTS}, n_port)  # 补齐物理层变量
    n_ant = 1  # 单流单天线
    print("ofdm 参数：")
    for k, v in ofdm.items():
        print(f"  {k} = {v}")
    print(f"n_port = {n_port}，N_ant = {n_ant}")

    # 预置时域损伤
    gain_db, phase_deg, dly = -1, 66, 9  # 幅度(dB)、相位(度)、延迟(sample)

    # 2. 生成对应长度的 bit 流
    n_bit, n_data_re = odlib.nr_bit_num(ofdm, n_port)  # 单时隙可承载总比特数
    bits = odlib.gen_bits(n_bit, seed=0)  # 生成随机码字

    # 3. QAM 调制
    sym = odlib.qam_mod(bits, ofdm["qam"])  # QAM 复数符号

    # 4. 端口映射 + RB 映射（RE 映射和 DMRS）
    sig_port = odlib.nr_port_map(sym, n_port)  # 端口映射 [n_port, n_col]
    grid_port, dmrs_k = odlib.nr_re_map(ofdm, sig_port, port=0)  # 端口网格 [n_port, N_sc, N_symb]

    # 5. 各端口信号生成 OFDM 符号（IFFT + 加 CP）
    s_tx = odlib.nr_ofdm_mod(grid_port, ofdm)  # [n_port, N_total]

    # 6. 时域损伤：延迟 + 幅度 + 相位 + 噪声
    s_dly = np.concatenate([np.zeros(dly, complex), s_tx[0]])[:len(s_tx[0])]  # 延迟 dly 个采样点
    s_imp = s_dly * 10 ** (gain_db / 20) * np.exp(1j * phase_deg * np.pi / 180)  # 幅度、相位
    s_rx = np.array([mdlib.awgn(s_imp, snr)])  # 加噪，snr 默认 30 dB

    # 7. 接收处理：时延估计(CP) -> 去 CP -> FFT -> DMRS 均衡解调
    tau = odlib.nr_cp_search(s_rx[0], ofdm)  # CP 时延估计
    sym_td = odlib.nr_rm_cp(s_rx[0], ofdm, tau)  # 去 CP
    grid_rx = odlib.nr_fft_sym(sym_td, ofdm)  # FFT
    sym_rx, evm, bits_rx, H = odlib.nr_demod(grid_rx, ofdm, n_port, port=0, plot="单流均衡后星座图", grid_tx=grid_port)

    # 8. 损伤估计、EVM、误码率
    h_mean = np.mean(H)  # 频域信道估计均值
    est_gain = 20 * np.log10(np.abs(h_mean))  # 估计幅度 (dB)
    est_phase = np.angle(h_mean) * 180 / np.pi  # 估计相位 (度)
    ber = np.mean(bits_rx != bits)  # 单端口，直接与原始 bit 比较
    evm_theory = 100 * 10 ** (-snr / 20)  # 理论 EVM（AWGN：EVM = 10^(-SNR/20)）
    print(f"预置参数：幅度 {gain_db:.5f} dB，相位 {phase_deg:.5f} 度，延迟 {dly} sample")
    print(f"估计参数：幅度 {est_gain:.5f} dB，相位 {est_phase:.5f} 度，延迟 {tau} sample")
    print(f"SNR = {snr:.5f} dB，理论 EVM = {evm_theory:.5f}%，解调 EVM = {evm:.5f}%，BER = {ber:.5e}")

    # 9. 画资源网格图与首个 OFDM 符号时域幅度
    odlib.nr_plot_grid(grid_port[0], l_dmrs=2, plot="OFDM 资源网格")  # 频域资源网格图
    n_fft = ofdm["N_fft"]
    mu = int(round(np.log2(ofdm["scs"] / 15)))
    cp_long = (144 + 16 * 2**mu) * n_fft // 2048  # 符号 0 长 CP
    n_sym0 = cp_long + n_fft  # 首个符号长度
    plt.figure("OFDM 符号时域图")
    plt.plot(np.abs(s_tx[0, :n_sym0]), label="发射")
    plt.plot(np.abs(s_rx[0, :n_sym0]), label="接收（含损伤）")
    plt.xlabel("采样点"), plt.ylabel("幅度"), plt.grid(True), plt.legend()
    plt.title("首个 OFDM 符号（时域幅度）")


def demo2(n_port: int):
    """demo2：多流 OFDM 全流程（1~8 端口，逐端口随机损伤，仅打印）。"""
    if not 1 <= n_port <= 8:
        raise ValueError("n_port 仅支持 1~8！")
    # 1. 参数设置与派生（用入参更新 n_port）
    ofdm = odlib.phy_para_pro({**_OFDM_DEFAULTS}, n_port)
    n_ant = n_port  # 每端口对应一个时域信号（无波束赋形）
    keys = ("freq", "wb", "qam", "scs", "N_rb", "N_sc_rb", "N_symb_slot",
            "N_dmrs", "N_fft", "fs", "N_re")
    print("ofdm 参数：" + "，".join(f"{k}={ofdm[k]}" for k in keys))
    print(f"n_port = {n_port}，N_ant = {n_ant}")

    # 逐端口随机损伤参数
    snr_l = np.random.uniform(20, 50, n_port)  # SNR (dB)，20~50
    tau_l = np.random.randint(0, 31, n_port)  # 延迟 (sample)，0~30
    gain_l = np.random.uniform(-6, 6, n_port)  # 幅度 (dB)，-6~6
    phase_l = np.random.uniform(0, 360, n_port)  # 相位 (度)，0~360

    # 2. 生成对应长度的 bit 流
    n_bit, n_data_re = odlib.nr_bit_num(ofdm, n_port)
    bits = odlib.gen_bits(n_bit, seed=0)

    # 3. QAM 调制
    sym = odlib.qam_mod(bits, ofdm["qam"])

    # 4. 端口映射 + RB 映射（RE 映射和 DMRS）
    sig_port = odlib.nr_port_map(sym, n_port)
    grid_port, dmrs_k = odlib.nr_re_map(ofdm, sig_port, port=0)

    # 5. 各端口信号生成 OFDM 符号（IFFT + 加 CP）
    s_tx = odlib.nr_ofdm_mod(grid_port, ofdm)  # [n_port, N_total]

    # 6. 逐端口时域损伤：延迟 + 幅度 + 相位 + 噪声
    s_rx = []
    for l in range(n_port):
        s_dly = np.concatenate([np.zeros(tau_l[l], complex), s_tx[l]])  # 延迟（不截断尾部）
        s_imp = s_dly * 10 ** (gain_l[l] / 20) * np.exp(1j * phase_l[l] * np.pi / 180)  # 幅度、相位
        s_rx.append(mdlib.awgn(s_imp, snr_l[l]))  # 加噪

    # 7-8. 逐端口接收处理与统计
    b = odlib.qam_const(ofdm["qam"])[0]  # 每符号比特数
    bits_ports = bits.reshape(-1, b).reshape(-1, n_port, b).transpose(1, 0, 2).reshape(n_port, -1)
    rows = []
    for l in range(n_port):
        tau_est = odlib.nr_cp_search(s_rx[l], ofdm)  # 时延估计
        sym_td = odlib.nr_rm_cp(s_rx[l], ofdm, tau_est)  # 去 CP
        grid_rx = odlib.nr_fft_sym(sym_td, ofdm)  # FFT
        _, evm, bits_rx, H = odlib.nr_demod(grid_rx, ofdm, n_port, port=l, grid_tx=grid_port)  # DMRS 均衡解调
        h_mean = np.mean(H)
        est_gain = 20 * np.log10(np.abs(h_mean))  # 估计幅度
        est_phase = (np.angle(h_mean) * 180 / np.pi) % 360  # 估计相位（0~360）
        ber = np.mean(bits_rx != bits_ports[l])  # 误码率
        evm_th = 100 * 10 ** (-snr_l[l] / 20)  # 理论 EVM
        rows.append((l, gain_l[l], tau_l[l], phase_l[l], snr_l[l], est_gain, tau_est, est_phase,
                     evm_th, evm, ber))

    # 9. 打印每端口参数与解调结果表
    print("每端口预置参数 / 估计参数 / 解调结果：")
    print(f"{'port':>5s} {'gain_set':>9s} {'gain_est':>9s} {'tau_set':>8s} {'tau_est':>8s} "
          f"{'phase_set':>10s} {'phase_est':>10s} {'snr':>7s} {'evm_th':>7s} {'evm':>7s} {'ber':>10s}")
    for r in rows:
        print(f"{r[0]:5d} {r[1]:9.2f} {r[5]:9.2f} {r[2]:8d} {r[6]:8d} "
              f"{r[3]:10.2f} {r[7]:10.2f} {r[4]:7.2f} {r[8]:7.2f} {r[9]:7.2f} {r[10]:10.2e}")
    print(f"平均：理论 EVM {np.mean([r[8] for r in rows]):.2f}%，"
          f"解调 EVM {np.mean([r[9] for r in rows]):.2f}%，BER {np.mean([r[10] for r in rows]):.2e}")


if __name__ == "__main__":
    plt.ion()  # 画图交互
    # demo1(20)  # demo1：单流 OFDM 全流程
    demo2(8)  # demo2：多流 OFDM 全流程（1~8 端口，仅打印）
    print("Good luck!!!")
