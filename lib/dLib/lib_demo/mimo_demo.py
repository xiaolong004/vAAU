"""mimo_dlib DEMO 程序
demo1：阵列原始波束图与指定方位的赋形波束图
demo2：纯时域波束赋形（多流、天线噪声、空口接收 SNR/EVM 对比）
demo3：频域生成与频域赋形、IFFT 时域加噪、FFT 频域对比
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

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


_MIMO_DEFAULTS = {  # MIMO 默认参数（来自 OTA_simu）
    # 阵列参数
    "n_row": 4,  # 阵子行数
    "n_sub_row": 3,  # 每通道纵向排列阵子数（子阵数）
    "n_col": 8,  # 阵子列数
    "n_polar": 1,  # 极化数
    "dx": 0.5,  # 阵子列间距（波长）
    "dy": 0.5,  # 阵子行间距（波长）
    # 业务参数
    "theta": [10, -15],  # BF的俯仰角(度)
    "phi": [-45, 45],  # BF的方位角(度)

}


def demo1():
    """demo1：阵列原始波束图与指定方位的赋形波束图"""
    # 1. 参数设置
    theta_w, phi_w, div = 60, 60, 1  # 扫描范围（度）、角度间隔（度）
    theta0, phi0 = _MIMO_DEFAULTS["theta"][0], _MIMO_DEFAULTS["phi"][0]  # 目标方位取业务参数第一组
    # 2. 创建阵列配置并绘制原始波束图（无波束赋形）
    ant = mmdlib.ant_config(_MIMO_DEFAULTS["n_row"], _MIMO_DEFAULTS["n_sub_row"],
                            _MIMO_DEFAULTS["n_col"], _MIMO_DEFAULTS["n_polar"],
                            dx_wave=_MIMO_DEFAULTS["dx"], dy_wave=_MIMO_DEFAULTS["dy"])
    mmdlib.ant_beam_pattern(ant, theta_w=theta_w, phi_w=phi_w, div=div)
    mmdlib.ulc_rx_beam(ant, theta_w=theta_w, phi_w=phi_w, div=0.05)  # 原始波束 2D 热图
    # 3. 目标方位设计 W，观测赋形后的波束图（uv / angle 两种坐标）
    W = mmdlib.ant_bf_w(ant, theta0 * np.pi / 180, phi0 * np.pi / 180)  # 指向 (theta0, phi0) 的权值
    mmdlib.ant_beam_pattern(ant, W, theta_w=theta_w, phi_w=phi_w, div=div)
    mmdlib.ant_beam_pattern(ant, W, theta_w=theta_w, phi_w=phi_w, div=div, coord="angle")


def demo2(theta: list | None = None, phi: list | None = None):
    """demo2：纯时域波束赋形（多流、天线噪声、空口接收、SNR/EVM 对比）

    Args:
        theta (list | None): 各流俯仰角（度），None 时用默认参数。
        phi (list | None): 各流方位角（度），None 时用默认参数。

    Note:
        输入的 theta/phi 会更新默认参数，并同步 UE 接收方位与损伤参数（流数 = len(theta)）。

    Author: 戴征坚
    """
    # 1. 参数设置
    fs, wb, sig_len = 122.88, 100, 16384  # 采样率 (MHz)、带宽 (MHz)、每流信号长度
    snr_ant = 30  # 每根天线加噪 SNR (dB)
    theta_w, phi_w, div = 60, 60, 1  # 空间功率扫描范围（度）、角度间隔（度）
    # 2. 输入参数更新默认参数（theta/phi 与 UE 方位、损伤参数同步）
    mimo = {**_MIMO_DEFAULTS}  # 复制默认参数
    if theta is not None:
        mimo["theta"] = list(theta)  # 输入 theta 更新默认参数
    if phi is not None:
        mimo["phi"] = list(phi)  # 输入 phi 更新默认参数
    if theta is not None or phi is not None:
        for k in ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi"):
            mimo.pop(k, None)  # UE 参数随新方位重新补齐
    mimo = mmdlib.mimo_para_pro(mimo)  # 补齐 ue_* 默认值
    theta = np.array(mimo["theta"]) * np.pi / 180  # 各流俯仰角（弧度）
    phi = np.array(mimo["phi"]) * np.pi / 180  # 各流方位角（弧度）
    n_port = len(theta)  # 端口数（流数）
    ant = mmdlib.ant_config(mimo["n_row"], mimo["n_sub_row"], mimo["n_col"], mimo["n_polar"],
                            dx_wave=mimo["dx"], dy_wave=mimo["dy"])
    # 3. 时域多流信号（fs=122.88 MHz，wb=100 MHz，每流 sig_len 点）
    s = np.array([mdlib.gen_sig(fs, wb, sig_len) for _ in range(n_port)])
    # 4. 波束赋形矩阵 W（ZF）与时域加权
    W = mmdlib.ant_bf_w(ant, theta, phi, zf_flag=True)  # [n_port, n_ant]
    x = mmdlib.bf_apply(s, W.T)  # 时域 BF：[n_ant, sig_len]
    # 5. 每根天线加 SNR=30 dB 噪声
    x_noi = np.array([mdlib.awgn(x[p], snr_ant) for p in range(x.shape[0])])
    # 6. W 的流间干扰 SIR（C = A·Wᵀ，对角为期望增益，非对角为流间干扰）
    A = mmdlib._steer(ant, theta, phi)  # 导向矩阵 [n_port, n_ant]
    C = A @ W.T  # 流间干扰矩阵 [n_port, n_port]
    p_des = np.abs(np.diag(C)) ** 2  # 各流期望功率
    p_int = np.sum(np.abs(C) ** 2, axis=1) - p_des  # 各流干扰功率
    sir_w = 10 * np.log10(p_des / p_int)  # 流间干扰 SIR (dB)
    print("W 流间干扰 SIR (dB)：", np.round(sir_w, 2))
    # 7. 空口接收：UE 位于各流方向，无时延/增益/相位损伤
    ue_theta, ue_phi = np.degrees(theta), np.degrees(phi)
    zeros = np.zeros(n_port)
    r0 = mmdlib.ota_ue(x, ant, ue_theta, ue_phi, zeros, zeros, zeros)  # 无噪声
    r1 = mmdlib.ota_ue(x_noi, ant, ue_theta, ue_phi, zeros, zeros, zeros)  # 含天线噪声
    # 8. 理论/实际 SNR、EVM 对比（按 C_ii 归一化后与原始信号比较）
    def snr_evm(rx, ref):
        nmse, evm = mdlib.cal_nmse(rx, ref)
        return -nmse, evm

    snr_th, evm_th = np.zeros(n_port), np.zeros(n_port)
    snr_rx, evm_rx = np.zeros(n_port), np.zeros(n_port)
    for i in range(n_port):
        snr_th[i], evm_th[i] = snr_evm(r0[i] / C[i, i], s[i])  # 无噪声，仅流间干扰
        snr_rx[i], evm_rx[i] = snr_evm(r1[i] / C[i, i], s[i])  # 含天线噪声
    print("每流：SIR_W / 理论（无噪声、仅流间干扰）/ 实际（含天线噪声）")
    print(f"{'port':>5s} {'SIR_W':>8s} {'SNR_th':>8s} {'SNR_rx':>8s} {'EVM_th':>8s} {'EVM_rx':>8s}")
    for i in range(n_port):
        print(f"{i:5d} {sir_w[i]:8.2f} {snr_th[i]:8.2f} {snr_rx[i]:8.2f} "
              f"{evm_th[i]:8.2f} {evm_rx[i]:8.2f}")
    # 9. 空间观测信号功率 2D 热图（theta-phi）
    gain, tt, pp = mmdlib.ant_sig_pow(ant, x_noi, theta_w=theta_w, phi_w=phi_w, div=div, n_sig=1024)
    plt.figure("空间观测信号功率（2D）")
    plt.pcolormesh(np.degrees(tt), np.degrees(pp), gain, shading="auto", cmap="jet")
    plt.colorbar(label="功率")
    plt.xlabel("theta (deg)"), plt.ylabel("phi (deg)")
    plt.title("空间观测信号功率（2D）"), plt.grid(False)
    # 10. 空间观测信号功率 3D 波束图（θ∈[-theta_w,theta_w]、φ∈[-180°,180°]）
    div3, floor_db = 2, -30  # 3D 扫描角度间隔（度）、dB 显示下限
    tt3 = np.arange(-theta_w, theta_w + 1e-3, div3) * np.pi / 180  # theta 扫描（弧度）
    pp3 = np.arange(-180, 180 + 1e-3, div3) * np.pi / 180  # phi 全周（弧度）
    x3 = x_noi[:, :1024].T.reshape(-1, ant["n_row"], ant["n_col"])  # [N, n_row, n_col]
    g3 = np.array([[np.mean(np.abs(mmdlib.ant_af(ant, t, p, x3)) ** 2) for t in tt3] for p in pp3])  # (n_phi, n_theta)
    g3_db = 10 * np.log10(g3 / g3.max() + 1e-6)  # 归一化功率 (dB)
    r3 = np.clip((g3_db - floor_db) / (0 - floor_db), 0, 1)  # 球坐标半径（-30 dB→0，0 dB→1）
    rxx = r3 * np.sin(tt3)[None, :] * np.cos(pp3)[:, None]  # 3D 极坐标 x
    ryy = r3 * np.sin(tt3)[None, :] * np.sin(pp3)[:, None]  # 3D 极坐标 y
    rzz = r3 * np.cos(tt3)[None, :]  # 3D 极坐标 z
    tt3_deg, pp3_deg = np.meshgrid(np.degrees(tt3), np.degrees(pp3))  # 角度网格（度）
    fig3 = plt.figure("空间观测信号功率（3D）", figsize=(14, 6))
    ax31 = fig3.add_subplot(121, projection="3d")
    surf1 = ax31.plot_surface(pp3_deg, tt3_deg, g3_db, cmap="jet", linewidth=0)
    ax31.set_title("空间观测信号功率 3D（theta-phi）")
    ax31.set_xlabel("phi (deg)"), ax31.set_ylabel("theta (deg)"), ax31.set_zlabel("归一化功率 (dB)")
    ax31.set_zlim(floor_db, 0)
    fig3.colorbar(surf1, ax=ax31, shrink=0.5, aspect=10, label="dB")
    ax32 = fig3.add_subplot(122, projection="3d")
    norm3 = plt.cm.colors.Normalize(vmin=floor_db, vmax=0)  # dB 配色范围
    surf2 = ax32.plot_surface(rxx, ryy, rzz, facecolors=plt.cm.jet(norm3(g3_db)), linewidth=0, antialiased=False)
    ax32.set_title("空间观测信号功率 3D 极坐标（半径按 dB 映射）")
    ax32.set_xlabel("x"), ax32.set_ylabel("y"), ax32.set_zlabel("z")
    ax32.set_xlim(-1, 1), ax32.set_ylim(-1, 1), ax32.set_zlim(-1, 1)
    fig3.colorbar(plt.cm.ScalarMappable(norm=norm3, cmap="jet"), ax=ax32, shrink=0.5, aspect=10, label="dB")
    plt.tight_layout()
    # 11. 赋形后各流空间方位 polar 图
    phi_scan = np.arange(-180, 181, 1) * np.pi / 180  # phi 扫描（弧度）
    plt.figure("赋形后空间方位 polar 图")
    axp = plt.subplot(111, polar=True)
    for m in range(n_port):
        a = mmdlib._steer(ant, np.full(phi_scan.shape, theta[m]), phi_scan)  # 各 phi 的导向矢量
        g = np.abs(a @ W[m])  # 各 phi 方向增益
        axp.plot(phi_scan, g / g.max(), label=f"流{m}(theta={np.degrees(theta[m]):.0f}°)")
    axp.set_title("赋形后空间方位 polar 图"), axp.legend(loc="upper right", fontsize=8)


def demo3(theta: list | None = None, phi: list | None = None):
    """demo3：频域生成、频域赋形、IFFT 时域加噪的完整流程

    Args:
        theta (list | None): 各流俯仰角（度），None 时用默认参数。
        phi (list | None): 各流方位角（度），None 时用默认参数。

    Note:
        频域生成带限随机谱 → W 频域赋形 → IFFT 得时域天线信号 → 逐天线加噪 →
        空口接收 → FFT 回频域，在带内比较 SNR/EVM（与纯时域 BF 等价）。

    Author: 戴征坚
    """
    # 1. 参数设置
    fs, wb, nfft = 122.88, 100, 16384  # 采样率 (MHz)、带宽 (MHz)、FFT 点数
    snr_ant = 30  # 每根天线加噪 SNR (dB)
    theta_w, phi_w, div = 60, 60, 1  # 空间扫描范围（度）、角度间隔（度）
    # 2. 输入参数更新默认参数（theta/phi 与 UE 方位、损伤参数同步）
    mimo = {**_MIMO_DEFAULTS}  # 复制默认参数
    if theta is not None:
        mimo["theta"] = list(theta)  # 输入 theta 更新默认参数
    if phi is not None:
        mimo["phi"] = list(phi)  # 输入 phi 更新默认参数
    if theta is not None or phi is not None:
        for k in ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi"):
            mimo.pop(k, None)  # UE 参数随新方位重新补齐
    mimo = mmdlib.mimo_para_pro(mimo)  # 补齐 ue_* 默认值
    theta = np.array(mimo["theta"]) * np.pi / 180  # 各流俯仰角（弧度）
    phi = np.array(mimo["phi"]) * np.pi / 180  # 各流方位角（弧度）
    n_port = len(theta)  # 端口数（流数）
    ant = mmdlib.ant_config(mimo["n_row"], mimo["n_sub_row"], mimo["n_col"], mimo["n_polar"],
                            dx_wave=mimo["dx"], dy_wave=mimo["dy"])
    # 3. 频域生成 n_port 路带限信号（带内随机复谱，带外为 0）
    freq = np.fft.fftshift(np.fft.fftfreq(nfft, 1 / fs))  # 频率轴 (MHz)，-fs/2~fs/2
    band = np.abs(freq) <= wb / 2  # 带内频点
    S = np.zeros((n_port, nfft), complex)  # 频域信号 [n_port, nfft]
    for m in range(n_port):
        S[m, band] = (np.random.randn(band.sum()) + 1j * np.random.randn(band.sum())) / np.sqrt(2)
    s = np.fft.ifft(np.fft.ifftshift(S, axes=1), axis=1)  # 频域转时域
    scale = 1 / np.sqrt(np.mean(np.abs(s) ** 2, axis=1, keepdims=True))  # 每流时域功率归一化到 1
    S, s = S * scale, s * scale  # 频域/时域同步缩放，保持参考信号一致
    # 4. 波束赋形矩阵 W（ZF）
    W = mmdlib.ant_bf_w(ant, theta, phi, zf_flag=True)  # [n_port, n_ant]
    # 5. 频域赋形：多个频域信号乘 W 得到各天线频域信号
    S_ant = W.T @ S  # [n_ant, nfft]
    # 6. IFFT 得到时域天线信号
    x = np.fft.ifft(np.fft.ifftshift(S_ant, axes=1), axis=1)  # [n_ant, nfft]
    # 7. 每个时域天线信号加 SNR=30 dB 噪声
    x_noi = np.array([mdlib.awgn(x[p], snr_ant) for p in range(x.shape[0])])
    # 8. 空口接收：UE 位于各流方向，无时延/增益/相位损伤
    ue_theta, ue_phi = np.degrees(theta), np.degrees(phi)
    zeros = np.zeros(n_port)
    r0 = mmdlib.ota_ue(x, ant, ue_theta, ue_phi, zeros, zeros, zeros)  # 无噪声
    r1 = mmdlib.ota_ue(x_noi, ant, ue_theta, ue_phi, zeros, zeros, zeros)  # 含天线噪声
    # 9. 接收信号 FFT 回频域
    R0 = np.fft.fftshift(np.fft.fft(r0, axis=1), axes=1)  # 无噪声接收谱
    R1 = np.fft.fftshift(np.fft.fft(r1, axis=1), axes=1)  # 含噪接收谱
    # 10. W 的流间干扰 SIR（C = A·Wᵀ，对角为期望增益，非对角为流间干扰）
    A = mmdlib._steer(ant, theta, phi)  # 导向矩阵 [n_port, n_ant]
    C = A @ W.T  # 流间干扰矩阵 [n_port, n_port]
    p_des = np.abs(np.diag(C)) ** 2  # 各流期望功率
    p_int = np.sum(np.abs(C) ** 2, axis=1) - p_des  # 各流干扰功率
    sir_w = 10 * np.log10(p_des / p_int)  # 流间干扰 SIR (dB)
    print("W 流间干扰 SIR (dB)：", np.round(sir_w, 2))
    # 11. 理论/实际 SNR、EVM 对比（带内，按 C_ii 归一化后与原始频域信号比较）
    def snr_evm(rx, ref):
        nmse, evm = mdlib.cal_nmse(rx, ref)
        return -nmse, evm

    snr_th, evm_th = np.zeros(n_port), np.zeros(n_port)
    snr_rx, evm_rx = np.zeros(n_port), np.zeros(n_port)
    for i in range(n_port):
        snr_th[i], evm_th[i] = snr_evm(R0[i, band] / C[i, i], S[i, band])  # 无噪声，仅流间干扰
        snr_rx[i], evm_rx[i] = snr_evm(R1[i, band] / C[i, i], S[i, band])  # 含天线噪声
    print("每流（带内）：SIR_W / 理论（无噪声、仅流间干扰）/ 实际（含天线噪声）")
    print(f"{'port':>5s} {'SIR_W':>8s} {'SNR_th':>8s} {'SNR_rx':>8s} {'EVM_th':>8s} {'EVM_rx':>8s}")
    for i in range(n_port):
        print(f"{i:5d} {sir_w[i]:8.2f} {snr_th[i]:8.2f} {snr_rx[i]:8.2f} "
              f"{evm_th[i]:8.2f} {evm_rx[i]:8.2f}")
    # 12. 第 1 路信号的时域波形与功率谱
    fig1 = plt.figure("第1路信号时域与功率谱", figsize=(12, 7))
    ax1 = fig1.add_subplot(211)
    n_show = 500  # 时域显示点数
    ax1.plot(np.real(s[0, :n_show]), label="I")
    ax1.plot(np.imag(s[0, :n_show]), label="Q")
    ax1.set_xlabel("采样点"), ax1.set_ylabel("幅度")
    ax1.set_title("第1路信号时域波形"), ax1.grid(True, alpha=0.3), ax1.legend(loc="upper right")
    ax2 = fig1.add_subplot(212)
    freq_psd, psd = mdlib.psd(s[0], fs, nperseg=1024)  # 功率谱密度 (dB/Hz)
    ax2.plot(freq_psd, psd)
    ax2.axvline(-wb / 2, color="r", linestyle="--", linewidth=1)
    ax2.axvline(wb / 2, color="r", linestyle="--", linewidth=1)
    ax2.set_xlabel("频率 (MHz)"), ax2.set_ylabel("功率谱密度 (dB)")
    ax2.set_title("第1路信号功率谱"), ax2.grid(True, alpha=0.3)
    ax2.set_ylim(psd.max() - 80, psd.max() + 5)  # 压缩动态范围，突出带内/带外
    plt.tight_layout()
    # 13. 空间观测信号功率 2D 热图（theta-phi）
    gain, tt, pp = mmdlib.ant_sig_pow(ant, x_noi, theta_w=theta_w, phi_w=phi_w, div=div, n_sig=1024)
    plt.figure("空间观测信号功率（2D）")
    plt.pcolormesh(np.degrees(tt), np.degrees(pp), gain, shading="auto", cmap="jet")
    plt.colorbar(label="功率")
    plt.xlabel("theta (deg)"), plt.ylabel("phi (deg)")
    plt.title("空间观测信号功率（2D）"), plt.grid(False)
    # 14. 第 1 路赋形权下的空间波束方向图
    mmdlib.ant_beam_pattern(ant, W[0], theta_w=theta_w, phi_w=phi_w, div=div, coord="angle")


if __name__ == "__main__":
    plt.ion()  # 画图交互
    # demo1()  # demo1：原始/赋形波束图
    n_bf = 4  # 随机方位数（流数）
    theta_in = np.round(np.random.uniform(-60, 60, n_bf), 1).tolist()  # 随机俯仰角（度）
    phi_in = np.round(np.random.uniform(-180, 180, n_bf), 1).tolist()  # 随机方位角（度）
    print("随机方位 theta (deg)：", theta_in)
    print("随机方位 phi (deg)：", phi_in)
    # demo2(theta_in, phi_in)  # demo2：纯时域 BF
    demo3(theta_in, phi_in)  # demo3：频域生成/频域 BF/IFFT 时域加噪
    print("Good luck!!!")
