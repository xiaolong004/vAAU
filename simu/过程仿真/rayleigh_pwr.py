"""
功能：宽带信号的瑞利包络功率分布验证——按带宽生成信号，对比实测平均功率与瑞利分布积分功率
主要流程包括：
  1. 在 fs=122.88 MHz 下按 5/10/20/40/80 MHz 带宽生成 65536 点宽带复信号，统计平均功率
  2. 由实测平均功率估计瑞利分布尺度参数 sigma（复高斯每维标准差）
  3. 将包络功率等分为 1024 份，按瑞利（指数）分布逐箱积分得到理论平均功率
  4. 对比不同 sigma 尺度下的理论功率与实测功率，打印结果并绘图
作者：戴征坚
版本号：V1.0
修改日期：2026/11/18
"""

# region 导入库
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))  # 上级目录下 lib
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib" / "dLib"))  # 上级 lib 目录下的 dLib
import math_dlib as mdlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 中文字库
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示
# endregion

# region 全局参数
FS = 122.88  # float，基带采样率 (MHz)
WB_LIST = [5, 10, 20, 40, 80]  # list[int]，循环生成的信号带宽 (MHz)
SIGLEN = 65536  # int，每个带宽生成的信号点数
N_PWR_BIN = 1024  # int，包络功率等分份数
PMAX_FACTOR = 10.0  # float，积分上限相对平均功率的倍数（10 倍时截断概率约 4.5e-5）
SIGMA_SCALE = [0.6, 0.8, 1.0, 1.2, 1.4]  # list[float]，sigma 相对实测估计值的缩放系数
RAND_SEED = 2026  # int，随机种子（固定以便复现）
# endregion


def rayleigh_pwr_integ(sigma: float, nbin: int, pmax_factor: float):
    """在包络功率的等宽分箱上按瑞利分布积分，计算理论平均功率。

    Args:
        sigma (float): 瑞利分布尺度参数（复高斯信号每维标准差）。
        nbin (int): 包络功率等分份数。
        pmax_factor (float): 积分上限相对平均功率的倍数。

    Returns:
        res (dict): 含 sigma、p_avg（2σ²，理想积分值）、p_int（逐箱精确积分和）、
            p_mid（箱中点近似和）、prob_sum（分箱概率和）。

    Note:
        复高斯信号包络 r 服从瑞利分布，包络功率 p=r² 服从指数分布，
        其均值 p_avg=2σ²；理论功率 = Σ ∫_{箱内} p·f(p)dp。
        Author: 戴征坚
    """
    p_avg = 2.0 * sigma ** 2  # 包络功率均值
    p_edge = np.linspace(0.0, pmax_factor * p_avg, nbin + 1)  # 功率分箱边界
    p_lo, p_hi = p_edge[:-1], p_edge[1:]  # 每箱上下边界
    exp_lo, exp_hi = np.exp(-p_lo / p_avg), np.exp(-p_hi / p_avg)  # 指数分布尾概率
    p_int = (p_lo + p_avg) * exp_lo - (p_hi + p_avg) * exp_hi  # ∫_{lo}^{hi} p·f(p)dp
    prob = exp_lo - exp_hi  # 每箱概率
    p_mid = 0.5 * (p_lo + p_hi)  # 箱中点功率
    res = {
        "sigma": sigma,
        "p_avg": p_avg,
        "p_int": float(np.sum(p_int)),  # 逐箱精确积分求和
        "p_mid": float(np.sum(p_mid * prob)),  # 箱中点×概率近似
        "prob_sum": float(np.sum(prob)),  # 分箱概率和（检验截断）
    }
    return res


def rayleigh_pwr_pdf(p: np.ndarray, sigma: float):
    """瑞利包络功率的概率密度（包络功率服从指数分布）。

    Args:
        p (ndarray): 包络功率采样点。
        sigma (float): 瑞利分布尺度参数。

    Returns:
        pdf (ndarray): 对应的概率密度值。

    Author: 戴征坚
    """
    p_avg = 2.0 * sigma ** 2  # 包络功率均值
    pdf = np.exp(-p / p_avg) / p_avg  # 指数分布 pdf
    return pdf


if __name__ == "__main__":
    plt.ion()  # 画图交互
    np.random.seed(RAND_SEED)  # 固定随机种子，保证各带宽结果可复现

    n_wb = len(WB_LIST)  # 带宽个数
    p_meas = np.zeros(n_wb)  # 各带宽实测平均功率
    sigma_est = np.zeros(n_wb)  # 各带宽瑞利尺度估计值
    p_int = np.zeros(n_wb)  # 逐箱积分理论功率
    p_mid = np.zeros(n_wb)  # 箱中点近似功率
    p_ideal = np.zeros(n_wb)  # 2σ² 理想积分功率
    p_scale = np.zeros((n_wb, len(SIGMA_SCALE)))  # 不同 sigma 尺度下的理论功率

    # 1~4. 逐带宽生成信号、统计功率、瑞利积分并与实测对比
    print("=" * 100)
    print(
        f"{'带宽/MHz':>8}{'P_meas/dB':>12}{'sigma':>10}{'P_int/dB':>11}"
        f"{'P_mid/dB':>11}{'P_ideal/dB':>12}{'误差/dB':>10}{'尾概率':>10}"
    )
    print("-" * 100)
    for i, wb in enumerate(WB_LIST):
        s = mdlib.gen_sig(FS, wb, SIGLEN)  # 能量归一的宽带复信号
        p_meas[i] = np.mean(np.abs(s) ** 2)  # 实测平均功率（包络功率均值）
        sigma_est[i] = np.sqrt(p_meas[i] / 2.0)  # 由 P=2σ² 反推瑞利尺度
        res = rayleigh_pwr_integ(sigma_est[i], N_PWR_BIN, PMAX_FACTOR)  # 瑞利分布积分
        p_int[i], p_mid[i], p_ideal[i] = res["p_int"], res["p_mid"], res["p_avg"]  # 记录结果
        err_db = 10 * np.log10(p_int[i] / p_meas[i])  # 理论减实测（dB）
        print(
            f"{wb:>8d}{10 * np.log10(p_meas[i]):>12.4f}{sigma_est[i]:>10.4f}"
            f"{10 * np.log10(p_int[i]):>11.4f}{10 * np.log10(p_mid[i]):>11.4f}"
            f"{10 * np.log10(p_ideal[i]):>12.4f}{err_db:>10.5f}{res['prob_sum']:>10.6f}"
        )
    print("=" * 100)

    # 5. 不同 sigma 尺度下的理论功率（尺度=1 时应与实测一致）
    for i in range(n_wb):
        for j, scale in enumerate(SIGMA_SCALE):
            p_scale[i, j] = rayleigh_pwr_integ(scale * sigma_est[i], N_PWR_BIN, PMAX_FACTOR)["p_int"]
    print("\n不同 sigma 尺度下的理论平均功率 (dB，各带宽信号功率均归一，故各行相同)")
    print(f"{'带宽/MHz':>10}" + "".join(f"{f'{sc:.1f}σ':>12}" for sc in SIGMA_SCALE))
    for i, wb in enumerate(WB_LIST):
        print(f"{wb:>10d}" + "".join(f"{10 * np.log10(p_scale[i, j]):>12.4f}" for j in range(len(SIGMA_SCALE))))

    # 6. 绘图：不同带宽功率对比 + sigma 尺度特性
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(WB_LIST, 10 * np.log10(p_meas), "o-", lw=2, label="实测平均功率")
    ax[0].plot(WB_LIST, 10 * np.log10(p_int), "x--", lw=2, label="瑞利逐箱积分")
    ax[0].plot(WB_LIST, 10 * np.log10(p_mid), "s:", lw=1.5, label="箱中点近似")
    ax[0].set_xlabel("带宽 (MHz)"), ax[0].set_ylabel("平均功率 (dB)")
    ax[0].grid(True), ax[0].legend(), ax[0].set_title("不同带宽平均功率对比")
    ax[1].plot(WB_LIST, 10 * np.log10(p_int / p_meas), "o-", lw=2, label="积分-实测误差")
    ax[1].plot(WB_LIST, 10 * np.log10(p_mid / p_meas), "s--", lw=1.5, label="中点-实测误差")
    ax[1].axhline(0, c="k", ls=":", lw=1)
    ax[1].set_xlabel("带宽 (MHz)"), ax[1].set_ylabel("误差 (dB)")
    ax[1].grid(True), ax[1].legend(), ax[1].set_title("理论功率相对实测误差")
    fig.tight_layout()

    sigma0 = np.sqrt(p_meas.mean() / 2.0)  # 参考瑞利尺度（平均功率口径）
    p_axis = np.linspace(0.0, PMAX_FACTOR * 2 * sigma0 ** 2, 501)  # 包络功率采样
    fig, ax = plt.subplots(2, 1, figsize=(8, 7))
    for scale in SIGMA_SCALE:
        ax[0].plot(
            p_axis,
            rayleigh_pwr_pdf(p_axis, scale * sigma0),
            lw=1.5,
            label=f"σ = {scale:.1f}σ0",
        )
    for i, wb in enumerate(WB_LIST):
        ax[0].axvline(p_meas[i], c="k", ls="--", lw=0.8, alpha=0.5)
    ax[0].set_xlabel("包络功率 p"), ax[0].set_ylabel("概率密度 f(p)")
    ax[0].grid(True), ax[0].legend(), ax[0].set_title("不同 σ 下的瑞利包络功率分布（黑虚线为实测功率）")
    ax[1].plot(
        SIGMA_SCALE,
        10 * np.log10(p_scale.mean(axis=0)),
        "o-",
        lw=2,
        label="理论 P = 2σ²",
    )
    ax[1].scatter(
        np.full(n_wb, 1.0), 10 * np.log10(p_meas), c="r", zorder=3, label="各带宽实测（σ 取估计值）"
    )
    ax[1].set_xlabel("σ 相对尺度系数"), ax[1].set_ylabel("平均功率 (dB)")
    ax[1].grid(True), ax[1].legend(), ax[1].set_title("理论功率随 σ 尺度变化")
    fig.tight_layout()

    print("Good luck!!!")
