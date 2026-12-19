"""carry_sig_dlib 各子函数的 DEMO 例程
作者：戴征坚
修改说明（V1.0）：时间：2026/10/19:修改人：戴征坚
修改内容：dif_duc 多载波 DUC + CFR 链路 demo
"""

# region 导入函数库和一些全局处理
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 上级目录（dLib 根），保证拷贝整个文件夹后可运行
import carry_sig_dlib as cslib
import math_dlib as mdlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


if __name__ == "__main__":
    plt.ion()  # 画图交互
    # 1. 参数设置（dif 与 _DIF_DEFAULTS 当前设置一致）
    fs, sig_len = 30.72, 16384  # 基带采样率 (MHz)、每个载波的信号长度
    nbit_dfe, pwr_dfe = 16, -17.0  # DFE 位宽、信号功率 (dBFS)
    rcf = np.array([1])  # 载波成形滤波器
    up0, up1, up3 = 4, 2, 2  # 载波插值、合路插值、CFR 后插值倍数
    cfr_gate = -10.0  # CFR 门限 (dBFS)
    bw, nco, pwr = [20, 10], [-15, 25], [0, 6]  # 载波带宽、频点、相对功率差 (dB)
    dif = {"fs": fs, "nbit_dfe": nbit_dfe, "pwr_dfe": pwr_dfe, "rcf": rcf,
           "up0": up0, "up1": up1, "up3": up3, "cfr_gate": cfr_gate,
           "bw": bw, "NCO": nco, "pwr": pwr}
    # 2. 用 gen_sig 生成各载波信号
    s = np.zeros((len(bw), sig_len), complex)
    for i in range(len(bw)):
        s[i] = mdlib.gen_sig(fs, bw[i], sig_len)  # 载波带宽的宽带复信号
    # 3. 数字中频处理：载波插值、NCO 合路、CFR 削峰、CFR 后插值
    s_dpd, s_cfr, s_cfr_in = cslib.dif_duc(s, dif, plot="DUC")
    # 4. 打印结果
    par = lambda x: 10 * np.log10(np.max(np.abs(x) ** 2) / np.mean(np.abs(x) ** 2))  # PAR (dB)
    pwr = lambda x: 20 * np.log10(np.sqrt(np.mean(np.abs(x) ** 2)) / 2 ** (nbit_dfe - 1))  # 信号功率 (dBFS)
    _, evm = mdlib.cal_nmse(s_cfr, s_cfr_in)  # CFR 引入的 EVM
    print(f"CFR 前 PAR = {par(s_cfr_in):.2f} dB，CFR 后 PAR = {par(s_cfr):.2f} dB，EVM 恶化 = {evm:.2f}%")
    print(f"信号功率：CFR 前 {pwr(s_cfr_in):.2f} dBFS，CFR 后 {pwr(s_cfr):.2f} dBFS，DUC 输出 {pwr(s_dpd):.2f} dBFS")
    print(f"信号长度：CFR 输入 {len(s_cfr_in)}，CFR 输出 {len(s_cfr)}，DUC 输出 {len(s_dpd)}")
    print("Good luck!!!")
