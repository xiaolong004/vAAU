"""mp_dpd_dlib DEMO 程序
demo1：读取数据 + align 对齐并画图；demo2：spline 基完整 DPD 流程；demo3：poly 基完整 DPD 流程
作者：戴征坚
日期: 2023.05.28
修改记录：版本号   修改人  修改时间    修改摘要
          V1.0     dzj   23.05.30   初稿
          V2.0     dzj   25.05.26   重构
          V3.0     dzj   26.07.08   增加评估功能
"""

# region 导入函数库和一些全局处理
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import scipy.io as sio

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # 上级目录（dLib 根），保证拷贝整个文件夹后可运行
import mp_dpd_dlib as pdlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


def demo1():
    """demo1：读取 tx0/fb0/fs 数据，做时延、幅度、相位对齐并画图"""
    # 1. 参数设置
    mulu_data = str(Path(__file__).resolve().parent) + r"\tx0+fb0+fs.npy"  # 数据文件路径
    fb_gain = 10  # 反馈信号增益补偿
    plot = "时延对齐"  # 绘图名称
    # 2. 读取数据
    data = sio.loadmat(mulu_data)
    tx0 = np.reshape(data["tx0"], -1)  # 发射信号
    fb0 = np.reshape(data["fb0"], -1) * fb_gain  # 反馈信号
    fs = float(np.reshape(data["fs"], -1)[0])  # 信号采样率
    # 3. 时延、幅度、相位对齐（内部打印长度/时延/增益/相位，plot 非空时画图）
    tx, fb = pdlib.align(tx0, fb0, fs, plot=plot)
    return tx, fb


def demo2():
    """demo2：完整 DPD 处理流程（读取、对齐、参数、预处理、LS 求解、观测、LUT 校验）"""
    # 1. 参数设置
    mulu_data = str(Path(__file__).resolve().parent) + r"\tx0+fb0+fs.npy"  # 数据文件路径
    fb_gain = 10  # 反馈信号增益补偿
    dpd_mod, itrn = 2, 0  # DPD 模型（2 增强型）、迭代次数
    plot = "DPD"  # 绘图名称
    # 2. 读取数据
    data = sio.loadmat(mulu_data)
    tx0 = np.reshape(data["tx0"], -1)  # 发射信号
    fb0 = np.reshape(data["fb0"], -1) * fb_gain  # 反馈信号
    fs = float(np.reshape(data["fs"], -1)[0])  # 信号采样率
    # 3. 时延、幅度、相位对齐（打印长度/时延/增益/相位，画原始/对齐后信号及时延相关图）
    tx, fb = pdlib.align(tx0, fb0, fs, plot=plot)
    # 4. DPD 参数设置（打印全部参数信息）
    dpd = pdlib.set_para(str(Path(__file__).resolve().parent), fs, itrn, dpd_mod)
    # 5. DPD 数据预处理（内部打印 R/Z 矩阵维度）
    dpddata = pdlib.dpddata_pro(tx, fb, dpd)
    # 6. LS 法求解 DPD 表格
    lut = pdlib.dpd_ls(dpddata["s"], dpddata["p"], dpddata["z"], dpd)
    # 7. 结果观测（频域/时域/AM-AM/AM-PM 图）
    dpddata = pdlib.show_dpd(dpddata, lut, dpd)
    # 8. LUT 校验（打印峰值并画 LUT 图）
    pdlib.check_lut(lut, "LUT")
    return dpddata, lut


def demo3():
    """demo3：完整的 poly（多项式基）DPD 处理流程：读取、对齐、参数、预处理、求解、观测、校验"""
    # 1. 参数设置
    mulu = str(Path(__file__).resolve().parent)  # 数据目录
    mulu_data = mulu + r"\tx0+fb0+fs.npy"  # 数据文件路径
    fb_gain = 10  # 反馈信号增益补偿
    dpd_mod, itrn = 2, 0  # DPD 模型（2 增强型）、迭代次数
    model = "poly"  # DPD 处理方法：多项式基
    plot = "DPD-poly"  # 绘图名称
    # 2. 读取数据
    data = sio.loadmat(mulu_data)
    tx0 = np.reshape(data["tx0"], -1)  # 发射信号
    fb0 = np.reshape(data["fb0"], -1) * fb_gain  # 反馈信号
    fs = float(np.reshape(data["fs"], -1)[0])  # 信号采样率
    # 3. 时延、幅度、相位对齐（打印长度/时延/增益/相位，画原始/对齐后信号及时延相关图）
    tx, fb = pdlib.align(tx0, fb0, fs, plot=plot)
    # 4. DPD 参数设置（打印全部参数；poly 的 idxQ-1、lutlen×2、u1/u2 在函数内完成）
    dpd = pdlib.set_para(mulu, fs, itrn, dpd_mod, model=model)
    # 5. DPD 数据预处理（打印最大峰值对应的 LUT 长度）
    dpddata = pdlib.dpddata_pro(tx, fb, dpd)
    # 6. LS 法求解 DPD 表格（打印 R/Z 矩阵维度）
    lut = pdlib.dpd_ls(dpddata["s"], dpddata["p"], dpddata["z"], dpd)
    # 7. 结果观测（频域/时域/AM-AM/AM-PM 图）
    dpddata = pdlib.show_dpd(dpddata, lut, dpd)
    # 8. LUT 校验（打印峰值与有效长度并画 LUT 图）
    pdlib.check_lut(lut, "LUT-poly")
    return dpddata, lut


if __name__ == "__main__":
    plt.ion()  # 画图交互
    # demo1()  # demo1：读取数据 + align 对齐并画图
    # demo2()  # demo2：完整 spline 基 DPD 处理流程
    demo3()  # demo3：完整 poly 基 DPD 处理流程
    print("Good luck!!!")
