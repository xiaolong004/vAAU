"""
DPD 数据处理与记忆多项式模型处理函数库
  作者：戴征坚
  修改说明（V1.0）：时间：2026/05/25:修改人：戴征坚
  修改内容：整理和重建函数库
  修改说明（V1.0）：时间：2025/5/22:修改人：戴征坚
  修改内容：基于原有的 DPD LIB 做精简和整理
  子函数说明：
  set_para：基础的 DPD 参数设置（缺省键由 _DPD_PARA_DEFAULT 提供）
  align：时延、幅度、相位对齐处理（精时延插值 8 倍）
  dpddata_pro：DPD 数据预处理
  cal_ampm：计算 AM-AM 及 AM-PM 失真
  dpd_ls：用 LS 法计算 DPD 参数
  dpd_lut：DPD 过查找表模型
  gen_mp_r：生成记忆多项式的 R、Z
  gen_sp_basis：生成一阶样条基函数
  gen_sp_r：生成样条基的 R、Z
  r_fil：对信号进行 R 矩阵滤波
  r_pw：对信号按照信号的当前模值进行 PW 分段
  cal_coef：利用最小二乘法计算 Rw=Z 的系数 w
  get_mp_lut：根据 R 和 Z 计算记忆多项式的 DPD 查找表
  get_sp_lut：根据 R 和 Z 计算样条基的 DPD 查找表
  show_dpd：DPD 结果观测和绘图
  check_lut：检查查找表和画图
"""

# region 导入函数库和一些全局处理
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray
from numpy.typing import NDArray
from scipy import signal

import math_dlib as mlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名
# endregion


_DPD_PARA_DEFAULT = {  # set_para 默认参数字典（除 mulu、fs、itrn、dpd_mod、model 外的键值）
    "PolyPhase": 2,  # int，多相处理标志：1 单倍速率；2 两倍速率多相
    "adpt": "forward",  # str，迭代方式："forward" 正向；"backward" 反向
    "Noise": -50,  # float，LS 求解加噪 (dB)
    "idxG": 1.0,  # float，索引拉伸因子
    "Pw": False,  # bool，PW 标志：True 使用；False 不用
    "RFilt": False,  # bool，R 矩阵滤波标志：True 使用；False 不用
    "uH": 8192,  # float，增强型模型降因子
    "PwGain": 5,  # float，PW 加权量
    "nPw": 4,  # int，PW 分段数
    "log": None,  # object，日志对象，None 表示直接 print
    "print": True,  # bool，print 标志：True 打印；False 不打印
    "nfft": 1024,  # int，FFT 长度
    "idxQ": 10,  # int，索引量化值（spline）
    "lutlen": 32,  # int，表格长度（spline）
    "SpExp": True,  # bool，spline 基扩展标志：True 使能；False 不使能
    "SpTh": 2000,  # int，spline 基扩展门限（节点影响因子*P）
}


def set_para(mulu: str, fs: float, itrn: int = 0, dpd_mod: int = 0, model: str = "spline"):
    """基础的 DPD 参数设置。

    Args:
        mulu (str): 处理数据所在的目录。
        fs (float): 数据速率。
        itrn (int): 迭代次数，默认 0。
        dpd_mod (int): DPD 模型选择，0 无记忆模型；1 扩展记忆多项式模型；2 增强型模型。
        model (str): DPD 处理方法，"poly" 多项式；"spline" 样条，默认 "spline"。

    Returns:
        dpd (dict): DPD 参数字典。

    Author: 戴征坚
    """
    if model not in ("poly", "spline"):
        raise ValueError("model 仅支持 'poly' 或 'spline'！")
    dpd = {**_DPD_PARA_DEFAULT, "itrn": itrn, "model": model}  # 默认参数 + 迭代次数 + 模型
    dpd["LutFile"] = mulu + r"LUT.npy"  # DPD 表格存储路径
    dpd["fs"] = fs * dpd["PolyPhase"]  # DPD 采样率
    if dpd["model"] == "poly":  # 多项式基：索引量化值减 1，表格长度加倍
        dpd["idxQ"] -= 1
        dpd["lutlen"] *= 2
        dpd["u1"], dpd["u2"] = 6000, 10000  # 降条件数因子
    dlt_pw = (dpd["lutlen"] - 1) / dpd["nPw"]  # 按照均匀的 PW 分段
    dpd["PwTh"] = np.arange(0, dpd["lutlen"], dlt_pw) * (2 ** dpd["idxQ"] * dpd["idxG"])  # PW 门限
    # 给出几个简单的 DPD 模型
    if dpd_mod == 0:  # 无记忆模型
        dpd["Sidx"], dpd["Pidx"], dpd["Aidx"], dpd["Bidx"] = np.array([0]), np.array([0]), np.array([0]), np.array([0])
        dpd["Hord"], dpd["const"], dpd["poly"] = np.zeros(1), np.array([1]), np.array([5])
    elif dpd_mod in (1, 2):  # 扩展的记忆多项式模型(11LUT)
        dpd["Sidx"] = np.array([-3, -2, -1, -1, 0, 0, 0, 1, 1, 2, 3])  # 信号延迟
        dpd["Pidx"] = np.array([-3, -2, -1, 0, 0, -1, 1, 1, 0, 2, 3])  # 索引延迟
        dpd["const"] = np.array([1, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1])  # 常数项标志
        dpd["poly"] = np.array([5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5])  # 多项式系数
        dpd["Aidx"] = np.zeros(len(dpd["Sidx"]), int)  # H 模型的信号延迟
        dpd["Bidx"] = np.zeros(len(dpd["Sidx"]), int)  # H 模型的信号共轭延迟
        dpd["Hord"] = np.zeros(len(dpd["Sidx"]), int)  # H 模型使能：0：无 H 模型
        if dpd_mod == 2:  # 增强型模型，在上个模型的基础上增加增强型模型
            t_sidx = np.array([-2, -1, 0, 0, 1, 2])  # 信号延迟
            t_pidx = np.array([-4, -3, -2, 2, 3, 4])  # 索引延迟
            t_const = np.array([0, 0, 0, 0, 0, 0])  # 多项式常数项使能：0-无常数项；1-有常数项
            t_poly = np.array([5, 5, 5, 5, 5, 5])  # 多项式最大阶数
            t_aidx = np.array([-3, -2, -1, 1, 2, 3])  # H 模型的信号延迟
            t_bidx = np.array([-5, -3, 0, 3, 5, 6])  # H 模型的信号共轭延迟
            t_hord = np.array([1, 1, 1, 1, 1, 1])  # H 模型使能：0-无 H 模型；1-有 H 模型
            dpd["Sidx"] = np.hstack([dpd["Sidx"], t_sidx])
            dpd["Pidx"] = np.hstack([dpd["Pidx"], t_pidx])
            dpd["const"] = np.hstack([dpd["const"], t_const])
            dpd["poly"] = np.hstack([dpd["poly"], t_poly])
            dpd["Aidx"] = np.hstack([dpd["Aidx"], t_aidx])
            dpd["Bidx"] = np.hstack([dpd["Bidx"], t_bidx])
            dpd["Hord"] = np.hstack([dpd["Hord"], t_hord])
    else:
        raise ValueError("dpd_mod 的模型配置模式暂不支持！！！")
    dpd["deep"] = max(np.hstack((dpd["Sidx"], dpd["Pidx"], dpd["Aidx"], dpd["Bidx"])))  # memory deep
    dpd["odly"] = min(np.hstack((dpd["Sidx"], dpd["Pidx"], dpd["Aidx"], dpd["Bidx"])))  # over delay
    dpd["0idx"] = np.where(np.logical_and(dpd["Sidx"] == 0, dpd["Pidx"] == 0))[0][0]  # 直通项索引
    # 参数打印
    adpt_type = "正" if dpd["adpt"] == "forward" else "反"
    print(f"{adpt_type}向迭代")
    basis_type = "样条" if dpd["model"] == "spline" else "多项式"
    print(f"{basis_type}基")
    polyphase_status = "ON" if dpd["PolyPhase"] == 2 else "OFF"
    print(f"多相建模 {polyphase_status}  {dpd['PolyPhase']}相")
    if dpd["model"] == "spline":
        spexp_status = "ON" if dpd["SpExp"] else "OFF"
        print(f"样条基拉伸 {spexp_status}")
    rfilt_status = "ON" if dpd["RFilt"] else "OFF"
    print(f"R 矩阵滤波 {rfilt_status}")
    pw_status = "ON" if dpd["Pw"] else "OFF"
    print(f"PW 模值分段 {pw_status}")

    print("============ 门限参数设置 ============")
    if dpd["Pw"]:
        print(f"PW 增益参数为 {dpd['PwGain']}")
        print(f"PW 门限为 {dpd['PwTh']}")
    print(f"LS 求解加噪大小 {dpd['Noise']}dB")
    print(f"索引拉伸因子为 {dpd['idxG']}")
    print(f"H 模型归一化因子为 {dpd['uH']}")
    print("============ 表格参数设置 ============")
    print(f"表格索引量化值为 2**{dpd['idxQ']} ({2 ** dpd['idxQ']})")
    print(f"表格长度为 {dpd['lutlen']}")
    print(f"表格最大值为 {dpd['lutlen'] * 2 ** dpd['idxQ']}")
    print(f"PDC 数目：{len(dpd['Sidx'])}")
    return dpd


def align(tx0: Vector, fb0: Vector, fs: float = 1.0, plot: str | None = None):
    """时延、幅度、相位对齐处理（精时延插值 8 倍）。

    Args:
        tx0 (Vector): 原始前向信号。
        fb0 (Vector): 原始反馈信号。
        fs (float): 采样率 (MHz)，仅用于绘图，默认 1。
        plot (str | None): 绘图名称，None 表示不画图；非空时绘制原始/对齐后信号的时域频域图及时延相关图。

    Returns:
        tx (Vector): 时延对齐后的前向信号。
        fb (Vector): 时延对齐后的反馈信号。

    Author: 戴征坚
    """
    print(f"tx0 长度：{len(tx0)}，fb0 长度：{len(fb0)}")
    plot_dly = None if plot is None else plot + " 时延相关"
    dly, tx, fb = mlib.align_dly(tx0, fb0, intp=8, plot=plot_dly)  # 时延对齐（精时延插值 8 倍）
    print(f"时延求取值：{dly}")
    # 幅度对齐
    g = np.sqrt(np.mean(np.abs(tx) ** 2) / np.mean(np.abs(fb) ** 2))
    print(f"幅度对齐值：{20 * np.log10(g):.4f} dB")
    fb = fb * g
    # 相位对齐（归一化相位：幅度门限内取均值）
    px_mean = np.sqrt(np.mean(np.abs(tx) ** 2))
    idx = np.where(np.logical_and(np.abs(tx) > 0.04 * px_mean, np.abs(tx) < 2.57 * px_mean))[0]
    p = np.angle(np.mean(tx[idx] / fb[idx]))
    print(f"相位对齐值：{p / np.pi * 180:.4f} 度")
    fb = fb * np.exp(1j * p)
    if plot is not None:
        # 原始/对齐后信号的时域、频域对比图（原始信号未对齐，不画矢量误差）
        for xs, ys, name, show_err in [(tx0, fb0, "原始信号", False), (tx, fb, "对齐后信号", True)]:
            freq, px = mlib.psd(xs, fs, 1024)
            _, py = mlib.psd(ys, fs, 1024)
            _, ax = plt.subplots(2, 1, tight_layout=True)
            ax[0].plot(np.abs(xs), "-b.", label=" X"), ax[0].plot(np.abs(ys), "-r.", label=" Y")
            if show_err:
                ax[0].plot(np.abs(xs - ys), "-k.", label="矢量误差")
            ax[0].set_title("时域 " + plot + "（" + name + "）")
            ax[0].set_ylabel("幅度"), ax[0].grid(True), ax[0].legend()
            ax[1].plot(freq, px, "-b.", label=" X"), ax[1].plot(freq, py, "-r.", label=" Y")
            if show_err:
                _, pe = mlib.psd(ys - xs, fs, 1024)
                ax[1].plot(freq, pe, "-k.", label="矢量误差")
            ax[1].set_title("频域 " + plot + "（" + name + "）")
            ax[1].set_ylabel("幅度"), ax[1].grid(True), ax[1].legend()
    return tx, fb


def dpddata_pro(tx: Vector, fb: Vector, dpd: dict):
    """DPD 数据预处理。

    Args:
        tx (Vector): TX 信号向量。
        fb (Vector): FB 信号向量。
        dpd (dict): DPD 参数字典。

    Returns:
        dpddata (dict): DPD 数据字典。

    Author: 杨亮东，戴征坚
    """
    # 多相
    if dpd["PolyPhase"] == 2:
        tx = mlib.resamp(tx, dpd["PolyPhase"], 1)
        fb = mlib.resamp(fb, dpd["PolyPhase"], 1)
    # 过旧表
    if dpd["itrn"] == 0:  # 首次过表
        tx = tx[dpd["deep"] : len(tx) + dpd["odly"]]  # 前后抛点
        fb = fb[dpd["deep"] : len(fb) + dpd["odly"]]
        xdpd = tx.copy()
    else:
        lut = dpd["lut"].copy()
        xdpd = dpd_lut(np.abs(tx), tx, lut, dpd)
        tx = tx[dpd["deep"] : len(tx) + dpd["odly"]]  # 前后抛点
        fb = fb[dpd["deep"] : len(fb) + dpd["odly"]]
        if dpd["RFilt"]:  # R 矩阵滤波
            xdpd = signal.convolve(xdpd, dpd["fil_R"], "valid")
            dly = len(dpd["fil_R"]) // 2
            tx = tx[dly:-dly]
            fb = fb[dly:-dly]
    if dpd["print"]:  # 打印最大峰值对应的 LUT 查找表长度
        max_idx = int(np.ceil(np.max(np.abs(tx)) * dpd["idxG"] / 2 ** dpd["idxQ"]))
        print(f"最大峰值对应的 LUT 查找表长度为：{max_idx}")
    xdpd = xdpd * np.sqrt(np.mean(np.abs(tx) ** 2) / np.mean(np.abs(xdpd) ** 2))  # Xdpd 与 X 增益对齐
    # DPD 数据字典
    dpddata = dict()  # DPD 信号字典
    dpddata["p"] = np.abs(tx)  # 模值信号
    dpddata["x"] = tx.copy()  # 前向信号
    dpddata["y"] = fb.copy()  # 反馈信号
    dpddata["xdpd"] = xdpd.copy()  # 过旧表信号
    if dpd["adpt"] == "backward":  # 反向建模
        dpddata["s"] = fb.copy()
        dpddata["z"] = xdpd.copy()  # DPD 建模目标信号
    else:  # 正向建模
        dpddata["s"] = tx.copy()
        dpddata["z"] = tx + xdpd - fb  # DPD 建模目标信号
    return dpddata


def cal_ampm(tx: Vector, fb: Vector):
    """计算 AM-AM 及 AM-PM 失真。

    Args:
        tx (Vector): 功放输入信号向量。
        fb (Vector): 功放输出信号向量。

    Returns:
        am_in (Vector): 输入信号幅度。
        am_am (Vector): AM-AM 失真 (dB)。
        am_pm (Vector): AM-PM 失真 (度)。

    Author: 杨亮东
    """
    tx_mean = np.sqrt(np.mean(np.abs(tx) ** 2))
    idx = np.where(np.logical_and(np.abs(tx) > tx_mean * 0.05, np.abs(tx) < tx_mean * 5))[0]
    am_in = np.abs(tx[idx])
    am_am = 20 * np.log10(np.abs(fb[idx]) / np.abs(tx[idx]))
    am_pm = np.angle(fb[idx] / tx[idx], deg=True)
    return am_in, am_am, am_pm


def dpd_ls(s: Vector, p0: Vector, z0: Vector, dpd: dict):
    """用 LS 法计算 DPD 参数。

    Args:
        s (Vector): DPD 提表输入信号。
        p0 (Vector): DPD 提表索引信号。
        z0 (Vector): DPD 提表目标信号。
        dpd (dict): DPD 参数。

    Returns:
        lut (ndarray): DPD 表格 [lutlen, npdc, npw]。

    Author: 杨亮东
    """
    if dpd["model"] == "poly":  # 多项式基
        r, z, max_p = gen_mp_r(s, p0, z0, dpd)
    else:  # spline 基
        r, z, spy = gen_sp_r(s, p0, z0, dpd)
    p = p0[dpd["deep"] : len(p0) + dpd["odly"]]  # 与 R、Z 构造抛点同步

    # R 矩阵滤波
    if dpd["RFilt"]:
        fil_r = dpd["fil_R"].copy()
        r, z = r_fil(r, z, fil_r)
        dly = len(fil_r) // 2
        p = p[dly:-dly]

    # PW 加权处理
    if dpd["Pw"]:
        r, z = r_pw(p, r, z, dpd)
    else:  # 矩阵维度扩展，便于处理
        r = r[:, :, np.newaxis]
        z = z[:, np.newaxis]

    if dpd["print"]:
        if dpd["log"] is None:
            print(f"R矩阵构造完成！矩阵维度：{r.shape[0]}x{r.shape[1]}x{r.shape[2]}")
            print(f"Z矩阵构造完成！矩阵维度：{z.shape[0]}x{z.shape[1]}")
        else:
            dpd["log"].info(f"R矩阵构造完成！矩阵维度：{r.shape[0]}x{r.shape[1]}x{r.shape[2]}")
            dpd["log"].info(f"Z矩阵构造完成！矩阵维度：{z.shape[0]}x{z.shape[1]}")

    # 表格求解
    if dpd["model"] == "poly":  # 多项式基
        lut, _ = get_mp_lut(r, z, max_p, dpd)
    else:  # spline 基
        lut, _ = get_sp_lut(r, z, spy, dpd)

    return lut


def dpd_lut(p: Vector, x: Vector, lut: ndarray, dpd: dict):
    """DPD 过查找表模型。

    Args:
        p (Vector): 信号模值 [xlen]。
        x (Vector): 过 DPD 信号 [xlen]。
        lut (ndarray): DPD 表格 [lutlen, npdc, npw]。
        dpd (dict): DPD 参数。

    Returns:
        xdpd (Vector): DPD 后信号，前后抛点 [deep:len(x) + odly]。

    Author: 戴征坚
    """
    lut = lut.copy()  # 变量复制

    # 表格处理和参数初始化
    deep, odly = dpd["deep"], dpd["odly"]
    idx_g, idx_q, uh2 = dpd["idxG"], dpd["idxQ"], dpd["uH"] ** 2
    s_idx = dpd["Sidx"]
    p_idx = dpd["Pidx"]
    a_idx = dpd["Aidx"]
    b_idx = dpd["Bidx"]
    h_ord = dpd["Hord"]
    xdpd_len = len(x) - deep + odly  # 信号过表后长度
    if lut.ndim == 2:
        lut = lut[:, :, np.newaxis]  # 将 lut 扩展成 3 维，即代码支持只有两维的查找表
    npdc = lut.shape[1]  # PDC 张数
    npw = lut.shape[2]  # PW 分段数

    pp = p * idx_g / 2**idx_q  # 此处有索引拉伸
    p_int = np.int16(pp)  # 整数索引
    p_dec = pp - p_int  # 小数索引
    # DPD 过表
    xdpd0 = np.zeros((xdpd_len, npw), dtype=np.complex128)
    for i in range(npw):
        for j in range(npdc):
            start_x = deep - s_idx[j]
            start_p = deep - p_idx[j]
            start_a = deep - a_idx[j]
            start_b = deep - b_idx[j]
            range_x = np.arange(start_x, start_x + xdpd_len)
            range_p = np.arange(start_p, start_p + xdpd_len)
            range_a = np.arange(start_a, start_a + xdpd_len)
            range_b = np.arange(start_b, start_b + xdpd_len)
            l0 = lut[p_int[range_p], j, i]
            l1 = lut[p_int[range_p] + 1, j, i]
            lut_out = l0 + p_dec[range_p] * (l1 - l0)
            xdpd_tmp = x[range_x] * (x[range_a] * x[range_b].conj() / uh2) ** h_ord[j]
            xdpd0[:, i] += xdpd_tmp * lut_out
            if dpd["Pw"] and dpd["RFilt"]:  # R 滤波配合 PW 分段使用
                xdpd0[:, i] = signal.convolve(xdpd0[:, i], dpd["fil_R"], "same")
    # PW 处理
    xdpd = np.zeros(xdpd_len, dtype=np.complex128)
    if npw == 1:
        xdpd = xdpd0[:, 0]
    else:
        p = p[deep : len(p) + odly].copy()
        pw_th = dpd["PwTh"]
        for i in range(npw):
            idx = np.where(np.logical_and(p >= pw_th[i], p < pw_th[i + 1]))[0]
            xdpd[idx] = xdpd0[idx, i]
    return xdpd


def gen_mp_r(s: Vector, p0: Vector, z0: Vector, dpd: dict):
    """生成记忆多项式的 R、Z。

    Args:
        s (Vector): DPD 建模输入信号向量。
        p0 (Vector): DPD 建模模值信号向量。
        z0 (Vector): DPD 建模目标信号向量。
        dpd (dict): DPD 参数字典。

    Returns:
        r (ndarray): 记忆多项式的 R 矩阵 [zlen, nfea]。
        z (Vector): 用于参数求取的 Z 向量 [zlen]。
        max_p (float): 最大模值。

    Author: 戴征坚，杨亮东
    """
    # 参数配置
    deep = dpd["deep"]  # 记忆深度
    odly = dpd["odly"]  # 非因果深度
    npdc = len(dpd["Sidx"])
    pp0 = p0 * dpd["idxG"]  # 此处有索引拉伸
    p = (pp0 - dpd["u1"]) / dpd["u2"]  # 降条件数处理
    z = z0[deep : len(z0) + odly]
    # 构造 R 矩阵
    rrow = len(z)
    rcol = sum(dpd["poly"]) + sum(dpd["const"])
    r = np.zeros([rrow, rcol], dtype=complex)
    ncol = 0  # R 矩阵列计数器
    # 生成 R 矩阵
    for i in range(npdc):
        col = dpd["poly"][i] + dpd["const"][i]
        rseg = np.zeros([rrow, col], dtype=complex)
        start = deep - dpd["Sidx"][i]
        xx = s[start : start + rrow]  # 信号向量
        start = deep - dpd["Pidx"][i]
        pp = p[start : start + rrow]  # 模值向量
        if dpd["Hord"][i] == 0:  # B model
            h = 1
        else:  # H model
            start = deep - dpd["Aidx"][i]
            ha = s[start : start + rrow] / dpd["uH"]  # 增强型信号向量
            start = deep - dpd["Bidx"][i]
            hb = s[start : start + rrow].conj() / dpd["uH"]  # 增强型共轭向量
            h = (ha * hb) ** dpd["Hord"][i]
        if dpd["const"][i] == 1:
            for pord in range(dpd["poly"][i] + 1):
                rseg[:, pord] = xx * (pp**pord) * h
        else:
            for pord in range(1, dpd["poly"][i] + 1):
                rseg[:, pord - 1] = xx * (pp**pord) * h
        r[:, ncol : ncol + col] = rseg.copy()
        ncol = ncol + col
    max_p = np.max(pp0[deep : len(pp0) + odly])
    return r, z, max_p


def gen_sp_basis(p: Vector, dpd: dict):
    """生成一阶样条基函数。

    Args:
        p (Vector): 模值信号向量。
        dpd (dict): DPD 参数字典。

    Returns:
        sp_x (Vector): 样条插值节点。
        sp_y (ndarray): 样条基矩阵。
        sp_mat (ndarray): 样条插值矩阵。

    Author: 杨亮东、戴征坚
    """
    # 参数赋值
    p = p * dpd["idxG"]  # 索引拉伸
    pmax = max(p[dpd["deep"] : len(p) + dpd["odly"]])  # 有效 p 的最大值
    nnode = int(np.ceil(pmax / 2 ** dpd["idxQ"])) + 1  # 节点个数
    sp_x = np.arange(0, nnode * 2 ** dpd["idxQ"], 2 ** dpd["idxQ"])  # 样条基节点
    sp_y = np.eye(nnode)
    # 生成初始基矩阵
    sp_mat = np.zeros([len(p), nnode])
    for i in range(nnode):
        sp_mat[:, i] = np.interp(p, sp_x, sp_y[:, i])

    if dpd["SpExp"]:  # 基拉伸
        # 基拉伸处理，各个节点插值计数+各个节点和模值相乘的插值计数两个门限判断
        node_g = np.arange(nnode) + nnode / 2  # 每个节点的权重
        cal_node = np.sum(sp_mat, axis=0) * node_g
        # 基拉伸
        cal_exp = 0
        for k in range(nnode):
            if cal_node[k] < dpd["SpTh"]:  # 基拉伸
                cal_exp += 1
                if k == 0:
                    sp_y[k + 1, k] = 1 / 2  # 仅向大值点
                elif k == nnode - 1:  # 仅向小值点
                    sp_y[k - 1, k] = 1 / 2
                else:  # 两个方向都拉伸
                    sp_y[k + 1, k] = 1 / 2
                    sp_y[k - 1, k] = 1 / 2
        if cal_exp > 0:  # 经过基拉伸，重新插值
            sp_mat = np.zeros([len(p), nnode])
            for i in range(nnode):
                sp_mat[:, i] = np.interp(p, sp_x, sp_y[:, i])  # 新的样条矩阵
        # 对最后的基矩阵进行判断
        cal_node = np.sum(sp_mat) * node_g
        for k in range(nnode):
            if cal_node[k] < dpd["SpTh"]:
                dpd["log"].error("经过基拉伸后，还不满足样条矩阵判断条件！！！")
                exit()
    return sp_x, sp_y, sp_mat


def gen_sp_r(s: Vector, p0: Vector, z0: Vector, dpd: dict):
    """生成样条基的 R、Z。

    Args:
        s (Vector): DPD 建模输入信号向量。
        p0 (Vector): DPD 建模模值信号向量。
        z0 (Vector): DPD 建模目标信号向量。
        dpd (dict): DPD 参数字典。

    Returns:
        r (ndarray): 样条基的 R 矩阵 [zlen, nnode * npdc]。
        z (Vector): 用于参数求取的 Z 向量 [zlen]。
        spy (ndarray): 样条基函数。

    Author: 杨亮东、戴征坚
    """
    # 参数配置
    deep, odly, uh = dpd["deep"], dpd["odly"], dpd["uH"]  # 记忆深度，非因果深度
    s_idx, p_idx, a_idx, b_idx, h_ord = (
        dpd["Sidx"],
        dpd["Pidx"],
        dpd["Aidx"],
        dpd["Bidx"],
        dpd["Hord"],
    )
    npdc = len(dpd["Sidx"])  # PDC 数目
    _, spy, sp_mat = gen_sp_basis(p0, dpd)  # 样条插值矩阵
    z = z0[deep : len(z0) + odly]  # Z 前后抛点

    # 构造 R 矩阵
    nnode = spy.shape[1]  # 样条节点数目
    rrow = len(z)  # 有效数据长度
    rcol = nnode * npdc  # 特征列数
    r = np.zeros((rrow, rcol), dtype=np.complex128)
    # 生成 R 矩阵
    for i in range(npdc):
        start_x = deep - s_idx[i]
        start_p = deep - p_idx[i]
        xx = s[start_x : start_x + rrow]  # 信号向量
        spi = sp_mat[start_p : start_p + rrow, :]  # 样条矩阵
        if h_ord[i] == 0:  # B model
            r_tmp = spi * xx.reshape(-1, 1)
        else:  # H model
            start_a = deep - a_idx[i]
            start_b = deep - b_idx[i]
            ha = s[start_a : start_a + rrow] / uh  # 增强型信号向量
            hb = s[start_b : start_b + rrow].conj() / uh  # 增强型共轭向量
            h = (ha * hb) ** h_ord[i]
            r_tmp = spi * xx.reshape(-1, 1) * h.reshape(-1, 1)
        r[:, i * nnode : (i + 1) * nnode] = r_tmp.copy()
    return r, z, spy


def r_fil(r: ndarray, z: Vector, h_fil: Vector):
    """对信号进行 R 矩阵滤波。

    Args:
        r (ndarray): R 矩阵 [zlen, nnode * npdc, npw]。
        z (Vector): Z 矩阵 [zlen, npw]。
        h_fil (Vector): R 矩阵滤波器系数。

    Returns:
        rfil (ndarray): 和 R 同维度的滤波后 R 矩阵。
        zfil (ndarray): 和 Z 同维度的滤波后 Z。

    Author: 戴征坚，杨亮东
    """
    r = r.copy()  # 变量复制，避免子函数更改变量
    z = z.copy()  # 变量复制，避免子函数更改变量
    h_fil = h_fil.reshape(-1)

    rfil = signal.convolve(r, h_fil.reshape(-1, 1), "valid")
    zfil = signal.convolve(z, h_fil.reshape(-1), "valid")
    return rfil, zfil


def r_pw(p: Vector, r: ndarray, z: Vector, dpd: dict):
    """对信号按照信号的当前模值进行 PW 分段。

    Args:
        p (Vector): 模值信号向量。
        r (ndarray): R 矩阵 [zlen, nnode * npdc]。
        z (Vector): 目标向量 [zlen]。
        dpd (dict): DPD 参数字典。

    Returns:
        rpw (ndarray): 分段后 R 矩阵 [zlen, nnode * npdc, npw]。
        zpw (ndarray): 分段后 Z [zlen, npw]。

    Author: 杨亮东
    """
    p = p.copy()  # 变量复制，避免子函数更改变量
    r = r.copy()  # 变量复制，避免子函数更改变量
    z = z.copy()  # 变量复制，避免子函数更改变量
    pw_th, pw_gain = dpd["PwTh"], dpd["PwGain"]
    npw = len(pw_th) - 1  # PW 分段数
    rpw = np.repeat(r[:, :, np.newaxis], npw, axis=2)
    zpw = np.repeat(z[:, np.newaxis], npw, axis=1)
    for i in range(npw):
        idx = np.where(np.logical_and(p >= pw_th[i], p < pw_th[i + 1]))[0]
        if len(idx) == 0:
            dpd["log"].error("PW分段门限设置错误，存在某些区间数据为空！！！")
            exit()
        rpw[idx, :, i] *= pw_gain
        zpw[idx, i] *= pw_gain
    return rpw, zpw


def cal_coef(r: ndarray, z: ndarray, noiloc: list | None, noi: float = -60, prt: str | None = None,
             logobj: object | None = None):
    """利用最小二乘法计算 Rw=Z 的系数 w (w = (RHR)^-1 * RHZ)。

    Args:
        r (ndarray): R 矩阵 [zlen, nfea, npw]。
        z (ndarray): Z 矩阵 [zlen, npw]。
        noiloc (list | None): Z 加噪位置。
        noi (float): 求取系数的加噪大小 (dB)，默认 -60。
        prt (str | None): 打印前缀，None 表示不打印条件数。
        logobj (object | None): 日志对象，None 表示直接 print。

    Returns:
        coef (ndarray): 系数矩阵 [nfea, npw]。

    Author: 戴征坚，杨亮东
    """
    r = r.copy()  # 变量复制，避免子函数更改变量
    z = z.copy()  # 变量复制，避免子函数更改变量

    rcol = r.shape[1]  # 特征数
    if r.ndim == 2:
        npw = 1
        r = r[:, :, np.newaxis]  # R 矩阵扩维
        z = z[:, np.newaxis]  # Z 扩维
    elif r.ndim == 3:
        npw = r.shape[2]  # PW 分段数
    else:
        npw = 0
        if logobj is None:
            print("R矩阵维度必须为2或3！")
        else:
            logobj.info("R矩阵维度必须为2或3！")

    # LS 求解
    coef = np.zeros((rcol, npw), dtype=np.complex128)  # 系数矩阵
    rhr_cond = np.zeros(npw)
    for i in range(npw):
        rhr = np.dot(r[:, :, i].T.conj(), r[:, :, i])
        rhz = np.dot(r[:, :, i].T.conj(), z[:, i])
        # 矩阵加噪
        max_diag = np.max(np.abs(np.diag(rhr)))
        noi_val = max_diag * 10 ** (noi / 10)
        noi_mat = noi_val * np.eye(rhr.shape[0])
        rhr += noi_mat
        if noiloc is not None:
            rhz[noiloc] += noi_val  # 直通项加噪
        coef[:, i] = np.linalg.solve(rhr, rhz)  # solve 法
        rhr_cond[i] = np.linalg.cond(rhr)
    if prt is not None:
        pstr = f"{prt}各PW_RHR矩阵条件数为：{np.round(rhr_cond, 1)}"
        if logobj is None:
            print(pstr)
        else:
            logobj.info(pstr)
    return coef


def get_mp_lut(r: ndarray, z: ndarray, max_p: float, dpd: dict):
    """根据 R 和 Z，计算得到记忆多项式的 DPD 查找表。

    Args:
        r (ndarray): R 矩阵 [zlen, nfea, npw]。
        z (ndarray): Z 矩阵 [zlen, npw]。
        max_p (float): 最大模值。
        dpd (dict): DPD 参数字典。

    Returns:
        lut (ndarray): DPD 查找表 [lutlen, nfea, npw]。
        coef (ndarray): DPD 模型系数 [nfea, npw]。

    Author: 戴征坚，杨亮东
    """
    r = r.copy()  # 变量复制，避免子函数更改变量
    z = z.copy()  # 变量复制，避免子函数更改变量

    # 系数求解
    noiseloc = dpd["0idx"]
    coef = cal_coef(r, z, noiloc=noiseloc, noi=dpd["Noise"], prt=None)  # LS 求解

    # 根据多项式系数得到 DPD 表格
    npw = coef.shape[1]
    nlut = len(dpd["Sidx"])
    max_idx = int(np.ceil(max_p / 2 ** dpd["idxQ"]))
    if max_idx >= dpd["lutlen"]:
        dpd["log"].error("表格索引溢出！！！")
        exit()
    # 此处无索引拉伸，索引拉伸在 R 矩阵中已经拉伸了，max_idx 就是拉伸后最大值
    p_sig = (np.arange(dpd["lutlen"]) * 2 ** dpd["idxQ"] - dpd["u1"]) / dpd["u2"]
    lut = np.zeros((dpd["lutlen"], nlut, npw), np.complex128)
    for i in range(npw):
        coef_tmp = coef[:, i].copy()
        for j in range(nlut):
            c = np.zeros(dpd["poly"][j] + 1, np.complex128)
            if dpd["const"][j] == 1:
                c = coef_tmp[dpd["poly"][j] :: -1]
                coef_tmp = coef_tmp[dpd["poly"][j] + 1 :]
            else:
                c[:-1] = coef_tmp[dpd["poly"][j] - 1 :: -1]
                coef_tmp = coef_tmp[dpd["poly"][j] :]
            lut[:, j, i] = np.polyval(c, p_sig)
    lut[max_idx:, :, :] = lut[max_idx, :, :]  # 表格按最大值拉平
    return lut, coef


def get_sp_lut(r: ndarray, z: ndarray, spy: ndarray, dpd: dict):
    """根据 R 和 Z，计算得到样条基的 DPD 查找表。

    Args:
        r (ndarray): R 矩阵 [zlen, nnode * npdc, npw]。
        z (ndarray): Z 向量 [zlen, npw]。
        spy (ndarray): 样条基函数。
        dpd (dict): DPD 参数字典。

    Returns:
        lut (ndarray): DPD 查找表 [lutlen, npdc, npw]。
        coef (ndarray): DPD 模型系数 [nnode * npdc, npw]。

    Author: 杨亮东、戴征坚
    """
    r = r.copy()  # 变量复制，避免子函数更改变量
    z = z.copy()  # 变量复制，避免子函数更改变量

    # 系数求解
    nnode = spy.shape[1]  # 样条插值节点数
    noiseloc = np.r_[dpd["0idx"] * nnode : (dpd["0idx"] + 1) * nnode]
    prt = "RHR " if dpd["print"] else None
    coef = cal_coef(r, z, noiloc=noiseloc, noi=dpd["Noise"], prt=prt)  # LS 求解

    # 根据系数得到 DPD 表格
    npdc = len(dpd["Sidx"])
    npw = coef.shape[1]
    lut_coef = coef.reshape((nnode, npdc, npw), order="F")
    for i in range(npw):
        lut_coef[:, :, i] = np.dot(spy, lut_coef[:, :, i])

    lut = np.zeros((dpd["lutlen"], npdc, npw), dtype=np.complex128)
    lut[:nnode, :, :] = lut_coef.copy()  # 有效节点
    lut[nnode:, :, :] = lut_coef[-1, :, :].copy()  # 表格拉平
    return lut, coef


def show_dpd(dpddata: dict, lut: ndarray, dpd: dict):
    """检查 DPD 结果和绘图。

    Args:
        dpddata (dict): DPD 数据字典。
        lut (ndarray): DPD 表格。
        dpd (dict): DPD 参数字典。

    Returns:
        dpddata (dict): 重新赋值后的 DPD 数据字典。

    Author: 戴征坚、杨亮东
    """
    # 参数赋值和 DPD 过表、误差计算、多次迭代的拟合误差
    tx, fb, xdpd, z = dpddata["x"], dpddata["y"], dpddata["xdpd"], dpddata["z"]  # 变量重新赋值
    deep, odly, nn = dpd["deep"], dpd["odly"], len(tx)  # 变量重新赋值
    xdpdnew = dpd_lut(np.abs(tx), tx, lut, dpd)  # 前向过表
    ydpd = dpd_lut(np.abs(tx), fb, lut, dpd)  # 反馈过 DPD
    tx, xdpd, fb, z = tx[deep : nn + odly], xdpd[deep : nn + odly], fb[deep : nn + odly], z[deep : nn + odly]
    if dpd["adpt"] == "backward":  # 反向迭代
        err = ydpd - z
    else:  # 正向迭代
        err = xdpdnew - z
    if dpd["RFilt"]:  # R 矩阵滤波后观测结果
        err = signal.convolve(xdpdnew, dpd["fil_R"], "valid")
        dly = len(dpd["fil_R"]) // 2
        tx, xdpd, fb, z = tx[dly:-dly], xdpd[dly:-dly], fb[dly:-dly], z[dly:-dly]  # 信号抛点
        xdpdnew, ydpd = xdpdnew[dly:-dly], ydpd[dly:-dly]  # 信号抛点
    ya = tx + err  # 仿真输出
    # 参数重新赋值和绘图
    dpddata["x"], dpddata["y"], dpddata["xdpd"], dpddata["z"] = tx, fb, xdpd, z
    dpddata["xdpdnew"], dpddata["ydpd"] = xdpdnew, ydpd
    dpddata["err"], dpddata["yA"] = err, ya
    # DPD 仿真输出-频域（三条曲线叠加到同一张图）
    plot = "频域DPD性能"
    mlib.psd(tx, dpd["fs"], dpd["nfft"], plot=plot, legend="tx")
    mlib.psd(fb, dpd["fs"], dpd["nfft"], plot=plot, legend="fb")
    mlib.psd(err, dpd["fs"], dpd["nfft"], plot=plot, legend="DPD后误差")
    # DPD 仿真输出-时域
    _, ax2 = plt.subplots(tight_layout=True)
    ax2.plot(np.abs(tx), "-b.", label=" X")
    ax2.plot(np.abs(fb), "-r.", label=" Y")
    ax2.plot(np.abs(err), "-k.", label="矢量误差")
    ax2.set_title("时域DPD性能")
    ax2.set_ylabel("幅度")
    ax2.grid(True)
    ax2.legend()
    # AM-PM 画图
    p0, am0, pm0 = cal_ampm(tx, fb)  # 原始信号的 AM-AM 及 AM-PM 失真
    p1, am1, pm1 = cal_ampm(tx, ya)  # DPD 后的 AM-AM 及 AM-PM 失真
    _, ax3 = plt.subplots(tight_layout=True)
    ax3.plot(p0, am0, "b.", label="AM-AM失真")
    ax3.plot(p1, am1, "r.", label="DPD后AM-AM失真")
    ax3.set_title("AM-PM失真")
    ax3.set_ylabel("dB")
    ax3.grid(True)
    ax3.legend()
    _, ax4 = plt.subplots(tight_layout=True)
    ax4.plot(p0, pm0, "b.", label="AM-PM失真")
    ax4.plot(p1, pm1, "r.", label="DPD后AM-PM失真")
    ax4.set_title("AM-PM失真")
    ax4.set_ylabel("度")
    ax4.grid(True)
    ax4.legend()
    return dpddata


def check_lut(lut: NDArray[np.complex128], plot: str | None = None):
    """检查 Lut（可选画图）。

    Args:
        lut (NDArray[np.complex128]): DPD 表格 [lutlen, npdc, npw]。
        plot (str | None): 绘图名称，None 表示不画图。

    Returns:
        无（打印表格峰值与有效长度，可选画图）。

    Author: 杨亮东
    """
    print("--> DPD 表格校验...")
    lut_all = lut.flatten(order="F")
    max_v = np.max([np.max(np.abs(lut_all.real)), np.max(np.abs(lut_all.imag))])
    lutlen = lut.shape[0]  # 表格有效长度
    print(f"Lut 峰值为：{max_v:.4f}")
    print(f"Lut 有效长度为：{lutlen}")
    if plot is not None:
        n_seg = len(lut_all) // lutlen
        sep_x = np.tile(np.arange(0, len(lut_all) + 1, lutlen)[np.newaxis, :], (2, 1))
        sep_y = np.tile([[max_v], [-max_v]], (1, n_seg + 1))
        plt.figure(num=plot, tight_layout=True)
        plt.plot(lut_all.real, ".-", lw=2, label="LUT-real")
        plt.plot(lut_all.imag, ".-", lw=2, label="LUT-imag")
        plt.plot(sep_x, sep_y, "--")
        plt.grid(True)
        plt.legend()
