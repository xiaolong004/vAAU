"""
5G NR 物理层链路库：
  1. 下行从CW -> OFDM符号
  2. 上行从OFDM符号到bit
  3. 不包W/V矩阵生成、信道估计、阵列天线处理等
  4. 不考虑 PDCCH 等控制信道，仅含典型的 DMRS（前置、Type1、单/双符号）
  5. 典型场景处理，测试模式仅有满源场景/单时隙
  6. 数字调制解调：随机码字生成、QAM 调制/解调（BPSK/QPSK/16/64/256/1024QAM）
  作者：戴征坚
  修改说明（V1.0）：时间：2026/08/18
  修改内容：新建库
  约束说明：
  子函数说明：
    phy_para_pro：按 ofdm 字典派生补齐物理层变量（n_port 由调用方给出，不再处理阵列/rx_* 键）
    gen_bits：生成随机码字（0/1 比特流）
    qam_const：生成 QAM 星座图（Gray 映射，能量归一）
    qam_mod：码字（比特）-> QAM 复数符号
    qam_demod：QAM 复数符号 -> 码字（比特）
    plot_const：绘制 QAM 星座图
    nr_bit_num：计算单时隙可承载比特数
    gold_seq：生成 5G NR Gold 序列 c(n)（TS 38.211 5.2.1）
    nr_dmrs：生成 DMRS 参考信号序列（Gold 序列，QPSK）
    nr_port_map：调制符号到端口的映射（按列填充）
    nr_re_map：波束赋形符号 + DMRS 映射到资源网格
    nr_demod：单端口解调（DMRS OCC 解扩 -> 均衡 -> QAM 解调 -> EVM）
    nr_cp_search：搜索符号 0 的长 CP 估计时延（est_dly=False 时直接返回 0）
    nr_ofdm_demod：时域 OFDM -> 调制信号（时延 -> 去 CP -> FFT -> DMRS 解调）
    nr_plot_grid：绘制资源网格图
    nr_ofdm_mod：资源网格生成时域 OFDM 符号（IFFT + 加 CP）
    nr_rm_cp：去循环前缀，提取各 OFDM 符号主体
    nr_fft_sym：时域 OFDM 符号块 -> 频域资源网格（FFT）
    snr_cp：基于 CP 重复特性的时域 SNR 估计
"""

# region 导入库
from typing import Annotated

import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名
# endregion

# region 全局变量
# 各调制方式对应的每符号比特数
_MOD_BITS = {"bpsk": 1, "qpsk": 2, "16qam": 4, "64qam": 6, "256qam": 8, "1024qam": 10}
_MOD_CACHE = {}  # 星座图缓存，避免重复生成


# endregion
def _gray(n: int):
    """Gray 编码：n ^ (n >> 1)。

    Args:
        n (int): 自然二进制数。

    Returns:
        g (int): 对应的 Gray 码。

    Author: 戴征坚
    """
    return n ^ (n >> 1)


def phy_para_pro(ofdm: dict, n_port: int):
    """按 ofdm 字典内容派生并补齐物理层变量（n_port 由入参给出）。

    Args:
        ofdm (dict): 物理层参数字典，须含 freq、wb 等键。
        n_port (int): 端口数（流数），由调用方给出。

    Returns:
        ofdm (dict): 补齐 scs、N_symb_slot、N_sc_rb、N_re_rb、N_rb、N_re_symb、N_fft、fs、N_re、N_dmrs 等键。

    Note:
        频段 2500~8000 MHz 采用 scs=30 kHz；带宽仅支持 20/100 MHz；
        n_port 仅作为入参使用，不写入 ofdm 字典；不处理任何阵列/接收（rx_*）键。

    Author: 戴征坚
    """
    # 根据载频频点确定子载波间隔
    freq, wb = ofdm["freq"], ofdm["wb"]  # 信号载频（MHz）、带宽（MHz）
    if 2500 <= freq <= 8000:
        scs = 30
    else:
        raise ValueError("暂不支持该频段：{:g} MHz！当前仅支持 2500~8000 MHz".format(freq))
    # 固定变量设置
    ofdm["scs"] = scs  # 子载波间隔
    ofdm["N_symb_slot"] = 14  # 常规CP的OFDM符号数
    ofdm["N_sc_rb"] = 12  # 每RB的子载波数
    ofdm["N_re_rb"] = 12 * 14  # 每RB的RE数
    ofdm["N_dmrs"] = 2 if n_port > 4 else 1  # DMRS 符号个数（>4 双符号，<=4 单符号）
    ofdm["est_dly"] = ofdm.get("est_dly", False)  # CP 时延估计标志（True 使能；False 无时延）

    # 根据 scs 和带宽确定 RB 数（TS 38.104），仅支持 20/100MHz
    if wb == 20:
        ofdm["N_rb"] = 51  #  RB数
        ofdm["N_re_symb"] = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 每个符号的RE数
        ofdm["N_fft"] = 1024  # FFT点数/子载波数
        ofdm["fs"] = 30.72  # 基带采样率
        ofdm["N_re"] = ofdm["N_re_symb"] * ofdm["N_symb_slot"]  # 总RE数
    elif wb == 100:
        ofdm["N_rb"] = 273  #  RB数
        ofdm["N_re_symb"] = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 每个符号的RE数
        ofdm["N_fft"] = 4096  # FFT点数/子载波数
        ofdm["fs"] = 122.88  # 基带采样率
        ofdm["N_re"] = ofdm["N_re_symb"] * ofdm["N_symb_slot"]  # 总RE数
    else:
        raise ValueError("暂不支持该带宽!")
    
    return ofdm


def gen_bits(nbit: int, seed: int | None = None):
    """生成随机码字（0/1 比特流），作为 QAM 调制的输入。

    Args:
        nbit (int): 比特个数。
        seed (int | None): 随机种子，None 表示不固定种子。

    Returns:
        bits (Vector): 长度为 nbit 的 0/1 比特向量（int）。

    Author: 戴征坚
    """
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, nbit).astype(int)
    return bits


def qam_const(mod_type: str = "qpsk"):
    """生成指定调制方式的 QAM 星座图（Gray 映射，能量归一）。

    Args:
        mod_type (str): 调制方式，支持 'bpsk'、'qpsk'、'16qam'、'64qam'、'256qam'、'1024qam'。

    Returns:
        b (int): 每符号比特数。
        m (int): 星座点数（2^b）。
        const (Vector): 归一化后的星座点（复数，长度 m）。
        labels (ndarray): 每个星座点对应的比特标签（m × b，int）。

    Note:
        方型 QAM 采用 I/Q 两轴独立 Gray 编码：高 b/2 比特映射 I 轴，低 b/2 比特映射 Q 轴。

    Author: 戴征坚
    """
    mod_type = mod_type.lower()
    if mod_type in _MOD_CACHE:  # 命中缓存直接返回
        return _MOD_CACHE[mod_type]
    if mod_type not in _MOD_BITS:  # 参数校验
        raise ValueError("不支持的调制方式：{}，支持：{}".format(mod_type, list(_MOD_BITS.keys())))

    b = _MOD_BITS[mod_type]
    M = 2**b

    if b == 1:  # BPSK：仅实轴两个点，0 -> -1，1 -> +1
        const = np.array([-1 + 0j, 1 + 0j])
        labels = np.array([[0], [1]])
    else:  # 方型 QAM
        k = b // 2  # 每轴比特数
        L = 2**k  # 每轴电平数
        const = np.zeros(M, complex)
        labels = np.zeros((M, b), int)
        for m in range(M):
            i_val = (m >> k) & (L - 1)  # 高 k 比特 -> I 轴
            q_val = m & (L - 1)  # 低 k 比特 -> Q 轴
            g_i = _gray(i_val)  # I 轴 Gray 编码
            g_q = _gray(q_val)  # Q 轴 Gray 编码
            I = 2 * g_i - L + 1  # 电平 -L+1, -L+3, ..., L-1
            Q = 2 * g_q - L + 1
            const[m] = I + 1j * Q
            labels[m] = [(m >> (b - 1 - j)) & 1 for j in range(b)]

    const = const / np.sqrt(np.mean(np.abs(const) ** 2))  # 能量归一
    result = (b, M, const, labels)
    _MOD_CACHE[mod_type] = result
    return result


def qam_mod(bits: Vector, mod_type: str = "qpsk"):
    """QAM 调制：将 0/1 比特流映射为复数符号。

    Args:
        bits (Vector): 0/1 比特向量（长度不要求是 b 的整数倍，不足时末尾补 0）。
        mod_type (str): 调制方式。

    Returns:
        sym (Vector): QAM 复数符号，长度 = ceil(len(bits)/b)。

    Author: 戴征坚
    """
    b, _, const, _ = qam_const(mod_type)
    bits = np.asarray(bits).reshape(-1).astype(int)
    if np.any((bits != 0) & (bits != 1)):  # 参数校验
        raise ValueError("码字必须为 0/1 比特！")

    n = len(bits)
    pad = (-n) % b  # 末尾补 0 凑成整数个符号
    if pad:
        bits = np.concatenate([bits, np.zeros(pad, int)])
    bits_mat = bits.reshape(-1, b)
    idx = bits_mat.dot(2 ** np.arange(b - 1, -1, -1))  # 每行比特按 MSB 优先转成索引
    sym = const[idx]
    return sym


def qam_demod(sym: Vector, mod_type: str = "qpsk"):
    """QAM 解调：复数符号最近邻判决后映射回 0/1 比特流。

    Args:
        sym (Vector): QAM 复数符号向量。
        mod_type (str): 调制方式。

    Returns:
        bits (Vector): 解调后的 0/1 比特向量，长度 = len(sym)·b。

    Author: 戴征坚
    """
    b, _, const, _ = qam_const(mod_type)
    sym = np.asarray(sym).reshape(-1)
    idx = np.abs(sym[:, None] - const[None, :]).argmin(axis=1)  # 最近邻判决
    bits = ((idx[:, None] >> np.arange(b - 1, -1, -1)) & 1).reshape(-1)  # MSB 优先展开
    return bits


def plot_const(sym: Vector, mod_type: str = "qpsk", plot: str | None = None):
    """绘制 QAM 星座图。

    Args:
        sym (Vector): QAM 复数符号向量。
        mod_type (str): 调制方式。
        plot (str | None): 图标题，None 时按调制方式自动生成。

    Returns:
        fig (Figure): 图对象。
        ax (Axes): 坐标轴对象。

    Author: 戴征坚
    """
    if plot is None:
        plot = "{} 星座图".format(mod_type.upper())
    fig, ax = plt.subplots(tight_layout=True)
    ax.scatter(np.real(sym), np.imag(sym), s=4, marker=".", label=mod_type.upper())
    ax.set_title(plot)
    ax.set_xlabel("I")
    ax.set_ylabel("Q")
    ax.grid(True, ls="--", alpha=0.5)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvline(0, color="k", lw=0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.margins(0.1)
    ax.legend()
    return fig, ax


def nr_bit_num(ofdm: dict, n_port: int):
    """计算单时隙（满秩）可承载的总比特数。

    Args:
        ofdm (dict): 物理层参数字典，含 qam、N_rb、N_sc_rb、N_symb_slot。
        n_port (int): 端口数（流数）。

    Returns:
        n_bit (int): 可承载的总比特数（n_port × n_data_re × b）。
        n_data_re (int): 每端口数据 RE 数（已扣除 DMRS 开销）。

    Note:
        数据 RE 数 = N_sc × N_symb − DMRS 占用 RE；DMRS 开销按 CDM group 数计算。

    Author: 戴征坚
    """
    mod_type = ofdm["qam"]  # 调制方式
    num_sym = 1 if n_port <= 4 else 2  # 端口数决定 DMRS 符号数（≤4 单符号，>4 双符号）

    b, _, _, _ = qam_const(mod_type)  # 每符号比特数
    N_rb = ofdm["N_rb"]  # 资源块数
    N_sc = N_rb * ofdm["N_sc_rb"]  # 子载波数
    N_symb = ofdm["N_symb_slot"]  # OFDM 符号数

    n_group = 1 if n_port <= 2 else 2  # 端口数决定占用的 CDM group 数
    n_dmrs = 6 * N_rb * num_sym * n_group  # DMRS 占用 RE 数
    n_data_re = N_sc * N_symb - n_dmrs  # 每端口数据 RE 数
    n_bit = n_port * n_data_re * b  # 满秩：端口数
    return n_bit, n_data_re


def gold_seq(c_init: int, length: int):
    """生成 5G NR Gold 伪随机序列 c(n)（TS 38.211 5.2.1）。

    Args:
        c_init (int): 序列初始化值。
        length (int): 需要的序列长度。

    Returns:
        c (Vector): 长度为 length 的 0/1 比特向量。

    Author: 戴征坚
    """
    Nc = 1600  # 预跑 Nc=1600 个 bit 消除暂态
    n = length + Nc
    x1 = np.zeros(n + 31, dtype=np.int64)
    x2 = np.zeros(n + 31, dtype=np.int64)
    x1[0] = 1
    for i in range(31):  # x2 由 c_init 初始化
        x2[i] = (c_init >> i) & 1
    for i in range(n):  # 迭代生成两个 m 序列
        x1[i + 31] = (x1[i + 3] + x1[i]) % 2
        x2[i + 31] = (x2[i + 3] + x2[i + 2] + x2[i + 1] + x2[i]) % 2
    c = (x1[Nc : Nc + length] + x2[Nc : Nc + length]) % 2
    return c


def nr_dmrs(ofdm: dict, n_id: int = 0, l_dmrs: int = 2, port: int = 0, num_sym: int = 1):
    """生成 PDSCH DMRS 参考信号序列（TS 38.211 7.4.1.1.1 / 7.4.1.1.2）。

    Args:
        ofdm (dict): 物理层参数字典，含 N_rb、N_symb_slot、N_sc_rb。
        n_id (int): 加扰 ID（0~65535）。
        l_dmrs (int): 第一个 DMRS 所在 OFDM 符号索引（典型 2）。
        port (int): 天线端口号 0~7（对应 TS 端口 1000~1007）。
        num_sym (int): DMRS 符号数，1 单符号；2 双符号。

    Returns:
        dmrs (ndarray): 带 OCC 的 DMRS 复数符号（能量归一）；单符号为 [6·N_rb]，双符号为 [2, 6·N_rb]。
        k (Vector): DMRS 子载波索引（双符号共用一组）。

    Note:
        Type1 支持单/双符号，含 FD-OCC 与 TD-OCC 码分，每端口每 RB 6 个 DMRS RE。

    Author: 戴征坚
    """
    # 端口校验
    if num_sym == 1:
        if not (0 <= port <= 3):
            raise ValueError("Type1 单符号 DMRS 端口 port 取值 0~3（对应 TS 1000~1003）！")
    elif num_sym == 2:
        if not (0 <= port <= 7):
            raise ValueError("Type1 双符号 DMRS 端口 port 取值 0~7（对应 TS 1000~1007）！")
    else:
        raise ValueError("num_sym 仅支持 1（单符号）或 2（双符号）！")

    n_re = 6 * ofdm["N_rb"]  # Type1 每端口每符号的 RE 数
    c_init = (2**17 * (l_dmrs + 1) * (2 * n_id + 1) + 2 * n_id) % (2**31)  # 根据n_id和符号位置得到初值
    c = gold_seq(c_init, 2 * n_re)  # 生成基础bit序列
    r = (1 - 2 * c[0::2]) / np.sqrt(2) + 1j * (1 - 2 * c[1::2]) / np.sqrt(2)  # 相邻两个bit的QPSK调试

    # Type1 OCC 码分参数
    delta = (port // 2) % 2  # CDM group：0 -> 偶子载波，1 -> 奇子载波
    wf = np.array([1, 1]) if port % 2 == 0 else np.array([1, -1])  # 频域 OCC w_f(k')
    wt = np.array([1, 1]) if port < 4 else np.array([1, -1])  # 时域 OCC w_t(l')

    occ = np.tile(wf, 3 * ofdm["N_rb"])  # r 按 m=2n+k' 顺序排列，逐 k' 位置施加 w_f(k')
    dmrs_fd = r * occ  # 频域码分后的符号

    # 子载波索引：k = 4n + 2k' + Δ（双符号时两个符号共用）
    k_per_rb = np.arange(delta, ofdm["N_sc_rb"], 2)  # 每 RB 6 个 RE
    k = (np.arange(ofdm["N_rb"])[:, None] * ofdm["N_sc_rb"] + k_per_rb[None, :]).reshape(-1)

    if num_sym == 1:  # 单符号：仅 FD-OCC
        dmrs = dmrs_fd
    else:  # 双符号：FD-OCC + TD-OCC
        dmrs = np.zeros((2, n_re), complex)
        dmrs[0] = dmrs_fd * wt[0]
        dmrs[1] = dmrs_fd * wt[1]
    return dmrs, k


def nr_port_map(sym: Vector, n_port: int = 1):
    """调制符号到端口的映射（TS 38.211 7.3.1.3，按列填充）。

    Args:
        sym (Vector): 调制符号向量。
        n_port (int): 端口数，默认 1。

    Returns:
        sig_port (ndarray): 端口映射矩阵 [n_port, n_col]，每行一个端口。

    Author: 戴征坚
    """
    sym = np.asarray(sym).reshape(-1)
    n = len(sym)
    n_col = int(np.ceil(n / n_port))
    pad = n_col * n_port - n
    if pad:  # 末尾补 0 凑成整数列
        sym = np.concatenate([sym, np.zeros(pad, complex)])
    sig_port = sym.reshape(n_port, n_col, order="F")  # Fortran 序：列优先
    return sig_port


def nr_re_map(ofdm: dict, sig_port: ndarray, n_id: int = 0, l_dmrs: int = 2, port: int = 0):
    """将端口符号与 DMRS 映射到资源网格（RE 映射）。

    Args:
        ofdm (dict): 物理层参数字典，含 N_rb、N_sc_rb、N_symb_slot、N_dmrs。
        sig_port (ndarray): 端口映射后的符号 [n_port, n_col]（单端口可为向量）。
        n_id (int): DMRS 加扰 ID。
        l_dmrs (int): 第一个 DMRS 所在 OFDM 符号索引（典型 2）。
        port (int): 起始 DMRS 端口号 0~7，多端口依次占用 port, port+1, ...

    Returns:
        grid (ndarray): 资源网格 [n_port, N_sc, N_symb]。
        dmrs_k (Vector): 所有端口 DMRS 占用子载波索引的并集（去重、升序）。

    Note:
        不考虑 PDCCH；RE 映射频率优先，数据 RE 为 DMRS 并集之外的 RE。

    Author: 戴征坚
    """
    num_sym = ofdm["N_dmrs"]  # DMRS 符号个数（取自 ofdm 字典）
    sig_port = np.asarray(sig_port)
    if sig_port.ndim == 1:  # 单端口输入提升为 2 维
        sig_port = sig_port[None, :]
    n_port, n_col = sig_port.shape

    N_sc = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 子载波数
    N_symb = ofdm["N_symb_slot"]  # OFDM 符号数

    # 各端口的 DMRS（含 OCC 码分），并求 DMRS 占用 RE 的并集
    dmrs_list = []
    dmrs_k_list = []
    for p in range(n_port):
        dmrs_p, k_p = nr_dmrs(ofdm, n_id, l_dmrs, port + p, num_sym=num_sym)  # 每端口独立正交 DMRS
        dmrs_list.append(dmrs_p)
        dmrs_k_list.append(k_p)
    is_dmrs = np.zeros((N_sc, N_symb), bool)  # DMRS 占用掩码
    for k_p in dmrs_k_list:
        is_dmrs[k_p, l_dmrs] = True
        if num_sym == 2:
            is_dmrs[k_p, l_dmrs + 1] = True
    dmrs_k = np.sort(np.unique(np.concatenate(dmrs_k_list)))  # 去重并排序
    n_dmrs = len(dmrs_k) * num_sym  # DMRS 总 RE 数

    n_data_re = N_sc * N_symb - n_dmrs  # 数据 RE 数
    if n_col > n_data_re:
        raise ValueError('每端口符号数 {:d} 超过每端口数据 RE 数 {:d}，请减少符号数或增大 ofdm["N_rb"]！'.format(n_col, n_data_re))

    grid = np.zeros((n_port, N_sc, N_symb), complex)
    for p in range(n_port):
        if num_sym == 1:  # 填本端口 DMRS（含 OCC）
            grid[p, dmrs_k_list[p], l_dmrs] = dmrs_list[p]
        else:  # 双符号：分别映射到 l_dmrs 与 l_dmrs+1
            grid[p, dmrs_k_list[p], l_dmrs] = dmrs_list[p][0]
            grid[p, dmrs_k_list[p], l_dmrs + 1] = dmrs_list[p][1]
        idx = 0
        for l in range(N_symb):  # 频率优先填充数据
            for k in range(N_sc):
                if is_dmrs[k, l]:
                    continue
                if idx < n_col:
                    grid[p, k, l] = sig_port[p, idx]
                idx += 1
    return grid, dmrs_k


def nr_demod(grid: ndarray, ofdm: dict, n_port: int, port: int = 0, n_id: int = 0, l_dmrs: int = 2,
             plot: str | None = None, grid_tx: ndarray | None = None):
    """接收端单端口解调：DMRS 信道估计 -> 均衡 -> QAM 解调 -> EVM。

    Args:
        grid (ndarray): 单端口资源网格 [N_sc, N_symb]，或多端口网格 [n_port, N_sc, N_symb]（取 grid[port]）。
        ofdm (dict): 物理层参数字典，含 N_dmrs、qam 等。
        n_port (int): 总端口数（用于构造所有端口 DMRS 的并集掩码）。
        port (int): 要解调的 DMRS 端口号（0~7）。
        n_id (int): DMRS 加扰 ID（与发射端一致）。
        l_dmrs (int): DMRS 所在 OFDM 符号索引（典型 2）。
        plot (str | None): 星座图标题，None 不画图。
        grid_tx (ndarray | None): 发端端口网格 [N_sc, N_symb] 或 [n_port, N_sc, N_symb]；给出时以发端
            真值符号（先做单复增益 LS 对齐）计算 EVM，否则退回最近星座点（判决反馈）计算。

    Returns:
        sym_rx (Vector): 均衡后的 QAM 数据符号。
        evm (float): 均方根 EVM（%）。
        bits_rx (Vector): 解调后的 0/1 比特流。
        H (Vector): 频域信道估计（长度 N_sc，已线性内插）。

    Note:
        DMRS 信道估计采用协议 OCC 解扩：双符号先按 TD-OCC 解扩，再相邻子载波 FD-OCC 合并
        （Type1，端口 0~3 单符号、4~7 双符号）；频域线性内插后对数据 RE 迫零均衡；
        给出 grid_tx 时 EVM = sqrt(mean|sym_rx − g·sym_tx|² / mean|g·sym_tx|²) × 100%
        （g 为单复增益 LS 对齐），否则用最近星座点 sym_ideal 计算。

    Author: 戴征坚
    """
    grid = np.asarray(grid)
    if grid.ndim == 3:  # 多端口网格按 port 取对应端口（port 从 0 编号）
        grid = grid[port]
    if grid.ndim != 2:
        raise ValueError("grid 必须为二维 [N_sc, N_symb] 或三维 [n_port, N_sc, N_symb]！")

    num_sym = ofdm["N_dmrs"]  # DMRS 符号数（取自 ofdm）
    N_sc = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 子载波数
    N_symb = ofdm["N_symb_slot"]  # OFDM 符号数

    # 1. 生成本地 DMRS 序列与该 port 的 DMRS 子载波索引
    dmrs_local, k_dmrs = nr_dmrs(ofdm, n_id, l_dmrs, port, num_sym)

    # 2. DMRS 信道估计（协议 OCC 解扩：双符号先 TD-OCC 解扩，再相邻子载波 FD-OCC 合并）
    wt = np.array([1, 1]) if port < 4 else np.array([1, -1])  # TD-OCC（与 nr_dmrs 一致）
    if num_sym == 1:  # 单符号：无 TD-OCC
        y_td = grid[k_dmrs, l_dmrs]  # 接收 DMRS
        ref = dmrs_local
    else:  # 双符号：TD-OCC 解扩（wt[0] 恒为 1，ref 取符号 0 的本地 DMRS）
        y_td = (grid[k_dmrs, l_dmrs] * wt[0] + grid[k_dmrs, l_dmrs + 1] * wt[1]) / 2
        ref = dmrs_local[0]
    n_re = len(k_dmrs)  # DMRS RE 数
    h_dmrs = np.empty(n_re, complex)
    h_dmrs[0::2] = (y_td[0::2] * np.conj(ref[0::2]) + y_td[1::2] * np.conj(ref[1::2])) / 2  # FD-OCC 合并
    h_dmrs[1::2] = h_dmrs[0::2]  # 相邻子载波共用同一信道估计

    # 3. 频域线性内插到全部子载波（分段：正频/负频各自独立，不跨 DC 保护带）
    half = N_sc // 2  # 半子载波数（DC 分界）
    H = np.zeros(N_sc, complex)
    k_pos, h_pos = k_dmrs[k_dmrs < half], h_dmrs[k_dmrs < half]  # 正频段 DMRS
    H[:half] = np.interp(np.arange(half), k_pos, h_pos.real) + 1j * np.interp(np.arange(half), k_pos, h_pos.imag)
    k_neg, h_neg = k_dmrs[k_dmrs >= half], h_dmrs[k_dmrs >= half]  # 负频段 DMRS
    idx_neg = np.arange(half, N_sc)
    H[half:] = np.interp(idx_neg, k_neg, h_neg.real) + 1j * np.interp(idx_neg, k_neg, h_neg.imag)

    # 4. 数据 RE 掩码（所有端口 DMRS 并集之外的 RE，与发射端一致）
    is_dmrs = np.zeros((N_sc, N_symb), bool)
    for p in range(n_port):  # 遍历所有端口，端口从 0 编号
        _, k_p = nr_dmrs(ofdm, n_id, l_dmrs, p, num_sym)
        is_dmrs[k_p, l_dmrs] = True
        if num_sym == 2:
            is_dmrs[k_p, l_dmrs + 1] = True

    # 5. 提取数据符号并做迫零均衡（频率优先，与发射端 nr_re_map 填充顺序一致）
    gt = None if grid_tx is None else (
        np.asarray(grid_tx)[port] if np.asarray(grid_tx).ndim == 3 else np.asarray(grid_tx))  # 发端真值端口网格
    sym_rx, sym_tx = [], []
    for l in range(N_symb):
        for k in range(N_sc):
            if is_dmrs[k, l]:
                continue
            sym_rx.append(grid[k, l] / H[k])  # 均衡
            if gt is not None:
                sym_tx.append(gt[k, l])  # 发端真值符号（同 RE 顺序）
    sym_rx = np.array(sym_rx)

    # 6. EVM：有发端真值时按真值参考（先做单复增益 LS 对齐），否则退回最近星座点判决
    if gt is not None:
        sym_tx = np.array(sym_tx)
        g = np.vdot(sym_tx, sym_rx) / np.vdot(sym_tx, sym_tx)  # 单复增益对齐
        evm = np.sqrt(np.mean(np.abs(sym_rx - g * sym_tx) ** 2) / np.mean(np.abs(g * sym_tx) ** 2)) * 100
    else:
        _, _, const, _ = qam_const(ofdm["qam"])
        idx = np.abs(sym_rx[:, None] - const[None, :]).argmin(axis=1)
        sym_ideal = const[idx]  # 判决星座点
        evm = np.sqrt(np.mean(np.abs(sym_rx - sym_ideal) ** 2) / np.mean(np.abs(sym_ideal) ** 2)) * 100

    # 7. QAM 解调得到 bit 流
    bits_rx = qam_demod(sym_rx, ofdm["qam"])

    if plot is not None:  # 可选绘制均衡后星座图
        plot_const(sym_rx, ofdm["qam"], plot)

    return sym_rx, evm, bits_rx, H


def nr_cp_search(s: Vector, ofdm: dict):
    """利用符号 0 的长 CP 自相关估计时延。

    Args:
        s (Vector): 时域接收 OFDM 信号（单通道，或多通道取第一通道）。
        ofdm (dict): 物理层参数字典，含 N_fft、scs 及 est_dly 时延估计标志。

    Returns:
        tau (int): 符号 0 的 CP 起点采样偏移。

    Note:
        仅搜索长 CP 长度范围，采用能量归一化互相关，argmax 即 CP 起点偏移；
        ofdm 的 est_dly 为 False（无时延估计）时直接返回 0，不做时延搜索。

    Author: 戴征坚
    """
    if not ofdm.get("est_dly", False):  # 无时延估计标志：直接返回 0
        return 0
    s = np.asarray(s)
    s0 = s[0] if s.ndim == 2 else s  # 多通道取第一通道（各通道时延一致）
    N_fft = ofdm["N_fft"]
    mu = int(round(np.log2(ofdm["scs"] / 15)))  # scs=30 -> mu=1
    cp_long = (144 + 16 * 2**mu) * N_fft // 2048  # 符号 0 长 CP 长度

    search = cp_long  # 搜索范围仅限 CP 长度（只对 CP 部分做相关，不扫全符号）
    n_need = N_fft + 2 * cp_long  # 所需数据：首符号(长CP+主体) + 下一符号的 CP 余量
    s_sym0 = s0[: min(n_need, len(s0))]  # 只取首符号区域，不取全时隙

    corr = np.zeros(search + 1)
    for d in range(search + 1):
        x = s_sym0[d : d + cp_long]  # 滑窗取 CP 部分
        y = s_sym0[d + N_fft : d + N_fft + cp_long]  # 对应主体末尾部分
        num = np.abs(np.sum(x * np.conj(y)))  # 相关分子
        den = np.sqrt(np.sum(np.abs(x) ** 2) * np.sum(np.abs(y) ** 2))  # 能量归一化分母
        corr[d] = num / den if den > 0 else 0.0  # 归一化互相关系数（防除零）
    tau = int(np.argmax(corr))  # CP 起点采样偏移
    return tau


def nr_ofdm_demod(s: Vector, ofdm: dict, n_port: int, port: int = 0, n_id: int = 0, l_dmrs: int = 2,
                   plot: str | None = None, grid_tx: ndarray | None = None):
    """接收端完整解调：时域 OFDM -> 频域网格 -> DMRS 解调得到调制信号。

    Args:
        s (Vector): 时域接收 OFDM 信号（单通道或多通道）。
        ofdm (dict): 物理层参数字典，含 N_fft、N_rb、N_sc_rb、N_symb_slot、scs、N_dmrs 等。
        n_port (int): 总端口数（传给 nr_demod 构造 DMRS 并集掩码）。
        port (int): 要解调的 DMRS 端口号（0~7）。
        n_id (int): DMRS 加扰 ID（与发射端一致）。
        l_dmrs (int): DMRS 所在 OFDM 符号索引（典型 2）。
        plot (str | None): 星座图标题，None 不画图。
        grid_tx (ndarray | None): 发端端口网格；给出时以真值符号计算 EVM，见 nr_demod。

    Returns:
        sym_rx (Vector): 均衡后的 QAM 数据符号。
        evm (float): 均方根 EVM（%）。
        bits_rx (Vector): 解调后的 0/1 比特流。
        grid (ndarray): FFT 还原的频域资源网格。
        tau (int): 估计的时延（CP 起点采样偏移）。

    Note:
        处理流程：CP 时延估计 -> 去 CP -> FFT -> nr_demod；FFT 归一化与发射端 IFFT 对应。

    Author: 戴征坚
    """
    s = np.asarray(s)
    if s.ndim == 1:  # 单通道提升为 2 维
        s = s[None, :]
    n_ch, N_total = s.shape

    N_fft = ofdm["N_fft"]
    N_sc = ofdm["N_rb"] * ofdm["N_sc_rb"]  # 子载波数
    N_symb = ofdm["N_symb_slot"]  # OFDM 符号数
    half = N_sc // 2  # 半子载波数

    mu = int(round(np.log2(ofdm["scs"] / 15)))  # scs=30 -> mu=1
    cp_short = 144 * N_fft // 2048  # 短 CP
    cp_long = (144 + 16 * 2**mu) * N_fft // 2048  # 长 CP

    # 1. 时延估计：仅搜索符号 0 的长 CP（复用 nr_cp_search）
    tau = nr_cp_search(s, ofdm)  # CP 起点采样偏移

    # 2. 去 CP + 3. FFT -> 频域网格
    grid = np.zeros((n_ch, N_sc, N_symb), complex)
    pos = tau  # 符号 0 的 CP 起点
    for l in range(N_symb):
        cp = cp_long if l % (7 * 2**mu) == 0 else cp_short  # 本符号 l 的 CP 长度
        pos += cp  # 跳过本符号 CP，pos 指向主体起点
        seg = s[:, pos : pos + N_fft]  # 去 CP 后的符号主体 (n_ch, N_fft)
        X = np.fft.fft(seg, n=N_fft, axis=1) / np.sqrt(N_sc)  # FFT（乘 1/sqrt(N_sc) 对应发射端归一化）
        grid[:, :half, l] = X[:, :half]  # 低频子载波
        grid[:, half:, l] = X[:, N_fft - half :]  # 高频子载波（负频镜像还原）
        pos += N_fft  # 跳过本符号主体，pos 指向下一符号 CP 起点

    grid = grid[0] if n_ch == 1 else grid  # 单通道降维为 [N_sc, N_symb]

    # 4. 根据 DMRS 解调得到调制信号
    sym_rx, evm, bits_rx, H = nr_demod(grid, ofdm, n_port, port, n_id, l_dmrs, plot, grid_tx)

    return sym_rx, evm, bits_rx, grid, tau


def nr_plot_grid(grid: ndarray, l_dmrs: int = 2, plot: str | None = None):
    """绘制资源网格图（按幅值）。

    Args:
        grid (ndarray): 二维资源网格 [N_sc, N_symb]。
        l_dmrs (int): DMRS 所在符号索引，用于标注。
        plot (str | None): 图标题，None 时自动生成。

    Returns:
        fig (Figure): 图对象。
        ax (Axes): 坐标轴对象。

    Author: 戴征坚
    """
    grid = np.asarray(grid)
    if grid.ndim != 2:
        raise ValueError("请传入二维网格 grid[0]，当前维度为 {:d}".format(grid.ndim))
    if plot is None:
        plot = "资源网格 (RE 映射)"
    fig, ax = plt.subplots(tight_layout=True)
    im = ax.imshow(np.abs(grid).T, aspect="auto", origin="lower", cmap="viridis")
    ax.axhline(l_dmrs, color="r", lw=1, ls="--", label="DMRS 符号 l={:d}".format(l_dmrs))
    ax.set_title(plot)
    ax.set_xlabel("子载波索引 k")
    ax.set_ylabel("OFDM 符号索引 l")
    fig.colorbar(im, ax=ax, label="幅值")
    ax.legend()
    return fig, ax


def nr_ofdm_mod(grid: ndarray, ofdm: dict):
    """将资源网格生成时域 OFDM 符号（IFFT + 加 CP）。

    Args:
        grid (ndarray): 资源网格 [n_port, N_sc, N_symb] 或单端口 [N_sc, N_symb]。
        ofdm (dict): 物理层参数字典，含 N_fft、N_rb、N_sc_rb、N_symb_slot、scs。

    Returns:
        s (ndarray): 时域 OFDM 信号 [n_port, N_total]。

    Note:
        子载波按低频/高频镜像映射，DC 与保护带置 0；时域 s = sqrt(N_sc)·ifft(X)（功率守恒）；
        长 CP 位于每半帧首符号（μ=1 时 l=7·2^μ）。

    Author: 戴征坚
    """
    grid = np.asarray(grid)
    if grid.ndim == 2:  # 单端口提升为 3 维
        grid = grid[None, :, :]
    n_port, N_sc, N_symb = grid.shape
    N_fft = ofdm["N_fft"]

    half = N_sc // 2  # 半子载波数
    X = np.zeros((n_port, N_fft, N_symb), complex)
    X[:, :half, :] = grid[:, :half, :]  # 低频子载波
    X[:, N_fft - half :, :] = grid[:, half:, :]  # 高频子载波（负频镜像）

    t = np.sqrt(N_sc) * np.fft.ifft(X, n=N_fft, axis=1)  # 时域符号（时域 RMS = 频域非零子载波 RMS，功率守恒）

    mu = int(round(np.log2(ofdm["scs"] / 15)))  # scs=30 -> μ=1
    cp_short = 144 * N_fft // 2048  # 正常 CP 短前缀采样数
    cp_long = (144 + 16 * 2**mu) * N_fft // 2048  # 正常 CP 长前缀采样数

    s_list = []
    for l in range(N_symb):  # 每个符号加 CP
        cp = cp_long if l % (7 * 2**mu) == 0 else cp_short
        s_list.append(t[:, N_fft - cp :, l])  # CP 前缀（取符号末尾）
        s_list.append(t[:, :, l])  # 符号主体
    s = np.concatenate(s_list, axis=1)
    return s


def nr_rm_cp(s: Vector, ofdm: dict, tau: int):
    """去循环前缀（CP），提取各 OFDM 符号主体。

    Args:
        s (Vector): 单通道基带时域 OFDM 信号。
        ofdm (dict): 物理层参数字典，含 N_fft、scs、N_symb_slot。
        tau (int): 符号 0 的 CP 起点采样偏移。

    Returns:
        sym_td (ndarray): 去 CP 后的符号块 [N_symb, N_fft]，每行一个符号主体。

    Note:
        符号 0 用长 CP，其余用短 CP；末尾不足 N_fft 时补零。

    Author: 戴征坚
    """
    s = np.asarray(s)
    N_fft = ofdm["N_fft"]
    N_symb = ofdm["N_symb_slot"]
    mu = int(round(np.log2(ofdm["scs"] / 15)))  # scs=30 -> mu=1
    cp_short = 144 * N_fft // 2048  # 短 CP
    cp_long = (144 + 16 * 2**mu) * N_fft // 2048  # 长 CP

    sym_td = np.zeros((N_symb, N_fft), complex)
    pos = tau  # 符号 0 的 CP 起点
    for l in range(N_symb):
        cp = cp_long if l % (7 * 2**mu) == 0 else cp_short  # 本符号 CP 长度
        pos += cp  # 跳过 CP，指向主体起点
        seg = s[pos : pos + N_fft]  # 去 CP 后的符号主体
        if len(seg) < N_fft:  # 尾部不足补零（延迟导致截断）
            seg = np.concatenate([seg, np.zeros(N_fft - len(seg), complex)])
        sym_td[l] = seg
        pos += N_fft  # 指向下一符号 CP 起点
    return sym_td


def nr_fft_sym(sym_td: ndarray, ofdm: dict):
    """时域 OFDM 符号块 -> 频域资源网格（FFT）。

    Args:
        sym_td (ndarray): 去 CP 后的时域符号块 [N_symb, N_fft]。
        ofdm (dict): 物理层参数字典，含 N_fft、N_rb、N_sc_rb、N_symb_slot。

    Returns:
        grid (ndarray): 频域资源网格 [N_sc, N_symb]。

    Note:
        FFT 乘 1/sqrt(N_sc) 归一化，与发射端 IFFT 对应；低频/高频镜像还原。

    Author: 戴征坚
    """
    N_fft = ofdm["N_fft"]
    N_sc = ofdm["N_rb"] * ofdm["N_sc_rb"]
    half = N_sc // 2

    X = np.fft.fft(sym_td, n=N_fft, axis=1) / np.sqrt(N_sc)  # FFT（[N_symb, N_fft]）
    grid = np.zeros((N_sc, ofdm["N_symb_slot"]), complex)
    grid[:half, :] = X[:, :half].T  # 低频子载波
    grid[half:, :] = X[:, N_fft - half :].T  # 高频子载波（负频镜像还原）
    return grid


def snr_cp(s: Vector, ofdm: dict, tau: int = 0):
    """基于 CP 重复特性的时域 SNR 估计。

    Args:
        s (Vector): 接收端基带时域信号。
        ofdm (dict): 物理层参数字典。
        tau (int): 符号 0 的 CP 起点采样偏移。

    Returns:
        snr (float): 时域 SNR (dB)。

    Note:
        噪声功率 Pn = mean(|y1−y2|²)/2，总功率 Pt = (mean|y1|²+mean|y2|²)/2，
        信号功率 Ps = Pt − Pn，SNR = 10·log10(Ps/Pn)。

    Author: 戴征坚
    """
    s = np.asarray(s)
    N_fft = ofdm["N_fft"]
    N_symb = ofdm["N_symb_slot"]
    mu = int(round(np.log2(ofdm["scs"] / 15)))  # scs=30 -> mu=1
    cp_short = 144 * N_fft // 2048  # 短 CP
    cp_long = (144 + 16 * 2**mu) * N_fft // 2048  # 长 CP

    pos = tau  # 从符号 0 的 CP 起点开始
    y1_list, y2_list = [], []
    for l in range(N_symb):
        cp = cp_long if l % (7 * 2**mu) == 0 else cp_short  # 本符号 CP 长度
        end = pos + cp + N_fft + cp
        if end > len(s):  # 越界保护
            break
        y1_list.append(s[pos : pos + cp])  # CP 段
        y2_list.append(s[pos + N_fft : pos + N_fft + cp])  # 主体末尾段（CP 的复制源）
        pos += cp + N_fft  # 移到下一符号 CP 起点

    y1 = np.concatenate(y1_list)
    y2 = np.concatenate(y2_list)
    p_noise = np.mean(np.abs(y1 - y2) ** 2) / 2  # 噪声功率
    p_total = (np.mean(np.abs(y1) ** 2) + np.mean(np.abs(y2) ** 2)) / 2  # 总功率
    p_sig = p_total - p_noise  # 信号功率
    return 10 * np.log10(p_sig / p_noise)
