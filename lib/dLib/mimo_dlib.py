"""
阵列天线与波束赋形（Beamforming）仿真库：
  1. 阵列天线配置（行/列数、子阵、极化、阵元间距等）
  2. 阵因子（Array Factor）计算（含纵向分离型子阵）
  3. 波束方向图绘制（2D / 极坐标 / 3D）
作者：戴征坚
修改说明（V1.0）：时间：2026/07/10
修改内容：开发完成第一个版本
约束说明：
  仿真中忽略了极化维度（仅正负 45 度极化，波束赋形暂不区分分离型阵元）
子函数说明：
  mimo_para_pro：按 mimo 字典补齐 UE 接收参数默认值（ue_theta/ue_phi/ue_tau/ue_gain/ue_phase/ue_noi）
  ant_config：创建阵列天线配置字典
  ant_af：计算远场空间下的阵因子（Array Factor）
  ant_bf_w：根据空间方位设计 UPA 波束赋形矩阵 W（ZF/MRT）
  bf_apply：根据波束赋形权重将端口信号映射到各天线
  ant_beam_pattern：绘制阵列波束方向图（2D/极坐标/3D）
  ulc_rx_beam：绘制无赋形的原始阵列波束图（2D theta-phi 热图 + 3D x/y 方向余弦曲面）
  ant_sig_pow：给定各阵元输入信号，计算空间各方位的实际辐射特性
  ota_ue：OTA 空口接收（多方位空间合成 + 时延/增益/相位损伤）
"""

# region 导入库
import numpy as np
import matplotlib.pyplot as plt
from numpy import ndarray

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
# endregion


def _diric(x: float | ndarray, n: int):
    """均匀线阵 Dirichlet 核：sin(n·x/2) / sin(x/2)。

    Args:
        x (float | ndarray): 相位差（弧度），标量或数组。
        n (int): 阵元数。

    Returns:
        af (float | ndarray): Dirichlet 核结果，零点处取 n。

    Author: 戴征坚
    """
    x = np.asarray(x, dtype=float)
    den = np.sin(x / 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        af = np.sin(n * x / 2) / den
    af = np.where(np.isclose(den, 0), float(n), af)  # 零点处取 n
    return af.item() if af.ndim == 0 else af


def _steer(config: dict, theta: float | ndarray, phi: float | ndarray):
    """UPA 在 (theta, phi) 方向的通道层面导向矢量。

    Args:
        config (dict): 阵列配置字典。
        theta (float | ndarray): 俯仰角（弧度），标量或向量 (M,)。
        phi (float | ndarray): 方位角（弧度），标量或与 theta 等长。

    Returns:
        a (ndarray): 标量输入为 (n_row*n_col,)；向量输入为 (M, n_row*n_col)。

    Note:
        第 i*n_col+j 个元素对应第 i 行第 j 列通道，子阵内相位已合成。

    Author: 戴征坚
    """
    theta = np.asarray(theta, dtype=float)
    phi = np.asarray(phi, dtype=float)
    scalar = theta.ndim == 0  # 标量输入标记
    theta = np.atleast_1d(theta)  # (M,)
    phi = np.atleast_1d(phi)  # (M,)
    sin_th = np.sin(theta)[:, None, None, None]  # (M, 1, 1, 1)
    cos_ph = np.cos(phi)[:, None, None, None]    # (M, 1, 1, 1)
    sin_ph = np.sin(phi)[:, None, None, None]    # (M, 1, 1, 1)
    i = np.arange(config["n_row"])[None, :, None, None]      # 通道行索引 (1, n_row, 1, 1)
    j = np.arange(config["n_col"])[None, None, :, None]      # 列索引 (1, 1, n_col, 1)
    m = np.arange(config["n_sub_row"])[None, None, None, :]  # 子阵内索引 (1, 1, 1, n_sub_row)
    # 阵列几何中心（相位参考点），与 ant_af 无信号分支 _diric 的中心参考保持一致
    jc = (config["n_col"] - 1) / 2  # 列中心（沿 x）
    ic = (config["n_row"] * config["n_sub_row"] - 1) / 2  # 行中心（沿 y，含子阵）
    # 子阵 m 相对阵列中心：x=(j-jc)*dx，y=((i*n_sub_row+m)-ic)*dy
    dd = ((j - jc) * config["dx"] * cos_ph
          + ((i * config["n_sub_row"] + m) - ic) * config["dy"] * sin_ph) * sin_th  # (M, n_row, n_col, n_sub_row)
    a = np.exp(1j * config["k"] * dd).sum(axis=-1).reshape(len(theta), -1)  # 子阵内相位合成后展平 (M, n_row*n_col)
    return a[0] if scalar else a


def _vec_param(p: float | ndarray, m: int, name: str):
    """校验参数为长度 m 的向量。

    Args:
        p (float | ndarray): 待校验参数。
        m (int): 期望长度。
        name (str): 参数名（用于报错信息）。

    Returns:
        p (ndarray): 长度为 m 的浮点向量。

    Author: 戴征坚
    """
    p = np.asarray(p, dtype=float)
    if p.shape != (m,):
        raise ValueError("{:s} 必须为长度 {:d} 的向量（= 接收方位数），当前长度 {:d}！".format(name, m, p.size))
    return p


def mimo_para_pro(mimo: dict):
    """按 mimo 字典补齐 UE 接收参数默认值。

    Args:
        mimo (dict): MIMO 参数字典，须含 theta、phi 等键；ue_* 可省略。

    Returns:
        mimo (dict): 补齐 ue_theta、ue_phi、ue_tau、ue_gain、ue_phase、ue_noi 后的字典。

    Note:
        ue_theta/ue_phi 缺省时分别等于 theta/phi；
        ue_tau/ue_gain/ue_phase 缺省时按 ue_theta 长度补全 0；
        ue_noi 缺省时按 ue_theta 长度补 60 dB。

    Author: 戴征坚
    """
    mimo.setdefault("ue_theta", list(mimo["theta"]))  # 缺省时 = theta
    mimo.setdefault("ue_phi", list(mimo["phi"]))  # 缺省时 = phi
    n_ue = len(mimo["ue_theta"])  # UE 接收方位数
    mimo.setdefault("ue_tau", [0] * n_ue)  # 缺省时 = 全 0
    mimo.setdefault("ue_gain", [0] * n_ue)  # 缺省时 = 全 0
    mimo.setdefault("ue_phase", [0] * n_ue)  # 缺省时 = 全 0
    mimo.setdefault("ue_noi", [60] * n_ue)  # 缺省时 = 全 60 dB
    return mimo


def ant_config(n_row: int = 4, n_sub_row: int = 3, n_col: int = 8, n_polar: int = 1, freq: float = 3500,
               dx_wave: float = 0.65, dy_wave: float = 0.5):
    """创建阵列天线配置字典（暂不区分分离型阵元）。

    Args:
        n_row (int): 阵子行数，默认 4。
        n_sub_row (int): 每通道纵向排列阵子数，默认 3。
        n_col (int): 阵子列数，默认 8。
        n_polar (int): 极化数量，默认 1。
        freq (float): 工作频率 (MHz)，默认 3500。
        dx_wave (float): 阵子列间距（波长），默认 0.65。
        dy_wave (float): 阵子行间距（波长），默认 0.5。

    Returns:
        config (dict): 阵列配置字典（freq、n_polar、n_row、n_sub_row、n_col、dx、dy、k 等）。

    Author: 戴征坚
    """
    wave = 300 / freq  # 波长，米 (c=3e8 m/s，freq 单位 MHz，故 300/freq)
    dx = wave * dx_wave  # 阵子列间距（米）
    dy = wave * dy_wave  # 阵子行间距（米）
    k = 2 * np.pi / wave  # 波数（弧度）

    config = {
        "freq": freq,  # 工作频率（MHz）
        "n_polar": n_polar,  # 极化数
        "n_row": n_row,  # 阵子行数
        "n_sub_row": n_sub_row,  # 每通道纵向排列阵子数（子阵数）
        "n_col": n_col,  # 阵子列数
        "dx_wave": dx_wave,  # 阵子列间距（波长），默认 0.65
        "dy_wave": dy_wave,  # 阵子行间距（波长），默认 0.5
        "dx": dx,  # 阵子列间距（米）
        "dy": dy,  # 阵子行间距（米）
        "k": k,  # 波数（弧度，=2π/波长）
    }

    # print("  阵列配置初始化完成:")
    # print(f"  工作频率: {freq} MHz (波长: {wave*100:.1f} cm)")
    # print(f"  阵子列间距: {dx*100:.1f} cm ")
    # print(f"  阵子行间距: {dy*100:.1f} cm ")
    # print(f"  天线极化数: {n_polar} ")
    # print(f"  天线的行数: {n_row}行x{n_sub_row}子阵的阵子数 = {n_row*n_sub_row}行")
    # print(f"  天线的列数: {n_col}列")
    # print(f"  总物理阵子数: {n_polar*n_row*n_sub_row*n_col}个")

    return config


def ant_af(config: dict, theta: float, phi: float, s: ndarray | None = None):
    """计算远场空间 (theta, phi) 方向的阵因子（忽略极化）。

    Args:
        config (dict): 阵列配置字典。
        theta (float): 俯仰角（弧度）。
        phi (float): 方位角（弧度）。
        s (ndarray | None): 各阵元输入信号 [N, n_row, n_col]；None 时计算原始阵因子。

    Returns:
        af (float | ndarray): 阵因子（无信号时标量，有信号时为 N 点）。

    Author: 戴征坚
    """
    # 计算阵因子（几何约定：列 j 沿 x 方向间距 dx，行 i 沿 y 方向间距 dy；
    #             每个行通道内 n_sub_row 个子阵纵向(沿 y)排列，同被一路信号激励）
    if s is None:  # 如果没有输入信号，则输入信号全1，计算天线原始阵因子
        # 列方向因子（n_col 个阵元，沿 x，间距 dx）
        af_col = _diric(config["k"] * config["dx"] * np.sin(theta) * np.cos(phi), config["n_col"])
        # 子阵内因子（n_sub_row 个子阵，纵向沿 y，间距 dy；n_sub_row=1 时自动退化为 1）
        af_sub = _diric(config["k"] * config["dy"] * np.sin(theta) * np.sin(phi), config["n_sub_row"])
        # 行方向因子（n_row 个通道，沿 y，通道间距 n_sub_row*dy）
        af_row = _diric(config["k"] * config["n_sub_row"] * config["dy"] * np.sin(theta) * np.sin(phi), config["n_row"])
        af = af_col * af_sub * af_row  # 总阵因子（列 × 子阵内 × 行三方向分离型相乘）
    else:
        # _steer 已含子阵内相位合成与阵列中心参考，返回通道层面导向矢量 (n_row*n_col,)，
        # 与无信号分支 _diric 的中心参考保持一致；矩阵乘完成各阵元激励的空间叠加（向量化）
        s = np.asarray(s)
        s_flat = s.reshape(s.shape[0], -1)  # [N, n_row*n_col]，第 i*n_col+j 列 = 第 i 行 j 列
        af = s_flat @ _steer(config, theta, phi)  # (N,)
    return af


def ant_bf_w(config: dict, theta: float | ndarray, phi: float | ndarray, zf_flag: bool = True,
             snr_pinv: float = 30.0):
    """根据空间方位设计 UPA 波束赋形矩阵 W。

    Args:
        config (dict): 阵列配置字典。
        theta (float | ndarray): 目标俯仰角（弧度），标量或向量 (M,)。
        phi (float | ndarray): 目标方位角（弧度），标量或与 theta 等长。
        zf_flag (bool): True 迫零 (ZF)；False 共轭导向 (MRT)。默认 True。
        snr_pinv (float): ZF 正则化等效 SNR (dB)，默认 30。

    Returns:
        W (ndarray): 标量输入为 [n_ant, 1]；M 个方位为 [M, n_ant]。

    Note:
        每列权值做 L2 归一化；多流时打印流间干扰矩阵。

    Author: 戴征坚
    """
    theta_in = np.asarray(theta, dtype=float)
    phi_in = np.asarray(phi, dtype=float)
    scalar = theta_in.ndim == 0 and phi_in.ndim == 0  # 标量输入标记
    theta = np.atleast_1d(theta_in)  # (M,)
    phi = np.atleast_1d(phi_in)  # (M,)
    if theta.shape != phi.shape:
        raise ValueError("theta 与 phi 必须等长（一对一配对）：theta {:d} 个、phi {:d} 个！".format(len(theta), len(phi)))
    n_ant = config["n_row"] * config["n_col"]
    a = _steer(config, theta, phi)  # 导向矩阵 (M, n_ant)
    W = np.conj(a)  # MRT 权值 (M, n_ant)
    W = W / np.linalg.norm(W, axis=1, keepdims=True)  # 每行 L2 归一化（子阵合成后 ||a|| 非常数，须按实际范数）

    if zf_flag:  # 所有方位统一做迫零
        A = a  # 导向矩阵 (M, n_ant)
        M = A.shape[0]  # 目标方位数
        G = A @ A.conj().T  # A*A^H (M, M)
        lamuda_max = np.max(np.abs(np.diag(G)))  # G 主对角线元素最大值
        alpha = lamuda_max * 10 ** (-snr_pinv / 20)  # 正则化系数（按 lambda_max 自适应缩放）
        G = G + alpha * np.eye(M)  # 对角加载
        W = A.conj().T @ np.linalg.inv(G)  # 迫零权值 (n_ant, M)
        W = W / np.linalg.norm(W, axis=0, keepdims=True)  # 每列 L2 归一化
        W = W.T  # 转置为 (M, n_ant)，保持与 MRT 输出口径一致

    # 打印 W 赋形后的流间干扰矩阵：C = a @ W.T，a 为各目标方位导向矢量 [M, n_ant]
    # 对角元 = 各流目标方位增益，非对角元 = 流间串扰（理想 ZF 下非对角 ~ 0，C ~ I）
    # 归一化：每行以对角元为基准，故对角恒为 1，非对角表示相对目标增益的串扰电平（dB，越小串扰越低）
    if not scalar and W.shape[0] > 1:  # 仅多流（多个目标方位）时打印
        C = a @ W.T  # 流间干扰矩阵 [M, M]
        abs_gain = np.abs(np.diag(C))  # 各目标方位的绝对增益（对角元）
        C_norm_db = 20 * np.log10(np.abs(C) / abs_gain[:, None])  # 归一化串扰转 dB（对角=0dB，非对角<0dB）
        print("各目标方位绝对增益（对角元，dB）:")
        for k in range(W.shape[0]):
            print("  流 {:d} (theta={:6.1f}deg, phi={:6.1f}deg): |C[{:d},{:d}]| = {:.4f} dB".format(
                k, theta[k] * 180 / np.pi, phi[k] * 180 / np.pi, k, k, 20 * np.log10(abs_gain[k])))
        print("归一化流间干扰矩阵 20*log10(|C|/|diag(C)|)（dB，对角=0，非对角=相对目标增益的串扰电平）:")
        print(np.round(C_norm_db, 4))

    if scalar:  # 标量输入保持 [n_ant, 1] 以兼容旧接口
        W = W.reshape(-1, 1)
    return W


def bf_apply(sig_port: ndarray, W: ndarray):
    """根据波束赋形权重，将端口信号映射到各天线。

    Args:
        sig_port (ndarray): 端口映射后的符号 [n_port, n_col]。
        W (ndarray): 波束赋形权重 [n_ant, n_port]。

    Returns:
        s_bf (ndarray): 赋形后的符号 [n_ant, n_col]，每行一个物理天线。

    Author: 戴征坚
    """
    W = np.asarray(W)
    if W.ndim != 2:
        raise ValueError("波束赋形权重矩阵 W 必须为二维 [n_ant, n_port]！")
    s_bf = W @ sig_port  # [n_ant, n_port] @ [n_port, n_col]
    return s_bf


def ant_beam_pattern(ant: dict, W: ndarray | None = None, theta_w: float = 60, phi_w: float = 60,
                     div: float = 5.0, coord: str = "uv"):
    """绘制阵列波束方向图（2D/极坐标/3D）。

    Args:
        ant (dict): 阵列配置字典。
        W (ndarray | None): 波束赋形权值；None 时画阵列原始方向图。
        theta_w (float): 俯仰角扫描范围（度），默认 60。
        phi_w (float): 方位角扫描范围（度），默认 60。
        div (float): 角度扫描间隔（度），默认 5。
        coord (str): "uv" 方向余弦坐标；"angle" theta/phi 角度坐标（仅 W 非 None 时有效）。

    Returns:
        无（画图）。

    Note:
        3D 图（方向余弦/角度/极坐标曲面）固定 θ∈[0, theta_w]、φ∈[-180°, 180°]；
        一维线阵的 2D/极坐标图仍使用 ±phi_w 的 phi 范围。

    Author: 戴征坚
    """
    pp = np.arange(-phi_w, phi_w + 1e-3, div) * np.pi / 180  # phi：角度-->弧度
    tt = np.arange(-theta_w, theta_w + 1e-3, div) * np.pi / 180  # theta：角度-->弧度
    nnp, nnt = len(pp), len(tt)  # pp,tt的长度
    # 3D 图扫描网格：θ∈[0, theta_w]、φ∈[-180°, 180°]（方向余弦图的标准半球投影）
    pp3 = np.arange(-180, 180 + 1e-3, div) * np.pi / 180  # phi 全周（弧度）
    tt3 = np.arange(0, theta_w + 1e-3, div) * np.pi / 180  # theta 上半球（弧度）
    nnp3, nnt3 = len(pp3), len(tt3)

    if W is None:  # 无波束赋形：绘制阵列原始方向图
        print("=========================画图打印===========================")
        if ant["n_row"] * ant["n_sub_row"] == 1:  # 一维阵列：仅单行单子阵，n_col 个列阵元沿 x（水平）排列
            print("阵列为一维的均匀线列阵，阵子沿列方向（水平）排列")
            af = np.zeros(nnp, complex)  # 阵因子
            for i in range(nnp):  # 线阵仅和phi有关，和theta无关
                af[i] = ant_af(ant, np.pi / 2, pp[i])
            af_db = 20 * np.log10(np.abs(af + 1e-2))  # 转换为分贝
            fig = plt.figure(figsize=(20, 20))
            ax1 = fig.add_subplot(2, 2, 1)
            ax1.plot(pp * 180 / np.pi, af_db, "b-", linewidth=2)
            ax1.set_xlabel("Angle (deg)", fontsize=12)
            ax1.set_ylabel("Normalized Magnitude (dB)", fontsize=12)
            ax1.set_title("2D beam parttern", fontsize=14)
            ax1.grid(True, alpha=0.3)
            ax2 = fig.add_subplot(2, 2, 2, polar=True)
            ax2.plot(pp, np.abs(af), "r-", linewidth=2)
            ax2.fill(pp, np.abs(af), alpha=0.3)
            ax2.set_title("Polar beam parttern", fontsize=14, pad=20)

            # 3D图（方向余弦，θ∈[0,theta_w]、φ∈[-180°,180°]）
            af3 = np.array([ant_af(ant, np.pi / 2, p) for p in pp3])  # 线阵仅与 phi 有关
            af_3d = np.tile(np.abs(af3)[None, :], (nnt3, 1))  # (nnt3, nnp3)
            pp_3d, tt_3d = np.meshgrid(pp3, tt3)  # (nnt3, nnp3)
            rxx = af_3d * np.sin(tt_3d) * np.cos(pp_3d)
            ryy = af_3d * np.sin(tt_3d) * np.sin(pp_3d)
            rzz = af_3d * np.cos(tt_3d)
            ax3 = fig.add_subplot(2, 2, 3, projection="3d")
            surf = ax3.plot_surface(rxx, ryy, rzz, cmap="jet", linewidth=0)
            ax3.set_title(" 3D polar beam pattern", fontsize=16)
            ax3.set_xlabel("x", fontsize=12)
            ax3.set_ylabel("y", fontsize=12)
            ax3.set_zlabel("z", fontsize=12)
            ax3.set_xlim(-1, 1)
            ax3.set_ylim(-1, 1)
            fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10, label="dB")

        else:
            print("阵列为二维的均匀平面阵")
            af = np.zeros((nnp3, nnt3), complex)  # 波束图
            xx, yy = np.zeros((nnp3, nnt3)), np.zeros((nnp3, nnt3))  # 波束图对应的x,y坐标
            rxx, ryy, rzz = np.zeros((nnp3, nnt3)), np.zeros((nnp3, nnt3)), np.zeros((nnp3, nnt3))  # 3D坐标
            for i in range(nnp3):  # phi
                for j in range(nnt3):  # theta
                    af[i, j] = ant_af(ant, tt3[j], pp3[i])  # 计算阵因子
                    xx[i, j] = np.sin(tt3[j]) * np.cos(pp3[i])
                    yy[i, j] = np.sin(tt3[j]) * np.sin(pp3[i])
                    rxx[i, j] = np.abs(af[i, j]) * np.sin(tt3[j]) * np.cos(pp3[i])
                    ryy[i, j] = np.abs(af[i, j]) * np.sin(tt3[j]) * np.sin(pp3[i])
                    rzz[i, j] = np.abs(af[i, j]) * np.cos(tt3[j])
            # 波束方向3D图
            af_db = 20 * np.log10(np.abs(af) + 1e-2)  # 转换为dB
            fig = plt.figure(figsize=(12, 8))
            ax1 = fig.add_subplot(121, projection="3d")
            surf = ax1.plot_surface(xx, yy, af_db, cmap="jet", linewidth=0)
            ax1.set_title(" 3D beam pattern", fontsize=16)
            ax1.set_xlabel("x(theta)", fontsize=12)
            ax1.set_ylabel("y(theta)", fontsize=12)
            ax1.set_zlabel("Gain (dB)", fontsize=12)
            ax1.set_zlim(-40, 30)
            fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=10, label="dB")
            ax2 = fig.add_subplot(122, projection="3d")
            surf = ax2.plot_surface(rxx, ryy, rzz, cmap="jet", linewidth=0)
            ax2.set_title(" 3D polar beam pattern", fontsize=16)
            ax2.set_xlabel("x", fontsize=12)
            ax2.set_ylabel("y", fontsize=12)
            ax2.set_zlabel("z", fontsize=12)
            ax2.set_xlim(-ant["n_row"] * ant["n_col"], ant["n_row"] * ant["n_col"])
            ax2.set_ylim(-ant["n_row"] * ant["n_col"], ant["n_row"] * ant["n_col"])
            fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10, label="abs")
            plt.tight_layout()
    else:  # 有波束赋形：绘制发射方向图（归一化模值）
        if coord not in ("uv", "angle"):
            raise ValueError("coord 必须为 'uv' 或 'angle'，当前为 {:s}！".format(str(coord)))

        w = np.asarray(W).reshape(-1)  # 展平权值
        n_ant = ant["n_row"] * ant["n_col"]
        if len(w) != n_ant:
            raise ValueError("W 的长度 {:d} 必须等于阵元数 {:d}！".format(len(w), n_ant))

        gain = np.zeros((nnp3, nnt3))  # 方向图增益
        for i in range(nnp3):  # phi
            for j in range(nnt3):  # theta
                gain[i, j] = np.abs(w @ _steer(ant, tt3[j], pp3[i]))  # 发射方向图 |w^T*a|

        gain_norm = gain / gain.max()  # 归一化模值

        # 根据 coord 标志选择 x/y 轴坐标
        if coord == "uv":  # 方向余弦坐标
            xx = np.sin(tt3)[None, :] * np.cos(pp3)[:, None]  # x = sin(theta)*cos(phi)
            yy = np.sin(tt3)[None, :] * np.sin(pp3)[:, None]  # y = sin(theta)*sin(phi)
            xlabel, ylabel = "x = sin(theta)*cos(phi)", "y = sin(theta)*sin(phi)"
        else:  # angle：直接 theta/phi 角度坐标（度）
            xx, yy = np.meshgrid(pp3 * 180 / np.pi, tt3 * 180 / np.pi, indexing="ij")  # (nnp3, nnt3)
            xlabel, ylabel = "phi (deg)", "theta (deg)"

        rxx = gain_norm * np.sin(tt3)[None, :] * np.cos(pp3)[:, None]  # 极坐标 3D 图坐标
        ryy = gain_norm * np.sin(tt3)[None, :] * np.sin(pp3)[:, None]
        rzz = gain_norm * np.cos(tt3)[None, :]

        fig = plt.figure(figsize=(12, 8))
        ax1 = fig.add_subplot(121, projection="3d")
        surf = ax1.plot_surface(xx, yy, gain_norm, cmap="jet", linewidth=0)  # Z 轴直接画归一化模值
        ax1.set_title(" 3D beam pattern (with W)", fontsize=16)
        ax1.set_xlabel(xlabel, fontsize=12)
        ax1.set_ylabel(ylabel, fontsize=12)
        ax1.set_zlabel("Gain", fontsize=12)
        fig.colorbar(surf, ax=ax1, shrink=0.5, aspect=10, label="norm")
        ax2 = fig.add_subplot(122, projection="3d")
        surf = ax2.plot_surface(rxx, ryy, rzz, cmap="jet", linewidth=0)
        ax2.set_title(" 3D polar beam pattern (with W)", fontsize=16)
        ax2.set_xlabel("x", fontsize=12)
        ax2.set_ylabel("y", fontsize=12)
        ax2.set_zlabel("z", fontsize=12)
        ax2.set_xlim(-1, 1)
        ax2.set_ylim(-1, 1)
        fig.colorbar(surf, ax=ax2, shrink=0.5, aspect=10, label="norm")
        plt.tight_layout()


def ulc_rx_beam(ant: dict, theta_w: float = 60, phi_w: float = 60, div: float = 0.05):
    """绘制无波束赋形的原始阵列波束图（rx 原始波束）。

    Args:
        ant (dict): 阵列配置字典。
        theta_w (float): 俯仰角扫描范围（度），默认 60。
        phi_w (float): 方位角扫描范围（度），默认 60。
        div (float): 角度扫描间隔（度），默认 0.05。

    Returns:
        gain (ndarray): 归一化方向图 [n_phi, n_theta]。
        tt (ndarray): theta 扫描角度（弧度）。
        pp (ndarray): phi 扫描角度（弧度）。

    Note:
        均匀激励直线阵的阵因子为 Dirichlet 核：AF(u) = sin(N·u/2) / sin(u/2)，
        其中 u = k·d·sinθ·cosφ（列方向）或 k·d·sinθ·sinφ（行/子阵方向），
        u→0 时取极限 AF→N（主瓣峰值）。
        无赋形（等幅同相）且阵列结构可分离时，平面阵总阵因子为列方向、子阵内、
        行方向三个 Dirichlet 核的乘积。存在赋形权值（幅度加权/多波束 ZF 等）时，
        方向图需按 AF=Σwᵢ·exp(j·k·rᵢ·û) 加权求和，该闭式不再成立。
        2D 图为 θ∈[-theta_w, theta_w]、φ∈[-phi_w, phi_w]；
        3D 方向余弦图固定 θ∈[0, theta_w]、φ∈[-180°, 180°]。

    Author: 戴征坚
    """
    pp = np.arange(-phi_w, phi_w + 1e-3, div) * np.pi / 180  # phi 扫描角（弧度）
    tt = np.arange(-theta_w, theta_w + 1e-3, div) * np.pi / 180  # theta 扫描角（弧度）

    # Dirichlet 核：sin(N·u/2)/sin(u/2)；u=0 时取极限 N（避免 0/0）
    def dirichlet(u, n):
        den = np.sin(u / 2)
        num = np.sin(n * u / 2)
        with np.errstate(divide="ignore", invalid="ignore"):
            af = num / den
        return np.where(np.isclose(den, 0), float(n), af)

    def af_grid(theta, phi):
        """按 Dirichlet 核乘积计算 (theta, phi) 网格上的阵因子。"""
        sin_t = np.sin(theta)[None, :]  # (1, n_theta)
        cos_p = np.cos(phi)[:, None]  # (n_phi, 1)
        sin_p = np.sin(phi)[:, None]
        k = ant["k"]  # 波数 2π/λ
        af_col = dirichlet(k * ant["dx"] * sin_t * cos_p, ant["n_col"])  # 列方向（沿 x）
        af_sub = dirichlet(k * ant["dy"] * sin_t * sin_p, ant["n_sub_row"])  # 子阵内（沿 y）
        af_row = dirichlet(k * ant["n_sub_row"] * ant["dy"] * sin_t * sin_p, ant["n_row"])  # 行方向
        return af_col * af_sub * af_row  # 可分离结构的阵因子乘积

    af = af_grid(tt, pp)
    gain = np.abs(af) / np.max(np.abs(af))  # 归一化方向图
    gain_db = 20 * np.log10(gain + 1e-3)  # 转 dB（避免 log 0）
    # 2D 波束图（theta-phi 平面热图）
    plt.figure("原始波束图 2D（无赋形）")
    plt.pcolormesh(np.degrees(tt), np.degrees(pp), gain_db, shading="auto", cmap="jet")
    plt.colorbar(label="归一化增益 (dB)")
    plt.xlabel("theta (deg)"), plt.ylabel("phi (deg)")
    plt.title("原始阵列波束图 2D（无赋形）"), plt.grid(False)
    # 3D 波束图（方向余弦坐标，θ∈[0, theta_w]、φ∈[-180°, 180°]）
    pp3 = np.arange(-180, 180 + 1e-3, div) * np.pi / 180  # phi 全周（弧度）
    tt3 = np.arange(0, theta_w + 1e-3, div) * np.pi / 180  # theta 上半球（弧度）
    af3 = af_grid(tt3, pp3)
    gain3 = np.abs(af3) / np.max(np.abs(af3))  # 归一化方向图
    gain3_db = 20 * np.log10(gain3 + 1e-3)  # 转 dB（避免 log 0）
    xx = np.sin(tt3)[None, :] * np.cos(pp3)[:, None]  # x = sin(theta)cos(phi)
    yy = np.sin(tt3)[None, :] * np.sin(pp3)[:, None]  # y = sin(theta)sin(phi)
    fig = plt.figure("原始波束图 3D（无赋形）")
    ax = fig.add_subplot(111, projection="3d")
    surf = ax.plot_surface(xx, yy, gain3_db, cmap="jet", linewidth=0)
    ax.set_xlabel("x(theta)"), ax.set_ylabel("y(theta)"), ax.set_zlabel("归一化增益 (dB)")
    ax.set_title("原始阵列波束图 3D（无赋形）")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="dB")
    return gain, tt, pp


def ant_sig_pow(ant: dict, s: ndarray, theta_w: float = 60, phi_w: float = 60, div: float = 5.0,
                n_sig: int = 1024, plot: str | None = None):
    """计算各阵元信号过阵列后空间各方位的实际辐射特性。

    Args:
        ant (dict): 阵列配置字典。
        s (ndarray): 各阵元输入信号 [n_ant, N]。
        theta_w (float): 俯仰角扫描范围（度），默认 60。
        phi_w (float): 方位角扫描范围（度），默认 60。
        div (float): 角度扫描间隔（度），默认 5。
        n_sig (int): 参与计算的前 n_sig 个采样点，默认 1024。
        plot (str | None): 绘图名称，None 不画图。

    Returns:
        gain (ndarray): 空间功率分布 [n_phi, n_theta]。
        tt (ndarray): theta 扫描角度（弧度）。
        pp (ndarray): phi 扫描角度（弧度）。

    Author: 戴征坚
    """
    s = np.asarray(s)
    if s.ndim != 2:
        raise ValueError("输入信号 s 必须为二维 [n_row*n_col, N]，当前维度 {:d}！".format(s.ndim))
    n_ant = ant["n_row"] * ant["n_col"]
    if s.shape[0] != n_ant:
        raise ValueError("信号第一维 {:d} 必须等于阵元数 {:d}（n_row x n_col）！".format(s.shape[0], n_ant))
    if n_sig is not None:  # 点数限制：仅截取前 n_sig 个采样点
        n_sig = min(int(n_sig), s.shape[1])
        s = s[:, :n_sig]
    N = s.shape[1]  # 实际使用的信号点数
    s3 = s.T.reshape(N, ant["n_row"], ant["n_col"])  # 还原为 [N, n_row, n_col]

    pp = np.arange(-phi_w, phi_w + 1e-3, div) * np.pi / 180  # phi 扫描角（弧度）
    tt = np.arange(-theta_w, theta_w + 1e-3, div) * np.pi / 180  # theta 扫描角（弧度）
    nnp, nnt = len(pp), len(tt)

    gain = np.zeros((nnp, nnt))  # 空间功率分布
    for i in range(nnp):  # phi
        for j in range(nnt):  # theta
            af = ant_af(ant, tt[j], pp[i], s3)  # 信号过阵列：该方位合成信号 [N]
            gain[i, j] = np.mean(np.abs(af) ** 2)  # 该方位平均功率

    if plot is not None:  # 绘制 3D 空间功率方向图
        theta_deg = tt * 180 / np.pi  # theta 扫描角（度）(nnt,)
        phi_deg = pp * 180 / np.pi    # phi 扫描角（度）(nnp,)
        xx, yy = np.meshgrid(theta_deg, phi_deg)  # 坐标轴直接为 theta / phi（度）(nnp, nnt)
        fig = plt.figure(figsize=(8, 6))
        ax = fig.add_subplot(111, projection="3d")
        surf = ax.plot_surface(xx, yy, gain, cmap="jet", linewidth=0)  # 直接画线性功率
        ax.set_title(plot)
        ax.set_xlabel("theta (deg)")
        ax.set_ylabel("phi (deg)")
        ax.set_zlabel("Power")
        fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Power")
        plt.tight_layout()
    return gain, tt, pp


def ota_ue(x: ndarray, ant: dict, ue_theta: float | ndarray, ue_phi: float | ndarray,
           tau: float | ndarray, gain: float | ndarray, phase: float | ndarray):
    """OTA 空口接收：多方位空间合成并施加时延/增益/相位损伤。

    Args:
        x (ndarray): 各天线信号 [N_ant, N]。
        ant (dict): 阵列配置字典。
        ue_theta (float | ndarray): 接收俯仰角（度），向量 (M,)。
        ue_phi (float | ndarray): 接收方位角（度），与 ue_theta 等长。
        tau (float | ndarray): 各方位时延（采样点），仅支持非负。
        gain (float | ndarray): 各方位增益 (dB)。
        phase (float | ndarray): 各方位相位旋转（度）。

    Returns:
        s_ue (ndarray): 各路接收信号 [M, N]。

    Author: 戴征坚
    """
    x = np.asarray(x)
    if x.ndim != 2:
        raise ValueError("x 必须为二维 [N_ant, N]，当前维度 {:d}！".format(x.ndim))
    n_ant = ant["n_row"] * ant["n_col"]
    if x.shape[0] != n_ant:
        raise ValueError("信号第一维 {:d} 必须等于阵元数 {:d}（n_row x n_col）！".format(x.shape[0], n_ant))

    ue_theta = np.atleast_1d(np.asarray(ue_theta, dtype=float)) * np.pi / 180  # 俯仰角 度->弧度
    ue_phi = np.atleast_1d(np.asarray(ue_phi, dtype=float)) * np.pi / 180  # 方位角 度->弧度
    if ue_theta.shape != ue_phi.shape:
        raise ValueError("ue_theta 与 ue_phi 必须等长：ue_theta {:d} 个、ue_phi {:d} 个！".format(len(ue_theta), len(ue_phi)))

    m = len(ue_phi)  # 接收方位数（以 ue_phi 维度为基准）
    # 三个损伤参数统一向量化：维度均须等于方位数 m
    tau = _vec_param(tau, m, "tau")
    gain = _vec_param(gain, m, "gain")
    phase = _vec_param(phase, m, "phase") * np.pi / 180  # 相位旋转 度->弧度
    if np.any(tau < 0):  # 时延只支持非负（信号只能延迟，不能提前）
        raise ValueError("tau 必须为非负（仅支持正向时延），当前存在负值：{}".format(tau[tau < 0]))

    n = x.shape[1]
    x3 = x.T.reshape(n, ant["n_row"], ant["n_col"])  # 还原为 [N, n_row, n_col]
    s_ue = np.zeros((m, n), complex)
    for k in range(m):
        s = ant_af(ant, ue_theta[k], ue_phi[k], x3)  # 第 k 个方位上的空口合成信号
        # 1. 时延（前补零，保持长度 n 不变；tau=0 时不变）
        tau_k = int(round(tau[k]))
        if tau_k > 0:
            s = np.concatenate([np.zeros(tau_k, complex), s[: n - tau_k]])
        # 2. 增益（dB -> 线性幅度）+ 相位旋转
        s = s * 10 ** (gain[k] / 20) * np.exp(1j * phase[k])
        s_ue[k] = s
    return s_ue