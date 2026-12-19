"""
OTA 空口多用户下行链路仿真：多天线发射（BF + RE 映射 + OFDM + DFE）-> 空间辐射 -> 多 UE OTA 接收 -> 解调验证

处理流程（与 SKILL/dskill.md 编号对应）：
   1. FunPhyParaPro 做参数处理和字典变量添加
   2. 根据参数生成对应长度的 bit 流
   3. 对 bit 流进行 QAM 调制
   4. 将 QAM 调制信号映射到各个 port
   5. port 信号做 RB 映射（RE 映射），生成端口网格
   6. 对 ReMap 输出信号做能量处理（nbit_phy/pwr_phy 定标，取整）
   7. 从 port 到天线信号的映射（FunAntConfig -> FunAntBfW -> W 乘端口网格）
   8. 对天线频域信号做 lowphy 处理（IFFT + 加 CP）
   9. 对信号做 DFE 处理（RCF -> n_up 插值 -> CFR -> DPD+PA -> 平坦度 -> 加噪），
      随后按 n_up 抽取还原基带采样率
   10. 绘制经过多天线发射后的空间能量热图（1024 点，3 度间隔，±60 度）
   11. 根据 rx_theta/rx_phi/rx_tau/rx_gain/rx_phase 等参数，模拟 len(rx_phi) 个位置的 UE 接收
   12. 各 UE 接收信号做解调处理（CP 时延估计 -> 去 CP -> FFT -> DMRS 均衡解调 -> EVM/BER）

作者：戴征坚
"""

import os
import sys

import numpy as np
import matplotlib.pyplot as plt

# ===== 自动加载项目 .env 的 PYTHONPATH（保证脚本独立运行时可导入算法库）=====
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_ROOT = os.path.dirname(_SCRIPT_DIR)  # VAAU_V1.0 根目录
_ENV_FILE = os.path.join(_PROJ_ROOT, ".env")
if os.path.isfile(_ENV_FILE):
    with open(_ENV_FILE, "r", encoding="utf-8") as _f:
        for _line in _f:
            _line = _line.strip()
            if _line.startswith("PYTHONPATH="):
                _paths = _line.split("=", 1)[1].split(";")
                for _p in _paths:
                    _p = _p.strip().strip('"')
                    if not _p:
                        continue
                    _abs = _p if os.path.isabs(_p) else os.path.normpath(os.path.join(_PROJ_ROOT, _p))
                    if _abs not in sys.path:
                        sys.path.insert(0, _abs)
del _SCRIPT_DIR, _PROJ_ROOT, _ENV_FILE, _f, _line, _paths, _p, _abs  # 清理临时变量

import PhyLib
import AntBfLib
import DfeLib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示
plt.ion()  # 画图交互


def FunPhyScale(s_ind: np.ndarray, nbit: int, pwr_dbfs: float):
    """
    作者：戴征坚
    功能：定点定标（能量处理），将信号幅度定标到位宽 nbit、功率 pwr_dbfs（dBFS），定标后取整
          满幅幅度 FS=2^(nbit-1) 对应 0dBFS；最大功率 = 10*log10((2^(nbit-1))^2) dBFS，
          目标 RMS = FS*10^(pwr_dbfs/20)，在最大功率基础回退 pwr_dbfs，定标系数按 RMS 计算。
    入参说明：
        s_ind: 复数输入信号
        nbit: 定标位宽（0dBFS 对应满幅 2^(nbit-1)）
        pwr_dbfs: 定标后信号功率（dBFS，负值即相对满幅的回退量）
    输出：
        s_scaled[ndarray]: 定标并取整后的信号
    """
    fs = 2 ** (nbit - 1)  # 满幅幅度（0dBFS）
    pwr = np.mean(np.square(np.abs(s_ind)))  # 当前信号功率（= |s|² 均值）
    scale = fs * 10 ** (pwr_dbfs / 20) / np.sqrt(pwr)  # 定标系数：RMS 达到 pwr_dbfs(dBFS)
    s_scaled = np.round(s_ind * scale)  # 定标后取整（模拟定点量化）
    return s_scaled


if __name__ == "__main__":
    phy = {
        # phy参数设置
        "freq": 3500,  # 信号频点MHz
        "wb": 100,  # 信号带宽MHz
        "qam": "64qam",  # 调制方式
        "nbit_phy": 16,  # 基带bit位宽
        "pwr_phy": -17.0,  # 基带信号功率dBFS
        "zf": True,  # 是否破零处理
        "snr_pinv": 35,  # ZF正则化等效信噪比dB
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
        # UE接收参数（长度一致，各键一一对应）
        "rx_theta": [10, -15],  # 实际UE的俯仰角(度)，支持多个方位
        "rx_phi": [-45, 45],  # 实际UE的方位角(度)，支持多个方位
        "rx_tau": [2, 5],  # UE的时延（采样点），必须和rx_phi等长度一致
        "rx_gain": [0, 0],  # UE的增益(dB)，必须和rx_phi等长度一致
        "rx_phase": [0, 30],  # UE的相位旋转(角度)，必须和rx_phi等长度一致
        "rx_noi": [40, 40],  # UE的加噪 SNR(dB)，必须和rx_phi等长度一致
    }
    dfe = {  # DFE 参数字典（默认值与 FunDfeProcess 一致，可在此直接修改参数后传入）
            "nbit_dfe": 16,  # DFE的位宽
            "pwr_dfe": -17.0,  # DFE的信号功率，dBFS
            "n_up": 4,  # DUC插值倍数/DDC抽取倍数
            "cfr_gate": -9.0,  # CFR的门限值，dBFS（峰均比为门限-功率）
            "dpd_snr": 25,  # DPD的等效信噪比，dB
            "dpd_coef": [1, 0.5, 0.3],  # 失真系数，[3阶，5阶，9阶]
            "noi_dfe": 50,  # DFE噪声，SNR，单位dB
            "flat_dfe": [0.4, 3, 0],  # 平坦度 [关心的带宽, 增益平坦度(dB), 群时延波动(sample)]
    }
    
    # ===== 1. FunPhyParaPro 做参数处理和字典变量添加 =====
    phy = PhyLib.FunPhyParaPro(phy)  # 输入 phy 字典，派生并补齐变量后仍返回 phy

    # ---- 打印 phy 所有参数及其说明（含派生变量） ----
    phy_desc = {
        # -------- 载频/带宽/调制（用户配置） --------
        "freq": "信号载频（MHz）",
        "wb": "信号带宽（MHz），仅支持 20/100",
        "qam": "调制方式（bpsk/qpsk/16qam/64qam/256qam/1024qam）",
        # -------- 基带/波束赋形（用户配置） --------
        "nbit_phy": "基带 bit 位宽",
        "pwr_phy": "基带信号功率（dBFS）",
        "zf": "是否迫零（ZF）处理",
        "snr_pinv": "ZF 正则化等效信噪比（dB）",
        # -------- 阵列（用户配置） --------
        "n_row": "阵子行数",
        "n_sub_row": "每通道纵向排列阵子数（子阵数）",
        "n_col": "阵子列数",
        "n_polar": "极化数",
        "dx": "阵子列间距（波长）",
        "dy": "阵子行间距（波长）",
        # -------- 业务/波束方向（用户配置） --------
        "theta": "BF 俯仰角列表（度），长度 = 端口数 n_port",
        "phi": "BF 方位角列表（度），与 theta 等长",
        # -------- UE 接收参数（用户配置/默认补齐） --------
        "rx_theta": "实际 UE 俯仰角（度），未赋值时 = theta",
        "rx_phi": "实际 UE 方位角（度），未赋值时 = phi",
        "rx_tau": "UE 时延（采样点），未赋值时 = 全 0",
        "rx_gain": "UE 增益（dB），未赋值时 = 全 0",
        "rx_phase": "UE 相位旋转（度），未赋值时 = 全 0",
        "rx_noi": "UE 加噪 SNR（dB），未赋值时 = 全 100",
        # -------- 派生变量（FunPhyParaPro 自动生成） --------
        "n_port": "端口数（流数）= len(theta)",
        "N_ant": "天线通道数 = n_row*n_col",
        "scs": "子载波间隔（kHz）",
        "N_symb_slot": "每时隙 OFDM 符号数（正常 CP =14）",
        "N_sc_rb": "每 RB 子载波数（=12）",
        "N_re_rb": "每 RB 的 RE 数（= N_symb_slot*N_sc_rb）",
        "N_dmrs": "DMRS 符号个数（n_port>4 双符号=2，<=4 单符号=1）",
        "N_rb": "资源块数",
        "N_re_symb": "每个符号的 RE 数（= N_rb*N_sc_rb）",
        "N_fft": "FFT 点数/子载波数",
        "fs": "基带采样率（MHz）",
        "N_re": "总 RE 数（= N_re_symb*N_symb_slot）",
    }
    print("\n============ phy 参数设置（含派生变量） ============")
    for _k, _v in phy.items():
        print("  {:16s} = {:<20s}  # {:s}".format(_k, str(_v), phy_desc.get(_k, "")))
    print("=================================================")

    # ===== 2. 根据参数生成对应长度的 bit 流 =====
    n_bit, n_data_re = PhyLib.FunNrBitNum(phy)  # 单时隙可承载总比特数
    bits = PhyLib.FunGenBits(n_bit, seed=0)  # 生成随机码字

    # ===== 3. 对 bit 流进行 QAM 调制 =====
    sym = PhyLib.FunQamMod(bits, phy["qam"])  # QAM 复数符号

    # ===== 4. 将 QAM 调制信号映射到各个 port（也就是 port） =====
    sig_port = PhyLib.FunNrPortMap(sym, phy["n_port"])  # 端口映射 [n_port, n_col]

    # ===== 5. port 信号做 RB 映射（RE 映射），生成端口网格 =====
    grid_port, dmrs_k = PhyLib.FunNrReMap(phy, sig_port, port=0)  # 端口网格 [n_port, N_sc, N_symb]

    # ===== 6. 对 ReMap 输出信号做能量处理（nbit_phy/pwr_phy 定标，取整） =====
    # 6.1 QAM 调制后信号平均功率为 0dB（FunQamConst 已做能量归一，mean|sym|²=1）
    # 6.2 根据 nbit_phy（基带bit位宽）、pwr_phy（基带信号功率dBFS）做增益处理
    # 6.3 信号平均功率调制到对应的 dBFS 功率：最大功率=10*log10((2^(nbit_phy-1))^2)，在最大功率基础回退 pwr_phy
    # 6.4 最后对信号取整
    grid_port = FunPhyScale(grid_port, phy["nbit_phy"], phy["pwr_phy"])  # 能量定标 + 取整

    # ===== 7. 从 port 到天线信号的映射 =====
    # 7.1 得到 ant 参数
    ant = AntBfLib.FunAntConfig(phy["n_row"], phy["n_sub_row"], phy["n_col"], phy["n_polar"],
                                phy["freq"], phy["dx"], phy["dy"])  # 阵列配置（dx/dy 单位波长）
    # 7.2 得到 W 矩阵：多流（端口）波束赋形，每端口指向一个 (theta, phi)
    theta_rad = np.array(phy["theta"]) * np.pi / 180  # BF 俯仰角（弧度）
    phi_rad = np.array(phy["phi"]) * np.pi / 180  # BF 方位角（弧度）
    W = AntBfLib.FunAntBfW(ant, theta_rad, phi_rad, ZfFlag=phy["zf"], snr_pinv=phy["snr_pinv"])  # [n_port, n_ant]
    W = W.T  # 转置为 [n_ant, n_port]
    # 7.3 对 W 乘以 port 信号得到各个通道的天线信号
    grid_ant = np.einsum("pl, lks -> pks", W, grid_port)  # 天线频域网格 [n_ant, N_sc, N_symb]

    # ===== 8. 对天线频域信号做 lowphy 处理（IFFT + 加 CP） =====
    s_ant = PhyLib.FunNrOfdmMod(grid_ant, phy)  # 各天线时域 OFDM 信号 [n_ant, N_total]
    print("天线时域信号形状：", s_ant.shape, "（天线数 x 总采样点）")

    # ===== 9. 对信号做 DFE 处理 =====
    # 9.1 根据带宽确定 fs：20M -> 30.72MHz，100M -> 122.88MHz（FunDfeProcess 内部按 wb 确定）
    # 9.2 信号根据带宽做 RCF（FunRcf）
    # 9.3 信号根据 n_up 的参数，做 n_up 倍插值（FunIntp2 级联）
    # 9.4 CFR 的 par = cfr_gate - pwr_dfe，然后做 CFR 处理（FunCfr）
    # 9.5 再做 FunSimpDpdpa（DPD+PA）
    # 9.6 再做平坦度处理（模拟通道随机 FIR）
    # 9.7 再添加噪声（noi_dfe）
    s_dfe_list = []
    for p in range(s_ant.shape[0]):  # 逐天线做 DFE
        s_dfe, fs_up, s_up, s_cfr = DfeLib.FunDfeProcess(s_ant[p], dfe, phy["wb"])
        s_dfe_list.append(s_dfe)
    s_dfe = np.array(s_dfe_list)  # 各天线 DFE 输出 [n_ant, N_up]（插值后采样率 fs_up）
    print("DFE 处理后信号形状：", s_dfe.shape, "（天线数 x 插值后采样点），插值后采样率 fs_up =", fs_up, "MHz")
    # DFE 输出为插值采样率，UE 解调需基带采样率：按 n_up 抽取还原
    n_up = int(dfe["n_up"])
    s_dfe_dec = np.array([DfeLib.FunDownN(s_dfe[p], n_up) for p in range(s_dfe.shape[0])])  # [n_ant, N_total]
    print("抽取还原后信号形状：", s_dfe_dec.shape, "（天线数 x 基带采样点）")

    # ===== 10. 绘制经过多天线发射后的空间能量热图 =====
    # 取 1024 点绘制，角度间隔 3 度，范围是正负 60 度
    gain, tt, pp = AntBfLib.FunAntSigPow(ant, s_dfe, thetaW=60, phiW=60, div=3, n_sig=1024,
                                         pflag="多天线发射后的空间能量分布")

    # ===== 11. 模拟 len(rx_phi) 个位置的 UE 接收（OTA 空口合成 + 损伤） =====
    s_rx = AntBfLib.FunOtaRx(s_dfe_dec, ant, np.array(phy["rx_theta"]), np.array(phy["rx_phi"]),
                             phy["rx_tau"], phy["rx_gain"], phy["rx_phase"])  # 角度由 FunOtaRx 内部转弧度 [n_ue, N_total]
    # 各 UE 接收信号添加白噪声（SNR=rx_noi dB）
    s_rx_noi = np.array([PhyLib.FunAwgn(s_rx[ue], phy["rx_noi"][ue]) for ue in range(s_rx.shape[0])])  # 逐个 UE 加噪

    # ===== 12. 各 UE 接收信号做解调处理 =====
    # 12.1 各个 UE 根据 CP 做时延粗估计，并去 CP（FunNrCpSearch）
    # 12.2 信号转换到频域：lowphy 的 FFT 处理（FunNrFftSym）
    # 12.3 各个 UE 信号做 DMRS 的均衡、解调等处理（FunNrDemod）
    # 12.4 画星座图，计算 EVM，给出误 bit 概率
    # 发射端各端口原始 bit：端口映射 Fortran 列优先，每 n_port 符号取第 lay 个符号
    b = PhyLib.FunQamConst(phy["qam"])[0]  # 每符号比特数
    bits_ports = bits.reshape(-1, b).reshape(-1, phy["n_port"], b).transpose(1, 0, 2).reshape(
        phy["n_port"], -1)  # [n_port, 每端口bit数]：第 lay 个端口原始 bit 流
    for ue in range(s_rx.shape[0]):  # 逐个 UE 解调
        # UE 选择与自己方位最近的发射流（端口）作为解调端口
        dist = np.hypot(np.array(phy["theta"]) - phy["rx_theta"][ue],
                        np.array(phy["phi"]) - phy["rx_phi"][ue])  # 各发射流角度距离
        port = int(np.argmin(dist))  # 最近流 = 解调端口
        print("\n================= UE {:d}（theta={:.1f}deg, phi={:.1f}deg）解调流 {:d} =================".format(
            ue, phy["rx_theta"][ue], phy["rx_phi"][ue], port))
        sym_rx, evm, bits_rx, grid_rx, tau = PhyLib.FunNrOfdmDemod(
            s_rx_noi[ue], phy, port=port, pflag="UE{:d} 解调星座图".format(ue))
        # 12.4 计算 EVM、误 bit 概率
        bits_tx = bits_ports[port]  # 该端口发射端原始 bit
        ber = np.mean(bits_rx != bits_tx)  # 与该端口原始 bit 对比
        print("估计时延 tau = {:d}（真实时延 {:d} 采样点）".format(tau, phy["rx_tau"][ue]))
        print("解调 EVM = {:.2f}%".format(evm))
        print("接收 bit 数 = {:d}，原始 bit 数 = {:d}".format(len(bits_rx), len(bits_tx)))
        print("误 bit 率 BER = {:.2e}".format(ber))

    print("\nGood luck")
