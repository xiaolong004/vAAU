"""
功能：VA AU 下行全链路仿真测试（test_all）
依据：GUI 用例「下行全链路仿真测试」（与 GUI/simu_case/ 各用例脚本一致）
覆盖：TC-00 基础、TC-01/02 噪声、TC-03/04 CFR、TC-05/06 DPD+PA、TC-07/08 位宽、
      TC-09/10 平坦度、TC-11 流间干扰、TC-14 失真相关性、TC-15 AC 残差、
      TC-16 天线数/流数 AC 残差（TC-12 待补充，跳过）
主要流程：
  1. 深拷贝 BASELINE，应用固定参数与 A/B 遍历参数
  2. 按 full_chain_simu.py 顺序执行完整链路（复用 vaau_lib）
  3. 计算通道/UE/理论干扰指标，写 report.md（5 节：用例说明/参数设置/仿真结果/结论/附录详细数据）与图片
  4. 生成全局 summary.md
用法：
  py -3 GUI/simu_case/test_all.py --case TC-00
  py -3 GUI/simu_case/test_all.py --batch 1
  py -3 GUI/simu_case/test_all.py --all --jobs 6
作者：戴征坚
版本号：V1.0
修改日期：2026/11/02
"""

# region 导入库
import argparse
import contextlib
import copy
import io
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if getattr(sys, "frozen", False):  # 打包后：脚本在 _MEIPASS/simu_case，项目根为 _MEIPASS
    ROOT = Path(getattr(sys, "_MEIPASS"))
else:  # 源码运行：脚本在 GUI/simu_case，项目根在上三级目录
    ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "lib"))
sys.path.insert(0, str(ROOT / "lib" / "dLib"))
import carry_sig_dlib as csdlib
import math_dlib as mdlib
import mimo_dlib as mmdlib
import ofdm_dlib as odlib
import vaau_lib as vlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 中文字库
plt.rcParams["axes.unicode_minus"] = False  # 负号正常显示
# endregion

# region 全局参数
SEED_BASE = 20261102  # 种子基数：seed = SEED_BASE + 1000*iA + 100*iB + rep
SEED_RANDOM = True  # True：每次运行取纯随机种子（结果不可复现，控制台打印本次种子）；False：固定 SEED_BASE
_RUN_SEED = None  # int | None，本次运行缓存的随机种子（首次调用 run_seed 时生成）
N_ANT_MAP = {  # n_ant 与阵列三键映射（清单 2.4）
    8: (2, 4, 3),
    16: (4, 4, 1),
    32: (4, 8, 3),
    64: (8, 8, 1),
    128: (8, 16, 3),
}
# n_port 扫描方向池：(theta, phi) 度，取自 direction_detect.py 的 DIR_POOLS[64]
# （TC-01/03/05 固定 8×8×3 阵列 = n_ant 64）；破零 pinv 35dB 时各流 min 流间 SNR 均 > 50dB
# 为避免对 direction_detect 的依赖，方向池与注释直接拷贝至此
# 每行注释：流 SNR(dB)、功率 20·log10(|diag(C)|)(dB)、流间干扰矩阵行 20·log10(|c_norm|)(dB)
DIR_POOL = [
    (8.2, -108.4),  # 流1 SNR 55.7 dB, 功率 27.0 dB, 干扰[流1~8](dB): 0.0/-57.2/-73.5/-77.7/-67.9/-65.1/-71.8/-67.3
    (26.5, -19.8),  # 流2 SNR 55.0 dB, 功率 26.9 dB, 干扰[流1~8](dB): -56.9/0.0/-71.5/-92.0/-80.4/-74.9/-59.8/-80.6
    (-31.8, -138.9),  # 流3 SNR 55.6 dB, 功率 23.8 dB, 干扰[流1~8](dB): -67.1/-65.3/0.0/-58.4/-63.2/-76.6/-66.8/-70.2
    (46.7, -25.8),  # 流4 SNR 58.7 dB, 功率 24.5 dB, 干扰[流1~8](dB): -72.7/-87.2/-59.7/0.0/-83.6/-78.0/-67.1/-81.5
    (20.1, -42.9),  # 流5 SNR 58.7 dB, 功率 26.0 dB, 干扰[流1~8](dB): -65.8/-78.5/-67.4/-86.6/0.0/-66.3/-69.9/-62.5
    (9.7, 133.8),  # 流6 SNR 62.8 dB, 功率 27.2 dB, 干扰[流1~8](dB): -65.4/-75.4/-83.3/-83.3/-68.7/0.0/-84.5/-72.3
    (53, -171.1),  # 流7 SNR 59.1 dB, 功率 27.1 dB, 干扰[流1~8](dB): -72.0/-60.3/-73.4/-72.3/-72.3/-84.5/0.0/-71.4
    (28.1, 137.4),  # 流8 SNR 56.4 dB, 功率 24.4 dB, 干扰[流1~8](dB): -62.1/-75.8/-71.5/-81.4/-59.5/-66.9/-66.1/0.0
]

BASELINE = {
    "OFDM": {  # 基带处理参数（清单 2.1 固定 + 2.2 初始）
        "freq": 3500,  # int，信号频点 MHz
        "wb": 100,  # int，信号带宽 MHz
        "qam": "64qam",  # str，调制方式
        "nbit_phy": 16,  # int，基带 bit 位宽（初始）
        "pwr_phy": -14.0,  # float，基带满业务 RE 映射后功率 dBFS
        "est_dly": False,  # bool，CP 时延估计标志（True 使能；False 无时延，ue_tau 须全 0）
    },
    "MIMO": {
        "n_port": 4,  # int，端口数（初始）
        "rand_dir": False,  # bool，随机波束开关
        "n_row": 4,  # int，阵子行数
        "n_sub_row": 3,  # int，每通道子阵数
        "n_col": 8,  # int，阵子列数
        "n_polar": 1,  # int，极化数
        "dx_wave": 0.5,  # float，阵子列间距（波长）；清单 2.1 固定 0.5（待确认 10.1）
        "dy_wave": 0.5,  # float，阵子行间距（波长）
        "theta": [10, 20, -15, -25],  # list[float]，BF 俯仰角（度）
        "phi": [-45, 35, -25, 20],  # list[float]，BF 方位角（度）
        # "theta": [10, 20,-15],  # list[float]，BF 俯仰角（度）
        # "phi": [-45, 35,-25],  # list[float]，BF 方位角（度）        
        "zf_flag": True,  # bool，True 迫零；False 共轭导向
        "snr_pinv": 35,  # float，ZF 正则化等效 SNR（dB）
        "ac_gain_ant": 0.0,  # float，天线间增益最大偏差 (dB)，±范围，天线 0 为参考
        "ac_phi_ant": 0.0,  # float，天线间相位最大偏差 (度)，±范围，天线 0 为参考
        "ac_gain_re": 0.0,  # float，各天线各 RE 增益波动标准差 (dB)，高斯分布
        "ac_phi_re": 0.0,  # float，各天线各 RE 相位波动标准差 (度)，高斯分布
        "seed": None,  # int | None，AC 残差随机种子（None 随机，整数为固定种子号）
        "ue_theta": None, "ue_phi": None, "ue_tau": None,  # UE 参数默认 None
        "ue_gain": None, "ue_phase": None, "ue_noi": None,
    },
    "TRANS": {
        "fs": 122.88,  # float，基带采样率 MHz
        "bw": 100.0,  # float，载波带宽 MHz
        "nbit_trans": 16,  # int，传输位宽（初始）
        "pwr_trans": -17.0,  # float，传输信号功率 dBFS
        "rcf": True,  # bool，载波成形滤波器开关
        "up0": 2,  # int，到 CFR 的插值倍数
        "up1": 2,  # int，CFR 到 DPD 的插值倍数
        "cfr_gate": 0.0,  # float，CFR 门限 (dBFS)；> -1 关闭
        "dis_diff_ratio": 0.5,  # float，功放失真通道差异度（功率占比）
        "dis_snr": 60.0,  # float，PA 失真信噪比 (dB)
        "nois_snr": 50.0,  # float，加噪后 SNR (dB)
        "flat_same": [0.0, 0.0, 5],  # list，公共平坦度 [幅频 dB, 群时延 sample, 拐点数]；理想基线
        "flat_diff": [0.0, 0.0, 5],  # list，通道差异平坦度；理想基线
    }
}

_CN_DESC = {  # 参数中文说明（与 GUI 界面一致，不含变量名）
    "OFDM": {
        "freq": "信号频点 (MHz)", "wb": "信号带宽 (MHz)", "qam": "调制方式",
        "nbit_phy": "基带位宽 (bit)", "pwr_phy": "基带功率 (dBFS)", "est_dly": "CP 时延估计",
    },
    "MIMO": {
        "n_port": "流数", "rand_dir": "随机波束", "n_row": "阵子行数",
        "n_sub_row": "PA 驱动行阵子数", "n_col": "阵子列数", "n_polar": "极化数",
        "dx_wave": "列间距 (波长)", "dy_wave": "行间距 (波长)",
        "theta": "BF 俯仰角 (度)", "phi": "BF 方位角 (度)",
        "zf_flag": "BF 矩阵破零", "snr_pinv": "破零算法正则化 SNR (dB)",
        "ac_gain_ant": "天线间增益最大偏差 (dB)",
        "ac_phi_ant": "天线间相位最大偏差 (度)",
        "ac_gain_re": "各 RE 增益波动标准差 (dB)",
        "ac_phi_re": "各 RE 相位波动标准差 (度)",
        "seed": "AC随机种子号",
        "ue_theta": "UE 俯仰角 (不填写=BF值)", "ue_phi": "UE 方位角 (不填写=BF值)",
        "ue_tau": "UE 时延 (不填写=全0)", "ue_gain": "UE 增益 (不填写=全0)",
        "ue_phase": "UE 相位 (不填写=全0)", "ue_noi": "UE 加噪 SNR (不填写=不加噪)",
    },
    "TRANS": {
        "fs": "基带输入速率 (MHz)", "bw": "载波带宽 (MHz)",
        "nbit_trans": "中频链路位宽 (bit)", "pwr_trans": "中频功率定标 (dBFS)",
        "rcf": "载波成形滤波", "up0": "CFR 前插值倍数", "up1": "DPD 前插值倍数",
        "cfr_gate": "CFR 门限 (dBFS)", "dis_diff_ratio": "功放失真通道差异度",
        "dis_snr": "PA 失真 SNR (dB)", "nois_snr": "链路白噪声 SNR (dB)",
        "flat_same": "通道相同的平坦度 [幅频,群时延,拐点数]",
        "flat_diff": "通道差异平坦度 [幅频,群时延,拐点数]",
    },
}
# endregion

REPORT_ROOT = ROOT / "测试报告" / "下行全链路"

NOISE_B = [0, 10, 20, 30, 40, 50]  # nois_snr 取值 (dB)
CFR_B = [-12, -11, -10, -9, -8, -7]  # cfr_gate 取值 (dBFS)；对应 CFR后峰均比 5~10 dB (pwr_trans=-17)
DIS_B = [15, 25, 35, 45, 55]  # dis_snr 取值 (dB)
NPORT_A = [1, 2, 4, 6, 8]  # n_port 扫描取值
NANT_A = [8, 16, 32, 64]  # n_ant 扫描取值
BIT_A = list(range(7, 17))  # nbit_phy / nbit_trans 取值
FLAT_A = [7, 6, 5, 4, 3, 2, 1, 0]  # 平坦度幅频波动取值 (dB)
SNR_PINV_A = [35, 25, 15, 5]  # snr_pinv 取值 (dB)

CASES = [  # 用例注册表（name 与 GUI 单选用例名称一致）
    dict(id="TC-00", name="基础OTA用例：单次执行当前参数的仿真", dir="00_base", batch=1,
         desc="在当前GUI界面设置参数下，单次基础测试用例的测试报告",
         a=None, b=None, n_rand=1, fixed={}),
    dict(id="TC-01", name="流数变化 + 链路白噪声变化联合仿真", dir="01_noise_nport", batch=2,
         desc="流数与链路白噪声变化对 OTA 特性的影响",
         a=("MIMO", "n_port", "n_port"), a_values=NPORT_A,
         b=("TRANS", "nois_snr", "nois_snr"), b_values=NOISE_B, n_rand=1,
         fixed={"MIMO": {"n_row": 8, "n_sub_row": 3, "n_col": 8}}),
    dict(id="TC-02", name="天线数变化 + 链路白噪声变化联合仿真", dir="02_noise_nant", batch=2,
         desc="阵列规模与链路白噪声对 OTA 合成增益的影响",
         a=("n_ant",), a_values=NANT_A,
         b=("TRANS", "nois_snr", "nois_snr"), b_values=NOISE_B, n_rand=1,
         fixed={"MIMO": {"n_port": 2, "theta": [10, -15], "phi": [-45, 35]}}),
    dict(id="TC-03", name="流数变化 + CFR削峰门限变化联合仿真", dir="03_cfr_nport", batch=3,
         desc="CFR 削峰门限与流数对 EVM、PAR 的影响",
         a=("MIMO", "n_port", "n_port"), a_values=NPORT_A,
         b=("TRANS", "cfr_gate", "cfr_gate"), b_values=CFR_B, n_rand=1,
         fixed={"MIMO": {"n_row": 8, "n_sub_row": 3, "n_col": 8}, "TRANS": {"dis_snr": 60.0}}),
    dict(id="TC-04", name="天线数变化 + CFR削峰门限变化联合仿真", dir="04_cfr_nant", batch=3,
         desc="阵列规模与 CFR 削峰门限的交互",
         a=("n_ant",), a_values=NANT_A,
         b=("TRANS", "cfr_gate", "cfr_gate"), b_values=CFR_B, n_rand=1,
         fixed={"MIMO": {"n_port": 3, "theta": [10, 20, -15], "phi": [-45, 35, -25]},
                "TRANS": {"dis_snr": 60.0}}),
    dict(id="TC-05", name="流数变化 + DPD和PA后失真信噪比变化联合仿真", dir="05_dpdpa_nport", batch=4,
         desc="DPD/PA 后失真信噪比与流数的交互",
         a=("MIMO", "n_port", "n_port"), a_values=NPORT_A,
         b=("TRANS", "dis_snr", "dis_snr"), b_values=DIS_B, n_rand=1,
         fixed={"MIMO": {"n_row": 8, "n_sub_row": 3, "n_col": 8}, "TRANS": {"cfr_gate": 0.0}}),
    dict(id="TC-06", name="天线数变化 + DPD和PA后失真信噪比变化联合仿真", dir="06_dpdpa_nant", batch=4,
         desc="阵列规模与 DPD/PA 后失真的交互",
         a=("n_ant",), a_values=NANT_A,
         b=("TRANS", "dis_snr", "dis_snr"), b_values=DIS_B, n_rand=1,
         fixed={"MIMO": {"n_port": 3, "theta": [10, 20, -15], "phi": [-45, 35, -25]},
                "TRANS": {"cfr_gate": 0.0}}),
    dict(id="TC-07", name="基带位宽变化的仿真", dir="07_bit_phy", batch=1,
         desc="基带定点位宽对 EVM 地板和功率的影响",
         a=("OFDM", "nbit_phy", "nbit_phy"), a_values=BIT_A, b=None, n_rand=1, fixed={}),
    dict(id="TC-08", name="中频链路位宽变化+流数变化联合仿真", dir="08_nbittrans_nport", batch=1,
         desc="中频链路位宽与流数对 UE EVM/SNR 的影响",
         a=("TRANS", "nbit_trans", "nbit_trans"), a_values=[16, 14, 12, 10, 8, 6, 5, 4],
         b=("MIMO", "n_port", "n_port"), b_values=NPORT_A, n_rand=1, fixed={}),
    dict(id="TC-09", name="各个硬件通道平坦度一致时的仿真", dir="09_flat_same", batch=1,
         desc="各硬件通道平坦度一致（公共幅频波动）对 EVM 的影响",
         a=("TRANS", "flat_same", 0, "flat_same[0]"), a_values=FLAT_A, b=None, n_rand=1,
         fixed={"TRANS": {"flat_same": [7.0, 0.0, 5], "flat_diff": [0.0, 0.0, 5]}}),
    dict(id="TC-10", name="各个硬件通道平坦度变化随机时的仿真", dir="10_flat_diff", batch=1,
         desc="各硬件通道平坦度变化随机导致的通道间失配",
         a=("TRANS", "flat_diff", 0, "flat_diff[0]"), a_values=FLAT_A, b=None, n_rand=1,
         fixed={"TRANS": {"flat_diff": [7.0, 0.0, 5], "flat_same": [0.0, 0.0, 5]}}),
    dict(id="TC-11", name="流间干扰影响的仿真", dir="11_interference", batch=5,
         desc="破零正则化强度与 ZF/MRT 选择对流间干扰和 UE EVM 的影响",
         a=("MIMO", "snr_pinv", "snr_pinv"), a_values=SNR_PINV_A,
         b=("MIMO", "zf_flag", "zf_flag"), b_values=[True, False], n_rand=1,
         fixed={"MIMO": {"n_port": 3, "n_row": 4, "n_sub_row": 3, "n_col": 8,
                         "theta": [10, 20, -15], "phi": [-45, 35, -25]}}),
    dict(id="TC-12", name="流间干扰 2（待补充）", dir="12_interference2", batch=5,
         desc="需求第 14 节参数待补充，暂不执行", a=None, b=None, n_rand=1, fixed={}),
    dict(id="TC-14", name="天线数变化+失真相关性变化联合仿真", dir="14_discorr_nant", batch=6,
         desc="天线数与 DPD+PA 残余失真相关性对 OTA 收益的影响",
         a=("n_ant",), a_values=[16, 32, 64],
         b=("TRANS", "dis_diff_ratio", "dis_diff_ratio"), b_values=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
         n_rand=5,
         fixed={"MIMO": {"n_port": 4},
                "TRANS": {"cfr_gate": 0.0, "dis_snr": 20.0, "nois_snr": 50.0}}),
    dict(id="TC-15", name="各类AC残差变化对业务影响联合仿真", dir="15_acerr", batch=6,
         desc="AC 残差四个参数对 UE OTA 接收 EVM 的影响",
         a=None, b=None, n_rand=5, fixed={}),
    dict(id="TC-16", name="天线数变化+流数变化时AC残差影响联合仿真", dir="16_acerr_nant_nport",
         batch=6, desc="天线数与流数组合下 AC 残差对 UE OTA 接收的影响",
         a=("n_ant",), a_values=[16, 32, 64],
         b=("MIMO", "n_port", "n_port"), b_values=[1, 2, 4, 6, 8], n_rand=5,
         fixed={"MIMO": {"ac_gain_ant": 0.5, "ac_phi_ant": 2.5,
                         "ac_gain_re": 0.5, "ac_phi_re": 2.5},
                "TRANS": {"cfr_gate": 0.0, "dis_snr": 70.0, "nois_snr": 50.0}}),
]

# 参数短名前缀，用于组合名与 CSV 标签
_TAG_PREFIX = {
    "n_port": "nport", "n_ant": "nant", "nois_snr": "nois", "cfr_gate": "cfr",
    "dis_snr": "dis", "nbit_phy": "nbitphy", "nbit_trans": "nbittrans",
    "dis_diff_ratio": "discorr",
    "flat_same[0]": "flatsame", "flat_diff[0]": "flatdiff",
    "snr_pinv": "snrpinv", "zf_flag": "zf",
}

_AB_CN = {  # A/B 遍历参数中文说明（label → 中文，与 GUI 界面一致）
    "n_port": "流数", "n_ant": "天线数",
    "nois_snr": "链路白噪声 SNR (dB)", "cfr_gate": "CFR 门限 (dBFS)",
    "dis_snr": "PA 失真 SNR (dB)",
    "nbit_phy": "基带位宽 (bit)", "nbit_trans": "中频链路位宽 (bit)",
    "flat_same[0]": "公共平坦度幅频波动 (dB)",
    "flat_diff[0]": "通道差异平坦度幅频波动 (dB)",
    "snr_pinv": "破零算法正则化 SNR (dB)", "zf_flag": "BF 矩阵破零 (ZF/MRT)",
    "dis_diff_ratio": "失真相关度",
}

AB_SPEC = {  # A/B 遍历键 -> 参数定位 spec（与注册表 a/b 一致；("n_ant",) 为三键映射）
    "n_port": ("MIMO", "n_port", "n_port"),
    "n_ant": ("n_ant",),
    "nois_snr": ("TRANS", "nois_snr", "nois_snr"),
    "cfr_gate": ("TRANS", "cfr_gate", "cfr_gate"),
    "dis_snr": ("TRANS", "dis_snr", "dis_snr"),
    "dis_diff_ratio": ("TRANS", "dis_diff_ratio", "dis_diff_ratio"),
    "nbit_phy": ("OFDM", "nbit_phy", "nbit_phy"),
    "nbit_trans": ("TRANS", "nbit_trans", "nbit_trans"),
    "flat_same[0]": ("TRANS", "flat_same", 0, "flat_same[0]"),
    "flat_diff[0]": ("TRANS", "flat_diff", 0, "flat_diff[0]"),
    "snr_pinv": ("MIMO", "snr_pinv", "snr_pinv"),
    "zf_flag": ("MIMO", "zf_flag", "zf_flag"),
}


def _fmt_val(v):
    """把遍历值格式化为紧凑字符串（bool 原样，整数去小数点，None 为 -）。"""
    if v is None:
        return "-"
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return f"{v:.1f}"


def _tag(param_label, v):
    """由参数标签与取值生成组合短名片段。"""
    return f"{_TAG_PREFIX.get(param_label, param_label)}{_fmt_val(v)}"


def _se(snr: float, evm: float):
    """按字面格式输出 SNR/EVM，例如 35.21/1.74；SNR=inf 显示 inf/0.00。"""
    if snr is None or (isinstance(snr, float) and np.isinf(snr)):
        return "inf/0.00"
    return f"{snr:.2f}/{evm:.2f}"


def _se1(snr: float, evm: float):
    """按字面格式输出 SNR/EVM（1 位小数），例如 35.2/1.7；SNR=inf 显示 inf/0.0。"""
    if snr is None or (isinstance(snr, float) and np.isinf(snr)):
        return "inf/0.0"
    return f"{snr:.1f}/{evm:.1f}"


def _evm_snr(stage: np.ndarray, ref: np.ndarray):
    """第 0 点对齐（不做事后时延估计），直接计算 EVM(%) 与 SNR(dB)。"""
    n = min(len(stage), len(ref))
    x, y = stage[:n], ref[:n]
    gain = np.vdot(y, x) / np.vdot(y, y)
    err = x - gain * y
    evm = np.sqrt(np.mean(np.abs(err) ** 2) / np.mean(np.abs(gain * y) ** 2)) * 100
    snr = -20 * np.log10(evm / 100) if evm > 0 else np.inf
    return evm, snr


def _snr_from_evm(evm: np.ndarray):
    """由 EVM(%) 折算 SNR(dB)，EVM=0 时返回 inf。"""
    evm = np.asarray(evm, dtype=float)
    snr = np.full_like(evm, np.inf)
    pos = evm > 0
    snr[pos] = -20 * np.log10(evm[pos] / 100)
    return snr


def _evm_from_snr(snr: float):
    """由 SNR(dB) 折算 EVM(%)。"""
    if np.isinf(snr):
        return 0.0
    return 100 * 10 ** (-snr / 20)


# region 链路执行
def _cfr_channel(args):
    """供进程池调用的单通道 CFR（确定性，结果与串行一致）。

    Args:
        args (tuple): (通道序号, 信号, CPG 滤波器, 门限)。

    Returns:
        tuple: (通道序号, 削峰并取整后的信号)。

    Author: 戴征坚
    """
    i, s, cpg_fil, gate = args
    out, _ = csdlib.cfr(s, cpg_fil, gate)
    return i, np.round(out)


def _dif_cfr_par(trans: dict, dif1: np.ndarray, pool):
    """按 trans 参数做 CFR；pool 非 None 时多进程并行逐通道削峰。

    Args:
        trans (dict): 传导通道参数，含 cfr_gate、pwr_trans、fs、bw、up0。
        dif1 (ndarray): up0 插值后的信号 [n_ch, N]。
        pool (ProcessPoolExecutor | None): 进程池；None 表示串行。

    Returns:
        dif_cfr (ndarray): 削峰后信号 [n_ch, N]。

    Author: 戴征坚
    """
    if trans["cfr_gate"] > -1:  # 门限高于 -1 dB 视为关闭 CFR
        return dif1.copy()
    cpg_fil = csdlib.gen_cpf_fil(trans["fs"] * int(trans["up0"]), [trans["bw"]], [0], [0])
    gates = [np.sqrt(np.mean(np.abs(dif1[i]) ** 2)) * 10 ** ((trans["cfr_gate"] - trans["pwr_trans"]) / 20)
             for i in range(dif1.shape[0])]
    dif_cfr = np.zeros_like(dif1)
    if pool is None:
        for i in range(dif1.shape[0]):
            out, _ = csdlib.cfr(dif1[i], cpg_fil, gates[i])
            dif_cfr[i] = np.round(out)
    else:
        tasks = [(i, dif1[i], cpg_fil, gates[i]) for i in range(dif1.shape[0])]
        for i, out in pool.map(_cfr_channel, tasks):
            dif_cfr[i] = out
    return dif_cfr


def _dif_dl(trans: dict, time_baseband: np.ndarray, pool):
    """下行数字中频：串行时直接复用 vaau_lib.dif_dl，多进程时仅并行 CFR。

    Args:
        trans (dict): 传导通道参数（须已由 global_para_pro 同步 nbit_phy/pwr_phy）。
        time_baseband (ndarray): 基带输入 [n_ch, N]。
        pool (ProcessPoolExecutor | None): CFR 并行进程池。

    Returns:
        dif, dif_cfr, dif1, dif_rcf, dif0, dif00 (tuple[ndarray]): 与 vaau_lib.dif_dl 一致。

    Note:
        pool 为 None 时直接调用库实现，避免复制代码与库漂移；
        pool 非 None 时走本地实现，仅 CFR 并行，RCF 统一由 vaau_lib.rcf_fir 提供。

    Author: 戴征坚
    """
    if pool is None:  # 串行路径完全复用库实现
        return vlib.dif_dl(trans, time_baseband)
    s = np.atleast_2d(time_baseband)
    up0, up1 = int(trans["up0"]), int(trans["up1"])
    gain = 2 ** (trans["nbit_trans"] - trans["nbit_phy"]) * 10 ** ((trans["pwr_trans"] - trans["pwr_phy"]) / 20)
    dif00 = s * gain  # 未定点化（保留精度）信号
    dif0 = np.round(dif00)  # 定点化（含量化损失）信号
    h_rcf = vlib.rcf_fir(trans)  # RCF 设计统一由库提供，避免参数漂移
    dif_rcf = np.round(np.array([np.convolve(row, h_rcf, "same") for row in dif0]))  # RCF 成形并取整
    dif1 = np.round(np.array([mdlib.resamp(row, up0, 1) for row in dif_rcf]))  # up0 插值并取整
    dif_cfr = _dif_cfr_par(trans, dif1, pool)  # CFR 削峰
    dif = np.round(np.array([mdlib.resamp(row, up1, 1) for row in dif_cfr]))  # up1 插值并取整
    return dif, dif_cfr, dif1, dif_rcf, dif0, dif00


def dir_idx(n_port: int):
    """返回流数对应的方向池索引：2→[0,4]，4→[0,2,4,6]，其他→前 n_port 个。

    Args:
        n_port (int): 流数。

    Returns:
        idx (list[int]): 方向池索引列表。

    Author: 戴征坚
    """
    n = int(n_port)
    if n == 2:
        return [0, 4]
    if n == 4:
        return [0, 2, 4, 6]
    return list(range(n))


def avg_recs(reps: list):
    """把多次随机仿真的指标记录取平均（数组逐元素、标量算术平均，其余取第 1 次）。

    Args:
        reps (list): 同一组合点的多次指标记录。

    Returns:
        rec (dict): 平均后的指标记录。

    Author: 戴征坚
    """
    arr = ("pwr_ch", "snr_ch", "evm_ch", "ue_evm", "ue_snr", "th_evm", "th_snr",
           "c_db", "par_in", "par_out", "r_ant")
    val = ("evm_avg", "snr_avg", "ue_evm_avg", "ue_snr_avg", "th_evm_avg",
           "th_snr_avg", "pwr_avg")
    out = {}
    for key, v in reps[0].items():
        if key in arr:
            out[key] = np.mean(np.array([r[key] for r in reps]), axis=0)
        elif key in val:
            out[key] = float(np.mean([r[key] for r in reps]))
        else:  # n_port/n_ant/ant/bf_* 等非随机量，取第 1 次
            out[key] = v
    return out


def _apply_param(cfg: dict, spec: tuple, value):
    """把 A/B 遍历值写入配置字典。

    Args:
        cfg (dict): 深拷贝后的 BASELINE，含 OFDM/MIMO/TRANS 三键。
        spec (tuple): 参数定位，(类别, 键名, 显示名)、("n_ant",) 或
            (类别, 键名, 索引, 显示名)（索引参数如 flat_same[0]）。
        value: 遍历取值。

    Author: 戴征坚
    """
    if spec[0] == "n_ant":  # n_ant 三键映射
        n_row, n_col, n_sub_row = N_ANT_MAP[int(value)]
        cfg["MIMO"].update(n_row=n_row, n_col=n_col, n_sub_row=n_sub_row)
        return
    cat, key = spec[0], spec[1]
    if key == "n_port":  # 端口数扫描时按方向池截取 theta/phi
        cfg["MIMO"]["n_port"] = int(value)
        if not cfg["MIMO"].get("rand_dir", False):
            idx = dir_idx(int(value))
            cfg["MIMO"]["theta"] = [DIR_POOL[i][0] for i in idx]
            cfg["MIMO"]["phi"] = [DIR_POOL[i][1] for i in idx]
        return
    if len(spec) >= 4 and isinstance(spec[2], int):  # 索引参数（flat_same[0] 等）
        cfg[cat][key][spec[2]] = value
    else:
        cfg[cat][key] = value


def _apply_fixed(cfg: dict, fixed: dict):
    """应用用例固定覆盖参数（深拷贝到每个组合）。

    Args:
        cfg (dict): 深拷贝后的 BASELINE。
        fixed (dict): 形如 {"MIMO": {...}, "TRANS": {...}, "OFDM": {...}}。

    Author: 戴征坚
    """
    for cat, overrides in fixed.items():
        for key, value in overrides.items():
            cfg[cat][key] = value


def _apply_ab_override(case: dict, tag: str, ab_str: str):
    """按 GUI 参数 A/B 覆盖改写 case 的遍历参数与取值（原地修改）。

    Args:
        case (dict): 用例注册表条目，a/b/a_values/b_values 被覆盖。
        tag (str): "a" 或 "b"。
        ab_str (str): "键=值1,值2,..."（键来自 GUI 的 SCAN_PARAMS 内部键名）。

    Raises:
        ValueError: 键不支持或取值含非数值项时抛出（由调用方转为报错提示）。

    Author: 戴征坚
    """
    key, _, vals = ab_str.partition("=")
    key = key.strip()
    items = [v.strip() for v in vals.split(",") if v.strip()]
    if not items:
        raise ValueError(f"A/B 覆盖取值不能为空：{ab_str}")
    if key not in AB_SPEC:
        raise ValueError(f"A/B 覆盖参数不支持：{key}")
    if key == "zf_flag":
        values = [v.lower() in ("true", "1", "yes", "y", "是") for v in items]
    else:
        try:
            values = [int(v) for v in items]
        except ValueError:
            try:
                values = [float(v) for v in items]
            except ValueError:
                raise ValueError(f"A/B 取值 {vals} 含非数值项")
    case[tag] = AB_SPEC[key]
    case[f"{tag}_values"] = values


def run_one_combo(cfg: dict, pool):
    """执行一次完整链路并计算指标。

    Args:
        cfg (dict): 已应用固定与 A/B 参数、未做全局处理的 BASELINE 深拷贝。
        pool (ProcessPoolExecutor | None): CFR 并行进程池。

    Returns:
        rec (dict): 指标记录，含逐通道功率/SNR/EVM、UE/理论 EVM、干扰矩阵、平均量等。

    Author: 戴征坚
    """
    OFDM, MIMO, TRANS = vlib.global_para_pro(cfg["OFDM"], cfg["MIMO"], cfg["TRANS"])
    lut_same = vlib.lut_memoryless(TRANS["dis_snr"])  # 本次仿真通道间共同失真特性表格
    with contextlib.redirect_stdout(io.StringIO()):  # 抑制 dLib 内部打印
        grid, _, grid_ideal = vlib.bit_qam_remap(OFDM, MIMO["n_port"], ideal_out=True)
        _, time_baseband, w = vlib.bf_lowphy(OFDM, MIMO, grid)
        ant = mmdlib.ant_config(n_row=MIMO["n_row"], n_sub_row=MIMO["n_sub_row"],
                                n_col=MIMO["n_col"], n_polar=MIMO["n_polar"],
                                freq=OFDM["freq"], dx_wave=MIMO["dx_wave"], dy_wave=MIMO["dy_wave"])
        C = vlib.bf_interference(ant, MIMO, w)
        dif, dif_cfr, dif1, dif_rcf, dif0, dif00 = _dif_dl(TRANS, time_baseband, pool)
        dif_pa = np.array([vlib.memoryless_pa(dif[i], TRANS["dis_snr"], TRANS["dis_diff_ratio"],
                                             TRANS["nbit_trans"], TRANS["pwr_trans"], lut_same)
                           for i in range(dif.shape[0])])
        dif_noi = np.array([mdlib.awgn(dif_pa[i], TRANS["nois_snr"]) for i in range(dif_pa.shape[0])])
        dif_noi = np.round(dif_noi)  # 加噪后取整（与 full_chain_simu 一致）
        dif_flat = vlib.hw_flat(TRANS, dif_noi)
        _, ue_evm, _, _ = vlib.ue_recv(OFDM, MIMO, TRANS, dif_flat, grid_ideal)  # 理想星座作参考，含量化误差

    n_ch = dif.shape[0]
    n_port = MIMO["n_port"]
    tb_cov = time_baseband[:, :min(16384, time_baseband.shape[1])]  # 限点数，控制协方差开销
    r_ant = tb_cov @ tb_cov.conj().T / tb_cov.shape[1]  # 天线协方差（空间功率热图用）
    full_trans = 2 ** (TRANS["nbit_trans"] - 1)
    pwr_ch = 10 * np.log10(np.mean(np.abs(dif) ** 2, axis=1) / full_trans ** 2)  # 逐通道功率 dBFS
    up_total = int(TRANS["up0"]) * int(TRANS["up1"])
    dif_flat_dec = np.array([mdlib.resamp(dif_flat[i], 1, up_total) for i in range(n_ch)])  # 滤波后抽取（与 UE DDC 一致）
    evm_ch = np.zeros(n_ch)
    snr_ch = np.zeros(n_ch)
    for i in range(n_ch):  # dif00（未定点化理想参考）→dif_flat 通道 EVM/SNR
        evm_ch[i], snr_ch[i] = _evm_snr(dif_flat_dec[i], dif00[i])
    ue_snr = _snr_from_evm(ue_evm)
    c_norm = C / np.diag(C)[:, None]
    th_off = c_norm - np.diag(np.diag(c_norm))
    th_evm = np.sqrt(np.sum(np.abs(th_off) ** 2, axis=1)) * 100  # 理论流间干扰 EVM
    th_snr = _snr_from_evm(th_evm)
    c_db = 20 * np.log10(np.abs(c_norm) + np.finfo(float).eps)
    np.fill_diagonal(c_db, 0.0)

    pwr_avg = 10 * np.log10(np.mean(10 ** (pwr_ch / 10)))  # 线性平均功率 dBFS
    snr_avg = float(np.mean(snr_ch))  # 通道平均 SNR（dB 算术平均）
    ue_snr_avg = float(np.mean(ue_snr))
    th_snr_avg = float(np.mean(th_snr)) if n_port > 1 else np.inf
    return {
        "n_port": n_port, "n_ant": n_ch,
        "pwr_ch": pwr_ch, "snr_ch": snr_ch, "evm_ch": evm_ch,
        "ue_evm": np.asarray(ue_evm), "ue_snr": ue_snr,
        "th_evm": th_evm, "th_snr": th_snr, "c_db": c_db,
        "pwr_avg": pwr_avg, "snr_avg": snr_avg,
        "evm_avg": _evm_from_snr(snr_avg),
        "ue_evm_avg": _evm_from_snr(ue_snr_avg), "ue_snr_avg": ue_snr_avg,
        "th_evm_avg": _evm_from_snr(th_snr_avg) if not np.isinf(th_snr_avg) else 0.0,
        "th_snr_avg": th_snr_avg,
        "par_in": 20 * np.log10(np.max(np.abs(dif1), axis=1)
                                / np.sqrt(np.mean(np.abs(dif1) ** 2, axis=1))),
        "par_out": 20 * np.log10(np.max(np.abs(dif_cfr), axis=1)
                                 / np.sqrt(np.mean(np.abs(dif_cfr) ** 2, axis=1))),
        "ant": ant, "r_ant": r_ant,
        "bf_theta": list(MIMO["theta"]), "bf_phi": list(MIMO["phi"]),
    }
# endregion

# region 报告工具
def _out(line: str, md):
    """同时输出到控制台与 md 文件。"""
    print(line)
    if md is not None:
        md.write(line + "\n")


def _table(md, title: str, headers: list, rows: list, caption: bool = True):
    """以 Markdown 表格形式输出（caption=True 时表头前加居中蓝色黑体“表格说明：”）。"""
    if caption:
        _out(f'\n<div style="text-align:center; font-family:SimHei; color:#1e88e5; '
             f'font-size:1em; font-weight:bold;">表格说明：{title}</div>', md)
    else:
        _out("", md)  # 空行，保证表格独立成段
    _out("| " + " | ".join(str(h) for h in headers) + " |", md)
    _out("|" + "|".join(["---"] * len(headers)) + "|", md)
    for row in rows:
        _out("| " + " | ".join(str(c) for c in row) + " |", md)


def _two_col_table(md, title: str, headers: list, rows: list, caption: bool = True):
    """4 列紧凑表格：两对键值一行（清单 7.3）。"""
    _table(md, title, headers, rows, caption=caption)


def _md_open(path: Path):
    """以 md 文件覆盖写方式头。"""
    md = open(path, "w", encoding="utf-8")
    md.write("<style>\n")
    md.write("table th, table td { text-transform: none !important; }\n")
    md.write("p { text-indent: 2em; }\n")
    md.write("</style>\n\n")
    return md


TOOL_NAME = "vAAU全链路仿真工具 V1.3版本"  # 与 GUI 帮助页显示的工具名/版本一致


def iter_free_paths(path: Path):
    """依次给出候选输出路径：原名、原名_1、原名_2……

    Args:
        path (Path): 目标文件路径。

    Yields:
        Path: 候选路径（调用方逐个尝试写入）。

    Author: 戴征坚
    """
    yield path
    for i in range(1, 1000):
        yield path.with_name(f"{path.stem}_{i}{path.suffix}")


def temp_report_path(case_dir: Path):
    """生成中间 Markdown 的临时路径，避免与已打开的正式 .md 冲突。"""
    return Path(case_dir) / f".report_{os.getpid()}_{time.time_ns()}.md"


def italic_font_path():
    """返回黑体合成斜体字体路径（缺失时由 lib/simhei.ttf 水平错切生成并缓存到 temp/）。

    黑体没有斜体字重，xhtml2pdf 也不会自动倾斜，因此生成一份斜体字形供 PDF 标题使用。

    Returns:
        path (Path | None): 可用的斜体字体路径；源字体或 fontTools 不可用时返回 None。

    Author: 戴征坚
    """
    src = ROOT / "lib" / "simhei.ttf"
    dst = ROOT / "temp" / "simhei_italic.ttf"
    if not src.exists():
        return None
    if dst.exists() and dst.stat().st_mtime >= src.stat().st_mtime:
        return dst
    try:
        from fontTools.pens.transformPen import TransformPen
        from fontTools.pens.ttGlyphPen import TTGlyphPen
        from fontTools.ttLib import TTFont
    except ImportError:
        return dst if dst.exists() else None
    font = TTFont(str(src))
    glyph_set = font.getGlyphSet()
    glyf = font["glyf"]
    shear = (1, 0, 0.12, 1, 0, -0.12 * 350)  # 绕字面中部水平错切约 7°
    for name in font.getGlyphOrder():
        if name == ".notdef":
            continue
        pen = TTGlyphPen()
        glyph_set[name].draw(TransformPen(pen, shear))
        glyph = pen.glyph()
        glyph.recalcBounds(glyf)
        glyf[name] = glyph
    for rec in font["name"].names:
        if rec.nameID in (1, 4):
            rec.string = "SimHei Oblique"
        elif rec.nameID == 6:
            rec.string = "SimHei-Oblique"
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"simhei_italic_tmp_{os.getpid()}.ttf")
    font.save(str(tmp))
    os.replace(tmp, dst)
    return dst


def finalize_report(report_path: Path, case: dict):
    """统一优化报告：标题/作者、第 1 章结构、第 4 章编号、结尾说明。

    Args:
        report_path (Path): 生成的中间 Markdown 路径。
        case (dict): 用例注册表条目（使用 name、desc）。

    Returns:
        无（原地改写 report_path）。

    Author: 戴征坚
    """
    path = Path(report_path)
    lines = path.read_text(encoding="utf-8").splitlines()

    for i, line in enumerate(lines):  # 首行标题：居中、黑体、比其它标题大一号，但不作为标题元素
        if line.startswith("# "):
            lines[i] = (f'<div style="text-align:center; font-family:SimHei; '
                        f'font-size:1.8em; font-weight:bold;">{case["name"]}</div>')
            break
    for i, line in enumerate(lines):  # 作者栏：居中
        if line.startswith("> 作者："):
            lines[i] = f'<div style="text-align:center;">——基于 “{TOOL_NAME}” 进行仿真</div>'
            break

    i1 = next((i for i, l in enumerate(lines) if l.startswith("## 1.")), None)
    i2 = next((i for i, l in enumerate(lines) if l.startswith("## 2.")), None)
    if i1 is not None and i2 is not None:  # 第 1 章：1.1 目标 / 1.2 默认效果 / 1.3 其他说明
        target = ""
        j = next((k for k in range(i1, i2) if lines[k].strip() == "### 目标"), None)
        if j is not None:
            buf = []
            for line in lines[j + 1:i2]:
                if line.startswith("### "):
                    break
                if line.strip():
                    buf.append(line.strip())
            target = "\n\n".join(buf)
        target = target or case.get("desc", "")
        lines[i1:i2] = [
            "## 1. 测试用例说明", "",
            "### 1.1 测试目标", "",
            *[ln for ln in target.splitlines() if ln.strip()], "",
            f"### 1.2 {case.get('sec12_title', '默认参数的测试效果')}", "",
            *case.get("sec12_items", [
                "1. 默认参数 AAU 链路无失真，通道 EVM 约 0.8%（SNR > 41dB）。"
                "即：数字位宽足够，CFR、DPD 旁路，硬件链路理想，AC 残差为 0",
                "2. 无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            ]), "",
            "### 1.3 其他说明", "",
            "1. 通道只有计算得到的SNR值，EVM是根据SNR折算得到；",
            "2. UE只有星座图解调EVM值，SNR值是根据EVM折算得到",
            "3. 这两者白噪声下理论等价，但是统计中存在偏差，但结果和趋势可以作为有效的特性参考。",
            "4. 当前仿真的具体参数设置见4.1节",
            "5. 仿真的细节数据见4.2节",
            "6. 有问题请联系软件作者：戴征坚 10038251", "",
        ]

    i4 = next((i for i, l in enumerate(lines) if l.startswith("## 4.")), None)
    if i4 is not None:  # 第 4 章：明细从 4.2 起，删除“流方向池”节
        j = next((k for k in range(i4, len(lines))
                  if lines[k].startswith("### 4.2") and "流方向池" in lines[k]), None)
        if j is not None:
            k = j + 1
            while k < len(lines) and not lines[k].startswith("### ") and not lines[k].startswith("## "):
                k += 1
            del lines[j:k]
        for idx in range(i4, len(lines)):
            m = re.match(r"^### 4\.(\d+)(.*)$", lines[idx])
            if m and int(m.group(1)) >= 3:
                lines[idx] = f"### 4.{int(m.group(1)) - 1}{m.group(2)}"
        if not any(lines[k].startswith("### 4.2") for k in range(i4, len(lines))):
            lines += ["", "### 4.2 数据明细", "", "本用例无逐点明细数据。"]

    out = []
    for line in lines:  # 带编号的正文改为普通段落并单独成段，便于统一首行缩进
        m = re.match(r"^(\d+)\.\s+(.*)$", line)
        if m and not line.startswith(("#", "|", ">", "<", " ")):
            out += [f"{m.group(1)}\\. {m.group(2)}", ""]
        else:
            out.append(line)
    lines = out

    path.write_text("\n".join(lines), encoding="utf-8")


def emit_reports(report_path: Path, case_dir: Path, base_name: str, want_pdf: bool,
                 want_html: bool, want_md: bool, write_pdf, write_html):
    """按勾选格式输出报告，同名文件被占用时自动追加 _1、_2……

    Args:
        report_path (Path): 已生成的中间 Markdown。
        case_dir (Path): 输出目录。
        base_name (str): 报告文件名（不含扩展名）。
        want_pdf (bool): 是否生成 PDF。
        want_html (bool): 是否生成 HTML。
        want_md (bool): 是否保留 Markdown。
        write_pdf (callable): 生成 PDF 的函数。
        write_html (callable): 生成 HTML 的函数。

    Returns:
        outs (list[str]): 实际生成的文件名列表。

    Author: 戴征坚
    """
    outs = []
    text = Path(report_path).read_text(encoding="utf-8")

    def _write_with_retry(target: Path, writer):
        """逐个候选路径尝试写入；被占用时自动换 _1、_2……"""
        last = None
        for cand in iter_free_paths(Path(target)):
            try:
                writer(cand)
                outs.append(cand.name)
                return
            except OSError as e:
                last = e
        if last is not None:
            raise last

    if want_pdf:
        _write_with_retry(Path(case_dir) / f"{base_name}.pdf",
                          lambda p: write_pdf(Path(report_path), p))
    if want_html:
        _write_with_retry(Path(case_dir) / f"{base_name}.html",
                          lambda p: write_html(Path(report_path), p))
    if want_md:
        _write_with_retry(Path(case_dir) / f"{base_name}.md",
                          lambda p: p.write_text(text, encoding="utf-8"))
    return outs
# endregion

# region 参数表
def _excluded_keys(a_spec, b_spec):
    """返回应从固定参数表排除的变化参数键集合 {类别: [键...]}。

    Args:
        a_spec (tuple | None): A 参数定位。
        b_spec (tuple | None): B 参数定位。

    Returns:
        out (dict): {类别: [键...]}；n_ant 展开为 n_row/n_col/n_sub_row，
            n_port 展开为 n_port/theta/phi，索引参数（flat_same[0] 等）取整键。

    Author: 戴征坚
    """
    out = {}
    for spec in (a_spec, b_spec):
        if not spec:
            continue
        if spec[0] == "n_ant":
            out.setdefault("MIMO", []).extend(["n_row", "n_col", "n_sub_row"])
        elif spec[1] == "n_port":
            out.setdefault("MIMO", []).extend(["n_port", "theta", "phi"])
        else:
            out.setdefault(spec[0], []).append(spec[1])
    return out


def _rand_or_pinv(case, a_spec, b_spec):
    """判断用例是否涉及随机方位或破零/pinv 变化。

    这类用例的方向不由方向池保证，报告中不写"信道正交，流间干扰 < -50dB"说明。

    Args:
        case (dict): 用例注册表条目。
        a_spec (tuple | None): A 参数定位。
        b_spec (tuple | None): B 参数定位。

    Returns:
        flag (bool): True 表示涉及随机方位或破零/pinv 变化。

    Author: 戴征坚
    """
    if case["fixed"].get("MIMO", {}).get("rand_dir", False):
        return True
    labels = []
    for spec in (a_spec, b_spec):
        if not spec:
            continue
        labels.append(spec[3] if len(spec) == 4 else spec[2])
    return bool(set(labels) & {"rand_dir", "snr_pinv", "zf_flag"})


def _fixed_param_table(md, cfg, excluded=None):
    """固定参数表：中文说明 + 值，不含变化参数（清单 3.3.2）。"""
    excluded = excluded or {}
    pairs = []
    for cat in ("OFDM", "MIMO", "TRANS"):
        for key in _CN_DESC[cat]:
            if key in excluded.get(cat, []) or key not in cfg[cat]:
                continue
            pairs.append((_CN_DESC[cat][key], cfg[cat][key]))
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else ("", "")
        rows.append([left[0], _fmt_cfg_val(left[1]), right[0], _fmt_cfg_val(right[1])])
    _two_col_table(md, "固定参数", ["参数", "值", "参数", "值"], rows, caption=False)


def _fmt_cfg_val(v):
    """把配置值格式化为字符串（列表用行内代码）。"""
    if isinstance(v, (list, tuple)):
        return "`" + str(list(v)) + "`"
    if isinstance(v, np.ndarray):
        return "`" + str(v.tolist()) + "`"
    if isinstance(v, bool):
        return "`" + str(v) + "`"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return f"{float(v):g}"
    return str(v)


def _scan_param_table(md, case, a_label, a_values, b_label, b_values, n_rand):
    """遍历参数说明：内外循环中文说明 + 遍历值（清单 3.3.3）。"""
    total = len(a_values) * (len(b_values) if b_values else 1) * n_rand
    a_cn = _AB_CN.get(a_label, a_label)
    b_cn = _AB_CN.get(b_label, b_label) if b_label else "-"
    rows = [
        ["A（外循环）", a_cn, ", ".join(str(v) for v in a_values)],
        ["B（内循环）", b_cn, ", ".join(str(v) for v in b_values) if b_values else "-"],
        ["循环次数", "-", f"{total} 点"],
    ]
    _two_col_table(md, "遍历参数", ["角色", "中文说明", "遍历值"], rows)
    if a_label == "n_ant" or b_label == "n_ant":
        _two_col_table(md, "n_ant 阵列映射",
                       ["n_ant", "n_row", "n_col", "n_sub_row"],
                       [[k, v[0], v[1], v[2]] for k, v in N_ANT_MAP.items()])
    if a_label == "n_port" or b_label == "n_port":
        _two_col_table(md, "n_port 方向池",
                       ["索引", "theta(度)", "phi(度)", ""],
                       [[i, d[0], d[1], ""] for i, d in enumerate(DIR_POOL)])
# endregion

# region 明细与 CSV
def _write_detail(md, combo_name, rec, trans):
    """写单个组合的明细（清单 7.5）。"""
    n_port = rec["n_port"]
    _out(f"\n### 数据明细：{combo_name}", md)

    c_db = rec["c_db"]
    _table(md, "流间干扰矩阵(dB)", ["流"] + [f"流{j}" for j in range(n_port)],
           [[f"流{i}"] + [f"{c_db[i, j]:.1f}" for j in range(n_port)] for i in range(n_port)])

    # 通道明细：每 4 个通道一行块（4 组三列）
    ch = rec["pwr_ch"]
    n_ch = len(ch)
    headers = []
    for k in range(4):
        headers += ["通道", "功率", "SNR/EVM"]
    rows = []
    for start in range(0, n_ch, 4):
        block = []
        for k in range(start, min(start + 4, n_ch)):
            block += [f"ch{k}", f"{rec['pwr_ch'][k]:.1f}", _se1(rec['snr_ch'][k], rec['evm_ch'][k])]
        for _ in range(len(headers) // 3 - len(block) // 3):
            block += ["", "", ""]
        rows.append(block)
    avg_row = ["平均", f"{rec['pwr_avg']:.1f}", _se1(rec['snr_avg'], rec['evm_avg'])]
    for _ in range(3):
        avg_row += ["", "", ""]
    rows.append(avg_row)
    _table(md, "通道明细（功率：dBFS，SNR：dB，EVM：%）", headers, rows)
# endregion

# region 绘图
def plot_spatial_power(fig_dir: Path, rec: dict, fname: str = "spatial_power.png"):
    """绘制波束赋形后空间功率 2D 热图（既定方位以 X 标记）。

    空间功率按 aᵀ·R·a* 计算（R 为天线协方差），在 theta/phi 平面扫描。

    Args:
        fig_dir (Path): 图片目录。
        rec (dict): 指标记录（需含 ant/r_ant/bf_theta/bf_phi）。
        fname (str): 输出图片文件名。

    Returns:
        fig (tuple[str, str] | None): (文件名, 中文说明)；缺少数据时返回 None。

    Author: 戴征坚
    """
    ant, r_ant = rec.get("ant"), rec.get("r_ant")
    if ant is None or r_ant is None:
        return None
    bf_phi = np.atleast_1d(np.asarray(rec.get("bf_phi", []), dtype=float))  # 预置方位
    bf_theta = np.atleast_1d(np.asarray(rec.get("bf_theta", []), dtype=float))
    p_lim = min(180.0, max(60.0, np.ceil(np.max(np.abs(bf_phi)) / 2.0) * 2.0)) if bf_phi.size else 60.0
    t_lim = min(90.0, max(60.0, np.ceil(np.max(np.abs(bf_theta)) / 2.0) * 2.0)) if bf_theta.size else 60.0
    phi = np.arange(-p_lim, p_lim + 1e-9, 2.0)  # 扫描范围覆盖全部预置方位，避免超出后留白
    theta = np.arange(-t_lim, t_lim + 1e-9, 2.0)
    phi_g, theta_g = np.meshgrid(phi, theta)
    a_all = mmdlib._steer(ant, np.deg2rad(theta_g.ravel()), np.deg2rad(phi_g.ravel()))
    pwr = np.sum((a_all @ r_ant) * a_all.conj(), axis=1).real.reshape(theta_g.shape)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    mesh = ax.pcolormesh(phi, theta, pwr, shading="auto", cmap="jet")
    ax.set_xlabel("phi (deg)"), ax.set_ylabel("theta (deg)")
    ax.set_title("波束赋形后空间功率 2D 热图")
    ax.scatter(bf_phi, bf_theta, s=90, marker="x", color="k", linewidths=2.0, label="预置方向")
    ax.legend(loc="upper right")
    fig.colorbar(mesh, ax=ax, label="空间功率（线性）")
    fig.tight_layout()
    fig.savefig(fig_dir / fname, dpi=150)
    plt.close(fig)
    return (fname, "波束赋形后空间功率 2D 热图（既定方位）")


def _plot_scan_one(path: Path, xs: list, recs_1d: list, title, x_title: str,
                   ylabel: str, data_key: str, logy: bool):
    """绘制单幅扫描趋势图：通道平均 + 各 UE + 各理论流（清单 4.5）。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值。
        recs_1d (list): 沿横轴方向的指标记录一维列表。
        title (str | None): 图标题；None 表示不设。
        x_title (str): 横轴说明。
        ylabel (str): 纵轴说明。
        data_key (str): evm/snr。
        logy (bool): 是否对数纵轴。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    clip = (lambda y: np.clip(y, 1e-3, None)) if logy else (lambda y: np.clip(y, -10, 200))

    def curve(y, *args, **kw):
        ax.plot(xs, clip(y), *args, **kw)

    n_port = recs_1d[0]["n_port"]
    curve([r[f"{data_key}_avg"] for r in recs_1d], "k--", label="通道平均")
    for i in range(n_port):
        curve([r[f"ue_{data_key}"][i] for r in recs_1d], "-", label=f"UE{i}")
        curve([r[f"th_{data_key}"][i] for r in recs_1d], ":", label=f"理论流{i}")
    ax.set_xlabel(x_title), ax.set_ylabel(ylabel)
    ax.grid(True, which="both"), ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_scan(fig_dir: Path, a_label: str, a_values: list,
               b_label: str, b_values: list, recs: list):
    """逐幅绘制 EVM/SNR 趋势图，返回 (文件名, 中文说明) 列表（清单 4.5）。

    有 B 时每个 A 取值单独两幅（evm/snr）；无 B 时各一幅。recs[iA][iB]。

    Args:
        fig_dir (Path): 图片目录。
        a_label (str): A 参数显示名。
        a_values (list): A 取值。
        b_label (str): B 参数显示名；None 表示无 B。
        b_values (list): B 取值；None 表示无 B。
        recs (list): 指标记录二维列表 [iA][iB]。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表。

    Author: 戴征坚
    """
    n_a = len(a_values)
    has_b = b_values is not None
    a_cn = _AB_CN.get(a_label, a_label)
    b_cn = _AB_CN.get(b_label, b_label) if b_label else None
    x_title = b_cn if has_b else a_cn
    figs = []

    if has_b:
        for iA in range(n_a):
            a_txt = f"{a_cn}={a_values[iA]}"
            evm_f = f"evm_{_tag(a_label, a_values[iA])}.png"
            _plot_scan_one(fig_dir / evm_f, b_values, recs[iA], a_txt, x_title,
                           "EVM×100 (%)", "evm", False)
            figs.append((evm_f, f"{a_txt}：各流 UE EVM(%) 随{b_cn}的变化"))
            snr_f = f"snr_{_tag(a_label, a_values[iA])}.png"
            _plot_scan_one(fig_dir / snr_f, b_values, recs[iA], a_txt, x_title,
                           "SNR (dB)", "snr", False)
            figs.append((snr_f, f"{a_txt}：各流 SNR(dB) 随{b_cn}的变化"))
    else:
        _plot_scan_one(fig_dir / "evm.png", a_values,
                       [recs[iA][0] for iA in range(n_a)], None, x_title,
                       "EVM×100 (%)", "evm", False)
        figs.append(("evm.png", f"各流 UE EVM(%) 随{a_cn}的变化"))
        _plot_scan_one(fig_dir / "snr.png", a_values,
                       [recs[iA][0] for iA in range(n_a)], None, x_title,
                       "SNR (dB)", "snr", False)
        figs.append(("snr.png", f"各流 SNR(dB) 随{a_cn}的变化"))
    return figs


# endregion

# region 结论
def _trend(xs: list, ys: list):
    """判断序列单调趋势（整体单调性）。"""
    d = np.diff(ys)
    if np.all(d >= -1e-9):
        return "下降（或持平）"
    if np.all(d <= 1e-9):
        return "上升（或持平）"
    return "非单调"


def _conclusions_scan(case, a_label, a_values, b_label, b_values, recs, trans):
    """生成扫描用例的结论与异常（清单 7.2.7/7.2.8）。"""
    n_a = len(a_values)
    n_b = len(b_values) if b_values else 1
    a_cn = _AB_CN.get(a_label, a_label)
    b_cn = _AB_CN.get(b_label, b_label) if b_label else None
    if a_label == "-" and b_values is None:  # 单点用例
        rec = recs[0][0]
        lines = [
            f"基线单点：`dif` 平均功率 {rec['pwr_avg']:.1f} dBFS"
            f"（目标 {trans['pwr_trans']:.1f} dBFS）；",
            f"通道平均 {_se(rec['snr_avg'], rec['evm_avg'])}；"
            f"UE 平均 {_se(rec['ue_snr_avg'], rec['ue_evm_avg'])}；"
            f"理论平均 {_se(rec['th_snr_avg'], rec['th_evm_avg'])}。",
            f"指标口径冻结：通道 EVM 由 SNR 折算，UE SNR 由 EVM 折算，"
            f"平均按 SNR(dB) 算术平均后折算 EVM。",
        ]
        anomalies = []
        for i in range(rec["n_port"]):
            if rec["ue_evm"][i] < rec["th_evm"][i] * 0.9:
                anomalies.append(f"UE{i} EVM {rec['ue_evm'][i]:.2f}% 低于理论 {rec['th_evm'][i]:.2f}%")
        return lines, anomalies, "BASELINE"
    lines = []
    if b_values:
        xs = b_values
        ch = [recs[0][iB]["evm_avg"] for iB in range(n_b)]
        lines.append(f"通道平均 EVM 随{b_cn}变化整体{_trend(xs, ch)}"
                     f"（首个 {a_cn}={a_values[0]}）。")
    else:
        xs = a_values
        ch = [recs[iA][0]["evm_avg"] for iA in range(n_a)]
        lines.append(f"通道平均 EVM 随{a_cn}变化整体{_trend(xs, ch)}。")

    ue_avgs = [recs[iA][iB]["ue_evm_avg"] for iA in range(n_a) for iB in range(n_b)]
    lines.append(f"UE 平均 EVM 范围 {min(ue_avgs):.2f}% ~ {max(ue_avgs):.2f}%。")
    worst = min(range(n_a * n_b), key=lambda k: -ue_avgs[k])
    iA, iB = worst // n_b, worst % n_b
    w_name = f"{a_cn}={a_values[iA]}"
    if b_values:
        w_name += f", {b_cn}={b_values[iB]}"
    lines.append(f"最差点：{w_name}（UE 平均 EVM {ue_avgs[worst]:.2f}%，"
                 f"通道平均 {_se(recs[iA][iB]['snr_avg'], recs[iA][iB]['evm_avg'])}）。")
    if abs(recs[iA][iB]["pwr_avg"] - trans["pwr_trans"]) > 1.0:
        lines.append(f"注意：最差点 `dif` 功率 {recs[iA][iB]['pwr_avg']:.2f} dBFS "
                     f"偏离目标 {trans['pwr_trans']:.1f} dBFS 超过 1 dB。")

    anomalies = []
    for iA in range(n_a):
        for iB in range(n_b):
            rec = recs[iA][iB]
            name = f"{a_cn}={a_values[iA]}" + (f", {b_cn}={b_values[iB]}" if b_values else "")
            for key in ("snr_avg", "ue_snr_avg", "pwr_avg"):
                v = rec[key]
                if v is not None and not np.isinf(v) and (np.isnan(v) or np.isinf(v)):
                    anomalies.append(f"{name}: {key}=NaN/Inf")
            for i in range(rec["n_port"]):  # UE 不优于理论极限（判据）
                if rec["ue_evm"][i] < rec["th_evm"][i] * 0.9:
                    anomalies.append(f"{name}: UE{i} EVM {rec['ue_evm'][i]:.2f}% "
                                     f"低于理论 {rec['th_evm'][i]:.2f}%")
    return lines, anomalies, w_name
# endregion

# region 用例执行
def _escape_item(text: str) -> str:
    """纯文本条目转义：去行内代码标记并转义 HTML 特殊字符（用于 div 内直接输出）。"""
    return (text.replace("`", "").replace("&", "&amp;")
            .replace("<", "&lt;").replace(">", "&gt;"))


def write_ch3(md, rec: dict, trans: dict, cfg: dict, data_items: list,
              skip_flat: bool = False, skip_intf: bool = False,
              nois_text: str | None = None, dpd_text: str | None = None,
              ac_text: str | None = None):
    """写第 3 章结论：3.1 数据分析说明 + 3.2 参数设置 + 数据结论（平推 base 格式）。

    Args:
        md (TextIO): 报告文件句柄。
        rec (dict): 指标记录（多点用例取代表点，用于干扰/峰均比与数据结论）。
        trans (dict): 叠加用例固定项后的 TRANS 配置。
        cfg (dict): 叠加用例固定项后的 BASELINE 配置。
        data_items (list[str]): 「数据结论」下的条目（含序号，逐条输出）。
        skip_flat (bool): 是否略去「通道平坦度特性」（平坦度为遍历变量时置 True）。
        skip_intf (bool): 是否略去「流间干扰」（用例本身研究流间干扰时置 True）。
        nois_text (str | None): 覆盖「通道的白噪声干扰信噪比」说明（如遍历区间）；
            None 时按 trans["nois_snr"] 自动生成。
        dpd_text (str | None): 覆盖「DPD特性」说明（如失真相关性遍历）；
            None 时按 trans["dis_snr"]/dis_diff_ratio 自动生成。
        ac_text (str | None): 覆盖「AC特性」说明（如 AC 残差遍历）；None 时按 mimo 自动生成。

    Author: 戴征坚
    """
    mimo = cfg["MIMO"]
    n_port = rec["n_port"]
    intf_max = (float(np.max(rec["c_db"][~np.eye(n_port, dtype=bool)]))
                if n_port > 1 else -np.inf)
    ue_keys = ("ue_theta", "ue_phi", "ue_tau", "ue_gain", "ue_phase", "ue_noi")
    ue_set = any(mimo.get(k) is not None for k in ue_keys)
    ac_par = [mimo.get("ac_gain_ant", 0.0), mimo.get("ac_phi_ant", 0.0),
              mimo.get("ac_gain_re", 0.0), mimo.get("ac_phi_re", 0.0)]
    flat_diff = trans["flat_diff"]
    par = float(np.mean(rec["par_in"]))

    nois = (nois_text if nois_text is not None else
            ("白噪声忽略" if trans["nois_snr"] > 46
             else f"通道白噪声信噪比 {trans['nois_snr']:g} dB"))
    intf = ("无流间干扰" if intf_max <= -46 else f"最大流间干扰值 {intf_max:.1f} dB")
    space = "非理想" if ue_set else "理想"
    cfr = ("未削峰" if trans["cfr_gate"] > -1 else f"峰均比 {par:.2f} dB")
    dpd = (dpd_text if dpd_text is not None else
           ("无功放失真" if trans["dis_snr"] >= 60 else
            f"DPD失真 SNR {trans['dis_snr']:g} dB，通道失真相关性 "
            f"{100 * (1 - trans['dis_diff_ratio']):.0f}%"))
    ac = (ac_text if ac_text is not None else
          ("无AC残差" if not any(ac_par) else
           f"天线间增益±{ac_par[0]:g} dB、相位±{ac_par[1]:g} 度；"
           f"RE级增益σ {ac_par[2]:g} dB、相位σ {ac_par[3]:g} 度"))
    flat = ("各通道平坦度理想" if abs(flat_diff[0]) < 1e-3 and abs(flat_diff[1]) < 1e-3
            else f"通道差异平坦度 幅频 {flat_diff[0]:g} dB、群时延 {flat_diff[1]:g} sample")

    _out("\n### 3.1 数据分析说明", md)
    _out("1. 分析硬件特性的影响，通常会将基带SNR、流间干扰、空口设置成理想信道，"
         "此时硬件的特性对业务影响是最直接、最准确、最敏感的", md)
    _out("2. 通道受限于实际的滤波器设计、数字中频处理等影响，平台仿真的极限 SNR约为 43dB"
         "（EVM 约为 0.7%），此时各个链路噪声趋近于白噪声，UE解调EVM能达到约 0.3%。"
         "实际仿真数据会有 > 5dB的OTA收益，因此：通道 SNR > 40dB（EVM<1%）的收益，"
         "实际系统是很难拿到的", md)
    _out("3. EVM和信噪比收益重点关注64QAM（8%）、256QAM（3.5%）和1024QAM（2.5%）"
         "的几个EVM指标临界门限。", md)
    _out("\n### 3.2 结论", md)
    _out("\n当前仿真主要参数设置：\n", md)
    params = [f"通道的白噪声干扰信噪比：{nois}", f"流间干扰：{intf}",
              f"空间信道：{space}", f"CFR特性：{cfr}", f"DPD特性：{dpd}",
              f"AC特性：{ac}", f"通道平坦度特性：{flat}"]
    if skip_intf:  # 用例本身研究流间干扰时，删去「流间干扰」条
        params.pop(1)
    if skip_flat:  # 平坦度为遍历变量时（如 flat_diff），删去「通道平坦度特性」条
        params.pop()
    for k, text in enumerate(params, 1):
        _out(f'<div style="margin-left:4em;">{k}. {text}</div>', md)
    _out("\n数据结论：\n", md)
    for item in data_items:
        _out(f'<div style="margin-left:4em;">{_escape_item(item)}</div>', md)


def run_seed() -> int:
    """取本次运行的种子基数（SEED_RANDOM 为真则纯随机并打印一次，否则用固定 SEED_BASE）。

    Returns:
        seed (int): 本次运行的种子基数（0 ~ 2^32-1）。

    Author: 戴征坚
    """
    global _RUN_SEED
    if not SEED_RANDOM:
        return SEED_BASE
    if _RUN_SEED is None:
        _RUN_SEED = int(np.random.SeedSequence().generate_state(1, dtype=np.uint32)[0])
        print(f"[seed] 本次随机种子 = {_RUN_SEED}"
              f"（复现：SEED_BASE = {_RUN_SEED}，SEED_RANDOM = False）", flush=True)
    return _RUN_SEED


def _run_scan_combs(case, jobs):
    """运行 A/B 双循环扫描组合，返回指标记录与 TRANS 配置（扫描类用例共用）。

    Args:
        case (dict): 用例注册表条目。
        jobs (int): 并行进程数。

    Returns:
        recs (list): 指标记录二维列表 [iA][iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    t0 = time.time()
    a_spec = case["a"]
    b_spec = case["b"]
    a_label = "n_ant" if a_spec and len(a_spec) == 1 else (
        (a_spec[3] if len(a_spec) == 4 else a_spec[2]) if a_spec else "-")
    b_label = (b_spec[3] if len(b_spec) == 4 else b_spec[2]) if b_spec else None
    a_values = case["a_values"] if a_spec else [None]
    b_values = case["b_values"] if b_spec else None

    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    recs = []
    for iA, a_val in enumerate(a_values):
        row = []
        for iB, b_val in enumerate((b_values if b_values else [None])):
            cfg = copy.deepcopy(BASELINE)
            _apply_fixed(cfg, case["fixed"])
            if a_val is not None:
                _apply_param(cfg, a_spec, a_val)
            if b_val is not None:
                _apply_param(cfg, b_spec, b_val)
            np.random.seed((run_seed() + 1000 * iA + 100 * iB) % 2**32)
            rec = run_one_combo(cfg, pool)
            row.append(rec)
            combo = _tag(a_label, a_val) if a_label != "-" else "base"
            if b_val is not None:
                combo += f"_{_tag(b_label, b_val)}"
            print(f"[{case['id']}] {combo}"
                  + f" 完成，UE 平均 EVM {rec['ue_evm_avg']:.2f}%，"
                  + f"耗时 {time.time() - t0:.0f}s", flush=True)
        recs.append(row)
    if pool is not None:
        pool.shutdown()

    trans = copy.deepcopy(BASELINE["TRANS"])
    for key, value in case["fixed"].get("TRANS", {}).items():
        trans[key] = value
    return recs, trans


def _run_scan_case(case, jobs):
    """运行普通扫描用例（A/B 双循环）并写报告与图片。"""
    t0 = time.time()
    case_dir = REPORT_ROOT / case["dir"]
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    recs, trans = _run_scan_combs(case, jobs)

    a_spec = case["a"]
    b_spec = case["b"]
    a_label = "n_ant" if a_spec and len(a_spec) == 1 else (
        (a_spec[3] if len(a_spec) == 4 else a_spec[2]) if a_spec else "-")
    b_label = (b_spec[3] if len(b_spec) == 4 else b_spec[2]) if b_spec else None
    a_values = case["a_values"] if a_spec else [None]
    b_values = case["b_values"] if b_spec else None
    n_rand = case["n_rand"]
    single = a_spec is None and b_spec is None  # 单点用例（TC-00）

    md = _md_open(case_dir / "report.md")
    _out(f"# {case['name']} 仿真结果", md)
    _out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/02", md)
    _out("\n## 1. 测试用例说明", md)
    _out(f"{case['desc']}。", md)
    if not _rand_or_pinv(case, a_spec, b_spec):
        _out("\n> **信道正交，流间干扰保证都小于 -50dB**。", md)
    cfg_show = copy.deepcopy(BASELINE)
    _apply_fixed(cfg_show, case["fixed"])
    _out("\n## 2. 参数设置", md)
    _fixed_param_table(md, cfg_show, _excluded_keys(a_spec, b_spec))
    if single:
        _out("\n> 单点用例：仅 BASELINE，无 A/B 遍历。", md)
    else:
        _scan_param_table(md, case, a_label, a_values, b_label, b_values, n_rand)

    # 3 仿真结果：汇总表 + 理论干扰 + 单幅图（每幅配中文说明）
    _out("\n## 3. 仿真结果", md)
    a_cn = _AB_CN.get(a_label, a_label)
    b_cn = _AB_CN.get(b_label, b_label) if b_label else "-"
    max_port = max(recs[iA][0]["n_port"] for iA in range(len(a_values)))
    single_a = len(a_values) == 1  # 外循环单值：表格合并，仅打印外循环的值
    if single_a and a_values[0] is not None:
        _out(f"\n> 外循环 {a_cn} = {a_values[0]}（单值，表格合并）。", md)

    note = ("通道的EVM是根据误差的SNR（NMSE）折算得到，"
            "UE的EVM是星座图解调EVM。\n\n这两者白噪声下理论等价，但是统计中存在偏差，"
            "非白噪声误差更大，但结果和趋势可以作为有效的特性参考。")

    def _ab_headers():
        """A/B 前缀表头：外循环单值时合并（不打印 A 列）。"""
        return ([] if single_a else [a_cn]) + ([b_cn] if b_values else [])

    def _ab_row(rec, a_val, b_val):
        """A/B 前缀行首：与 _ab_headers 对应。"""
        return ([] if single_a else [a_val if a_val is not None else "-"]) \
            + ([b_val] if b_values else [])

    # 通道平均EVM和UE解调EVM（仅打印 EVM 值，不打印通道平均功率）
    _out(f"\n{note}", md)
    evm_headers = _ab_headers() + ["通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate((b_values if b_values else [None])):
            rec = recs[iA][iB]
            row = _ab_row(rec, a_val, b_val) + [f"{rec['evm_avg']:.2f}"] + [
                f"{rec['ue_evm'][i]:.2f}" if i < rec['n_port'] else "-"
                for i in range(max_port)]
            evm_rows.append(row)
    _table(md, "通道平均EVM和UE解调EVM（单位 %）", evm_headers, evm_rows)

    # OTA 的 SNR 收益值：UE 由 EVM 折算到 SNR − 通道平均 SNR；白噪声理论收益 = 10*log10(n_port/n_ant)
    _out(f"\n{note}", md)
    snr_headers = _ab_headers() + ["通道平均SNR"] + [f"UE{i} OTA收益" for i in range(max_port)] \
        + ["白噪声理论收益"]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate((b_values if b_values else [None])):
            rec = recs[iA][iB]
            row = _ab_row(rec, a_val, b_val) + [f"{rec['snr_avg']:.2f}"] + [
                f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec['n_port'] else "-"
                for i in range(max_port)]
            row += [f"{10 * np.log10(rec['n_ant'] / rec['n_port']):.2f}"]
            snr_rows.append(row)
    _table(md, "OTA的SNR收益值（单位 dB）", snr_headers, snr_rows)

    if single:
        _out("\n- 单点用例，无趋势图。", md)
    else:
        figs = _plot_scan(fig_dir, a_label, a_values, b_label, b_values, recs)
        for k, (fname, caption) in enumerate(figs, 1):
            _out(f"\n**图{k}：{caption}**", md)
            _out(f"![{fname}](figs/{fname})", md)

    # 4 结论（含异常与待确认项）
    lines, anomalies, worst_name = _conclusions_scan(case, a_label, a_values, b_label, b_values,
                                                     recs, trans)
    _out("\n## 4. 结论", md)
    for k, line in enumerate(lines, 1):
        _out(f"{k}. {line}", md)
    _out("\n### 异常与待确认项", md)
    if anomalies:
        for a in anomalies:
            _out(f"- {a}", md)
    else:
        _out("- 无", md)
    _out("- 清单待确认项 10.1：本测试 `dx_wave` 采用 0.5；若要复现当前模板请改 0.65。", md)

    # 5 附录详细数据（直接嵌入 report.md，不用 .csv / details/）
    _out("\n## 5. 附录详细数据", md)
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate((b_values if b_values else [None])):
            rec = recs[iA][iB]
            combo = "base" if single else _tag(a_label, a_val)
            if b_val is not None:
                combo += f"_{_tag(b_label, b_val)}"
            _write_detail(md, combo, rec, trans)
    md.close()

    print(f"[{case['id']}] 报告完成：{case_dir / 'report.md'}（{time.time() - t0:.0f}s）", flush=True)
    return {
        "id": case["id"], "name": case["name"], "points": len(a_values) * (len(b_values) if b_values else 1),
        "conclusions": lines, "worst": worst_name,
        "anomalies": anomalies,
        "ue_evm_min": min(recs[iA][iB]["ue_evm_avg"] for iA in range(len(a_values))
                          for iB in range(len(b_values) if b_values else 1)),
        "ue_evm_max": max(recs[iA][iB]["ue_evm_avg"] for iA in range(len(a_values))
                          for iB in range(len(b_values) if b_values else 1)),
    }


def run_case(case: dict, jobs: int):
    """按用例类型分发执行。"""
    if case["id"] == "TC-12":  # 待补充，跳过
        print(f"[TC-12] 跳过：需求第 14 节参数待补充", flush=True)
        return None
    if case["id"] == "TC-15":  # 多流程独立脚本，test_all 不直接执行
        print("[TC-15] 多流程用例请直接运行 GUI/simu_case/acerr.py", flush=True)
        return None
    if case["id"] == "TC-16":  # 各 n_ant 需配套方向池，test_all 不直接执行
        print("[TC-16] 请直接运行 GUI/simu_case/nant_nport_acerr.py", flush=True)
        return None
    return _run_scan_case(case, jobs)


def write_summary(case_results: list):
    """生成全局 summary.md（清单 7.7）。"""
    md = _md_open(REPORT_ROOT / "summary.md")
    _out("# VA AU 下行全链路仿真测试汇总", md)
    _out("\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/02", md)
    _table(md, "用例汇总", ["用例", "点数", "关键结论", "最差点", "异常"],
           [[r["name"], r["points"], "; ".join(r["conclusions"][:2]),
             r["worst"] or "-", "; ".join(r["anomalies"]) if r["anomalies"] else "无"]
            for r in case_results if r is not None])
    _out("\n## 未执行/待补充项", md)
    _out("- TC-12 流间干扰用例 2：需求第 14 节参数为空，未执行。", md)
    _out("\n## 跨用例结论", md)
    _out("1. 流数 `n_port` 增加会抬升理论流间干扰地板，UE EVM 随流数恶化。", md)
    _out("2. 阵列规模 `n_ant` 增大提高阵列合成增益，改善 UE SNR（噪声/CFR/DPD 用例）。", md)
    _out("3. CFR 门限越低、PA 失真越强（`dis_snr` 越低）、位宽越小，EVM 越差。", md)
    _out("4. 平坦度幅频波动越大，公共/通道差异平坦度 EVM 越差。", md)
    _out("5. ZF 正则化与 ZF/MRT 选择影响流间干扰；`zf_flag=False` 时 `snr_pinv` 不参与。", md)
    _out("\n> 说明：本套测试 `dx_wave=0.5`（清单固定参数表）；若需复现 `full_chain_simu.py` "
         "当前 0.65，请修改 BASELINE 后重跑。", md)
    md.close()
    print(f"[summary] 汇总完成：{REPORT_ROOT / 'summary.md'}", flush=True)


def write_summary_from_files():
    """从各用例 report.md 解析生成 summary.md（供 --summary 单独调用）。"""
    rows = []
    for case in CASES:
        if case["id"] == "TC-12":
            continue
        rp = REPORT_ROOT / case["dir"] / "report.md"
        if not rp.exists():
            rows.append([case["name"], "未生成", "-", "-", "-"])
            continue
        text = rp.read_text(encoding="utf-8")
        points = "-"
        m = re.search(r"\|\s*循环次数\s*\|\s*-\s*\|\s*(\d+)\s*点", text)
        if m:
            points = m.group(1)
        elif "单点用例" in text:
            points = "1"
        concl = re.findall(r"^\d+\.\s+(.+)$", text, re.M)
        worst = ""
        for line in text.splitlines():
            if "最差点：" in line or "最坏组合：" in line:
                worst = line.strip().lstrip("0123456789. ").replace("最差点：", "").replace("最坏组合：", "")
                break
        anom = []
        in_anom = False
        for line in text.splitlines():
            if line.startswith("### 异常与待确认项"):
                in_anom = True
                continue
            if in_anom and line.startswith("## "):
                break
            if in_anom and line.startswith("- ") and "10.1" not in line and "10.4" not in line:
                anom.append(line[2:].strip())
        rows.append([case["name"], points, "; ".join(concl[:2]),
                     worst or "-", "; ".join(anom) if anom else "无"])
    md = _md_open(REPORT_ROOT / "summary.md")
    _out("# VA AU 下行全链路仿真测试汇总", md)
    _out("\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/02", md)
    _table(md, "用例汇总", ["用例", "点数", "关键结论", "最差点", "异常"], rows)
    _out("\n## 未执行/待补充项", md)
    _out("- TC-12 流间干扰用例 2：需求第 14 节参数为空，未执行。", md)
    _out("\n## 跨用例结论", md)
    _out("1. 流数 `n_port` 增加会抬升理论流间干扰地板，UE EVM 随流数恶化。", md)
    _out("2. 阵列规模 `n_ant` 增大提高阵列合成增益，改善 UE SNR（噪声/CFR/DPD 用例）。", md)
    _out("3. CFR 门限越低、PA 失真越强（`dis_snr` 越低）、位宽越小，EVM 越差。", md)
    _out("4. 平坦度幅频波动越大，公共/通道差异平坦度 EVM 越差。", md)
    _out("5. ZF 正则化与 ZF/MRT 选择影响流间干扰；`zf_flag=False` 时 `snr_pinv` 不参与。", md)
    _out("\n> 说明：本套测试 `dx_wave=0.5`（清单固定参数表）；若需复现 `full_chain_simu.py` "
         "当前 0.65，请修改 BASELINE 后重跑。", md)
    md.close()
    print(f"[summary] 汇总完成：{REPORT_ROOT / 'summary.md'}", flush=True)
# endregion

if __name__ == "__main__":
    plt.ion()  # 画图交互
    parser = argparse.ArgumentParser(description="VA AU 下行全链路仿真测试")
    parser.add_argument("--case", type=str, default=None, help="运行单个用例，如 TC-00")
    parser.add_argument("--batch", type=int, default=None, help="运行批次 1~6")
    parser.add_argument("--all", action="store_true", help="运行全部用例并生成汇总")
    parser.add_argument("--jobs", type=int, default=6, help="CFR 并行进程数（默认 6）")
    parser.add_argument("--summary", action="store_true", help="从既有 report.md 解析生成 summary.md")
    args = parser.parse_args()

    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.summary:
        write_summary_from_files()
        print("Good luck!!!")
        sys.exit(0)
    selected = []
    if args.case:
        selected = [c for c in CASES if c["id"] == args.case]
    elif args.batch:
        selected = [c for c in CASES if c["batch"] == args.batch]
    elif args.all:
        selected = list(CASES)
    if not selected:
        parser.error("请指定 --case / --batch / --all 之一")

    results = []
    t_all = time.time()
    for c in selected:
        r = run_case(c, args.jobs)
        if r is not None:
            results.append(r)
    if args.all:
        write_summary(results)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)
    print("Good luck!!!")
