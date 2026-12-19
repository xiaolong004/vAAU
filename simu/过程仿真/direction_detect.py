"""
功能：按阵列池逐个搜索正交波束方向池（各 n_ant 一组，长度 = 该阵列最大端口数）
依据：破零（ZF, snr_pinv=35dB）时，每组方向池各流流间干扰均 < 50dB
实现：
  1. 阵列池 ARRAY_POOL 定义于文件头，方向池长度统一为 N_PORT；
     对每个 n_ant 在方位网格上搜索 N_PORT 个正交方位
  2. 判据 = 该组方位在目标阵列上的 min 流间理论 SNR；随机重启贪婪 + 局部优化最大化
  3. n_ant>=WALK_MIN_ANT 时，对网格搜索种子沿近正交流形做随机游走精化，
     得到非 5° 倍数、非等间隔的自然方位（仍满足流间干扰 > 50dB）
  4. 流间判据与 test_all 一致：C = A·W（W 为 ant_bf_w 的 ZF 权值），
     c_norm = C/diag(C)，各流理论 SNR = -20log10(√Σ|非对角|²×100/100)
  5. 打印各阵列方向池与流间 SNR 校验，并输出可替换文件头 DIR_POOLS 常量的代码块
用法：
  py -3 lib/direction_detect.py
  py -3 lib/direction_detect.py --seed 1 --restart 20
  py -3 lib/direction_detect.py --verify
作者：戴征坚
版本号：V2.1
修改日期：2026/11/06
"""

# region 导入库
import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "lib" / "dLib"))
import mimo_dlib as mmdlib
# endregion

# region 全局参数
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，test_all 口径）
DY_WAVE = 0.5  # float，行间距（波长）
N_PORT = 8  # int，方向池长度（各阵列端口数，均为 8）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
THRESH_DB = 50.0  # float，流间干扰门槛 (dB)：各阵列 min 流间 SNR 须 > THRESH_DB
THETA_RANGE = (-60, 60)  # tuple，theta 搜索范围（度）
PHI_RANGE = (-180, 180)  # tuple，phi 搜索范围（度）
THETA_STEP = 5.0  # float，theta 网格步长（度）
PHI_STEP = 5.0  # float，phi 网格步长（度）
N_RESTART = 10  # int，贪婪随机重启次数
N_PASS = 12  # int，局部优化轮数
N_TRY = 150  # int，局部优化每方位尝试的随机候选数
SEED = 20261106  # int，随机种子
WALK_MIN_ANT = 32  # int，应用随机游走去网格化的最小 n_ant（含）
WALK_STEPS = 20000  # int，随机游走步数
WALK_STEP = 0.4  # float，单步随机扰动量（度）
WALK_THRESH = 55.0  # float，游走接受门槛：min 流间SNR > WALK_THRESH 才接受（留 5dB 余量）

# 阵列池：n_ant → (n_row, n_col, n_sub_row)
ARRAY_POOL = {
    8: (2, 4, 3),
    16: (4, 4, 3),
    32: (4, 8, 3),
    64: (8, 8, 3),
    128: (8, 16, 3),
    256: (16, 16, 3),
}

# 方向池（各 n_ant 一组，长度 = N_PORT=8）：(theta, phi) 度
# 破零 pinv 35dB 时各阵列 min 流间 SNR 均 > 50dB（由本脚本运行后回填）；
# n_ant>=32 的方位经随机游走精化，为非 5° 倍数、非等间隔的自然值
# 每行注释：流 SNR(dB)、功率 20·log10(|diag(C)|)(dB)、流间干扰矩阵行 20·log10(|c_norm|)(dB)
DIR_POOLS = {
    8: [  # 8 端口
        (50, 10),  # 流1 SNR 60.9 dB, 功率 18.1 dB, 干扰[流1~8](dB): 0.0/-105.2/-88.6/-92.4/-92.0/-68.3/-62.0/-74.9
        (-50, 15),  # 流2 SNR 60.2 dB, 功率 17.4 dB, 干扰[流1~8](dB): -103.9/0.0/-86.4/-92.8/-78.9/-73.7/-79.8/-60.6
        (-15, -20),  # 流3 SNR 59.9 dB, 功率 18.3 dB, 干扰[流1~8](dB): -89.2/-88.2/0.0/-89.2/-72.1/-67.8/-61.1/-80.7
        (20, -40),  # 流4 SNR 58.1 dB, 功率 17.1 dB, 干扰[流1~8](dB): -90.6/-92.2/-86.8/0.0/-75.9/-86.3/-67.0/-58.7
        (-20, 45),  # 流5 SNR 61.7 dB, 功率 16.8 dB, 干扰[流1~8](dB): -89.6/-77.7/-69.1/-75.3/0.0/-77.3/-78.2/-63.3
        (50, 170),  # 流6 SNR 63.2 dB, 功率 18.1 dB, 干扰[流1~8](dB): -68.3/-75.0/-67.3/-88.2/-79.7/0.0/-70.1/-135.2
        (-15, -155),  # 流7 SNR 57.8 dB, 功率 18.2 dB, 干扰[流1~8](dB): -62.3/-81.4/-60.8/-69.2/-80.9/-70.4/0.0/-90.6
        (50, -15),  # 流8 SNR 56.1 dB, 功率 17.4 dB, 干扰[流1~8](dB): -73.6/-60.6/-78.8/-59.3/-64.4/-133.9/-89.0/0.0
    ],
    16: [  # 8 端口
        (5, 90),  # 流1 SNR 60.4 dB, 功率 21.4 dB, 干扰[流1~8](dB): 0.0/-95.6/-97.8/-66.9/-83.2/-62.8/-70.3/-70.3
        (35, -25),  # 流2 SNR 65.9 dB, 功率 19.8 dB, 干扰[流1~8](dB): -92.6/0.0/-88.4/-77.3/-80.9/-94.5/-95.5/-66.4
        (30, -170),  # 流3 SNR 60.9 dB, 功率 21.4 dB, 干扰[流1~8](dB): -97.8/-91.4/0.0/-89.7/-70.4/-70.7/-62.0/-118.1
        (15, 75),  # 流4 SNR 62.4 dB, 功率 19.7 dB, 干扰[流1~8](dB): -63.7/-77.0/-86.4/0.0/-133.6/-69.9/-81.7/-80.0
        (-30, -30),  # 流5 SNR 62.3 dB, 功率 19.7 dB, 干扰[流1~8](dB): -80.0/-80.7/-67.2/-133.6/0.0/-86.4/-64.4/-84.7
        (-5, 100),  # 流6 SNR 61.9 dB, 功率 21.4 dB, 干扰[流1~8](dB): -62.9/-97.5/-70.8/-73.1/-89.7/0.0/-100.2/-92.4
        (30, 170),  # 流7 SNR 59.7 dB, 功率 21.4 dB, 干扰[流1~8](dB): -70.3/-98.6/-62.0/-85.0/-67.6/-100.2/0.0/-67.5
        (30, 10),  # 流8 SNR 64.1 dB, 功率 21.4 dB, 干扰[流1~8](dB): -70.4/-69.4/-118.1/-83.2/-88.0/-92.4/-67.5/0.0
    ],
    32: [  # 8 端口
        (29.9, 87.9),  # 流1 SNR 57.5 dB, 功率 15.2 dB, 干扰[流1~8](dB): 0.0/-63.2/-65.3/-80.7/-83.6/-80.5/-82.3/-60.0
        (-56, -25.8),  # 流2 SNR 55.6 dB, 功率 20.4 dB, 干扰[流1~8](dB): -72.8/0.0/-69.6/-79.9/-73.3/-78.8/-82.0/-56.0
        (25.2, -124.7),  # 流3 SNR 62.0 dB, 功率 20.7 dB, 干扰[流1~8](dB): -75.5/-70.2/0.0/-99.7/-91.4/-74.6/-97.5/-63.2
        (46.2, -45),  # 流4 SNR 62.8 dB, 功率 14.5 dB, 干扰[流1~8](dB): -79.5/-69.2/-88.4/0.0/-87.7/-70.5/-65.9/-74.1
        (44.8, -134),  # 流5 SNR 56.3 dB, 功率 14.7 dB, 干扰[流1~8](dB): -82.8/-62.9/-80.4/-88.0/0.0/-81.7/-72.4/-57.6
        (55.7, 24),  # 流6 SNR 69.9 dB, 功率 21.0 dB, 干扰[流1~8](dB): -91.3/-80.0/-75.2/-82.5/-93.3/0.0/-93.2/-72.5
        (34.6, -62.8),  # 流7 SNR 62.6 dB, 功率 14.8 dB, 干扰[流1~8](dB): -81.7/-71.8/-86.7/-66.4/-72.6/-81.8/0.0/-67.5
        (24, -178.8),  # 流8 SNR 62.9 dB, 功率 24.6 dB, 干扰[流1~8](dB): -77.8/-64.2/-70.9/-93.1/-76.2/-79.5/-85.9/0.0
    ],
    64: [  # 8 端口
        (8.2, -108.4),  # 流1 SNR 55.7 dB, 功率 27.0 dB, 干扰[流1~8](dB): 0.0/-57.2/-73.5/-77.7/-67.9/-65.1/-71.8/-67.3
        (26.5, -19.8),  # 流2 SNR 55.0 dB, 功率 26.9 dB, 干扰[流1~8](dB): -56.9/0.0/-71.5/-92.0/-80.4/-74.9/-59.8/-80.6
        (-31.8, -138.9),  # 流3 SNR 55.6 dB, 功率 23.8 dB, 干扰[流1~8](dB): -67.1/-65.3/0.0/-58.4/-63.2/-76.6/-66.8/-70.2
        (46.7, -25.8),  # 流4 SNR 58.7 dB, 功率 24.5 dB, 干扰[流1~8](dB): -72.7/-87.2/-59.7/0.0/-83.6/-78.0/-67.1/-81.5
        (20.1, -42.9),  # 流5 SNR 58.7 dB, 功率 26.0 dB, 干扰[流1~8](dB): -65.8/-78.5/-67.4/-86.6/0.0/-66.3/-69.9/-62.5
        (9.7, 133.8),  # 流6 SNR 62.8 dB, 功率 27.2 dB, 干扰[流1~8](dB): -65.4/-75.4/-83.3/-83.3/-68.7/0.0/-84.5/-72.3
        (53, -171.1),  # 流7 SNR 59.1 dB, 功率 27.1 dB, 干扰[流1~8](dB): -72.0/-60.3/-73.4/-72.3/-72.3/-84.5/0.0/-71.4
        (28.1, 137.4),  # 流8 SNR 56.4 dB, 功率 24.4 dB, 干扰[流1~8](dB): -62.1/-75.8/-71.5/-81.4/-59.5/-66.9/-66.1/0.0
    ],
    128: [  # 8 端口
        (33.7, 62),  # 流1 SNR 58.5 dB, 功率 21.6 dB, 干扰[流1~8](dB): 0.0/-78.2/-60.8/-73.9/-87.7/-72.1/-65.6/-67.2
        (-9.3, -89.8),  # 流2 SNR 76.6 dB, 功率 29.9 dB, 干扰[流1~8](dB): -93.7/0.0/-94.1/-127.5/-94.2/-79.6/-80.3/-91.9
        (22.2, 1.5),  # 流3 SNR 75.6 dB, 功率 30.6 dB, 干扰[流1~8](dB): -77.8/-95.6/0.0/-106.5/-96.8/-102.8/-84.7/-81.7
        (-58.9, 151.1),  # 流4 SNR 62.6 dB, 功率 24.8 dB, 干扰[流1~8](dB): -79.7/-117.7/-95.3/0.0/-83.9/-99.2/-62.7/-110.9
        (48.5, 174.9),  # 流5 SNR 79.1 dB, 功率 30.5 dB, 干扰[流1~8](dB): -104.5/-95.5/-96.5/-94.9/0.0/-98.8/-81.0/-84.9
        (45, -44.8),  # 流6 SNR 60.2 dB, 功率 21.2 dB, 干扰[流1~8](dB): -71.3/-63.3/-85.0/-92.7/-81.2/0.0/-63.9/-90.4
        (39, -144.8),  # 流7 SNR 62.8 dB, 功率 26.3 dB, 干扰[流1~8](dB): -74.4/-73.6/-76.4/-65.7/-73.0/-73.4/0.0/-72.9
        (-7.2, -6.9),  # 流8 SNR 76.6 dB, 功率 30.6 dB, 干扰[流1~8](dB): -84.2/-93.3/-81.7/-122.1/-85.1/-108.2/-81.1/0.0
    ],
    256: [  # 8 端口
        (9.7, 143.5),  # 流1 SNR 66.0 dB, 功率 33.3 dB, 干扰[流1~8](dB): 0.0/-77.3/-102.7/-92.3/-76.0/-86.8/-89.3/-66.9
        (-32.2, -38.2),  # 流2 SNR 63.7 dB, 功率 30.2 dB, 干扰[流1~8](dB): -71.1/0.0/-68.8/-68.3/-75.5/-112.2/-83.9/-73.8
        (-50.3, 31.2),  # 流3 SNR 62.9 dB, 功率 28.3 dB, 干扰[流1~8](dB): -93.0/-65.3/0.0/-79.8/-67.1/-89.1/-83.3/-83.0
        (32.3, -169.1),  # 流4 SNR 72.9 dB, 功率 33.3 dB, 干扰[流1~8](dB): -92.3/-74.4/-89.5/0.0/-82.7/-90.9/-107.3/-81.3
        (23.9, 65.4),  # 流5 SNR 62.8 dB, 功率 29.2 dB, 干扰[流1~8](dB): -68.0/-73.6/-68.8/-74.7/0.0/-70.1/-73.4/-78.6
        (44.2, 49),  # 流6 SNR 56.2 dB, 功率 22.5 dB, 干扰[流1~8](dB): -66.8/-98.3/-78.7/-70.9/-58.1/0.0/-63.7/-68.7
        (57.6, 34.8),  # 流7 SNR 62.7 dB, 功率 25.0 dB, 干扰[流1~8](dB): -73.5/-74.3/-77.2/-91.6/-65.6/-68.0/0.0/-96.2
        (11.6, -162.3),  # 流8 SNR 66.8 dB, 功率 33.5 dB, 干扰[流1~8](dB): -67.3/-80.2/-93.1/-81.7/-87.0/-89.0/-112.4/0.0
    ],
}
# endregion


def _make_ant(n_row: int, n_col: int, n_sub_row: int):
    """构造阵列配置字典。

    Args:
        n_row (int): 阵子行数。
        n_col (int): 阵子列数。
        n_sub_row (int): 每通道纵向阵子数。

    Returns:
        ant (dict): 阵列配置字典。

    Author: 戴征坚
    """
    return mmdlib.ant_config(n_row=n_row, n_sub_row=n_sub_row, n_col=n_col,
                             n_polar=1, freq=FREQ, dx_wave=DX_WAVE, dy_wave=DY_WAVE)


def _th_snr_from_a(a: np.ndarray):
    """由导向矩阵 A 计算各流理论 SNR(dB)，口径与 test_all 完全一致。

    Args:
        a (ndarray): 目标方位导向矩阵 [M, n_ant]。

    Returns:
        snr (ndarray): 各流理论 SNR（dB），inf 表示无流间干扰。

    Note:
        复刻 mmdlib.ant_bf_w 的 ZF（对角加载 alpha = max(diag(AA^H))·10^(-snr_pinv/20)）
        路径，避免搜索时频繁构造/打印；与 ant_bf_w 数值一致（已用随机方位核对）。

    Author: 戴征坚
    """
    m = a.shape[0]
    g = a @ a.conj().T  # AA^H (M, M)
    alpha = np.max(np.abs(np.diag(g))) * 10 ** (-SNR_PINV / 20)  # 正则化系数
    w = a.conj().T @ np.linalg.inv(g + alpha * np.eye(m))  # 迫零权值 (n_ant, M)
    w = w / np.linalg.norm(w, axis=0, keepdims=True)  # 每列 L2 归一化
    c = a @ w  # 流间响应 (M, M)
    c_norm = c / np.diag(c)[:, None]
    off = c_norm - np.diag(np.diag(c_norm))  # 去除对角
    evm = np.sqrt(np.sum(np.abs(off) ** 2, axis=1)) * 100  # 各流理论 EVM(%)
    snr = np.full(m, np.inf)
    pos = evm > 0
    snr[pos] = -20 * np.log10(evm[pos] / 100)
    return snr


def _grid():
    """生成方位候选网格。

    Returns:
        t_list (list[float]): theta 取值（度）。
        p_list (list[float]): phi 取值（度）。

    Author: 戴征坚
    """
    thetas = np.arange(THETA_RANGE[0], THETA_RANGE[1] + 1e-6, THETA_STEP)
    phis = np.arange(PHI_RANGE[0], PHI_RANGE[1] + 1e-6, PHI_STEP)
    t_list, p_list = [], []
    for t in thetas:
        for p in phis:
            t_list.append(float(t))
            p_list.append(float(p))
    return t_list, p_list


def _set_score(a_all: np.ndarray, sel: list):
    """单阵列组合判据：选中方位在目标阵列上的 min 流间 SNR(dB)。

    Args:
        a_all (ndarray): 目标阵列全部候选的导向矩阵 [N, n_ant]。
        sel (list[int]): 当前选中的候选索引（按方向池顺序）。

    Returns:
        score (float): min 流间 SNR（dB）。

    Author: 戴征坚
    """
    return float(np.min(_th_snr_from_a(a_all[sel])))


def _greedy(a_all: np.ndarray, n_port: int, rng):
    """贪婪搜索：逐方位加入使判据最大的候选。

    Args:
        a_all (ndarray): 目标阵列全部候选的导向矩阵。
        n_port (int): 端口数（方向池长度）。
        rng (Generator): 随机数生成器（用于打乱候选顺序）。

    Returns:
        sel (list[int]): 选中的候选索引列表（按方向池顺序）。

    Author: 戴征坚
    """
    order = list(range(a_all.shape[0]))
    rng.shuffle(order)
    sel = []
    for _ in range(n_port):
        best = None
        for i in order:
            score = _set_score(a_all, sel + [i])
            if best is None or score > best[0]:
                best = (score, i)
        sel.append(best[1])
        order.remove(best[1])
    return sel


def _improve(a_all: np.ndarray, sel: list, rng):
    """局部优化：逐方位用随机候选替换，保留判据更优的组合。

    Args:
        a_all (ndarray): 目标阵列全部候选的导向矩阵。
        sel (list[int]): 当前选中的候选索引。
        rng (Generator): 随机数生成器。

    Returns:
        sel (list[int]): 优化后的候选索引列表。

    Author: 戴征坚
    """
    pool = np.arange(a_all.shape[0])
    for _pass in range(N_PASS):
        improved = False
        cur = _set_score(a_all, sel)
        for k in range(len(sel)):
            for i in rng.choice(pool, size=min(N_TRY, len(pool)), replace=False):
                n_sel = list(sel)
                n_sel[k] = int(i)
                score = _set_score(a_all, n_sel)
                if score > cur:
                    sel = n_sel
                    cur = score
                    improved = True
        if not improved:
            break
    return sel


def _walk_refine(ant: dict, t0: list, p0: list, rng):
    """沿近正交流形随机游走，把方位去网格化成自然随机值（非 5° 倍数、非等间隔）。

    Args:
        ant (dict): 阵列配置字典。
        t0 (list[float]): 种子方位 theta（度，来自网格搜索）。
        p0 (list[float]): 种子方位 phi（度）。
        rng (Generator): 随机数生成器。

    Returns:
        t (ndarray): 精化后 theta（度）。
        p (ndarray): 精化后 phi（度）。

    Note:
        8 流在 snr_pinv=35dB 下要流间干扰 >50dB，方位必须近精确正交（互相关 <1e-7），
        随机/抖动方位物理上无法达到（残差受 ZF 对角加载限制，约 35dB 量级）。
        本函数从网格搜索得到的近正交种子出发，沿"保持 min 流间SNR > WALK_THRESH"的
        流形做随机游走，只接受不破坏近正交性的小扰动，从而得到非网格的自然方位。

    Author: 戴征坚
    """
    t = np.asarray(t0, dtype=float)
    p = np.asarray(p0, dtype=float)
    for _ in range(WALK_STEPS):
        k = int(rng.integers(0, len(t)))
        tn, pn = t.copy(), p.copy()
        tn[k] += float(rng.uniform(-WALK_STEP, WALK_STEP))
        pn[k] += float(rng.uniform(-WALK_STEP, WALK_STEP))
        if not (THETA_RANGE[0] <= tn[k] <= THETA_RANGE[1] and
                PHI_RANGE[0] <= pn[k] <= PHI_RANGE[1]):
            continue
        a = mmdlib._steer(ant, np.deg2rad(tn), np.deg2rad(pn))
        if float(np.min(_th_snr_from_a(a))) > WALK_THRESH:
            t, p = tn, pn
    return t, p


def _interf_db(ant: dict, dirs: list):
    """计算各流功率(dB)与流间干扰矩阵(dB)，口径与 test_all 一致。

    Args:
        ant (dict): 阵列配置字典。
        dirs (list[tuple]): 方位列表 [(theta, phi)]。

    Returns:
        pwr (ndarray): 各流功率（dB），= 20·log10(|diag(C)|)。
        c_db (ndarray): 流间干扰矩阵（dB），= 20·log10(|c_norm|)，对角填 0。

    Author: 戴征坚
    """
    a = mmdlib._steer(ant, np.deg2rad([d[0] for d in dirs]),
                      np.deg2rad([d[1] for d in dirs]))
    m = a.shape[0]
    g = a @ a.conj().T  # AA^H (M, M)
    alpha = np.max(np.abs(np.diag(g))) * 10 ** (-SNR_PINV / 20)  # 正则化系数
    w = a.conj().T @ np.linalg.inv(g + alpha * np.eye(m))  # 迫零权值 (n_ant, M)
    w = w / np.linalg.norm(w, axis=0, keepdims=True)  # 每列 L2 归一化
    c = a @ w  # 流间响应 (M, M)
    pwr = 20 * np.log10(np.abs(np.diag(c)) + np.finfo(float).eps)
    c_norm = c / np.diag(c)[:, None]
    c_db = 20 * np.log10(np.abs(c_norm) + np.finfo(float).eps)
    np.fill_diagonal(c_db, 0.0)
    return pwr, c_db


def _search(a_all: np.ndarray, n_port: int, rng, n_restart: int):
    """随机重启贪婪 + 局部优化，返回判据最优的候选索引列表。

    Args:
        a_all (ndarray): 目标阵列全部候选的导向矩阵。
        n_port (int): 端口数（方向池长度）。
        rng (Generator): 随机数生成器。
        n_restart (int): 重启次数。

    Returns:
        sel (list[int]): 最优候选索引列表。

    Author: 戴征坚
    """
    best = None
    for _ in range(n_restart):
        sel = _improve(a_all, _greedy(a_all, n_port, rng), rng)
        score = _set_score(a_all, sel)
        if best is None or score > best[0]:
            best = (score, list(sel))
    return best[1]


def main():
    parser = argparse.ArgumentParser(description="按阵列池逐个搜索正交波束方向池")
    parser.add_argument("--seed", type=int, default=SEED, help="随机种子")
    parser.add_argument("--restart", type=int, default=N_RESTART, help="贪婪重启次数")
    parser.add_argument("--verify", action="store_true",
                        help="仅校验文件头 DIR_POOLS 常量，不重新搜索")
    args = parser.parse_args()

    if args.verify:
        ok_all = True
        for n_ant, (n_row, n_col, n_sub_row) in ARRAY_POOL.items():
            n_port = N_PORT
            ant = _make_ant(n_row, n_col, n_sub_row)
            a_sel = mmdlib._steer(ant, np.deg2rad([d[0] for d in DIR_POOLS[n_ant]]),
                                  np.deg2rad([d[1] for d in DIR_POOLS[n_ant]]))
            snr_k = _th_snr_from_a(a_sel)
            ok = float(np.min(snr_k)) > THRESH_DB
            ok_all = ok_all and ok
            print(f"[{'PASS' if ok else 'FAIL'}] n_ant={n_ant}（{n_port} 端口，"
                  f"{n_row}×{n_col}×{n_sub_row}）：min 流间SNR {np.min(snr_k):.1f} dB")
        print(f"\n{'全部阵列方向池满足流间干扰 < 50dB' if ok_all else '存在未达 50dB 的阵列'}")
        return

    t_list, p_list = _grid()
    rng = np.random.default_rng(args.seed)
    theta_all = np.deg2rad(t_list)
    phi_all = np.deg2rad(p_list)

    print(f"候选方位 {len(t_list)} 个，ZF snr_pinv={SNR_PINV:.0f}dB，"
          f"各阵列方向池 min 流间SNR 要求 > {THRESH_DB:.0f}dB")
    pools = {}
    ok_all = True
    t0_all = time.time()
    for n_ant, (n_row, n_col, n_sub_row) in ARRAY_POOL.items():
        n_port = N_PORT
        ant = _make_ant(n_row, n_col, n_sub_row)
        a_all = mmdlib._steer(ant, theta_all, phi_all)
        t0 = time.time()
        sel = _search(a_all, n_port, rng, args.restart)
        if n_ant >= WALK_MIN_ANT:
            t_w, p_w = _walk_refine(ant, [t_list[i] for i in sel],
                                    [p_list[i] for i in sel], rng)
            dirs = [(round(float(tt), 1), round(float(pp), 1)) for tt, pp in zip(t_w, p_w)]
            tag = "网格搜索 + 随机游走精化"
        else:
            dirs = [(t_list[i], p_list[i]) for i in sel]
            tag = "网格搜索"
        snr_k = _th_snr_from_a(mmdlib._steer(ant, np.deg2rad([d[0] for d in dirs]),
                                             np.deg2rad([d[1] for d in dirs])))
        pwr, c_db = _interf_db(ant, dirs)
        ok = float(np.min(snr_k)) > THRESH_DB
        ok_all = ok_all and ok
        pools[n_ant] = dirs
        print(f"\n[n_ant={n_ant}] {n_row}×{n_col}×{n_sub_row}，n_port={n_port}"
              f"（{tag}，耗时 {time.time() - t0:.0f}s）")
        for k, (t, p) in enumerate(dirs, 1):
            row = "/".join(f"{c_db[k - 1, j]:.1f}" for j in range(n_port))
            print(f"  方位 {k}: ({t:7.1f}, {p:7.1f})  流SNR {snr_k[k - 1]:8.1f} dB  "
                  f"功率 {pwr[k - 1]:6.1f} dB  流间干扰(dB)[流1~{n_port}]: {row}")
        print(f"  min 流间SNR {np.min(snr_k):.1f} dB [{'PASS' if ok else 'FAIL'}]")

    print(f"\n总体耗时 {time.time() - t0_all:.0f}s；"
          f"{'全部阵列方向池满足流间干扰 < 50dB' if ok_all else '存在未达 50dB 的阵列（见上）'}")

    print("\n可替换文件头 DIR_POOLS 常量的代码块：")
    print("DIR_POOLS = {  # 各 n_ant 方向池（破零 pinv 35dB 时流间干扰 < 50dB）")
    for n_ant, dirs in pools.items():
        print(f"    {n_ant}: [  # {N_PORT} 端口")
        for t, p in dirs:
            print(f"        ({t:g}, {p:g}),")
        print("    ],")
    print("}")


if __name__ == "__main__":
    main()
    print("Good Luck!!!")
