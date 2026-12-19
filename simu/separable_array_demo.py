"""
功能：可分离分布型阵列（Separable Distributed Array）原理演示例程
主要流程包括：
  1. 建立均匀平面阵（URA）的可分离导向矢量模型 a(θ,φ)=a_row(v)⊗a_col(u)
  2. 与 mimo_dlib 的通道级导向矢量对比，验证 Kronecker 可分离性
  3. 验证可分离波束赋形：w=w_row⊗w_col 时方向图等于两个一维方向图之积
  4. 演示稀疏分布（行间距 1.5λ）引起的栅瓣，以及可分离性仍然成立
  5. 验证笛卡尔网格多波束的 ZF 权值可写成两个一维 ZF 的 Kronecker 积
  6. 评估阵元位置扰动对可分离性的破坏（最优可分离近似的相对误差）
输出：图片保存到 temp/separable_array_demo_figs/，控制台打印各项误差与指标
作者：戴征坚
版本号：V1.0
修改日期：2026/12/07
"""

# region 导入库
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent  # 项目根目录
sys.path.insert(0, str(ROOT / "lib"))  # 导入 mimo_dlib
sys.path.insert(0, str(ROOT / "lib" / "dLib"))
import mimo_dlib as mmdlib

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]  # 增加中文字库
plt.rcParams["axes.unicode_minus"] = False  # 坐标轴符号正常显示

FIG_DIR = ROOT / "temp" / "separable_array_demo_figs"  # 图片输出目录（临时产物）
# endregion

# region 全局参数
FREQ = 3500.0  # float，工作频率 MHz
N_ROW = 4  # int，行方向阵元数
N_COL = 8  # int，列方向阵元数
DX_WAVE = 0.5  # float，列间距（波长）
DY_WAVE = 0.5  # float，行间距（波长）
THETA0 = 30.0  # float，目标俯仰角（度）
PHI0 = 45.0  # float，目标方位角（度）
SPARSE_DY_WAVE = 1.5  # float，稀疏阵列行间距（波长，用于栅瓣演示）
JITTER_SIGMA = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2]  # list[float]，位置扰动标准差（波长）
JITTER_REAL = 20  # int，每个扰动强度的随机实现次数
SEED = 20261207  # int，位置扰动随机种子
# endregion


def _steer_1d(pos_wave: np.ndarray, dir_cos: float) -> np.ndarray:
    """一维阵列导向矢量（位置以波长为单位）。

    Args:
        pos_wave (ndarray): 阵元位置（波长）。
        dir_cos (float): 方向余弦（u 或 v）。

    Returns:
        a (ndarray): 复导向矢量。

    Author: 戴征坚
    """
    return np.exp(1j * 2.0 * np.pi * np.asarray(pos_wave) * dir_cos)


def _uv(theta_deg: np.ndarray | float, phi_deg: np.ndarray | float):
    """由俯仰角/方位角计算方向余弦 u、v。

    Args:
        theta_deg (ndarray | float): 俯仰角（度）。
        phi_deg (ndarray | float): 方位角（度）。

    Returns:
        u (ndarray): sinθ·cosφ。
        v (ndarray): sinθ·sinφ。

    Author: 戴征坚
    """
    th, ph = np.deg2rad(theta_deg), np.deg2rad(phi_deg)
    return np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph)


def _ura_steer(x_wave: np.ndarray, y_wave: np.ndarray, u: float, v: float) -> np.ndarray:
    """可分离 URA 导向矢量：a = a_row(v) ⊗ a_col(u)。

    Args:
        x_wave (ndarray): 各列位置（波长），长度 n_col。
        y_wave (ndarray): 各行位置（波长），长度 n_row。
        u (float): x 方向余弦。
        v (float): y 方向余弦。

    Returns:
        a (ndarray): 长度 n_row*n_col，索引 i*n_col+j 对应第 i 行第 j 列。

    Author: 戴征坚
    """
    a_row = _steer_1d(y_wave, v)  # 行方向一维流形
    a_col = _steer_1d(x_wave, u)  # 列方向一维流形
    return np.kron(a_row, a_col)


def _pattern(w: np.ndarray, a: np.ndarray) -> complex:
    """阵列响应 w^H·a。"""
    return np.vdot(w, a)


def _best_separable_error(a: np.ndarray, n_row: int, n_col: int) -> float:
    """计算给定流形的最优可分离（秩 1）近似相对误差。

    Args:
        a (ndarray): 展平后的导向矢量，长度 n_row*n_col。
        n_row (int): 行数。
        n_col (int): 列数。

    Returns:
        err (float): ||A-A1||_F/||A||_F，A 为 a 按 (n_row, n_col) 重排的矩阵。

    Author: 戴征坚
    """
    mat = np.asarray(a).reshape(n_row, n_col)
    u_svd, s_svd, vh = np.linalg.svd(mat, full_matrices=False)
    approx = s_svd[0] * np.outer(u_svd[:, 0], vh[0])
    return float(np.linalg.norm(mat - approx) / np.linalg.norm(mat))


def _zf_weights(a_mat: np.ndarray, alpha: float = 1e-6) -> np.ndarray:
    """迫零权值 W=A^H(A A^H+αI)^{-1}，返回行形式 (M, N)。"""
    m = a_mat.shape[0]
    g = a_mat @ a_mat.conj().T + alpha * np.eye(m)
    return (a_mat.conj().T @ np.linalg.inv(g)).T


def _plot_pattern_2d(w: np.ndarray, x_wave: np.ndarray, y_wave: np.ndarray):
    """绘制 2D 方向图热图与 u/v 切面。"""
    theta = np.arange(-60, 60 + 1e-9, 2.0)
    phi = np.arange(-180, 180 + 1e-9, 2.0)
    th_g, ph_g = np.meshgrid(theta, phi, indexing="ij")
    u_g, v_g = _uv(th_g, ph_g)
    a_rows = np.stack([_ura_steer(x_wave, y_wave, uu, vv) for uu, vv in zip(u_g.ravel(), v_g.ravel())])
    af = (a_rows @ np.conj(w)).reshape(th_g.shape)  # w^H a，按 (theta, phi) 网格还原
    af_db = 20 * np.log10(np.abs(af) / np.max(np.abs(af)) + 1e-12)
    u0, v0 = _uv(THETA0, PHI0)

    fig, ax = plt.subplots(figsize=(7.5, 5), constrained_layout=True)
    mesh = ax.pcolormesh(ph_g, th_g, af_db, shading="auto", cmap="jet", vmin=-40, vmax=0)
    ax.plot(PHI0, THETA0, "kx", ms=10, mew=2, label="目标方向")
    ax.set_xlabel("phi (deg)"), ax.set_ylabel("theta (deg)")
    ax.set_title("可分离 URA 的 2D 方向图（dB）")
    ax.legend(loc="upper right")
    fig.colorbar(mesh, ax=ax, label="归一化方向图 (dB)")
    fig.savefig(FIG_DIR / "01_pattern_2d.png", dpi=150)
    plt.close(fig)

    u_line = np.linspace(-1.0, 1.0, 401)
    a_u = np.stack([_ura_steer(x_wave, y_wave, uu, 0.0) for uu in u_line])
    a_v = np.stack([_ura_steer(x_wave, y_wave, 0.0, vv) for vv in u_line])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(u_line, 20 * np.log10(np.abs(a_u @ np.conj(w)) / np.max(np.abs(a_u @ np.conj(w))) + 1e-12))
    ax[0].set_xlabel("u = sinθcosφ"), ax[0].set_ylabel("归一化方向图 (dB)")
    ax[0].set_title("u 切面（v=0）"), ax[0].grid(True), ax[0].set_ylim(-60, 2)
    ax[1].plot(u_line, 20 * np.log10(np.abs(a_v @ np.conj(w)) / np.max(np.abs(a_v @ np.conj(w))) + 1e-12))
    ax[1].set_xlabel("v = sinθsinφ"), ax[1].set_ylabel("归一化方向图 (dB)")
    ax[1].set_title("v 切面（u=0）"), ax[1].grid(True), ax[1].set_ylim(-60, 2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_pattern_cuts.png", dpi=150)
    plt.close(fig)
    return u0, v0, float(np.max(af_db))


def _plot_grating(x_wave: np.ndarray):
    """绘制行间距 0.5λ 与 1.5λ 的 v 切面对比，标注栅瓣位置。"""
    v_line = np.linspace(-1.0, 1.0, 1201)
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for dy, label in ((DY_WAVE, "行间距 0.5λ"), (SPARSE_DY_WAVE, "行间距 1.5λ")):
        y_wave = (np.arange(N_ROW) - (N_ROW - 1) / 2) * dy
        af = np.abs(np.stack([_ura_steer(x_wave, y_wave, 0.0, vv) for vv in v_line]) @ np.ones(N_ROW * N_COL))
        ax.plot(v_line, 20 * np.log10(af / np.max(af) + 1e-12), label=label)
    for m in (-1, 1):
        vg = m / SPARSE_DY_WAVE
        if abs(vg) <= 1:
            ax.axvline(vg, color="r", ls="--", lw=1)
            ax.annotate(f"栅瓣 v={vg:.2f}\nθ={np.rad2deg(np.arcsin(vg)):.1f}°",
                        (vg, -10), textcoords="offset points", xytext=(4, 0), color="r", fontsize=9)
    ax.set_xlabel("v = sinθ（u=0，φ=90°）"), ax.set_ylabel("归一化方向图 (dB)")
    ax.set_title("稀疏分布引起的栅瓣（可分离性不变）")
    ax.grid(True), ax.legend(), ax.set_ylim(-40, 2)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_grating_lobes.png", dpi=150)
    plt.close(fig)


def _plot_zf(a_full: np.ndarray, w_full: np.ndarray, w_sep: np.ndarray):
    """绘制全维 ZF 与可分离 ZF 的归一化流间干扰矩阵。"""
    c_full = a_full @ w_full.T
    c_sep = a_full @ w_sep.T
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), constrained_layout=True)
    for k, (c, title) in enumerate(((c_full, "全维 ZF"), (c_sep, "可分离 ZF (Kronecker)"))):
        c_db = 20 * np.log10(np.abs(c) / np.abs(np.diag(c))[:, None] + 1e-12)
        im = ax[k].imshow(c_db, cmap="viridis", vmin=-60, vmax=0)
        ax[k].set_title(title), ax[k].set_xlabel("流"), ax[k].set_ylabel("流")
        for i in range(c.shape[0]):
            for j in range(c.shape[1]):
                ax[k].text(j, i, f"{c_db[i, j]:.1f}", ha="center", va="center",
                           color="w" if c_db[i, j] < -30 else "k", fontsize=8)
    fig.colorbar(im, ax=ax, label="归一化流间干扰 (dB)")
    fig.savefig(FIG_DIR / "04_zf_interference.png", dpi=150)
    plt.close(fig)


def _plot_jitter(x_wave: np.ndarray, y_wave: np.ndarray):
    """绘制位置扰动标准差与最优可分离近似误差的关系。"""
    rng = np.random.default_rng(SEED)
    u0, v0 = _uv(THETA0, PHI0)
    errs = []
    for sig in JITTER_SIGMA:
        vals = []
        for _ in range(JITTER_REAL):
            xp = x_wave[None, :] + rng.normal(0.0, sig, (N_ROW, N_COL))  # 每个阵元独立扰动
            yp = y_wave[:, None] + rng.normal(0.0, sig, (N_ROW, N_COL))
            a = np.exp(1j * 2.0 * np.pi * (xp * u0 + yp * v0)).ravel()  # 扰动后无法写成 Kronecker 积
            vals.append(_best_separable_error(a, N_ROW, N_COL))
        errs.append(float(np.mean(vals)))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(JITTER_SIGMA, np.array(errs) * 100, "o-")
    ax.set_xlabel("位置扰动标准差 σ (波长)"), ax.set_ylabel("最优可分离近似误差 (%)")
    ax.set_title("阵元位置扰动对可分离性的破坏")
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_separability_jitter.png", dpi=150)
    plt.close(fig)
    return errs


def main():
    """可分离分布型阵列演示主流程。"""
    plt.ion()  # 画图交互
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for old in FIG_DIR.glob("*.png"):
        old.unlink()

    x_wave = (np.arange(N_COL) - (N_COL - 1) / 2) * DX_WAVE  # 列位置（波长）
    y_wave = (np.arange(N_ROW) - (N_ROW - 1) / 2) * DY_WAVE  # 行位置（波长）
    u0, v0 = _uv(THETA0, PHI0)

    # 1. 与 mimo_dlib 的通道级导向矢量对比（n_sub_row=1 退化为普通 URA）
    cfg = mmdlib.ant_config(n_row=N_ROW, n_sub_row=1, n_col=N_COL, n_polar=1, freq=FREQ,
                            dx_wave=DX_WAVE, dy_wave=DY_WAVE)
    a_lib = mmdlib._steer(cfg, np.deg2rad(THETA0), np.deg2rad(PHI0))
    a_sep = _ura_steer(x_wave, y_wave, u0, v0)
    err_lib = float(np.max(np.abs(a_lib - a_sep * np.exp(-1j * np.angle(np.vdot(a_lib, a_sep))))))
    print(f"[1] 与 mimo_dlib._steer 的最大误差（去公共相位）：{err_lib:.3e}")

    # 2. 可分离 MRT 权值与方向图乘积
    a_row = _steer_1d(y_wave, v0)
    a_col = _steer_1d(x_wave, u0)
    w_row = np.conj(a_row) / np.linalg.norm(a_row)
    w_col = np.conj(a_col) / np.linalg.norm(a_col)
    w_sep = np.kron(w_row, w_col)
    w_full = np.conj(a_sep) / np.linalg.norm(a_sep)
    err_w = float(np.linalg.norm(w_sep - w_full))  # 归一化权值应完全一致
    resp_full = _pattern(w_sep, a_sep)
    resp_prod = _pattern(w_row, a_row) * _pattern(w_col, a_col)
    err_prod = abs(resp_full - resp_prod) / abs(resp_full)
    print(f"[2] 可分离 MRT 权值误差：{err_w:.3e}；方向图乘积误差：{err_prod:.3e}")

    _plot_pattern_2d(w_sep, x_wave, y_wave)
    _plot_grating(x_wave)

    # 3. 笛卡尔网格 4 波束：全维 ZF 与可分离 ZF 的 Kronecker 等价性
    u_set, v_set = np.array([0.2, 0.5]), np.array([-0.3, 0.1])
    a_row_set = np.stack([_steer_1d(y_wave, vv) for vv in v_set])  # (2, n_row)
    a_col_set = np.stack([_steer_1d(x_wave, uu) for uu in u_set])  # (2, n_col)
    a_mat = np.kron(a_row_set, a_col_set)  # (4, n_row*n_col)，行序 (i,j)
    w_full_zf = _zf_weights(a_mat, 0.0)  # 无对角加载：Kronecker 结构严格成立
    w_row_zf = _zf_weights(a_row_set, 0.0)
    w_col_zf = _zf_weights(a_col_set, 0.0)
    w_sep_zf = np.kron(w_row_zf, w_col_zf)
    err_zf = float(np.linalg.norm(w_full_zf - w_sep_zf) / np.linalg.norm(w_full_zf))
    c_full = a_mat @ w_full_zf.T
    c_sep = a_mat @ w_sep_zf.T
    off_full = float(np.max(np.abs(c_full - np.eye(4))))
    off_sep = float(np.max(np.abs(c_sep - np.eye(4))))
    # 对角加载后 Kronecker 严格等价被打破，残差随加载量增大
    w_full_ld = _zf_weights(a_mat, 1e-6)
    w_sep_ld = np.kron(_zf_weights(a_row_set, 1e-6), _zf_weights(a_col_set, 1e-6))
    err_ld = float(np.linalg.norm(w_full_ld - w_sep_ld) / np.linalg.norm(w_full_ld))
    print(f"[3] 网格 4 波束 ZF（无加载）：可分离权值相对误差 {err_zf:.3e}；"
          f"流间残余 max|C-I|：全维 {off_full:.3e}，可分离 {off_sep:.3e}")
    print(f"[3] 对角加载 α=1e-6 后：可分离权值相对误差 {err_ld:.3e}（加载破坏严格可分离）")
    _plot_zf(a_mat, w_full_zf, w_sep_zf)

    # 4. 位置扰动对可分离性的影响
    errs = _plot_jitter(x_wave, y_wave)
    for sig, err in zip(JITTER_SIGMA, errs):
        print(f"[4] σ={sig:.2f}λ：最优可分离近似误差 {err * 100:.3f}%")

    print(f"图片已保存：{FIG_DIR}")


if __name__ == "__main__":
    main()
    print("Good luck!!!")
