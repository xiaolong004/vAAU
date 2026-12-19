"""
功能：VA AU 天线数 × DPD/PA 失真仿真测试（nant_dissnr）
依据：GUI 用例「天线数变化 + DPD和PA后失真信噪比变化联合仿真」（与 test_all TC-06 一致）
主体：A=天线数 n_ant(8,16,32,64)，B=DPD/PA 后失真 SNR dis_snr(15,25,35,45,55)，20 点；
      流数固定 n_port=4（theta/phi 取方向池前 4 个），n_ant 按 N_ANT_MAP 映射阵列三键
      （n_sub_row 均为 3），CFR 门限关闭
实现：
  1. 复用 test_all.py 的链路执行与指标计算（_run_scan_combs / run_one_combo）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
      （无 summary、无 channels.csv、无 details/ 子目录）
用法：
  py -3 GUI/simu_case/nant_dissnr.py          # 运行用例并生成报告、图与 PDF
作者：戴征坚
版本号：V1.0
修改日期：2026/11/09
"""

# region 导入库
import argparse
import copy
import json
import re
import shutil
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

if getattr(sys, "frozen", False):  # 打包后：脚本在 _MEIPASS/simu_case，项目根为 _MEIPASS
    ROOT = Path(getattr(sys, "_MEIPASS"))
else:  # 源码运行：脚本在 GUI/simu_case，项目根在上三级目录
    ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))  # 本目录（simu_case），保证可导入 test_all
sys.path.insert(0, str(ROOT / "simu"))
sys.path.insert(0, str(ROOT / "lib" / "dLib"))

import test_all as ta
import direction_detect as dd  # simu 目录在 sys.path（提供各 n_ant 的 8 流准正交方向池）
# endregion

# region 全局参数
CASE_NAME = "天线数变化 + DPD和PA后失真信噪比变化联合仿真"  # str，GUI 中文选项名（报告目录名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
NANT_A = ta.NANT_A  # 天线数取值（与 GUI 一致）：8,16,32,64
DIS_B = ta.DIS_B  # DPD/PA 后失真 SNR 取值（与 GUI 一致）：15,25,35,45,55
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
N_ANT_MAP = {  # n_ant 与阵列三键 (n_row, n_col, n_sub_row) 映射，n_sub_row 均为 3
    8: (2, 4, 3),
    16: (4, 4, 3),
    32: (4, 8, 3),
    64: (8, 8, 3),
}
# 流方向池：(theta, phi) 度，取自 direction_detect.py 的 DIR_POOLS[64]；
# 本用例固定 n_port=4，只取前 4 个方向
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
_MARKERS = ["*", ".", "^", "v", "s", "x", "o", "D"]  # list[str]，各流曲线节点标记
# endregion


def _demote_headings(text: str):
    """只保留 "N. " 一级章节与 "N.M " 二级章节进大纲，其余标题改成加粗大字。

    Args:
        text (str): 原始 Markdown 文本。

    Returns:
        text_out (str): 处理后的 Markdown 文本。

    Author: 戴征坚
    """
    keep = re.compile(r"^(?:\d\.\s|\d\.\d\s)")
    out = []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.+)$", line)
        if m and not keep.match(m.group(2)):
            size = {1: 1.5, 2: 1.3}.get(len(m.group(1)), 1.2)
            out.append(f'<div style="font-size:{size:g}em;font-weight:bold;">{m.group(2)}</div>')
        else:
            out.append(line)
    return "\n".join(out) + "\n"


def _make_case():
    """构造 GUI「天线数变化 + DPD和PA后失真信噪比变化联合仿真」用例（与 test_all TC-06 一致）。

    Returns:
        case (dict): 用例注册表条目，供 ta.run_case 执行。

    Author: 戴征坚
    """
    return dict(
        id="TC-06", name="天线数变化 + DPD和PA后失真信噪比变化联合仿真", dir="06_dpdpa_nant", batch=4,
        desc="阵列规模与 DPD/PA 后失真的交互",
        a=("n_ant",), a_values=NANT_A,
        b=("TRANS", "dis_snr", "dis_snr"), b_values=DIS_B, n_rand=5,
        fixed={"MIMO": {"n_port": 4}, "TRANS": {"cfr_gate": 0.0}},
        sec12_title="默认参数的测试效果",
        sec12_items=[
            '<div style="color:#1e88e5;font-family:SimHei;margin-left:2em;">1. 默认DPD+PA的残余失真相关度为0.5，'
            '考虑到随机特性导致的结果测试偏差，仿真中做了5次随机并平均后得到结果</div>',
            "2. 默认参数 AAU 链路除残余功放失真外无其他的失真。即：数字位宽足够，CFR 旁路，硬件链路理想，AC 残差为 0",
            "3. 4流配置，无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            "4. nant遍历：[8,16,32,64]，DPD失真后SNR遍历：[15,25,35,45,55]dB",
        ],
    )


def _run_combs(case, jobs):
    """运行 A/B 双循环：A=天线数（从其准正交方向池取方向），B=DPD/PA 后失真 SNR。

    Args:
        case (dict): 用例注册表条目。
        jobs (int): 并行进程数。

    Returns:
        recs (list): 指标记录二维列表 [iA][iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.time()
    pool = ProcessPoolExecutor(max_workers=jobs) if jobs > 1 else None
    n_rep = int(case["n_rand"])
    base = ta.run_seed()
    recs = []
    for iA, n_ant in enumerate(case["a_values"]):
        row = []
        for iB, dis_snr in enumerate(case["b_values"]):
            reps = []
            for rep in range(n_rep):
                cfg = copy.deepcopy(ta.BASELINE)
                ta._apply_fixed(cfg, case["fixed"])
                n_row, n_col, n_sub_row = dd.ARRAY_POOL[int(n_ant)]  # 与方向池同源的阵列几何
                cfg["MIMO"].update(n_row=n_row, n_col=n_col, n_sub_row=n_sub_row)
                n_port = int(cfg["MIMO"]["n_port"])
                dirs = [dd.DIR_POOLS[int(n_ant)][i] for i in ta.dir_idx(n_port)]
                cfg["MIMO"]["theta"] = [d[0] for d in dirs]
                cfg["MIMO"]["phi"] = [d[1] for d in dirs]
                ta._apply_param(cfg, case["b"], dis_snr)
                np.random.seed((base + 1000 * iA + 100 * iB + rep + 7) % 2**32)  # 每次不同随机种子
                reps.append(ta.run_one_combo(cfg, pool))
            rec = ta.avg_recs(reps)
            row.append(rec)
            print(f"[{case['id']}] n_ant={n_ant}_dis={dis_snr} 完成（{n_rep} 次平均），"
                  f"UE 平均 EVM {rec['ue_evm_avg']:.2f}%，耗时 {time.time() - t0:.0f}s", flush=True)
        recs.append(row)
    if pool is not None:
        pool.shutdown()
    trans = copy.deepcopy(ta.BASELINE["TRANS"])
    for key, value in case["fixed"].get("TRANS", {}).items():
        trans[key] = value
    return recs, trans


def _plot_nant_one(path: Path, xs: list, recs_1d: list, title, x_title: str,
                   ylabel: str, data_key: str):
    """单幅 EVM 趋势图：通道平均 + 各流 UE（带节点标记，无理论流曲线）。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值（PA失真SNR）。
        recs_1d (list): 沿横轴方向的指标记录一维列表。
        title (str): 图标题。
        x_title (str): 横轴说明。
        ylabel (str): 纵轴说明。
        data_key (str): evm/snr。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    clip = lambda y: np.clip(y, -10, 200)
    n_port = recs_1d[0]["n_port"]
    ax.plot(xs, clip([r[f"{data_key}_avg"] for r in recs_1d]), "k--", label="通道平均")
    for i in range(n_port):
        ax.plot(xs, clip([r[f"ue_{data_key}"][i] for r in recs_1d]), "-",
                marker=_MARKERS[i], label=f"UE{i}")
    ax.set_xlabel(x_title), ax.set_ylabel(ylabel)
    ax.grid(True, which="both"), ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_gain_one(path: Path, xs: list, recs_1d: list, title, x_title: str, th_gain: float):
    """单幅 SNR 收益图：各流 OTA 收益（UE SNR − 通道平均SNR）+ 理论收益直线。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值（PA失真SNR）。
        recs_1d (list): 沿横轴方向的指标记录一维列表。
        title (str): 图标题。
        x_title (str): 横轴说明。
        th_gain (float): 理论 SNR 收益（dB），= 10·log10(n_ant/n_port)。

    Author: 戴征坚
    """
    fig, ax = plt.subplots(figsize=(7, 4.5))
    n_port = recs_1d[0]["n_port"]
    for i in range(n_port):
        ax.plot(xs, [r["ue_snr"][i] - r["snr_avg"] for r in recs_1d], "-",
                marker=_MARKERS[i], label=f"UE{i}")
    ax.axhline(th_gain, color="k", linestyle="--", linewidth=1.2,
               label=f"理论 {th_gain:.2f} dB")
    ax.set_xlabel(x_title), ax.set_ylabel("SNR 收益 (dB)")
    ax.grid(True), ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_nant(fig_dir: Path, a_values: list, b_values: list, recs: list):
    """逐 A 绘制 EVM 与 SNR 收益图（无 SNR 趋势图），返回 (文件名, 中文说明) 列表。

    Args:
        fig_dir (Path): 图片目录。
        a_values (list): A 取值（天线数）。
        b_values (list): B 取值（PA失真SNR）。
        recs (list): 指标记录二维列表 [iA][iB]。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表（每 A 两幅）。

    Author: 戴征坚
    """
    b_cn = "PA 失真 SNR (dB)"
    figs = []
    for iA, a_val in enumerate(a_values):
        n_port = recs[iA][0]["n_port"]
        n_ant = recs[iA][0]["n_ant"]
        th_gain = 10 * np.log10(n_ant / n_port)
        a_txt = f"天线数={a_val}"
        evm_f = f"evm_nant{a_val}.png"
        _plot_nant_one(fig_dir / evm_f, b_values, recs[iA], a_txt, b_cn,
                       "EVM×100 (%)", "evm")
        figs.append((evm_f, f"{a_txt}：各流 UE EVM(%) 随{b_cn}的变化"))
        gain_f = f"gain_nant{a_val}.png"
        _plot_gain_one(fig_dir / gain_f, b_values, recs[iA], a_txt, b_cn, th_gain)
        figs.append((gain_f, f"{a_txt}：各流 UE OTA SNR 收益(dB) 随{b_cn}的变化"
                             f"（理论 {th_gain:.2f} dB）"))
    return figs


def _hw_setting_table(md, trans: dict):
    """传导硬件设置两列表：CFR门限/链路白噪声SNR/位宽/trans定标与功率/两个平坦度。
    （B 遍历参数 PA 失真 SNR 不含在此表，见"遍历参数"）

    Args:
        md (TextIO): 报告文件句柄。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    pairs = [
        ("CFR 门限 (dBFS)", trans["cfr_gate"]),
        ("链路白噪声 SNR (dB)", trans["nois_snr"]),
        ("中频链路位宽 (bit)", trans["nbit_trans"]),
        ("trans 定标/功率（中频功率定标, dBFS）", trans["pwr_trans"]),
        ("通道相同平坦度", trans["flat_same"]),
        ("通道差异平坦度", trans["flat_diff"]),
    ]
    rows = []
    for k in range(0, len(pairs), 2):
        left = pairs[k]
        right = pairs[k + 1] if k + 1 < len(pairs) else ("", "")
        rows.append([left[0], ta._fmt_cfg_val(left[1]), right[0], ta._fmt_cfg_val(right[1])])
    ta._two_col_table(md, "传导硬件设置", ["参数", "值", "参数", "值"], rows)


def _dir_pool_table(md, a_values: list, n_port: int):
    """附录流方向池：各 n_ant 从 DIR_POOLS[n_ant] 取指定索引的准正交方向。

    Args:
        md (TextIO): 报告文件句柄。
        a_values (list): A 取值（天线数）。
        n_port (int): 固定流数。

    Author: 戴征坚
    """
    ta._out(f"\n方向池方位（各 n_ant 取 direction_detect.DIR_POOLS[n_ant] 的指定方向，"
            f"破零 pinv {SNR_PINV:.0f}dB 时流间干扰 < 50dB）：", md)
    rows = []
    for n_ant in a_values:
        for i in ta.dir_idx(n_port):
            d = dd.DIR_POOLS[int(n_ant)][i]
            rows.append([n_ant, i, f"{d[0]:g}", f"{d[1]:g}"])
    ta._table(md, "各 n_ant 选用的流方向", ["n_ant", "流", "theta(度)", "phi(度)"], rows)


def _write_detail(md, heading: str, b_values: list, recs_1d: list, trans: dict):
    """写单个外循环（天线数=*）的明细（附录 4.3 起）。

    通道功率每个外循环仅打印一次；不同 PA 失真 SNR 只打印通道 SNR/EVM（不打印功率）。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 外循环标题（4.3 天线数=*）。
        b_values (list): B 取值（PA 失真 SNR）。
        recs_1d (list): 沿 B 方向的指标记录一维列表 [iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    rec0 = recs_1d[0]
    n_ch = len(rec0["pwr_ch"])
    ta._out(f"\n### {heading}", md)

    # 通道功率（每个外循环仅打印一次）
    p_headers = []
    for _ in range(4):
        p_headers += ["通道", "功率"]
    p_rows = []
    for start in range(0, n_ch, 4):
        block = []
        for k in range(start, min(start + 4, n_ch)):
            block += [f"ch{k}", f"{rec0['pwr_ch'][k]:.1f}"]
        for _ in range(len(p_headers) // 2 - len(block) // 2):
            block += ["", ""]
        p_rows.append(block)
    ta._table(md, "通道功率(dBFS)", p_headers, p_rows)

    # 各 PA 失真 SNR 通道 SNR/EVM（不打印功率）
    for iB, b_val in enumerate(b_values):
        rec = recs_1d[iB]
        s_headers = []
        for _ in range(4):
            s_headers += ["通道", "SNR/EVM"]
        s_rows = []
        for start in range(0, n_ch, 4):
            block = []
            for k in range(start, min(start + 4, n_ch)):
                block += [f"ch{k}", ta._se1(rec['snr_ch'][k], rec['evm_ch'][k])]
            for _ in range(len(s_headers) // 2 - len(block) // 2):
                block += ["", ""]
            s_rows.append(block)
        ta._table(md, f"DPD失真SNR={b_val} dB", s_headers, s_rows)


def _write_report(case, recs, trans):
    """写 nant_dissnr 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

    Args:
        case (dict): 用例注册表条目。
        recs (list): 指标记录二维列表 [iA][iB]。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    case_dir = REPORT_ROOT
    fig_dir = case_dir / "figs"
    for d in (case_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    for old in fig_dir.glob("*.png"):
        old.unlink()

    a_label = "n_ant" if len(case["a"]) == 1 else (
        case["a"][3] if len(case["a"]) == 4 else case["a"][2])
    b_label = case["b"][3] if len(case["b"]) == 4 else case["b"][2]
    a_values, b_values = case["a_values"], case["b_values"]
    a_cn = ta._AB_CN.get(a_label, a_label)
    b_cn = "DPD失真SNR"  # 表头不带单位（单位写在表格说明）
    n_port = recs[0][0]["n_port"]

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/07", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真多流场景下，不同天线数的、不同DPD+PA后残余失真大小下的接收UE的OTA收益", md)
    ta._out("2. A/B两个参数循环仿真用例，A参数：天线数，B参数：DPD+PA后残余的失真大小", md)
    _blue = "color:#1e88e5;font-family:SimHei;"
    ta._out(f'<div style="{_blue}margin-left:2em;">3. 预期测试结果：DPD残余失真对于多流信号，'
            '由于输入每个功放的复信号存在差异，有一定的OTA收益，且跟天线数、各个功放的残余失真相关度、'
            'BF矩阵系数都有关：</div>', md)
    ta._out(f'<div style="{_blue}margin-left:4em;">（1）同等流数下，信号天线数越多的OTA收益越大</div>', md)
    ta._out(f'<div style="{_blue}margin-left:4em;">（2）DPD+PA的残余失真相关性越小，通道相关性越低（接近白噪声），OTA收益越大</div>', md)
    ta._out(f'<div style="{_blue}margin-left:4em;">（3）BF的系数会影响各个通道的残余失真的相关性，因此也会影响OTA收益。</div>', md)
    ta._out("\n### 遍历参数", md)
    ta._out(f"\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    total = len(a_values) * len(b_values) * case["n_rand"]
    ta._out("\n| 角色 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in a_values)} |", md)
    ta._out(f"| B（内循环） | {b_cn} | {', '.join(str(v) for v in b_values)} |", md)
    ta._out(f"| 循环次数 | - | {total} 点 |", md)
    ta._out("\n**n_ant 阵列映射**（n_row×n_col×n_sub_row）：", md)
    ta._two_col_table(md, "n_ant 阵列映射", ["n_ant", "n_row", "n_col", "n_sub_row"],
                      [[k, v[0], v[1], v[2]] for k, v in N_ANT_MAP.items() if k in a_values])
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    ta._out("\n2. **流数与 BF 方位固定**（n_port=4，俯仰/方位角见附录：流方向池）", md)
    ta._out("\n3. **无流间干扰**（基带 SNR 和流间干扰 SNR > 50dB）", md)
    ta._out("\n4. 其他用户设置的具体参数，见附录：用户设置详细数据。", md)

    # 2 仿真结果：汇总表 + 图（两幅一行）
    ta._out("\n## 2. 仿真结果", md)
    max_port = max(recs[iA][0]["n_port"] for iA in range(len(a_values)))
    ta._out("\n### 2.1 EVM和SNR仿真结果", md)
    evm_headers = [a_cn, b_cn, "通道平均EVM"] + [f"UE{i} EVM" for i in range(max_port)]
    evm_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            evm_rows.append([a_val, b_val, f"{rec['evm_avg']:.2f}"] + [
                f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)])
    ta._table(md, "通道平均EVM和UE解调EVM（EVM：%，DPD失真SNR：dB）", evm_headers, evm_rows)

    snr_headers = [a_cn, b_cn, "通道平均SNR", "理论收益"] \
        + [f"UE{i} OTA收益" for i in range(max_port)]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            row = [a_val, b_val, f"{rec['snr_avg']:.2f}",
                   f"{10 * np.log10(rec['n_ant'] / rec['n_port']):.2f}"] + [
                f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)]
            snr_rows.append(row)
    ta._table(md, "OTA的SNR收益值（SNR/收益：dB，DPD失真SNR：dB）", snr_headers, snr_rows)

    figs = _plot_nant(fig_dir, a_values, b_values, recs)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：32/64 通道 4 流下，满足 QAM EVM 门限的最小 DPD 失真 SNR
    qams = [("64QAM", 8.0), ("256QAM", 3.5), ("1024QAM", 2.5)]
    iA_map = {a_val: iA for iA, a_val in enumerate(a_values)}
    metric_ch = lambda r: r["evm_avg"]
    metric_ue = lambda r: float(np.max(r["ue_evm"][:r["n_port"]]))

    def _min_snr(n_ant, metric, th):
        iA = iA_map.get(n_ant)
        if iA is None:
            return None
        for iB, snr in enumerate(b_values):
            if metric(recs[iA][iB]) <= th:
                return snr
        return None

    def _seg(n_ant, metric):
        segs = []
        for name, th in qams:
            v = _min_snr(n_ant, metric, th)
            segs.append(f"{name}(≤{th:g}%) " + (f"≥{v:g} dB" if v is not None else "不满足"))
        return f"{n_ant}通道：" + "，".join(segs)

    ants = [n for n in (32, 64) if n in iA_map]
    data_items = ["1. EVM 门限：64QAM ≤ 8%、256QAM ≤ 3.5%、1024QAM ≤ 2.5%。",
                  "2. 32/64 通道、4 流，按通道平均EVM 满足门限的最小 DPD 失真 SNR："]
    for k, n in enumerate(ants, 1):
        data_items.append(f"（{k}）{_seg(n, metric_ch)}")
    data_items.append("3. 按 UE EVM（所有 UE 均满足）满足门限的最小 DPD 失真 SNR：")
    for k, n in enumerate(ants, 1):
        data_items.append(f"（{k}）{_seg(n, metric_ue)}")
    data_items.append("4. 说明：DPD+PA 残余失真越强（失真 SNR 越低），EVM 越大、OTA 收益越低；"
                      "同等流数下天线数越多，DPD 残余失真的通道相关性越低（越接近白噪声），OTA 收益越大。")
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0][0], trans, cfg_show, data_items)

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 流方向池 / 4.3 各组合明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    excl = ta._excluded_keys(case["a"], case["b"])
    excl.setdefault("MIMO", []).extend(["theta", "phi"])  # 方向随 n_ant 变化，不在报告中展示
    ta._fixed_param_table(md, cfg_show, excl)
    for iA, a_val in enumerate(a_values):
        _write_detail(md, f"4.{3 + iA} 天线数={a_val}", b_values,
                      [recs[iA][iB] for iB in range(len(b_values))], trans)
    md.close()
    ta.finalize_report(report_path, case)
    report_path.write_text(_demote_headings(report_path.read_text(encoding="utf-8")), encoding="utf-8")
    outs = ta.emit_reports(report_path, case_dir, REPORT_NAME, not NO_PDF, WANT_HTML, WANT_MD,
                           _write_pdf, _write_html)
    report_path.unlink()  # 删除中间 md
    if not WANT_MD:  # 保留 md 时需保留 figs 图片目录
        shutil.rmtree(fig_dir, ignore_errors=True)
    if outs:
        print(f"[{case['id']}] 报告完成：{case_dir / outs[0]}（{'/'.join(outs)}）", flush=True)
    else:
        print(f"[{case['id']}] 未生成报告（未勾选任何输出格式）", flush=True)


def _write_html(report_path: Path, html_path: Path):
    """把 report.md 转成单文件网页 HTML（SimHei 中文字体，图片以 base64 内嵌）。

    Args:
        report_path (Path): report.md 路径。
        html_path (Path): 输出的 HTML 路径。

    Author: 戴征坚
    """
    import base64
    import markdown
    import re

    md_text = report_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    for m in re.finditer(r'src="(figs/[^"]+)"', html_body):
        img = report_path.parent / m.group(1)
        if img.exists():
            b64 = base64.b64encode(img.read_bytes()).decode("ascii")
            html_body = html_body.replace(
                m.group(0), f'src="data:image/{img.suffix[1:]};base64,{b64}"')
    html = f"""<!DOCTYPE html><html lang="zh"><head><meta charset="utf-8">
<title>{REPORT_NAME}</title><style>
body {{ font-family: SimHei, sans-serif; font-size: 10.5pt; line-height: 1.5; margin: 24px; }}
p {{ text-indent: 2em; }}
h1, h2, h3, h4, h5, h6 {{ font-family: SimHei; font-weight: bold; }}
h2 {{ font-size: 15.5pt; font-style: italic; }}
h3 {{ font-size: 13.5pt; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 4px 0; }}
th, td {{ border: 1px solid #999; padding: 3px 6px; font-size: 8.5pt; }}
th {{ background-color: #eee; }}
img {{ max-width: 100%; }}
</style></head><body>{html_body}</body></html>"""
    html_path.write_text(html, encoding="utf-8")
    print(f"[HTML] 网页完成：{html_path}", flush=True)


def _write_pdf(report_path: Path, pdf_path: Path):
    """把 report.md 转成 PDF（xhtml2pdf，SimHei 中文字体）。

    Args:
        report_path (Path): report.md 路径。
        pdf_path (Path): 输出的 PDF 路径。

    Author: 戴征坚
    """
    import markdown
    from xhtml2pdf import pisa
    from xhtml2pdf.config.resources import PERMISSIVE_POLICY

    md_text = report_path.read_text(encoding="utf-8")
    html_body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    fig_abs = (report_path.parent / "figs").as_posix()  # 图片绝对路径，供 xhtml2pdf 读取
    html_body = html_body.replace('src="figs/', f'src="{fig_abs}/')
    italic = ta.italic_font_path()
    face_css = ""
    head_family = "SimHei"
    if italic is not None:
        face_css = f"@font-face {{ font-family: SimHeiI; src: url('{italic.as_posix()}'); }}\n"
        head_family = "SimHeiI"
    html = f"""<html><head><meta charset="utf-8"><style>
{face_css}@font-face {{ font-family: SimHei; src: url('{FONT_TTF.as_posix()}'); }}
body {{ font-family: SimHei; font-size: 10.5pt; line-height: 1.4; -pdf-word-wrap: CJK; }}
p {{ text-indent: 2em; }}
h1, h2, h3, h4, h5, h6 {{ font-family: SimHei; font-weight: bold; }}
h2 {{ font-family: {head_family}; font-size: 15.5pt; font-style: italic; }}
h3 {{ font-family: {head_family}; font-size: 13.5pt; font-style: italic; }}
table {{ border-collapse: collapse; width: 100%; margin: 4px 0; }}
th, td {{ border: 1px solid #999; padding: 3px 6px; font-size: 8.5pt; }}
th {{ background-color: #eee; }}
img {{ max-width: 100%; }}
</style></head><body>{html_body}</body></html>"""
    with open(pdf_path, "wb") as f:
        pisa.CreatePDF(html, dest=f, encoding="utf-8", path=str(report_path.parent),
                       resource_policy=PERMISSIVE_POLICY)
    print(f"[PDF] 报告完成：{pdf_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="VA AU 天线数 × DPD/PA 失真仿真测试")
    parser.add_argument("--summary", action="store_true",
                        help="（已废弃）仅从既有 report.md 重建 summary.md，不再生成 summary")
    parser.add_argument("--outdir", type=str, default=None,
                        help="报告输出目录（默认 测试报告，直接输出到该目录）")
    parser.add_argument("--name", type=str, default=None,
                        help="报告文件名（不含扩展名，默认用用例中文名）")
    parser.add_argument("--html", action="store_true",
                        help="同时生成单文件网页 HTML（默认仅生成 PDF）")
    parser.add_argument("--md", action="store_true",
                        help="同时生成 .md 测试报告")
    parser.add_argument("--no-pdf", action="store_true",
                        help="不生成 PDF（如仅需网页）")
    parser.add_argument("--config", type=str, default=None,
                        help="参数覆盖 JSON（GUI 参数设置页导出，仅覆盖有改动的项）")
    parser.add_argument("--ab", type=str, default=None,
                        help="参数A覆盖：键=值1,值2,...（来自 GUI 参数A，仅数值类）")
    parser.add_argument("--ab-b", type=str, default=None,
                        help="参数B覆盖：键=值1,值2,...（来自 GUI 参数B，仅数值类）")
    args = parser.parse_args()

    if args.summary:
        print("--summary 已废弃：本用例不再生成 summary.md，直接运行即可", flush=True)
        sys.exit(0)
    if args.outdir:
        global REPORT_ROOT
        REPORT_ROOT = Path(args.outdir)
    if args.name:
        global REPORT_NAME
        REPORT_NAME = args.name
    global WANT_HTML, WANT_MD, NO_PDF
    WANT_HTML = args.html
    WANT_MD = args.md
    NO_PDF = args.no_pdf
    if args.config:
        with open(args.config, encoding="utf-8-sig") as _f:
            _over = json.load(_f)
        for _cat, _d in _over.items():
            ta.BASELINE[_cat].update(_d)

    ta.REPORT_ROOT = REPORT_ROOT
    ta.DIR_POOL = DIR_POOL  # 使用本文件自带的方向池（不依赖 test_all 的池）
    ta.N_ANT_MAP = N_ANT_MAP  # 使用本文件映射（n_sub_row 均为 3），不依赖 test_all 的池
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)

    case = _make_case()
    if args.ab:
        ta._apply_ab_override(case, "a", args.ab)
    if args.ab_b:
        ta._apply_ab_override(case, "b", args.ab_b)

    t_all = time.time()
    recs, trans = _run_combs(case, 6)
    _write_report(case, recs, trans)
    print(f"总耗时 {time.time() - t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
    print("Good luck!!!")
