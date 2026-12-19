"""
功能：VA AU 天线数 × 失真相关性仿真测试（nant_discorr）
依据：GUI 用例「天线数变化+失真相关性变化联合仿真」（与 test_all TC-14 一致）
主体：A=天线数 n_ant(16,32,64)，B=通道残余失真相关度(0,0.2,0.4,0.6,0.8,1)，18 点；
      流数固定 n_port=4（theta/phi 取各 n_ant 方向池前 4 个），DPD+PA 残余失真 SNR 固定 20 dB，
      CFR 门限关闭、无白噪声、无 AC 残差；B 对应 TRANS.dis_diff_ratio = 1 - 相关度
实现：
  1. 复用 test_all.py 的链路执行与指标计算（run_one_combo / avg_recs）
  2. 报告与绘图为本文件独立实现（测试用例说明/仿真结果/结论/附录详细数据，附录数据直接嵌入）
  3. 报告直接输出到 测试报告/ 目录（项目根），生成 <用例中文名>.html / .pdf（无 .md、无子目录、无 figs）
用法：
  py -3 GUI/simu_case/nant_discorr.py         # 运行用例并生成报告、图与 PDF
作者：戴征坚
版本号：V1.0
修改日期：2026/11/27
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
CASE_NAME = "天线数变化+失真相关性变化联合仿真"  # str，GUI 中文选项名（报告文件名）
REPORT_ROOT = ROOT / "测试报告"  # 报告直接输出到该目录（不再建 <用例名> 子目录）
REPORT_NAME = CASE_NAME  # 报告文件名（不含扩展名）：生成 <REPORT_NAME>.pdf / .html
WANT_HTML = False  # 是否同时生成单文件网页 HTML（--html 置 True，默认仅 PDF）
WANT_MD = False  # 是否同时生成 .md 测试报告（--md 置 True）
NO_PDF = False  # 是否不生成 PDF（--no-pdf 置 True）
FONT_TTF = ROOT / "lib" / "simhei.ttf"  # Path，PDF 中文渲染字体（黑体，已在 .gitignore 忽略）
NANT_A = [16, 32, 64]  # 天线数取值（与 GUI 一致）：16,32,64
CORR_B = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]  # 通道残余失真相关度取值：0~1
DIS_SNR = 20.0  # float，DPD+PA 残余失真 SNR 固定值 (dB)
NOIS_SNR = 50.0  # float，链路白噪声 SNR (dB)，50 dB 等效忽略
N_RAND = 5  # int，每个遍历点的随机平均次数（残余失真 LUT 为随机生成）
FREQ = 3500.0  # float，工作频率 MHz
DX_WAVE = 0.5  # float，列间距（波长，与 test_all 口径一致）
DY_WAVE = 0.5  # float，行间距（波长）
SNR_PINV = 35.0  # float，ZF 正则化等效 SNR (dB)
N_ANT_MAP = {k: dd.ARRAY_POOL[k] for k in NANT_A}  # dict，n_ant -> (n_row, n_col, n_sub_row)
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
    """构造 GUI「天线数变化+失真相关性变化联合仿真」用例（与 test_all TC-14 一致）。

    Returns:
        case (dict): 用例注册表条目，供 ta.run_case 执行。

    Author: 戴征坚
    """
    return dict(
        id="TC-14", name=CASE_NAME, dir="14_discorr_nant", batch=6,
        desc="天线数与 DPD+PA 残余失真相关性对 OTA 收益的影响",
        a=("n_ant",), a_values=NANT_A,
        b=("TRANS", "dis_diff_ratio", "dis_diff_ratio"), b_values=CORR_B, n_rand=N_RAND,
        fixed={"MIMO": {"n_port": 4},
               "TRANS": {"cfr_gate": 0.0, "dis_snr": DIS_SNR, "nois_snr": NOIS_SNR}},
        sec12_title="默认参数的测试效果",
        sec12_items=[
            "1. 默认参数 AAU 链路仅添加残余失真。即：数字位宽足够，CFR 旁路，无白噪声，"
            "硬件链路理想，AC 残差为 0",
            "2. 4流配置，无流间干扰，即基带各流正交（流间隔离 > 50dB）",
            f"3. DPD+PA残余失真大小恒定SNR={DIS_SNR:g}dB",
            "4. nant遍历：[16,32,64]，失真相关性遍历：[0,0.2,0.4,0.6,0.8,1]",
            f"5. 每个遍历点做 {N_RAND} 次随机平均（残余失真 LUT 随机生成），以降低统计偏差",
        ],
    )


def _run_combs(case, jobs):
    """运行 A/B 双循环：A=天线数（从其准正交方向池取方向），B=通道残余失真相关度。

    相关度 c 通过 TRANS.dis_diff_ratio = 1 - c 写入配置：差异失真占比越小，通道间越相关。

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
        for iB, corr in enumerate(case["b_values"]):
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
                ta._apply_param(cfg, case["b"], 1.0 - float(corr))  # 相关度 -> 差异失真占比
                np.random.seed((base + 1000 * iA + 100 * iB + rep + 11) % 2**32)  # 每次不同随机种子
                reps.append(ta.run_one_combo(cfg, pool))
            rec = ta.avg_recs(reps)
            row.append(rec)
            print(f"[{case['id']}] n_ant={n_ant}_corr={corr:g} 完成（{n_rep} 次平均），"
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
    """单幅 EVM 趋势图：通道平均 + 各流 UE（带节点标记）。

    Args:
        path (Path): 保存路径。
        xs (list): 横轴取值（失真相关度）。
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
        xs (list): 横轴取值（失真相关度）。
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
    ax.axhline(0.0, color="gray", linestyle=":", linewidth=1.0, label="0 dB")
    ax.set_xlabel(x_title), ax.set_ylabel("SNR 收益 (dB)")
    ax.grid(True), ax.legend(fontsize=7, ncol=2)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_nant(fig_dir: Path, a_values: list, b_values: list, recs: list):
    """逐 A 绘制 EVM 与 SNR 收益图，返回 (文件名, 中文说明) 列表。

    Args:
        fig_dir (Path): 图片目录。
        a_values (list): A 取值（天线数）。
        b_values (list): B 取值（失真相关度）。
        recs (list): 指标记录二维列表 [iA][iB]。

    Returns:
        figs (list[tuple[str, str]]): (文件名, 中文说明) 列表（每 A 两幅）。

    Author: 戴征坚
    """
    b_cn = "失真相关度"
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
    """传导硬件设置两列表（失真相关度为遍历变量，不在本表展示）。

    Args:
        md (TextIO): 报告文件句柄。
        trans (dict): 叠加用例固定项后的 TRANS 配置。

    Author: 戴征坚
    """
    pairs = [
        ("CFR 门限 (dBFS)", trans["cfr_gate"]),
        ("PA 失真 SNR (dB)", trans["dis_snr"]),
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


def _write_detail(md, heading: str, b_values: list, recs_1d: list):
    """写单个外循环（天线数=*）的明细（附录 4.2 起）。

    通道功率每个外循环仅打印一次；不同相关度只打印通道 SNR/EVM（不打印功率）。

    Args:
        md (TextIO): 报告文件句柄。
        heading (str): 外循环标题（4.2 天线数=*）。
        b_values (list): B 取值（失真相关度）。
        recs_1d (list): 沿 B 方向的指标记录一维列表 [iB]。

    Author: 戴征坚
    """
    rec0 = recs_1d[0]
    n_ch = len(rec0["pwr_ch"])
    ta._out(f"\n### {heading}", md)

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
        ta._table(md, f"失真相关度={b_val:g}", s_headers, s_rows)


def _write_report(case, recs, trans):
    """写 nant_discorr 的 report.md（测试用例说明/仿真结果/结论/附录详细数据）。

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

    a_values, b_values = case["a_values"], case["b_values"]
    a_cn = "天线数"
    b_cn = "失真相关度"  # 表头不带单位（无量纲，取值 0~1）
    n_port = recs[0][0]["n_port"]

    report_path = ta.temp_report_path(case_dir)  # 中间 md 用临时名，避免与正式 .md 冲突
    md = ta._md_open(report_path)
    ta._out(f"# {case['name']} 仿真结果", md)
    ta._out(f"\n> 作者：无线院RCH系统部   戴征坚  仿真日期：2026/11/27", md)

    # 1 测试用例说明：目标 / 遍历参数 / 主要参数和说明
    ta._out("\n## 1. 测试用例说明", md)
    ta._out("\n### 目标", md)
    ta._out("1. 仿真多流场景下，不同天线数的、不同DPD+PA残余失真，"
            "各通道相关系数不同时，UE的OTA收益", md)
    ta._out("2. A/B两个参数循环仿真用例，A参数：天线数，B参数：通道残余失真相关度（<=1）", md)
    _blue = "color:#1e88e5;font-family:SimHei;"
    ta._out(f'<div style="{_blue}margin-left:2em;">3. 预期测试结果：相关性越低OTA收益越大，'
            '相关性较高时，随天线数增加，UE的OTA收益增加受限</div>', md)
    ta._out("\n### 遍历参数", md)
    ta._out("\n> 遍历参数取值以界面参数A/B为准（参数设置页对该参数的修改无效）", md)
    total = len(a_values) * len(b_values) * case["n_rand"]
    ta._out("\n| 角色 | 中文说明 | 遍历值 |", md)
    ta._out("|---|---|---|", md)
    ta._out(f"| A（外循环） | {a_cn} | {', '.join(str(v) for v in a_values)} |", md)
    ta._out(f"| B（内循环） | {b_cn} | {', '.join(str(v) for v in b_values)} |", md)
    ta._out(f"| 循环次数 | - | {total} 点（每点 {case['n_rand']} 次随机平均） |", md)
    ta._out("\n**n_ant 阵列映射**（n_row×n_col×n_sub_row）：", md)
    ta._two_col_table(md, "n_ant 阵列映射", ["n_ant", "n_row", "n_col", "n_sub_row"],
                      [[k, v[0], v[1], v[2]] for k, v in N_ANT_MAP.items() if k in a_values])
    ta._out("\n### 主要参数和说明", md)
    cfg_show = copy.deepcopy(ta.BASELINE)
    ta._apply_fixed(cfg_show, case["fixed"])
    ta._out("\n1. **传导硬件设置**（建议硬件通道设置成：硬件传导无失真 SNR > 50，"
            "即将设置界面参数恢复默认即可）：", md)
    _hw_setting_table(md, trans)
    ta._out("\n2. **流数与 BF 方位固定**（n_port=4，俯仰/方位角取各 n_ant 准正交方向池）", md)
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
            evm_rows.append([a_val, f"{b_val:g}", f"{rec['evm_avg']:.2f}"] + [
                f"{rec['ue_evm'][i]:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)])
    ta._table(md, "通道平均EVM和UE解调EVM（EVM：%，失真相关度：0~1）", evm_headers, evm_rows)

    snr_headers = [a_cn, b_cn, "通道平均SNR", "理论收益"] \
        + [f"UE{i} OTA收益" for i in range(max_port)]
    snr_rows = []
    for iA, a_val in enumerate(a_values):
        for iB, b_val in enumerate(b_values):
            rec = recs[iA][iB]
            row = [a_val, f"{b_val:g}", f"{rec['snr_avg']:.2f}",
                   f"{10 * np.log10(rec['n_ant'] / rec['n_port']):.2f}"] + [
                f"{rec['ue_snr'][i] - rec['snr_avg']:.2f}" if i < rec["n_port"] else "-"
                for i in range(max_port)]
            snr_rows.append(row)
    ta._table(md, "OTA的SNR收益值（SNR/收益：dB，失真相关度：0~1）", snr_headers, snr_rows)

    figs = _plot_nant(fig_dir, a_values, b_values, recs)
    ta._out("\n### 2.2 曲线图", md)
    for k in range(0, len(figs), 2):
        cells = "".join(
            f'<td align="center"><div><b>图{j}：{cap}</b></div>'
            f'<img src="figs/{fname}" width="500"></td>'
            for j, (fname, cap) in enumerate(figs[k:k + 2], k + 1))
        ta._out(f"\n<table><tr>{cells}</tr></table>", md)

    # 3 结论：按数据特征给出相关性对 OTA 收益的定量分析与工程启示
    gain_ue = lambda r: float(np.mean([r["ue_snr"][i] - r["snr_avg"]
                                       for i in range(r["n_port"])]))
    th = {a: 10 * np.log10(a / n_port) for a in a_values}
    g = {(iA, iB): gain_ue(recs[iA][iB])
         for iA in range(len(a_values)) for iB in range(len(b_values))}
    i_lo, i_hi = 0, len(b_values) - 1
    c_lo, c_hi = float(b_values[i_lo]), float(b_values[i_hi])
    a_lo, a_hi = min(a_values), max(a_values)
    g_lo = {a: g[(iA, i_lo)] for iA, a in enumerate(a_values)}
    g_hi = {a: g[(iA, i_hi)] for iA, a in enumerate(a_values)}
    slope = {}
    for iA, a in enumerate(a_values):
        y = [g[(iA, iB)] for iB in range(len(b_values))]
        slope[a] = float(np.polyfit(b_values, y, 1)[0])
    slope_avg = float(np.mean(list(slope.values())))
    ch_lo = {a: min(recs[iA][iB]["evm_avg"] for iB in range(len(b_values)))
             for iA, a in enumerate(a_values)}
    ch_hi = {a: max(recs[iA][iB]["evm_avg"] for iB in range(len(b_values)))
             for iA, a in enumerate(a_values)}
    ue_lo = {a: min(recs[iA][iB]["ue_evm_avg"] for iB in range(len(b_values)))
             for iA, a in enumerate(a_values)}
    ue_hi = {a: max(recs[iA][iB]["ue_evm_avg"] for iB in range(len(b_values)))
             for iA, a in enumerate(a_values)}
    ch_span = {a: ch_hi[a] - ch_lo[a] for a in a_values}
    ue_ratio = {a: ue_hi[a] / ue_lo[a] for a in a_values}
    i04 = b_values.index(0.4) if 0.4 in b_values else None
    iA_hi = len(a_values) - 1
    g_hi64 = g_hi[a_hi]
    drop_04 = g[(iA_hi, i_lo)] - g[(iA_hi, i04)] if i04 is not None else 0.0
    g_lo_all = [g[(0, iB)] for iB in range(len(b_values))]
    sat_txt = (f"16→32 通道仅增加 {g_hi[32] - g_hi[16]:.2f} dB，"
               if 16 in g_hi and 32 in g_hi else "")
    trend_txt = ((f"{a_hi} 通道在相关度 {c_lo:g}→0.4 段下降最快"
                  f"（{g[(iA_hi, i_lo)]:.2f}→{g[(iA_hi, i04)]:.2f} dB，"
                  f"降 {drop_04:.2f} dB），0.6 之后趋缓")
                 if i04 is not None else "收益在低相关区下降最快、高相关区趋缓")
    tail = g_lo_all[3:] if len(g_lo_all) > 3 else g_lo_all
    seq = lambda d: "、".join(f"{a}通道 {d[a]:.2f} dB" for a in a_values)

    data_items = [
        "1. 相关性是 OTA 收益的一阶变量（失真 SNR 固定 20 dB）。"
        f"相关度 {c_lo:g}→{c_hi:g} 时，"
        f"各天线数的平均 OTA 收益由 {seq(g_lo)} 降至 {seq(g_hi)}；"
        f"平均每提高 0.1 的相关度，收益下降约 {abs(slope_avg) * 0.1:.2f} dB。",
        "2. 大阵列对相关性更敏感：收益随相关度变化的斜率由 "
        f"{abs(slope[a_lo]):.2f} dB/单位相关度（{a_lo} 通道）增大到 "
        f"{abs(slope[a_hi]):.2f} dB/单位相关度（{a_hi} 通道）；"
        f"相关度每增加 0.2，{a_lo} 通道约损失 {abs(slope[a_lo]) * 0.2:.2f} dB，"
        f"{a_hi} 通道约损失 {abs(slope[a_hi]) * 0.2:.2f} dB。"
        "天线数越多，越依赖通道间残余失真的低相关（高一致性），对大阵列 DPD 的一致性要求更苛刻。",
        f"3. 最低相关度（{c_lo:g}）时，各天线数收益达到理论值的 "
        + "、".join(f"{100 * g_lo[a] / th[a]:.0f}%" for a in a_values)
        + f"（{seq(g_lo)}，理论 {seq(th)}）；独立失真分量在 MRC 后按约 1/n_ant 被抑制，"
        "这是多天线 OTA 合成增益的主要来源。",
        f"4. 最高相关度（{c_hi:g}）时，仅保留理论值的 "
        + "、".join(f"{100 * g_hi[a] / th[a]:.0f}%" for a in a_values)
        + f"（{seq(g_hi)}）；{a_hi} 通道也只有 {g_hi64:.2f} dB，"
        + sat_txt
        + "公共失真跨通道同相，MRC 无法像抑制独立噪声那样抑制它，增加天线很快饱和。",
        f"5. 收益-相关度并非线性：{trend_txt}，并存在约 {g_hi64:.2f} dB 的"
        "“完全相关地板”。工程评估应重点看 0.4 以下的敏感区间，不宜按线性外推。",
        f"6. 口径警示：相关度 {c_lo:g}→{c_hi:g} 时，各天线数通道平均 EVM 仅波动 "
        + "、".join(f"{a}通道 {ch_span[a]:.2f}" for a in a_values)
        + " 个百分点，而 UE 平均 EVM 恶化 "
        + "、".join(f"{a}通道 {ue_ratio[a]:.1f} 倍" for a in a_values)
        + f"（例如 {a_hi} 通道由 "
        f"{ue_lo.get(a_hi, 0):.2f}% 升到 {ue_hi.get(a_hi, 0):.2f}%）。"
        "单通道 EVM 对通道相关性几乎“免疫”，不能作为多天线 OTA 验收或 DPD 优化的唯一口径，"
        "应以 UE EVM/OTA 收益为准。",
        f"7. 工程启示：失真 SNR 固定 {DIS_SNR:g} dB 时，仅把通道间失真相关性从 1 降到 0，"
        f"{a_hi} 通道 4 流即可多获得约 {g_lo[a_hi] - g_hi[a_hi]:.2f} dB OTA 收益"
        f"（UE 平均 EVM 由 {ue_hi[a_hi]:.2f}% 降到 {ue_lo[a_hi]:.2f}%）。"
        "多天线 DPD 应把“通道间残余失真一致性”与“失真幅度”并列设计："
        "各通道独立 DPD、通道一致性校正的优先级，可高于继续压低共享 LUT 的单通道失真。",
        f"8. 边界与统计风险：完全相关时仍残留 {min(g_hi.values()):.2f}~{max(g_hi.values()):.2f} dB "
        "非零收益——多流各通道承载的复信号不同，同一 LUT 产生的失真并非完全同相，"
        "复增益对齐还会吸收部分公共项；该值构成“完全相关失真”下的实测收益上限。"
        f" 另外最低天线数（{a_lo} 通道）在 0.6~1.0 段的波动约 "
        f"{max(tail) - min(tail):.2f} dB，主要受 LUT 随机性与 {N_RAND} 次平均的统计残差影响，"
        "相关趋势判断应以 32 通道及以上数据为准。",
    ]
    ta._out("\n## 3. 结论", md)
    ta.write_ch3(md, recs[0][0], trans, cfg_show, data_items,
                 nois_text=f"链路白噪声忽略（{NOIS_SNR:g} dB）",
                 dpd_text=f"DPD+PA 残余失真 SNR {DIS_SNR:g} dB（固定），通道失真相关性遍历 0~1")

    # 4 附录详细数据：4.1 用户参数设置 / 4.2 起各天线数明细
    ta._out("\n## 4. 附录详细数据", md)
    ta._out("\n### 4.1 用户参数设置", md)
    excl = ta._excluded_keys(case["a"], case["b"])
    excl.setdefault("MIMO", []).extend(["theta", "phi"])  # 方向随 n_ant 变化，不在报告中展示
    ta._fixed_param_table(md, cfg_show, excl)
    for iA, a_val in enumerate(a_values):
        _write_detail(md, f"4.{3 + iA} 天线数={a_val}", b_values,
                      [recs[iA][iB] for iB in range(len(b_values))])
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
    parser = argparse.ArgumentParser(description="VA AU 天线数 × 失真相关性仿真测试")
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
    ta.N_ANT_MAP = N_ANT_MAP  # 使用与方向池同源的阵列几何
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
