# -*- coding: utf-8 -*-
"""
功能：vAAU 下行全链路仿真测试工具（GUI 界面，可实际执行测试）
依据：GUI/simu_case/ 目录各用例脚本（base/nport_*/nant_*/nbit_*/flat_*/interf.py）
页面：
  1. 参数设置：OFDM / MIMO / TRANS 全部字典参数可在页面修改（改动项会带入本次仿真）
  2. 测试：用例选择 + 最多 A、B 两个遍历参数 + 输出设置
  3. 结果：运行日志 + 结果文件列表
  4. 帮助：工具版本/作者/链路原理说明与模块框架图
整体方案：参数设置页顶部下拉选择「标准NR协议AAU」/「理想大规模阵列仿真NTN基站」，
      两方案共用同一套参数页，但底层分别指向独立的 Python 参数表与整体函数；
      NTN 整体函数暂未实现（占位）。
任务跟踪：标题栏「项目管理 / 任务跟踪」打开看板窗口，自动记录每次测试的状态、进度、
      已用时与预估时间，超出预算仅标红提示，不终止仿真。
执行：点击「开始测试」以子进程方式调用 simu_case/ 下对应用例脚本，实时回传日志、
      支持中途停止；结果（<文件名>.pdf / <文件名>.html 单文件）直接保存到结果目录/
用法：
  py -3 GUI/vaau_gui.py          启动界面
  py -3 GUI/vaau_gui.py --shot   界面渲染图（截图保存后自动退出）
作者：RCH系统部算法团队 戴征坚
版本：V1.4
日期：2026/12/02
"""

# region 导入库
import argparse
import copy
import ctypes
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from vaau_tasks import TaskStore, TaskWindow

try:
    ctypes.windll.shcore.SetProcessDpiAwareness(1)  # 高分屏清晰显示
except Exception:
    pass
# endregion

# region 常量
if getattr(sys, "frozen", False):  # PyInstaller 打包后：脚本/数据在 _MEIPASS 临时解压目录
    GUI_DIR = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
else:
    GUI_DIR = Path(__file__).resolve().parent
FONT = ("Microsoft YaHei", 9)
FONT_BOLD = ("Microsoft YaHei", 9, "bold")
FONT_TITLE = ("Microsoft YaHei", 14, "bold")
FONT_HEAD = ("Microsoft YaHei", 10, "bold")
FONT_BTN = ("SimHei", 12, "bold")  # 开始测试/停止按钮：黑体，比常规 9 号放大 3 号
FONT_GROUP_TITLE = ("SimHei", 10, "bold")  # 参数分组标题：蓝色黑体
FONT_RESET = ("SimHei", 9)  # 恢复默认值按钮：黑体紫色

CASES = [  # 与 test_all 用例注册表一致；(ID, 显示描述, 默认A/B配置)
    ("TC-00", "基础OTA用例：单次执行当前参数的仿真", (None, None, None, None)),
    ("TC-01", "流数变化 + 链路白噪声变化联合仿真",
     ("流数 n_port", "1,2,4,6,8", "链路白噪声 SNR (dB)", "0,10,20,30,40,50")),
    ("TC-02", "天线数变化 + 链路白噪声变化联合仿真",
     ("天线数 n_ant", "8,16,32,64", "链路白噪声 SNR (dB)", "15,20,25,30,35")),
    ("TC-03", "流数变化 + CFR削峰门限变化联合仿真",
     ("流数 n_port", "1,2,4,6,8", "CFR 门限 (dBFS)", "-12,-11,-10,-9,-8,-7")),
    ("TC-04", "天线数变化 + CFR削峰门限变化联合仿真",
     ("天线数 n_ant", "8,16,32,64", "CFR 门限 (dBFS)", "-12,-11,-10,-9,-8,-7")),
    ("TC-05", "流数变化 + DPD和PA后失真信噪比变化联合仿真",
     ("流数 n_port", "1,2,4,6,8", "PA 失真 SNR (dB)", "15,25,35,45,55")),
    ("TC-06", "天线数变化 + DPD和PA后失真信噪比变化联合仿真",
     ("天线数 n_ant", "8,16,32,64", "PA 失真 SNR (dB)", "15,25,35,45,55")),
    ("TC-07", "基带位宽变化的仿真",
     ("基带位宽 nbit_phy", "5,6,7,8,10,12,14,16", None, None)),
    ("TC-08", "中频链路位宽变化+流数变化联合仿真",
     ("TRANS 位宽 nbit_trans", "16,14,12,10,8,6,5,4", "流数 n_port", "1,2,4,6,8")),
    ("TC-09", "各个硬件通道平坦度一致时的仿真",
     ("公共平坦度 flat_same[0]", "8,6,4,2,0", None, None)),
    ("TC-10", "各个硬件通道平坦度变化随机时的仿真",
     ("通道平坦度 flat_diff[0]", "8,6,4,2,0", None, None)),
    ("TC-11", "流间干扰影响的仿真",
     ("破零算法正则化 SNR (dB)", "35,15,0", "ZF/MRT 标志 zf_flag", "True,False")),
    ("TC-12", "流间干扰 2（待补充）", (None, None, None, None)),
    ("TC-14", "天线数变化+失真相关性变化联合仿真",
     ("天线数 n_ant", "16,32,64", "失真相关度", "0,0.2,0.4,0.6,0.8,1")),
    ("TC-15", "各类AC残差变化对业务影响联合仿真", (None, None, None, None)),
    ("TC-16", "天线数变化+流数变化时AC残差影响联合仿真",
     ("天线数 n_ant", "16,32,64", "流数 n_port", "1,2,4,6,8")),
]
CASE_HINTS = {  # 界面备注：预估运行时间 = 本机实测（6 进程）× 1.5，仅显示、不进入报告文件名
    "TC-00": "（预估运行时间：1分钟）",
    "TC-01": "（预估运行时间：4分钟）",
    "TC-02": "（预估运行时间：2分钟）",
    "TC-03": "（预估运行时间：20分钟）",
    "TC-04": "（预估运行时间：8分钟）",
    "TC-05": "（预估运行时间：19分钟）",
    "TC-06": "（预估运行时间：8分钟）",
    "TC-07": "（预估运行时间：1分钟）",
    "TC-08": "（预估运行时间：4分钟）",
    "TC-09": "（预估运行时间：1分钟）",
    "TC-10": "（预估运行时间：2分钟）",
    "TC-11": "（预估运行时间：1分钟）",
    "TC-14": "（预估运行时间：13分钟）",
    "TC-15": "（预估运行时间：57分钟）",
    "TC-16": "（预估运行时间：9分钟）",
}
CASE_BUDGET_S = {  # 任务跟踪窗口的时间预算：由 CASE_HINTS 的「预估运行时间：N分钟」解析
    cid: int(re.search(r"(\d+)\s*分钟", hint).group(1)) * 60
    for cid, hint in CASE_HINTS.items() if re.search(r"(\d+)\s*分钟", hint)
}
SCAN_PARAMS = [  # A/B 可选遍历参数（显示名, 键, 示例取值）
    ("流数 n_port", "n_port", "1,2,4,6,8"),
    ("天线数 n_ant", "n_ant", "8,16,32,64"),
    ("链路白噪声 SNR (dB)", "nois_snr", "0,10,20,30,40,50"),
    ("CFR 门限 (dBFS)", "cfr_gate", "-12,-11,-10,-9,-8,-7"),
    ("PA 失真 SNR (dB)", "dis_snr", "15,25,35,45,55"),
    ("基带位宽 nbit_phy", "nbit_phy", "5,6,7,8,10,12,14,16"),
    ("TRANS 位宽 nbit_trans", "nbit_trans", "16,14,12,10,8,6,5,4"),
    ("公共平坦度 flat_same[0]", "flat_same[0]", "8,6,4,2,0"),
    ("通道平坦度 flat_diff[0]", "flat_diff[0]", "8,6,4,2,0"),
    ("破零算法正则化 SNR (dB)", "snr_pinv", "35,15,0"),
    ("ZF/MRT 标志 zf_flag", "zf_flag", "True,False"),
    ("失真相关度", "dis_diff_ratio", "0,0.2,0.4,0.6,0.8,1"),
]
AB_LABEL = {p[1]: p[0] for p in SCAN_PARAMS}  # A/B 键 -> 显示名
AB_LIMITS = {  # A/B 数值参数合理区间：键 -> (下限, 上限, 类型)；int 须为整数
    "n_port": (1, 8, "int"), "nois_snr": (0, 100, "num"), "cfr_gate": (-60, 0, "num"),
    "dis_snr": (0, 100, "num"), "nbit_phy": (1, 32, "int"), "nbit_trans": (1, 32, "int"),
    "flat_same[0]": (0, 10, "num"), "flat_diff[0]": (0, 10, "num"), "snr_pinv": (0, 100, "num"),
    "dis_diff_ratio": (0, 1, "num"),
}
AB_NANT_OK = (8, 16, 32, 64, 128)  # n_ant 支持的阵列规模（与 test_all N_ANT_MAP 一致）
AB_ZF_OK = {"true", "false", "1", "0", "yes", "no", "y", "n", "是", "否"}
TAG_PREFIX = {  # 用例名短名前缀（与 test_all._TAG_PREFIX 一致）
    "n_port": "nport", "n_ant": "nant", "nois_snr": "nois", "cfr_gate": "cfr",
    "dis_snr": "dis", "nbit_phy": "nbitphy", "nbit_trans": "nbittrans",
    "dis_diff_ratio": "discorr",
    "flat_same[0]": "flatsame", "flat_diff[0]": "flatdiff",
    "snr_pinv": "snrpinv", "zf_flag": "zf",
}
CASE_POINTS = {"TC-15": 76}  # 多流程用例的固定仿真点数（脚本内部流程1~4）

# 参数设置页「整体仿真方案」下拉栏：每个方案对应独立的参数表与整体函数（页面结构共用）
SCHEME_NR_AAU = "标准NR协议AAU"
SCHEME_NTN_IDEAL = "理想大规模阵列仿真NTN基站"
SCHEME_CHOICES = (SCHEME_NR_AAU, SCHEME_NTN_IDEAL)

if getattr(sys, "frozen", False):  # 打包后：用例脚本在 _MEIPASS/simu_case；报告默认输出到 exe 同目录
    PROJECT_ROOT = GUI_DIR
    TEST_DIR = GUI_DIR / "simu_case"  # 用例脚本目录
    REPORT_ROOT_DEFAULT = Path(sys.executable).resolve().parent / "测试报告"
else:
    PROJECT_ROOT = GUI_DIR.parent  # 项目根目录
    TEST_DIR = GUI_DIR / "simu_case"  # 用例脚本目录
    REPORT_ROOT_DEFAULT = PROJECT_ROOT / "测试报告"  # 结果目录默认值

CASE_SCRIPTS = {  # 用例 ID -> simu_case 目录脚本文件名（与 simu_case/ 各用例脚本一一对应）
    "TC-00": "base.py",
    "TC-01": "nport_transnoise.py",
    "TC-02": "nant_transnoise.py",
    "TC-03": "nport_cfrgate.py",
    "TC-04": "nant_cfrgate.py",
    "TC-05": "nport_dissnr.py",
    "TC-06": "nant_dissnr.py",
    "TC-07": "nbit_phy.py",
    "TC-08": "nbittrans_nport.py",
    "TC-09": "flat_same.py",
    "TC-10": "flat_diff.py",
    "TC-11": "interf.py",
    "TC-14": "nant_discorr.py",
    "TC-15": "acerr.py",
    "TC-16": "nant_nport_acerr.py",
}
# endregion

# region 参数编辑描述：分类 -> [(键, 标签, 类型, 默认值)]
BASELINE = {
    "OFDM": {
        "freq": 3500, "wb": 100, "qam": "64qam", "nbit_phy": 16,
        "pwr_phy": -14.0, "est_dly": False,
    },
    "MIMO": {
        "n_port": 4, "rand_dir": False, "n_row": 4, "n_sub_row": 3,
        "n_col": 8, "n_polar": 1, "dx_wave": 0.5, "dy_wave": 0.5,
        "theta": [10, 20, -15, -25], "phi": [-45, 35, -25, 20],
        "zf_flag": True, "snr_pinv": 35,
        "ac_gain_ant": 0.0, "ac_phi_ant": 0.0, "ac_gain_re": 0.0, "ac_phi_re": 0.0,
        "seed": None,
        "ue_theta": None, "ue_phi": None, "ue_tau": None,
        "ue_gain": None, "ue_phase": None, "ue_noi": None,
    },
    "TRANS": {
        "fs": 122.88, "bw": 100.0, "nbit_trans": 16, "pwr_trans": -17.0,
        "rcf": True, "up0": 2, "up1": 2, "cfr_gate": 0.0,
        "dis_diff_ratio": 0.5, "dis_snr": 60.0, "nois_snr": 50.0,
        "flat_same": [0.0, 0.0, 5], "flat_diff": [0.0, 0.0, 5],
    },
}

PARAM_DESC = {  # 键 -> (显示名, 类型)；类型: int/float/str/bool/list/choice
    "OFDM": [
        ("freq", "信号频点 (MHz)", "int"), ("wb", "信号带宽 (MHz)", "int"),
        ("qam", "调制方式", "choice"), ("nbit_phy", "基带位宽 (bit)", "int"),
        ("pwr_phy", "基带功率 (dBFS)", "float"), ("est_dly", "CP 时延估计", "bool"),
    ],
    "MIMO": [
        ("n_port", "流数", "int"), ("rand_dir", "随机波束", "bool"),
        ("n_row", "阵子行数", "int"), ("n_sub_row", "PA 驱动行阵子数", "int"),
        ("n_col", "阵子列数", "int"), ("n_polar", "极化数", "int"),
        ("dx_wave", "列间距 (波长)", "float"), ("dy_wave", "行间距 (波长)", "float"),
        ("theta", "BF 俯仰角 (度)", "list"), ("phi", "BF 方位角 (度)", "list"),
        ("zf_flag", "BF 矩阵破零", "bool"), ("snr_pinv", "破零算法正则化 SNR (dB)", "float"),
        ("ac_gain_ant", "AC残差：天线间增益偏差(dB)", "float"),
        ("ac_phi_ant", "AC残差：天线间相位偏差(角度)", "float"),
        ("ac_gain_re", "AC残差：RE间增益波动标准差(dB)", "float"),
        ("ac_phi_re", "AC残差：RE间相位波动标准差(角度)", "float"),
        ("seed", "AC 随机种子 (空=随机, 整数=固定种子号)", "int"),
        ("ue_theta", "UE 俯仰角 (不填写=BF值)", "float"),
        ("ue_phi", "UE 方位角 (不填写=BF值)", "float"),
        ("ue_tau", "UE 时延 (不填写=全0)", "int"),
        ("ue_gain", "UE 增益 (不填写=全0)", "float"),
        ("ue_phase", "UE 相位 (不填写=全0)", "float"),
        ("ue_noi", "UE 加噪 SNR (不填写=不加噪)", "float"),
    ],
    "TRANS": [
        ("fs", "基带输入速率 (MHz)", "float"), ("bw", "载波带宽 (MHz)", "float"),
        ("nbit_trans", "中频链路位宽 (bit)", "int"), ("pwr_trans", "中频功率定标 (dBFS)", "float"),
        ("rcf", "载波成形滤波", "bool"), ("up0", "CFR 前插值倍数", "int"),
        ("up1", "DPD 前插值倍数", "int"), ("cfr_gate", "CFR 门限 (dBFS)", "float"),
        ("dis_diff_ratio", "功放失真通道差异度（功率占比）", "float"), ("dis_snr", "PA 失真 SNR (dB)", "float"),
        ("nois_snr", "链路白噪声 SNR (dB)", "float"),
        ("flat_same", "通道相同的平坦度 [幅频,群时延,拐点数]", "list"),
        ("flat_diff", "通道差异平坦度 [幅频,群时延,拐点数]", "list"),
    ],
}

PARAM_LAYOUT = [  # 参数设置页列布局：每列 = [(组标题, 分类, 起始索引, 结束索引), ...]
    [("OFDM 基带参数", "OFDM", 0, 6),
     ("MIMO 参数", "MIMO", 0, 23)],
    [("TRANS 参数（AAU 硬件参数）", "TRANS", 0, 14)],
]

_MISSING = object()  # 哨兵：标记 BASELINE 中不存在的键

# 两个整体方案共用同一套参数页，但底层指向各自独立的 Python 参数表：
# 后续改 NTN 参数时直接修改 NTN_IDEAL_* 表，不会影响标准NR协议AAU。
NTN_IDEAL_BASELINE = copy.deepcopy(BASELINE)
NTN_IDEAL_PARAM_DESC = copy.deepcopy(PARAM_DESC)
NTN_IDEAL_PARAM_LAYOUT = copy.deepcopy(PARAM_LAYOUT)
PARAM_TABLE_NR_AAU = {"baseline": BASELINE, "desc": PARAM_DESC, "layout": PARAM_LAYOUT}
PARAM_TABLE_NTN_IDEAL = {"baseline": NTN_IDEAL_BASELINE,
                         "desc": NTN_IDEAL_PARAM_DESC, "layout": NTN_IDEAL_PARAM_LAYOUT}
PARAM_TABLES = {
    SCHEME_NR_AAU: PARAM_TABLE_NR_AAU,
    SCHEME_NTN_IDEAL: PARAM_TABLE_NTN_IDEAL,
}  # 整体方案 -> 独立参数表
PARAM_TYPES = {scheme: {(cat, key): typ for cat, lst in table["desc"].items()
                        for key, _, typ in lst}
               for scheme, table in PARAM_TABLES.items()}  # 方案 -> (分类, 键) -> 参数类型


def _eq_val(a, b):
    """比较两个参数值是否相等（支持 None 与 list，list 逐元素比较）。"""
    if a is None or b is None:
        return a is b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_eq_val(x, y) for x, y in zip(a, b))
    return a == b
# endregion


class ScrollFrame(ttk.Frame):
    """双向滚动容器：内容超出窗口时可用滚轮/滚动条上下、左右查看。"""

    def __init__(self, master):
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0, background="#f0f0f0")
        self.vsb = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.hsb = ttk.Scrollbar(self, orient="horizontal", command=self.canvas.xview)
        self.canvas.configure(yscrollcommand=self.vsb.set, xscrollcommand=self.hsb.set)
        self.vsb.pack(side="right", fill="y")
        self.hsb.pack(side="bottom", fill="x")
        self.canvas.pack(side="left", fill="both", expand=True)
        self.inner = ttk.Frame(self.canvas)
        self._win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.inner.bind("<Configure>", self._on_inner, add="+")
        self.canvas.bind("<Configure>", self._on_canvas, add="+")
        self.canvas.bind("<MouseWheel>", self._on_wheel, add="+")

    def bind_wheel(self):
        """应用级捕获滚轮：光标落在本可见滚动区域内时滚动（不受子控件绑定/焦点影响）。"""
        self.winfo_toplevel().bind_all("<MouseWheel>", self._on_wheel, add="+")

    def _on_inner(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas(self, event):
        self.canvas.itemconfigure(self._win,
                                  width=max(event.width, self.inner.winfo_reqwidth()))

    def _on_wheel(self, event):
        if not self.canvas.winfo_ismapped():  # 隐藏 tab 不响应
            return
        x, y = self.canvas.winfo_pointerxy()
        x0, y0 = self.canvas.winfo_rootx(), self.canvas.winfo_rooty()
        if not (x0 <= x < x0 + self.canvas.winfo_width()
                and y0 <= y < y0 + self.canvas.winfo_height()):
            return
        if event.state & 0x0001:  # Shift + 滚轮 → 横向滚动
            self.canvas.xview_scroll(int(-event.delta / 120), "units")
        else:
            self.canvas.yview_scroll(int(-event.delta / 120), "units")
        return "break"


class VaauGui:
    """vAAU 测试工具主窗口（测试页点击「开始测试」调用 simu_case/ 用例脚本执行）。"""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.entries = {}  # (分类, 键) -> 控件
        self._scheme_entries = {}  # 方案 -> 该方案参数页的 entries（两方案各自独立）
        self._task_store = TaskStore()  # 运行任务看板（项目管理/任务跟踪窗口共用）
        self._task_win = None  # 任务跟踪窗口单实例
        self._task_id = None  # 当前运行中的任务编号
        self._stop_requested = False  # 用户是否点击了「停止」
        root.title("vAAU 下行全链路仿真测试工具  V1.4")
        root.geometry("1400x840")
        root.minsize(1280, 720)
        root.configure(bg="#f0f2f5")
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._build_style()
        self._build_header()
        self._build_notebook()
        self._build_statusbar()
        self._load_defaults()

    # region 样式
    def _build_style(self):
        s = ttk.Style()
        try:
            s.theme_use("vista")
        except tk.TclError:
            pass
        s.configure("Stop.TButton", font=FONT_BTN, foreground="#ffffff",
                    background="#c62828")
        s.configure("GroupTitle.TLabel", foreground="#1565c0", font=FONT_GROUP_TITLE)  # 蓝色黑体组标题
        s.configure("Treeview", rowheight=24)
    # endregion

    # region 顶部标题栏
    def _build_header(self):
        head = tk.Frame(self.root, bg="#1f3b57")
        head.pack(fill="x")
        tk.Label(head, text="vAAU 下行全链路仿真测试工具  V1.4", bg="#1f3b57",
                 fg="white", font=FONT_TITLE).pack(side="left", padx=14, pady=8)
        tk.Button(head, text="项目管理 / 任务跟踪", font=("Microsoft YaHei", 10, "bold"),
                  fg="#1f3b57", bg="#ffeb3b", activebackground="#fff59d",
                  activeforeground="#1f3b57", relief="raised", bd=1, padx=10, pady=2,
                  cursor="hand2", command=self._open_task_window).pack(side="right", padx=14)
    # endregion

    def _open_task_window(self):
        """打开（或前置）「项目管理 · 任务跟踪」窗口；同一时间只保留一个实例。"""
        if self._task_win is not None and self._task_win.winfo_exists():
            self._task_win.deiconify()
            self._task_win.lift()
            self._task_win.focus_set()
            return
        self._task_win = TaskWindow(self.root, self._task_store,
                                    on_close=self._on_task_window_closed)

    def _on_task_window_closed(self):
        """任务跟踪窗口关闭后的回调：清除引用，再次点击可重新打开。"""
        self._task_win = None

    # region 主笔记本（参数设置 / 测试 / 结果）
    def _build_notebook(self):
        self.nb = ttk.Notebook(self.root)
        self.nb.pack(fill="both", expand=True, padx=8, pady=6)
        self.tab_param = ttk.Frame(self.nb)
        self.tab_test = ttk.Frame(self.nb)
        self.tab_result = ttk.Frame(self.nb)
        self.tab_help = ttk.Frame(self.nb)
        self.nb.add(self.tab_param, text="  参数设置  ")
        self.nb.add(self.tab_test, text="  测试  ")
        self.nb.add(self.tab_result, text="  结果  ")
        self.nb.add(self.tab_help, text="  帮助  ")
        self._build_param_tab()
        self._build_test_tab()
        self._build_result_tab()
        self._build_help_tab()

    def _build_param_tab(self):
        top = ttk.Frame(self.tab_param)
        top.pack(fill="x", padx=14, pady=(10, 0))
        ttk.Label(top, text="整体仿真方案：", font=FONT_BOLD).pack(side="left")
        self.scheme_var = tk.StringVar(value=SCHEME_NR_AAU)
        self.scheme_cb = ttk.Combobox(top, textvariable=self.scheme_var, state="readonly",
                                      values=list(SCHEME_CHOICES), width=32, font=FONT)
        self.scheme_cb.pack(side="left", padx=(4, 8))
        self.scheme_cb.bind("<<ComboboxSelected>>", self._on_scheme_change)
        ttk.Label(top, text="同一参数页，按方案切换底层参数表与整体函数",
                  foreground="#666666", font=FONT).pack(side="left")

        self.param_host = ttk.Frame(self.tab_param)  # 方案内容区：同一位置切换不同方案页
        self.param_host.pack(fill="both", expand=True, padx=2, pady=(4, 2))
        self.param_host.rowconfigure(0, weight=1)
        self.param_host.columnconfigure(0, weight=1)
        self.param_pages = {scheme: self._build_param_page(scheme) for scheme in SCHEME_CHOICES}
        for page in self.param_pages.values():
            page.grid(row=0, column=0, sticky="nsew")
        self.param_pages[SCHEME_NTN_IDEAL].grid_remove()  # 初始显示标准NR协议AAU参数页
        self.param_pages[SCHEME_NR_AAU].tkraise()
        self.entries = self._scheme_entries[SCHEME_NR_AAU]

    def _build_param_page(self, scheme: str):
        """按方案对应的 Python 参数表构建参数页。

        两个方案使用同一套页面结构，但各自读取 PARAM_TABLES[scheme] 的
        baseline/desc/layout，并写入各自独立的 entries，互不串值。
        """
        table = PARAM_TABLES[scheme]
        entries = {}
        self._scheme_entries[scheme] = entries
        page = ttk.Frame(self.param_host)
        sf = ScrollFrame(page)
        sf.pack(fill="both", expand=True, padx=6, pady=6)
        wrap = sf.inner
        wrap.columnconfigure(0, weight=1)
        wrap.rowconfigure(1, weight=1)
        tip = ttk.Label(wrap, text="所有字典参数均可在此修改；布尔参数用勾选，列表参数用逗号分隔填写。",
                        foreground="#666666", font=FONT)
        tip.grid(row=0, column=0, sticky="w")
        cols = ttk.Frame(wrap)
        cols.grid(row=1, column=0, sticky="nsew", pady=4)
        cols.rowconfigure(0, weight=1)
        for gi, groups in enumerate(table["layout"]):
            col = ttk.Frame(cols)
            col.grid(row=0, column=gi, sticky="nsew", padx=4, pady=4)
            for title, cat, a, b in groups:
                head = ttk.Frame(col)  # 组标题（蓝色黑体）+ 恢复默认值按钮
                ttk.Label(head, text=title, style="GroupTitle.TLabel").pack(side="left")
                tk.Button(head, text="恢复默认值", font=FONT_RESET, fg="purple",
                          bg="#e3f2fd", activebackground="#bbdefb", activeforeground="purple",
                          relief="groove", bd=1, padx=4, pady=0, cursor="hand2",
                          command=lambda c=cat: self._reset_group(c)).pack(side="left", padx=(8, 0))
                grp = ttk.LabelFrame(col, labelwidget=head, padding=10)
                grp.pack(fill="x", pady=2)
                for k, (key, label, typ) in enumerate(table["desc"][cat][a:b]):
                    self._add_param_row(grp, cat, key, label, typ, entries)
            for c in range(len(table["layout"])):
                cols.columnconfigure(c, weight=1)
        sf.bind_wheel()
        return page

    def _on_scheme_change(self, event=None):
        """下拉切换整体方案：显示同一参数页，并切换到该方案独立的参数表/entries。"""
        scheme = self.scheme_var.get()
        if scheme not in self.param_pages:
            return
        for name, page in self.param_pages.items():
            if name == scheme:
                page.grid()
                page.tkraise()
            else:
                page.grid_remove()  # 取消映射，避免隐藏页误响应滚轮
        self.entries = self._scheme_entries[scheme]  # 后续采集/重置指向当前方案参数表
        if hasattr(self, "log_txt"):
            self.log(f"[整体方案] 已切换为：{scheme}")
        if (hasattr(self, "state_var") and getattr(self, "_proc", None) is None
                and scheme == SCHEME_NR_AAU and self.state_var.get() == "NTN 整体函数待实现"):
            self.state_var.set("就绪")

    def _add_param_row(self, parent, cat, key, label, typ, entries):
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=1)
        ttk.Label(row, text=label, width=30, anchor="w", font=FONT).pack(side="left")
        if typ == "bool":
            var = tk.BooleanVar(value=False)
            cb = ttk.Checkbutton(row, variable=var)
            cb.pack(side="left")
            entries[(cat, key)] = var
        elif typ == "choice":
            var = tk.StringVar()
            cb = ttk.Combobox(row, textvariable=var, values=["16qam", "64qam", "256qam"],
                              width=27, state="readonly", font=FONT)
            cb.pack(side="left")
            entries[(cat, key)] = var
        else:
            var = tk.StringVar()
            e = ttk.Entry(row, textvariable=var, width=27, font=FONT)
            e.pack(side="left")
            entries[(cat, key)] = var

    def _reset_group(self, cat):
        """把当前方案参数表中某个字典（OFDM/MIMO/TRANS）恢复为默认值。

        Args:
            cat (str): 分类（OFDM/MIMO/TRANS）。

        Author: 戴征坚
        """
        baseline = PARAM_TABLES[self.scheme_var.get()]["baseline"]
        if cat not in baseline:
            return
        for (c, key), var in list(self.entries.items()):
            if c != cat or key not in baseline[cat]:
                continue
            val = baseline[cat][key]
            if isinstance(var, tk.BooleanVar):
                var.set(bool(val))
            else:
                var.set("" if val is None else ", ".join(str(x) for x in val)
                        if isinstance(val, list) else str(val))

    def _build_test_tab(self):
        sf = ScrollFrame(self.tab_test)
        sf.pack(fill="both", expand=True, padx=6, pady=6)
        wrap = sf.inner
        wrap.columnconfigure(0, weight=1)

        main = ttk.Frame(wrap)  # 左栏：参数A/B、输出设置、运行控制；右栏：测试用例
        main.pack(fill="both", expand=True)
        main.columnconfigure(0, weight=3)
        main.columnconfigure(1, weight=2)
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky="nsew")

        # 右栏：测试用例选择（单选）
        sel = ttk.LabelFrame(right, text="待选择的测试用例", padding=8)
        sel.pack(fill="both", expand=True)
        tip = ttk.Label(sel, text=(
            "1. 测试用例为单选\n"
            "2. 测试用例中变化的参数，在页面侧设置无效\n"
            "3. 测试用例变化参数取值用英文\",\"隔开\n"
            "4. 仿真按设置参数遍历测试，变化两个参数时内外循环遍历\n"
            "5. 流数最大支持 8 流\n"
            "6. 天线数最大支持 256 天线\n"
            "7. 参数设置页修改过的固定参数会带入本次仿真（用例变化/固定覆盖项除外）"),
            foreground="#1565c0", font=FONT_BOLD, justify="left", anchor="w", wraplength=520)
        tip.pack(fill="x", pady=(0, 6))
        self.case_var = tk.StringVar(value=CASES[0][0])
        cases_show = [c for c in CASES if c[0] != "TC-12"]  # TC-12 待补充，不显示
        for c in cases_show:
            ttk.Radiobutton(sel, text=c[1] + CASE_HINTS.get(c[0], ""), value=c[0],
                            variable=self.case_var,
                            command=self._on_case).pack(anchor="w", padx=4, pady=1)

        self.rand_var = tk.StringVar(value="1")  # 重复次数（隐藏默认，界面不显示）
        self.jobs_var = tk.StringVar(value="6")  # CFR 并行进程数（隐藏默认，界面不显示）

        # 左栏：参数 A / B（各占一行）
        ab = ttk.Frame(left)
        ab.pack(fill="x", pady=(0, 6))
        for tag, title, default_vals in (
                ("A", "参数A说明和取值（该参数在参数设置页面无效）", "1,2,4,6,8"),
                ("B", "参数B说明和取值（该参数在参数设置页面无效）", "")):
            box = ttk.LabelFrame(ab, text=title, padding=8)
            box.pack(fill="x", pady=2)
            name = tk.StringVar()
            vals = tk.StringVar()
            row0 = ttk.Frame(box)
            row0.pack(fill="x", pady=1)
            ttk.Label(row0, text="参数:", font=FONT_BOLD).pack(side="left")
            cb = ttk.Combobox(row0, textvariable=name, state="readonly",
                              values=["（无）"] + [p[0] for p in SCAN_PARAMS],
                              width=34, font=FONT)
            cb.pack(side="left", padx=4)
            row1 = ttk.Frame(box)
            row1.pack(fill="x", pady=1)
            ttk.Label(row1, text="取值(逗号分隔):", font=FONT_BOLD).pack(side="left")
            val_e = ttk.Entry(row1, textvariable=vals, width=50, font=FONT)
            val_e.pack(side="left", padx=4, fill="x", expand=True)
            self._ab = getattr(self, "_ab", {})
            self._ab[tag] = {"name": name, "vals": vals, "cb": cb}
            cb.bind("<<ComboboxSelected>>", self._on_ab_change)
            val_e.bind("<KeyRelease>", self._on_ab_change)
            if default_vals:
                vals.set(default_vals)

        # 左栏：输出设置（结果目录、文件名各占一行）
        out = ttk.LabelFrame(left, text="输出设置（结果直接保存到 结果目录/，可选 PDF / html / md）", padding=8)
        out.pack(fill="x", pady=(0, 6))
        out.columnconfigure(1, weight=1)
        ttk.Label(out, text="结果目录:", font=FONT).grid(row=0, column=0, sticky="w")
        self.outdir_var = tk.StringVar(value=str(REPORT_ROOT_DEFAULT))
        ttk.Entry(out, textvariable=self.outdir_var, font=FONT).grid(row=0, column=1, padx=4, sticky="ew")
        ttk.Button(out, text="浏览…", command=self._pick_dir).grid(row=0, column=2, padx=2)
        ttk.Label(out, text="文件名:", font=FONT).grid(row=1, column=0, sticky="w", pady=(4, 0))
        self.fname_var = tk.StringVar(value="{case}")  # 默认取所选用例说明文字
        ttk.Entry(out, textvariable=self.fname_var, font=FONT).grid(
            row=1, column=1, padx=4, sticky="ew", pady=(4, 0))
        opts = ttk.Frame(out)
        opts.grid(row=2, column=0, columnspan=3, sticky="w", pady=(6, 0))
        self.pdf_var = tk.BooleanVar(value=True)  # 默认只选 PDF
        self.html_var = tk.BooleanVar(value=False)  # html 可选，默认不选
        self.md_var = tk.BooleanVar(value=False)  # md 可选，默认不选
        ttk.Checkbutton(opts, text="PDF", variable=self.pdf_var).pack(side="left")
        ttk.Checkbutton(opts, text="html", variable=self.html_var).pack(side="left", padx=(12, 0))
        ttk.Checkbutton(opts, text="md", variable=self.md_var).pack(side="left", padx=(12, 0))

        # 左栏：运行按钮 + 进度（长条可压缩）
        run = ttk.Frame(left)
        run.pack(fill="x", pady=8)
        self.btn_run = tk.Button(run, text="▶ 开始测试", font=FONT_BTN, fg="#d32f2f",
                                 bg="#ffffff", activebackground="#ffffff", relief="groove",
                                 bd=1, command=self._on_run)
        self.btn_run.pack(side="left", padx=2)
        self.btn_stop = ttk.Button(run, text="■ 停止", style="Stop.TButton", state="disabled",
                                   command=self._on_stop)
        self.btn_stop.pack(side="left", padx=2)
        self.pbar = ttk.Progressbar(run, mode="determinate", length=100)
        self.pbar.pack(side="left", fill="x", expand=True, padx=8)
        self.state_var = tk.StringVar(value="就绪")
        ttk.Label(run, textvariable=self.state_var, font=FONT, foreground="#1565c0").pack(side="left", padx=4)
        sf.bind_wheel()

    def _build_result_tab(self):
        wrap = ttk.Frame(self.tab_result)
        wrap.pack(fill="both", expand=True, padx=8, pady=8)
        top = ttk.Frame(wrap)
        top.pack(fill="x")
        ttk.Label(top, text="运行日志", font=FONT_HEAD).pack(side="left")
        ttk.Button(top, text="清空日志", command=lambda: self.log_txt.delete("1.0", "end")).pack(side="right")
        self.log_txt = tk.Text(wrap, height=12, font=("Consolas", 9), bg="#ffffff",
                               relief="solid", borderwidth=1, state="disabled")
        self.log_txt.pack(fill="both", expand=True, pady=4)
        files = ttk.LabelFrame(wrap, text="结果文件（结果目录下的 report.pdf / report.html / report.md）", padding=6)
        files.pack(fill="x")
        cols = ("name", "size", "time")
        self.file_tree = ttk.Treeview(files, columns=cols, show="headings", height=6)
        for c, t, w in (("name", "文件", 420), ("size", "大小", 90), ("time", "时间", 160)):
            self.file_tree.heading(c, text=t)
            self.file_tree.column(c, width=w, anchor="w")
        self.file_tree.pack(side="left", fill="x", expand=True)
        btns = ttk.Frame(files)
        btns.pack(side="right", fill="y", padx=6)
        ttk.Button(btns, text="刷新列表", command=self._refresh_files).pack(fill="x", pady=2)
        ttk.Button(btns, text="打开文件夹", command=self._open_dir).pack(fill="x", pady=2)

    def _build_help_tab(self):
        sf = ScrollFrame(self.tab_help)
        sf.pack(fill="both", expand=True, padx=10, pady=10)
        wrap = sf.inner
        wrap.columnconfigure(0, weight=1)
        max_w = 750  # 图片最大显示宽度（像素，原 1250 的 60%）
        body_font = ("Microsoft YaHei", 12)  # 正文字体（原 9 号，增大 3 号）

        def _img_label(path: Path, max_width: int):
            """读取并等比缩放图片，返回 (Label, 图像引用) 供保留。"""
            from PIL import Image, ImageTk
            try:
                img = Image.open(path)
            except (FileNotFoundError, OSError):
                return tk.Label(wrap, text=f"[图片缺失：{path.name}]"), None
            if img.width > max_width:
                h = int(img.height * max_width / img.width)
                img = img.resize((max_width, h), Image.LANCZOS)
            photo = ImageTk.PhotoImage(img)
            return tk.Label(wrap, image=photo), photo

        top_bar = tk.Frame(wrap, bg="#f0f0f0")  # 首行：蓝色版本横幅 + 横幅外右侧的说明按钮
        top_bar.grid(row=0, column=0, sticky="we", pady=(4, 4))
        ver_bar = tk.Frame(top_bar, bg="#1f3b57")  # 版本横幅：深蓝底 + 橙色版本徽标
        ver_bar.pack(side="left")
        tk.Label(ver_bar, text="vAAU全链路仿真工具", bg="#1f3b57", fg="white",
                 font=("Microsoft YaHei", 15, "bold")).pack(side="left", padx=(14, 8), pady=8)
        tk.Label(ver_bar, text="V1.4版本", bg="#ff9800", fg="white", padx=10, pady=2,
                 font=("Microsoft YaHei", 15, "bold")).pack(side="left", padx=(0, 14), pady=8)
        tk.Button(top_bar, text="点击打开vAAU软件说明.pdf", font=("Microsoft YaHei", 13, "bold"),
                  fg="#1f3b57", bg="#ffeb3b", activebackground="#fff59d",
                  activeforeground="#1f3b57", relief="raised", bd=2, padx=14, pady=4,
                  cursor="hand2", command=self._open_manual).pack(side="left", padx=(12, 0))
        tk.Label(wrap, text="作者：RCH系统部算法团队  戴征坚", font=FONT_HEAD,
                 anchor="w").grid(row=1, column=0, sticky="w", pady=(0, 8))

        tk.Label(wrap, text="1. 仿真工具为基带bit流到UE解调bit流的全链路仿真，"
                            "基础原理和底层逻辑如下图所示：", font=body_font, justify="left",
                 anchor="w", wraplength=max_w).grid(row=2, column=0, sticky="w")
        img1, photo1 = _img_label(GUI_DIR / "others" / "链路说明.PNG", max_w)
        img1.grid(row=3, column=0, sticky="w", pady=(4, 10))
        self._help_imgs = [photo1]

        tk.Label(wrap, text="2. 模块框架见下图：", font=body_font, justify="left",
                 anchor="w").grid(row=4, column=0, sticky="w")
        img2, photo2 = _img_label(GUI_DIR / "others" / "模块框架.PNG", max_w)
        img2.grid(row=5, column=0, sticky="w", pady=(4, 10))
        self._help_imgs.append(photo2)

        tk.Label(wrap, text="3. 根据信道特性越理想，对硬件特性要求越高，硬件特性越敏感的特性，"
                            "本仿真信道以理想特性为主", font=body_font, justify="left",
                 anchor="w", wraplength=max_w).grid(row=6, column=0, sticky="w", pady=(0, 4))
        sf.bind_wheel()
    # endregion

    # region 状态栏
    def _build_statusbar(self):
        bar = tk.Frame(self.root, bg="#dde3ea")
        bar.pack(fill="x", side="bottom")
        tk.Label(bar, text="RCH系统部算法团队 戴征坚  ·  vAAU全链路仿真工具 V1.4",
                 bg="#dde3ea", fg="#444444", font=FONT).pack(side="left", padx=10, pady=2)
    # endregion

    # region 行为（骨架）
    def _load_defaults(self):
        for scheme, table in PARAM_TABLES.items():
            entries = self._scheme_entries.get(scheme, {})
            for cat, d in table["baseline"].items():
                for key, val in d.items():
                    var = entries.get((cat, key))
                    if var is None:
                        continue
                    if isinstance(var, tk.BooleanVar):
                        var.set(bool(val))
                    else:
                        var.set("" if val is None else ", ".join(str(x) for x in val)
                                if isinstance(val, list) else str(val))
        self.case_var.set(CASES[0][0])
        self._on_case()

    def _on_case(self, event=None):
        for c in CASES:
            if c[0] == self.case_var.get():
                self._apply_ab_defaults(c[2])
                break
        if hasattr(self, "_ab"):
            self._refresh_name()

    def _apply_ab_defaults(self, ab):
        """按用例默认 A/B 自动填充参数与取值，并锁定参数选择（避免误改）。"""
        a_disp, a_vals, b_disp, b_vals = ab
        for tag, disp, vals in (("A", a_disp, a_vals), ("B", b_disp, b_vals)):
            d = self._ab[tag]
            if disp:
                d["name"].set(disp)
                d["vals"].set(vals)
            else:
                d["name"].set("（无）")
                d["vals"].set("")
            d["cb"].config(state="disabled")

    def _param_key(self, tag: str) -> str:
        """由 A/B 参数显示名取内部键名；选“（无）”时返回空串。"""
        disp = self._ab[tag]["name"].get()
        if disp == "（无）":
            return ""
        for p in SCAN_PARAMS:
            if p[0] == disp:
                return p[1]
        return ""

    def _on_ab_change(self, event=None):
        if hasattr(self, "_ab"):
            self._refresh_name()

    def _refresh_name(self):
        """文件名默认取所选用例的说明文字。"""
        for c in CASES:
            if c[0] == self.case_var.get():
                self.fname_var.set(c[1])
                break

    def _pick_dir(self):
        from tkinter import filedialog
        d = filedialog.askdirectory(initialdir=self.outdir_var.get())
        if d:
            self.outdir_var.set(d)

    def _ab_info(self, tag: str):
        """读取参数A/B：返回 (键, 取值字符串)；未选择参数时返回 (None, "")。

        Args:
            tag (str): "A" 或 "B"。

        Returns:
            key (str | None): SCAN_PARAMS 内部键名（如 n_port）。
            vals (str): 界面取值字符串（未修改为空串）。

        Author: 戴征坚
        """
        name = self._ab[tag]["name"].get()
        vals = self._ab[tag]["vals"].get().strip()
        if not name or name == "（无）":
            return None, ""
        for p in SCAN_PARAMS:
            if p[0] == name:
                return p[1], vals
        return None, ""

    def _validate_ab(self):
        """校验参数A/B取值合理性，返回错误信息列表（空=通过）。

        Returns:
            errs (list[str]): 每条错误一行；A/B 均合法时为空列表。

        Author: 戴征坚
        """
        errs = []
        for tag, cn in (("A", "参数A"), ("B", "参数B")):
            key, vals = self._ab_info(tag)
            if key is None or not vals:
                continue
            items = [v.strip() for v in vals.split(",") if v.strip()]
            if not items:
                errs.append(f"{cn} 取值不能为空。")
                continue
            if key == "zf_flag":
                bad = [v for v in items if v.lower() not in AB_ZF_OK]
                if bad:
                    errs.append(f"{cn}「{AB_LABEL[key]}」取值 {items} 含非法项"
                                f"（应为 True/False）：{bad}。")
                continue
            if key == "n_ant":
                bad = []
                for v in items:
                    try:
                        if int(v) not in AB_NANT_OK:
                            bad.append(v)
                    except ValueError:
                        bad.append(v)
                if bad:
                    errs.append(f"{cn}「{AB_LABEL[key]}」取值 {items} 含超限项"
                                f"（仅支持 {', '.join(map(str, AB_NANT_OK))}）：{bad}。")
                continue
            lo, hi, vtype = AB_LIMITS[key]
            bad = []
            for v in items:
                try:
                    fv = float(v)
                except ValueError:
                    bad.append(v)
                    continue
                if vtype == "int" and not float(v).is_integer():
                    bad.append(v)
                    continue
                if not (lo <= fv <= hi):
                    bad.append(v)
            if bad:
                errs.append(f"{cn}「{AB_LABEL[key]}」取值 {items} 含超限项"
                            f"（合理区间 {lo}~{hi}）：{bad}。")
        return errs

    def _overall_functions(self):
        """整体方案 -> 整体函数 的分发表（下拉栏每个选项对应一个整体函数）。"""
        return {
            SCHEME_NR_AAU: self._run_standard_nr_aau,
            SCHEME_NTN_IDEAL: self._run_ntn_ideal_array,
        }

    def _on_run(self):
        """点击「开始测试」：按参数设置页所选的整体方案分发到对应整体函数。"""
        if getattr(self, "_proc", None) is not None:
            self.log("已有测试在运行，请先停止。")
            return
        scheme = self.scheme_var.get()
        func = self._overall_functions().get(scheme)
        if func is None:
            self.log(f"未知整体方案：{scheme}")
            return
        func()

    def _run_standard_nr_aau(self):
        """标准NR协议AAU整体函数：启动所选用例的 simu_case/ 脚本子进程。"""
        case_id = self.case_var.get()
        script = CASE_SCRIPTS.get(case_id)
        if script is None:
            self.log(f"[{case_id}] 暂无可执行脚本（未接入）。")
            return
        script_path = TEST_DIR / script
        if not script_path.exists():
            self.log(f"[{case_id}] 脚本不存在：{script_path}")
            return

        ab_errs = self._validate_ab()
        if ab_errs:
            for e in ab_errs:
                self.log(e)
            messagebox.showerror("参数A/B取值错误", "\n".join(ab_errs))
            return

        outdir = self._outdir()
        try:
            outdir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self.log(f"结果目录无效：{outdir}（{e}）")
            return

        if getattr(sys, "frozen", False):  # 打包后：以无界面方式自调用本 exe 执行用例脚本
            cmd = [sys.executable, "--script", str(script_path)]
        else:
            cmd = [sys.executable, "-u", str(script_path)]
        cmd += ["--outdir", str(outdir), "--name", self._fname()]
        if self.html_var.get():
            cmd.append("--html")
        if self.md_var.get():
            cmd.append("--md")
        if not self.pdf_var.get():
            cmd.append("--no-pdf")
        ab_applied = []
        for tag, opt in (("A", "--ab"), ("B", "--ab-b")):
            key, vals = self._ab_info(tag)
            if key and vals:
                items = [v.strip() for v in vals.split(",") if v.strip()]
                cmd += [opt, f"{key}=" + ",".join(items)]
                ab_applied.append(f"{AB_LABEL[key]}={','.join(items)}")
        cfg_path = None
        over = self._collect_params()
        if over:
            cfg_path = outdir / f".gui_params_{case_id}.json"
            try:
                cfg_path.write_text(json.dumps(over, ensure_ascii=False, indent=1),
                                    encoding="utf-8")
            except OSError as e:
                self.log(f"参数配置文件写入失败：{e}")
                return
            cmd += ["--config", str(cfg_path)]

        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "utf-8"  # 强制子进程 UTF-8 输出，避免中文日志乱码
        self._proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=env)
        self._cfg_path = cfg_path
        self._done = 0
        self._total = self._case_total(case_id)
        self._t0 = time.time()
        self._stop_requested = False
        self._task_id = self._task_store.add(
            f"{case_id} · {self._case_name(case_id)}", owner=SCHEME_NR_AAU,
            budget_s=CASE_BUDGET_S.get(case_id), total=self._total)  # 登记任务看板
        self._task_store.start(self._task_id)
        self._queue = queue.Queue()
        threading.Thread(target=self._read_proc, daemon=True).start()

        self.btn_run.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.scheme_cb.config(state="disabled")  # 运行中锁定整体方案，避免切换造成上下文错位
        self.pbar.config(mode="determinate", maximum=max(self._total, 1), value=0)
        self.state_var.set("运行中…")
        self.log(f"[{case_id}] 开始执行：{script}（共 {self._total} 点）")
        if ab_applied:
            self.log(f"[{case_id}] 已按界面参数A/B取值执行：{ab_applied}")
        if over:
            self.log(f"[{case_id}] 已带入参数设置页修改项：{over}")
        self.log(f"[{case_id}] 输出目录：{outdir}")
        self.root.after(100, self._poll_proc)

    def _run_ntn_ideal_array(self):
        """理想大规模阵列仿真NTN基站整体函数（占位，待实现）。

        与标准NR协议AAU走独立的整体函数入口，参数来自 NTN 独立参数表；
        当前整体函数尚未实现，不启动 NR 用例子进程，仅提示。
        """
        self.log(f"[{SCHEME_NTN_IDEAL}] 整体函数待实现，暂不执行仿真（参数来自 NTN 独立参数表）。")
        if getattr(self, "_proc", None) is None:
            self.state_var.set("NTN 整体函数待实现")

    def _read_proc(self):
        """后台线程：逐行读取子进程输出，放入队列；结束后放入哨兵 None。"""
        proc = self._proc
        try:
            for line in proc.stdout:
                self._queue.put(line.rstrip("\r\n"))
            proc.wait()
        except Exception:
            pass
        finally:
            self._queue.put(None)

    def _poll_proc(self):
        """定时轮询日志队列：更新日志/进度；读到哨兵则结束本次运行。"""
        if getattr(self, "_proc", None) is None:
            return
        ended = False
        try:
            while True:
                line = self._queue.get_nowait()
                if line is None:
                    ended = True
                    break
                self._handle_line(line)
        except queue.Empty:
            pass
        if ended:
            self._finish_run()
        else:
            self.root.after(100, self._poll_proc)

    def _handle_line(self, line: str):
        """处理一行子进程输出：写入日志并按「完成」计数更新进度。"""
        self.log(line)
        if "完成" in line:
            self._done += 1
            if self._total > 0:
                self.pbar.config(value=min(self._done, self._total))
                self.state_var.set(f"运行中… {min(self._done, self._total)}/{self._total}")
            if self._task_id is not None:
                self._task_store.set_progress(self._task_id, self._done, self._total)

    def _finish_run(self):
        """子进程结束后：清理配置文件、按 PDF 勾选保留报告、刷新文件列表。"""
        proc = self._proc
        self._proc = None
        rc = proc.poll()
        if self._task_id is not None:
            task_status = ("cancelled" if self._stop_requested
                           else "done" if rc == 0 else "failed")
            self._task_store.finish(self._task_id, task_status)
            self._task_id = None
        cfg = self._cfg_path
        self._cfg_path = None
        dur = time.time() - self._t0
        if cfg is not None:
            try:
                cfg.unlink()
            except OSError:
                pass
        case_id = self.case_var.get()
        outdir = self._outdir()
        for ext, on in (("pdf", self.pdf_var.get()), ("html", self.html_var.get()),
                        ("md", self.md_var.get())):
            p = outdir / f"{self._fname()}.{ext}"
            if not on and p.exists():
                try:
                    p.unlink()
                    self.log(f"[{case_id}] 已按输出设置删除：{p.name}")
                except OSError as e:
                    self.log(f"[{case_id}] 删除 {p.name} 失败：{e}")
        self.btn_run.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.scheme_cb.config(state="readonly")  # 本次运行结束，恢复方案下拉
        if self._stop_requested:
            self.state_var.set(f"已停止（{dur:.0f}s）")
            self.log(f"[{case_id}] 已停止，耗时 {dur:.0f}s。")
        elif rc == 0:
            self.state_var.set(f"完成（{dur:.0f}s）")
            self.log(f"[{case_id}] 执行完成，耗时 {dur:.0f}s。")
        else:
            self.state_var.set(f"失败（退出码 {rc}）")
            self.log(f"[{case_id}] 执行失败（退出码 {rc}，耗时 {dur:.0f}s）。")
        self._refresh_files()

    def _on_stop(self):
        """停止当前运行的测试进程树（含 CFR 并行子进程）。"""
        proc = getattr(self, "_proc", None)
        if proc is None:
            self.log("当前没有正在运行的测试。")
            return
        self._stop_requested = True
        self.log("正在停止测试进程…")
        try:
            subprocess.run(["taskkill", "/pid", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=15)
        except Exception as e:
            self.log(f"停止失败：{e}")

    def _on_close(self):
        """关闭窗口：若有测试在运行则先终止进程树再退出。"""
        proc = getattr(self, "_proc", None)
        if proc is not None:
            try:
                subprocess.run(["taskkill", "/pid", str(proc.pid), "/T", "/F"],
                               capture_output=True, timeout=10)
            except Exception:
                pass
        if self._task_win is not None:
            try:
                self._task_win.destroy()
            except tk.TclError:
                pass
            self._task_win = None
        self.root.destroy()

    def _collect_params(self):
        """收集当前方案参数页中相对其参数表默认值有改动的参数，返回 {分类: {键: 值}}。

        Returns:
            over (dict): 有改动的参数覆盖项；无改动返回空 dict。
        """
        scheme = self.scheme_var.get()
        baseline = PARAM_TABLES[scheme]["baseline"]  # 当前方案独立参数表
        types = PARAM_TYPES[scheme]
        over = {}
        for (cat, key), var in self.entries.items():
            default = baseline.get(cat, {}).get(key, _MISSING)
            try:
                val = self._entry_value(var, types.get((cat, key), "str"))
            except (ValueError, TypeError) as e:
                self.log(f"参数 {key} 解析失败，本次已跳过：{e}")
                continue
            if default is not _MISSING and _eq_val(val, default):
                continue
            over.setdefault(cat, {})[key] = val
        return over

    @staticmethod
    def _entry_value(var, typ: str):
        """把参数控件当前值按类型转换为 Python 值（空串按 None 处理）。"""
        if isinstance(var, tk.BooleanVar):
            return bool(var.get())
        text = var.get().strip()
        if text == "":
            return None
        if typ == "int":
            return int(text)
        if typ == "float":
            return float(text)
        if typ in ("str", "choice"):
            return text
        if typ == "list":
            parts = [p.strip() for p in text.split(",") if p.strip()]
            if not parts:
                return []
            try:
                return [int(p) for p in parts]
            except ValueError:
                return [float(p) for p in parts]
        return text

    def _case_total(self, case_id: str) -> int:
        """计算所选用例的总仿真点数（A×B；多流程用例取固定点数）。"""
        if case_id in CASE_POINTS:
            return CASE_POINTS[case_id]
        a = self._ab["A"]["vals"].get().strip()
        b = self._ab["B"]["vals"].get().strip()
        na = len([x for x in a.split(",") if x.strip()]) if a else 1
        nb = len([x for x in b.split(",") if x.strip()]) if b else 1
        return na * nb

    @staticmethod
    def _case_name(case_id: str) -> str:
        """用例 ID -> 中文全名（即报告文件名）。"""
        for c in CASES:
            if c[0] == case_id:
                return c[1]
        return case_id

    def _fname(self) -> str:
        """报告文件名（不含扩展名）：界面填写值，{case} 替换为用例中文名。"""
        raw = self.fname_var.get().strip()
        if not raw:
            return self._case_name(self.case_var.get())
        return raw.replace("{case}", self._case_name(self.case_var.get()))

    def log(self, msg: str):
        self.log_txt.config(state="normal")
        self.log_txt.insert("end", msg + "\n")
        self.log_txt.see("end")
        self.log_txt.config(state="disabled")

    def _outdir(self) -> Path:
        """结果目录：取界面填写值，空时回退到默认测试报告目录。"""
        raw = self.outdir_var.get().strip()
        if not raw:
            return REPORT_ROOT_DEFAULT
        return Path(raw).expanduser()

    def _refresh_files(self):
        """结果目录下递归扫描 pdf/html/md，显示相对路径、大小与时间。"""
        for i in self.file_tree.get_children():
            self.file_tree.delete(i)
        outdir = self._outdir()
        if not outdir.exists():
            return
        files = []
        for p in (sorted(outdir.rglob("*.pdf")) + sorted(outdir.rglob("*.html"))
                  + sorted(outdir.rglob("*.md"))):
            try:
                st = p.stat()
            except OSError:
                continue
            files.append((p.relative_to(outdir).as_posix(), st.st_size, st.st_mtime))
        files.sort()
        for name, size, mtime in files:
            self.file_tree.insert("", "end", values=(
                name, f"{size / 1024:.1f} KB",
                time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(mtime))))

    def _open_dir(self):
        d = self._outdir()
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.startfile(str(d))

    def _open_manual(self):
        """打开随程序打包的《vAAU软件说明.pdf》。"""
        pdf = GUI_DIR / "vAAU软件说明.pdf"
        if not pdf.exists():
            messagebox.showwarning("提示", f"未找到软件说明文件：\n{pdf}")
            return
        os.startfile(str(pdf))
    # endregion


def _capture_hwnd(hwnd):
    """用 PrintWindow 将窗口内容直接渲染为 PIL 图像（无需可见桌面）。"""
    from PIL import Image
    from ctypes import wintypes
    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    user32.PrintWindow.argtypes = [wintypes.HWND, wintypes.HDC, wintypes.UINT]
    gdi32.GetDIBits.argtypes = [wintypes.HDC, wintypes.HBITMAP, wintypes.UINT,
                                wintypes.UINT, ctypes.c_void_p, ctypes.c_void_p,
                                wintypes.UINT]
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    wdc = user32.GetWindowDC(hwnd)
    mdc = gdi32.CreateCompatibleDC(wdc)
    bmp = gdi32.CreateCompatibleBitmap(wdc, w, h)
    gdi32.SelectObject(mdc, bmp)
    for flag in (0, 2):
        user32.PrintWindow(hwnd, mdc, flag)

    class BMIH(ctypes.Structure):
        _fields_ = [("biSize", wintypes.DWORD), ("biWidth", ctypes.c_long),
                    ("biHeight", ctypes.c_long), ("biPlanes", wintypes.WORD),
                    ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                    ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", ctypes.c_long),
                    ("biYPelsPerMeter", ctypes.c_long), ("biClrUsed", wintypes.DWORD),
                    ("biClrImportant", wintypes.DWORD)]
    bmi = BMIH()
    bmi.biSize = ctypes.sizeof(BMIH)
    bmi.biWidth = w
    bmi.biHeight = -h  # 自顶向下
    bmi.biPlanes = 1
    bmi.biBitCount = 32
    buf = ctypes.create_string_buffer(w * h * 4)
    gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(bmi), 0)
    gdi32.DeleteObject(bmp)
    gdi32.DeleteDC(mdc)
    user32.ReleaseDC(hwnd, wdc)
    return Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1)


def _shot(root: tk.Tk, fname: str, delay_ms: int = 1200):
    """延时后截取主窗口图像（用于界面渲染图，WM_PRINT 方式）。"""
    from PIL import ImageGrab
    root.update_idletasks()
    root.update()
    hwnd = ctypes.windll.user32.GetAncestor(root.winfo_id(), 2)  # GA_ROOT

    def grab():
        img = _capture_hwnd(hwnd)
        if img is None:
            x, y = root.winfo_rootx(), root.winfo_rooty()
            w, h = root.winfo_width(), root.winfo_height()
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        img.save(fname)
        print(f"渲染图已保存：{fname}")

    root.after(delay_ms, grab)


def _bootstrap_frozen():
    """PyInstaller 打包后启动准备：multiprocessing 子进程入口 + 捆绑目录加入 sys.path。"""
    import multiprocessing
    multiprocessing.freeze_support()  # 冻结程序下 ProcessPoolExecutor 并行子进程入口
    mp = getattr(sys, "_MEIPASS", None)
    if mp:
        for _sub in ("simu", "lib", "lib/dLib", "simu_case"):
            _p = str(Path(mp) / _sub)
            if _p not in sys.path:
                sys.path.insert(0, _p)


def _run_frozen_script():
    """冻结模式无界面脚本执行：exe --script <脚本路径> [脚本参数...]。

    由 GUI 以子进程方式调用（sys.executable 指向本 exe），用于打包后仍以
    子进程形式运行 simu_case/ 用例脚本并回传日志（标准流 UTF-8 绑定由 runtime hook 完成）；
    matplotlib 强制 Agg 后端，避免弹出绘图窗口。
    """
    import importlib.util
    os.environ["PYTHONIOENCODING"] = "utf-8"  # 让派生出的并行 worker 继承 UTF-8
    os.environ["MPLBACKEND"] = "Agg"  # 无界面后端，报告用 savefig 出图
    idx = sys.argv.index("--script")
    script = sys.argv[idx + 1]
    args = sys.argv[idx + 2:]
    sys.argv = [script] + args
    spec = importlib.util.spec_from_file_location("_vaau_script", script)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_vaau_script"] = mod
    spec.loader.exec_module(mod)
    try:
        mod.main()
    except SystemExit:
        raise
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.exit(1)
    sys.exit(0)


def main():
    if getattr(sys, "frozen", False):
        _bootstrap_frozen()
        if "--script" in sys.argv:
            _run_frozen_script()

    ap = argparse.ArgumentParser()
    ap.add_argument("--shot", action="store_true", help="截图界面渲染图后退出")
    args = ap.parse_args()

    root = tk.Tk()
    app = VaauGui(root)
    if args.shot:
        root.after(300, lambda: _shot(root, str(GUI_DIR / "others" / "界面渲染图_参数设置.png")))
        root.after(2400, lambda: (app.nb.select(app.tab_test),
                                  app.case_var.set(CASES[1][0]),
                                  app._on_case()))
        root.after(3800, lambda: _shot(root, str(GUI_DIR / "others" / "界面渲染图_测试.png")))
        root.after(5200, root.destroy)
    root.mainloop()


if __name__ == "__main__":
    main()
    print("Good luck!!!")
