# vAAU 下行全链路仿真测试工具

## 项目概述

vAAU 是一个 VA(有源天线单元)下行全链路仿真测试工具,用 Python 实现。它从比特流出发,完成 QAM/RE 映射、波束赋形、OFDM 调制、数字中频(CFR 削峰)、DPD+PA 失真建模、OTA 空口加噪、UE 接收解调等一整条下行链路的仿真,并对各环节的误差(平坦度、AC 残差、噪声、隔离度等)做仿真与评估。

作者:戴征坚(RCH系统部算法团队)。当前版本 V1.4。

## 运行方式

- **日常使用:启动 GUI 后人工点击操作**(「参数设置 / 测试 / 结果 / 帮助」四个页面),点击「开始测试」以子进程方式调用 `GUI/simu_case/` 下的用例脚本并回传日志。
- 命令行启动界面:
  ```
  py -3 GUI/vaau_gui.py
  ```
- 界面截图模式(生成界面渲染图后自动退出):
  ```
  py -3 GUI/vaau_gui.py --shot
  ```

## 目录结构

```
vAAU/
├── GUI/
│   ├── vaau_gui.py        # GUI 主入口
│   ├── simu_case/         # 各测试用例脚本(base / nport_* / nant_* / nbit_* / flat_* / interf.py)
│   ├── build/             # PyInstaller 打包脚本(*.spec / build_exe.ps1 / rthook)
│   └── others/            # 界面/模块框架说明图
├── lib/
│   ├── vaau_lib.py        # VA AU 仿真链路库(核心,详见下方「关键文件」)
│   ├── dLib/              # 算法库(dlib),见「库约定」
│   └── simhei.ttf         # 中文字体
└── simu/
    ├── full_chain_simu.py # 全链路仿真脚本(无 GUI 的整链路入口)
    ├── separable_array_demo.py
    └── 过程仿真/          # 过程级仿真脚本(含隔离度仿真等)
```

## 关键文件

- `lib/vaau_lib.py` — 仿真链路核心库。从比特流到天线时域信号 + UE 接收,子函数:`global_para_pro`、`bit_qam_remap`、`bf_lowphy`、`bf_interference`、`rcf_fir`、`dif_dl`、`hw_flat`、`gen_ac_err`、`simp_pa`、`lut_memoryless`、`lut_sig`、`memoryless_pa`、`ue_recv`。文件头有完整子函数说明。
- `GUI/vaau_gui.py` — GUI 入口,文件头有页面与执行流程说明。
- `simu/full_chain_simu.py` — 无 GUI 的全链路仿真入口(另有 `simu/full_chain_simu_流程图.pdf` 说明流程)。

## 库约定(lib/dLib)

详见 `lib/dLib/库规划.md`(该文件是 dLib 架构与各库职责的权威说明):

- 所有库文件在 `lib/dLib/` 根目录,命名 `XX_XX_dlib.py`。
- `lib/dLib/lib_demo/` 存放各库的 demo。
- 各库职责:
  - `math_dlib.py` — 基础数学/信号处理;不引用任何外部库(仅 Python 内部模块),子函数之间不互相调用。
  - `carry_sig_dlib.py` — 载波级时域处理(成形滤波、DUC/DDC、载波合路、CFR、功率/bit 定标)。
  - `mp_dpd_dlib.py` — 记忆多项式 DPD;预处理调用 `math_dlib`。
  - `ofdm_dlib.py` — 基带 OFDM(bit 流、QAM 调制解调、OFDM 成帧解帧)。
  - `mimo_dlib.py` — MIMO(波束赋形 W/V 矩阵、信道处理与估计、AC 残差)。
  - `tool_dlib.py` — 工具(CPU 数据读写、telnet、自研仪表操作)。
- 各库子函数说明见 `lib/dLib/子函数说明md/`。

## 依赖

无 `requirements.txt`。第三方依赖(由源码 import 汇总):

- 数值/科学:`numpy`、`scipy`(含 `scipy.io` 读 .mat)
- 绘图:`matplotlib`
- 报告生成:`markdown`、`xhtml2pdf`、`PIL`、`fontTools`
- GUI:`tkinter`(标准库)

Python 版本:打包产物为 cpython-312,推测目标环境 Python 3.12。

**注意**:存在三个项目外的自研库 `PhyLib`、`DfeLib`、`AntBfLib`,仅 `lib/dLib/lib_demo/OTA_simu.py` 引用,未纳入本仓库。主链路(GUI / `vaau_lib.py`)不依赖它们。

## 代码约定

- 文件头用 `""" ... """` 说明功能、作者、版本、修改历史;核心库在文件头列出子函数清单。
- 大量用 `# region ... # endregion` 分块组织代码。
- 仿真参数以**字典**承载(如 `ofdm` / `mimo` / `trans` 参数),在模块间传递。
- 结果输出为 `.pdf` / `.html` 单文件报告。
