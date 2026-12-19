# ofdm_dlib.py 子函数说明

源文件：`ofdm_dlib.py`

## 文件说明

5G NR 物理层链路库：下行从 CW 到 OFDM 符号、上行从 OFDM 符号到 bit，包含 QAM 调制解调、Gold 序列、DMRS、端口映射、RE 映射、OFDM 调制解调与 CP 时延/SNR 估计。不包含 W/V 矩阵生成、信道估计、阵列天线处理等。本报告包含各子函数的主要流程与流程图。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| phy_para_pro | 按 ofdm 字典派生补齐物理层变量（n_port 由入参给出） | ofdm: dict, n_port: int | ofdm: dict |
| gen_bits | 生成随机码字（0/1 比特流） | nbit: int, seed: int \| None | bits: Vector |
| qam_const | 生成 QAM 星座图（Gray 映射，能量归一） | mod_type: str | b, M, const, labels |
| qam_mod | 码字（比特）-> QAM 复数符号 | bits: Vector, mod_type: str | sym: Vector |
| qam_demod | QAM 复数符号 -> 码字（比特） | sym: Vector, mod_type: str | bits: Vector |
| plot_const | 绘制 QAM 星座图 | sym: Vector, mod_type: str, plot: str \| None | fig, ax |
| nr_bit_num | 计算单时隙可承载比特数 | ofdm: dict, n_port: int | n_bit, n_data_re |
| gold_seq | 生成 5G NR Gold 序列 c(n) | c_init: int, length: int | c: Vector |
| nr_dmrs | 生成 DMRS 参考信号序列（Gold 序列，QPSK） | ofdm: dict, n_id: int, l_dmrs: int, port: int, num_sym: int | dmrs, k |
| nr_port_map | 调制符号到端口的映射（按列填充） | sym: Vector, n_port: int | sig_port: ndarray |
| nr_re_map | 端口符号 + DMRS 映射到资源网格 | ofdm: dict, sig_port: ndarray, n_id: int, l_dmrs: int, port: int | grid, dmrs_k |
| nr_demod | 单端口解调（DMRS 估计 -> 均衡 -> QAM 解调 -> EVM） | grid: ndarray, ofdm: dict, n_port: int, port: int, n_id: int, l_dmrs: int, plot: str \| None | sym_rx, evm, bits_rx, H |
| nr_cp_search | 搜索符号 0 的长 CP 估计时延 | s: Vector, ofdm: dict | tau: int |
| nr_ofdm_demod | 时域 OFDM -> 调制信号（时延 -> 去 CP -> FFT -> DMRS 解调） | s: Vector, ofdm: dict, n_port: int, port: int, n_id: int, l_dmrs: int, plot: str \| None | sym_rx, evm, bits_rx, grid, tau |
| nr_plot_grid | 绘制资源网格图 | grid: ndarray, l_dmrs: int, plot: str \| None | fig, ax |
| nr_ofdm_mod | 资源网格生成时域 OFDM 符号（IFFT + 加 CP） | grid: ndarray, ofdm: dict | s: ndarray |
| nr_rm_cp | 去循环前缀，提取各 OFDM 符号主体 | s: Vector, ofdm: dict, tau: int | sym_td: ndarray |
| nr_fft_sym | 时域 OFDM 符号块 -> 频域资源网格（FFT） | sym_td: ndarray, ofdm: dict | grid: ndarray |
| snr_cp | 基于 CP 重复特性的时域 SNR 估计 | s: Vector, ofdm: dict, tau: int | snr: float |

## 子函数详情

### phy_para_pro

- **功能**：按 ofdm 字典内容派生并补齐物理层变量（n_port 由入参给出）
- **入参**：
  - `ofdm` (dict)：物理层参数字典，须含 freq、wb 等键
  - `n_port` (int)：端口数（流数），由调用方给出
- **输出**：
  - `ofdm` (dict)：补齐 scs、N_symb_slot、N_sc_rb、N_re_rb、N_rb、N_re_symb、N_fft、fs、N_re、N_dmrs 等键
- **主要流程**：
  1. 从 `ofdm` 读取 `freq`、`wb`；
  2. 校验频段：`2500 <= freq <= 8000` 时取 `scs = 30`，否则抛出 `ValueError`；
  3. 写入 `scs`、`N_symb_slot = 14`、`N_sc_rb = 12`、`N_re_rb = 12 × 14 = 168`；
  4. 按 `n_port > 4` 设置 `N_dmrs = 2`，否则 `N_dmrs = 1`；
  5. 按带宽分支：`wb == 20` 写 `N_rb = 51`、`N_re_symb = 612`、`N_fft = 1024`、`fs = 30.72`；`wb == 100` 写 `N_rb = 273`、`N_re_symb = 3276`、`N_fft = 4096`、`fs = 122.88`；其他带宽抛 `ValueError`；并在分支内计算 `N_re = N_re_symb × N_symb_slot`；
  6. 返回更新后的 `ofdm`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ofdm 字典与 n_port"] --> B["读取 freq 与 wb"]
    B --> C{"freq 在 2500 到 8000 MHz 内?"}
    C -- "否" --> C1["抛出 ValueError：暂不支持该频段"]
    C -- "是" --> D["scs = 30"]
    D --> E["写入 scs、N_symb_slot=14、N_sc_rb=12、N_re_rb=168"]
    E --> F{"n_port 大于 4?"}
    F -- "是" --> G["N_dmrs = 2"]
    F -- "否" --> H["N_dmrs = 1"]
    G --> I{"wb 取值"}
    H --> I
    I -- "20" --> J["N_rb=51、N_re_symb=612、N_fft=1024、fs=30.72"]
    I -- "100" --> K["N_rb=273、N_re_symb=3276、N_fft=4096、fs=122.88"]
    I -- "其他" --> L["抛出 ValueError：暂不支持该带宽"]
    J --> J1["N_re = N_re_symb × N_symb_slot"]
    K --> K1["N_re = N_re_symb × N_symb_slot"]
    J1 --> N["返回 ofdm"]
    K1 --> N
```

- **说明**：频段 2500~8000 MHz 采用 scs=30 kHz；带宽仅支持 20/100 MHz；n_port 仅作为入参使用，不写入 ofdm 字典，也不处理任何阵列/接收（rx_*）键
- **作者**：戴征坚

### gen_bits

- **功能**：生成随机码字（0/1 比特流）
- **入参**：
  - `nbit` (int)：比特个数
  - `seed` (int | None)：随机种子，None 表示不固定种子
- **输出**：
  - `bits` (Vector)：长度为 nbit 的 0/1 比特向量
- **主要流程**：
  1. 用 `np.random.default_rng(seed)` 创建随机数生成器；
  2. 调用 `integers(0, 2, nbit)` 生成 0/1 整数；
  3. 用 `astype(int)` 转成整型向量并返回 `bits`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 nbit 与 seed"] --> B["rng = default_rng(seed)"]
    B --> C["bits = rng.integers(0, 2, nbit)"]
    C --> D["astype(int)"]
    D --> E["返回 bits"]
```

- **作者**：戴征坚

### qam_const

- **功能**：生成指定调制方式的 QAM 星座图（Gray 映射，能量归一）
- **入参**：
  - `mod_type` (str)：调制方式，支持 bpsk/qpsk/16qam/64qam/256qam/1024qam，默认 qpsk
- **输出**：
  - `b` (int)：每符号比特数
  - `M` (int)：星座点数（2^b）
  - `const` (Vector)：归一化星座点
  - `labels` (ndarray)：比特标签（M × b）
- **主要流程**：
  1. 将 `mod_type` 转小写，先查 `_MOD_CACHE`，命中则直接返回缓存结果；
  2. 校验 `mod_type` 是否在 `_MOD_BITS` 中，不在则抛 `ValueError`；
  3. 取每符号比特数 `b`，计算星座点数 `M = 2**b`；
  4. `b == 1` 时按 BPSK 生成两个实轴星座点与单比特标签；
  5. 否则按方型 QAM：`k = b // 2`、`L = 2**k`，循环 `m = 0..M-1`，高 `k` 比特映射 I 轴、低 `k` 比特映射 Q 轴，分别做 Gray 编码并生成 I/Q 电平和 `labels`；
  6. 用 `const / sqrt(mean(abs(const)**2))` 做能量归一；
  7. 将 `(b, M, const, labels)` 写入 `_MOD_CACHE` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 mod_type"] --> B["mod_type 转小写"]
    B --> C{"命中 _MOD_CACHE?"}
    C -- "是" --> C1["返回缓存结果"]
    C -- "否" --> D{"在 _MOD_BITS 中?"}
    D -- "否" --> D1["抛出 ValueError"]
    D -- "是" --> E["b = 每符号比特数，M = 2^b"]
    E --> F{"b == 1?"}
    F -- "是" --> G["BPSK：两个实轴星座点 -1 与 +1，单比特标签"]
    F -- "否" --> H["k = b // 2，L = 2^k"]
    H --> I["循环 m = 0 到 M-1：高 k 比特映射 I 轴，低 k 比特映射 Q 轴"]
    I --> J["对 I/Q 分别 Gray 编码并生成星座点与 labels"]
    G --> K["const 能量归一"]
    J --> K
    K --> L["写入 _MOD_CACHE"]
    L --> M["返回 b, M, const, labels"]
```

- **说明**：方型 QAM 采用 I/Q 两轴独立 Gray 编码，高 b/2 比特映射 I 轴，低 b/2 比特映射 Q 轴；除 BPSK 外，QPSK/16QAM/64QAM/256QAM/1024QAM 共用该方型分支
- **作者**：戴征坚

### qam_mod

- **功能**：QAM 调制，将 0/1 比特流映射为复数符号
- **入参**：
  - `bits` (Vector)：0/1 比特向量（长度不要求是 b 的整数倍，不足时末尾补 0）
  - `mod_type` (str)：调制方式，默认 qpsk
- **输出**：
  - `sym` (Vector)：QAM 复数符号，长度 = ceil(len(bits)/b)
- **主要流程**：
  1. 调用 `qam_const(mod_type)` 取 `b` 与 `const`（同时完成调制方式校验）；
  2. 将 `bits` 转成一维 `int` 数组；
  3. 校验所有比特只能为 0/1，否则抛 `ValueError`；
  4. 计算 `pad = (-len(bits)) % b`，`pad` 非 0 时在末尾补 0；
  5. 将比特重排为 `(-1, b)`，按 MSB 优先用 `2**(b-1..0)` 点乘得到星座索引；
  6. 用索引取 `const[idx]` 得到 `sym` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 bits 与 mod_type"] --> B["调用 qam_const 取 b 与 const"]
    B --> C["bits 转为一维 int 数组"]
    C --> D{"存在非 0/1 比特?"}
    D -- "是" --> D1["抛出 ValueError"]
    D -- "否" --> E["pad = (-n) % b"]
    E --> F{"pad 大于 0?"}
    F -- "是" --> G["末尾补 pad 个 0"]
    F -- "否" --> H["reshape 为 (-1, b)"]
    G --> H
    H --> I["按 MSB 优先点乘 2 的幂得到星座索引"]
    I --> J["sym 取 const 的 idx 项"]
    J --> K["返回 sym"]
```

- **说明**：QPSK/16QAM/64QAM/256QAM 等调制方式不在本函数内单独分支，统一由 `qam_const` 返回的 `b` 与 `const` 完成映射，仅 `b` 不同
- **作者**：戴征坚

### qam_demod

- **功能**：QAM 解调，最近邻判决后映射回 0/1 比特流
- **入参**：
  - `sym` (Vector)：QAM 复数符号向量
  - `mod_type` (str)：调制方式，默认 qpsk
- **输出**：
  - `bits` (Vector)：解调后的 0/1 比特向量，长度 = len(sym)·b
- **主要流程**：
  1. 调用 `qam_const(mod_type)` 取 `b` 与 `const`；
  2. 将 `sym` 转成一维数组；
  3. 计算每个符号到所有星座点的欧氏距离，`argmin` 得到最近邻索引；
  4. 将索引按 MSB 优先展开为 `b` 位比特并展平；
  5. 返回 `bits`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 sym 与 mod_type"] --> B["调用 qam_const 取 b 与 const"]
    B --> C["sym 转为一维数组"]
    C --> D["计算 sym 到各星座点的欧氏距离"]
    D --> E["argmin 得到最近邻索引"]
    E --> F["按 MSB 优先展开 b 位比特"]
    F --> G["返回 bits"]
```

- **说明**：QPSK/16QAM/64QAM/256QAM 等调制方式不在本函数内单独分支，统一由 `qam_const` 返回的 `b` 与 `const` 完成最近邻判决与比特展开，仅 `b` 不同
- **作者**：戴征坚

### plot_const

- **功能**：绘制 QAM 星座图
- **入参**：
  - `sym` (Vector)：QAM 复数符号向量
  - `mod_type` (str)：调制方式，默认 qpsk
  - `plot` (str | None)：图标题，None 时自动生成
- **输出**：
  - `fig` (Figure)：图对象
  - `ax` (Axes)：坐标轴对象
- **主要流程**：
  1. `plot` 为 `None` 时用 `"{mod_type.upper()} 星座图"` 作为标题；
  2. 创建 `fig`、`ax`；
  3. 用 `scatter` 绘制符号的 I/Q 分量（`s=4`、点标记）；
  4. 设置标题、I/Q 坐标轴标签与网格；
  5. 画 `I=0`、`Q=0` 参考线，设置等比例坐标、边距并添加图例；
  6. 返回 `fig`、`ax`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 sym、mod_type、plot"] --> B{"plot 为 None?"}
    B -- "是" --> C["标题 = 调制方式 + 星座图"]
    B -- "否" --> D["创建 fig 与 ax"]
    C --> D
    D --> E["scatter 绘制符号的 I/Q 分量"]
    E --> F["设置标题、I/Q 轴标签与网格"]
    F --> G["画 I=0 与 Q=0 参考线"]
    G --> H["等比例坐标、边距与图例"]
    H --> I["返回 fig, ax"]
```

- **作者**：戴征坚

### nr_bit_num

- **功能**：计算单时隙（满秩）可承载的总比特数
- **入参**：
  - `ofdm` (dict)：含 qam、N_rb、N_sc_rb、N_symb_slot
  - `n_port` (int)：端口数（流数）
- **输出**：
  - `n_bit` (int)：总比特数
  - `n_data_re` (int)：每端口数据 RE 数
- **主要流程**：
  1. 读取 `ofdm["qam"]`，`n_port` 取自入参；
  2. 按 `n_port <= 4` 取 `num_sym = 1`，否则取 `2`；
  3. 调用 `qam_const` 取每符号比特数 `b`；
  4. 计算 `N_sc = N_rb × N_sc_rb`、`N_symb = N_symb_slot`；
  5. 按 `n_port <= 2` 取 `n_group = 1`，否则取 `2`；
  6. 计算 DMRS 占用 RE 数 `n_dmrs = 6 × N_rb × num_sym × n_group`，再得 `n_data_re = N_sc × N_symb − n_dmrs`；
  7. 计算 `n_bit = n_port × n_data_re × b` 并返回 `n_bit, n_data_re`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ofdm 字典与 n_port"] --> B["读取 qam，n_port 取入参"]
    B --> C{"n_port 不超过 4?"}
    C -- "是" --> D["num_sym = 1"]
    C -- "否" --> E["num_sym = 2"]
    D --> F["qam_const 取每符号比特数 b"]
    E --> F
    F --> G["N_sc = N_rb × N_sc_rb，N_symb = N_symb_slot"]
    G --> H{"n_port 不超过 2?"}
    H -- "是" --> I["n_group = 1"]
    H -- "否" --> J["n_group = 2"]
    I --> K["n_dmrs = 6 × N_rb × num_sym × n_group"]
    J --> K
    K --> L["n_data_re = N_sc × N_symb − n_dmrs"]
    L --> M["n_bit = n_port × n_data_re × b"]
    M --> N["返回 n_bit, n_data_re"]
```

- **说明**：数据 RE 数 = N_sc × N_symb − DMRS 占用 RE；DMRS 开销按 CDM group 数计算
- **作者**：戴征坚

### gold_seq

- **功能**：生成 5G NR Gold 伪随机序列 c(n)（TS 38.211 5.2.1）
- **入参**：
  - `c_init` (int)：序列初始化值
  - `length` (int)：序列长度
- **输出**：
  - `c` (Vector)：长度为 length 的 0/1 比特向量
- **主要流程**：
  1. 设 `Nc = 1600`，生成总长 `n = length + Nc`；
  2. 初始化 `x1`、`x2` 为长度 `n + 31` 的整型零向量，并置 `x1[0] = 1`；
  3. 循环 `i = 0..30`，用 `c_init` 的第 `i` 位初始化 `x2[i]`；
  4. 循环 `i = 0..n-1`，按 TS 38.211 递推 `x1[i+31]` 与 `x2[i+31]`（模 2）；
  5. 取 `x1[Nc:Nc+length]` 与 `x2[Nc:Nc+length]` 相加模 2，得到 `c` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 c_init 与 length"] --> B["Nc = 1600，n = length + Nc"]
    B --> C["x1、x2 初始化为 0，x1 首元素置 1"]
    C --> D["循环 i = 0 到 30：用 c_init 的第 i 位初始化 x2"]
    D --> E["循环 i = 0 到 n-1：递推 x1 与 x2 并模 2"]
    E --> F["取偏移 Nc 后的两段序列相加并模 2"]
    F --> G["返回 c"]
```

- **作者**：戴征坚

### nr_dmrs

- **功能**：生成 PDSCH DMRS 参考信号序列（Type1，单/双符号，FD-OCC/TD-OCC）
- **入参**：
  - `ofdm` (dict)：含 N_rb、N_symb_slot、N_sc_rb
  - `n_id` (int)：加扰 ID，默认 0
  - `l_dmrs` (int)：第一个 DMRS 所在符号索引，默认 2
  - `port` (int)：天线端口号 0~7，默认 0
  - `num_sym` (int)：DMRS 符号数，1 单符号；2 双符号，默认 1
- **输出**：
  - `dmrs` (ndarray)：带 OCC 的 DMRS 符号；单符号为 [6·N_rb]，双符号为 [2, 6·N_rb]
  - `k` (Vector)：DMRS 子载波索引（双符号共用一组）
- **主要流程**：
  1. 端口校验：`num_sym == 1` 时要求 `port` 在 0~3，`num_sym == 2` 时要求 `port` 在 0~7，`num_sym` 其他取值直接抛 `ValueError`；
  2. 计算每端口每符号 DMRS RE 数 `n_re = 6 × N_rb`；
  3. 由 `n_id`、`l_dmrs` 计算 `c_init`（对 `2**31` 取模），调用 `gold_seq` 生成长度 `2·n_re` 的比特序列 `c`；
  4. 将相邻两个比特映射为 QPSK 复数符号 `r`（实部/虚部各除以 `sqrt(2)`）；
  5. 由 `delta = (port // 2) % 2` 确定 CDM 组；按 `port` 奇偶选频域 OCC `wf`，按 `port < 4` 选时域 OCC `wt`；
  6. 将 `wf` 周期扩展到 `3·N_rb` 个位置，与 `r` 相乘得到频域码分符号 `dmrs_fd`；
  7. 生成 DMRS 子载波索引 `k`（每 RB 从 `delta` 开始每隔 2 取一个，共 6 个）；
  8. `num_sym == 1` 时 `dmrs = dmrs_fd`；`num_sym == 2` 时分别乘 `wt[0]、wt[1]` 组成两符号，返回 `dmrs, k`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ofdm、n_id、l_dmrs、port、num_sym"] --> B{"num_sym 取值"}
    B -- "1" --> C{"port 在 0 到 3?"}
    C -- "否" --> C1["抛出 ValueError"]
    C -- "是" --> E["n_re = 6 × N_rb"]
    B -- "2" --> D{"port 在 0 到 7?"}
    D -- "否" --> D1["抛出 ValueError"]
    D -- "是" --> E
    B -- "其他" --> D2["抛出 ValueError"]
    E --> F["计算 c_init 并生成 Gold 序列 c"]
    F --> G["相邻两 bit 映射为 QPSK 符号 r"]
    G --> H["delta = (port // 2) % 2 确定 CDM 组"]
    H --> I["按 port 奇偶取频域 OCC wf，port 小于 4 取时域 OCC wt"]
    I --> J["扩展 wf 并与 r 相乘得到 dmrs_fd"]
    J --> K["生成每 RB 6 个 DMRS 子载波索引 k"]
    K --> L{"num_sym == 1?"}
    L -- "是" --> M["dmrs = dmrs_fd"]
    L -- "否" --> N["两符号分别乘 wt 的第 0 与第 1 个元素"]
    M --> O["返回 dmrs, k"]
    N --> O
```

- **说明**：Type1 支持单/双符号，含 FD-OCC 与 TD-OCC 码分，每端口每 RB 6 个 DMRS RE；CDM 组由 delta = (port // 2) % 2 决定（0 取偶子载波，1 取奇子载波），频域 OCC 按 port 奇偶取 [1,1] 或 [1,-1]，时域 OCC 在 port 小于 4 时取 [1,1]、否则取 [1,-1]
- **作者**：戴征坚

### nr_port_map

- **功能**：调制符号到端口的映射（按列填充）
- **入参**：
  - `sym` (Vector)：调制符号向量
  - `n_port` (int)：端口数，默认 1
- **输出**：
  - `sig_port` (ndarray)：端口映射矩阵 [n_port, n_col]
- **主要流程**：
  1. 将 `sym` 转成一维数组；
  2. 计算 `n = len(sym)`，`n_col = ceil(n / n_port)`；
  3. 计算 `pad = n_col × n_port − n`，非 0 时末尾补 `pad` 个 0；
  4. 按 Fortran 序（列优先）`reshape(n_port, n_col)` 得到 `sig_port`；
  5. 返回 `sig_port`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 sym 与 n_port"] --> B["sym 转为一维数组"]
    B --> C["n = len(sym)，n_col = ceil(n / n_port)"]
    C --> D["pad = n_col × n_port − n"]
    D --> E{"pad 大于 0?"}
    E -- "是" --> F["末尾补 pad 个 0"]
    E -- "否" --> G["按列优先 reshape 为 n_port × n_col"]
    F --> G
    G --> H["返回 sig_port"]
```

- **作者**：戴征坚

### nr_re_map

- **功能**：将端口符号与 DMRS 映射到资源网格（频率优先）
- **入参**：
  - `ofdm` (dict)：含 N_rb、N_sc_rb、N_symb_slot、N_dmrs
  - `sig_port` (ndarray)：端口映射后的符号
  - `n_id` (int)：DMRS 加扰 ID，默认 0
  - `l_dmrs` (int)：第一个 DMRS 符号索引，默认 2
  - `port` (int)：起始 DMRS 端口号，默认 0
- **输出**：
  - `grid` (ndarray)：资源网格 [n_port, N_sc, N_symb]
  - `dmrs_k` (Vector)：DMRS 占用子载波索引并集
- **主要流程**：
  1. 读取 `num_sym = ofdm["N_dmrs"]`；`sig_port` 转数组，一维时提升为 `[1, n]`，得到 `n_port、n_col`；
  2. 计算 `N_sc = N_rb × N_sc_rb`、`N_symb = N_symb_slot`；
  3. 循环 `p = 0..n_port-1`，以 `port + p` 调用 `nr_dmrs` 生成本端口 DMRS 与子载波索引，分别存入列表；
  4. 用所有端口的 DMRS 子载波索引构造 `is_dmrs` 掩码（双符号时同时标记 `l_dmrs + 1`）；
  5. 对所有端口索引取并集、去重、升序得到 `dmrs_k`，并计算 `n_dmrs = len(dmrs_k) × num_sym`、`n_data_re = N_sc × N_symb − n_dmrs`；
  6. 若 `n_col > n_data_re`，抛 `ValueError`；
  7. 创建 `grid`，逐端口先按单/双符号填入本端口 DMRS；
  8. 同一端口内按 `l`、`k` 双重循环频率优先填充数据 RE（跳过 DMRS 并集位置；`idx` 超过 `n_col` 后不再写入但继续递增），返回 `grid, dmrs_k`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ofdm、sig_port、n_id、l_dmrs、port"] --> B["读取 N_dmrs，sig_port 转数组"]
    B --> C{"sig_port 是一维?"}
    C -- "是" --> D["提升为 2 维"]
    C -- "否" --> E["n_port、n_col = sig_port.shape"]
    D --> E
    E --> F["计算 N_sc 与 N_symb"]
    F --> G["循环各端口调用 nr_dmrs，收集 DMRS 与子载波索引"]
    G --> H["用各端口 DMRS 索引置 is_dmrs 掩码"]
    H --> I{"num_sym == 2?"}
    I -- "是" --> J["同时标记 l_dmrs + 1"]
    I -- "否" --> K["dmrs_k 取并集、去重、排序"]
    J --> K
    K --> L["计算 n_data_re = 总 RE − DMRS RE"]
    L --> M{"n_col 大于 n_data_re?"}
    M -- "是" --> M1["抛出 ValueError"]
    M -- "否" --> N["逐端口循环：按单或双符号填本端口 DMRS"]
    N --> O["端口内按符号和子载波频率优先填数据 RE"]
    O --> P["返回 grid, dmrs_k"]
```

- **说明**：不考虑 PDCCH；RE 映射频率优先，数据 RE 为 DMRS 并集之外的 RE
- **作者**：戴征坚

### nr_demod

- **功能**：接收端单端口解调：DMRS 信道估计 -> 均衡 -> QAM 解调 -> EVM
- **入参**：
  - `grid` (ndarray)：单端口 [N_sc, N_symb] 或多端口网格
  - `ofdm` (dict)：物理层参数字典
  - `n_port` (int)：总端口数（用于构造所有端口 DMRS 的并集掩码）
  - `port` (int)：DMRS 端口号，默认 0
  - `n_id` (int)：DMRS 加扰 ID，默认 0
  - `l_dmrs` (int)：DMRS 符号索引，默认 2
  - `plot` (str | None)：星座图标题，None 不画图
- **输出**：
  - `sym_rx` (Vector)：均衡后的 QAM 符号
  - `evm` (float)：均方根 EVM (%)
  - `bits_rx` (Vector)：解调比特流
  - `H` (Vector)：频域信道估计
- **主要流程**：
  1. `grid` 转数组：三维时取 `grid[port]`；若结果不是二维则抛 `ValueError`；
  2. 读取 `num_sym`、`N_sc`、`N_symb`，调用 `nr_dmrs` 生成该端口的本地 DMRS 与子载波索引 `k_dmrs`；
  3. 做 LS 信道估计：单符号直接 `rx_dmrs / dmrs_local`；双符号分别估计后对两符号取平均；
  4. 以 `half = N_sc // 2` 分段，对正频段和负频段分别对实部、虚部线性内插，得到全子载波 `H`（不跨 DC 保护带）；
  5. 遍历 `n_port` 个端口（从 0 编号）调用 `nr_dmrs`，构造所有端口 DMRS 的并集掩码 `is_dmrs`；
  6. 按 `l`、`k` 频率优先遍历数据 RE，跳过 DMRS 并集位置，用 `grid[k, l] / H[k]` 做迫零均衡得到 `sym_rx`；
  7. 用 `qam_const` 的星座点做最近邻判决，按公式计算 EVM；
  8. 调用 `qam_demod` 得到 `bits_rx`；`plot` 非空时绘制星座图；返回 `sym_rx, evm, bits_rx, H`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 grid、ofdm、n_port、port、n_id、l_dmrs、plot"] --> B{"grid 是三维?"}
    B -- "是" --> C["按 port 取 grid 对应端口"]
    B -- "否" --> D{"grid 是二维?"}
    C --> D
    D -- "否" --> D1["抛出 ValueError"]
    D -- "是" --> E["计算 num_sym、N_sc、N_symb"]
    E --> F["生成本地 DMRS 与子载波索引 k_dmrs"]
    F --> G{"num_sym == 1?"}
    G -- "是" --> H["单符号 LS 估计 h_dmrs"]
    G -- "否" --> I["双符号分别 LS 后取平均"]
    H --> J["正频与负频分段线性内插得到 H"]
    I --> J
    J --> K["遍历 n_port 个端口构造 DMRS 并集掩码"]
    K --> L["频率优先提取数据 RE 并做迫零均衡"]
    L --> M["最近邻判决并计算 EVM"]
    M --> N["qam_demod 得到 bits_rx"]
    N --> O{"plot 非空?"}
    O -- "是" --> P["绘制均衡后星座图"]
    O -- "否" --> Q["返回 sym_rx, evm, bits_rx, H"]
    P --> Q
```

- **说明**：DMRS 信道估计采用 LS，双符号时两符号平均，频域线性内插后对数据 RE 迫零均衡；EVM = sqrt(mean|sym_rx − sym_ideal|² / mean|sym_ideal|²) × 100%
- **作者**：戴征坚

### nr_cp_search

- **功能**：利用符号 0 的长 CP 自相关估计时延
- **入参**：
  - `s` (Vector)：时域接收 OFDM 信号
  - `ofdm` (dict)：含 N_fft、scs
- **输出**：
  - `tau` (int)：CP 起点采样偏移
- **主要流程**：
  1. `s` 转数组；二维时取第一通道 `s[0]`，否则使用原信号；
  2. 由 `N_fft` 与 `scs` 计算 `mu` 和长 CP 长度 `cp_long`；
  3. 取首符号区域 `s_sym0`（长度 `min(N_fft + 2·cp_long, len(s0))`），初始化相关值数组；
  4. 循环 `d = 0..cp_long`：取 `x = s_sym0[d:d+cp_long]`、`y = s_sym0[d+N_fft:d+N_fft+cp_long]`；
  5. 计算能量归一化互相关 `|sum(x·conj(y))| / sqrt(sum|x|²·sum|y|²)`，分母为 0 时记 0；
  6. 取相关值最大位置 `argmax` 作为 `tau` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s 与 ofdm"] --> B["s 转数组"]
    B --> C{"s 是二维?"}
    C -- "是" --> D["取第一通道"]
    C -- "否" --> E["使用原信号"]
    D --> F["计算 mu 与长 CP 长度 cp_long"]
    E --> F
    F --> G["截取首符号区域，初始化相关值数组"]
    G --> H["循环 d = 0 到 cp_long"]
    H --> I["取 CP 段 x 与主体末尾段 y"]
    I --> J["计算能量归一化互相关，分母为 0 时记 0"]
    J --> K{"还有 d?"}
    K -- "是" --> I
    K -- "否" --> L["argmax 得到 tau"]
    L --> M["返回 tau"]
```

- **说明**：仅搜索长 CP 长度范围，采用能量归一化互相关，argmax 即 CP 起点偏移
- **作者**：戴征坚

### nr_ofdm_demod

- **功能**：时域 OFDM 信号 -> 调制信号（CP 时延 -> 去 CP -> FFT -> DMRS 解调）
- **入参**：
  - `s` (Vector)：时域接收 OFDM 信号
  - `ofdm` (dict)：物理层参数字典
  - `n_port` (int)：总端口数（传给 nr_demod 构造 DMRS 并集掩码）
  - `port` (int)：DMRS 端口号，默认 0
  - `n_id` (int)：DMRS 加扰 ID，默认 0
  - `l_dmrs` (int)：DMRS 符号索引，默认 2
  - `plot` (str | None)：星座图标题，None 不画图
- **输出**：
  - `sym_rx` (Vector)：均衡后的 QAM 符号
  - `evm` (float)：均方根 EVM (%)
  - `bits_rx` (Vector)：解调比特流
  - `grid` (ndarray)：频域资源网格
  - `tau` (int)：估计时延
- **主要流程**：
  1. `s` 转数组，一维时提升为 `[1, N]`，得到 `n_ch、N_total`；
  2. 计算 `N_fft、N_sc、N_symb、half`，以及短 CP、长 CP 长度；
  3. 调用 `nr_cp_search` 估计符号 0 的 CP 起点偏移 `tau`；
  4. 初始化 `grid`，`pos = tau`；循环 `l = 0..N_symb-1`：按 `l % (7·2**mu)` 选择长 CP 或短 CP，`pos` 跳过 CP；
  5. 截取符号主体段并按 `N_fft` 点做 FFT，乘 `1/sqrt(N_sc)` 归一化；
  6. 低频子载波写入 `grid[:half]`，高频子载波从 `X[N_fft-half:]` 镜像写入 `grid[half:]`；
  7. `pos` 跳过符号主体，进入下一符号；循环结束后单通道降维为 `[N_sc, N_symb]`；
  8. 传入 `n_port` 调用 `nr_demod` 解调，返回 `sym_rx, evm, bits_rx, grid, tau`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s、ofdm、n_port、port、n_id、l_dmrs、plot"] --> B["s 转数组"]
    B --> C{"s 是一维?"}
    C -- "是" --> D["提升为 2 维"]
    C -- "否" --> E["计算 N_fft、N_sc、N_symb 与 CP 长度"]
    D --> E
    E --> F["调用 nr_cp_search 估计 tau"]
    F --> G["pos = tau，循环 l = 0 到 N_symb-1"]
    G --> H["按符号位置选择长 CP 或短 CP"]
    H --> I["pos 跳过 CP 并截取主体段"]
    I --> J["对主体段做 N_fft 点 FFT 并乘 1/sqrt(N_sc)"]
    J --> K["低频与高频镜像写入 grid"]
    K --> L["pos 跳过主体，进入下一符号"]
    L --> M{"还有符号?"}
    M -- "是" --> H
    M -- "否" --> N["单通道降维"]
    N --> O["传入 n_port 调用 nr_demod 解调"]
    O --> P["返回 sym_rx, evm, bits_rx, grid, tau"]
```

- **说明**：处理流程为 CP 时延估计 -> 去 CP -> FFT -> nr_demod；FFT 归一化与发射端 IFFT 对应
- **作者**：戴征坚

### nr_plot_grid

- **功能**：绘制资源网格图（按幅值）
- **入参**：
  - `grid` (ndarray)：二维资源网格 [N_sc, N_symb]
  - `l_dmrs` (int)：DMRS 所在符号索引，默认 2
  - `plot` (str | None)：图标题，None 时自动生成
- **输出**：
  - `fig` (Figure)：图对象
  - `ax` (Axes)：坐标轴对象
- **主要流程**：
  1. `grid` 转数组，校验必须为二维，否则抛 `ValueError`；
  2. `plot` 为 `None` 时使用默认标题 "资源网格 (RE 映射)"；
  3. 创建 `fig`、`ax`，用 `imshow` 绘制 `abs(grid)` 的转置（幅值热图）；
  4. 在 `l = l_dmrs` 处画红色虚线并标注 DMRS 符号；
  5. 设置标题、子载波/OFDM 符号坐标轴标签，添加幅值色条与图例；
  6. 返回 `fig`、`ax`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 grid、l_dmrs、plot"] --> B["grid 转数组"]
    B --> C{"grid 是二维?"}
    C -- "否" --> C1["抛出 ValueError"]
    C -- "是" --> D{"plot 为 None?"}
    D -- "是" --> E["标题 = 资源网格 (RE 映射)"]
    D -- "否" --> F["创建 fig 与 ax"]
    E --> F
    F --> G["imshow 绘制幅值热图"]
    G --> H["画 l_dmrs 红色虚线"]
    H --> I["设置标题、坐标轴与色条"]
    I --> J["添加图例"]
    J --> K["返回 fig, ax"]
```

- **作者**：戴征坚

### nr_ofdm_mod

- **功能**：资源网格生成时域 OFDM 符号（IFFT + 加 CP）
- **入参**：
  - `grid` (ndarray)：资源网格 [n_port, N_sc, N_symb] 或单端口
  - `ofdm` (dict)：含 N_fft、N_rb、N_sc_rb、N_symb_slot、scs
- **输出**：
  - `s` (ndarray)：时域 OFDM 信号 [n_port, N_total]
- **主要流程**：
  1. `grid` 转数组，二维时提升为 `[1, N_sc, N_symb]`，得到 `n_port、N_sc、N_symb`；
  2. 读取 `N_fft`，以 `half = N_sc // 2` 构造 `N_fft` 点频域向量 `X`；
  3. 低频子载波写入 `X[:, :half]`，高频子载波镜像写入 `X[:, N_fft-half:]`；
  4. 做 `sqrt(N_sc) × ifft(X)` 得到时域符号 `t`；
  5. 由 `scs` 计算 `mu`、短 CP、长 CP 长度；
  6. 循环 `l = 0..N_symb-1`：按 `l % (7·2**mu)` 选择 CP 长度，取符号末尾 `cp` 点作为 CP，与符号主体依次加入列表；
  7. 沿时间轴拼接所有 CP 和符号主体，返回 `s`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 grid 与 ofdm"] --> B["grid 转数组"]
    B --> C{"grid 是二维?"}
    C -- "是" --> D["提升为三维"]
    C -- "否" --> E["读取 n_port、N_sc、N_symb 与 N_fft"]
    D --> E
    E --> F["构造 N_fft 点频域向量 X"]
    F --> G["低频与高频镜像写入 X，DC 与保护带置 0"]
    G --> H["t = sqrt(N_sc) × ifft(X)"]
    H --> I["计算长 CP 与短 CP 长度"]
    I --> J["循环 l = 0 到 N_symb-1"]
    J --> K["按 l 选择 CP 长度，取符号末尾 cp 点作为 CP"]
    K --> L["拼接 CP 与符号主体"]
    L --> M{"还有符号?"}
    M -- "是" --> K
    M -- "否" --> N["沿时间轴拼接全部符号"]
    N --> O["返回 s"]
```

- **说明**：子载波按低频/高频镜像映射，DC 与保护带置 0；时域 s = sqrt(N_sc)·ifft(X)（功率守恒）；长 CP 位于每半帧首符号（μ=1 时 l=7·2^μ）
- **作者**：戴征坚

### nr_rm_cp

- **功能**：去循环前缀（CP），提取各 OFDM 符号主体
- **入参**：
  - `s` (Vector)：单通道基带时域信号
  - `ofdm` (dict)：含 N_fft、scs、N_symb_slot
  - `tau` (int)：符号 0 的 CP 起点偏移
- **输出**：
  - `sym_td` (ndarray)：去 CP 后的符号块 [N_symb, N_fft]
- **主要流程**：
  1. `s` 转数组，读取 `N_fft、N_symb`，由 `scs` 计算短 CP、长 CP 长度；
  2. 初始化 `sym_td` 为 `[N_symb, N_fft]` 零矩阵，`pos = tau`；
  3. 循环 `l = 0..N_symb-1`：按 `l % (7·2**mu)` 选择 CP 长度，`pos` 跳过 CP；
  4. 截取 `N_fft` 点符号主体；长度不足时末尾补零；
  5. 写入 `sym_td[l]`，`pos` 跳过符号主体；
  6. 循环结束返回 `sym_td`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s、ofdm、tau"] --> B["s 转数组，计算 N_fft、N_symb 与 CP 长度"]
    B --> C["sym_td 初始化为 0，pos = tau"]
    C --> D["循环 l = 0 到 N_symb-1"]
    D --> E["选择本符号 CP 长度，pos 跳过 CP"]
    E --> F["截取 N_fft 点符号主体"]
    F --> G{"长度不足 N_fft?"}
    G -- "是" --> H["末尾补零"]
    G -- "否" --> I["写入 sym_td 的第 l 行"]
    H --> I
    I --> J["pos 跳过符号主体"]
    J --> K{"还有符号?"}
    K -- "是" --> D
    K -- "否" --> L["返回 sym_td"]
```

- **说明**：符号 0 用长 CP，其余用短 CP；末尾不足 N_fft 时补零
- **作者**：戴征坚

### nr_fft_sym

- **功能**：时域 OFDM 符号块 -> 频域资源网格（FFT）
- **入参**：
  - `sym_td` (ndarray)：去 CP 后的符号块 [N_symb, N_fft]
  - `ofdm` (dict)：含 N_fft、N_rb、N_sc_rb、N_symb_slot
- **输出**：
  - `grid` (ndarray)：频域资源网格 [N_sc, N_symb]
- **主要流程**：
  1. 读取 `N_fft、N_sc、half`；
  2. 对 `sym_td` 按行做 FFT，乘 `1/sqrt(N_sc)` 归一化；
  3. 创建 `[N_sc, N_symb_slot]` 的 `grid`；
  4. 低频子载波写入 `grid[:half]`，高频子载波从 `X[:, N_fft-half:]` 镜像写入 `grid[half:]`；
  5. 返回 `grid`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 sym_td 与 ofdm"] --> B["读取 N_fft、N_sc、half"]
    B --> C["按行 FFT 并乘 1/sqrt(N_sc)"]
    C --> D["创建 grid"]
    D --> E["低频子载波写入前半"]
    E --> F["高频镜像写入后半"]
    F --> G["返回 grid"]
```

- **说明**：FFT 乘 1/sqrt(N_sc) 归一化，与发射端 IFFT 对应；低频/高频镜像还原
- **作者**：戴征坚

### snr_cp

- **功能**：基于 CP 重复特性的时域 SNR 估计
- **入参**：
  - `s` (Vector)：接收端基带时域信号
  - `ofdm` (dict)：物理层参数字典
  - `tau` (int)：符号 0 的 CP 起点偏移，默认 0
- **输出**：
  - `snr` (float)：时域 SNR (dB)
- **主要流程**：
  1. `s` 转数组，读取 `N_fft、N_symb`，由 `scs` 计算短 CP、长 CP 长度；
  2. 设 `pos = tau`，初始化 `y1_list`、`y2_list`；
  3. 循环 `l = 0..N_symb-1`：按 `l % (7·2**mu)` 选择 CP 长度，计算本符号终点 `end = pos + cp + N_fft + cp`；
  4. 若 `end > len(s)` 则跳出循环；否则记录 CP 段 `s[pos:pos+cp]` 与主体末尾段 `s[pos+N_fft:pos+N_fft+cp]`；
  5. `pos += cp + N_fft` 移到下一符号 CP 起点；
  6. 拼接 `y1`、`y2`，计算 `p_noise = mean(|y1−y2|²)/2`、`p_total = (mean|y1|² + mean|y2|²)/2`、`p_sig = p_total − p_noise`；
  7. 返回 `10·log10(p_sig / p_noise)`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s、ofdm、tau"] --> B["s 转数组，计算 N_fft、N_symb 与 CP 长度"]
    B --> C["pos = tau，初始化 y1 与 y2 列表"]
    C --> D["循环 l = 0 到 N_symb-1"]
    D --> E["计算本符号终点 end"]
    E --> F{"end 超过信号长度?"}
    F -- "是" --> G["跳出循环"]
    F -- "否" --> H["记录 CP 段与主体末尾段"]
    H --> I["pos 移到下一符号"]
    I --> J{"还有符号?"}
    J -- "是" --> D
    J -- "否" --> K["拼接 y1 与 y2"]
    G --> K
    K --> L["计算噪声功率、总功率与信号功率"]
    L --> M["返回 10 log10(Ps / Pn)"]
```

- **说明**：噪声功率 Pn = mean(|y1−y2|²)/2，总功率 Pt = (mean|y1|²+mean|y2|²)/2，信号功率 Ps = Pt − Pn，SNR = 10·log10(Ps/Pn)
- **作者**：戴征坚

## 内部辅助函数

### _gray

- **功能**：Gray 编码，返回 `n ^ (n >> 1)`
- **入参**：
  - `n` (int)：自然二进制数
- **输出**：
  - `g` (int)：对应的 Gray 码
- **主要流程**：
  1. 读取自然二进制数 `n`；
  2. 计算右移一位的结果 `n >> 1`；
  3. 将 `n` 与 `n >> 1` 按位异或得到 Gray 码 `g`；
  4. 返回 `g`。
- **作者**：戴征坚
