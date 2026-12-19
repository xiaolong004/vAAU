# carry_sig_dlib.py 子函数说明

源文件：`carry_sig_dlib.py`

## 文件说明

载波信号生成与削峰库：复信号按位宽与 dBFS 功率定标、CFR 多载波原型滤波器与 CPG 生成、峰值搜索、支持 0/2/4 倍插值的多相削峰，以及完整的数字中频（DUC）链路（载波插值、NCO 合路、定标、CFR 与 CFR 后插值）。本报告包含各子函数的主要流程与流程图。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| sig_calibration | 按 bit 位宽与 dBFS 功率对复信号定标并取整 | s0, nbit, pwr | s |
| gen_cpf_fil | 生成 CFR 的多载波原型滤波器 | fs, bw, nco, pwr | cpf_fil |
| gen_cpg | 生成滤波后的峰值抵消脉冲 | pp, ddc_posi, cpg_fil, n_cpg, n_up_samp | cpg |
| peak_search | 滑动窗范围内仅保留一个最大峰值 | s_peak, win_len | abs_peak |
| cfr | 简单削峰（0/2/4 倍插值），输出 EVM 恶化值 | s, cpg_fil, gate, n_up | s_cfr, evm |
| dif_duc | 完整 DUC 链路（插值、NCO 合路、定标、CFR、再插值） | s, dif, plot | s_dpd, s_cfr, s_cfr_in |

## 子函数详情

### sig_calibration

- **功能**：按 bit 位宽与 dBFS 功率对复信号做增益定标并取整
- **入参**：
  - `s0` (Vector)：输入信号向量（复信号）
  - `nbit` (int)：bit 位宽
  - `pwr` (float)：定标后的信号功率 (dBFS)
- **输出**：
  - `s` (Vector)：经增益调整并取整后的信号（复信号）
- **主要流程**：
  1. `pwr1 = 2^(nbit-1) × 10^(pwr/20)`，由位宽与 dBFS 功率得到满量程定标系数；
  2. `pwr2 = sqrt(mean(abs(s0)^2))`，计算输入复信号的 RMS；
  3. `s = round(s0 × pwr1 / pwr2)`，完成增益定标，实部与虚部分别取整；
  4. 返回 `s`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s0, nbit, pwr"] --> B["pwr1 = 2^(nbit-1) × 10^(pwr/20)"]
    B --> C["pwr2 = sqrt(mean(abs(s0)^2))"]
    C --> D["s = round(s0 × pwr1 / pwr2)"]
    D --> E["返回 s"]
```

- **说明**：定标后的目标幅度由位宽与 dBFS 功率共同决定，最终按输入 RMS 缩放并对实部、虚部分别四舍五入
- **作者**：戴征坚

### gen_cpf_fil

- **功能**：生成 CFR 的多载波原型滤波器（CPF），包含移频、功率加权、相加与归一化
- **入参**：
  - `fs` (float)：基带采样率
  - `bw` (list)：信号带宽向量（各个载波的带宽）
  - `nco` (list)：信号频点向量（各个载波的频点）
  - `pwr` (list)：各个载波的相对功率差 (dB)
- **输出**：
  - `cpf_fil` (Vector)：多载波 CFR 原型滤波器（最大幅度为 1）
- **主要流程**：
  1. `nc = len(bw)`，得到载波数；
  2. 对每个带宽 `b` 调用 `eqr_fir(fs, 0.4·b/2, 0.5·b/2, ap=1, astop=35)`，设计各载波的原型滤波器；
  3. 取所有滤波器的最大长度 `n_fil`，初始化 `n_fil` 点复数零向量 `cpf_fil`；
  4. 逐载波计算补零数 `n_pad`，左补 `n_pad//2` 个零、右补其余零，把滤波器补齐到 `n_fil` 点；
  5. 对补齐后的滤波器调用 `nco(tmp_fil, 2·fs, nco[i])` 搬到载波频点，乘 `10^(pwr[i]/20)` 功率权重，再乘中心相位补偿 `exp(-jπ·nco[i]·(n_fil-1)/(2·fs))` 后累加到 `cpf_fil`；
  6. 返回 `cpf_fil / max(abs(cpf_fil))`，即按最大幅度归一化。
- **流程图**：

```mermaid
flowchart TD
    A["输入 fs, bw, nco, pwr"] --> B["nc = len(bw)"]
    B --> C["逐个带宽设计 eqr_fir 原型滤波器"]
    C --> D["n_fil = 各滤波器最大长度"]
    D --> E["cpf_fil 初始化为 n_fil 点复数零向量"]
    E --> F{"i 小于 nc?"}
    F -- "是" --> G["计算补零数 n_pad，左右补零到 n_fil 点"]
    G --> H["nco 搬到 nco[i]，乘 10^(pwr[i]/20)"]
    H --> I["乘中心相位补偿后累加到 cpf_fil"]
    I --> J["i = i + 1"]
    J --> F
    F -- "否" --> K["cpf_fil = cpf_fil / max(abs(cpf_fil))"]
    K --> L["返回 cpf_fil"]
```

- **说明**：各载波原型滤波器按 2 倍速率使用，设计边缘分别取 `0.4·bw/2` 与 `0.5·bw/2`；合路结果按最大幅度归一化为 1
- **作者**：戴征坚

### gen_cpg

- **功能**：生成滤波后的峰值抵消脉冲（CPG）
- **入参**：
  - `pp` (Vector)：待抵消的峰值
  - `ddc_posi` (Vector)：峰值抽取的位置
  - `cpg_fil` (Vector)：跟信号频谱相关的 CPG 滤波器
  - `n_cpg` (int)：总的 CPG 个数
  - `n_up_samp` (int)：削峰插值倍数
- **输出**：
  - `cpg` (Vector)：滤波后的抵消脉冲
- **主要流程**：
  1. `cpg_fil = cpg_fil / max(abs(cpg_fil))`，将 CPG 滤波器的最大幅度归一化为 1；
  2. 若 `(len(cpg_fil) - 1) % 4 != 0`，在滤波器两端各补一个零；
  3. 拆分为 `fil1 = cpg_fil[::2]` 与 `fil2 = hstack((0, cpg_fil[1::2]))`，并计算半长 `nf = (len(fil1) - 1) / 2`；
  4. 初始化 CPG 使用计数 `cal_cpg`、CPG 不够次数计数 `cal_ovf`、位置栈 `posi_cpg`，并把 `pp` 与 `ddc_posi` 两端各补 `nf` 个零，`cpg` 初始化为同长度复数零向量；
  5. 逐点遍历 `i0`：只处理 `abs(pp[i0]) > 0` 的峰值；当 CPG 已满且 `i0 - posi_cpg[n_cpg-1] > 2·nf` 时释放一个 CPG（`cal_cpg` 减 1）；
  6. 若仍有空闲 CPG，按 `ddc_posi[i0] % n_up_samp == 1` 选择 `fil1`（成立）或 `fil2`（不成立），把 `pp[i0]` 倍滤波器叠加到 `cpg[i0-nf : i0+nf+1]`，随后 `cal_cpg` 加 1 并更新 `posi_cpg`；无空闲 CPG 时仅 `cal_ovf` 加 1；
  7. 截去 `cpg` 两端各 `nf` 点，返回 `cpg`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 pp, ddc_posi, cpg_fil, n_cpg, n_up_samp"] --> B["cpg_fil 按最大幅度归一化"]
    B --> C{"(len(cpg_fil) - 1) mod 4 不等于 0?"}
    C -- "是" --> D["滤波器两端各补一个零"]
    C -- "否" --> E["fil1 = cpg_fil[::2]，fil2 = 拼接 0 与 cpg_fil[1::2]"]
    D --> E
    E --> F["nf = (len(fil1) - 1) / 2，初始化 CPG 计数与位置栈"]
    F --> G["pp 与 ddc_posi 两端各补 nf 个零"]
    G --> H["cpg 初始化为同长度复数零向量"]
    H --> I{"i0 小于 len(pp)?"}
    I -- "否" --> J["截去 cpg 两端各 nf 点"]
    J --> K["返回 cpg"]
    I -- "是" --> L{"abs(pp[i0]) 大于 0?"}
    L -- "否" --> M["i0 = i0 + 1"]
    L -- "是" --> N{"cal_cpg 大于等于 n_cpg?"}
    N -- "是" --> O{"i0 - posi_cpg[n_cpg-1] 大于 2·nf?"}
    O -- "是" --> P["释放一个 CPG，cal_cpg = cal_cpg - 1"]
    O -- "否" --> Q{"cal_cpg 小于 n_cpg?"}
    P --> Q
    N -- "否" --> Q
    Q -- "否" --> R["cal_ovf = cal_ovf + 1"]
    R --> M
    Q -- "是" --> S{"ddc_posi[i0] mod n_up_samp == 1?"}
    S -- "是" --> T["叠加 pp[i0] × fil1 到 cpg 对应段"]
    S -- "否" --> U["叠加 pp[i0] × fil2 到 cpg 对应段"]
    T --> V["cal_cpg = cal_cpg + 1，更新 posi_cpg"]
    U --> V
    V --> M
    M --> I
```

- **说明**：滤波器长度不满足 `(len - 1) % 4 == 0` 时会自动两端补零；CPG 数量不足时该峰值不参与抵消，只累加 `cal_ovf`
- **作者**：戴征坚

### peak_search

- **功能**：峰值搜索，在滑动窗范围内仅保留一个最大峰值点
- **入参**：
  - `s_peak` (Vector)：峰值信号（已检测出的候选峰值）
  - `win_len` (int)：滑动窗口长度，默认 16 点
- **输出**：
  - `abs_peak` (Vector)：筛选后的峰值信号（每个滑动窗内仅保留最大峰值）
- **主要流程**：
  1. 取信号长度 `n`，`abs_peak` 初始化为 `n` 点零向量；
  2. 用 `nonzero(s_peak > 0)` 得到所有正峰值位置 `idx_peak`，统计个数 `npeak`；
  3. 若 `npeak == 0`，直接返回全零的 `abs_peak`；若 `npeak == 1`，直接返回 `s_peak.copy()`；
  4. 从第 `i` 个峰值开始，以 `curr_idx` 为窗口起点，向后搜索满足 `idx_peak[j] - curr_idx < win_len` 的峰值，并记录窗内最大值 `max_val` 及其位置 `max_pos`；
  5. 仅把窗内最大峰值写入 `abs_peak[idx_peak[max_pos]]`，随后把起点推进到 `j`（`j` 未前进时取 `i + 1`）；
  6. 所有峰值处理完毕后返回 `abs_peak`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s_peak, win_len"] --> B["n = len(s_peak)，abs_peak 初始化为 n 点零向量"]
    B --> C["idx_peak = nonzero(s_peak 大于 0)，npeak = 峰值个数"]
    C --> D{"npeak == 0?"}
    D -- "是" --> E["返回全零 abs_peak"]
    D -- "否" --> F{"npeak == 1?"}
    F -- "是" --> G["返回 s_peak 的副本"]
    F -- "否" --> H["i = 0"]
    H --> I{"i 小于 npeak?"}
    I -- "否" --> J["返回 abs_peak"]
    I -- "是" --> K["curr_idx = idx_peak[i]，max_val = s_peak[curr_idx]，max_pos = i"]
    K --> L["j = i + 1"]
    L --> M{"j 小于 npeak 且 idx_peak[j] - curr_idx 小于 win_len?"}
    M -- "是" --> N{"s_peak[idx_peak[j]] 大于 max_val?"}
    N -- "是" --> O["max_val = s_peak[idx_peak[j]]，max_pos = j"]
    N -- "否" --> P["j = j + 1"]
    O --> P
    P --> M
    M -- "否" --> Q["abs_peak[idx_peak[max_pos]] = max_val"]
    Q --> R{"j 大于 i?"}
    R -- "是" --> S["i = j"]
    R -- "否" --> T["i = i + 1"]
    S --> I
    T --> I
```

- **说明**：峰值位置按 `s_peak > 0` 判定；同一窗口按 `idx_peak[j] - curr_idx < win_len` 归并，窗口之间不重叠
- **作者**：戴征坚

### cfr

- **功能**：实现约定的简单削峰功能，支持 0/2/4 倍插值的多相削峰，输出 EVM 恶化值
- **入参**：
  - `s` (Vector)：待削峰信号，必须是向量
  - `cpg_fil` (Vector)：跟信号频谱相关的 CPG 滤波器，`fs` 是原始信号的 `n_up` 倍
  - `gate` (float)：削峰门限（信号幅度门限）
  - `n_up` (int)：削峰上采样倍数，支持 0/2/4 倍，默认 2
- **输出**：
  - `s_cfr` (Vector)：削峰后输出的信号
  - `evm` (float)：`s` 与 `s_cfr` 的 EVM 恶化值 (%)
- **主要流程**：
  1. 校验 `n_up` 是否属于 0/2/4，不满足则抛出 `TypeError`；
  2. 设计两级半带插值滤波器：`cfr_hb_coef0` 用于 2 倍插值，`cfr_hb_coef1` 用于 4 倍插值的第二级；
  3. 初始化三级削峰参数：`dect_th = [0,0,0]`、`win_peak = [16,8,3]`、`n_cpg = 12`、`n_series = 3`、`n_win = n_up`（`n_up > 0`，否则取 1）、`cfr_gate = [gate,gate,gate]`，并令 `s_cfr = s.copy()`；
  4. 对第 `i0` 级信号插值：`n_up == 0` 时 `s_up = s_cfr`；否则先 2 倍补零后与 `cfr_hb_coef0` 卷积，若 `n_up == 4` 再 2 倍补零后与 `cfr_hb_coef1` 卷积；
  5. 按 `n_win` 为步长遍历插值信号，用 `argmax` 取窗内第一个最大值，记录模值 `ddc_abs`、相位 `ddc_phai` 与窗内位置 `ddc_posi`；
  6. 以 `ddc_abs - cfr_gate[i0] - dect_th[i0] > 0` 筛选候选峰值，再做相邻三点极大值检测得到 `s_peak`，随后调用 `peak_search(s_peak, win_peak[i0])` 只保留每个峰值窗内的最大峰；
  7. 取超出本级门限的幅度 `abs_peak - cfr_gate[i0]` 与对应相位组成 `pp`，调用 `gen_cpg(pp, ddc_posi, cpg_fil, n_cpg, n_win)` 生成抵消脉冲，并从 `s_cfr` 中减去；
  8. 三级削峰结束后用 `cal_nmse(s_cfr, s)` 计算 EVM 恶化值，返回 `s_cfr, evm`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, cpg_fil, gate, n_up"] --> B{"n_up 取值为 0/2/4?"}
    B -- "否" --> B1["抛出 TypeError"]
    B -- "是" --> C["设计 cfr_hb_coef0 与 cfr_hb_coef1 半带滤波器"]
    C --> D["初始化 3 级削峰参数：dect_th / win_peak / n_cpg / n_win / cfr_gate"]
    D --> E["i0 = 0，s_cfr = s.copy()"]
    E --> F{"i0 小于 3?"}
    F -- "否" --> G["evm = cal_nmse(s_cfr, s)"]
    G --> H["返回 s_cfr, evm"]
    F -- "是" --> I{"n_up == 0?"}
    I -- "是" --> J["s_up = s_cfr"]
    I -- "否" --> K["2 倍补零后与 cfr_hb_coef0 卷积"]
    K --> L{"n_up == 4?"}
    L -- "是" --> M["再 2 倍补零后与 cfr_hb_coef1 卷积"]
    L -- "否" --> N["得到 s_up"]
    M --> N
    J --> O["按 n_win 窗口抽取模值 / 相位 / 窗内位置"]
    N --> O
    O --> P["以 ddc_abs - cfr_gate[i0] - dect_th[i0] 筛选候选峰"]
    P --> Q["相邻三点极大值检测得到 s_peak"]
    Q --> R["peak_search(s_peak, win_peak[i0])"]
    R --> S["取超出本级门限的幅度与对应相位组成 pp"]
    S --> T["gen_cpg(pp, ddc_posi, cpg_fil, n_cpg, n_win)"]
    T --> U["s_cfr = s_cfr - cpg，i0 = i0 + 1"]
    U --> F
```

- **说明**：峰值搜索门限、peak window、CPG 个数、削峰级联、峰值窗、半带插值滤波器等均在该函数内设置
- **作者**：戴征坚

### dif_duc

- **功能**：完整的数字中频（DUC）：载波插值、NCO 合路、定标、CFR 削峰及 CFR 后插值
- **入参**：
  - `s` (ndarray)：基带信号矩阵（二维：载波数 × 信号长度，每行一个载波）
  - `dif` (dict)：DUC 参数字典（`fs`、`bw`、`NCO`、`pwr`、`up0`、`up1`、`up3`、`cfr_gate`、`pwr_dfe` 等），缺省键取 `_DIF_DEFAULTS`
  - `plot` (str | None)：绘图名称，None 表示不画图
- **输出**：
  - `s_dpd` (ndarray)：CFR 后再插值 `up3` 倍的输出信号
  - `s_cfr` (ndarray)：CFR 削峰后的信号
  - `s_cfr_in` (ndarray)：CFR 输入信号（NCO 合路后插值 `up1` 倍）
- **主要流程**：
  1. 用 `_DIF_DEFAULTS` 合并输入字典（输入键覆盖默认值），取出 `fs`、`up0`、`up1`、`up3`、`bw`、`NCO`、`pwr`，其中 `up0/up1/up3` 转为 `int`；
  2. 用 `np.atleast_2d(s)` 把单载波信号扩展成矩阵，校验 `s` 的行数等于载波数，不满足则抛出 `ValueError`；
  3. `s0` 初始化为 `up0 × N` 点复数零向量；逐载波执行 `resamp(s[i], up0)`、乘 `10^(pwr[i]/20)`，再用 `nco(tmp, fs·up0, nco[i])` 搬到对应频点并累加到 `s0`；
  4. 调用 `sig_calibration(s0, nbit_dfe, pwr_dfe)`，按位宽与 dBFS 功率对合路信号定标取整；
  5. 调用 `resamp(s0, up1)` 再插值 `up1` 倍，得到 CFR 输入 `s_cfr_in`；
  6. 以 `fs·up0·up1` 为采样率调用 `gen_cpf_fil` 生成 CFR 原型滤波器，并用 `s_cfr_in` 的 RMS 与 `cfr_gate - pwr_dfe` 换算幅度门限 `gate`；
  7. 调用 `cfr(s_cfr_in, cpg_fil, gate)` 得到 `s_cfr`（未显式传入 `n_up`，使用默认值 2），再调用 `resamp(s_cfr, up3)` 插值 `up3` 倍得到 `s_dpd`；
  8. `plot` 非空时绘制 NCO 合路、CFR 输入、CFR 输出、DUC 输出的频谱，CFR 输出与削峰误差的对比频谱，以及 CPG 滤波器特性；最后返回 `s_dpd, s_cfr, s_cfr_in`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, dif, plot"] --> B["dif = _DIF_DEFAULTS 与 dif 合并"]
    B --> C["取出 fs / up0 / up1 / up3 / bw / NCO / pwr"]
    C --> D["s = atleast_2d(s)"]
    D --> E{"s 行数等于载波数?"}
    E -- "否" --> E1["抛出 ValueError"]
    E -- "是" --> F["s0 = up0·N 点复数零向量"]
    F --> G{"i 小于载波数?"}
    G -- "是" --> H["resamp(s[i], up0) 并乘 10^(pwr[i]/20)"]
    H --> I["nco 搬到 nco[i] 后累加到 s0"]
    I --> G
    G -- "否" --> J["sig_calibration 按 nbit_dfe / pwr_dfe 定标取整"]
    J --> K["resamp(s0, up1) 得到 s_cfr_in"]
    K --> L["gen_cpf_fil(fs·up0·up1, bw, nco, pwr)"]
    L --> M["由 cfr_gate 与 pwr_dfe 计算幅度门限 gate"]
    M --> N["cfr 削峰得到 s_cfr"]
    N --> O["resamp(s_cfr, up3) 得到 s_dpd"]
    O --> P{"plot 非空?"}
    P -- "是" --> Q["画各节点频谱、削峰误差与 CPG 滤波器特性"]
    P -- "否" --> R["不画图"]
    Q --> S["返回 s_dpd, s_cfr, s_cfr_in"]
    R --> S
```

- **说明**：`cfr` 调用未显式传入 `n_up`，实际使用默认 2 倍插值；`up0`、`up1`、`up3` 分别对应载波插值、CFR 前插值与 CFR 后插值
- **作者**：戴征坚
