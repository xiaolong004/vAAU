# math_dlib.py 子函数说明

源文件：`math_dlib.py`

> 说明：本报告依据当前源码整理，条目与源码保持一致（源码中的子函数均已按规范命名）。

## 文件说明

中射频算法常用基础数学函数库，包含常用数学运算与信号处理算法（滤波器设计、噪声、相关、时延、功率谱、FFT、多项式拟合等），不引用除 Python 内部模块外的其他文件库。模块级定义了类型别名 `Vector = Annotated[ndarray, "一维向量"]`，用于标注一维向量入参和返回值（仅作类型提示，运行时不强制）。本报告包含各子函数的主要流程与流程图。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| eqr_fir | 等波纹低通滤波器设计（等效 MATLAB firpm） | fs, fpass, fstop, ap, astop, plot | hfilt |
| show_fir | 显示 FIR 滤波器频响特性 | filt, fs, nfft, plot | freq, H |
| rand_h | 用多项式产生随机实数曲线（模拟随机幅频/群时延特性） | order, bw, dlt, plot | curv |
| gen_rand_fir | 生成随机 FIR 滤波器系数（可控幅频与群时延波动） | horder, bw, g_dlt, gd_dlt, porder, plot | h |
| gen_h | 根据已知幅频响应生成 FIR 滤波器系数（频域 LS / 频率采样法） | h_freq, order, bw, snr, method, plot | coef |
| cal_nmse | 归一化均方误差 NMSE 与 EVM 计算 | x, y, prt | nmse, evm |
| awgn | 添加高斯白噪声（仅支持复数） | s, snr | sn |
| cal_rho | 计算信号相关系数 rho | x, y, mode, prt | rho |
| ccdf | 画信号的 CCDF 曲线图 | s, plot | max_par, x, y |
| add_win | 对信号首尾加 blackman 窗 | s, n | s_win |
| eq | EQ 均衡滤波器系数求取 | z, x, order, noi | coef |
| nco | 信号移频 | s, fs, f_nco | s_nco |
| resamp | 信号重采样（抛掉滤波器拖尾影响的点） | s, up, down, h_fil | s_out |
| gen_sig | 生成一定带宽的宽带复信号（能量归一） | fs, bw, siglen | s |
| psd | 功率谱密度计算 | s, fs, nperseg, plot, legend | freq, psd |
| sig_sta | 计算信号的统计特征（功率/最大幅度/峰均比） | s, prt | pwr_db, s_max, par |
| hilb | 信号希尔伯特分离成上下两个边带 | s | L, H |
| iq_comp | IQ 不平衡盲校准（不跨零频信号） | x | y |
| zc_gen | 生成采样率 fs、带宽 bw、长度 n 的时域 ZC 序列（频域/时域法） | fs, bw, n, u, domain, plot | zc |
| align_dly | x、y 的时延求取（y 滞后 x）与对齐 | x, y, search_len, rho_len, intp, mode, plot | dly, x_dly, y_dly |

## 子函数详情

### eqr_fir

- **功能**：等波纹低通滤波器设计，功能等效于 MATLAB 的 firpm
- **入参**：
  - `fs` (float)：采样率
  - `fpass` (float)：通带截止频率
  - `fstop` (float)：阻带截止频率
  - `ap` (float)：通带波纹度 dB（0.001~0.1），默认 0.01
  - `astop` (float)：阻带衰减 dB，默认 81
  - `plot` (str | None)：绘图名称
- **输出**：
  - `hfilt` (Vector)：FIR 滤波器系数
- **主要流程**：
  1. 校验过渡带宽度：若 `(fstop - fpass) / fs < 0.0005`，抛出 `TypeError`；
  2. 由 `ap` 计算通带波纹容限 `delta1`，再由 `astop` 计算阻带容限 `delta2`；
  3. 按经验公式估算阶数 `M`；若 `M` 为偶数，则把 `astop` 加 0.1 dB、重算 `delta2` 后重新估算，直到 `M` 为奇数；
  4. 以 `[0, fpass, fstop, 0.5·fs]` 为频带、`[1, 0]` 为期望幅度、`[delta2, delta1]` 为权重，调用 `signal.remez` 得到 `hfilt`；
  5. `plot` 非空时计算 `freqz` 频响并做 `fftshift` 与负频搬移，绘制滤波器系数和幅频响应两幅子图；
  6. 返回 `hfilt`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 fs, fpass, fstop, ap, astop, plot"] --> B{"过渡带比例小于 0.0005?"}
    B -- "是" --> B1["抛出 TypeError"]
    B -- "否" --> C["计算 delta1 与 delta2"]
    C --> D["按经验公式估算阶数 M"]
    D --> E{"M 为奇数?"}
    E -- "否" --> F["astop 加 0.1 并重算 delta2"]
    F --> D
    E -- "是" --> G["signal.remez 设计 hfilt"]
    G --> H{"plot 非空?"}
    H -- "是" --> I["计算频响并绘制系数与幅频曲线"]
    H -- "否" --> J["跳过绘图"]
    I --> K["返回 hfilt"]
    J --> K
```

- **作者**：杨亮东，戴征坚

### show_fir

- **功能**：显示 FIR 滤波器频响特性
- **入参**：
  - `filt` (Vector)：FIR 滤波器系数
  - `fs` (float)：采样率 MHz，默认 1
  - `nfft` (int)：FFT 点数，默认 2048
  - `plot` (str | None)：绘图名称，None 表示不画图
- **输出**：
  - `freq` (Vector)：频率轴（乘以 `fs/2` 后的频率值）
  - `H` (Vector)：复频率响应
- **主要流程**：
  1. 用 `signal.freqz(filt, worN=nfft, whole=True, fs=2)` 求全周频响，得到归一化频率 `freq` 与复频响 `H`；
  2. 对 `freq`、`H` 做 `fftshift`，并把前半段频率减 2，拼成连续的 -1~1 归一化频率轴；
  3. 频率轴乘以 `fs/2` 换算为实际频率；
  4. `plot` 非空时画两幅子图：上图为幅频（dB），下图为相位（rad）；
  5. 返回 `freq`、`H`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filt, fs, nfft, plot"] --> B["signal.freqz 求全周频响"]
    B --> C["fftshift 频率与频响，前半段频率减 2"]
    C --> D["频率轴乘以 fs/2"]
    D --> E{"plot 非空?"}
    E -- "是" --> F["画幅频与相位两幅子图"]
    E -- "否" --> G["跳过绘图"]
    F --> H["返回 freq, H"]
    G --> H
```

- **作者**：杨亮东，戴征坚

### rand_h

- **功能**：用多项式产生一定范围内的随机实数曲线，用于模拟随机幅频响应或群时延特性（整条曲线为同一多项式，带外自然延伸；首尾相接、带内零均值并定标）
- **入参**：
  - `order` (int)：多项式拟合的阶数，最小按 2 处理
  - `bw` (float)：所关心的带宽（全带宽为 1，只关心中间部分）
  - `dlt` (float)：关心带宽内曲线的最大最小值差异，默认 1
  - `plot` (str | None)：绘图名称，None 表示不画图（调试图：曲线 + 带内区域高亮）
- **输出**：
  - `curv` (Vector)：随机曲线，长度由 bw 反推（带内固定 512 点且居中）
- **主要流程**：
  1. 阶数下限约束：`order = max(2, int(order))`；
  2. 由 `bw` 反推曲线总点数 `n_freq = round(N_BAND / bw)`；若带外点数无法左右均分则加 1，并算出单侧点数 `n_n`；
  3. 生成 `2·order` 个随机点，按最大绝对值归一后乘 `dlt`，拟合出 `order` 阶多项式系数；
  4. 在 `[1, len(y)-1]` 上等间隔取 `n_freq` 点求多项式值，得到整条连续曲线；
  5. 减去线性斜坡使首尾取值相等，再减去带内 `N_BAND` 点的均值实现带内零均值；
  6. 计算带内最大值与最小值之差 `span`，`span > 0` 时按 `dlt/span` 缩放，使带内极差等于 `dlt`；
  7. `plot` 非空时画曲线，并用 `axvspan` 高亮关心带宽；
  8. 返回 `curv`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 order, bw, dlt, plot"] --> B["order = max(2, int(order))"]
    B --> C["n_freq = round(N_BAND / bw)"]
    C --> D{"n_freq 与 N_BAND 之差为奇数?"}
    D -- "是" --> E["n_freq 加 1"]
    D -- "否" --> F["n_n = (n_freq - N_BAND) // 2"]
    E --> F
    F --> G["生成随机点并拟合 order 阶多项式"]
    G --> H["在频点上求值得到连续曲线"]
    H --> I["减线性斜坡使首尾相等"]
    I --> J["减带内均值实现零均值"]
    J --> K{"span 大于 0?"}
    K -- "是" --> L["按 dlt/span 缩放"]
    K -- "否" --> M{"plot 非空?"}
    L --> M
    M -- "是" --> N["画曲线并高亮关心带宽"]
    M -- "否" --> O["返回 curv"]
    N --> O
```

- **作者**：戴征坚

### gen_rand_fir

- **功能**：生成随机 FIR 滤波器系数，可控制幅频响应和群时延波动
- **入参**：
  - `horder` (int)：时域滤波器的阶数，默认 15
  - `bw` (float)：关心的带宽（全带宽为 1），默认 0.8
  - `g_dlt` (float)：幅频响应波动范围 (dB)，默认 3
  - `gd_dlt` (float)：群时延波动范围 (sample)，默认 0
  - `porder` (int)：多项式拟合阶数（等效频响的拐点数），默认 5
  - `plot` (str | None)：绘图名称，None 表示不画图（原始随机曲线与滤波器幅频/群时延的对比图，并标注关心带宽 bw 区域）
- **输出**：
  - `h` (Vector)：FIR 滤波器系数
- **主要流程**：
  1. 固定加噪量 `cal_snr = 30 dB`，分别调用 `rand_h` 生成随机增益曲线 `g` 与群时延曲线 `gd`；
  2. 按 `g` 的长度确定频点数 `nfft`，构造 -π~π 的归一化频点 `ff`；
  3. 对 `gd` 做累积梯形积分并取负，得到相频响应 `p`，与 `10^(g/20)` 合成随机复频响 `h_freq`；
  4. 取中间 `N_BAND` 个有效频点 `vf` 与 `vh`，逐列构造中心化时基的复指数矩阵 `r`（共 `horder` 列）；
  5. 计算 `rr = rᴴr`、`rz = rᴴvh`，按 `rr` 对角最大值和 `cal_snr` 计算 `noi_val`，对 `rr` 对角加载、对 `rz` 中心元素加噪；
  6. 用 `pinv(rr)·rz` 做频域最小二乘，得到时域 FIR 系数 `h`；
  7. `plot` 非空时由 `h` 计算幅频与群时延，与原始随机曲线对比并标注关心带宽；
  8. 返回 `h`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 horder, bw, g_dlt, gd_dlt, porder, plot"] --> B["cal_snr = 30，rand_h 生成 g 与 gd"]
    B --> C["由 len(g) 生成 -π~π 频点 ff"]
    C --> D["gd 累积梯形积分取负得相频 p"]
    D --> E["h_freq = 10^(g/20)·exp(jp)"]
    E --> F["截取中间 N_BAND 点 vf, vh"]
    F --> G["逐列构造中心化时基矩阵 r"]
    G --> H["rr = rᴴr，rz = rᴴvh"]
    H --> I["按 cal_snr 计算 noi_val，对角加载并给 rz 加噪"]
    I --> J["h = pinv(rr)·rz"]
    J --> K{"plot 非空?"}
    K -- "是" --> L["计算并绘制幅频与群时延对比"]
    K -- "否" --> M["跳过绘图"]
    L --> N["返回 h"]
    M --> N
```

- **作者**：戴征坚

### gen_h

- **功能**：根据已知幅频响应生成 FIR 滤波器系数
- **入参**：
  - `h_freq` (Vector)：幅频响应，按照 [-pi, pi] 的频率排列，为 2 的幂次方点，通常为链路的反特性
  - `order` (int)：拟合滤波器的阶数，必须为奇数
  - `bw` (float)：所关心的频率比例（全带宽为 1），默认 0.8
  - `snr` (float)：求取系数的加噪大小 (dB)，默认 30
  - `method` (int)：计算方法，0 频域 LS 法；1 频域采样法，默认 0
  - `plot` (str | None)：绘图名称，None 表示不画图（幅度拟合与群时延拟合对比图，并标注关心带宽 bw 区域）
- **输出**：
  - `coef` (Vector)：计算得到的均衡滤波器系数
- **主要流程**：
  1. 由 `len(h_freq)` 得到频点数 `nf`，构造 -π~π 的频点 `f`；
  2. `method == 0` 时走频域 LS：按 `bw` 截取中间有效频段 `vf`、`vh`，逐列构造中心化时基复指数矩阵 `r`；
  3. 计算 `rr = rᴴr`、`rz = rᴴvh`，按 `snr` 计算 `noi_val`，对 `rr` 对角加载并对 `rz` 中心元素加噪，`pinv(rr)·rz` 得到 `coef`；
  4. `method == 1` 时走频域采样法：`fftshift → ifft → ifftshift` 把频响变到时域，再从中心截取 `2·(order//2)+1` 点作为 `coef`；
  5. `method` 为其它值时抛出 `TypeError`；
  6. `plot` 非空时调用 `show_fir` 求拟合频响，分别画原始/拟合的幅度与群时延对比图，并标注关心带宽；
  7. 返回 `coef`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 h_freq, order, bw, snr, method, plot"] --> B["nf = len(h_freq)，构造 -π~π 频点 f"]
    B --> C{"method 取值?"}
    C -- "0" --> D["按 bw 截取有效频段 vf, vh"]
    D --> E["逐列构造中心化时基矩阵 r"]
    E --> F["rr = rᴴr，rz = rᴴvh"]
    F --> G["按 snr 对角加载并给 rz 中心元素加噪"]
    G --> H["coef = pinv(rr)·rz"]
    C -- "1" --> I["fftshift → ifft → ifftshift 转时域"]
    I --> J["从中心截取 2·(order//2)+1 点作为 coef"]
    C -- "其它" --> K["抛出 TypeError，结束"]
    H --> L{"plot 非空?"}
    J --> L
    L -- "是" --> M["show_fir 求拟合频响，画幅度与群时延对比"]
    L -- "否" --> N["跳过绘图"]
    M --> O["返回 coef"]
    N --> O
```

- **作者**：戴征坚

### cal_nmse

- **功能**：归一化均方误差 NMSE 与误差矢量幅度 EVM 计算
- **入参**：
  - `x` (Vector)：信号向量
  - `y` (Vector)：参考信号向量
  - `prt` (str | None)：print 标记
- **输出**：
  - `nmse` (float)：归一化均方误差 NMSE (dB)
  - `evm` (float)：误差矢量幅度 EVM (%)
- **主要流程**：
  1. 计算误差能量与参考信号能量之比 `mse_ratio = Σ|x-y|² / Σ|y|²`；
  2. 转 dB 得 `nmse = 10·log10(mse_ratio)`；
  3. 开方并乘 100 得 `evm` (%)；
  4. `prt` 非空时打印 NMSE 与 EVM；
  5. 返回 `nmse`、`evm`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 x, y, prt"] --> B["计算误差能量与参考能量之比 mse_ratio"]
    B --> C["nmse = 10·log10(mse_ratio)"]
    C --> D["evm = sqrt(mse_ratio)·100"]
    D --> E{"prt 非空?"}
    E -- "是" --> F["打印 NMSE 与 EVM"]
    E -- "否" --> G["跳过打印"]
    F --> H["返回 nmse, evm"]
    G --> H
```

- **作者**：戴征坚

### awgn

- **功能**：给复数信号添加高斯白噪声
- **入参**：
  - `s` (Vector)：待加入噪声的信号向量
  - `snr` (float)：加噪后的信噪比 (dB)
- **输出**：
  - `sn` (Vector)：加噪后的信号向量
- **主要流程**：
  1. 生成长度与 `s` 相同的复高斯噪声 `noi`（实部、虚部各一路）；
  2. 分别计算信号功率 `s_pow` 与噪声功率 `noi_pow`；
  3. 按 `10^(-snr/20)·sqrt(s_pow/noi_pow)` 缩放噪声，并与 `s` 相加；
  4. 返回 `sn`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, snr"] --> B["生成同长度复高斯噪声 noi"]
    B --> C["计算 s_pow 与 noi_pow"]
    C --> D["按 SNR 缩放噪声并叠加到 s"]
    D --> E["返回 sn"]
```

- **作者**：戴征坚

### cal_rho

- **功能**：计算信号相关系数 rho
- **入参**：
  - `x` (Vector)：信号向量
  - `y` (Vector)：信号向量
  - `mode` (str)：'complex' 复数直接相关（不去均值）；'abs' 模值相关（去均值），默认 'abs'
  - `prt` (str | None)：print 标记
- **输出**：
  - `rho` (float)：相关因子
- **主要流程**：
  1. 按 `mode` 选择相关数据：`"abs"` 时取模值并去均值；`"complex"` 时直接使用原复信号（不去均值）；
  2. `mode` 不是这两个值时抛出 `TypeError`；
  3. 计算两路数据均方根功率之积的平方根作为分母 `xy_std`；
  4. `"abs"` 时取 `mean(data_x·data_y)/xy_std`；`"complex"` 时取 `abs(mean(data_x·conj(data_y))/xy_std)`；
  5. `prt` 非空时按模式打印模值或复相关系数；
  6. 返回 `rho`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 x, y, mode, prt"] --> B{"mode 是 abs?"}
    B -- "是" --> C["取模值并去均值"]
    B -- "否" --> D{"mode 是 complex?"}
    D -- "是" --> E["直接使用原复信号，不去均值"]
    D -- "否" --> F["抛出 TypeError，结束"]
    C --> G["计算分母 xy_std"]
    E --> G
    G --> H{"mode 是 abs?"}
    H -- "是" --> I["rho = mean(data_x·data_y)/xy_std"]
    H -- "否" --> J["rho = abs(mean(data_x·conj(data_y))/xy_std)"]
    I --> K{"prt 非空?"}
    J --> K
    K -- "是" --> L["打印相关系数"]
    K -- "否" --> M["跳过打印"]
    L --> N["返回 rho"]
    M --> N
```

- **作者**：戴征坚，杨亮东

### ccdf

- **功能**：画信号的 CCDF 曲线图
- **入参**：
  - `s` (Vector)：输入信号向量
  - `plot` (str | None)：绘图名称，None 表示不画图
- **输出**：
  - `max_par` (float)：最大峰值和均值比 (dB)
  - `x` (Vector)：CCDF 曲线的 PAR 坐标
  - `y` (Vector)：CCDF 曲线的概率坐标
- **主要流程**：
  1. 固定概率分辨率 `ref_x = 512`，把输入 `s` 展平为一维，点数记为 `n`；
  2. 取模值并加 `1e-10` 防止对数零，计算平均功率；
  3. 逐点计算峰均比 `par` (dB)，取最大值 `max_par`；
  4. 把 `par` 按 `ref_x/max_par` 量化取整，得到每点落入的区间号 `par_grid`；
  5. 遍历全部点：区间号大于 0 时把 `1/n` 累加到概率数组的前 `temp_p` 点；
  6. 由 `arange(ref_x)·max_par/ref_x` 生成 PAR 坐标 `x`；
  7. `plot` 非空时画半对数 CCDF 曲线；
  8. 返回 `max_par`、`x`、`y`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, plot"] --> B["ref_x = 512，s 展平为一维"]
    B --> C["p = abs(s) + 1e-10，计算平均功率"]
    C --> D["逐点计算 par 并取 max_par"]
    D --> E["par_grid = round(par·ref_x/max_par)"]
    E --> F["y 置零，i = 0"]
    F --> G{"i 小于 n?"}
    G -- "是" --> H["temp_p = int(par_grid 第 i 个元素)"]
    H --> I{"temp_p 大于 0?"}
    I -- "是" --> J["y 的前 temp_p 点累加 1/n"]
    I -- "否" --> K["i = i + 1"]
    J --> K
    K --> G
    G -- "否" --> L["x = arange(ref_x)·max_par/ref_x"]
    L --> M{"plot 非空?"}
    M -- "是" --> N["画半对数 CCDF 曲线"]
    M -- "否" --> O["跳过绘图"]
    N --> P["返回 max_par, x, y"]
    O --> P
```

- **作者**：戴征坚

### add_win

- **功能**：对信号首尾加 blackman 窗
- **入参**：
  - `s` (Vector)：输入信号向量
  - `n` (int)：窗长
- **输出**：
  - `s_win` (Vector)：首尾加窗后数据
- **主要流程**：
  1. 复制输入 `s` 为 `s_win`，避免修改原信号；
  2. 取半窗长 `n2 = n // 2`，生成长度 `n` 的 Blackman 窗系数；
  3. 前 `n2` 点乘窗的前半段，末尾 `n2` 点乘窗的后半段；
  4. 返回加窗后的 `s_win`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, n"] --> B["s_win = s.copy()"]
    B --> C["n2 = n // 2，生成 blackman(n)"]
    C --> D["前 n2 点乘窗前半段"]
    D --> E["末尾 n2 点乘窗后半段"]
    E --> F["返回 s_win"]
```

- **作者**：戴征坚

### eq

- **功能**：EQ 均衡滤波器系数求取，仅支持非因果对齐的奇数个复系数均衡
- **入参**：
  - `z` (Vector)：目标向量
  - `x` (Vector)：待均衡向量（指向 z）
  - `order` (int)：均衡滤波器阶数，必须为奇数
  - `noi` (float)：求取系数的加噪大小，默认 -30dB
- **输出**：
  - `coef` (Vector)：拟合的滤波器系数
- **主要流程**：
  1. 把 `order` 规整为奇数：`order = order // 2 * 2 + 1`；
  2. 计算有效行数 `n_row = len(z) - order + 1` 与中心偏移 `dly = order // 2`，目标向量取 `z_t = z[dly:-dly]`；
  3. 构造 `n_row × order` 的复矩阵 `r`，第 `i` 列取 `x` 的倒序滑窗 `x[order-1-i : order-1-i+n_row]`，实现非因果对齐；
  4. 计算 `rr = rᴴr`、`rz = rᴴz_t`，按 `noi` 计算 `noi_val`，对 `rr` 对角加载并对 `rz[dly]` 加噪；
  5. 用 `np.linalg.solve(rr, rz)` 解线性方程，得到均衡系数 `coef`；
  6. 返回 `coef`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 z, x, order, noi"] --> B["order 规整为奇数"]
    B --> C["n_row = len(z) - order + 1，dly = order // 2"]
    C --> D["z_t = z 去掉首尾各 dly 点"]
    D --> E["逐列填充倒序滑窗构造 r"]
    E --> F["rr = rᴴr，rz = rᴴz_t"]
    F --> G["按 noi 对角加载并对 rz 中心元素加噪"]
    G --> H["coef = solve(rr, rz)"]
    H --> I["返回 coef"]
```

- **作者**：戴征坚

### nco

- **功能**：信号移频
- **入参**：
  - `s` (Vector)：信号向量
  - `fs` (float)：信号采样率 MHz
  - `f_nco` (float)：移频频率 MHz
- **输出**：
  - `s_nco` (Vector)：移频后信号
- **主要流程**：
  1. 生成长度与 `s` 相同的采样点序号 `arange(len(s))`；
  2. 由 `exp(j·2π·f_nco·n/fs)` 生成移频因子并与 `s` 相乘；
  3. 返回 `s_nco`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, fs, f_nco"] --> B["生成采样点序号 arange(len(s))"]
    B --> C["计算移频因子 exp(j·2π·f_nco·n/fs)"]
    C --> D["与 s 相乘得到 s_nco"]
    D --> E["返回 s_nco"]
```

- **作者**：杨亮东

### resamp

- **功能**：信号重采样（抛掉滤波器拖尾影响的点）
- **入参**：
  - `s` (Vector)：待插值抽取信号向量
  - `up` (int)：插值倍数
  - `down` (int)：抽取倍数
  - `h_fil` (Vector | None)：滤波器系数，None 表示按 up/down 自动生成
- **输出**：
  - `s_out` (Vector)：重采样后的信号
- **主要流程**：
  1. 取 `n = max(up, down)` 作为滤波器设计用的最大倍率；
  2. `h_fil` 为 `None` 时调用 `eqr_fir(1, 0.40/n, 0.50/n, ap=0.01, astop=90)` 自动设计低通滤波器；
  3. 建立长度 `up·len(s)` 的复零序列，每隔 `up` 点填入 `s·up`，完成插值；
  4. 与 `h_fil` 做 `same` 卷积滤波，再每隔 `down` 点抽取，得到 `s_out`；
  5. 返回 `s_out`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, up, down, h_fil"] --> B["n = max(up, down)"]
    B --> C{"h_fil 为 None?"}
    C -- "是" --> D["eqr_fir 自动设计低通滤波器"]
    C -- "否" --> E["建立 up·len(s) 复零序列并每隔 up 点填 s·up"]
    D --> E
    E --> F["与 h_fil 做 same 卷积"]
    F --> G["每隔 down 点抽取得到 s_out"]
    G --> H["返回 s_out"]
```

- **作者**：戴征坚

### gen_sig

- **功能**：生成一定带宽的宽带复信号，信号能量归一
- **入参**：
  - `fs` (float)：采样率
  - `bw` (float)：信号带宽
  - `siglen` (int)：信号长度
- **输出**：
  - `s` (Vector)：生成的宽带信号
- **主要流程**：
  1. 取额外长度 `n = 1000`，生成长度 `siglen + n` 的复高斯随机序列 `s0`；
  2. 用 `eqr_fir(fs, 0.45·bw, 0.55·bw, ap=0.05, astop=80)` 设计低通滤波器；
  3. 对 `s0` 卷积滤波（`same`），从第 500 点起截取 `siglen` 点，抛掉滤波器拖尾；
  4. 按均方根功率归一，使信号能量为 1；
  5. 返回 `s`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 fs, bw, siglen"] --> B["生成长度 siglen + 1000 的复高斯序列 s0"]
    B --> C["eqr_fir 设计低通滤波器"]
    C --> D["卷积滤波后从第 500 点截取 siglen 点"]
    D --> E["按均方根功率归一"]
    E --> F["返回 s"]
```

- **作者**：戴征坚

### psd

- **功能**：功率谱密度
- **入参**：
  - `s` (Vector)：信号向量
  - `fs` (float)：采样率 MHz
  - `nperseg` (int)：分段求功率谱点数，默认 1024
  - `plot` (str | None)：绘图分组名，同一 plot 的多条曲线叠加到同一张图
  - `legend` (str | None)：曲线图例名称
- **输出**：
  - `freq` (Vector)：频率 -fs/2~fs/2
  - `psd` (Vector)：功率谱密度 dB/Hz
- **主要流程**：
  1. 用 `signal.welch` 计算功率谱：Blackman 窗、`nperseg` 分段、`noverlap=None`、双边谱、`detrend=False`；
  2. 对频率轴与功率谱做 `fftshift`，把零频移到中间；
  3. 功率谱转 dB：`10·log10`；
  4. `plot` 非空时按 `plot + " 功率谱密度"` 建图，用 `legend` 作曲线标签，设置坐标轴、网格、图例和频率范围；
  5. 返回 `freq`、`psd`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, fs, nperseg, plot, legend"] --> B["signal.welch 计算双边功率谱"]
    B --> C["fftshift 频率轴与功率谱"]
    C --> D["功率谱转 dB"]
    D --> E{"plot 非空?"}
    E -- "是" --> F["画功率谱曲线并设置坐标与图例"]
    E -- "否" --> G["跳过绘图"]
    F --> H["返回 freq, psd"]
    G --> H
```

- **作者**：戴征坚

### sig_sta

- **功能**：计算信号的统计特征：dB 功率、最大幅度、峰均比
- **入参**：
  - `s` (Vector)：信号向量
  - `prt` (str | None)：print 标记
- **输出**：
  - `pwr_db` (float)：信号平均功率 (dB)
  - `s_max` (float)：信号最大幅度
  - `par` (float)：峰值与平均功率的峰均比 (dB)
- **主要流程**：
  1. 计算平均功率 `pwr = mean(abs(s)^2)` 并转 dB 得 `pwr_db`；
  2. 计算最大幅度 `s_max = max(abs(s))`；
  3. 由峰值功率与平均功率之比计算峰均比 `par` (dB)；
  4. `prt` 非空时打印功率、最大幅度与峰均比；
  5. 返回 `pwr_db`、`s_max`、`par`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, prt"] --> B["计算平均功率并转 dB 得 pwr_db"]
    B --> C["计算最大幅度 s_max"]
    C --> D["计算峰均比 par"]
    D --> E{"prt 非空?"}
    E -- "是" --> F["打印功率、最大幅度与峰均比"]
    E -- "否" --> G["跳过打印"]
    F --> H["返回 pwr_db, s_max, par"]
    G --> H
```

- **作者**：戴征坚

### hilb

- **功能**：信号希尔伯特分离成上下两个边带
- **入参**：
  - `s` (Vector)：信号向量
- **输出**：
  - `L` (Vector)：输出的低边带信号
  - `H` (Vector)：输出的高边带信号
- **主要流程**：
  1. 分离输入 `s` 的实部 `r_s` 与虚部 `i_s`；
  2. 分别对实部、虚部做希尔伯特变换并取虚部，得到 `r_s_hilb`、`i_s_hilb`；
  3. 组合出低边带 `L`：实部 `(r_s + i_s_hilb)/2`、虚部 `(i_s - r_s_hilb)/2`；
  4. 组合出高边带 `H`：实部 `(r_s - i_s_hilb)/2`、虚部 `(i_s + r_s_hilb)/2`；
  5. 两个边带分别调用 `awgn` 加 70 dB 噪声（改善频谱显示）；
  6. 返回 `L`、`H`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s"] --> B["分离实部 r_s 与虚部 i_s"]
    B --> C["对实部与虚部分别做希尔伯特变换并取虚部"]
    C --> D["组合低边带 L"]
    D --> E["组合高边带 H"]
    E --> F["两边带分别加 70 dB 噪声"]
    F --> G["返回 L, H"]
```

- **作者**：戴征坚

### iq_comp

- **功能**：IQ 不平衡盲校准（含去直流），仅适用于不跨零频的信号
- **入参**：
  - `x` (Vector)：信号向量
- **输出**：
  - `y` (Vector)：校准后的信号
- **主要流程**：
  1. 减去复信号均值 `mean(x)`，完成去直流得到 `y0`；
  2. 取 I/Q 分量 `ii`、`qq`，按两者均方根之比计算增益不平衡 `gain`；
  3. 用 `gain` 校正 Q 路，得到 `y1 = ii + j·gain·qq`；
  4. 重新取 I/Q，按 `arcsin(2·mean(ii·qq)/mean(|y1|²))` 估计相位不平衡 `phi`；
  5. 用 `phi` 对 Q 路做正交校正，得到 `y`；
  6. 返回校准后的 `y`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 x"] --> B["减去均值去直流得 y0"]
    B --> C["取 I/Q 计算增益不平衡 gain"]
    C --> D["Q 路增益校正得 y1"]
    D --> E["估计相位不平衡 phi"]
    E --> F["正交校正得 y"]
    F --> G["返回 y"]
```

- **作者**：戴征坚

### zc_gen

- **功能**：生成采样率 fs、带宽 bw、长度 n 的时域 ZC 序列（频域法/时域法）
- **入参**：
  - `fs` (float)：采样率 MHz
  - `bw` (float)：带宽 MHz
  - `n` (int)：时域序列长度（点数）
  - `u` (int)：ZC 根指数，默认 1
  - `domain` (str)：生成方法，'freq' 频域法（默认）/'time' 时域法
  - `plot` (str | None)：绘图名称，None 表示不画图
- **输出**：
  - `zc` (Vector)：时域 ZC 序列（长度 n，能量归一）
- **主要流程**：
  1. 由 `n·bw/fs` 四舍五入得到带宽内点数 `m`，并以其为根序列长度初值 `n_zc`；
  2. `n_zc > 2` 且为合数时逐次减 1，直到取得不超过 `m` 的最大素数；
  3. 生成索引 `kk = arange(n_zc)`；
  4. `domain == "time"` 时，按 `exp(-jπ·u·k(k+1)/n_zc)` 生成时域根序列，再用 `signal.resample` 重采样到 `n` 点；
  5. 其它 `domain`（含 `"freq"`）时，把 `exp(+jπ·u·k(k+1)/n_zc)` 放在长度 `n` 频谱的中心带宽位置，经 `ifftshift` 后 `ifft` 变到时域；
  6. 按均方根功率归一，使输出能量为 1；
  7. `plot` 非空时画时域幅度与频谱两幅子图；
  8. 返回 `zc`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 fs, bw, n, u, domain, plot"] --> B["m = round(n·bw/fs)，n_zc = m"]
    B --> C{"n_zc 大于 2 且为合数?"}
    C -- "是" --> D["n_zc 减 1"]
    D --> C
    C -- "否" --> E["kk = arange(n_zc)"]
    E --> F{"domain 是 time?"}
    F -- "是" --> G["生成时域根序列"]
    G --> H["resample 重采样到 n 点"]
    F -- "否" --> I["根序列置于频谱中心带宽"]
    I --> J["ifftshift 后 ifft 得时域序列"]
    H --> K["按均方根功率归一"]
    J --> K
    K --> L{"plot 非空?"}
    L -- "是" --> M["画时域幅度与频谱"]
    L -- "否" --> N["跳过绘图"]
    M --> O["返回 zc"]
    N --> O
```

- **作者**：戴征坚

### align_dly

- **功能**：计算 x、y 的时延差（y 滞后 x），并返回时延对齐后的信号
- **入参**：
  - `x` (Vector)：待求时延的信号 x
  - `y` (Vector)：待求时延的信号 y（相对 x 滞后）
  - `search_len` (int)：时延搜索长度，默认 1024 点
  - `rho_len` (int)：时延计算的相关点数，默认 8192 点
  - `intp` (int)：精时延插值倍数，默认 8
  - `mode` (str)：相关类型，'complex' 复相关；'abs' 模值相关，默认 'abs'
  - `plot` (str | None)：粗时延相关峰绘图名称，None 表示不画图
- **输出**：
  - `dly` (float)：时延值（粗时延 + 精时延/intp）
  - `x_dly` (Vector)：时延对齐后的信号 x
  - `y_dly` (Vector)：时延对齐后的信号 y
- **主要流程**：
  1. 取 `n = min(len(x), len(y))`，两路信号都截取前 `n` 点；按功率比 `gain` 对 `y` 做增益对齐；
  2. 粗时延扫描：`crho` 长度为 `search_len`，从 `i = 0` 起逐点计算 `cal_rho(x[:m], y[i:i+m], mode)`，其中 `m = min(rho_len, n-i)`；
  3. 相关值大于 0.7 时置 `above = True`；若 `above` 已置位后首次回落到 0.7 以下，则 `used = min(i+25, search_len)` 并停止扫描；
  4. 若第 3 步提前停止，则继续补算 `i+1` 到 `used-1` 的相关值；若扫描自然结束，补算区间为空；
  5. `crho` 截断到 `used`，`argmax` 得粗时延 `cdly`，打印最大相关值；`plot` 非空时绘制相关峰；
  6. 调用 `eqr_fir` 生成插值滤波器；取 `x_tmp = x[3:]`、`y_tmp = y[cdly:]`，对 `y_tmp` 做 `intp` 倍上采样并卷积滤波；
  7. 在 `3·intp·2` 个偏移上计算 `srho`，`sdly = (argmax(srho) - 3·intp)/intp`，并令 `dly = cdly + sdly`；
  8. 取 `shift = max(round(dly), 0)`，令 `x_dly = x[:n-shift]`、`y_dly = y[shift:]/gain`，返回 `dly`、`x_dly`、`y_dly`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 x, y 及搜索参数"] --> B["n = min(len(x), len(y))，两路截取前 n 点"]
    B --> C["按功率比 gain 对 y 增益对齐"]
    C --> D["初始化 crho、above、used、i"]
    D --> E{"i 未达 search_len?"}
    E -- "是" --> F["m = min(rho_len, n-i)"]
    F --> G["crho 第 i 点 = cal_rho(x 前 m 点, y 偏移 i 的 m 点)"]
    G --> H{"crho 大于 0.7?"}
    H -- "是" --> I["above = True"]
    H -- "否" --> J{"above 为 True?"}
    J -- "是" --> K["used = min(i+25, search_len)，停止扫描"]
    J -- "否" --> L["i = i + 1"]
    I --> L
    L --> E
    E -- "否" --> M["必要时补算 i+1 到 used-1 的相关值"]
    K --> M
    M --> N["crho 截断到 used，argmax 得 cdly"]
    N --> O["打印最大相关值"]
    O --> P{"plot 非空?"}
    P -- "是" --> Q["绘制粗时延相关峰"]
    P -- "否" --> R["跳过绘图"]
    Q --> S["eqr_fir 生成插值滤波器"]
    R --> S
    S --> T["x_tmp 取 x 第 3 点起，y_tmp 取 y 第 cdly 点起"]
    T --> U["y 上采样 intp 倍并卷积滤波"]
    U --> V["计算 srho，argmax 得 sdly，dly = cdly + sdly"]
    V --> W["shift = max(round(dly), 0)"]
    W --> X["x_dly 取前 n-shift 点，y_dly 取 shift 后并除 gain"]
    X --> Y["返回 dly, x_dly, y_dly"]
```

- **作者**：戴征坚
