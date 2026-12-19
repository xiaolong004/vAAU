# mimo_dlib.py 子函数说明

源文件：`mimo_dlib.py`

## 文件说明

阵列天线与波束赋形（Beamforming）仿真库：阵列天线配置、阵因子计算（含纵向分离型子阵）、波束方向图绘制（2D/极坐标/3D）、波束赋形矩阵设计与应用、空间功率分布、OTA 空口接收。仿真中忽略极化维度。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| mimo_para_pro | 补齐 UE 接收参数默认值 | mimo: dict | mimo: dict |
| ant_config | 创建阵列天线配置字典 | n_row, n_sub_row, n_col, n_polar, freq, dx_wave, dy_wave | config |
| ant_af | 计算远场空间下的阵因子（Array Factor） | config, theta, phi, s | af |
| ant_bf_w | 根据空间方位设计 UPA 波束赋形矩阵 W（ZF/MRT） | config, theta, phi, zf_flag, snr_pinv | W |
| bf_apply | 根据波束赋形权重将端口信号映射到各天线 | sig_port, W | s_bf |
| ant_beam_pattern | 绘制阵列波束方向图（2D/极坐标/3D） | ant, W, theta_w, phi_w, div, coord | 无（画图） |
| ulc_rx_beam | 绘制无赋形的原始阵列波束图（2D theta-phi 热图 + 3D x/y 方向余弦曲面） | ant, theta_w, phi_w, div | gain, tt, pp |
| ant_sig_pow | 计算空间各方位的实际辐射特性 | ant, s, theta_w, phi_w, div, n_sig, plot | gain, tt, pp |
| ota_ue | OTA 空口接收（空间合成 + 时延/增益/相位损伤） | x, ant, ue_theta, ue_phi, tau, gain, phase | s_ue |

## 子函数详情

### mimo_para_pro

- **功能**：按 mimo 字典补齐 UE 接收参数默认值
- **入参**：
  - `mimo` (dict)：MIMO 参数字典，须含 theta、phi 等键；ue_* 可省略
- **输出**：
  - `mimo` (dict)：补齐 ue_theta、ue_phi、ue_tau、ue_gain、ue_phase、ue_noi 后的字典
- **主要流程**：
  1. `ue_theta` 缺省时取 `theta`，`ue_phi` 缺省时取 `phi`；
  2. 以 `ue_theta` 长度作为 UE 方位数 `n_ue`；
  3. 按 `n_ue` 补齐 `ue_tau`、`ue_gain`、`ue_phase`（全 0）与 `ue_noi`（全 60 dB）；
  4. 原地更新并返回 `mimo`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 mimo 字典"] --> B["ue_theta 缺省时取 theta"]
    B --> C["ue_phi 缺省时取 phi"]
    C --> D["n_ue = len(ue_theta)"]
    D --> E["缺省补齐 ue_tau / ue_gain / ue_phase 为 0"]
    E --> F["缺省补齐 ue_noi 为 60 dB"]
    F --> G["返回补齐后的 mimo"]
```

- **说明**：`ue_theta`/`ue_phi` 缺省时等于 `theta`/`phi`；`ue_tau`/`ue_gain`/`ue_phase` 缺省时按 `ue_theta` 长度补 0；`ue_noi` 缺省时补 60 dB
- **作者**：戴征坚

### ant_config

- **功能**：创建阵列天线配置字典（暂不区分分离型阵元）
- **入参**：
  - `n_row` (int)：阵子行数，默认 4
  - `n_sub_row` (int)：每通道纵向排列阵子数，默认 3
  - `n_col` (int)：阵子列数，默认 8
  - `n_polar` (int)：极化数量，默认 1
  - `freq` (float)：工作频率 (MHz)，默认 3500
  - `dx_wave` (float)：阵子列间距（波长），默认 0.65
  - `dy_wave` (float)：阵子行间距（波长），默认 0.5
- **输出**：
  - `config` (dict)：阵列配置字典（freq、n_polar、n_row、n_sub_row、n_col、dx、dy、k 等）
- **主要流程**：
  1. 由 `freq` 计算波长 `wave = 300/freq`（freq 单位 MHz）；
  2. 将阵元间距由波长换算为米：`dx = wave·dx_wave`、`dy = wave·dy_wave`；
  3. 计算波数 `k = 2π/wave`；
  4. 组装并返回配置字典（同时保留以波长为单位的间距，供波束图标注使用）。
- **流程图**：

```mermaid
flowchart TD
    A["输入阵列规模 / 频率 / 间距"] --> B["wave = 300 / freq"]
    B --> C["dx = wave · dx_wave"]
    C --> D["dy = wave · dy_wave"]
    D --> E["k = 2π / wave"]
    E --> F["组装 config 字典"]
    F --> G["返回 config"]
```

- **作者**：戴征坚

### ant_af

- **功能**：计算远场空间 (theta, phi) 方向的阵因子（忽略极化）
- **入参**：
  - `config` (dict)：阵列配置字典
  - `theta` (float)：俯仰角（弧度）
  - `phi` (float)：方位角（弧度）
  - `s` (ndarray | None)：各阵元输入信号 [N, n_row, n_col]；None 时计算原始阵因子
- **输出**：
  - `af` (float | ndarray)：阵因子（无信号时标量，有信号时为 N 点）
- **主要流程**：
  1. 判断是否输入信号 `s`；
  2. **无信号**：分别计算列方向、子阵内、行方向的 Dirichlet 核，三者相乘得到可分离平面阵的原始阵因子；
  3. **有信号**：把 `s` 展平为 `[N, n_row·n_col]`，与 `_steer` 计算的通道级导向矢量相乘，得到 N 点空间合成信号；
  4. 返回阵因子（标量或 N 点向量）。
- **流程图**：

```mermaid
flowchart TD
    A["输入 config, theta, phi, s"] --> B{"s is None?"}
    B -- "是（原始阵因子）" --> C["列方向 Dirichlet 核"]
    C --> D["子阵内 Dirichlet 核"]
    D --> E["行方向 Dirichlet 核"]
    E --> F["三核相乘"]
    B -- "否（信号合成）" --> G["s 展平为 N × (n_row·n_col)"]
    G --> H["乘导向矢量 _steer"]
    H --> I["得到 N 点合成信号"]
    F --> J["返回 af"]
    I --> J
```

- **说明**：无条件分支采用三个可分离 Dirichlet 核相乘；有信号分支用 `_steer` 完成子阵内相位合成与加权求和
- **作者**：戴征坚

### ant_bf_w

- **功能**：根据空间方位设计 UPA 波束赋形矩阵 W
- **入参**：
  - `config` (dict)：阵列配置字典
  - `theta` (float | ndarray)：目标俯仰角（弧度），标量或向量 (M,)
  - `phi` (float | ndarray)：目标方位角（弧度），标量或与 theta 等长
  - `zf_flag` (bool)：True 迫零 (ZF)；False 共轭导向 (MRT)，默认 True
  - `snr_pinv` (float)：ZF 正则化等效 SNR (dB)，默认 30
- **输出**：
  - `W` (ndarray)：标量输入为 [n_ant, 1]；M 个方位为 [M, n_ant]
- **主要流程**：
  1. `theta`/`phi` 转为一维数组，记录是否为标量输入；校验两者等长；
  2. 由 `_steer` 计算导向矩阵 `A`（M×n_ant）；
  3. 先构造 MRT 权值 `W = conj(A)`，并按行做 L2 归一化；
  4. 若 `zf_flag` 为真：计算 `G = A·Aᴴ`，按 `lambda_max·10^(-snr_pinv/20)` 做对角加载，再取 `W = Aᴴ·(G+αI)⁻¹`，按列 L2 归一化后转置为 M×n_ant；
  5. 多流时打印各目标方位绝对增益与归一化流间干扰矩阵；
  6. 标量输入时 `W` 调整为 n_ant×1，返回 `W`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 config, theta, phi, zf_flag"] --> B["转一维数组并记录标量标记"]
    B --> C{"theta 与 phi 等长?"}
    C -- "否" --> C1["抛出 ValueError"]
    C -- "是" --> D["A = _steer(config, theta, phi)"]
    D --> E["MRT 初值 W = conj(A)，按行 L2 归一化"]
    E --> F{"zf_flag?"}
    F -- "是" --> G["G = A·A^H，按 lambda_max 对角加载"]
    G --> H["W = A^H·(G+αI)^-1，按列 L2 归一化并转置"]
    F -- "否" --> I["保持 MRT 权值"]
    H --> J{"多流?"}
    I --> J
    J -- "是" --> K["打印绝对增益与归一化串扰矩阵"]
    J -- "否" --> L["跳过打印"]
    K --> M{"标量输入?"}
    L --> M
    M -- "是" --> N["W reshape 为 n_ant×1"]
    M -- "否" --> O["保持 M×n_ant"]
    N --> P["返回 W"]
    O --> P
```

- **说明**：每列权值做 L2 归一化；多流时打印流间干扰矩阵
- **详细说明**：见 `ant_bf_w_详细说明.md`（含流程图、导向矢量公式与 ZF/MRT 推导）
- **作者**：戴征坚

### bf_apply

- **功能**：根据波束赋形权重，将端口信号映射到各天线
- **入参**：
  - `sig_port` (ndarray)：端口映射后的符号 [n_port, n_col]
  - `W` (ndarray)：波束赋形权重 [n_ant, n_port]
- **输出**：
  - `s_bf` (ndarray)：赋形后的符号 [n_ant, n_col]
- **主要流程**：
  1. 校验 `W` 为二维矩阵；
  2. 执行矩阵乘法 `s_bf = W @ sig_port`，完成端口信号到各天线的线性映射；
  3. 返回 `s_bf`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 sig_port 与 W"] --> B{"W 是二维?"}
    B -- "否" --> B1["抛出 ValueError"]
    B -- "是" --> C["s_bf = W @ sig_port"]
    C --> D["返回 s_bf"]
```

- **作者**：戴征坚

### ant_beam_pattern

- **功能**：绘制阵列波束方向图（2D/极坐标/3D）
- **入参**：
  - `ant` (dict)：阵列配置字典
  - `W` (ndarray | None)：波束赋形权值；None 时画阵列原始方向图
  - `theta_w` (float)：俯仰角扫描范围（度），默认 60
  - `phi_w` (float)：方位角扫描范围（度），默认 60
  - `div` (float)：角度扫描间隔（度），默认 5
  - `coord` (str)："uv" 方向余弦坐标；"angle" theta/phi 角度坐标（仅 W 非 None 时有效）
- **输出**：
  - 无（画图）
- **主要流程**：
  1. 生成 2D 扫描网格（φ∈±phi_w、θ∈±theta_w）与 3D 扫描网格（φ 全周、θ∈[0, theta_w]）；
  2. **W 为 None（原始方向图）**：
     - 一维线阵：阵因子只与 φ 有关，画 2D 折线、极坐标图与 3D 方向余弦曲面；
     - 二维平面阵：双重循环计算阵因子与 x/y 坐标，画 3D 增益曲面与 3D 极坐标曲面；
  3. **W 非空（赋形方向图）**：
     - 校验 `coord` 取值与 `W` 长度（须等于阵元数）；
     - 双重循环计算各扫描角增益 `abs(w·a)`，归一化后按 `uv` 或 `angle` 生成坐标；
     - 画 3D 增益曲面与 3D 极坐标曲面；
  4. 函数只建图，不返回数据。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ant, W, 扫描范围, coord"] --> B["生成 2D 与 3D 扫描网格"]
    B --> C{"W is None?"}
    C -- "是（原始方向图）" --> D{"一维线阵?"}
    D -- "是" --> E["仅按 phi 计算阵因子"]
    E --> F["画 2D 折线 + 极坐标 + 3D 方向余弦曲面"]
    D -- "否" --> G["双重循环计算平面阵因子与 x/y 坐标"]
    G --> H["画 3D 增益曲面 + 3D 极坐标曲面"]
    C -- "否（赋形方向图）" --> I{"coord 合法?"}
    I -- "否" --> I1["抛出 ValueError"]
    I -- "是" --> J["校验 W 长度 = n_ant"]
    J --> K["双重循环 gain = abs(w·a)"]
    K --> L["归一化并按 uv / angle 生成坐标"]
    L --> M["画 3D 增益曲面 + 3D 极坐标曲面"]
    F --> N["结束（无返回）"]
    H --> N
    M --> N
```

- **说明**：3D 图（方向余弦/角度/极坐标曲面）固定 θ∈[0, theta_w]、φ∈[-180°, 180°]；一维线阵的 2D/极坐标图仍使用 ±phi_w 的 phi 范围
- **作者**：戴征坚

### ulc_rx_beam

- **功能**：绘制无波束赋形的原始阵列波束图（rx 原始波束）
- **入参**：
  - `ant` (dict)：阵列配置字典
  - `theta_w` (float)：俯仰角扫描范围（度），默认 60
  - `phi_w` (float)：方位角扫描范围（度），默认 60
  - `div` (float)：角度扫描间隔（度），默认 0.05
- **输出**：
  - `gain` (ndarray)：归一化方向图 [n_phi, n_theta]
  - `tt` (ndarray)：theta 扫描角度（弧度）
  - `pp` (ndarray)：phi 扫描角度（弧度）
- **主要流程**：
  1. 生成 2D 扫描角 `pp`、`tt`；
  2. 定义 Dirichlet 核函数（`u→0` 时取极限 N）与三方向可分离的 `af_grid`；
  3. 在 2D 网格上计算阵因子，归一化并转 dB，画 θ-φ 热图；
  4. 在 3D 网格（φ 全周、θ∈[0, theta_w]）上重新计算，归一化并转 dB，画 3D 方向余弦曲面；
  5. 返回 2D 网格的 `gain`、`tt`、`pp`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ant, theta_w, phi_w, div"] --> B["生成 2D 扫描角 pp / tt"]
    B --> C["定义 Dirichlet 核与 af_grid"]
    C --> D["2D 网格计算阵因子"]
    D --> E["归一化并转 dB"]
    E --> F["画 theta-phi 热图"]
    F --> G["生成 3D 网格（phi 全周，theta 上半球）"]
    G --> H["重新计算阵因子并归一化"]
    H --> I["画 3D 方向余弦曲面"]
    I --> J["返回 gain, tt, pp"]
```

- **说明**：直接按 Dirichlet 核 `AF(u)=sin(N·u/2)/sin(u/2)` 计算（`u→0` 时取极限 `N`），平面阵为列/子阵/行三个可分离核的乘积；存在赋形权值时该闭式不成立，需加权求和。2D 图为 θ∈[-theta_w, theta_w]、φ∈[-phi_w, phi_w]；3D 方向余弦图固定 θ∈[0, theta_w]、φ∈[-180°, 180°]
- **作者**：戴征坚

### ant_sig_pow

- **功能**：给定各阵元输入信号，计算过阵列后空间各方位的实际辐射特性
- **入参**：
  - `ant` (dict)：阵列配置字典
  - `s` (ndarray)：各阵元输入信号 [n_ant, N]
  - `theta_w` (float)：俯仰角扫描范围（度），默认 60
  - `phi_w` (float)：方位角扫描范围（度），默认 60
  - `div` (float)：角度扫描间隔（度），默认 5
  - `n_sig` (int)：参与计算的前 n_sig 个采样点，默认 1024
  - `plot` (str | None)：绘图名称，None 不画图
- **输出**：
  - `gain` (ndarray)：空间功率分布 [n_phi, n_theta]
  - `tt` (ndarray)：theta 扫描角度（弧度）
  - `pp` (ndarray)：phi 扫描角度（弧度）
- **主要流程**：
  1. 校验 `s` 为二维且第一维等于阵元数；
  2. 按 `n_sig` 截取前若干采样点，并还原为 `[N, n_row, n_col]`；
  3. 生成 θ、φ 扫描角；
  4. 双重循环：每个方位调用 `ant_af` 得到该方位的 N 点合成信号，取平均功率存入 `gain[i, j]`；
  5. `plot` 非空时画 3D 空间功率曲面；
  6. 返回 `gain`、`tt`、`pp`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ant, s, 扫描参数"] --> B{"s 二维且第一维 = n_ant?"}
    B -- "否" --> B1["抛出 ValueError"]
    B -- "是" --> C["截取前 n_sig 点并 reshape 为 N×n_row×n_col"]
    C --> D["生成 theta / phi 扫描角"]
    D --> E["双重循环：ant_af 求各方位合成信号"]
    E --> F["gain = mean(abs(af)^2)"]
    F --> G{"plot 非空?"}
    G -- "是" --> H["画 3D 空间功率曲面"]
    G -- "否" --> I["不画图"]
    H --> J["返回 gain, tt, pp"]
    I --> J
```

- **作者**：戴征坚

### ota_ue

- **功能**：OTA 空口接收：多方位空间合成并施加时延/增益/相位损伤
- **入参**：
  - `x` (ndarray)：各天线信号 [N_ant, N]
  - `ant` (dict)：阵列配置字典
  - `ue_theta` (float | ndarray)：接收俯仰角（度），向量 (M,)
  - `ue_phi` (float | ndarray)：接收方位角（度），与 ue_theta 等长
  - `tau` (float | ndarray)：各方位时延（采样点），仅支持非负
  - `gain` (float | ndarray)：各方位增益 (dB)
  - `phase` (float | ndarray)：各方位相位旋转（度）
- **输出**：
  - `s_ue` (ndarray)：各路接收信号 [M, N]
- **主要流程**：
  1. 校验 `x` 为二维且第一维等于阵元数；
  2. `ue_theta`/`ue_phi` 由度转弧度并校验等长，得到接收方位数 M；
  3. 将 `tau`、`gain`、`phase` 向量化为长度 M，校验 `tau` 非负；
  4. 把 `x` 还原为 `[N, n_row, n_col]`；
  5. 对每个方位循环：`ant_af` 完成空间合成 → 按 `tau` 前补零实现时延 → 施加增益与相位旋转 → 存入 `s_ue[k]`；
  6. 返回 `s_ue`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 x, ant, ue_theta, ue_phi 及损伤参数"] --> B{"x 二维且第一维 = n_ant?"}
    B -- "否" --> B1["抛出 ValueError"]
    B -- "是" --> C["ue_theta / ue_phi 度转弧度并校验等长"]
    C --> D["tau / gain / phase 向量化，校验 tau 非负"]
    D --> E["x reshape 为 N×n_row×n_col"]
    E --> F["逐方位循环 k = 0..M-1"]
    F --> G["ant_af 空间合成"]
    G --> H["按 tau 前补零实现时延"]
    H --> I["施加增益与相位旋转"]
    I --> J{"还有方位?"}
    J -- "是" --> F
    J -- "否" --> K["返回 s_ue"]
```

- **说明**：时延通过前补零实现，输出长度保持不变
- **作者**：戴征坚

## 内部辅助函数

### _diric

- **功能**：均匀线阵 Dirichlet 核 `sin(n·x/2)/sin(x/2)`（零点取 n）
- **主要流程**：
  1. 计算分母 `sin(x/2)` 与分子 `sin(n·x/2)`；
  2. 分母接近 0 的位置用 `n` 替代，避免 0/0；
  3. 标量输入返回标量，数组输入返回同形数组。
- **作者**：戴征坚

### _steer

- **功能**：计算 UPA 在 (theta, phi) 方向的通道级导向矢量（子阵内相位已合成）
- **主要流程**：
  1. 将 theta、phi 广播为 `(M, 1, 1, 1)`；
  2. 生成行、列、子阵索引网格，计算相对阵列中心的相位差 `dd`；
  3. 沿子阵维求复指数和，完成子阵内相位合成；
  4. 展平为 `(M, n_row·n_col)`；标量输入返回一维 `(n_ant,)`。
- **作者**：戴征坚

### _vec_param

- **功能**：校验参数为长度 m 的一维向量
- **主要流程**：
  1. 将输入转为浮点数组；
  2. 校验形状是否为 `(m,)`，不满足则抛出 `ValueError`；
  3. 返回校验后的向量。
- **作者**：戴征坚
