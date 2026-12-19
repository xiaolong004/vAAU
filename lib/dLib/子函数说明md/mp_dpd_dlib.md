# mp_dpd_dlib.py 子函数说明

源文件：`mp_dpd_dlib.py`

## 文件说明

DPD 数据处理与记忆多项式模型处理库：时延/增益/相位对齐、时频域观测、DPD 参数设置、记忆多项式与样条基建模、LS 求解、查找表生成及结果观测。依赖 `math_dlib`（`align_dly`、`resamp`、`eqr_fir`、`psd`、`cal_nmse`）与 `scipy.signal`。本报告包含各子函数的主要流程与流程图。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| set_para | 基础的 DPD 参数设置（缺省键由 _DPD_PARA_DEFAULT 提供） | mulu, fs, itrn, dpd_mod, model | dpd |
| align | 时延、幅度、相位对齐处理（精时延插值 8 倍） | tx0, fb0, fs, plot | tx, fb |
| dpddata_pro | DPD 数据预处理 | tx, fb, dpd | dpddata |
| cal_ampm | 计算 AM-AM 及 AM-PM 失真 | tx, fb | am_in, am_am, am_pm |
| dpd_ls | 用 LS 法计算 DPD 参数 | s, p0, z0, dpd | lut |
| dpd_lut | DPD 过查找表模型 | p, x, lut, dpd | xdpd |
| gen_mp_r | 生成记忆多项式的 R、Z | s, p0, z0, dpd | r, z, max_p |
| gen_sp_basis | 生成一阶样条基函数 | p, dpd | sp_x, sp_y, sp_mat |
| gen_sp_r | 生成样条基的 R、Z | s, p0, z0, dpd | r, z, spy |
| r_fil | 对信号进行 R 矩阵滤波 | r, z, h_fil | rfil, zfil |
| r_pw | 按信号当前模值进行 PW 分段 | p, r, z, dpd | rpw, zpw |
| cal_coef | LS 计算 Rw=Z 的系数 w | r, z, noiloc, noi, prt, logobj | coef |
| get_mp_lut | 计算记忆多项式的 DPD 查找表 | r, z, max_p, dpd | lut, coef |
| get_sp_lut | 计算样条基的 DPD 查找表 | r, z, spy, dpd | lut, coef |
| show_dpd | DPD 结果观测和绘图 | dpddata, lut, dpd | dpddata |
| check_lut | 检查查找表和画图 | lut, plot | 无（打印/画图） |

## 子函数详情

### set_para

- **功能**：基础的 DPD 参数设置
- **入参**：
  - `mulu` (str)：处理数据所在的目录
  - `fs` (float)：数据速率
  - `itrn` (int)：迭代次数，默认 0
  - `dpd_mod` (int)：DPD 模型选择，0 无记忆；1 扩展记忆多项式；2 增强型
  - `model` (str)：DPD 处理方法，"poly" 多项式；"spline" 样条，默认 "spline"
- **输出**：
  - `dpd` (dict)：DPD 参数字典
- **主要流程**：
  1. 校验 `model` 只能为 `"poly"` 或 `"spline"`，否则抛出 `ValueError`；
  2. 以 `_DPD_PARA_DEFAULT` 为底，写入 `itrn`、`model`，生成 `LutFile`，并按 `fs × PolyPhase` 计算 DPD 采样率；
  3. 若 `model == "poly"`，将 `idxQ` 减 1、`lutlen` 加倍，并设置降条件数因子 `u1=6000`、`u2=10000`；
  4. 按 `(lutlen-1)/nPw` 计算 PW 分段步长，生成 `PwTh` 门限；
  5. 按 `dpd_mod` 配置模型：0 为单 PDC 无记忆模型；1 为 11 个 PDC 的扩展记忆多项式；2 在 1 的基础上追加 6 个增强型 PDC；其它取值抛出 `ValueError`；
  6. 计算记忆深度 `deep`、非因果深度 `odly` 与直通项索引 `0idx`；
  7. 打印迭代方向、基类型、多相状态、样条基拉伸、R 滤波、PW 状态及门限/表格参数；
  8. 返回 `dpd`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 mulu, fs, itrn, dpd_mod, model"] --> B{"model 为 poly 或 spline?"}
    B -- "否" --> B1["抛出 ValueError"]
    B -- "是" --> C["合并默认参数并写入 itrn / model"]
    C --> D["生成 LutFile，fs = fs × PolyPhase"]
    D --> E{"model 为 poly?"}
    E -- "是" --> F["idxQ 减 1，lutlen 加倍，u1=6000，u2=10000"]
    E -- "否（spline）" --> G["保持样条默认参数"]
    F --> H["计算 PwTh 门限"]
    G --> H
    H --> I{"dpd_mod"}
    I -- "0" --> J["无记忆模型：单 PDC"]
    I -- "1" --> K["扩展记忆多项式：11 个 PDC"]
    I -- "2" --> L["11 个 PDC 加 6 个增强型 PDC"]
    I -- "其它" --> L1["抛出 ValueError"]
    J --> M["计算 deep / odly / 0idx"]
    K --> M
    L --> M
    M --> N["打印参数与表格设置"]
    N --> O["返回 dpd"]
```

- **说明**：除 `mulu`、`fs`、`itrn`、`dpd_mod`、`model` 外的缺省键值由模块级 `_DPD_PARA_DEFAULT` 提供；`model="poly"` 时 `idxQ-1`、`lutlen×2` 并补充 `u1/u2`
- **作者**：戴征坚

### align

- **功能**：对 tx0、fb0 做时延（精时延插值 8 倍）、幅度、相位对齐处理
- **入参**：
  - `tx0` (Vector)：原始前向信号
  - `fb0` (Vector)：原始反馈信号
  - `fs` (float)：采样率 (MHz)，仅用于绘图，默认 1
  - `plot` (str | None)：绘图名称，None 表示不画图；非空时绘制原始/对齐后信号的时域频域图及时延相关图
- **输出**：
  - `tx` (Vector)：时延对齐后的前向信号
  - `fb` (Vector)：时延对齐后的反馈信号
- **主要流程**：
  1. 打印 `tx0`、`fb0` 长度，并由 `plot` 派生时延相关图的名称；
  2. 调用 `mlib.align_dly(tx0, fb0, intp=8, plot=plot_dly)` 完成 8 倍插值精时延对齐，得到 `dly`、`tx`、`fb` 并打印时延；
  3. 幅度对齐：`g = sqrt(mean(|tx|²)/mean(|fb|²))`，打印 dB 值后执行 `fb = fb × g`；
  4. 相位对齐：以 `0.04~2.57` 倍 `tx` 均方根幅度为门限选取样点，取 `angle(mean(tx/fb))` 作为相位，打印角度后执行 `fb = fb × exp(j·p)`；
  5. `plot` 非空时，分别对原始信号与对齐后信号绘制时域/频域对比图，对齐后信号额外绘制矢量误差；
  6. 返回 `tx`、`fb`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 tx0, fb0, fs, plot"] --> B["打印信号长度并派生时延图名"]
    B --> C["align_dly 8 倍插值精时延对齐"]
    C --> D["打印时延，得到 tx / fb"]
    D --> E["按功率比计算幅度因子 g，fb = fb × g"]
    E --> F["在幅度门限内估计相位 p，fb = fb × exp(j·p)"]
    F --> G{"plot 非空?"}
    G -- "是" --> H["绘制原始与对齐后信号的时域 / 频域图"]
    G -- "否" --> I["跳过绘图"]
    H --> J["返回 tx, fb"]
    I --> J
```

- **说明**：不做打印标志，直接打印 tx0/fb0 长度、时延求取值、幅度对齐值 (dB)、相位对齐值 (度)
- **作者**：戴征坚

### dpddata_pro

- **功能**：DPD 数据预处理（多相、过旧表、增益对齐、建模目标）
- **入参**：
  - `tx` (Vector)：TX 信号向量
  - `fb` (Vector)：FB 信号向量
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `dpddata` (dict)：DPD 数据字典（p/x/y/xdpd/s/z）
- **主要流程**：
  1. 若 `PolyPhase == 2`，对 `tx`、`fb` 做两倍速率多相重采样；
  2. 判断迭代次数：`itrn == 0` 时首次过表，直接令 `xdpd = tx.copy()`；否则复制 `lut` 并调用 `dpd_lut` 过旧表得到 `xdpd`；
  3. 对 `tx`、`fb` 按 `[deep : len + odly]` 做前后抛点；
  4. 仅在 `itrn != 0` 且 `RFilt` 为真时，对 `xdpd` 与 `fil_R` 做 `valid` 卷积，并按滤波器半长再次抛点 `tx`、`fb`；
  5. `print` 为真时，按最大模值、`idxG`、`idxQ` 计算并打印最大峰值对应的 LUT 查找表长度；
  6. 按 `tx` 与 `xdpd` 的功率比对 `xdpd` 做增益对齐；
  7. 组装字典：`p=|tx|`、`x=tx`、`y=fb`、`xdpd`；`adpt == "backward"` 时令 `s=fb`、`z=xdpd`，否则令 `s=tx`、`z=tx+xdpd-fb`；
  8. 返回 `dpddata`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 tx, fb, dpd"] --> B{"PolyPhase 等于 2?"}
    B -- "是" --> C["tx / fb 两倍多相重采样"]
    B -- "否" --> D["保持原速率"]
    C --> E{"itrn 等于 0?"}
    D --> E
    E -- "是（首次过表）" --> F["xdpd = tx"]
    E -- "否" --> G["复制 lut 并 dpd_lut 过旧表"]
    F --> H["tx / fb 按 deep 与 odly 抛点"]
    G --> H
    H --> I{"itrn 非 0 且 RFilt?"}
    I -- "是" --> J["xdpd 与 fil_R 做 valid 卷积，tx / fb 再抛点"]
    I -- "否" --> K["不滤波"]
    J --> L["print 为真时打印最大峰值对应的 LUT 长度"]
    K --> L
    L --> M["xdpd 按 tx 功率做增益对齐"]
    M --> N["组装 p / x / y / xdpd"]
    N --> O{"adpt 为 backward?"}
    O -- "是" --> P["s = fb，z = xdpd"]
    O -- "否" --> Q["s = tx，z = tx + xdpd - fb"]
    P --> R["返回 dpddata"]
    Q --> R
```

- **说明**：`dpd["print"]` 为 True 时打印最大峰值对应的 LUT 查找表长度
- **作者**：杨亮东，戴征坚

### cal_ampm

- **功能**：计算 AM-AM 及 AM-PM 失真
- **入参**：
  - `tx` (Vector)：功放输入信号向量
  - `fb` (Vector)：功放输出信号向量
- **输出**：
  - `am_in` (Vector)：输入信号幅度
  - `am_am` (Vector)：AM-AM 失真 (dB)
  - `am_pm` (Vector)：AM-PM 失真 (度)
- **主要流程**：
  1. 计算输入信号均方根幅度 `tx_mean`；
  2. 选取幅度位于 `0.05~5` 倍 `tx_mean` 之间的样点索引；
  3. 由索引计算输入幅度 `am_in`、增益比 `20log10(|fb|/|tx|)` 与相位差 `angle(fb/tx)`（度）；
  4. 返回 `am_in`、`am_am`、`am_pm`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 tx, fb"] --> B["计算 tx 均方根幅度 tx_mean"]
    B --> C["选取 0.05 到 5 倍 tx_mean 的样点"]
    C --> D["计算 am_in = abs(tx[idx])"]
    D --> E["计算 am_am 与 am_pm"]
    E --> F["返回 am_in, am_am, am_pm"]
```

- **作者**：杨亮东

### dpd_ls

- **功能**：用 LS 法计算 DPD 参数
- **入参**：
  - `s` (Vector)：DPD 提表输入信号
  - `p0` (Vector)：DPD 提表索引信号
  - `z0` (Vector)：DPD 提表目标信号
  - `dpd` (dict)：DPD 参数
- **输出**：
  - `lut` (ndarray)：DPD 表格 [lutlen, npdc, npw]
- **主要流程**：
  1. 按 `model` 分支构造 R、Z：`"poly"` 时调用 `gen_mp_r` 得到 `r`、`z`、`max_p`，否则调用 `gen_sp_r` 得到 `r`、`z`、`spy`；
  2. 将 `p0` 按 `[deep : len + odly]` 抛点，与 R、Z 的构造范围同步；
  3. `RFilt` 为真时调用 `r_fil` 对 `r`、`z` 滤波，并按滤波器半长抛点 `p`；
  4. `Pw` 为真时调用 `r_pw` 完成分段加权，否则为 `r`、`z` 增加 PW 维度；
  5. `print` 为真时，按 `log` 是否为 None 选择 `print` 或 `log.info` 输出 R、Z 矩阵维度；
  6. 按 `model` 分支求解：`"poly"` 调用 `get_mp_lut`，否则调用 `get_sp_lut`，返回 `lut`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, p0, z0, dpd"] --> B{"model 为 poly?"}
    B -- "是" --> C["gen_mp_r 构造 r, z, max_p"]
    B -- "否（spline）" --> D["gen_sp_r 构造 r, z, spy"]
    C --> E["p0 按 deep 与 odly 抛点"]
    D --> E
    E --> F{"RFilt 为真?"}
    F -- "是" --> G["r_fil 滤波 r / z，p 按半长抛点"]
    F -- "否" --> H["不滤波"]
    G --> I{"Pw 为真?"}
    H --> I
    I -- "是" --> J["r_pw 分段加权"]
    I -- "否" --> K["r / z 增加 PW 维度"]
    J --> L["按 print 输出 R / Z 维度"]
    K --> L
    L --> M{"model 为 poly?"}
    M -- "是" --> N["get_mp_lut 求解"]
    M -- "否（spline）" --> O["get_sp_lut 求解"]
    N --> P["返回 lut"]
    O --> P
```

- **作者**：杨亮东

### dpd_lut

- **功能**：DPD 过查找表模型
- **入参**：
  - `p` (Vector)：信号模值
  - `x` (Vector)：过 DPD 信号
  - `lut` (ndarray)：DPD 表格 [lutlen, npdc, npw]
  - `dpd` (dict)：DPD 参数
- **输出**：
  - `xdpd` (Vector)：DPD 后信号（前后抛点）
- **主要流程**：
  1. 复制 `lut`，读取 `deep`、`odly`、`idxG`、`idxQ`、`uH` 及各 PDC 的延迟/阶数，计算过表后长度 `xdpd_len`；
  2. 若 `lut` 为二维则扩展为三维，得到 PDC 张数 `npdc` 与 PW 分段数 `npw`；
  3. 计算 `pp = p × idxG / 2^idxQ`，拆出整数索引 `p_int` 与小数索引 `p_dec`；
  4. 按 PW 段与 PDC 双重循环：由 `Sidx/Pidx/Aidx/Bidx` 取各信号范围，对 LUT 相邻索引做线性插值，乘以 `x` 与增强项 `(x_a·conj(x_b)/uH²)^Hord` 后累加到当前 PW 段；`Pw` 与 `RFilt` 同时为真时对该段结果做 `same` 卷积；
  5. 合并 PW 分段：`npw == 1` 时直接取第 0 段；否则将 `p` 抛点后按 `PwTh` 区间把各段结果写入 `xdpd`；
  6. 返回 `xdpd`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 p, x, lut, dpd"] --> B["复制 lut 并读取延迟 / 阶数 / 索引参数"]
    B --> C["计算 xdpd_len；lut 二维时扩展为三维"]
    C --> D["pp = p × idxG / 2^idxQ，拆整数与小数索引"]
    D --> E["双重循环：PW 段 × PDC"]
    E --> F["按各延迟取信号范围并做 LUT 线性插值"]
    F --> G["乘 x 与增强项后累加到该 PW 段"]
    G --> H{"Pw 且 RFilt?"}
    H -- "是" --> I["该段结果与 fil_R 做 same 卷积"]
    H -- "否" --> J["不卷积"]
    I --> K{"还有 PDC / PW 段?"}
    J --> K
    K -- "是" --> E
    K -- "否" --> L{"npw 等于 1?"}
    L -- "是" --> M["取第 0 段作为 xdpd"]
    L -- "否" --> N["p 抛点后按 PwTh 区间合并各段"]
    M --> O["返回 xdpd"]
    N --> O
```

- **作者**：戴征坚

### gen_mp_r

- **功能**：生成记忆多项式的 R、Z
- **入参**：
  - `s` (Vector)：DPD 建模输入信号
  - `p0` (Vector)：DPD 建模模值信号
  - `z0` (Vector)：DPD 建模目标信号
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `r` (ndarray)：R 矩阵 [zlen, nfea]
  - `z` (Vector)：Z 向量 [zlen]
  - `max_p` (float)：最大模值
- **主要流程**：
  1. 读取 `deep`、`odly`、`npdc`，计算拉伸后的模值 `pp0 = p0 × idxG` 与降条件数模值 `p = (pp0-u1)/u2`，并将 `z0` 按 `[deep : len + odly]` 抛点；
  2. 按 `rrow = len(z)`、`rcol = sum(poly)+sum(const)` 初始化复数 R 矩阵与列计数器；
  3. 循环每个 PDC：取该 PDC 的列数，按 `Sidx`、`Pidx` 截取信号 `xx` 与模值 `pp`；
  4. `Hord == 0` 时令增强项 `h = 1`；否则按 `Aidx`、`Bidx` 取增强信号与共轭信号，计算 `h = (ha·hb)^Hord`；
  5. `const == 1` 时按 `pord = 0..poly` 填列，否则按 `pord = 1..poly` 填到 `pord-1` 列，写入 R 并推进列计数器；
  6. 取有效段 `pp0` 的最大值作为 `max_p`，返回 `r`、`z`、`max_p`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, p0, z0, dpd"] --> B["计算 pp0 与降条件数 p，z 抛点"]
    B --> C["按 rrow 与 rcol 初始化 R 矩阵"]
    C --> D["循环每个 PDC"]
    D --> E["按 Sidx / Pidx 取 xx 与 pp"]
    E --> F{"Hord 等于 0?"}
    F -- "是" --> G["h = 1"]
    F -- "否" --> H["由 Aidx / Bidx 构造增强项 h"]
    G --> I{"const 等于 1?"}
    H --> I
    I -- "是" --> J["pord 从 0 到 poly 填列"]
    I -- "否" --> K["pord 从 1 到 poly 填入 pord-1 列"]
    J --> L["写入 R 并推进列计数"]
    K --> L
    L --> M{"还有 PDC?"}
    M -- "是" --> D
    M -- "否" --> N["计算 max_p"]
    N --> O["返回 r, z, max_p"]
```

- **作者**：戴征坚，杨亮东

### gen_sp_basis

- **功能**：生成一阶样条基函数
- **入参**：
  - `p` (Vector)：模值信号向量
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `sp_x` (Vector)：样条插值节点
  - `sp_y` (ndarray)：样条基矩阵
  - `sp_mat` (ndarray)：样条插值矩阵
- **主要流程**：
  1. 将 `p` 乘以 `idxG`，取有效段 `[deep : len + odly]` 的最大值 `pmax`；
  2. 计算节点数 `nnode = ceil(pmax/2^idxQ)+1`，生成等间隔节点 `sp_x` 与单位阵 `sp_y`；
  3. 对每个节点基函数用 `np.interp` 在 `sp_x` 上插值，得到初始 `sp_mat`；
  4. `SpExp` 为真时，按节点权重 `node_g` 计算各节点影响因子 `cal_node`，逐节点判断是否低于 `SpTh` 并做基拉伸：首节点只向大值点、末节点只向小值点、中间节点双向各取 1/2，同时统计拉伸次数；
  5. 若发生拉伸，重新插值生成新的 `sp_mat`；
  6. 拉伸后再次计算并校验 `cal_node`，仍有节点低于门限时调用 `log.error` 并 `exit()`；
  7. 返回 `sp_x`、`sp_y`、`sp_mat`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 p, dpd"] --> B["p 乘 idxG，取有效段最大值 pmax"]
    B --> C["计算 nnode，生成节点 sp_x 与单位阵 sp_y"]
    C --> D["逐节点插值得到初始 sp_mat"]
    D --> E{"SpExp 为真?"}
    E -- "否" --> J["返回 sp_x, sp_y, sp_mat"]
    E -- "是" --> F["计算 node_g 与 cal_node"]
    F --> G["逐节点低于 SpTh 时做基拉伸并计数"]
    G --> H{"拉伸次数大于 0?"}
    H -- "是" --> I["重新插值生成 sp_mat"]
    H -- "否" --> K["再次校验 cal_node"]
    I --> K
    K --> L{"仍有节点低于 SpTh?"}
    L -- "是" --> L1["log.error 并 exit"]
    L -- "否" --> J
```

- **作者**：杨亮东、戴征坚

### gen_sp_r

- **功能**：生成样条基的 R、Z
- **入参**：
  - `s` (Vector)：DPD 建模输入信号
  - `p0` (Vector)：DPD 建模模值信号
  - `z0` (Vector)：DPD 建模目标信号
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `r` (ndarray)：R 矩阵 [zlen, nnode * npdc]
  - `z` (Vector)：Z 向量 [zlen]
  - `spy` (ndarray)：样条基函数
- **主要流程**：
  1. 读取 `deep`、`odly`、`uH`、`npdc` 及各 PDC 索引数组；
  2. 调用 `gen_sp_basis(p0, dpd)` 得到样条插值矩阵 `sp_mat` 与基函数 `spy`，并将 `z0` 按 `[deep : len + odly]` 抛点；
  3. 按 `rrow = len(z)`、`rcol = nnode × npdc` 初始化复数 R 矩阵；
  4. 循环每个 PDC：按 `Sidx`、`Pidx` 取信号 `xx` 与样条矩阵 `spi`；
  5. `Hord == 0` 时 `r_tmp = spi × xx`；否则按 `Aidx`、`Bidx` 构造增强项 `h`，计算 `r_tmp = spi × xx × h`；
  6. 将 `r_tmp` 写入第 `i` 个节点列块，返回 `r`、`z`、`spy`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, p0, z0, dpd"] --> B["gen_sp_basis 得到 sp_mat 与 spy"]
    B --> C["z0 按 deep 与 odly 抛点"]
    C --> D["按 rrow 与 nnode × npdc 初始化 R"]
    D --> E["循环每个 PDC"]
    E --> F["按 Sidx / Pidx 取 xx 与 spi"]
    F --> G{"Hord 等于 0?"}
    G -- "是" --> H["r_tmp = spi × xx"]
    G -- "否" --> I["由 Aidx / Bidx 构造 h，r_tmp = spi × xx × h"]
    H --> J["写入对应节点列块"]
    I --> J
    J --> K{"还有 PDC?"}
    K -- "是" --> E
    K -- "否" --> L["返回 r, z, spy"]
```

- **作者**：杨亮东、戴征坚

### r_fil

- **功能**：对信号进行 R 矩阵滤波
- **入参**：
  - `r` (ndarray)：R 矩阵
  - `z` (Vector)：Z 矩阵
  - `h_fil` (Vector)：R 矩阵滤波器系数
- **输出**：
  - `rfil` (ndarray)：滤波后 R 矩阵
  - `zfil` (ndarray)：滤波后 Z
- **主要流程**：
  1. 复制 `r`、`z`，避免修改入参；
  2. 将 `h_fil` 展平为一维；
  3. 沿第 0 维用 `h_fil` 对 `r` 做 `valid` 卷积，得到 `rfil`；
  4. 对 `z` 做同样的 `valid` 卷积得到 `zfil`，返回 `rfil`、`zfil`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 r, z, h_fil"] --> B["复制 r / z，h_fil 展平为一维"]
    B --> C["r 与 h_fil 做 valid 卷积得到 rfil"]
    C --> D["z 与 h_fil 做 valid 卷积得到 zfil"]
    D --> E["返回 rfil, zfil"]
```

- **作者**：戴征坚，杨亮东

### r_pw

- **功能**：对信号按照当前模值进行 PW 分段
- **入参**：
  - `p` (Vector)：模值信号向量
  - `r` (ndarray)：R 矩阵
  - `z` (Vector)：目标向量
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `rpw` (ndarray)：分段后 R 矩阵 [zlen, nfea, npw]
  - `zpw` (ndarray)：分段后 Z [zlen, npw]
- **主要流程**：
  1. 复制 `p`、`r`、`z`，读取 `PwTh`、`PwGain`，并按 `npw = len(PwTh)-1` 确定分段数；
  2. 将 `r`、`z` 沿新增的 PW 维各复制 `npw` 份，得到 `rpw`、`zpw`；
  3. 循环每个 PW 段，按 `PwTh[i] <= p < PwTh[i+1]` 选取样点索引；
  4. 若某段索引为空，调用 `log.error` 提示分段门限错误并 `exit()`；
  5. 对索引样点的 `rpw`、`zpw` 乘以 `PwGain`，返回 `rpw`、`zpw`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 p, r, z, dpd"] --> B["复制变量，读取 PwTh / PwGain"]
    B --> C["按 npw 复制 r / z 得到 rpw / zpw"]
    C --> D["循环每个 PW 段"]
    D --> E["按 PwTh 区间选取样点索引"]
    E --> F{"索引为空?"}
    F -- "是" --> F1["log.error 并 exit"]
    F -- "否" --> G["该段 rpw / zpw 乘 PwGain"]
    G --> H{"还有 PW 段?"}
    H -- "是" --> D
    H -- "否" --> I["返回 rpw, zpw"]
```

- **作者**：杨亮东

### cal_coef

- **功能**：利用最小二乘法计算 Rw=Z 的系数 w
- **入参**：
  - `r` (ndarray)：R 矩阵 [zlen, nfea, npw]
  - `z` (ndarray)：Z 矩阵 [zlen, npw]
  - `noiloc` (list | None)：Z 加噪位置
  - `noi` (float)：加噪大小 (dB)，默认 -60
  - `prt` (str | None)：打印前缀，None 表示不打印条件数
  - `logobj` (object | None)：日志对象
- **输出**：
  - `coef` (ndarray)：系数矩阵 [nfea, npw]
- **主要流程**：
  1. 复制 `r`、`z`，读取特征数 `rcol`；
  2. 按维度确定 `npw`：二维时令 `npw=1` 并扩展为三维；三维时取第 3 维；其它维度令 `npw=0`，并按 `logobj` 是否为 None 打印或记录维度错误提示；
  3. 初始化系数矩阵与条件数数组；
  4. 循环每个 PW 段，计算 `RHR = R^H·R` 与 `RHZ = R^H·z`；
  5. 以 `RHR` 最大对角元乘 `10^(noi/10)` 作为噪声，对 `RHR` 做对角加载；`noiloc` 非 None 时对 `RHZ` 对应位置加噪；
  6. 用 `np.linalg.solve` 求 `coef[:, i]`，并记录 `RHR` 条件数；
  7. `prt` 非 None 时按 `logobj` 打印或记录各 PW 段条件数；
  8. 返回 `coef`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 r, z, noiloc, noi, prt, logobj"] --> B["复制 r / z，读取 rcol"]
    B --> C{"r 的维数"}
    C -- "二维" --> D["npw = 1，r / z 扩维"]
    C -- "三维" --> E["npw = r.shape[2]"]
    C -- "其它" --> F["npw = 0 并输出维度错误提示"]
    D --> G["初始化 coef 与条件数数组"]
    E --> G
    F --> G
    G --> H["循环每个 PW 段"]
    H --> I["计算 RHR 与 RHZ"]
    I --> J["按最大对角元计算噪声并对 RHR 对角加载"]
    J --> K{"noiloc 非 None?"}
    K -- "是" --> L["RHZ 对应位置加噪"]
    K -- "否" --> M["不加噪"]
    L --> N["solve 求 coef，记录条件数"]
    M --> N
    N --> O{"还有 PW 段?"}
    O -- "是" --> H
    O -- "否" --> P{"prt 非 None?"}
    P -- "是" --> Q["按 logobj 输出条件数"]
    P -- "否" --> R["返回 coef"]
    Q --> R
```

- **作者**：戴征坚，杨亮东

### get_mp_lut

- **功能**：根据 R 和 Z 计算记忆多项式的 DPD 查找表
- **入参**：
  - `r` (ndarray)：R 矩阵
  - `z` (ndarray)：Z 矩阵
  - `max_p` (float)：最大模值
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `lut` (ndarray)：DPD 查找表
  - `coef` (ndarray)：模型系数
- **主要流程**：
  1. 复制 `r`、`z`，以 `0idx` 作为加噪位置调用 `cal_coef` 求 `coef`；
  2. 读取 `npw`、`nlut`，计算 `max_idx = ceil(max_p/2^idxQ)`；若 `max_idx >= lutlen` 则 `log.error` 并 `exit()`；
  3. 由 `u1`、`u2` 生成各 LUT 索引对应的多项式自变量 `p_sig`；
  4. 对每个 PW 段、每个 PDC，按 `const` 分支从 `coef` 逆序截取多项式系数并推进系数指针，用 `np.polyval` 计算整列 LUT；
  5. 将 `max_idx` 之后的行全部置为 `max_idx` 行的值，完成表格拉平；
  6. 返回 `lut`、`coef`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 r, z, max_p, dpd"] --> B["cal_coef 求系数 coef"]
    B --> C["计算 max_idx"]
    C --> D{"max_idx 大于等于 lutlen?"}
    D -- "是" --> D1["log.error 并 exit"]
    D -- "否" --> E["由 u1 / u2 生成 p_sig"]
    E --> F["循环 PW 段与 PDC"]
    F --> G{"const 等于 1?"}
    G -- "是" --> H["逆序截取 poly+1 个系数"]
    G -- "否" --> I["逆序截取 poly 个系数，常数项为 0"]
    H --> J["polyval 计算 LUT 列并推进系数指针"]
    I --> J
    J --> K{"还有 PDC / PW 段?"}
    K -- "是" --> F
    K -- "否" --> L["max_idx 之后的行按 max_idx 行拉平"]
    L --> M["返回 lut, coef"]
```

- **作者**：戴征坚，杨亮东

### get_sp_lut

- **功能**：根据 R 和 Z 计算样条基的 DPD 查找表
- **入参**：
  - `r` (ndarray)：R 矩阵
  - `z` (ndarray)：Z 矩阵
  - `spy` (ndarray)：样条基函数
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `lut` (ndarray)：DPD 查找表
  - `coef` (ndarray)：模型系数
- **主要流程**：
  1. 复制 `r`、`z`，由 `spy.shape[1]` 得到节点数 `nnode`；
  2. 以直通项对应的节点区间 `[0idx·nnode : (0idx+1)·nnode]` 作为加噪位置，按 `print` 决定是否输出条件数，调用 `cal_coef` 求 `coef`；
  3. 读取 `npdc`、`npw`，将 `coef` 按 `order="F"` 重塑为 `(nnode, npdc, npw)`；
  4. 对每个 PW 段，用 `spy` 左乘该段节点系数，得到 LUT 的有效节点值；
  5. 前 `nnode` 行填入有效节点值，`nnode` 之后的行用最后一行拉平；
  6. 返回 `lut`、`coef`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 r, z, spy, dpd"] --> B["nnode = spy.shape[1]"]
    B --> C["构造直通项节点加噪区间"]
    C --> D["按 print 决定 prt，调用 cal_coef"]
    D --> E["coef 按 order=F 重塑为 nnode × npdc × npw"]
    E --> F["循环 PW 段：spy 左乘节点系数"]
    F --> G{"还有 PW 段?"}
    G -- "是" --> F
    G -- "否" --> H["前 nnode 行填有效节点值"]
    H --> I["nnode 之后用最后一行拉平"]
    I --> J["返回 lut, coef"]
```

- **作者**：杨亮东、戴征坚

### show_dpd

- **功能**：检查 DPD 结果和绘图（频域、时域、AM-AM、AM-PM）
- **入参**：
  - `dpddata` (dict)：DPD 数据字典
  - `lut` (ndarray)：DPD 表格
  - `dpd` (dict)：DPD 参数字典
- **输出**：
  - `dpddata` (dict)：重新赋值后的 DPD 数据字典
- **主要流程**：
  1. 从 `dpddata` 取出 `x`、`y`、`xdpd`、`z`，读取 `deep`、`odly` 与信号长度 `nn`；
  2. 对 `tx` 前向过表得到 `xdpdnew`，对 `fb` 过表得到 `ydpd`；
  3. 将 `tx`、`xdpd`、`fb`、`z` 按 `[deep : nn + odly]` 抛点；
  4. 按 `adpt` 计算误差：`"backward"` 时 `err = ydpd - z`，否则 `err = xdpdnew - z`；
  5. `RFilt` 为真时，将 `err` 改为 `xdpdnew` 的 `valid` 滤波结果，并按滤波器半长抛点 `tx`、`xdpd`、`fb`、`z`、`xdpdnew`、`ydpd`；
  6. 计算仿真输出 `ya = tx + err`，把 `x`、`y`、`xdpd`、`z`、`xdpdnew`、`ydpd`、`err`、`yA` 回写 `dpddata`；
  7. 绘制频域 PSD 三条曲线与时域幅度对比图，再调用 `cal_ampm` 计算原始/DPD 后的失真并绘制 AM-AM、AM-PM 图；
  8. 返回 `dpddata`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 dpddata, lut, dpd"] --> B["取出 tx / fb / xdpd / z 与深度参数"]
    B --> C["tx 前向过表得 xdpdnew，fb 过表得 ydpd"]
    C --> D["tx / xdpd / fb / z 按 deep 与 odly 抛点"]
    D --> E{"adpt 为 backward?"}
    E -- "是" --> F["err = ydpd - z"]
    E -- "否" --> G["err = xdpdnew - z"]
    F --> H{"RFilt 为真?"}
    G --> H
    H -- "是" --> I["err 改为 xdpdnew 的 valid 滤波结果并抛点"]
    H -- "否" --> J["保持当前 err"]
    I --> K["ya = tx + err，回写 dpddata"]
    J --> K
    K --> L["绘制频域 PSD 与时域幅度图"]
    L --> M["cal_ampm 后绘制 AM-AM / AM-PM 图"]
    M --> N["返回 dpddata"]
```

- **作者**：戴征坚、杨亮东

### check_lut

- **功能**：检查查找表和画图
- **入参**：
  - `lut` (NDArray[np.complex128])：DPD 表格 [lutlen, npdc, npw]
  - `plot` (str | None)：绘图名称，None 表示不画图
- **输出**：
  - 无（打印表格峰值与有效长度，可选画图）
- **主要流程**：
  1. 打印 DPD 表格校验提示；
  2. 按列优先（`order="F"`）将 `lut` 展平为一维；
  3. 计算实部/虚部绝对值峰值 `max_v` 与表格有效长度 `lutlen`，并打印；
  4. `plot` 非空时，计算分段数与峰值分隔线坐标，新建图形，绘制 LUT 实部、虚部曲线及峰值分隔线；
  5. 打开网格并添加图例，函数无返回值。
- **流程图**：

```mermaid
flowchart TD
    A["输入 lut, plot"] --> B["打印 DPD 表格校验提示"]
    B --> C["按 order=F 展平 lut"]
    C --> D["计算并打印峰值 max_v 与有效长度 lutlen"]
    D --> E{"plot 非空?"}
    E -- "否" --> H["结束（无返回）"]
    E -- "是" --> F["计算分段数与峰值分隔线坐标"]
    F --> G["绘制实部 / 虚部曲线与分隔线，加网格和图例"]
    G --> H
```

- **作者**：杨亮东
