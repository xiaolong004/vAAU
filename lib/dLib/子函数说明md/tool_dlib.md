# tool_dlib.py 子函数说明

源文件：`tool_dlib.py`

## 文件说明

中射频算法常用工具函数库（非数学和信号处理类）：matlab/npy 数据读写、CPU 数据读写、日志保存、telnet 单板连接与命令、自研仪表（ZSA）波形封装/发送/下载/采集。本报告包含各子函数的主要流程与流程图。

## 子函数一览

| 子函数 | 功能 | 入参 | 输出 |
|--------|------|------|------|
| read_mat | 读取 matlab 文件格式数据 | filepath: str | data: dict |
| write_mat | 数据写入 matlab 文件格式 | filepath: str, data: dict | 无 |
| read_npy | 读取储存字典的 npy 文件 | filepath: str | data: dict |
| write_npy | 将字典保存为 npy 文件 | filepath: str, data: dict | 无 |
| read_cpu_data | 读取 CPU 文件数据（大小端、位宽可选） | filepath: str, fmode: str, lbit: int | data: Vector \| None |
| write_cpu_data | 数据写入 CPU 文件（大小端、位宽可选） | filepath: str, s: Vector, fmode: str, lbit: int | 无 |
| save_log | 存储 python 环境打印内容 | logname: str | logf: file |
| telnet_conn | telnet 连接单板 | ip: str, port: int, timeout: int | bsp: socket.socket |
| bsp_cmd | telnet 发送命令 | bsp: socket.socket, cmd: str, delay: float, msg_len: int \| None | msg: str \| None |
| zsa_data2wave | 将数据封装成 TCP 消息（自研仪表） | s: Vector | tcp_wave: ndarray |
| zsa_tcp_send | 将 TCP 消息发送（自研仪表） | tcp_data: ndarray, ip: str, port1: int, port2: int | status: bool |
| zsa_write | 将数据写成自研仪表的波形文件 .txt | s: Vector, file_name: str | msg: str |
| zsa_down | 自研仪表数据下载 | s: Vector, tobj: socket.socket, ip: str \| None, port: list \| None, esg_file: str \| None, pc_file: str \| None, down_meth: int | msg: str |
| zsa_samp | 自研仪表数据采集 | tobj: socket.socket, psa_file: str \| None, pc_file: str \| None, frame: int, d_time: float | smp: Vector |

## 子函数详情

### read_mat

- **功能**：读取 matlab 文件格式数据
- **入参**：
  - `filepath` (str)：保存的数据文件名
- **输出**：
  - `data` (dict)：读取的数据字典
- **主要流程**：
  1. 在函数内导入 `scipy.io`，调用 `loadmat(filepath)` 读取 mat 文件；
  2. 创建空字典 `data`；
  3. 遍历 `matfile.items()` 中的每个键值对；
  4. 键名前两个字符为 `__` 时跳过（mat 文件元数据）；
  5. 其余键值对写入 `data`；
  6. 返回 `data`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath"] --> B["函数内导入 scipy.io"]
    B --> C["loadmat 读取 mat 文件"]
    C --> D["创建空字典 data"]
    D --> E["遍历 matfile 键值对"]
    E --> F{"键名前两个字符为 __?"}
    F -- "是" --> G["跳过该元数据"]
    F -- "否" --> H["将该键值对写入 data"]
    G --> I{"还有键值对?"}
    H --> I
    I -- "是" --> E
    I -- "否" --> J["返回 data"]
```

- **作者**：杨亮东

### write_mat

- **功能**：数据写入 matlab 文件格式
- **入参**：
  - `filepath` (str)：保存的数据文件名
  - `data` (dict)：待保存数据（字典类型）
- **输出**：
  - 无（存储的 mat 文件）
- **主要流程**：
  1. 在函数内导入 `scipy.io`；
  2. 调用 `scio.savemat(filepath, data)`，将字典写入 mat 文件；
  3. 无显式返回，函数结束。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath 与 data"] --> B["函数内导入 scipy.io"]
    B --> C["scio.savemat 写入 mat 文件"]
    C --> D["无显式返回，函数结束"]
```

- **作者**：杨亮东

### read_npy

- **功能**：读取储存字典的 npy 文件（.npy 文件兼容性差，挑 numpy 版本）
- **入参**：
  - `filepath` (str)：读取的数据文件名（.npy）
- **输出**：
  - `data` (dict)：读取的数据字典
- **主要流程**：
  1. 用 `os.path.splitext(filepath)` 拆分路径与扩展名，丢弃原扩展名；
  2. 在文件名后拼接 `.npy`；
  3. 调用 `np.load(..., allow_pickle=True)` 读取文件；
  4. 用 `.item()` 从 0 维数组取出字典；
  5. 返回 `data`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath"] --> B["splitext 拆分路径并丢弃原扩展名"]
    B --> C["文件名拼接 .npy 后缀"]
    C --> D["np.load 允许 pickle 读取文件"]
    D --> E["item 取出字典"]
    E --> F["返回 data"]
```

- **作者**：杨亮东

### write_npy

- **功能**：将字典保存为 npy 文件（.npy 文件兼容性差，挑 numpy 版本）
- **入参**：
  - `filepath` (str)：保存的数据文件名
  - `data` (dict)：待保存数据（字典类型）
- **输出**：
  - 无（存储的 npy 文件）
- **主要流程**：
  1. 用 `os.path.splitext(filepath)` 拆分路径与扩展名，丢弃原扩展名；
  2. 在文件名后拼接 `.npy`；
  3. 调用 `np.save` 将 `data` 写入该路径；
  4. 无显式返回，函数结束。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath 与 data"] --> B["splitext 拆分路径并丢弃原扩展名"]
    B --> C["文件名拼接 .npy 后缀"]
    C --> D["np.save 写入字典"]
    D --> E["无显式返回，函数结束"]
```

- **作者**：杨亮东

### read_cpu_data

- **功能**：读取 CPU 文件数据，支持大小端两种格式（默认小端）与数据位宽（默认 16 bit）
- **入参**：
  - `filepath` (str)：文件保存路径
  - `fmode` (str)："small" 表示小端模式，默认 "small"
  - `lbit` (int)：数据位宽，默认 16 bit
- **输出**：
  - `data` (Vector)：读取的复信号向量；文件不存在时返回 None
- **主要流程**：
  1. 检查 `os.path.exists(filepath)`，文件不存在时打印“文件不存在”并返回 `None`；
  2. 用 `np.fromfile(filepath, dtype="uint8")` 读入全部原始字节；
  3. 校验 `fmode`，仅支持 `"small"`，否则抛出 `ValueError("暂不支持！")`；
  4. 按每 4 字节一组取 I 路、Q 路的低字节与高字节，组合为 `int32`；
  5. 以 `2^lbit` 为补码偏移量、`2^(lbit-1)` 为负数门限，对 I/Q 负数减偏移；
  6. 合成复数向量并 `reshape(-1)` 得到一维数据；
  7. 打印“CPU数据读取完成！”，返回 `data`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath, fmode, lbit"] --> B{"filepath 存在?"}
    B -- "否" --> C["打印 文件不存在"]
    C --> D["返回 None"]
    B -- "是" --> E["np.fromfile 按 uint8 读取全部字节"]
    E --> F{"fmode 为 small?"}
    F -- "否" --> G["抛出 ValueError 暂不支持"]
    F -- "是" --> H["每 4 字节组合 I 路与 Q 路为 int32"]
    H --> I["按 2^lbit 补码偏移修正负值"]
    I --> J["合成复数向量并 reshape 为一维"]
    J --> K["打印 CPU数据读取完成"]
    K --> L["返回 data"]
```

- **作者**：戴征坚

### write_cpu_data

- **功能**：将数据写入 CPU 文件，支持大小端两种格式（默认小端）与数据位宽（默认 16 bit）
- **入参**：
  - `filepath` (str)：文件保存路径
  - `s` (Vector)：输入待存储数据
  - `fmode` (str)："small" 表示小端模式，默认 "small"
  - `lbit` (int)：数据位宽，默认 16 bit
- **输出**：
  - 无（数据文件）
- **主要流程**：
  1. 设 `bit_c = 8`，对 `s` 四舍五入并拆出实部 I、虚部 Q；
  2. 对 I/Q 中的负值分别加 `2^lbit`，转换为补码；
  3. 用整除 `2^bit_c` 与取模 `2^bit_c` 计算高字节、低字节；
  4. 判断 `fmode`：非 `"small"` 时打印“暂不支持！”并提前返回；
  5. 小端模式下按“低字节乘 `2^bit_c` 加高字节”完成字节交换；
  6. 将 Q 乘 `2^lbit` 后与 I 合并，转换为 `uint32` 的 32 bit 存储数据；
  7. 以 `"wb"` 打开 `filepath` 写入数据，打印“CPU数据写入完成!”，无显式返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 filepath, s, fmode, lbit"] --> B["bit_c = 8，对 s 四舍五入并拆分 I/Q"]
    B --> C["I/Q 负值加 2^lbit 转为补码"]
    C --> D["计算各分量的高字节与低字节"]
    D --> E{"fmode 为 small?"}
    E -- "否" --> F["打印 暂不支持"]
    F --> G["提前返回"]
    E -- "是" --> H["低字节乘 2^bit_c 加高字节，完成字节交换"]
    H --> I["Q 乘 2^lbit 加 I，合并为 32 bit"]
    I --> J["以 wb 模式打开 filepath 并写入"]
    J --> K["打印 CPU数据写入完成"]
    K --> L["无显式返回，函数结束"]
```

- **作者**：戴征坚

### save_log

- **功能**：存储 python 环境打印内容（重定向 sys.stdout）
- **入参**：
  - `logname` (str)：log 存储文件名，默认 "TerminalLog.log"
- **输出**：
  - `logf` (file)：日志文件对象，结束后需要关闭
- **主要流程**：
  1. 定义内部 `Logger` 类，保存原始终端输出与日志文件对象，`write` 同时写终端和日志；
  2. 判断 `logname` 是否存在，存在则用 `os.remove` 删除旧文件；
  3. 以追加模式、`utf-8` 编码打开 `logname`；
  4. 将 `sys.stdout` 替换为 `Logger(logf)` 实例；
  5. 返回日志文件对象 `logf`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 logname"] --> B["定义 Logger 类并保存终端与日志文件"]
    B --> C{"logname 已存在?"}
    C -- "是" --> D["os.remove 删除旧文件"]
    C -- "否" --> E["跳过删除"]
    D --> F["以追加模式和 utf-8 打开日志文件"]
    E --> F
    F --> G["sys.stdout 替换为 Logger 实例"]
    G --> H["返回 logf"]
```

- **说明**：执行前备份 `oldstdout = sys.stdout`，打印结束后还原并关闭 log 文件
- **作者**：杨亮东

### telnet_conn

- **功能**：telnet 连接单板
- **入参**：
  - `ip` (str)：单板 IP，通常为 "199.33.33.33"
  - `port` (int)：端口，通常为 23
  - `timeout` (int)：连接超时等待时间 (s)
- **输出**：
  - `bsp` (socket.socket)：单板链接的 socket 对象
- **主要流程**：
  1. 创建 `AF_INET`、`SOCK_STREAM` 类型的 socket 对象；
  2. 调用 `settimeout(timeout)` 设置连接超时；
  3. 在 `try` 中调用 `connect((ip, port))` 连接单板；
  4. 连接成功时打印“成功创建TcpIp连接: ”加 IP，并返回 `bsp`；
  5. 连接异常时打印异常信息，并调用 `sys.exit("代码退出!")` 退出程序。
- **流程图**：

```mermaid
flowchart TD
    A["输入 ip, port, timeout"] --> B["创建 AF_INET SOCK_STREAM socket"]
    B --> C["settimeout 设置超时"]
    C --> D["尝试 connect ip 与 port"]
    D --> E{"连接成功?"}
    E -- "是" --> F["打印成功创建 TcpIp 连接"]
    F --> G["返回 bsp"]
    E -- "否" --> H["打印异常信息"]
    H --> I["sys.exit 退出程序"]
```

- **作者**：戴征坚

### bsp_cmd

- **功能**：telnet 发送命令（有回执才算执行完）
- **入参**：
  - `bsp` (socket.socket)：连接对象
  - `cmd` (str)：命令内容
  - `delay` (float)：命令等待时间 (s)
  - `msg_len` (int | None)：接收返回信息长度，None 表示不接收回执
- **输出**：
  - `msg` (str | None)：CPU 的消息回执，msg_len 为 None 时为 None
- **主要流程**：
  1. 将 `cmd` 加上回车符 `\r` 后编码为字节，通过 `bsp.send` 发送；
  2. 调用 `time.sleep(delay)` 等待命令执行；
  3. 判断 `msg_len` 是否为 `None`：是则令 `msg = None`；
  4. `msg_len` 非空时调用 `bsp.recv(msg_len)`，按 `utf-8` 解码并忽略错误字符；
  5. 返回 `msg`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 bsp, cmd, delay, msg_len"] --> B["发送 cmd 加回车并编码为字节"]
    B --> C["sleep delay 秒"]
    C --> D{"msg_len is None?"}
    D -- "是" --> E["msg 置为 None"]
    D -- "否" --> F["recv msg_len 字节并按 utf-8 解码"]
    E --> G["返回 msg"]
    F --> G
```

- **说明**：发送后必须等缓存器中有回执才能取出；缓存器中的消息必须一次性取完
- **作者**：戴征坚

### zsa_data2wave

- **功能**：将数据转换成 ZSA 仪表的波形数据，并进行以太网数据封包
- **入参**：
  - `s` (Vector)：待转换数据
- **输出**：
  - `tcp_wave` (ndarray)：以太网消息封装的波形数据（uint8 向量）
- **主要流程**：
  1. 计算数据长度 `n` 与消息长度 `msg_len = 4 + n*2*2`；
  2. 对实部、虚部分别四舍五入并转换为 `uint16`，拼接为 IQ 向量；
  3. 交换 IQ 的高低字节，完成大小端倒换；
  4. 创建 23 个 `uint32` 的消息头，写入 `u32MsgId`、`u32MsgLen` 和有效数据长度 `n`；
  5. 计算总数据量并分配 `uint8` 消息包 `tcp_wave`；
  6. 循环 23 次，将每个消息头拆成 4 个字节写入消息包；
  7. 将倒换后的 IQ 低字节、高字节交替写入消息包第 92 字节之后；
  8. 返回 `tcp_wave`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s"] --> B["n = len(s)，计算 msg_len"]
    B --> C["实部虚部四舍五入并转为 uint16"]
    C --> D["hstack 拼接 IQ 向量"]
    D --> E["交换高低字节，完成大小端倒换"]
    E --> F["创建 23 个 uint32 消息头并填写固定字段"]
    F --> G["分配 tcp_wave 并置 i = 0"]
    G --> H{"i < 23?"}
    H -- "是" --> I["写入第 i 个消息头的 4 个字节"]
    I --> J["i = i + 1"]
    J --> H
    H -- "否" --> K["写入倒换后的 IQ 字节"]
    K --> L["返回 tcp_wave"]
```

- **作者**：戴征坚

### zsa_tcp_send

- **功能**：自研信号仪表发送 TCP/IP 数据
- **入参**：
  - `tcp_data` (ndarray)：待发送以太网消息包
  - `ip` (str)：仪表设置的 IP 地址（局域网）
  - `port1` (int)：测试端口 1，默认 5030
  - `port2` (int)：测试端口 2，默认 20310
- **输出**：
  - `status` (bool)：发送完成返回 True
- **主要流程**：
  1. 创建 `AF_INET`、`SOCK_STREAM` 类型的 socket 对象；
  2. `try` 中连接 `(ip, port1)`，失败时打印异常并改连 `(ip, port2)`；
  3. 端口 2 仍连接失败时打印异常和“socket_connect ERROR”，调用 `sys.exit("代码退出!")`；
  4. 连接成功后打印“数据发送socket连接 OK”，调用 `sendall(tcp_data)` 发送消息包；
  5. 按 `len(tcp_data)/1e6` 秒等待，对应 1 MByte/s 发送速率；
  6. 最多循环 5 次接收 1024 字节，解析前 4 字节为 `msg_id`、第 88 字节为应答状态 `recv_ret`；
  7. `msg_id` 为 8192 且 `recv_ret` 为 0 时打印“TCPIP sendData OK”并跳出循环，否则等待 0.5 秒后重试；
  8. 关闭 socket，返回 `True`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 tcp_data, ip, port1, port2"] --> B["创建 AF_INET SOCK_STREAM socket"]
    B --> C{"连接 port1 成功?"}
    C -- "是" --> D["打印 数据发送 socket 连接 OK"]
    C -- "否" --> E["打印异常并尝试连接 port2"]
    E --> F{"连接 port2 成功?"}
    F -- "否" --> G["打印异常与 socket_connect ERROR"]
    G --> H["sys.exit 退出程序"]
    F -- "是" --> D
    D --> I["sendall 发送 tcp_data"]
    I --> J["按 len(tcp_data)/1e6 秒等待"]
    J --> K["置 i = 0"]
    K --> L{"i < 5?"}
    L -- "否" --> P["关闭 socket"]
    L -- "是" --> M["recv 1024 字节并解析 msg_id 与 recv_ret"]
    M --> N{"msg_id 为 8192 且 recv_ret 为 0?"}
    N -- "是" --> O["打印 TCPIP sendData OK"]
    O --> P
    N -- "否" --> Q["i = i + 1，等待 0.5 秒"]
    Q --> L
    P --> R["返回 True"]
```

- **作者**：戴征坚

### zsa_write

- **功能**：生成自研仪表下载数据文件（.txt）
- **入参**：
  - `s` (Vector)：待生成文件的数据
  - `file_name` (str)：文件的路径和名称
- **输出**：
  - `msg` (str)：生成数据打印消息
- **主要流程**：
  1. 对 `s` 的实部、虚部分别四舍五入；
  2. 找出实部、虚部中的负值，分别加 `2^16` 转换为补码；
  3. 创建长度为 `2*len(s)` 的二维数组 `y`；
  4. 将实部、虚部按 IQ 交替方式填入 `y`；
  5. 将 `y` 转换为整型，用 `np.savetxt(..., fmt="%d")` 写入 `file_name`；
  6. 生成提示消息 `msg` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s 与 file_name"] --> B["实部虚部四舍五入"]
    B --> C["负值加 2^16 转为补码"]
    C --> D["创建 2n 行 1 列数组 y"]
    D --> E["按 IQ 交替方式填充 y"]
    E --> F["转换为整型"]
    F --> G["savetxt 按 %d 写入 file_name"]
    G --> H["生成提示消息 msg"]
    H --> I["返回 msg"]
```

- **作者**：戴征坚

### zsa_down

- **功能**：自研信号源发送数据
- **入参**：
  - `s` (Vector)：待下载数据
  - `tobj` (socket.socket)：信号源控制连接对象
  - `ip` (str | None)：频谱仪的 IP
  - `port` (list | None)：频谱仪的发送数据端口 [端口 1, 端口 2]
  - `esg_file` (str | None)：下载波形文件在 ESG 的地址
  - `pc_file` (str | None)：下载波形文件在 PC 机的网络映射地址
  - `down_meth` (int)：1 表示通过以太网直接发送波形文件；0 表示先生成 .txt 文件再加载（较慢）
- **输出**：
  - `msg` (str)：下载说明
- **主要流程**：
  1. 计算数据长度 `n`，先发送 `"OUTP:OFF"` 关闭射频信号；
  2. 判断 `down_meth` 是否为真：为真走 TCP 直发分支，否则走文件下载分支；
  3. TCP 直发分支：`zsa_data2wave` 封装消息，`zsa_tcp_send` 按 `port[0]`、`port[1]` 发送，`d_time = n/30000`；
  4. TCP 直发分支继续发送 `"SET:FILE:IQFRMT 1"` 和带 `d_time` 等待的 `"EMSP:LOAD:WAV:FILE\n"`，消息置为 TCP 下载完成；
  5. 文件下载分支：`zsa_write` 生成 `pc_file`，发送 `"SET:FILE:IQFRMT 0"`，`d_time = n/5000`，发送带 `esg_file` 的 `"LOAD:WAV:FILE"`，消息置为文件下载完成；
  6. 两分支汇合后依次发送 `"SOUR:WVLOAD OFF"`、`"SOUR:WVLOAD ON"`、`"SOUR:POW ALC OFF"`、`"OUTP:ON"`；
  7. 打印 `msg` 并返回。
- **流程图**：

```mermaid
flowchart TD
    A["输入 s, tobj, ip, port, 文件名, down_meth"] --> B["n = len(s)"]
    B --> C["bsp_cmd 发送 OUTP:OFF"]
    C --> D{"down_meth 非 0?"}
    D -- "是" --> E["zsa_data2wave 封装 TCP 消息"]
    E --> F["zsa_tcp_send 按 ip 与端口发送"]
    F --> G["d_time = n / 30000"]
    G --> H["发送 IQFRMT 1 与 EMSP LOAD WAV FILE"]
    H --> I["msg 置为 TCP 下载完成"]
    D -- "否" --> J["zsa_write 生成 pc_file"]
    J --> K["发送 IQFRMT 0"]
    K --> L["d_time = n / 5000"]
    L --> M["发送 LOAD WAV FILE 加 esg_file"]
    M --> N["msg 置为文件下载完成"]
    I --> O["发送 WVLOAD OFF 与 WVLOAD ON"]
    N --> O
    O --> P["发送 SOUR:POW ALC OFF"]
    P --> Q["发送 OUTP:ON"]
    Q --> R["打印 msg"]
    R --> S["返回 msg"]
```

- **作者**：戴征坚

### zsa_samp

- **功能**：自研频谱仪数据采集
- **入参**：
  - `tobj` (socket.socket)：仪表连接对象
  - `psa_file` (str | None)：下载波形文件在 ESG 的地址
  - `pc_file` (str | None)：下载波形文件在 PC 机的网络映射地址
  - `frame` (int)：采数长度（帧），默认 1
  - `d_time` (float)：等待时间 (s)，默认 10
- **输出**：
  - `smp` (Vector)：采集的复信号
- **主要流程**：
  1. 通过 `bsp_cmd` 发送 `"DNLOAD DATA? "`、帧数 `frame` 和 `psa_file`，并以 `d_time` 等待采集完成；
  2. 用 `np.loadtxt(pc_file)` 读取采集文件；
  3. 用第 1 列作为实部、第 2 列作为虚部，合成复信号 `smp`；
  4. 打印采集长度，返回 `smp`。
- **流程图**：

```mermaid
flowchart TD
    A["输入 tobj, psa_file, pc_file, frame, d_time"] --> B["bsp_cmd 发送 DNLOAD DATA 命令"]
    B --> C["np.loadtxt 读取 pc_file"]
    C --> D["第 1 列与第 2 列合成复信号 smp"]
    D --> E["打印信号采集完成与长度"]
    E --> F["返回 smp"]
```

- **作者**：戴征坚
