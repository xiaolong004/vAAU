"""
中射频算法常用工具函数库（非数学和信号处理类）
  作者：杨亮东、戴征坚
  修改说明（V1.0）：时间：2023/9/06:修改人：戴征坚，杨亮东
  修改内容：讨论和定稿V1.0版本，并调试OK
  修改说明（V1.1）：时间：2024/12/06:修改人：戴征坚
  修改内容：消除告警
  修改说明（V1.5）：时间：2025/02/20:修改人：戴征坚
  修改内容：添加了自研仪表的操作
  子函数说明：
  read_mat：读取 matlab 文件格式数据
  write_mat：数据写入 matlab 文件格式
  read_npy：读取储存字典的 npy 文件
  write_npy：将字典保存为 npy 文件
  read_cpu_data：读取 CPU 文件数据
  write_cpu_data：数据写入 CPU 文件
  save_log：存储 python 环境打印内容
  telnet_conn：telnet 连接单板
  bsp_cmd：telnet 发送命令
  zsa_data2wave：将数据封装成 TCP 消息（自研仪表）
  zsa_tcp_send：将 TCP 消息发送（自研仪表）
  zsa_write：将数据写成自研仪表的波形文件 .txt
  zsa_down：自研仪表数据下载
  zsa_samp：自研仪表数据采集
"""

import os
import socket
import sys
import time
from typing import Annotated

import numpy as np
from numpy import ndarray

Vector = Annotated[ndarray, "一维向量"]  # 一维向量类型别名


def read_mat(filepath: str):
    """读取 matlab 文件格式数据。

    Args:
        filepath (str): 保存的数据文件名。

    Returns:
        data (dict): 读取的数据字典。

    Author: 杨亮东
    """
    import scipy.io as scio

    matfile = scio.loadmat(filepath)
    data = dict()
    for key, value in matfile.items():
        if "__" != key[0:2]:
            data[key] = value
    return data


def write_mat(filepath: str, data: dict):
    """数据写入 matlab 文件格式。

    Args:
        filepath (str): 保存的数据文件名。
        data (dict): 待保存数据（字典类型）。

    Returns:
        无（存储的 mat 文件）。

    Author: 杨亮东
    """
    import scipy.io as scio

    scio.savemat(filepath, data)


def read_npy(filepath: str):
    """读取储存字典的 npy 文件（.npy 文件兼容性差，挑 numpy 版本）。

    Args:
        filepath (str): 读取的数据文件名（.npy）。

    Returns:
        data (dict): 读取的数据字典。

    Author: 杨亮东
    """
    fname, _ = os.path.splitext(filepath)
    data = np.load(fname + ".npy", allow_pickle=True).item()
    return data


def write_npy(filepath: str, data: dict):
    """将字典保存为 npy 文件（.npy 文件兼容性差，挑 numpy 版本）。

    Args:
        filepath (str): 保存的数据文件名。
        data (dict): 待保存数据（字典类型）。

    Returns:
        无（存储的 npy 文件）。

    Author: 杨亮东
    """
    fname, _ = os.path.splitext(filepath)
    np.save(fname + ".npy", data)


def read_cpu_data(filepath: str, fmode: str = "small", lbit: int = 16):
    """读取 CPU 文件数据，支持大小端两种格式（默认小端）与数据位宽（默认 16 bit）。

    Args:
        filepath (str): 文件保存路径。
        fmode (str): 大小端模式，默认 "small"（小端）。
        lbit (int): 数据位宽，默认 16 bit。

    Returns:
        data (Vector): 读取的复信号向量；文件不存在时返回 None。

    Author: 戴征坚
    """
    # 文件检查
    if not os.path.exists(filepath):
        print("文件不存在")
        return None
    hex_data = np.fromfile(filepath, dtype="uint8")
    # 反馈信号读取及格式转换（当前仅支持小端模式）
    if fmode != "small":
        raise ValueError("暂不支持！")
    data_i = (hex_data[0::4] * 256 + hex_data[1::4]).astype(np.int32)  # I 路
    data_q = (hex_data[2::4] * 256 + hex_data[3::4]).astype(np.int32)  # Q 路
    offset = np.int32(2**lbit)  # 补码偏移量
    threshold = np.int32(2 ** (lbit - 1))
    idx1, idx2 = data_i >= threshold, data_q >= threshold  # 负数条件
    data_i[idx1] = data_i[idx1] - offset
    data_q[idx2] = data_q[idx2] - offset
    data = (data_i + 1j * data_q).reshape(-1)
    print("CPU数据读取完成！")
    return data


def write_cpu_data(filepath: str, s: Vector, fmode: str = "small", lbit: int = 16):
    """将数据写入 CPU 文件，支持大小端两种格式（默认小端）与数据位宽（默认 16 bit）。

    Args:
        filepath (str): 文件保存路径。
        s (Vector): 输入待存储数据。
        fmode (str): 大小端模式，默认 "small"（小端）。
        lbit (int): 数据位宽，默认 16 bit。

    Returns:
        无（数据文件）。

    Author: 戴征坚
    """
    bit_c = 8  # CPU 的 bit 位宽
    data = np.round(s)
    data_i, data_q = np.real(data), np.imag(data)  # 实部和虚部
    idx = data_i < 0
    data_i[idx] = data_i[idx] + 2**lbit  # 负数用补码
    idx = data_q < 0
    data_q[idx] = data_q[idx] + 2**lbit  # 负数用补码
    data_i_h = np.floor(data_i / 2**bit_c)  # 高字节
    data_i_l = data_i % (2**bit_c)  # 低字节
    data_q_h = np.floor(data_q / 2**bit_c)
    data_q_l = data_q % (2**bit_c)
    if fmode == "small":  # 当前仅支持小端模式
        data_i = data_i_l * 2**bit_c + data_i_h
        data_q = data_q_l * 2**bit_c + data_q_h
    else:
        print("暂不支持！")
        return
    data_down = np.uint32(np.round(data_q * 2**lbit + data_i))  # 32 bit 储存
    with open(filepath, "wb") as fid:  # 输出离线下载数据文件
        fid.write(data_down)
    print("CPU数据写入完成!")


def save_log(logname: str = "TerminalLog.log"):
    """存储 python 环境打印内容（重定向 sys.stdout）。

    Args:
        logname (str): log 存储文件名，默认 "TerminalLog.log"。

    Returns:
        logf (file): 日志文件对象，结束后需要关闭。

    Note:
        1. 在执行该程序前，先备份：oldstdout = sys.stdout
        2. 在文件打印结束后，需要还原：sys.stdout = oldstdout
        3. 最后需要关闭 log 文件

    Author: 杨亮东
    """

    class Logger:
        def __init__(self, logfile):
            self.terminal = sys.stdout
            self.log = logfile

        def write(self, msg):
            self.terminal.write(msg)
            self.log.write(msg)

        def flush(self):
            pass

    if os.path.exists(logname):
        os.remove(logname)
    logf = open(logname, "a", encoding="utf-8")  # 打开日志文件
    sys.stdout = Logger(logf)
    return logf


def telnet_conn(ip: str = "199.33.33.33", port: int = 23, timeout: int = 5):
    """telnet 连接单板。

    Args:
        ip (str): 单板 IP，通常为 "199.33.33.33"。
        port (int): 端口，通常为 23。
        timeout (int): 连接超时等待时间 (s)。

    Returns:
        bsp (socket.socket): 单板链接的 socket 对象。

    Author: 戴征坚
    """
    bsp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bsp.settimeout(timeout)  # 定义 telnet 连接的延迟，单位 s
    try:
        bsp.connect((ip, port))  # telnet 连接单板
        print("成功创建TcpIp连接: " + ip)
        return bsp
    except Exception as e:
        print(e)
        sys.exit("代码退出!")


def bsp_cmd(bsp: socket.socket, cmd: str, delay: float = 0.5, msg_len: int | None = None):
    """telnet 发送命令（有回执才算执行完）。

    Args:
        bsp (socket.socket): 连接对象。
        cmd (str): 命令内容。
        delay (float): 命令等待时间 (s)。
        msg_len (int | None): 接收返回信息长度，None 表示不接收回执。

    Returns:
        msg (str | None): CPU 的消息回执，msg_len 为 None 时为 None。

    Note:
        发送命令后会有回执，但时间长短不确定，必须等缓存器中有回执消息才能取出，否则报错！
        缓存器中的消息必须一次性取完，否则会一直累积！

    Author: 戴征坚
    """
    bsp.send((cmd + "\r").encode())  # byte 形式传输
    time.sleep(delay)
    if msg_len is None:
        msg = None
    else:
        msg = bsp.recv(msg_len).decode(encoding="utf-8", errors="ignore")
    return msg


def zsa_data2wave(s: Vector):
    """将数据转换成 ZSA 仪表的波形数据，并进行以太网数据封包。

    Args:
        s (Vector): 待转换数据。

    Returns:
        tcp_wave (ndarray): 以太网消息封装的波形数据（uint8 向量）。

    Author: 戴征坚
    """
    n = len(s)
    msg_len = 4 + n * 2 * 2  # 总消息长度（单位是字节）：len(IQ)*2 + 4 字节说明
    s_real = np.uint16(np.round(np.real(s)))  # 信号实部转换成 16 bit 补码，注意信号不要溢出
    s_imag = np.uint16(np.round(np.imag(s)))  # 信号虚部转换成 16 bit 补码，注意信号不要溢出
    iq = np.hstack([s_real, s_imag])  # IQ 数据拼接成一个 uint16 向量
    # 将 IQ 数据的大小端倒换，变成网络传输的大小端模式
    h_byte_iq = iq >> 8
    l_byte_iq = iq - (h_byte_iq << 8)
    iq_rev = (l_byte_iq << 8) + h_byte_iq  # 大小端倒换后的 IQ 数据
    # TCP 消息头
    tcp_head = np.zeros(23, np.uint32)  # 消息头为 23 个 uint32 数据长度，固定值
    tcp_head[0] = socket.htonl(8192)  # u32MsgId，固定值
    tcp_head[1] = socket.htonl(msg_len)  # u32MsgLen，消息体数据字节大小
    tcp_head[22] = socket.htonl(n)  # 有效数据长度，代表 n 个 I 和 Q，uint16 类型
    # TCP 消息封装
    l_data = 23 * 4 + n * 2 * 2  # 总数据量
    tcp_wave = np.zeros(l_data, np.ubyte)  # 总的消息包（字节）
    for i in range(23):
        tcp_wave[4 * i + 0] = tcp_head[i] & 0xFF
        tcp_wave[4 * i + 1] = (tcp_head[i] >> 8) & 0xFF
        tcp_wave[4 * i + 2] = (tcp_head[i] >> 16) & 0xFF
        tcp_wave[4 * i + 3] = (tcp_head[i] >> 24) & 0xFF
    tcp_wave[92::2] = iq_rev & 0xFF
    tcp_wave[93::2] = (iq_rev >> 8) & 0xFF
    return tcp_wave


def zsa_tcp_send(tcp_data: ndarray, ip: str, port1: int = 5030, port2: int = 20310):
    """自研信号仪表发送 TCP/IP 数据。

    Args:
        tcp_data (ndarray): 待发送以太网消息包。
        ip (str): 仪表设置的 IP 地址（局域网）。
        port1 (int): 测试端口 1，默认 5030。
        port2 (int): 测试端口 2，默认 20310。

    Returns:
        status (bool): 发送完成返回 True。

    Author: 戴征坚
    """
    tobj = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        tobj.connect((ip, port1))
    except Exception as e:
        print(e)
        try:
            tobj.connect((ip, port2))
        except Exception as e:
            print(e)
            print("socket_connect ERROR")
            sys.exit("代码退出!")
    print("数据发送socket连接 OK")
    tobj.sendall(tcp_data)
    time.sleep(len(tcp_data) / 1e6)  # 按照 1MByte/s 速率等待
    # 等待仪表返回响应，判断仪表是否完整接收到数据
    for i in range(5):
        send_ret = tobj.recv(1024)
        msg_id = int.from_bytes(send_ret[0:4], byteorder="big")
        recv_ret = send_ret[88]
        # 判断消息 ID 和波形文件加载接收消息应答状态
        if 8192 == msg_id:
            if 0 == recv_ret:
                print("TCPIP sendData OK")
                break
        time.sleep(0.5)
    tobj.close()
    return True


def zsa_write(s: Vector, file_name: str):
    """生成自研仪表下载数据文件（.txt）。

    Args:
        s (Vector): 待生成文件的数据。
        file_name (str): 文件的路径和名称。

    Returns:
        msg (str): 生成数据打印消息。

    Author: 戴征坚
    """
    s_real = s.real.round()
    s_imag = s.imag.round()
    idx1 = np.where(s_real < 0)
    idx2 = np.where(s_imag < 0)
    s_real[idx1] = s_real[idx1] + 2**16
    s_imag[idx2] = s_imag[idx2] + 2**16
    y = np.zeros([len(s) * 2, 1])
    y[::2, 0] = s_real
    y[1::2, 0] = s_imag
    y = np.int_(y)
    np.savetxt(file_name, y, fmt="%d")
    msg = "The download data  file has been generated!!"
    return msg


def zsa_down(s: Vector, tobj: socket.socket, ip: str | None = None, port: list | None = None,
             esg_file: str | None = None, pc_file: str | None = None, down_meth: int = 1):
    """自研信号源发送数据。

    Args:
        s (Vector): 待下载数据。
        tobj (socket.socket): 信号源控制连接对象。
        ip (str | None): 频谱仪的 IP。
        port (list | None): 频谱仪的发送数据端口 [端口 1, 端口 2]。
        esg_file (str | None): 下载波形文件在 ESG 的地址。
        pc_file (str | None): 下载波形文件在 PC 机的网络映射地址。
        down_meth (int): 1 表示通过以太网直接发送波形文件；0 表示先生成 .txt 文件再加载（较慢）。

    Returns:
        msg (str): 下载说明。

    Author: 戴征坚
    """
    n = len(s)  # 数据长度
    bsp_cmd(tobj, "OUTP:OFF")  # 先关闭射频信号
    if down_meth:  # 直接通过以太网传输数据，不生成中间文件
        tcp_wave = zsa_data2wave(s)  # 生成 TCP 消息
        zsa_tcp_send(tcp_wave, ip, port[0], port[1])  # 发送消息到仪表
        d_time = n / 30000  # 按照 3 万点每秒进行延迟等待
        # 波形文件 IQ 排列（该指令在 SET:FILE:NUM 1 后适用）：0：IQ 交替排列；1：IQ 同行
        bsp_cmd(tobj, "SET:FILE:IQFRMT 1")
        bsp_cmd(tobj, "EMSP:LOAD:WAV:FILE\n", d_time)
        msg = "采用TCP网络下载波形信号完成！"
    else:  # 采用文件下载波形信号
        zsa_write(s, pc_file)  # 生成数据文件，路径为 PC 机路径
        # 波形文件 IQ 排列（该指令在 SET:FILE:NUM 1 后适用）：0：IQ 交替排列；1：IQ 同行
        bsp_cmd(tobj, "SET:FILE:IQFRMT 0")
        d_time = n / 5000  # 按照 5 千点每秒进行延迟等待
        bsp_cmd(tobj, "LOAD:WAV:FILE " + esg_file, d_time)  # 信号源发送文件波形
        msg = "采用文件下载波形信号完成！"
    bsp_cmd(tobj, "SOUR:WVLOAD OFF")  # 信号关，作为保护操作
    bsp_cmd(tobj, "SOUR:WVLOAD ON")  # 信号开，作为保护操作
    bsp_cmd(tobj, "SOUR:POW ALC " + "OFF")  # ALC 自动电平控制功能关闭
    bsp_cmd(tobj, "OUTP:ON")  # 打开射频信号
    print(msg)
    return msg


def zsa_samp(tobj: socket.socket, psa_file: str | None = None, pc_file: str | None = None,
             frame: int = 1, d_time: float = 10):
    """自研频谱仪数据采集。

    Args:
        tobj (socket.socket): 仪表连接对象。
        psa_file (str | None): 下载波形文件在 ESG 的地址。
        pc_file (str | None): 下载波形文件在 PC 机的网络映射地址。
        frame (int): 采数长度（帧），默认 1。
        d_time (float): 等待时间 (s)，默认 10。

    Returns:
        smp (Vector): 采集的复信号。

    Author: 戴征坚
    """
    bsp_cmd(tobj, "DNLOAD DATA? " + str(frame) + " " + psa_file, d_time)  # 将信号采集成文件
    data = np.loadtxt(pc_file)
    smp = data[:, 0] + 1j * data[:, 1]
    print("信号采集完成，信号长度为： " + str(len(smp)))
    return smp
