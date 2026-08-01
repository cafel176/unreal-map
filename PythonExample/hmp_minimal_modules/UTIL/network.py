"""
网络通信工具库（network.py）
=====================================
核心作用：提供进程间 / 机器间通信所需的各种 Socket 封装，涵盖：
  1. 端口查找与分配（避免端口冲突）
  2. UDP 通信（IP 版 + Unix 域套接字版）
  3. TCP 通信（IP 版 + Unix 域套接字版），支持流式分包（StreamingPackageSep 协议）
  4. 消息队列封装（QueueOnTcpServer/Client）

关键协议：StreamingPackageSep
  TCP 是字节流，没有消息边界。本模块定义了一个 EOF 分隔符：
      myEOF = b'\\xaa\\x55\\xaaHMP\\xaa\\x55'   （HMP 专用帧分隔符）
  发送时在数据尾部追加 myEOF，接收时按 myEOF 切分，支持粘包/半包处理。

通信类型对比：
  - IP 版（AF_INET）：跨机器网络通信
  - Unix 版（AF_UNIX）：同机进程间高性能通信
  - UDP：无连接，速度快但有丢包风险
  - TCP：可靠字节流，需处理分包
"""
import socket, threading, pickle, uuid, os, atexit, time, json, psutil
from UTIL.file_lock import FileLock
# 端口分配记录文件路径（所有进程共享，用于记录已占用的端口）
port_finder = os.path.expanduser('~/HmapTemp') + '/PortFinder/find_free_port_no_repeat.json'

def check_pid(pid):        
    """判断指定 pid 的进程是否仍存活"""
    return psutil.pid_exists(pid)

def find_free_port():
    """
    查找一个当前可用的空闲 TCP 端口（不保证长期独占）。

    原理：bind(('', 0)) 让系统自动分配一个空闲端口，再读取它。

    Returns:
        port (int): 可用的端口号
    """
    from contextlib import closing
    with closing(socket.socket(socket.AF_INET, socket.SOCK_STREAM)) as s:
        s.bind(('', 0))
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return s.getsockname()[1]


def find_free_port_no_repeat():
    """
    查找空闲端口（带持久化去重，避免与其他进程重复）。

    通过一个共享 JSON 文件记录"已被占用"的端口及其属主 pid，
    每次分配前检查，分配后登记；进程退出时通过 atexit 释放。

    流程：
        1. 加 FileLock 互斥访问端口记录文件
        2. read(): 读取现有端口占用记录
        3. 循环 find_free_port()，直到找到未登记的端口
        4. 登记新端口（记录时间 + 当前 pid）
        5. write(): 清理已死进程的端口记录，写回文件
        6. 注册 atexit 释放函数，进程退出时删除该端口记录

    Returns:
        new_port (int): 分配到的端口号
        release_fn (callable): 手动释放端口的函数（默认由 atexit 调用）
    """
    fp = port_finder

    def read():
        """读取端口占用记录 JSON 文件"""
        if not os.path.exists(fp):
            with open(fp, "w") as f: pass   # 文件不存在则创建空文件
        try:
            with open(fp, "r+") as f: ports_to_be_taken = json.load(f)
        except:
            ports_to_be_taken = {}
        return ports_to_be_taken
    
    def write(ports_to_be_taken):
        """写回端口记录（先清理已死进程的端口）"""
        # 清理已失效的端口（属主进程已退出）
        for port in list(ports_to_be_taken.keys()):
            if not check_pid(ports_to_be_taken[port]['pid']):
                ports_to_be_taken.pop(port)
                print('removing dead item', port)
        with open(fp, "w") as f:
            json.dump(ports_to_be_taken, fp=f)

    with FileLock(fp+'.lock'):   # 互斥锁：防止多进程同时分配端口冲突
        ports_to_be_taken = read()
        # 反复查找，直到找到未登记的端口
        while True:
            new_port = find_free_port()
            if str(new_port) not in ports_to_be_taken:
                break
            else:
                print('port taken, change another')
        print('find port:', new_port)
        # 登记新端口
        ports_to_be_taken[str(new_port)] = {
            'time': time.time(),
            'pid': os.getpid(),
        } 
        write(ports_to_be_taken)

    # ---- 释放函数：从记录中删除该端口 ----
    def release_fn(port):
        with FileLock(fp+'.lock'):
            ports_to_be_taken = read()
            if str(port) in ports_to_be_taken: 
                ports_to_be_taken.pop(str(port))
            else:
                pass
            write(ports_to_be_taken)
        return release_fn
    
    import atexit
    atexit.register(release_fn, port=new_port)   # 进程退出时自动释放

    return new_port, release_fn


def get_host_ip():
    """
    获取本机在局域网内的 IP 地址。

    原理：通过 UDP 连接一个外网地址（8.8.8.8:80），
    系统会自动为本机选择一个出网网卡，读取其 IP。
    （实际并不发送数据，仅用于让系统选择网卡）

    Returns:
        ip (str): 本机 IP 地址
    """
    ip = None
    try:
        s=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        s.connect(('8.8.8.8',80))  # if fail here, please connect Internet to get IP?
        ip=s.getsockname()[0]
    finally:
        s.close()
    return ip


BUFSIZE = 10485760   # 单个数据报最大缓冲 10MB
DEBUG_NETWORK = False  # 网络调试开关

# ==================== UDP 通信（IP 版） ====================
class UdpServer:
    """
    UDP 服务器（IPv4）。
    无连接通信，接收数据报后可回复最近一个客户端。

    Args:
        ip_port: 绑定地址 (ip, port) 元组
        obj: 数据对象类型，'bytes'=原始字节, 'pickle'=pickle 序列化对象, 'str'=字符串
    """
    def __init__(self, ip_port, obj='bytes') -> None:
        self.ip_port = ip_port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)  # UDP 套接字
        self.server.bind(self.ip_port)                                  # 绑定地址
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')   # 是否用 pickle 反序列化
        self.convert_str = (obj=='str')     # 是否解码为字符串
        return

    def wait_next_dgram(self):
        """阻塞接收下一个 UDP 数据报，并按 obj 类型解码返回"""
        data, self.most_recent_client = self.server.recvfrom(BUFSIZE)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        """向最近一个发送过数据的客户端回复数据"""
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.server.sendto(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        return


class UdpTargetedClient:
    """
    UDP 客户端（IPv4），定向发送到指定服务器。

    Args:
        target_ip_port: 目标服务器地址 (ip, port)
        obj: 数据对象类型（同 UdpServer）
    """
    def __init__(self, target_ip_port, obj='bytes') -> None:
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def send_dgram_to_target(self, data):
        """向目标发送数据报（单向，不等回复）"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_ip_port)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.target_ip_port, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        """发送数据报并阻塞等待服务器回复（请求-响应模式）"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_ip_port)
        data, _ = self.client.recvfrom(BUFSIZE)   # 阻塞等待回复
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.target_ip_port, ' data :', data)
        return data


# ==================== UDP 通信（Unix 域套接字版） ====================
class UnixUdpServer:
    """
    UDP 服务器（Unix 域套接字）。
    用于同机进程间高性能通信，通过文件系统路径标识端点。

    Args:
        unix_path: Unix 套接字文件路径
        obj: 数据对象类型
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)  # Unix UDP
        self.server.bind(self.unix_path)                                # 绑定套接字文件
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def wait_next_dgram(self):
        """阻塞接收下一个数据报"""
        data, self.most_recent_client = self.server.recvfrom(BUFSIZE)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        """向最近客户端回复"""
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.server.sendto(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        os.unlink(self.unix_path)   # 删除套接字文件
        return


class UnixUdpTargetedClient:
    """
    UDP 客户端（Unix 域套接字），绑定本端路径后定向发送。

    Args:
        target_unix_path: 目标服务器套接字路径
        self_unix_path: 本端套接字路径（None 则自动生成唯一路径）
        obj: 数据对象类型
    """
    def __init__(self, target_unix_path, self_unix_path=None, obj='bytes') -> None:
        self.target_unix_path = target_unix_path
        if self_unix_path is not None:
            self.self_unix_path = self_unix_path  
        else:
            # 自动生成唯一本端路径（目标路径 + uuid 后缀）
            self.self_unix_path = target_unix_path+'_client_'+uuid.uuid1().hex[:5]
        self.client = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        self.client.bind(self.self_unix_path)   # 绑定本端地址
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        return

    def send_dgram_to_target(self, data):
        """向目标发送数据报"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_unix_path)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.target_unix_path, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        """发送并等待回复"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.client.sendto(data, self.target_unix_path)
        data, _ = self.client.recvfrom(BUFSIZE)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.target_unix_path, ' data :', data)
        return data
    
    def __del__(self):
        self.client.close()
        os.unlink(self.self_unix_path)
        return


# ==================== 流式分包协议（TCP 专用） ====================
class StreamingPackageSep:
    """
    流式数据分包器（Fox-Protocol）。

    解决 TCP 字节流无消息边界的问题：通过一个自定义 EOF 分隔符
    在字节流中标识消息边界，支持粘包（一次收到多帧）和半包（一帧分多次收）。

    EOF 分隔符：
        myEOF = b'\\xaa\\x55\\xaaHMP\\xaa\\x55'   (HMP 专用帧标记)

    发送：数据 + myEOF 追加发送
    接收：按 myEOF 切分字节流，重组出完整的帧列表

    内部缓冲：
        self.buff (list): 以 b'' 分隔的"未完成帧"缓冲。
            长度为 1 = 只有半帧；长度 >= 2 = 有完整帧可取出。
    """
    def __init__(self):
        self.buff = [b'']                                    # 帧缓冲（列表末位为正在接收的帧）
        self.myEOF = b'\xaa\x55\xaaHMP\xaa\x55'               # 帧分隔符

    def lower_send(self, data, connection):
        """发送一帧数据：在尾部追加 EOF 分隔符后发送"""
        if DEBUG_NETWORK: assert self.myEOF not in data, 'This is (almost) not possible!'
        data = data + self.myEOF
        if DEBUG_NETWORK: print('data length:', len(data))
        connection.send(data)

    def lowest_recv(self, connection):
        """
        底层接收：从 TCP 连接读取字节流，按 EOF 切分并重组帧。

        流程：
            1. recv 一段原始字节
            2. 用 myEOF 切分该段
            3. 若切分结果只有 1 段（无 EOF），说明是半包，追加到当前缓冲帧
            4. 若有多个段，逐段拼到缓冲，每遇到 EOF 就开启新帧
            5. 当 buff 长度 >= 2 时，取出所有完整帧返回

        Args:
            connection: TCP 连接对象

        Returns:
            buff_list (list): 本次收到的完整帧列表（每帧是不含 EOF 的原始字节）
        """
        while True:
            recvData = connection.recv(BUFSIZE)
            split_res = recvData.split(self.myEOF)   # 用 EOF 切分
            assert len(split_res) != 0
            if len(split_res) == 1:
                # 没有 EOF：半包，直接贴到当前帧末尾
                self.buff[-1] = self.buff[-1] + split_res[0]
                if self.myEOF in self.buff[-1]: self.handle_flag_breakdown()   # 补全后恰好完整
            else:
                n_split = len(split_res)
                for i, r in enumerate(split_res):
                    self.buff[-1] = self.buff[-1] + r   # 追加到当前帧
                    if i == 0 and (self.myEOF in self.buff[-1]): 
                        # 第一次追加后，在已修复的数据断面上发现 EOF
                        self.handle_flag_breakdown()
                    if i != n_split-1: 
                        # 非最后一段：EOF 处，开启新帧
                        self.buff.append(b'')
                    else:  
                        # 最后一段
                        if r == b'': continue
            if len(self.buff)>=2:
                # 有完整帧：取出所有除最后一个"半帧"外的完整帧
                buff_list = self.buff[:-1]  
                self.buff = self.buff[-1:]
                return buff_list

    # Fox-Protocal
    def lower_recv(self, connection, expect_single=True):
        """
        接收接口（可期望单帧或多帧）。

        Args:
            connection: TCP 连接
            expect_single: True 则断言只收到一帧并返回该帧；False 返回帧列表

        Returns:
            (data, connection) 或 (buff_list, connection)
        """
        buff_list = self.lowest_recv(connection)
        if expect_single:
            assert len(buff_list) == 1, ('一次拿到了多帧数据, 但expect_single=True, 触发错误.', buff_list)
            return buff_list[0], connection
        else:
            return buff_list, connection

    def handle_flag_breakdown(self):
        """
        处理"某段数据中恰好包含一个 EOF"的边界情况：
        将该帧在 EOF 处切开，EOF 前保留为本帧，EOF 后开启新帧。
        """
        split_ = self.buff[-1].split(self.myEOF)
        assert len(split_)==2
        self.buff[-1] = split_[0]
        # 开启新帧并放入 EOF 之后的部分
        self.buff.append(b'')
        self.buff[-1] = split_[1]
        return


# ==================== TCP 通信（Unix 域套接字版） ====================
class UnixTcpServerP2P(StreamingPackageSep):
    """
    TCP 服务器（Unix 域套接字），单客户端点对点模式。

    Args:
        unix_path: Unix 套接字文件路径
        obj: 数据对象类型
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        super().__init__()
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)  # Unix TCP
        self.server.bind(self.unix_path)
        self.server.listen()                       # 进入监听状态
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        atexit.register(self.__del__)              # 退出时清理

    def accept_conn(self):
        """接受一个连接并返回连接对象（不更新 most_recent_client）"""
        conn, _  = self.server.accept()
        return conn

    def wait_next_dgram(self):
        """接受连接（若未建立），阻塞接收一帧数据"""
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data, self.most_recent_client = self.lower_recv(self.most_recent_client)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def reply_last_client(self, data):
        """向最近客户端回复一帧"""
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.lower_send(data, self.most_recent_client)
        return

    def __del__(self):
        self.server.close()
        try: os.unlink(self.unix_path)
        except: pass
        return


class UnixTcpServerMultiClient(StreamingPackageSep):
    """
    TCP 服务器（Unix 域套接字），支持多客户端并发。

    通过为每个客户端启动一个独立线程（serve_clients）实现并发处理。
    每个客户端线程循环：接收 → 调用 on_receive_data 回调 → 回复。

    Args:
        unix_path: Unix 套接字文件路径
        obj: 数据对象类型
    """
    def __init__(self, unix_path, obj='bytes') -> None:
        super().__init__()
        try: os.makedirs(os.path.dirname(unix_path))
        except: pass
        self.unix_path = unix_path
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.unix_path)
        self.server.listen()
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.on_receive_data = lambda data: data   # 数据处理器（默认原样返回）
        atexit.register(self.__del__)

    def serve_clients(self, most_recent_client):
        """
        单个客户端的服务线程主循环。

        循环处理该客户端的请求：
            接收 → 解码 → on_receive_data(data) 处理 → 编码回复
            收到 'offline' 消息则退出该线程

        Args:
            most_recent_client: 已接受的客户端连接对象
        """
        while True:
            data, most_recent_client = self.lower_recv(most_recent_client)
            if self.convert_str: data = data.decode('utf8')
            if self.use_pickle: data = pickle.loads(data)
            reply = self.on_receive_data(data)          # 调用用户处理器
            if self.use_pickle: reply = pickle.dumps(reply)
            if self.convert_str: reply = bytes(reply, encoding='utf8')
            self.lower_send(reply, most_recent_client)  # 回复
            if data == 'offline': break                 # 客户端下线

    def be_online(self):
        """主循环：持续接受客户端连接，并为每个客户端启动服务线程"""
        while True:
            most_recent_client, _ = self.server.accept()
            t = threading.Thread(target=self.serve_clients, args=(most_recent_client, ))
            t.daemon = True
            t.start()

    def __del__(self):
        self.server.close()
        try: os.unlink(self.unix_path)
        except: pass
        return


class UnixTcpClientP2P(StreamingPackageSep):
    """
    TCP 客户端（Unix 域套接字），点对点模式。

    Args:
        target_unix_path: 目标服务器套接字路径
        self_unix_path: 本端路径（None 自动生成）
        obj: 数据对象类型
    """
    def __init__(self, target_unix_path, self_unix_path=None, obj='bytes') -> None:
        super().__init__()
        self.target_unix_path = target_unix_path
        if self_unix_path is not None:
            self.self_unix_path = self_unix_path  
        else:
            self.self_unix_path = target_unix_path+'_client_'+uuid.uuid1().hex[:5]
        self.client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.client.bind(self.self_unix_path)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.connected = False
        atexit.register(self.__del__)

    def send_dgram_to_target(self, data):
        """连接（首次）并向目标发送一帧"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_unix_path); self.connected = True
        self.lower_send(data, self.client)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', data)
        return

    def send_and_wait_reply(self, data):
        """发送一帧并等待服务器回复"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_unix_path); self.connected = True
        self.lower_send(data, self.client)
        data, _ = self.lower_recv(self.client)   # 阻塞等待回复
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def __del__(self):
        self.client.close()
        os.unlink(self.self_unix_path)
        return


# ==================== TCP 通信（IP 版） ====================
class TcpServerP2P(StreamingPackageSep):
    """
    TCP 服务器（IPv4），点对点模式。

    Args:
        ip_port: 绑定地址 (ip, port)
        obj: 数据对象类型
    """
    def __init__(self, ip_port, obj='bytes') -> None:
        super().__init__()
        self.ip_port = ip_port
        self.server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server.bind(self.ip_port)
        self.server.listen()
        self.most_recent_client = None
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        atexit.register(self.__del__)

    def accept_conn(self):
        """接受一个连接"""
        conn, _  = self.server.accept()
        return conn

    def manual_wait_connection(self):
        """确保已接受至少一个客户端连接（供手动调用）"""
        if self.most_recent_client is None: 
            self.most_recent_client, _ = self.server.accept()
        return

    def wait_next_dgram(self):
        """接受连接（若未建立），阻塞接收一帧"""
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data, self.most_recent_client = self.lower_recv(self.most_recent_client)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data :', data)
        return data

    def wait_multi_dgrams(self):
        """阻塞接收，可能一次返回多帧数据（expect_single=False）"""
        if self.most_recent_client is None: self.most_recent_client, _ = self.server.accept()
        data_list, self.most_recent_client = self.lower_recv(self.most_recent_client, expect_single=False)
        if DEBUG_NETWORK: print('self.most_recent_client',self.most_recent_client)
        if self.convert_str: data_list = [data.decode('utf8') for data in data_list]
        if self.use_pickle: data_list = [pickle.loads(data) for data in data_list]
        if DEBUG_NETWORK: print('recv from :', self.most_recent_client, ' data_list :', data_list)
        return data_list

    def reply_last_client(self, data):
        """向最近客户端回复"""
        assert self.most_recent_client is not None
        if DEBUG_NETWORK: print('reply_last_client :', self.most_recent_client, ' data :', data)
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        self.lower_send(data, self.most_recent_client)
        return

    def __del__(self):
        self.close()
        return

    def close(self):
        self.server.close()


class TcpClientP2P(StreamingPackageSep):
    """
    TCP 客户端（IPv4），点对点模式。

    Args:
        target_ip_port: 目标服务器 (ip, port)
        self_ip_port: 本端端口（预留参数，实际未使用）
        obj: 数据对象类型
    """
    def __init__(self, target_ip_port, self_ip_port=None, obj='bytes') -> None:
        super().__init__()
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.use_pickle = (obj=='pickle')
        self.convert_str = (obj=='str')
        self.connected = False
        atexit.register(self.__del__)

    def send_dgram_to_target(self, data):
        """连接（首次）并向目标发送一帧"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        self.lower_send(data, self.client)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', data)
        return

    def manual_connect(self):
        """手动建立连接"""
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True

    def send_and_wait_reply(self, data):
        """发送一帧并等待回复"""
        if self.use_pickle: data = pickle.dumps(data)
        if self.convert_str: data = bytes(data, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        self.lower_send(data, self.client)
        data, _ = self.lower_recv(self.client)
        if self.convert_str: data = data.decode('utf8')
        if self.use_pickle: data = pickle.loads(data)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', data)
        return data

    def __del__(self):
        self.close()
        return

    def close(self):
        self.client.close()


# ==================== TCP 客户端（带 LZ4 压缩 + 日志） ====================
class TcpClientP2PWithCompress(StreamingPackageSep):
    """
    TCP 客户端（IPv4），带 LZ4 压缩传输和通信日志记录。

    在 TcpClientP2P 基础上增加：
        1. 发送前 LZ4 压缩（减小网络传输量）
        2. 接收后 LZ4 解压（自动适配解压尺寸）
        3. 将所有收发消息记录为 JSON 日志（便于调试/回放）

    Args:
        target_ip_port: 目标服务器 (ip, port)
        self_ip_port: 本端端口（预留）
        obj: 数据对象类型（仅支持 'bytes' 或 'pickle'）
    """
    LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'network_logs')

    def __init__(self, target_ip_port, self_ip_port=None, obj='bytes') -> None:
        import lz4.block as lz4block
        self.lz4block = lz4block
        self.try_decom_usize = 255          # 初始解压尺寸猜测值
        super().__init__()
        self.target_ip_port = target_ip_port
        self.client = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.use_pickle = (obj=='pickle')
        assert not (obj=='str')             # 压缩版不支持字符串模式
        self.connected = False
        self._log_file = None
        self._log_entries = []              # 缓存所有日志条目，close时统一写入JSON数组
        atexit.register(self.__del__)

    def decompress(self, data):
        """
        LZ4 解压（自动尝试解压尺寸）。

        LZ4 解压需要知道原始未压缩大小。由于压缩时不保存尺寸，
        这里从小的猜测值开始递增尝试，直到解压成功或超过上限。

        Args:
            data: LZ4 压缩后的字节

        Returns:
            decompressed (bytes): 解压后的原始字节
        """
        while True:
            try:
                decompressed = self.lz4block.decompress(data, uncompressed_size=self.try_decom_usize)
                return decompressed
            except:
                self.try_decom_usize *= 2          # 加倍猜测尺寸重试
                if self.try_decom_usize > 10485760:  # 超过 10MB 则失败
                    assert False, "compression failure"
        return None

    def compress(self, data):
        """LZ4 压缩数据（不存储原始尺寸）"""
        compressed = self.lz4block.compress(data, store_size=False)
        return compressed

    def _write_log(self, tag, msg):
        """
        写入一条通信日志。

        将消息按 JSON 格式（自动解析 bytes/字符串为对象）追加到日志文件。

        Args:
            tag: 日志类型（'CONNECT'/'SEND'/'RECV'/'CLOSE'）
            msg: 消息内容
        """
        if self._log_file is None:
            return
        import json
        ts = time.strftime('%H:%M:%S', time.localtime())
        try:
            # 自动解析：bytes→json字符串，字符串→json对象
            if isinstance(msg, bytes):
                msg_str = msg.decode('utf-8', errors='replace')
            else:
                msg_str = str(msg)
            
            # 尝试解析为 JSON 对象（去掉 b'' 前缀后）
            if isinstance(msg, (bytes, str)):
                stripped = msg_str.strip()
                if stripped.startswith("b'") or stripped.startswith('b"'):
                    stripped = stripped[2:-1]   # 去掉 b'...'
                try:
                    msg_parsed = json.loads(stripped)
                    entry_data = msg_parsed      # 存为真正的 JSON 对象/数组
                except (json.JSONDecodeError, ValueError):
                    entry_data = msg_str          # 解析失败保留原始字符串
            else:
                entry_data = msg
            
            entry = {"time": ts, "type": tag, "data": entry_data}
            self._log_entries.append(entry)

            # 追加模式：每次重写整个文件保证合法 JSON
            self._log_file.seek(0)
            self._log_file.truncate()
            json.dump(self._log_entries, self._log_file, ensure_ascii=False, default=str)
            self._log_file.flush()
        except Exception:
            pass

    def send_dgram_to_target(self, data):
        """连接并压缩发送一帧（单向）"""
        if self.use_pickle: data_pickle = pickle.dumps(data)
        else: data_pickle = data
        raw = bytes(data_pickle, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        compressed = self.compress(raw)             # 压缩
        self.lower_send(compressed, self.client)    # 发送
        self._write_log('SEND', data)
        if DEBUG_NETWORK: print('send_targeted_dgram :', self.client, ' data :', compressed)
        return

    def manual_connect(self):
        """建立连接并创建日志文件"""
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        os.makedirs(self.LOG_DIR, exist_ok=True)
        ts = time.strftime('%Y%m%d_%H%M%S', time.localtime())
        log_path = os.path.join(self.LOG_DIR, f'{ts}.json')
        self._log_file = open(log_path, 'w', encoding='utf-8')
        self._write_log('CONNECT', f'connected to {self.target_ip_port}')

    def send_and_wait_reply(self, data):
        """压缩发送一帧并解压等待回复"""
        if self.use_pickle: data_pickle = pickle.dumps(data)
        else: data_pickle = data
        raw = bytes(data_pickle, encoding='utf8')
        if not self.connected: self.client.connect(self.target_ip_port); self.connected = True
        compressed = self.compress(raw)
        self.lower_send(compressed, self.client)
        self._write_log('SEND', data)
        recv_compressed, _ = self.lower_recv(self.client)   # 收压缩回复
        recv_raw = self.decompress(recv_compressed)          # 解压
        if self.use_pickle: reply = pickle.loads(recv_raw)
        else: reply = recv_raw
        self._write_log('RECV', reply)
        if DEBUG_NETWORK: print('get_reply :', self.client, ' data :', reply)
        return reply

    def __del__(self):
        self.close()
        return

    def close(self):
        """关闭连接并写入最终日志文件"""
        self.client.close()
        if self._log_file is not None:
            try:
                import json
                self._write_log('CLOSE', 'connection closed')
                # 最终输出：seek到开头，美化格式写入
                self._log_file.seek(0)
                self._log_file.truncate()
                json.dump(self._log_entries, self._log_file, ensure_ascii=False, default=str, indent=2)
                self._log_file.write('\n')
                self._log_file.close()
            except Exception:
                pass
            self._log_file = None


# ==================== 消息队列封装 ====================
class QueueOnTcpClient():
    """
    TCP 消息队列客户端（基于 TcpClientP2P，字符串模式）。

    提供简单的 send_str 接口发送字符串消息。

    Args:
        ip: 服务器地址字符串 "IP:PORT"
    """
    def __init__(self, ip):
        TCP_IP, TCP_PORT = ip.split(':')
        TCP_PORT = int(TCP_PORT)
        ip_port = (TCP_IP, TCP_PORT)
        self.tcpClientP2P = TcpClientP2P(ip_port, obj='str')   # 字符串模式 TCP 客户端
        self.tcpClientP2P.manual_connect()                     # 立即连接

    def send_str(self, b_msg):
        """发送一条字符串消息"""
        self.tcpClientP2P.send_dgram_to_target(b_msg)

    def close(self):
        self.tcpClientP2P.close()

    def __del__(self):
        self.close()


class QueueOnTcpServer():
    """
    TCP 消息队列服务器（基于 TcpServerP2P，字符串模式）。

    支持两种消费方式：
        1. set_handler(handler): 每个接收到的数据直接交给 handler 处理
        2. get_queue(): 返回一个 queue.Queue，接收的数据放入队列

    Args:
        ip_port: 绑定地址 (ip, port)
    """
    def __init__(self, ip_port):
        from UTIL.network import TcpServerP2P
        self.tcpServerP2P = TcpServerP2P(ip_port, obj='str')
        self.handler = None
        self.queue = None
        self.buff = ['']

    def wait_connection(self):
        """等待客户端连接，并启动后台监听线程"""
        self.tcpServerP2P.manual_wait_connection()
        t = threading.Thread(target=self.listening_thread)
        t.daemon = True
        t.start()

    def listening_thread(self):
        """监听线程：持续接收数据并分发到 handler 或 queue"""
        while True:
            buff_list = self.tcpServerP2P.wait_multi_dgrams()   # 接收（可能多帧）
            if self.handler is not None: 
                self.handler(buff_list)                          # 交给 handler
            if self.queue is not None: 
                self.queue.put(buff_list)                        # 放入队列

    def set_handler(self, handler):
        """设置数据处理回调"""
        self.handler = handler

    def get_queue(self):
        """创建一个 queue.Queue 并返回（接收的数据放入该队列）"""
        import queue
        self.queue = queue.Queue()
        return self.queue

    def recv(self):
        return

    def close(self):
        self.tcpServerP2P.close()

    def __del__(self):
        self.close()
