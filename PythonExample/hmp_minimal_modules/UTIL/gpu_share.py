"""
GPU 共享与锁管理模块
===============================
本模块提供多进程间共享 GPU 的协调机制，包含两个核心组件：

1. GpuHolder — 与 GPU_Eater 守护进程通信，实现显存的按需占用/释放
2. GpuShareUnit — 基于文件锁的 GPU 互斥访问管理器，支持进程注册和计数

工作流程:
    当多个实验进程需要共享同一张 GPU 时，GpuShareUnit 通过文件锁确保
    每次只有一个进程在 GPU 上运行。同时通过 GpuHolder 与 gpu_eater 守护进程
    通信，在获得 GPU 使用权时通知守护进程释放显存，在释放使用权时让守护进程
    重新占回显存，防止其他进程抢占。
"""
import platform, os, torch, uuid, time, psutil, json, random
from UTIL.network import UnixTcpClientP2P, UnixTcpServerP2P
from atexit import register
from .file_lock import FileLock


def pid_exist(pid_str):
    '''
    检查指定 PID 的进程是否存活

    Args:
        pid_str (str): 进程 ID 的字符串形式

    Returns:
        bool: 进程存在返回 True
    '''
    pid = int(pid_str)
    return psutil.pid_exists(pid)


def read_json(fp):
    '''
    读取 JSON 文件，如果文件不存在或内容损坏则返回空字典

    Args:
        fp (str): 文件路径

    Returns:
        dict: 读取的 JSON 数据（失败时返回空字典 {}）
    '''
    # 如果文件不存在，创建空文件
    if not os.path.exists(fp):
        with open(fp, "w") as f:
            pass
    # 尝试读取，失败则重置为空
    try:
        with open(fp, "r+") as f:
            json_data = json.load(f)
    except:
        json_data = {}
    return json_data


def write_json(fp, buf):
    '''
    将字典写入 JSON 文件

    Args:
        fp (str): 文件路径
        buf (dict): 要写入的字典数据
    '''
    with open(fp, "w") as f:
        json.dump(buf, fp=f)


def create_eater(unix_path):
    '''
    创建 GPU_Eater 守护进程

    启动一个新的 GPU_Eater 子进程，该进程会占用指定 GPU 的显存，
    并通过 Unix Socket 接受外部指令。

    Args:
        unix_path (str): GPU_Eater 的 Unix Socket 路径
    '''
    from .gpu_eater import GPU_Eater
    proc = GPU_Eater(unix_path)
    proc.daemon = True
    proc.start()


class GpuHolder():
    '''
    GPU 持有者（与 GPU_Eater 守护进程的客户端）

    通过 Unix Socket 与 GPU_Eater 守护进程通信，用于协调显存的占用与释放。
    当需要使用 GPU 时通知守护进程释放显存，当不再需要时通知其重新占回。

    Attributes:
        client (UnixTcpClientP2P): Unix Socket 客户端
    '''
    def __init__(self, device) -> None:
        '''
        初始化 GpuHolder，尝试连接 GPU_Eater 守护进程

        如果守护进程尚未启动，则创建新的守护进程并等待其就绪。

        Args:
            device (str): GPU 设备标识，如 "cuda0_party0"
        '''
        unix_path = os.path.expanduser(f'~/HmapTemp/GpuLock/GpuEater_{device}')
        try:
            # 尝试连接已有的 GPU_Eater 守护进程
            self.client = UnixTcpClientP2P(unix_path, obj='str')
            success = self.client.send_and_wait_reply('link')
            print('already have a GpuHolder online')
        except:
            # 连接失败，创建新的守护进程
            assert False
            print('creating GpuHolder')
            create_eater(unix_path)
            time.sleep(3)
            print('creating Finished')
            self.client = UnixTcpClientP2P(unix_path, obj='str')
            success = self.client.send_and_wait_reply('link')
        assert success == 'success'

    def __del__(self):
        '''析构时发送离线通知'''
        if self.client is not None:
            self.client.send_and_wait_reply('offline')
            self.client.__del__()

    def need_gpu(self):
        '''
        需要 GPU：通知守护进程释放显存

        当本进程即将使用 GPU 进行计算时调用，让守护进程清空其显存缓存。
        '''
        ok = self.client.send_and_wait_reply('need_gpu')
        assert ok == 'ok'

    def giveup_gpu(self):
        '''
        放弃 GPU：通知守护进程重新占回显存

        当本进程不再需要使用 GPU 时调用，让守护进程重新占满显存，
        防止其他进程随意使用。
        '''
        ok = self.client.send_and_wait_reply('giveup_gpu')
        assert ok == 'ok'


class GpuShareUnit():
    '''
    GPU 共享单元（基于文件锁的进程间 GPU 互斥管理）

    核心功能：
        1. 通过文件锁实现多进程对同一 GPU 的互斥访问
        2. 通过注册文件记录所有正在使用该 GPU 的进程 PID
        3. 自动清理已退出的僵尸进程记录
        4. 支持通过 GpuHolder 与 GPU_Eater 守护进程协作

    使用方式（with 语句）：
        with GpuShareUnit('0') as gsu:
            # 在此代码块中独占 GPU 0
            ...

    Attributes:
        Flesh (bool): 类级标志，控制是否需要清理僵尸 PID 记录
        device (str): GPU 设备标识
        manual_gpu_ctl (bool): 是否启用手动 GPU 控制
        lock_path (str): 锁文件和注册文件的存储路径
        gpu_party (str): GPU 分区标识
        gpu_lock (FileLock): 文件锁对象
        ensure_gpu_safe (bool): 是否启用 GPU 守护进程安全机制
        pid_str (str): 本进程 PID 的字符串形式
        n_gpu_process_online (int): 当前使用此 GPU 的进程数
        register_file (str): 进程注册 JSON 文件路径
    '''
    flesh = True  # 类级变量，控制是否需要清理已退出的 PID

    def __init__(self, which_gpu, lock_path=None, manual_gpu_ctl=True,
                 gpu_party='', gpu_ensure_safe=False):
        '''
        初始化 GPU 共享单元

        Args:
            which_gpu: GPU 标识，可以是索引号或 "cudaN_partyM" 格式
            lock_path: 锁文件和注册文件的存储路径，默认为 ~/HmapTemp/GpuLock
            manual_gpu_ctl: 是否启用手动 GPU 控制
            gpu_party: GPU 分区标识（如 "cuda0_party0"）
            gpu_ensure_safe: 是否启用 GPU 安全机制（需与 gpu_eater 协同）
        '''
        self.device = which_gpu
        self.manual_gpu_ctl = True
        self.lock_path = lock_path
        self.gpu_party = gpu_party
        self.gpu_lock = None
        self.ensure_gpu_safe = gpu_ensure_safe
        self.pid_str = str(os.getpid())
        self.n_gpu_process_online = 1

        # 如果启用了 GPU 安全机制，创建 GpuHolder 与 gpu_eater 通信
        if self.ensure_gpu_safe:
            assert 'party0' in self.gpu_party
            assert 'cuda' in self.gpu_party
            self.gpu_eater = GpuHolder(device=self.gpu_party)

        if gpu_party == 'off':
            self.manual_gpu_ctl = False

        # 设置默认的文件锁路径
        if self.lock_path is None:
            self.lock_path = os.path.expanduser('~/HmapTemp/GpuLock')
        # 确保路径存在
        if not os.path.exists(self.lock_path):
            os.makedirs(self.lock_path)

        # GPU 分区注册文件路径
        self.register_file = self.lock_path + '/lock_gpu_%s_%s.json' % (
            self.device, self.gpu_party
        )
        # 注册退出处理函数，确保进程退出时自动取消注册
        register(self.__del__)

    def __del__(self):
        '''析构时取消 PID 注册并释放文件锁'''
        if hasattr(self, '_deleted_'):
            return                    # 防止重复退出
        else:
            self._deleted_ = True     # 标记已退出

        try:
            with FileLock(self.register_file + '.lock'):
                self.unregister_pid()
        except:
            pass

        try:
            self.gpu_lock.__exit__(None, None, None)
        except:
            pass

    def __enter__(self):
        '''进入 with 语句时获取 GPU 锁'''
        self.get_gpu_lock()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        '''退出 with 语句时释放 GPU 锁'''
        self.release_gpu_lock()

    def get_gpu_lock(self):
        '''
        获取 GPU 文件锁

        流程：
            1. 在注册文件中登记本进程 PID
            2. 获取文件锁（互斥访问 GPU）
            3. 如果启用了 GPU 安全机制，通知 gpu_eater 释放显存

        注意：此方法是阻塞的，会等待直到获得锁为止。
        '''
        if self.manual_gpu_ctl:
            print('Waiting for GPU %s %s...' % (self.device, self.gpu_party),
                  end='', flush=True)
            # 先注册 PID，统计当前在线进程数
            with FileLock(self.register_file + '.lock'):
                self.n_gpu_process_online = self.register_pid()
            # 获取文件锁（互斥）
            fp = self.lock_path + '/gpu_lock_%s_%s' % (self.device, self.gpu_party)
            self.gpu_lock = FileLock(fp + '.lock')
            self.gpu_lock.__enter__()

            # 如果启用了安全机制，通知 gpu_eater 释放显存
            if self.ensure_gpu_safe:
                self.gpu_eater.need_gpu()

            print('Get GPU, currently shared with %d process!' %
                  self.n_gpu_process_online)

    def release_gpu_lock(self):
        '''
        释放 GPU 文件锁

        流程：
            1. 清空 PyTorch 的 CUDA 缓存
            2. 如果启用了 GPU 安全机制，通知 gpu_eater 重新占回显存
            3. 释放文件锁
        '''
        if self.manual_gpu_ctl:
            torch.cuda.empty_cache()                     # 清空 PyTorch CUDA 缓存
            if self.ensure_gpu_safe:
                self.gpu_eater.giveup_gpu()               # 通知守护进程占回显存
            self.gpu_lock.__exit__(None, None, None)      # 释放文件锁

    def register_pid(self):
        '''
        在注册文件中登记本进程的 PID

        流程：
            1. 读取当前的 PID 注册文件
            2. 偶尔（5%概率或首次）清理已退出的僵尸 PID
            3. 如果本进程尚未注册，添加注册信息
            4. 写回注册文件

        Returns:
            int: 当前使用此 GPU 的进程总数（包括本进程）
        '''
        all_pids = read_json(self.register_file)
        need_write = False

        # 偶尔清理已退出的进程记录
        if GpuShareUnit.flesh or random.random() < 0.05:
            for pid in list(all_pids.keys()):
                if not pid_exist(pid):
                    all_pids.pop(pid)
                    print('removing dead item', pid)
                    need_write = True
            GpuShareUnit.flesh = False

        # 添加本进程的注册信息（如果尚未注册）
        if self.pid_str not in all_pids:
            all_pids[self.pid_str] = {}
            need_write = True

        # 写回注册文件
        if need_write:
            write_json(self.register_file, all_pids)

        return len(all_pids)

    def unregister_pid(self):
        '''
        从注册文件中移除本进程的 PID

        同时清理所有已退出的僵尸 PID 记录。
        '''
        all_pids = read_json(self.register_file)

        # 清理已退出的进程
        for pid in list(all_pids.keys()):
            if not pid_exist(pid):
                all_pids.pop(pid)
                print('removing dead item', pid)

        # 移除本进程的记录
        try:
            all_pids.pop(self.pid_str)
        except:
            pass

        # 写回注册文件
        write_json(self.register_file, all_pids)
