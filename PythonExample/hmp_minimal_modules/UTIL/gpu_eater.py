"""
GPU 显存占用守护进程模块
===============================
本模块提供 GPU 显存的主动占用和释放功能，用于多进程共享 GPU 时的显存管理。

核心组件:
    1. GPU_Eater 类 - 作为一个独立的子进程运行，通过 Unix Socket 监听请求
    2. 支持 hold/release 两种状态：占用显存以防其他进程使用，或在需要时释放
    3. 超过 1 小时无活动自动释放资源
"""
import os, sys, time, re, torch, threading
from multiprocessing import Process
from UTIL.network import UnixTcpServerMultiClient


def validate_path():
    '''
    路径验证和设置

    将工作目录切换到脚本的父目录，并添加到 sys.path 中，
    确保后续导入模块时的路径正确。
    '''
    dir_name = os.path.dirname(__file__)
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) + '/..')
    os.chdir(root_dir_assume)
    sys.path.append(root_dir_assume)


def check_devices_mem():
    '''
    查询所有 GPU 设备的显存使用情况

    通过 nvidia-smi 获取每张 GPU 的总显存和使用量。
    同时考虑 CUDA_VISIBLE_DEVICES 环境变量的过滤效果。

    Returns:
        list[list[str, str]]: 每张 GPU 的 [总显存, 已用量] 列表，
                              受 CUDA_VISIBLE_DEVICES 影响
    '''
    devices_info = os.popen(
        '"/usr/bin/nvidia-smi"'
        + ' --query-gpu=memory.total,memory.used'
        + ' --format=csv,nounits,noheader'
    ).read().strip().split("\n")
    divices_mem_info = [x.split(',') for x in devices_info]
    divices = os.environ.get("CUDA_VISIBLE_DEVICES")
    if divices is None:
        return divices_mem_info
    else:
        device_list = []
        for i in [int(x) for x in divices.split(',')]:
            device_list.append(divices_mem_info[i])
        return device_list


def occupy_device_mem(cuda_device, mem_info, free=1024):
    '''
    占用指定 GPU 设备的显存

    计算可占用的显存量（total - used - free），然后创建一个相应大小的
    torch 张量来占用显存。创建完成后立即释放张量，此时显存虽然被标记为
    已分配但并未被有效使用，可以防止其他进程占用。

    Args:
        cuda_device: GPU 设备索引（用于 cuda:0 格式）
        mem_info: [总显存, 已用量]
        free: 预留的空闲显存量（MB），默认 1024 MB
    '''
    total, used = int(mem_info[0]), int(mem_info[1])
    block_mem = total - used - free
    if block_mem > 0:
        print('Occupy device_{}\'s mem ...'.format(cuda_device))
        x = torch.zeros(
            (256, 1024, block_mem),        # 创建一个连续显存块
            dtype=torch.float32,
            device='cuda:{}'.format(cuda_device)
        )
        del x                               # 立即释放，但 PyTorch 缓存机制会保留显存
        print('Occupy device_{}\'s mem finished'.format(cuda_device))
    else:
        print('Device_{}\'s out of memory'.format(cuda_device))


def occupy_gpus_mem(free=4096):
    '''
    占用所有可见 GPU 的显存

    遍历所有 CUDA_VISIBLE_DEVICES 中的 GPU，每张都分配并释放一个大型张量，
    使得 PyTorch 的内存缓存占满显存，为当前进程预留 GPU 资源。

    Args:
        free: 每张 GPU 上预留的空闲显存量（MB），默认 4096 MB
    '''
    for i, mem_info in enumerate(check_devices_mem()):
        occupy_device_mem(i, mem_info, free)
    print('Occupy all device\'s mem finished')


class GPU_Eater(Process):
    '''
    GPU 显存占用守护进程

    作为一个独立进程运行（不是线程），通过 Unix Domain Socket 提供通信接口，
    接收外部进程的请求来控制 GPU 显存的占用和释放。

    通信协议（字符串指令）:
        - 'link'      : 连接测试，返回 'success'
        - 'need_gpu'  : 释放显存，让出 GPU 给其他进程
        - 'giveup_gpu': 重新占用显存
        - 'offline'   : 断开连接

    空闲超时：如果超过 1 小时没有收到任何请求，自动退出。

    Attributes:
        unix_path (str): Unix Socket 路径
        party (str): 分区标识，格式 "cuda{idx}_party{idx}"
        device (str): CUDA 设备标识，如 'cuda:0'
        previous_req (float): 上一次收到请求的时间戳
        server (UnixTcpServerMultiClient): Unix Socket 服务器
    '''
    def __init__(self, unix_path, party):
        '''
        初始化 GPU_Eater 进程

        Args:
            unix_path: Unix Domain Socket 路径
            party: 分区标识，格式如 "cuda0_party0"

        初始化时自动设置 CUDA_VISIBLE_DEVICES 环境变量以绑定指定 GPU。
        '''
        super(GPU_Eater, self).__init__()
        self.unix_path = unix_path
        self.server = None
        self.party = party
        # 解析分区标识，提取 CUDA 索引和分区索引
        match_res = re.match(pattern=r'cuda(.)_party(.)', string=party)
        cudax, self.party_index = match_res[1], match_res[2]
        assert self.party_index == '0'       # 目前只支持 party 0
        self.device = f'cuda:{cudax}'
        cudax_int = int(cudax)
        # 设置 CUDA 设备可见性，只绑定当前 GPU
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"] = cudax
        self.previous_req = time.time()

    def __del__(self):
        '''析构时关闭 Socket 服务器并终止进程'''
        if self.server is not None:
            self.server.close()
        self.terminate()

    def run_timer(self):
        '''
        空闲超时定时器

        每隔 60 秒检查一次空闲时间。如果超过 3600 秒（1小时）未收到请求，
        则自动退出，释放所有 GPU 资源。
        '''
        while True:
            time.sleep(60)
            delta_time = time.time() - self.previous_req
            print(f'inactive for {delta_time} seconds')
            if delta_time > 3600:
                self.__del__()
                break

    def release_gpu(self):
        '''清空 PyTorch 的 CUDA 缓存，释放显存'''
        torch.cuda.empty_cache()

    def hold_gpu(self):
        '''重新占满 GPU 显存，防止其他进程使用'''
        occupy_gpus_mem(free=2048)

    def on_receive_data(self, data):
        '''
        请求处理回调

        根据收到的字符串指令执行相应操作并返回响应。

        Args:
            data (str): 收到的指令字符串

        Returns:
            str: 操作结果回复
        '''
        print('data incoming')
        if data == 'link':
            self.previous_req = time.time()
            reply = 'success'
        elif data == 'need_gpu':
            self.release_gpu()                       # 释放显存让出 GPU
            self.previous_req = time.time()
            reply = 'ok'
        elif data == 'giveup_gpu':
            self.hold_gpu()                           # 重新占回显存
            self.previous_req = time.time()
            reply = 'ok'
        elif data == 'offline':
            self.previous_req = time.time()
            reply = 'ok'
        else:
            assert False
        print(data)
        return reply

    def run(self):
        '''
        进程主循环

        启动 Unix Socket 服务器，监听来自外部进程的请求。
        同时启动定时器线程检测空闲超时。
        '''
        print('started')
        try:
            os.unlink(self.unix_path)                  # 清理可能残留的 Socket 文件
        except:
            pass
        t = threading.Thread(target=self.run_timer)    # 启动空闲超时检测线程
        t.daemon = True
        t.start()
        self.server = UnixTcpServerMultiClient(self.unix_path, obj='str')
        self.server.on_receive_data = lambda data: self.on_receive_data(data)
        self.server.be_online()                        # 进入事件循环


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='gpu_party')
    parser.add_argument('--party', type=str)
    args = parser.parse_args()
    party = args.party
    unix_path = os.path.expanduser(f'~/HmapTemp/GpuLock/GpuEater_{party}')
    o = GPU_Eater(unix_path, party)
    o.run()
