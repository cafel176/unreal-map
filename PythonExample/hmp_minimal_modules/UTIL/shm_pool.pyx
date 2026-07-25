"""
基于共享内存的高效并行执行进程池模块（仅 Linux）
===============================
作者: Fu Qingxu, CASIA

本模块提供基于共享内存（Shared Memory）的高效并行计算框架，与 Ray 类似但：
    1. 针对单机场景优化，使用共享内存传输数据
    2. 针对 numpy ndarray 进行了专门优化（避免序列化/反序列化大数组）
    3. 使用信号量（Semaphore）进行进程间同步
    4. 速度更快，延迟更低

核心组件:
    1. SmartPool - 主进程池管理器，负责任务分发和结果收集
    2. SuperProc - 工作子进程，通过共享内存接收任务并执行
    3. ndarray_indicator - numpy 数组的共享内存指示器，避免大数据拷贝

数据流:
    主进程 -> 序列化 -> 写入共享内存 -> 子进程读取共享内存 -> 反序列化 -> 执行 -> 写入结果 -> 主进程读取

兼容性:
    如果系统不是 Linux，自动回退到 win_pool（基于 Pipe 的跨平台方案）。
"""
import time, pickle, platform, setproctitle, numpy, copy, traceback
from multiprocessing import Process, RawValue, Semaphore
from multiprocessing import shared_memory
from .hmp_daemon import kill_process_and_its_children
from ctypes import c_bool, c_uint32
from sys import stdout

# 共享内存缓冲区的总大小（10 MB），用于参数传输
SHARE_BUF_SIZE = 10485760           # 10 MB for parameter buffer
# 非 numpy 内容的缓冲区大小上限（0.5 MB）
REGULAR_BUF_SIZE = 500000           # The non-numpy content max buffer size

# 子进程状态信号量定义
TRAFFIC_LIGHT_ERROR = 2              # 子进程出错
TRAFFIC_LIGHT_CHILD_BUSY = 1         # 子进程正在工作
TRAFFIC_LIGHT_CHILD_FREE = 0         # 子进程空闲


class ChildExitException(Exception):
    '''子进程异常退出时抛出的自定义异常'''
    pass


def print_red(*kw, **kargs):
    '''打印红色文本'''
    print("\033[1;31m", *kw, "\033[0m", **kargs)


def print_green(*kw, **kargs):
    '''打印绿色文本'''
    print("\033[1;32m", *kw, "\033[0m", **kargs)


if not stdout.isatty():
    # 如果 stdout 不是终端（如重定向到文件），则取消颜色
    print_green = print_red = print


class ndarray_indicator():
    '''
    numpy 数组在共享内存中的元数据指示器

    当 numpy 数组被写入共享内存后，实际数据存储在共享内存中，
    而描述信息（形状、数据类型、在共享内存中的偏移量）用此类表示。

    这样在跨进程传输时，只需传输这个轻量级的指示器对象，
    而无需复制整个数组的原始数据。

    Attributes:
        shape (tuple): 数组形状
        dtype: 数组数据类型
        shm_start (int): 在共享内存中的起始偏移（字节）
        shm_end (int): 在共享内存中的结束偏移（字节）
        count (int): 元素总数
    '''
    def __init__(self, shape, dtype, shm_start, shm_end):
        self.shape = shape
        self.dtype = dtype
        self.shm_start = shm_start
        self.shm_end = shm_end
        self.count = (self.shm_end - self.shm_start) // self.dtype.itemsize


def convert_ndarray(numpy_ndarray, shm_pointer, shm):
    '''
    将 numpy 数组写入共享内存，返回元数据指示器

    在共享内存的指定偏移位置写入 numpy 数组的原始数据，
    然后返回对应的 ndarray_indicator 指示器对象。
    指示器对象比原始数组小得多，可以在后续的 pickle 序列化中高效传输。

    Args:
        numpy_ndarray: 要写入共享内存的 numpy 数组
        shm_pointer: 共享内存中的当前写入偏移
        shm: 共享内存缓冲区对象

    Returns:
        tuple: (ndarray_indicator, 新的共享内存偏移)
    '''
    nbyte = numpy_ndarray.nbytes
    shape = numpy_ndarray.shape
    dtype = numpy_ndarray.dtype
    assert shm_pointer + nbyte < SHARE_BUF_SIZE, (
        'share memory overflow, need at least %d, yet only have %d' %
        (shm_pointer + nbyte, SHARE_BUF_SIZE)
    )
    # 在共享内存中创建一个 numpy 数组视图
    shm_array_object = numpy.ndarray(
        shape, dtype=dtype,
        buffer=shm[shm_pointer:shm_pointer + nbyte]
    )
    shm_array_object[:] = numpy_ndarray[:]  # 复制数据到共享内存
    NID = ndarray_indicator(shape, dtype, shm_pointer, shm_pointer + nbyte)
    shm_pointer = shm_pointer + nbyte
    return NID, shm_pointer


def deepin(obj, shm, shm_pointer):
    '''
    递归遍历容器对象，将其中大的 numpy 数组写入共享内存

    遍历列表、字典或 object 类型的 numpy 数组，将其中大于 64 字节的
    numpy 数组提取出来写入共享内存，并用 ndarray_indicator 替换。

    Args:
        obj: 容器对象（list/dict/object-dtype ndarray）
        shm: 共享内存缓冲区
        shm_pointer: 当前共享内存写入偏移

    Returns:
        int: 新的共享内存写入偏移
    '''
    if isinstance(obj, list):
        iterator_ = enumerate(obj)
    elif isinstance(obj, dict):
        iterator_ = obj.items()
    elif isinstance(obj, numpy.ndarray) and obj.dtype == 'object':
        iterator_ = enumerate(obj)
    else:
        assert not isinstance(obj, tuple)
        return shm_pointer

    for k, v in iterator_:
        if isinstance(v, (list, dict)) and len(v) > 0:
            shm_pointer = deepin(v, shm, shm_pointer)
        elif isinstance(v, tuple):
            item2 = list(v)
            shm_pointer = deepin(item2, shm, shm_pointer)
            obj[k] = tuple(item2)
        elif isinstance(v, numpy.ndarray) and len(v) > 0:
            if v.dtype == 'object':
                shm_pointer = deepin(v, shm, shm_pointer)
            elif v.nbytes < 64:
                pass  # 小数组不优化，直接 pickle
            else:
                NID, shm_pointer = convert_ndarray(v, shm_pointer, shm)
                obj[k] = NID         # 用轻量级指示器替换原数组
        else:
            continue
    return shm_pointer


def opti_numpy_object(obj, shm, shm_pointer=REGULAR_BUF_SIZE):
    '''
    优化对象中的 numpy 数组：将大数组写入共享内存

    对对象中的 numpy 数组进行共享内存优化处理，大数组被写入共享内存
    并用 ndarray_indicator 替换。写入偏移从 REGULAR_BUF_SIZE 开始，
    预留前 REGULAR_BUF_SIZE 字节用于存储序列化的小对象。

    Args:
        obj: 待优化的对象
        shm: 共享内存缓冲区
        shm_pointer: 共享内存写入起始偏移

    Returns:
        tuple: (优化后的对象, 最终写入偏移)
    '''
    shm_pointer_terminal = deepin(obj, shm, shm_pointer)
    return obj, shm_pointer_terminal


def reverse_deepin(obj, shm):
    '''
    deepin 的逆操作：将 ndarray_indicator 还原为 numpy 数组

    递归遍历容器对象，将所有 ndarray_indicator 替换回从共享内存读取的
    实际 numpy 数组。

    Args:
        obj: 容器对象
        shm: 共享内存缓冲区
    '''
    if isinstance(obj, list):
        iterator_ = enumerate(obj)
    elif isinstance(obj, dict):
        iterator_ = obj.items()
    elif isinstance(obj, numpy.ndarray) and obj.dtype == 'object':
        iterator_ = enumerate(obj)
    else:
        return

    for k, v in iterator_:
        if isinstance(v, (list, dict)) and len(v) > 0:
            reverse_deepin(v, shm)
        if isinstance(v, numpy.ndarray) and v.dtype == 'object' and len(v) > 0:
            reverse_deepin(v, shm)
        elif isinstance(v, tuple):
            item2 = list(v)
            reverse_deepin(item2, shm)
            obj[k] = tuple(item2)
        elif isinstance(v, ndarray_indicator):
            # 从共享内存中恢复 numpy 数组
            obj[k] = numpy.frombuffer(
                shm, dtype=v.dtype, offset=v.shm_start, count=v.count
            ).reshape(v.shape)
    return


def reverse_opti_numpy_object(obj, shm):
    '''
    opti_numpy_object 的逆操作：从共享内存恢复 numpy 数组

    Args:
        obj: 包含 ndarray_indicator 的对象
        shm: 共享内存缓冲区

    Returns:
        恢复后的对象（所有 ndarray_indicator 被替换为实际的 numpy 数组）
    '''
    reverse_deepin(obj, shm)
    return obj


class SuperProc(Process):
    '''
    工作子进程（基于共享内存的高效分布式工作进程）

    通过共享内存和信号量与主进程通信，执行目标任务并返回结果。
    通信流程：
        1. 等待 sem_push 信号量释放（主进程发送了任务）
        2. 从共享内存读取 pickle 序列化的任务
        3. 还原 numpy 数组（从共享内存中的指示器恢复）
        4. 执行目标任务
        5. 将结果写入共享内存（numpy 数组优化）
        6. 释放 sem_pull 信号量通知主进程

    Attributes:
        shared_memory: 共享内存对象
        shared_memory_io_buffer: 共享内存的字节缓冲区视图
        shared_memory_io_buffer_len_indicator: 缓冲区长度指示器
        shared_memory_traffic_light: 交通灯状态指示器
        buf_size_limit: 缓冲区大小限制
        local_seed: 本地随机种子
        index: 子进程索引
        sem_push: 推送信号量（主进程->子进程）
        sem_pull: 拉取信号量（子进程->主进程）
        target_tracker: 已添加的目标对象名称列表
    '''
    def __init__(self, index, smib, smiobli, smtl, buf_size_limit,
                 base_seed, sem_push, sem_pull):
        '''
        初始化工作子进程

        Args:
            index: 子进程索引
            smib: 共享内存句柄
            smiobli: 缓冲区长度指示器
            smtl: 交通灯状态指示器
            buf_size_limit: 缓冲区大小限制
            base_seed: 基础随机种子
            sem_push: 推送信号量（主进程 -> 子进程）
            sem_pull: 拉取信号量（子进程 -> 主进程）
        '''
        super(SuperProc, self).__init__()
        self.shared_memory = smib
        self.shared_memory_io_buffer = smib.buf
        self.shared_memory_io_buffer_len_indicator = smiobli
        self.shared_memory_traffic_light = smtl
        self.buf_size_limit = buf_size_limit
        self.local_seed = index + base_seed
        self.index = index
        self.sem_push = sem_push
        self.sem_pull = sem_pull
        self.target_tracker = []

    def __del__(self):
        '''析构时关闭共享内存并释放子进程'''
        if hasattr(self, '_deleted_'):
            return          # 避免重复退出
        else:
            self._deleted_ = True

        self.shared_memory.close()
        # 清理目标对象，触发 GC
        for target_name in self.target_tracker:
            setattr(self, target_name, None)

        # 强制终止所有子进程
        try:
            kill_process_and_its_children(self)
        except Exception as e:
            print_red('[shm_pool]: error occur when kill_process_and_its_children:\n', e)

    def automatic_generation(self, name, gen_fn, *arg):
        '''
        自动生成并设置子进程的属性

        调用 gen_fn 创建一个对象，以 name 为属性名存储。

        Args:
            name: 属性名
            gen_fn: 生成函数
            *arg: 生成函数的参数
        '''
        setattr(self, name, gen_fn(*arg))

    def add_targets(self, new_tarprepare_args):
        '''
        批量添加目标对象

        Args:
            new_tarprepare_args: 目标配置列表，每个元素为 (name, gen_fn, arg) 三元组
        '''
        for new_target_arg in new_tarprepare_args:
            name, gen_fn, arg = new_target_arg
            if name not in self.target_tracker:
                self.target_tracker.append(name)
            if arg is None:
                self.automatic_generation(name, gen_fn)
            elif isinstance(arg, tuple):
                self.automatic_generation(name, gen_fn, *arg)
            else:
                self.automatic_generation(name, gen_fn, arg)

    def execute_target(self, recv_args):
        '''
        执行一组目标任务并返回结果

        Args:
            recv_args: 任务列表，每个任务为 (name, dowhat, arg) 三元组

        Returns:
            list: 每个任务的执行结果
        '''
        res_list = [None] * len(recv_args)
        for i, recv_arg in enumerate(recv_args):
            name, dowhat, arg = recv_arg
            if dowhat == 'None':
                continue
            if arg is None:
                res = getattr(getattr(self, name), dowhat)()
            elif isinstance(arg, tuple):
                res = getattr(getattr(self, name), dowhat)(*arg)
            else:
                res = getattr(getattr(self, name), dowhat)(arg)
            res_list[i] = res
        return res_list

    def run(self):
        '''
        子进程主循环

        无限循环，等待主进程通过信号量和共享内存发送的命令：
            - list 对象：执行目标任务
            - 0：切换到辅助模式，接收初始化指令（add_targets）
            - -1：终止退出

        执行完成后，通过信号量通知主进程取回结果。
        '''
        import numpy
        numpy.random.seed(self.local_seed)
        setproctitle.setproctitle('HmapShmPoolWorker_%d' % self.index)

        try:
            while True:
                recv_args = self._recv_squence()     # 阻塞等待任务

                if not isinstance(recv_args, list):  # 非列表对象，切换到辅助通道
                    if recv_args == 0:
                        self._set_done()
                        self.add_targets(self._recv_squence())  # 接收初始化数据
                        self._set_done()
                    elif recv_args == -1:
                        self._set_done()             # 终止信号
                        break
                    else:
                        assert False, "unknown command"
                    continue
                else:
                    result = self.execute_target(recv_args)    # 执行任务
                    self._send_squence(result)                 # 发送结果

        except KeyboardInterrupt:
            self._demand_exit()
            self.__del__()
        except:
            print_red(traceback.format_exc(), flush=True)
            self._demand_exit()
        self.__del__()

    def _demand_exit(self):
        '''标记子进程异常退出并通知主进程'''
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_ERROR
        self.sem_pull.release()

    def _recv_squence(self):
        '''
        从共享内存接收数据（阻塞）

        等待 push 信号量，然后从共享内存读取 pickle 序列化的数据，
        并还原其中的 numpy 数组。

        Returns:
            接收到的对象
        '''
        self.sem_push.acquire()
        assert self.shared_memory_traffic_light.value == TRAFFIC_LIGHT_CHILD_BUSY
        bufLen = self.shared_memory_io_buffer_len_indicator.value
        recv_args = pickle.loads(self.shared_memory_io_buffer[:bufLen])
        recv_args = reverse_opti_numpy_object(recv_args, shm=self.shared_memory_io_buffer)
        return recv_args

    def _send_squence(self, send_obj):
        '''
        将结果写入共享内存并通知主进程

        将结果对象中的 numpy 数组优化到共享内存，然后 pickle 序列化，
        写入共享内存，最后释放 pull 信号量通知主进程取回。

        Args:
            send_obj: 要发送的结果对象
        '''
        assert self.shared_memory_traffic_light.value == TRAFFIC_LIGHT_CHILD_BUSY
        # 优化 numpy 数组到共享内存
        send_obj, _ = opti_numpy_object(send_obj, shm=self.shared_memory_io_buffer)
        picked_obj = pickle.dumps(send_obj, protocol=pickle.HIGHEST_PROTOCOL)
        lenOfObj = len(picked_obj)
        assert lenOfObj <= REGULAR_BUF_SIZE, (
            'The non-numpy content size > 0.5MB, please check!', lenOfObj
        )
        self.shared_memory_io_buffer_len_indicator.value = lenOfObj
        self.shared_memory_io_buffer[:lenOfObj] = picked_obj
        # 标记任务完成，释放信号量
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_CHILD_FREE
        self.sem_pull.release()

    def _set_done(self):
        '''标记当前操作完成并通知主进程'''
        self.shared_memory_traffic_light.value = TRAFFIC_LIGHT_CHILD_FREE
        self.sem_pull.release()


class SmartPool(object):
    '''
    主进程池管理器（基于共享内存的高效并行执行器）

    管理一组 SuperProc 子进程，使用共享内存进行高效的数据传输。
    特别针对 numpy 数组进行了优化，避免大数据量的序列化/反序列化开销。

    核心设计：
        - 每个子进程有一个独立的共享内存缓冲区（10 MB）
        - 使用两个信号量实现双向同步：sem_push（主->子）和 sem_pull（子->主）
        - numpy 数组通过共享内存直接传输，避免内存拷贝
        - 使用交通灯（traffic_light）指示子进程状态

    Attributes:
        proc_num (int): 子进程数
        task_fold (int): 每个子进程的任务折叠数
        shared_memory_io_buffer_handle (list): 共享内存句柄列表
        shared_memory_io_buffer_len_indicator (list): 缓冲区长度指示器列表
        shared_memory_traffic_light (list): 交通灯指示器列表
        semaphore_push (list): 推送信号量列表（主->子）
        semaphore_pull (Semaphore): 拉取信号量（子->主）
        proc_pool (list[SuperProc]): 子进程列表
        shared_memory_io_buffer (list[memoryview]): 共享内存视图列表
    '''
    def __init__(self, proc_num, fold, base_seed=None):
        '''
        初始化进程池

        创建共享内存、信号量和子进程，启动所有工作子进程。

        Args:
            proc_num: 子进程数量
            fold: 每个子进程的任务折叠数（总任务 = proc_num * fold）
            base_seed: 基础随机种子（可选）
        '''
        self.proc_num = proc_num
        self.task_fold = fold
        self.base_seed = int(numpy.random.rand() * 1e5) if base_seed is None else base_seed
        self.buf_size_limit = SHARE_BUF_SIZE
        print_green('Linux multi-env using share memory')
        setproctitle.setproctitle('HmapRootProcess')

        # 为每个子进程创建独立的共享内存
        self.shared_memory_io_buffer_handle = [
            shared_memory.SharedMemory(create=True, size=SHARE_BUF_SIZE)
            for _ in range(proc_num)
        ]
        # 缓冲区长度指示器（用于告知子进程数据大小）
        self.shared_memory_io_buffer_len_indicator = [
            RawValue(c_uint32, 0) for _ in range(proc_num)
        ]
        # 交通灯状态指示器
        self.shared_memory_traffic_light = [
            RawValue(c_uint32, False) for _ in range(proc_num)
        ]
        # 上次响应是否已处理
        self.last_time_response_handled = [True for _ in range(proc_num)]
        # 推送信号量（每个子进程一个）
        self.semaphore_push = [Semaphore(value=0) for _ in range(proc_num)]
        # 拉取信号量（所有子进程共享一个）
        self.semaphore_pull = Semaphore(value=0)

        # 创建子进程
        self.proc_pool = [
            SuperProc(cnt, smib, smiobli, smtl, SHARE_BUF_SIZE, self.base_seed,
                      sem_push, self.semaphore_pull)
            for cnt, smib, smiobli, smtl, sem_push in zip(
                range(proc_num),
                self.shared_memory_io_buffer_handle,
                self.shared_memory_io_buffer_len_indicator,
                self.shared_memory_traffic_light,
                self.semaphore_push
            )
        ]
        self.shared_memory_io_buffer = [shm.buf for shm in self.shared_memory_io_buffer_handle]
        self.t_profile = 0
        for proc in self.proc_pool:
            proc.start()

    def add_target(self, name, lam, args_list=None):
        '''
        在子进程中添加目标对象

        每个子进程会创建 task_fold 个副本，分别命名为 name0, name1, ...

        Args:
            name: 目标对象的基础名称
            lam: 生成函数
            args_list: 参数列表（可选），长度应为 proc_num * task_fold
        '''
        lam_list = None
        if isinstance(lam, list):
            lam_list = lam

        # 发送 0 信号，让所有子进程进入初始化等待模式
        for j in range(self.proc_num):
            self._send_squence(send_obj=0, target_proc=j)
        self.notify_all_children()
        for j in range(self.proc_num):
            self._wait_done(j)

        # 发送初始化数据
        for j in range(self.proc_num):
            tuple_list_to_be_send = []
            for i in range(self.task_fold):
                name_fold = name + str(i)
                args = None if args_list is None else args_list[i + j * self.task_fold]
                if lam_list is not None:
                    lam = lam_list[i + j * self.task_fold]
                tuple_list_to_be_send.append((name_fold, lam, args))
            self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j)
        self.notify_all_children()
        for j in range(self.proc_num):
            self._wait_done(j)

    def exec_target(self, name, dowhat, args_list=None, index_list=None, ensure_safe=False):
        '''
        在子进程上执行目标任务

        Args:
            name: 目标对象基础名称
            dowhat: 要执行的方法名
            args_list: 方法参数列表（可选）
            index_list: 要执行的任务索引列表（None 表示全部执行）
            ensure_safe: 是否确保共享内存安全（在写回时恢复 numpy 数组）

        Returns:
            list: 按索引排序的执行结果
        '''
        if index_list is not None:
            # 仅在指定索引上执行
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    n_thread = i + j * self.task_fold
                    name_fold = name + str(i)
                    if n_thread in index_list:
                        args = None if args_list is None else args_list[index_list.index(n_thread)]
                        tuple_list_to_be_send.append((name_fold, dowhat, args))
                    else:
                        tuple_list_to_be_send.append((name_fold, 'None', 'None'))
                self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j,
                                   ensure_safe=ensure_safe)
                self.semaphore_push[j].release()
        else:
            # 在所有子进程上执行
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    name_fold = name + str(i)
                    args = None if args_list is None else args_list[i + j * self.task_fold]
                    tuple_list_to_be_send.append((name_fold, dowhat, args))
                self._send_squence(send_obj=tuple_list_to_be_send, target_proc=j,
                                   ensure_safe=ensure_safe)
                self.semaphore_push[j].release()

        res_sort = self._recv_squence_all()
        return res_sort

    def _send_squence(self, send_obj, target_proc, ensure_safe=False):
        '''
        低级发送：将对象写入指定子进程的共享内存

        先优化 numpy 数组到共享内存，然后 pickle 序列化，
        将序列化数据写入共享内存的前 REGULAR_BUF_SIZE 字节区域，
        最后标记交通灯为 BUSY 状态。

        Args:
            send_obj: 要发送的对象
            target_proc: 目标子进程索引
            ensure_safe: 是否恢复 numpy 数组（防止主进程的引用被修改）
        '''
        assert self.last_time_response_handled[target_proc] is True
        send_obj, shm_pointer = opti_numpy_object(
            send_obj, shm=self.shared_memory_io_buffer[target_proc]
        )
        picked_obj = pickle.dumps(send_obj, protocol=pickle.HIGHEST_PROTOCOL)
        lenOfObj = len(picked_obj)
        assert lenOfObj <= REGULAR_BUF_SIZE, (
            'The non-numpy content size > 0.5MB, please check!', lenOfObj
        )
        self.shared_memory_io_buffer_len_indicator[target_proc].value = lenOfObj
        self.shared_memory_io_buffer[target_proc][:lenOfObj] = picked_obj
        self.last_time_response_handled[target_proc] = False
        # 如果需要安全模式，恢复主进程中的 numpy 引用（防止共享内存被意外修改）
        if ensure_safe and shm_pointer != REGULAR_BUF_SIZE:
            send_obj = reverse_opti_numpy_object(
                send_obj, shm=self.shared_memory_io_buffer[target_proc]
            )
        self.shared_memory_traffic_light[target_proc].value = TRAFFIC_LIGHT_CHILD_BUSY

    def _recv_squence_all(self):
        '''
        低级接收：等待并收集所有子进程的结果

        使用信号量 semaphore_pull 等待子进程完成。
        每释放一次信号量，检查所有未就绪的子进程是否已经完成。
        全部完成后，清空多余的信号量计数。

        Returns:
            list: 所有子进程的结果，按全局索引排序
        '''
        res_sort = [None] * (self.proc_num * self.task_fold)
        not_ready = [True] * self.proc_num
        n_acq = 0
        ready_n = 0
        while True:
            self.semaphore_pull.acquire()  # 等待子进程
            n_acq += 1
            for target_proc, not_r in enumerate(not_ready):
                if not not_r:
                    continue                              # 已就绪
                if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_CHILD_BUSY:
                    continue                              # 还未就绪
                if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_ERROR:
                    raise ChildExitException

                bufLen = self.shared_memory_io_buffer_len_indicator[target_proc].value
                recv_obj = pickle.loads(
                    self.shared_memory_io_buffer[target_proc][:bufLen]
                )
                recv_obj = reverse_opti_numpy_object(
                    recv_obj, shm=self.shared_memory_io_buffer[target_proc]
                )
                self.last_time_response_handled[target_proc] = True
                res_sort[target_proc * self.task_fold:
                         (target_proc + 1) * self.task_fold] = recv_obj
                not_ready[target_proc] = False
                ready_n += 1

            if ready_n == self.proc_num:
                break

        # 清空多余的信号量计数
        for _ in range(self.proc_num - n_acq):
            self.semaphore_pull.acquire()
        return res_sort

    def _wait_done(self, target_proc):
        '''等待指定子进程完成（仅 add_target 中使用）'''
        self.semaphore_pull.acquire()
        if self.shared_memory_traffic_light[target_proc].value == TRAFFIC_LIGHT_ERROR:
            raise ChildExitException
        self.last_time_response_handled[target_proc] = True

    def notify_all_children(self):
        '''通过推送信号量通知所有子进程有新数据到来'''
        for j in range(self.proc_num):
            self.semaphore_push[j].release()

    def party_over(self):
        '''结束进程池，清理所有资源'''
        self.__del__()

    def __del__(self):
        '''
        析构函数

        向所有子进程发送终止指令（-1），关闭并释放共享内存，
        等待短暂时间后强制终止所有子进程。
        '''
        if hasattr(self, 'terminated'):
            return

        print_green('[shm_pool]: executing superpool del')

        # 发送终止信号
        try:
            for i in range(self.proc_num):
                self._send_squence(send_obj=-1, target_proc=i)
            self.notify_all_children()
        except:
            pass

        # 释放共享内存
        for shm in self.shared_memory_io_buffer_handle:
            try:
                shm.close()
                shm.unlink()
            except:
                pass

        N_SEC_WAIT = 2
        for i in range(N_SEC_WAIT):
            print_red('[shm_pool]: terminate in %d' % (N_SEC_WAIT - i))
            time.sleep(1)

        # 强制终止所有子进程
        for proc in self.proc_pool:
            try:
                kill_process_and_its_children(proc)
            except Exception as e:
                pass

        print_green('[shm_pool]: __del__ finish')
        self.terminated = True


# 兼容 Windows：如果不是 Linux，自动回退到基于 Pipe 的 win_pool
if not platform.system() == "Linux":
    from UTIL.win_pool import SmartPool
