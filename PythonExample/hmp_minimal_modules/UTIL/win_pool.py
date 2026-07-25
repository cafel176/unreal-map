"""
Windows 并行执行进程池模块
===============================
作者: Fu Qingxu, CASIA

本模块提供基于 multiprocessing.Pipe 的进程池实现，用于在 Windows 和 Linux 上
进行高效的并行计算。相比于 shm_pool（基于共享内存，仅 Linux 支持），
win_pool 基于 Pipe（管道）通信，效率稍低但跨平台兼容。

核心组件:
    1. SuperProc - 工作子进程，通过 Pipe 接收任务指令并执行
    2. SmartPool - 主进程池管理器，负责任务分发和结果收集

工作机制:
    - SmartPool 启动多个 SuperProc 子进程
    - 每个 SuperProc 持有两个 Pipe 信道：一个用于任务执行，一个用于初始化（add_target）
    - 主进程通过 send/recv 在 Pipe 上传输序列化后的任务和结果
"""

import numpy as np
import time, psutil, platform, copy, multiprocessing
from multiprocessing import Pipe
from config import GlobalConfig
from .hmp_daemon import kill_process_and_its_children
from sys import stdout


def print_red(*kw, **kargs):
    '''打印红色文本'''
    print("\033[1;31m", *kw, "\033[0m", **kargs)


def print_green(*kw, **kargs):
    '''打印绿色文本'''
    print("\033[1;32m", *kw, "\033[0m", **kargs)


if not stdout.isatty():
    # 如果 stdout 不是终端（如重定向到文件），则取消颜色
    print_green = print_red = print


def child_process_load_config(machine_info):
    '''
    子进程加载配置

    在 Windows 下，子进程不会继承父进程的全局变量（因为没有 fork），
    所以需要在子进程中重新加载 JSON 配置文件并设置全局配置。
    Linux 下不需要此步骤（因为 fork 会复制父进程的地址空间）。

    Args:
        machine_info (dict): 父进程的机器信息，需在子进程中覆盖保持一致
    '''
    from UTIL.config_args import prepare_args
    prepare_args(vb=False)
    # GlobalConfig 中的 machine_info 必须与主进程一致
    GlobalConfig.machine_info = machine_info


class SuperProc(multiprocessing.Process):
    '''
    工作子进程（Super Process）

    作为进程池中的工作单元，通过两个 Pipe 通道与主进程通信。
    一个通道（p）用于接收和执行任务并返回结果，
    另一个通道（pH）用于接收初始化指令（添加目标对象）。

    Attributes:
        p (Connection): 任务管道的子进程端
        pH (Connection): 初始化管道的子进程端
        local_seed (int): 子进程的本地随机种子
        index (int): 子进程索引
        machine_info (dict): 机器信息
    '''
    def __init__(self, pipe, pipeHelp, index, base_seed, machine_info):
        '''
        初始化工作子进程

        Args:
            pipe: 任务管道（用于执行任务和返回结果）
            pipeHelp: 初始化管道（用于添加目标对象）
            index: 子进程索引号
            base_seed: 基础随机种子（子进程实际种子 = base_seed + index）
            machine_info: 机器信息字典
        '''
        super(SuperProc, self).__init__()
        self.p = pipe
        self.pH = pipeHelp
        self.local_seed = index + base_seed
        self.index = index
        self.machine_info = machine_info

    def automatic_generation(self, name, gen_fn, *arg):
        '''
        自动生成并设置子进程的属性

        调用 gen_fn 生成一个对象，并以 name 为属性名存储。

        Args:
            name: 属性名
            gen_fn: 生成函数（通常是一个类的构造函数）
            *arg: 生成函数的参数
        '''
        setattr(self, name, gen_fn(*arg))

    def automatic_execution(self, name, dowhat, *arg):
        '''
        自动执行子进程上某个属性的方法

        Args:
            name: 属性名（对象名）
            dowhat: 方法名
            *arg: 方法参数

        Returns:
            方法调用的返回值
        '''
        return getattr(getattr(self, name), dowhat)(*arg)

    def add_targets(self, new_target_args):
        '''
        批量添加目标对象到子进程

        遍历 new_target_args，为每个配置调用 automatic_generation 创建并存储对象。

        Args:
            new_target_args: 目标配置列表，每个元素为 (name, gen_fn, arg) 三元组
        '''
        for new_target_arg in new_target_args:
            name, gen_fn, arg = new_target_arg
            if arg is None:
                self.automatic_generation(name, gen_fn)
            elif isinstance(arg, tuple):
                self.automatic_generation(name, gen_fn, *arg)
            else:
                self.automatic_generation(name, gen_fn, arg)

    def execute_target(self, recv_args):
        '''
        执行一组目标任务

        遍历 recv_args，对每个任务调用对应对象的方法并收集结果。

        Args:
            recv_args: 任务列表，每个任务为 (name, dowhat, arg) 三元组

        Returns:
            list: 每个任务的执行结果
        '''
        res_list = [None] * len(recv_args)
        for i, recv_arg in enumerate(recv_args):
            name, dowhat, arg = recv_arg
            if arg is None:
                res = self.automatic_execution(name, dowhat)
            elif isinstance(arg, tuple):
                res = self.automatic_execution(name, dowhat, *arg)
            else:
                res = self.automatic_execution(name, dowhat, arg)
            res_list[i] = res
        return res_list

    def run(self):
        '''
        子进程的主循环

        进入无限循环，等待主进程通过 Pipe 发送的命令：
            - list 对象：执行目标任务，返回结果
            - 0：切换到辅助通道，接收初始化指令（add_targets）
            - -1：终止退出
            - 其他：断言失败
        '''
        import numpy
        numpy.random.seed(self.local_seed)

        # Linux 使用 fork 机制，子进程继承父进程全局变量；
        # Windows 没有 fork，需要重新加载配置
        if not platform.system() == "Linux":
            child_process_load_config(self.machine_info)

        print('[win_pool]: process worker %d started' % self.index)
        try:
            while True:
                recv_args = self.p.recv()
                if not isinstance(recv_args, list):  # 非列表对象，切换到辅助通道
                    if recv_args == 0:
                        self.add_targets(self.pH.recv())     # 接收初始化指令
                    elif recv_args == -1:
                        print('Parallel worker exit')
                        break                               # 终止
                    else:
                        assert False
                    continue
                result = self.execute_target(recv_args)  # 执行任务
                self.p.send(result)                      # 发送结果
        except KeyboardInterrupt:
            self.__del__()
        self.__del__()

    def __del__(self):
        '''析构时关闭 Pipe 连接并终止子进程'''
        self.p.close()
        self.pH.close()
        kill_process_and_its_children(psutil.Process())


class SmartPool(object):
    '''
    智能进程池管理器

    管理一组 SuperProc 子进程，负责任务的分发与结果的收集。

    核心概念：
        - proc_num: 子进程数
        - task_fold: 每个子进程承载的任务折叠数（总任务数 = proc_num * task_fold）
        - 任务通过全局索引定位：proc = index // task_fold, fold = index % task_fold

    Attributes:
        proc_num (int): 子进程数量
        task_fold (int): 每个子进程的任务折叠数
        thisSide (list[Connection]): 主进程端的任务 Pipe 列表
        thisSideHelp (list[Connection]): 主进程端的辅助 Pipe 列表
        proc_pool (list[SuperProc]): 子进程对象列表
        base_seed (int): 基础随机种子
    '''
    def __init__(self, proc_num, fold, base_seed=None):
        '''
        初始化进程池

        创建指定数量的 Pipe 对和 SuperProc 子进程，并启动所有子进程。
        子进程启动后，主进程关闭自身的 Pipe 子进程端（thatSide）。

        Args:
            proc_num: 子进程数量
            fold: 每个子进程的任务折叠数
            base_seed: 基础随机种子（可选，默认随机生成）
        '''
        self.proc_num = proc_num
        self.task_fold = fold
        # 创建 Pipe 对：thisSide 是主进程端，thatSide 是子进程端
        self.thisSide, self.thatSide = zip(*[Pipe() for _ in range(proc_num)])
        self.thisSideHelp, self.thatSideHelp = zip(*[Pipe() for _ in range(proc_num)])
        self.base_seed = int(np.random.rand() * 1e5) if base_seed is None else base_seed
        print('[win_pool]: SmartPool base rand seed', self.base_seed)

        # 创建并启动子进程
        self.proc_pool = [
            SuperProc(pipe=p, pipeHelp=pH, index=cnt, base_seed=self.base_seed,
                      machine_info=GlobalConfig.machine_info)
            for p, pH, cnt in zip(self.thatSide, self.thatSideHelp, range(proc_num))
        ]
        for proc in self.proc_pool:
            proc.daemon = False
            proc.start()
            time.sleep(0.001)

        # 主进程关闭子进程端的 Pipe（主进程只使用 thisSide）
        for i in range(proc_num):
            self.thatSide[i].close()
            self.thatSideHelp[i].close()

    def add_target(self, name, lam, args_list=None):
        '''
        在子进程中添加目标对象

        在每个子进程中创建指定名称的目标对象。每个子进程会创建 task_fold 个副本，
        分别命名为 name0, name1, ..., name{task_fold-1}。

        Args:
            name: 目标对象的基础名称
            lam: 生成函数（构造函数）
            args_list: 参数列表（可选），长度为 proc_num * task_fold
        '''
        lam_list = None
        if isinstance(lam, list):
            lam_list = lam
        for j in range(self.proc_num):
            tuple_list_to_be_send = []
            for i in range(self.task_fold):
                name_fold = name + str(i)
                args = None if args_list is None else args_list[i + j * self.task_fold]
                if lam_list is not None:
                    lam = lam_list[i + j * self.task_fold]
                tuple_list_to_be_send.append((name_fold, lam, args))
            self.thisSide[j].send(0)  # 发送 0 切换到辅助通道
            self.thisSideHelp[j].send(tuple_list_to_be_send)

    def exec_target(self, name, dowhat, args_list=None, index_list=None):
        '''
        在子进程上执行目标任务

        如果 index_list 为 None，在所有子进程的所有折叠上执行任务。
        如果 index_list 不为 None，仅在指定的索引上执行任务。

        Args:
            name: 目标对象基础名称
            dowhat: 要执行的方法名
            args_list: 方法参数列表（可选）
            index_list: 要执行的任务索引列表（可选），None 表示执行全部

        Returns:
            list: 按索引排序的执行结果列表
        '''
        if index_list is None:
            # 在所有子进程上执行任务
            for j in range(self.proc_num):
                tuple_list_to_be_send = []
                for i in range(self.task_fold):
                    name_fold = name + str(i)
                    args = None if args_list is None else args_list[i + j * self.task_fold]
                    tuple_list_to_be_send.append((name_fold, dowhat, args))
                self.thisSide[j].send(tuple_list_to_be_send)
            # 收集所有结果
            res_sort = []
            for j in range(self.proc_num):
                res_sort.extend(self.thisSide[j].recv())
            return res_sort
        else:
            # 仅在指定索引上执行任务
            tuple_List_List = [
                [None for _ in range(self.task_fold)] for _ in range(self.proc_num)
            ]
            do_task_flag = [False for _ in range(self.proc_num)]
            do_task_fold = [[] for _ in range(self.proc_num)]
            result_recv_List_List = [
                [None for _ in range(self.task_fold)] for _ in range(self.proc_num)
            ]

            # 将索引映射到 (proc, fold) 并准备发送数据
            for i, index in enumerate(index_list):
                which_proc = index // self.task_fold
                which_fold = index % self.task_fold
                name_fold = name + str(which_fold)
                args = None if args_list is None else args_list[i]
                tuple_List_List[which_proc][which_fold] = (name_fold, dowhat, args)
                do_task_flag[which_proc] = True

            # 发送任务
            for which_proc in range(self.proc_num):
                tuple_send_buffer = []
                for which_fold, item in enumerate(tuple_List_List[which_proc]):
                    if item is None:
                        continue
                    tuple_send_buffer.append(item)
                    do_task_fold[which_proc].append(which_fold)
                if do_task_flag[which_proc]:
                    assert len(tuple_send_buffer) > 0
                    self.thisSide[which_proc].send(tuple_send_buffer)

            # 接收结果
            for which_proc in range(self.proc_num):
                if not do_task_flag[which_proc]:
                    continue
                recv_tmp = self.thisSide[which_proc].recv()
                for index, recv_item in enumerate(recv_tmp):
                    which_fold = do_task_fold[which_proc][index]
                    result_recv_List_List[which_proc][which_fold] = recv_item

            # 按原始索引排序返回结果
            res_sort = [None] * len(index_list)
            for i, index in enumerate(index_list):
                which_proc = index // self.task_fold
                which_fold = index % self.task_fold
                res_sort[i] = result_recv_List_List[which_proc][which_fold]
            return res_sort

    def party_over(self):
        '''结束进程池，清理所有子进程'''
        self.__del__()

    def __del__(self):
        '''
        析构函数

        向所有子进程发送终止指令（-1），关闭 Pipe 连接，
        然后强制终止所有子进程及其后代进程。
        '''
        print('[win_pool]: executing superpool del')

        if hasattr(self, 'terminated'):
            print_red('[shm_pool]: already terminated, skipping ~')
            return

        print('[win_pool]: Sending exit command to workers ...')
        try:
            for i in range(self.proc_num):
                self.thisSide[i].send(-1)  # 发送 -1 终止子进程
            self.terminated = True
        except:
            pass

        print('[win_pool]: Closing pipe ...')
        for i in range(self.proc_num):
            try:
                self.thisSide[i].close()
                self.thisSideHelp[i].close()
            except:
                pass

        N_SEC_WAIT = 2
        for i in range(N_SEC_WAIT):
            print_red('[win_pool]: terminate in %d' % (N_SEC_WAIT - i))
            time.sleep(1)

        # 强制杀死所有子进程及其后代
        print_red('[win_pool]: kill_process_and_its_children(proc)')
        for proc in self.proc_pool:
            try:
                kill_process_and_its_children(proc)
            except Exception as e:
                print_red('[win_pool]: error occur when kill_process_and_its_children:\n', e)

        print_green('[shm_pool]: __del__ finish')
        self.terminated = True
