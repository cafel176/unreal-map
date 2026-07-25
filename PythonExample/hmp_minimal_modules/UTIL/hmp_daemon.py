"""
HMP 守护进程与进程管理模块
===============================
本模块提供进程管理和周期性守护功能：
    1. 进程终止工具（支持递归终止子进程）
    2. 清理子进程和上传实验数据
    3. 周期性向中心服务器报告运行状态
    4. 接收中心服务器的远程终止指令

进程终止策略采用递进式：先发送 TERM 信号请求优雅退出，
如果进程不响应则逐步升级为 KILL 信号。
"""
import time, requests, threading, os, atexit, psutil
from UTIL.colorful import *


def kill_process(p):
    '''
    终止一个进程（递进式：先 Terminate，再 Kill）

    采用两阶段策略：
        1. 先发送 terminate 信号（SIGTERM），等待 10ms
        2. 如果进程仍存活，再等待 100ms
        3. 如果仍不退出，升级为 kill 信号（SIGKILL）

    Args:
        p: psutil.Process 对象或具有 .terminate() 和 .kill() 方法的进程对象
    '''
    try:
        p.terminate()                                 # 首先尝试优雅终止
        _, alive = psutil.wait_procs([p,], timeout=0.01)  # 等待 10ms
        if len(alive):
            _, alive = psutil.wait_procs(alive, timeout=0.10)  # 再等 100ms
            if len(alive):
                # 如果进程不服从 TERM 信号，强制执行 KILL
                for p in alive:
                    p.kill()
    except Exception as e:
        print(e)


def kill_process_and_its_children(p):
    '''
    递归终止进程及其所有子进程（深度优先）

    对于有子进程的父进程，先递归终止所有后代子进程，最后终止父进程本身。
    这确保了进程树的完整清理，不会产生僵尸进程。

    Args:
        p: psutil.Process 对象
    '''
    p = psutil.Process(p.pid)   # 将 Python 进程对象转为 psutil 进程对象
    if len(p.children()) > 0:
        for child in p.children():
            if hasattr(child, 'children') and len(child.children()) > 0:
                kill_process_and_its_children(child)  # 递归处理子进程的子进程
            else:
                kill_process(child)                    # 直接终止无子进程的叶节点
    kill_process(p)


def kill_process_children(p):
    '''
    终止一个进程的所有子进程（不终止父进程本身）

    与 kill_process_and_its_children() 的区别是不会终止根进程 p 本身。

    Args:
        p: psutil.Process 对象
    '''
    p = psutil.Process(p.pid)
    if len(p.children()) > 0:
        for child in p.children():
            if hasattr(child, 'children') and len(child.children()) > 0:
                kill_process_and_its_children(child)  # 递归终止孙进程
            else:
                kill_process(child)


def clean_child_process(pid):
    '''
    清理指定 PID 的所有子进程

    Args:
        pid (int): 父进程的 PID
    '''
    parent = psutil.Process(pid)
    kill_process_children(parent)


def hmp_clean_up():
    '''
    HMP 全局清理函数

    在实验结束时调用：
        1. 将实验结果上传到存储服务器（通过 SSH）
        2. 清理所有子进程
        3. 通过 atexit 注册，确保在 Python 解释器退出时自动执行
    '''
    from UTIL.exp_helper import upload_exp
    from config import GlobalConfig as cfg
    print亮黄('[main.py] upload results to storage server via SSH')
    if cfg.allow_res_upload:
        upload_exp(cfg)
    print亮黄('[main.py] kill all children process, then self-terminate.')
    clean_child_process(os.getpid())


def start_periodic_daemon(cfg):
    '''
    启动周期性守护线程（当前已禁用）

    开启一个独立线程，每隔 15 分钟向 HMP 中心服务器报告本机实验运行状态。
    当前功能已被禁用以方便调试。

    Args:
        cfg: 全局配置对象
    '''
    print('[hmp_daemon.py] Disable periodic daemon to debug.')
    return
    # ----------------------------------------------------
    # 以下代码被禁用（调试目的）
    # periodic_thread = threading.Thread(target=periodic_daemon, args=(cfg,))
    # periodic_thread.setDaemon(True)
    # periodic_thread.start()
    # for i in range(100):
    #     time.sleep(1)
    #     print(i)
    # atexit.register(hmp_clean_up)
    # ----------------------------------------------------


def periodic_daemon(cfg):
    '''
    周期性守护线程主循环

    每隔 15 分钟执行一次报告任务。如果遇到 AssertionError（中心服务器请求终止），
    则调用 hmp_clean_up() 清理并退出。

    Args:
        cfg: 全局配置对象
    '''
    while True:
        try:
            print('start periodic_daemon_(cfg)')
            periodic_daemon_(cfg)
            print('end periodic_daemon_(cfg)')
        except AssertionError:
            hmp_clean_up()
        except BaseException:
            print('hmp server failed')
            break
        time.sleep(15 * 60)  # 每 15 分钟报告一次


def periodic_daemon_(cfg):
    '''
    向 HMP 中心服务器报告一次实验状态

    发送 POST 请求到中心服务器，包含以下状态信息：
        - 实验备注名（note）
        - 当前运行状态
        - 开始时间、主机IP、实验UUID等

    如果中心服务器返回 "Stop_Now"，则报告终止状态并抛出 AssertionError
    以触发实验终止流程。

    Args:
        cfg: 全局配置对象

    Raises:
        AssertionError: 当中心服务器要求立即终止实验时抛出
    '''
    report = {
        'type': 'hmp-client',
        'note': cfg.note,
        'time': time.strftime("%Y-%m-%d-%H:%M:%S", time.localtime()),
        'client_status': 'Running',
        'StartingTime': cfg.machine_info['StartDateTime'],
        'HostIP': cfg.machine_info['HostIP'],
        'ExpUUID': cfg.machine_info['ExpUUID'],
        'RunPath': cfg.machine_info['RunPath'],
        'DockerContainerHash': cfg.machine_info['DockerContainerHash']
    }
    res = requests.post('http://linux.ipv4.fuqingxu.top:11511/', data=report)

    if res.text == 'Stop_Now':
        report['client_status'] = 'Terminate'
        requests.post('http://linux.ipv4.fuqingxu.top:11511/', data=report)
        raise AssertionError('HMP-Center Has Given Terminate Signal!')
