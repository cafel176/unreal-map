"""
UE4 内存监控工具（mem_watcher_ue.py）
=========================================
核心作用：持续监控 UE4 游戏进程（UE4Editor.exe）及其子进程的内存占用，
并通过 mcom 可视化日志器实时记录。

适用场景：
  - 长时间训练时监控 UE4 引擎是否发生内存泄漏
  - 观察 HmapShmPoolWorker（共享内存池 Worker）等子进程的累计内存

使用方式：
  直接运行脚本：python UTIL/mem_watcher_ue.py
  每 10 秒采集一次 UE4 主进程的 RSS 内存，绘制到可视化图。

线程/进程树采集：
  thread_dfs 递归遍历进程树，统计每个可执行文件名的总内存和进程数，
  用于分析内存是由哪个组件（如 HmapShmPoolWorker）占用。
"""
def validate_path():
    """
    路径校验与工作目录设置。
    确保脚本可以在任意位置被调用，将工作目录切换到项目根目录，
    并将项目根加入 sys.path 以便导入 UTIL 等模块。
    """
    import os, sys
    # '/home/hmp/xx/hmp2g-heterogeneous-phase2/UTIL'
    dir_name = os.path.dirname(__file__)
    # '/home/hmp/xx/hmp2g-heterogeneous-phase2'  项目根目录
    root_dir_assume = os.path.abspath(os.path.dirname(__file__) +  '/..')
    os.chdir(root_dir_assume)        # 切换工作目录到项目根
    sys.path.append(root_dir_assume) # 将项目根加入模块搜索路径
    
validate_path()
import time, requests, threading, os, atexit, psutil
from UTIL.colorful import *

def thread_dfs(p, depth=0, info=None):
    """
    深度优先遍历进程树，统计各可执行文件名的累计内存与进程数。

    递归逻辑：
        1. 统一 p 为 psutil.Process 对象（支持 pid 整数 / Process 对象）
        2. 打印当前进程信息
        3. 若有子进程：对每个子进程递归，若子进程还有孙进程则继续下钻
        4. 若没有子进程则结束该分支

    Args:
        p: pid 整数 或 psutil.Process 对象（进程树的根）
        depth: 当前递归深度（用于缩进显示）
        info: 统计字典（共享引用，累加结果到其中），结构：
              { tot_mem: 总内存, tot_procs: 总进程数, <exe名>: {mem, procs} }
    """
    try:
        # ---- 归一化 p 为 psutil.Process ----
        if isinstance(p, int):
            p = psutil.Process(p)
        elif isinstance(p, psutil.Process):
            pass
        else:
            p = psutil.Process(p.pid)
        
        pp = p
        print_info(depth, pp, info)   # 打印并统计当前进程
        # ---- 递归遍历子进程 ----
        if len(p.children())>0:
            for child in p.children():
                if hasattr(child,'children') and len(child.children())>0:
                    thread_dfs(child, depth = depth+1, info=info)   # 孙进程存在 → 递归下钻
                else:
                    pp = child
                    print_info(depth+1, pp, info)                    # 叶子进程 → 直接统计
        else:
            pass
    except:
        return

def print_info(depth, pp, info=None):
    """
    统计单个进程的内存和数量，累加到 info 字典。

    Args:
        depth: 进程树深度
        pp: psutil.Process 对象
        info: 统计字典（累加内存/进程数）
    """
    pid = pp.pid
    name = pp.name()
    # 将 HmapShmPoolWorker 系列进程统一归为同名，便于聚合统计
    name_trim = 'HmapShmPoolWorker'  if name.startswith('HmapShmPoolWorker') else name
    mem = (psutil.Process(pid).memory_info().rss / 1024 / 1024 / 1024)   # RSS 内存（GB）
    info['tot_mem'] += mem        # 累计总内存
    info['tot_procs'] += 1        # 累计总进程数
    if name_trim not in info:     # 初始化该 exe 名的统计项
        info[name_trim] = {
            'mem':0,
            'procs':0,
        }
    info[name_trim]['mem'] += mem     # 该 exe 名累计内存
    info[name_trim]['procs'] += 1     # 该 exe 名累计进程数


def find_procs_by_name(name):
    """
    根据进程名查找匹配的进程（返回第一个匹配项）。

    Args:
        name: 进程名（如 'UE4Editor.exe'）

    Returns:
        p: psutil.Process 对象，匹配条件：
           - 进程 name 相同，或
           - exe 可执行文件 basename 相同，或
           - cmdline 第一个参数相同
    """
    ls = []
    for p in psutil.process_iter(["name", "exe", "cmdline"]):
        if name == p.info['name'] or \
                p.info['exe'] and os.path.basename(p.info['exe']) == name or \
                p.info['cmdline'] and p.info['cmdline'][0] == name:
            ls.append(p)
    return ls[0]

if __name__ ==  "__main__":
    from VISUALIZE.mcom import mcom
    mcv = mcom( 
            path='TEMP',
            digit=-1, 
            rapid_flush=True, draw_mode='Img'
    )


def main(root_name = 'UE4Editor.exe'):
    """
    单次内存采集：找到 UE4 主进程，记录其 RSS 内存到可视化日志。

    Args:
        root_name: UE4 主进程名（默认 'UE4Editor.exe'）
    """
    pid = find_procs_by_name(root_name)                              # 找到 UE4 主进程
    mem = (pid.memory_info().rss / 1024 / 1024 / 1024)               # 内存（GB）
    mcv.rec(mem, 'mem')    # 记录内存值
    mcv.rec_show()         # 刷新可视化图

if __name__ ==  "__main__":
    while True:
        main()
        time.sleep(10) # 十分钟一次   # 每 10 秒采集一次
        # time.sleep(300) # 十分钟一次  # 备用：每 5 分钟一次
