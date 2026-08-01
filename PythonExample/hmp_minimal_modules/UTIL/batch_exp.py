"""
批量实验执行工具（batch_exp.py）
=====================================
核心作用：将一个基础配置 (base_conf) 通过参数覆盖 (conf_override) 展开为多个实验，
分别在本机 (local) 或多台远程服务器 (remote, 通过 SSH + byobu) 上运行。

功能流程：
  1. 展开配置：根据 n_run 复制 base_conf，并应用每个 run 的 conf_override 参数
  2. 生成 JSON：每个 run 写一个独立的 .json 配置文件（供 main.py --cfg 使用）
  3. 打印差异：列出哪些配置项在不同 run 之间不同，用不同颜色区分
  4. 执行分发：
     - local_worker: 本机 subprocess 运行 python main.py --cfg xxx.json
     - remote_worker: 通过 SSH 上传代码到远程服务器，用 byobu 会话后台运行
  5. 进度控制：串行启动，每个 run 之间延迟 60 秒

注意：
  - 本文件是一个"配置驱动的批处理调度脚本"，本身不导入具体实验逻辑
  - 依赖 UTIL.network.get_host_ip() 获取本机 IP 写入日志
"""
import subprocess
import threading
import copy, os
import time
import json
from UTIL.network import get_host_ip
from UTIL.colorful import *

def get_info(script_path):
    """
    收集当前运行环境的元信息（用于写入远程日志）。

    Returns:
        info (dict): 包含
            - HostIP:         本机 IP
            - RunPath:        当前工作目录
            - ScriptPath:     脚本绝对路径
            - StartDateTime:  启动时间
            - DockerContainerHash: 若是 Docker 环境则返回容器哈希，否则 'None'
    """
    info = {
        'HostIP': get_host_ip(),
        'RunPath': os.getcwd(),
        'ScriptPath': os.path.abspath(script_path),
        'StartDateTime': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    }
    try:
        # 从 cgroup 文件中解析 Docker 容器哈希（Linux 特有命令）
        info['DockerContainerHash'] = subprocess.getoutput(
            r'cat /proc/self/cgroup | grep -o -e "docker/.*"| head -n 1 |sed "s/docker\/\(.*\)/\1/" |cut -c1-12')
    except: 
        info['DockerContainerHash'] = 'None'
    return info

def run_batch_exp(sum_note, n_run, n_run_mode, base_conf, conf_override, script_path):
    """
    批量实验的主入口函数。

    Args:
        sum_note:      实验批次备注名（用于日志目录命名）
        n_run:         实验数量
        n_run_mode:    每个 run 的执行模式列表，元素为 None（本机）或 dict{addr,usr,pwd}（远程）
        base_conf:     基础配置字典（JSON 结构）
        conf_override: 覆盖参数，格式 { '模块路径->类名-->参数名': [run0值, run1值, ...] }
        script_path:   被执行的脚本路径（如 main.py）

    执行流程：
        ① 创建 PROFILE/{time_mark}/ 下的 exp_log（日志）和 exp_json（配置）目录
        ② 展开配置 → 生成 n_run 个 .json 文件
        ③ 打印各 run 之间不同的配置项（带颜色区分）
        ④ 组装 'python main.py --cfg xxx.json' 命令
        ⑤ 定义 local_worker / remote_worker / worker 分发函数
        ⑥ 双确认后串行启动所有 run（每个间隔 DELAY=60 秒）
    """
    # ---- Step 1: 基础命令行（所有 run 共用）----
    arg_base = ['python', 'main.py']

    # ---- Step 2: 创建日志/配置目录 ----
    time_mark_only = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime())          # 纯时间戳
    time_mark = time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()) + '-' + sum_note  # 时间+备注
    log_dir = '%s/'%time_mark
    exp_log_dir = log_dir+'exp_log'      # 运行日志目录
    if not os.path.exists('PROFILE/%s'%exp_log_dir):
        os.makedirs('PROFILE/%s'%exp_log_dir)
    exp_json_dir = log_dir+'exp_json'    # 生成的配置文件目录
    if not os.path.exists('PROFILE/%s'%exp_json_dir):
        os.makedirs('PROFILE/%s'%exp_json_dir)

    # ---- Step 3: 展开配置并生成每个 run 的 .json 文件 ----
    conf_list = []
    new_json_paths = []
    for i in range(n_run):
        conf = copy.deepcopy(base_conf)                      # 深拷贝基础配置
        new_json_path = 'PROFILE/%s/run-%d.json'%(exp_json_dir, i+1)
        for key in conf_override:
            assert n_run == len(conf_override[key]), ('检查！n_run是否对应')
            # key 形如 "模块路径->类名-->参数名"
            tree_path, item = key.split('-->')               # 拆出类路径和参数名
            conf[tree_path][item] = conf_override[key][i]    # 用第 i 个值覆盖
        with open(new_json_path,'w') as f:
            json.dump(conf, f, indent=4)                     # 写独立配置文件
        conf_list.append(conf)
        new_json_paths.append(new_json_path)

    # ---- Step 4: 打印 run 之间不同的配置项（带颜色区分）----
    print红('\n'*3)

    # 准备一组循环使用的彩色打印函数
    printX = [
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
        print亮红, print亮绿, print亮黄, print亮蓝, print亮紫, print亮靛, 
        print红,   print绿,   print黄,   print蓝,   print紫,   print靛,
    ]
    
    # 以第 0 个 run 为基准，逐配置项判断是否在 run 之间不同
    conf_base_ = conf_list[0]
    for k_ in conf_base_:
        conf_base = conf_base_[k_]
        for key in conf_base:
            different = False
            for i in range(len(conf_list)):
                if conf_base[key]!=conf_list[i][k_][key]:
                    different = True
                    break
            if different:
                # 不同项：每个 run 用不同颜色打印（便于区分）
                for i in range(len(conf_list)):
                    printX[i](key, conf_list[i][k_][key])
            else:
                # 相同项：普通打印
                print(key, conf_base[key])

    # ---- Step 5: 组装完整命令行 ----
    final_arg_list = []
    for ith_run in range(n_run):
        final_arg = copy.deepcopy(arg_base)
        final_arg.append('--cfg')
        final_arg.append(new_json_paths[ith_run])
        final_arg_list.append(final_arg)
        print('')

    # ---- 本机 worker：在当前机器上运行实验 ----
    def local_worker(ith_run):
        log_path = open('PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1), 'w+')
        printX[ith_run%len(printX)](final_arg_list[ith_run])
        subprocess.run(final_arg_list[ith_run], stdout=log_path, stderr=log_path)  # 阻塞式运行

    # ---- 远程 worker：通过 SSH 分发到远程服务器运行 ----
    def remote_worker(ith_run):
        from UTIL.exp_helper import get_ssh_sftp
        addr = n_run_mode[ith_run]['addr']
        if 'exe_here' in addr: 
            # 模式 A：远程地址已存在代码，只登录执行（不重新上传）
            _, addr = addr.split('=>')
            usr = n_run_mode[ith_run]['usr']
            pwd = n_run_mode[ith_run]['pwd']
            ssh, sftp = get_ssh_sftp(addr, usr, pwd)
            src_path = os.getcwd()  # 使用当前工作目录
        else:
            # 模式 B：上传代码到远程服务器再执行
            usr = n_run_mode[ith_run]['usr']
            pwd = n_run_mode[ith_run]['pwd']
            ssh, sftp = get_ssh_sftp(addr, usr, pwd)
            # 创建远程目录结构 MultiServerMission/{time_mark}/src
            sftp.mkdir('/home/%s/MultiServerMission'%(usr), ignore_existing=True)
            sftp.mkdir('/home/%s/MultiServerMission/%s'%(usr, time_mark), ignore_existing=True)
            src_path = '/home/%s/MultiServerMission/%s/src'%(usr, time_mark)
            try:
                # 上传整个项目（忽略缓存和结果目录）
                sftp.mkdir(src_path, ignore_existing=False)
                sftp.put_dir('./', src_path, ignore_list=['__pycache__','TEMP','ZHECKPOINT'])
                sftp.close()
                print紫('upload complete')
            except:
                sftp.close()
                print紫('do not need upload')

        # 打印 attach 指令（供用户手动进入 byobu 会话查看）
        print('byobu attach -t %s'%time_mark_only)
        addr_ip, addr_port = addr.split(':')
        print亮蓝("Attach cmd: ssh %s@%s -p %s -t \"byobu attach -t %s\""%(usr, addr_ip, addr_port, time_mark_only))
        
        # ---- 用 byobu 创建独立会话运行实验（后台运行，断开连接不中断）----
        # 步骤 1：创建新的 byobu 会话
        stdin, stdout, stderr = ssh.exec_command(command='byobu new-session -d -s %s'%time_mark_only, timeout=1)
        print亮紫('byobu new-session -d -s %s'%time_mark_only)
        time.sleep(1)

        # 步骤 2：在会话中新建一个窗口（每个 run 一个窗口）
        byobu_win_name = '%s--run-%d'%(time_mark_only, ith_run)
        stdin, stdout, stderr = ssh.exec_command(command='byobu new-window -t %s'%time_mark_only, timeout=1)
        print亮紫('byobu new-window -t %s'%time_mark_only)
        time.sleep(1)

        # 步骤 3：发送 cd 命令切换工作目录
        cmd = 'cd  ' + src_path
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        print亮紫('byobu send-keys "%s" C-m'%cmd)
        time.sleep(1)

        # 步骤 4：发送环境信息写入日志
        cmd = ' '.join(['echo',  str(get_info(script_path)) ,'>>', './private_remote_execution.log'])
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        print亮紫('byobu send-keys "%s" C-m'%cmd)
        time.sleep(1)

        # 步骤 5：发送最终训练命令 'python main.py --cfg xxx.json'
        cmd = ' '.join(final_arg_list[ith_run])
        stdin, stdout, stderr = ssh.exec_command(command='byobu send-keys -t %s "%s" C-m'%(time_mark_only, cmd), timeout=1)
        print亮紫('byobu send-keys "%s" C-m'%cmd)
        time.sleep(1)

        print亮蓝("command send is done!")
        time.sleep(2)

    # ---- 统一 worker：根据模式选择本地或远程执行 ----
    def worker(ith_run):
        if n_run_mode[ith_run] is None: 
            local_worker(ith_run)     # 本机
        else:
            remote_worker(ith_run)    # 远程

    # ---- 清理工具：递归终止进程树 ----
    def clean_process(pid):
        import psutil
        parent = psutil.Process(pid)
        for child in parent.children(recursive=True):
            try:
                print亮红('sending Terminate signal to', child)
                child.terminate()      # 先优雅终止
                time.sleep(5)
                print亮红('sending Kill signal to', child)
                child.kill()           # 再强制杀死
            except: pass
        parent.kill()

    def clean_up():
        """退出时清理所有子进程"""
        print亮红('clean up!')
        parent_pid = os.getpid()   # 当前进程
        clean_process(parent_pid)

    # ---- Step 6: 双重确认 + 倒计时 ----
    input('Confirm execution? 确认执行?')
    input('Confirm execution! 确认执行!')

    t = 0
    while (t >= 0):
        print('Counting down ', t)
        time.sleep(1)
        t -= 1

    # ---- Step 7: 串行分发所有 run ----
    DELAY = 60   # 每个 run 之间的启动延迟（秒）
    for ith_run in range(n_run):
        worker(ith_run)
        for i in range(DELAY):
            time.sleep(1)

    print('all submitted')
