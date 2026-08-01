"""
批量实验执行脚本（mprofile.py）
=====================================
核心作用：以"脚本即配置"的方式批量运行多个实验（本机多 GPU 并行）。
与 batch_exp.py 类似，但它是直接手写的批量实验调度脚本，而非通用函数。

特点：
  - 通过顶部 conf_override 定义多个 run 的参数差异（每个 run 用不同 GPU / seed / note）
  - 展开 base_conf 为 n_run 个独立 .json 配置
  - 用多线程并行启动 n_run 个 'python main.py --cfg xxx.json' 子进程（错峰启动）
  - 主线程监控所有子进程，全部结束后退出

与 batch_exp.py 的区别：
  - batch_exp.py：通用函数 run_batch_exp()，支持本地/远程 byobu 分发
  - mprofile.py：独立的脚本级配置 + 多线程本机并行
"""
import subprocess
import threading
import copy, os
import time
import json
from UTIL.colorful import *
# test sync to github
# ubuntu command to kill process: kill -9 $(ps -ef | grep fuqingxu |grep python | grep -v grep | awk '{print $ 2}')

arg_base = ['python', 'main.py']
log_dir = '%s/'%time.strftime("%Y-%m-%d-%H:%M:%S", time.localtime())
run_group = "bench"
# base_conf = 'train.json'

n_run = 4                                   # 实验数量

n_run_mode = ['local', 'remote']            # 执行模式（local=本机, remote=远程）

# ================= 各 run 的参数覆盖 =================
# 每个 key 形如 "模块路径->类名-->参数名"，值为长度 = n_run 的列表（每个 run 一个值）
conf_override = {
    # 实验备注名（用于区分日志目录）
    "config.py->GlobalConfig-->note":       
                [
                    "train_origin_T(5itf) t5",
                    "train_origin_T(5itf) t6",
                    "train_origin_T(5itf) t7",
                    "train_origin_T(5itf) t8",
                ],

    # 随机卡死概率（场景配置）
    "MISSION.collective_assult.collective_assult_parallel_run.py->ScenarioConfig-->random_jam_prob":       
                [
                    0.05,
                    0.05,
                    0.05,
                    0.05,
                ],

    # 随机种子（每个 run 不同，保证实验可重复且相互独立）
    "config.py->GlobalConfig-->seed":       
                [
                    22222221,
                    22222222,
                    22222223,
                    22222224,
                ],
    # GPU 设备分配（每个 run 用不同 GPU：cuda:0~3）
    "config.py->GlobalConfig-->device":       
                [
                    "cuda:0",
                    "cuda:1",
                    "cuda:2",
                    "cuda:3", 
                ],
    # GPU 共享组（全为 off，即不与其他进程共享 GPU 显存）
    "config.py->GlobalConfig-->gpu_party":       
                [
                    "off",
                    "off",
                    "off",
                    "off",
                ],
}

# ================= 基础配置模板 =================
base_conf = {
    "config.py->GlobalConfig": {
        "note": "example experiment",                   # 实验备注
        "env_name": "collective_assult",                # 环境名（见 env_router.py）
        "env_path": "MISSION.collective_assult",        # 环境路径
        "draw_mode": "Img",                             # 数据绘图模式
        "num_threads": "64",                            # 并行环境（线程）数
        "report_reward_interval": "64",                 # 奖励上报间隔
        "test_interval": "2048",                        # 每 N 个 episode 测试一次
        "fold": "1",                                    # 为 IPC 效率设计的折叠参数
        "seed": 22222222,                               # 随机种子
        "backup_files": [                               # 需要备份的代码文件
            "example.jsonc",
            "ALGORITHM/conc",
            "MISSION/collective_assult/envs/collective_assult_env.py"
        ],
        "device": "cuda:0",                             # 计算设备
        "gpu_party": "Cuda0-Party0",                    # GPU 共享组
        "upload_after_test": True                       # 测试后上传日志
    },

    "UTIL.exp_upload.py->DataCentralServer": {          # 中央日志服务器配置
        "addr": "172.18.112.16", 
        "usr": "fuqingxu", 
        "pwd": "clara"
    },

    "MISSION.collective_assult.collective_assult_parallel_run.py->ScenarioConfig": {   # 场景配置
        "size": "5",
        "random_jam_prob": 0.05,
        "introduce_terrain": "True",
        "terrain_parameters": [0.05, 0.2],
        "num_steps": "180",
        "render": "False",
        "render_with_unity": "False",
        "MCOM_DEBUG": "False",
        "render_ip_with_unity": "cn-cd-dx-1.natfrp.cloud:55861",
        "half_death_reward": "True",
        "TEAM_NAMES": [                                 # 使用的算法
            "ALGORITHM.conc.foundation->ReinforceAlgorithmFoundation"
        ]
    },
    "ALGORITHM.conc.foundation.py->AlgorithmConfig": {  # 算法配置
        "n_focus_on": 2,
        "actor_attn_mod": "False",
        "extral_train_loop": "False",
        "lr": 0.0005,
        "ppo_epoch": 24,
        "train_traj_needed": "64",
        "load_checkpoint": False
    }
}


# ================= Step 1: 创建日志/配置目录 =================
assert '_' not in run_group, ('下划线的显示效果不好')
exp_log_dir = log_dir+'exp_log'      # 运行日志目录
if not os.path.exists('PROFILE/%s'%exp_log_dir):
    os.makedirs('PROFILE/%s'%exp_log_dir)
exp_json_dir = log_dir+'exp_json'    # 生成的配置目录
if not os.path.exists('PROFILE/%s'%exp_json_dir):
    os.makedirs('PROFILE/%s'%exp_json_dir)


# ================= Step 2: 展开配置并生成每个 run 的 .json =================
new_json_paths = []
for i in range(n_run):
    conf = copy.deepcopy(base_conf)                     # 深拷贝基础配置
    new_json_path = 'PROFILE/%s/run-%d.json'%(exp_json_dir, i+1)
    for key in conf_override:
        assert n_run == len(conf_override[key]), ('检查！n_run是否对应')
        tree_path, item = key.split('-->')              # 拆类路径和参数名
        conf[tree_path][item] = conf_override[key][i]   # 用第 i 个值覆盖
    with open(new_json_path,'w') as f:
        json.dump(conf, f, indent=4)                    # 写独立配置文件
    print(conf)
    new_json_paths.append(new_json_path)

# ================= Step 3: 组装命令行 =================
final_arg_list = []
printX = [print红,print绿,print黄,print蓝,print紫,print靛,print亮红,print亮绿,print亮黄,print亮蓝,print亮紫,print亮靛]

for ith_run in range(n_run):
    final_arg = copy.deepcopy(arg_base)
    final_arg.append('--cfg')
    final_arg.append(new_json_paths[ith_run])
    final_arg_list.append(final_arg)
    print('')

def worker(ith_run):
    """
    单个实验的执行函数（在子线程中运行）。

    Args:
        ith_run: 实验索引

    步骤：
        1. 打开 run 日志文件（PROFILE/.../run-N.log）
        2. 用彩色打印命令
        3. subprocess.run 阻塞式运行 'python main.py --cfg xxx.json'
    """
    log_path = open('PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1), 'w+')
    printX[ith_run%len(printX)](final_arg_list[ith_run])
    res = subprocess.run(final_arg_list[ith_run], stdout=log_path, stderr=log_path)
    print('worker end')

def clean_process(pid):
    """
    递归终止一个进程及其所有子进程。

    Args:
        pid: 进程 ID
    """
    import psutil
    parent = psutil.Process(pid)
    for child in parent.children(recursive=True):
        try:
            print亮红('sending Terminate signal to', child)
            child.terminate()   # 优雅终止
            time.sleep(5)
            print亮红('sending Kill signal to', child)
            child.kill()        # 强制杀死
        except: pass
    parent.kill()

def clean_up():
    """程序退出时清理所有子进程"""
    print亮红('clean up!')
    parent_pid = os.getpid()   # my example
    clean_process(parent_pid)


if __name__ == '__main__':
    # ---- Step 4: 双重确认 + 倒计时 ----
    input('确认执行？')
    input('确认执行！')

    t = 0
    while (t >= 0):
        print('运行倒计时：', t)
        time.sleep(1)
        t -= 1

    # ---- Step 5: 多线程并行启动所有 run（错峰 3 秒）----
    threads = [ threading.Thread( target=worker,args=(ith_run,) ) for ith_run in range(n_run) ]
    for thread in threads:
        thread.setDaemon(True)
        thread.start()
        print('错峰执行，启动', thread)
        DELAY = 3
        for i in range(DELAY):
            print('\r 错峰执行，启动倒计时%d     '%(DELAY-i), end='', flush=True)
            time.sleep(1)

    # ---- Step 6: 注册清理函数，监控子进程直到全部结束 ----
    from atexit import register
    register(clean_up)
    while True:
        is_alive = [thread.is_alive() for thread in threads]   # 检查各线程存活状态
        if any(is_alive):
            time_now = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()) 
            print(time_now, 'I am still running!', is_alive)
            print靛('current scipt:%s, current log:%s'%(os.path.abspath(__file__), 'PROFILE/%s/run-%d.log'%(exp_log_dir, ith_run+1)))
            time.sleep(60)   # 每分钟检查一次
        else:
            break            # 所有线程结束
    print('[profile] All task done!')
    for thread in threads:
        thread.join()
