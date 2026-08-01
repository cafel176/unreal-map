"""
多服务器实验结果抓取工具（fetch_multiserver.py）
=====================================================
核心作用：从多台远程 worker 服务器上，将实验产生的结果（ZHECKPOINT 检查点目录）
批量下载到本地 ./fetch/ 目录。

使用前提：
  - 远程服务器已安装并配置好 SSH 访问（见 n_run_mode 中的地址/用户名/密码）
  - 远程服务器上存在 ./MultiServerMission/<exp_time>/src/ZHECKPOINT/ 目录结构

主要流程：
  1. 遍历 n_run_mode 中的每台远程服务器
  2. 列出远程 ./MultiServerMission/ 下的所有实验目录（按时间命名）
  3. 过滤出符合时间范围（after_date 之后 / consider_days 之内）的实验
  4. 对每个实验，下载其 ZHECKPOINT 检查点目录到本地 ./fetch/<exp_time>/
"""
from UTIL.exp_helper import get_ssh_sftp
from UTIL.colorful import *
import time,os

# 待抓取的远程服务器配置列表（SSH 登录信息）
n_run_mode = [
    # {   # @1
    #     "addr": "172.18.116.149:2233",
    #     "usr": "hmp",
    #     "pwd": "hmp"
    # },
    # {   # @2
    #     "addr": "172.18.116.150:2233",
    #     "usr": "fuqingxu",
    #     "pwd": "clara"
    # },
    {   # @3 当前启用的服务器
        "addr": "172.18.116.149:2233",
        "usr": "fuqingxu",
        "pwd": "clara"
    }
]
download_dir = './fetch/'                  # 本地下载目录
after_date = '2022-03-22-17-22-00'         # 只下载此时间之后的实验（下限）
consider_days = None                       # 下载窗口天数（None 表示由 after_date 推导）

info_list = {}     # 记录每台服务器/实验的元信息
to_download = {}   # 待下载列表

# ================= 主流程：遍历所有服务器 =================
for ith_run in range(len(n_run_mode)):
    # ---- Step 1: 解析并连接当前服务器 ----
    addr = n_run_mode[ith_run]['addr']
    usr = n_run_mode[ith_run]['usr']
    pwd = n_run_mode[ith_run]['pwd']
    ssh, sftp = get_ssh_sftp(addr, usr, pwd)    # 建立 SSH + SFTP 连接

    # ---- Step 2: 列出远程所有实验目录 ----
    experiments_path = sftp.listdir(path='./MultiServerMission/')   # 实验目录列表（按时间命名）
    experiments_path = reversed(sorted(experiments_path))           # 从最早到最晚排序

    # ---- Step 3: 逐实验判断是否在下载时间窗口内 ----
    for index, exp_time in enumerate(experiments_path):
        # 将实验时间字符串转成时间戳
        time_then = time.mktime(time.strptime(exp_time,"%Y-%m-%d-%H:%M:%S"))
        time_now = time.mktime(time.localtime())
        diff_time_days = (time_now - time_then)/3600/24   # 距今天数

        # 若未显式指定窗口天数，则用 after_date 推导
        if consider_days is None:
            consider_days = (time_now - time.mktime(time.strptime(after_date,"%Y-%m-%d-%H-%M-%S")))/3600/24
        # 超出窗口天数的实验跳过（太早的实验不下载）
        if diff_time_days > consider_days: continue

        # ---- Step 4: 检查该实验是否有 ZHECKPOINT 检查点目录 ----
        path_ckpt = './MultiServerMission/%s/src/ZHECKPOINT/'%exp_time   # 远程检查点路径
        try:
            list_of_sub_exp = sftp.listdir(path=path_ckpt)               # 列出检查点下的子实验
        except:
            print('No ZHECKPOINT directory found!')
            continue   # 无检查点目录则跳过该实验

        # ---- Step 5: 记录元信息并打印 ----
        key = str(ith_run)+'-'+str(index)    # 生成唯一键：服务器索引-实验索引
        print亮绿(key,':',exp_time)
        for sep in list_of_sub_exp:
            print亮紫('\t- ',sep)           # 打印该实验下的子实验
        info_list[key] = {'ith_run':ith_run, 'index':index, 'path':path_ckpt}

        # ---- Step 6: 下载检查点目录到本地 ----
        target_path = (download_dir+'/%s/'%exp_time.replace(':','-'))    # 本地目标路径
        try:
            os.mkdir(target_path)                                        # 创建本地目录
            sftp.get_dir(source=path_ckpt,target=target_path)            # 递归下载！
        except BaseException as e:
            print('This directory already exists, skipping:', target_path)  # 已存在则跳过

print('download complete')
