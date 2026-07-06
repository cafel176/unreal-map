import time
import numpy as np
from UTIL.colorful import *
from UTIL.config_args import ChainVar



'''
    GlobalConfig: 此配置类将通过 JSONC 注入新的设置。
    (例如，通过 ```python main.py --cfg example.jsonc``` 覆盖配置)
    (顾名思义，ChainVars 在配置注入时会与其'关联的'变量一起变化)
    (请参阅 UTIL.config_args 了解这个高级技巧的工作原理。)

    * 解释一个非常重要的设置选项： 
        - align_episode (True/False):
            在对齐模式下，所有线程同步开始新的回合，
            这意味着提前结束的环境线程必须'等待'其他线程才能重新开始
            如果设置为 'False'，线程不会互相等待，会在 'done' 时立即 '重置'

        - note (str):
            请认真使用 note 设置来命名你的实验。
            note 决定了单个实验结果的存储位置。
            例如，如果 note='conc'，实验中产生的所有内容都会保存在 ZHECKPOINT/conc/* 中，
            包括图片、保存的 PyTorch 模型等。

        - env_name:
            选择要使用的任务/环境，
            可用环境字典请参见 ./MISSION/env_router.py。

        - env_path:
            所选任务的路径。实际上 hmp 根本不需要这个设置，
            它存在这里只是为了再次确认你选择了正确的任务环境。

    * 为什么算法选择不在这里？！
        是任务（环境）选择算法！请前往任务配置！
        重要提示：
            - hmp 选择一个任务，
            - 任务选择算法。
        事实上，如果在环境中有两个队伍，
        你可以选择两种不同的算法在同一环境中对抗！
            - 请前往 ./MISSION/env_router.py 查看你的环境配置 ScenarioConfig 写在哪里，
            - 请设置 ```TEAM_NAMES``` 包含你喜欢的算法路径
'''


class GlobalConfig(object): # ADD_TO_CONF_SYSTEM //请勿移除此注释//
    align_episode = True                                # ! 请优先理解此配置

    env_name = 'sr_tasks->cargo'                        # 使用哪个环境，参见 ./MISSION/env_router.py
    env_path = 'MISSION.sr_tasks.multiagent.cargo'      # 环境路径，二次检查以防选错
    draw_mode = 'OFF'                                   # 'Img','Threejs','Web','Native' 
    activate_logger = True                              # 启用数据绘图（未使用 TensorBoard，因为我不喜欢它）
    data_logger = '自动加载，请勿更改此变量！'           # 启用数据绘图（未使用 TensorBoard，因为我不喜欢它）
    resume_mod = False                                  # 恢复未完成的任务
    mt_act_order = 'old_method'                         # 恢复未完成的任务
    mt_parallel = False                                 # 恢复未完成的任务

    seed = np.random.randint(0, 100000)                 # numpy 和 pytorch 的随机种子

    # ! 警告：note 同时决定实验日志的存储位置，通常在 ./ZHECKPOINT/$note/*
    note = 'more_testing'                               # 以防你忘记本次训练的目的，写个备注吧
    logdir = './ZHECKPOINT/%s/'%note
    logdir_cv = ChainVar(lambda note: './ZHECKPOINT/%s/'%note, chained_with=['note']) 
    recall_previous_session = False                     # 继续之前中断的训练会话

    test_only = False                                   # 仅测试不训练，控制发送给算法侧的标志位
    test_logger = 'test_only_profile.txt'               # 日志路径，实验性功能，将胜率写入文件

    device = 'cpu'                                      # 当前PyTorch环境无CUDA支持，暂用CPU。可选: 'cpu'、'cuda'、'cuda:3'
    gpu_party = 'off'                                   # GPU显存宝贵！将多个训练进程分配到一个'组'，它们将共享GPU显存
    manual_gpu_ctl = False                              # 自动变量，请勿修改！
    gpu_fraction = 1.0                                  # 最大GPU显存使用百分比，例如 0.5 表示使用一半显存

    num_threads = 64                                    # 运行 N 个并行环境，一个'环境'被称为一个'线程'
    fold = 1                                            # 一个'Linux进程'可以处理多个环境('线程')，在 (N//fold) 个进程上运行 N 个并行环境
                                                        # 这种'折叠'设计是为了IPC效率，你可以感谢 Python GIL 带来的这种奇怪设计... 
    
    n_parallel_frame = int(5e6)                         # 要运行的帧数（每帧中所有并行环境各执行一步）
    max_n_episode = int(2e5)                            # 最大回合数

    use_float64 = False                                 # 在 numpy->tensor 转换时强制使用 float64

    interested_team = 0                                 # 关注的队伍，用于奖励记录
    interested_agent_num = 50                           # 关注的智能体数量，用于奖励记录
    interested_agent_uid = range(0,50)                  # 关注智能体的索引，用于奖励记录
    interested_agent_uid_cv = ChainVar(lambda interested_agent_num:range(0,interested_agent_num), chained_with=['interested_agent_num']) 

    report_reward_interval = num_threads                # 报告间隔
    report_reward_interval_cv = ChainVar(lambda num_threads:num_threads, chained_with=['num_threads'])

    train_time_testing = True                           # 允许 hmp 每隔 test_interval 回合测试算法策略
    test_interval = 32*num_threads                      # 测试间隔
    test_interval_cv = ChainVar(lambda num_threads:4*num_threads, chained_with=['num_threads'])

    test_epoch = 32 if num_threads <= 32 else num_threads    # 测试轮数
    test_epoch_cv = ChainVar(lambda num_threads: 32 if num_threads <= 32 else num_threads, chained_with=['num_threads'])

    ScenarioConfig = '此 ScenarioConfig 变量稍后将在 ./MISSION/env_router.py 中自动链接到任务配置'


    backup_files = []                                   # 每次运行时需要备份的文件列表
    hmap_logger = None                                  # 这只是一个全局日志器
    heartbeat_on = True                                 # 一些花哨的命令行视觉效果，用于显示环境正在运行
    
    cfg_ready = False                                   # 请勿修改！当 JSON 配置全部锁定并加载完成后会自动设为 True

    # ! 将 "./ZHECKPOINT/$note" 上传到数据存储服务器 
    allow_res_upload = True                             # 退出时将结果上传到数据存储服务器
    upload_after_test = False                           # 完成测试运行后将结果上传到数据存储服务器
    machine_info = '自动加载，请勿更改此变量！'
    remote_server_ops = ""
    # KEY = {"addr": None, "usr":None, "pwd":None}        # 数据存储服务器的IP地址、用户名和密码