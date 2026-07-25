"""
对抗场景配置（UhmapAdversialConf）
===============================
定义 10v10 多兵种对抗场景的智能体阵容配置。

阵容组成（每队 10 个智能体）：
    - 2 个无人机（RLA_UAV_Support）— 空中单位，高速远程
    - 4 个标准车辆（RLA_CAR）— 地面单位，均衡型
    - 4 个激光坦克（RLA_CAR_Laser）— 地面单位，高血量高伤害

智能体排列顺序决定了它们在场景中的初始化位置（交叉排列）。
"""


class SubTaskConfig():
    '''子任务配置类，定义智能体阵容和场景参数'''

    # 智能体列表：20 个智能体，分两队，每队 10 个
    # 每队构成：2 无人机 + 4 车辆 + 4 坦克（交叉排列）
    agent_list = [
        # ====== 队伍 0（蓝队）======
        {"team": 0,  "type": "RLA_UAV_Support",  "init_fn_name": "init_air"},          # 无人机
        {"team": 0,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},         # 标准车辆
        {"team": 0,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},    # 激光坦克
        {"team": 0,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 0,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 0,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 0,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 0,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 0,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 0,  "type": "RLA_UAV_Support",  "init_fn_name": "init_air"},          # 无人机

        # ====== 队伍 1（红队）======
        {"team": 1,  "type": "RLA_UAV_Support",  "init_fn_name": "init_air"},          # 无人机
        {"team": 1,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 1,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 1,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 1,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 1,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 1,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 1,  "type": "RLA_CAR",          "init_fn_name": "init_ground"},
        {"team": 1,  "type": "RLA_CAR_Laser",    "init_fn_name": "init_ground_tank"},
        {"team": 1,  "type": "RLA_UAV_Support",  "init_fn_name": "init_air"},          # 无人机
    ]

    # 每个智能体的观测向量长度
    obs_vec_length = 23

    # 观测中包含的实体数量（自身 + 友方 + 敌方）
    obs_n_entity = 11

    # 动作格式：多数字编码（Multi-Digit）
    ActionFormat = 'Multi-Digit'
