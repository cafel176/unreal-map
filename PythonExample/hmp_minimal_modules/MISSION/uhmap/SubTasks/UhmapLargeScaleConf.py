"""
大规模对抗场景配置（UhmapLargeScaleConf）
===============================
定义了一个 10v10 的大规模地面对抗场景智能体配置。

智能体组成：
    - 队伍 0：5 个 RLA_CAR_Laser + 5 个 RLA_CAR，共 10 个
    - 队伍 1：5 个 RLA_CAR_Laser + 5 个 RLA_CAR，共 10 个
    - 总计 20 个智能体，全部在地面初始化

场景参数：
    - 观测向量长度：23
    - 观测实体数：11
    - 动作格式：多数字编码（Multi-Digit）
"""


class SubTaskConfig():
    '''子任务配置类，定义智能体阵容和场景参数'''

    # 智能体列表：20 个智能体，分两队，每队 10 个
    agent_list = [
        # ====== 队伍 0（蓝队）======
        {'team': 0, 'tid': 0, 'uid': 0,  'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 1, 'uid': 1,  'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 2, 'uid': 2,  'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 3, 'uid': 3,  'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 4, 'uid': 4,  'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 5, 'uid': 5,  'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 6, 'uid': 6,  'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 7, 'uid': 7,  'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 8, 'uid': 8,  'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 0, 'tid': 9, 'uid': 9,  'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},

        # ====== 队伍 1（红队）======
        {'team': 1, 'tid': 0, 'uid': 10, 'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 1, 'uid': 11, 'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 2, 'uid': 12, 'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 3, 'uid': 13, 'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 4, 'uid': 14, 'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 5, 'uid': 15, 'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 6, 'uid': 16, 'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 7, 'uid': 17, 'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 8, 'uid': 18, 'n_team_agent': 10, 'type': 'RLA_CAR_Laser', 'init_fn_name': 'init_ground'},
        {'team': 1, 'tid': 9, 'uid': 19, 'n_team_agent': 10, 'type': 'RLA_CAR',       'init_fn_name': 'init_ground'},
    ]

    # 每个智能体的观测向量长度
    obs_vec_length = 23

    # 观测中包含的实体数量（包括自身、友方和敌方）
    obs_n_entity = 11

    # 动作格式：多数字编码（Multi-Digit）
    ActionFormat = 'Multi-Digit'
