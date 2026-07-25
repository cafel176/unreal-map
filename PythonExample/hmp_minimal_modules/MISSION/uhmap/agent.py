"""
智能体数据模型模块
===============================
定义实验环境中的智能体（Agent）对象，负责将 JSON 格式的观测数据（来自游戏服务器）
转换为本地 Python 属性，并提供位置、速度、朝向等运动学状态的便捷访问。

核心功能:
    1. 通过 agent_json2local_attrs 映射表，将 JSON 字段名映射为本地属性名
    2. 自动将 3D 坐标转为 numpy 数组，并截取前两维作为 2D 坐标
    3. 根据 alive 标志决定是否更新属性（死亡的智能体不更新）
"""
import numpy as np
from .actset_lookup import agent_json2local_attrs


class Agent(object):
    '''
    单个智能体的数据模型

    存储实验环境中一个智能体的所有状态信息，包括：
        - 队伍归属信息（team, team_id）
        - 唯一标识（uid）
        - 位置与运动状态（pos2d, pos3d, vel2d, vel3d, yaw）
        - 缩放信息（scale, scale3d）
        - 其他动态属性（由 agent_json2local_attrs 定义）

    Attributes:
        team (str): 智能体所属队伍名称
        team_id (int): 在队伍内部的编号
        uid (int): 智能体的全局唯一标识符
        attrs (list): JSON字段到本地属性的映射表
        pos3d (np.ndarray): 3D位置坐标 [x, y, z]，初始为 NaN
        pos2d (np.ndarray): 2D位置坐标 [x, y]，初始为 NaN
        vel3d (np.ndarray): 3D速度向量 [vx, vy, vz]
        vel2d (np.ndarray): 2D速度向量 [vx, vy]
        scale3d (np.ndarray): 3D缩放因子
        scale (float): X轴缩放因子
        yaw (float): 偏航角（绕Y轴的旋转角度）
        alive (bool): 是否存活
    '''
    def __init__(self, team, team_id, uid) -> None:
        '''
        初始化智能体

        Args:
            team (str): 队伍名称（如 "blue_team", "red_team"）
            team_id (int): 在队伍内部的编号
            uid (int): 全局唯一标识符
        '''
        self.team = team
        self.team_id = team_id
        self.uid = uid

        # 加载 JSON 字段到本地属性的映射表
        # agent_json2local_attrs 是一个二元组列表，每个元素为 (json_field_name, local_attr_name)
        self.attrs = agent_json2local_attrs
        for attr_json, attr_agent in self.attrs:
            setattr(self, attr_agent, None)  # 预置所有属性为 None

        # 位置和运动状态初始化为 NaN
        self.pos3d = np.array([np.nan, np.nan, np.nan])
        self.pos2d = np.array([np.nan, np.nan])

    def update_agent_attrs(self, dictionary):
        '''
        根据 JSON 字典更新智能体的所有属性

        此方法从环境返回的完整状态字典中提取当前智能体对应的数据，
        更新本地维护的 Agent 对象。如果智能体已死亡，只更新 alive 标志，
        不更新其他属性以保留死亡时的最后状态。

        Args:
            dictionary (dict): 包含此智能体所有状态的 JSON 字典，
                               键为 agent_json2local_attrs 中的 JSON 字段名

        Raises:
            AssertionError: 如果智能体存活但数据标记为 invalid
            AssertionError: 如果本地 uid 与远程 uid 不一致
        '''
        if not dictionary['agentAlive']:
            # 智能体已死亡，仅标记 alive=False，其他属性保持最后状态不变
            self.alive = False
        else:
            # 智能体存活，确保数据有效
            assert dictionary['valid']

            # 使用映射表逐个更新属性
            for attr_json, attr_agent in self.attrs:
                setattr(self, attr_agent, dictionary[attr_json])

            # 验证 UID 一致性
            assert self.uid == self.uid_remote

            # 位置坐标：从 3D 数组转换为 numpy array
            self.pos3d = np.array(self.location)      # (x, y, z)
            self.pos2d = self.pos3d[:2]                # (x, y)，仅保留水平分量

            # 速度向量
            self.vel3d = np.array(self.velocity)       # (vx, vy, vz)
            self.vel2d = self.pos3d[:2]                # (vx, vy)

            # 缩放因子
            self.scale3d = np.array(self.scale3)       # (sx, sy, sz)
            self.scale = self.scale3[0]                # X方向缩放作为主力缩放

            # 偏航角（绕Y轴旋转）
            self.yaw = self.rotation[0]
