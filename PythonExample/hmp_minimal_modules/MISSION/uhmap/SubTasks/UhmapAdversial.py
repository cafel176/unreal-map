"""
对抗环境主场景模块（UhmapAdversial）
===============================
实现 10v10 对抗环境的核心逻辑，包括：

核心功能：
    1. 观测构建（make_obs）— 从游戏引擎响应构建智能体中心化的观测张量
       - 智能体自我观测（UID 二进制编码 + 位置/速度/血量等）
       - 敌方观测（按距离排序，区分可视/不可视）
       - 友方观测（按距离排序，自身排第一位）
       - 游戏关键物体观测（如据点）
    2. 奖励与胜负判定（gen_reward_and_win）
       - 击杀奖励/惩罚
       - 超时后按存活数和总血量判定胜负
    3. 智能体初始化（init_ground / init_ground_tank / init_air）
       - 地面车辆（高血量、中等速度）
       - 地面坦克（高血量、高伤害、慢速度）
       - 空中无人机（低血量、高速度、远射程）

观测构建流程：
    - 每步从游戏引擎获取所有智能体的位置和状态
    - 计算距离矩阵，按距离排序筛选最近的敌方和友方
    - 区分可视/不可视实体（基于观测范围 OBS_RANGE=1500）
    - 输出形状: (n_agents, MAX_OPP+MAX_ALL, CORE_DIM) = (20, 10, 23)
"""
import json, copy, re, inspect, os
import numpy as np
from UTIL.tensor_ops import my_view, repeat_at
from ...common.base_env import RawObsArray
from ..actset_lookup import digit2act_dictionary, AgentPropertyDefaults
from ..actset_lookup import decode_action_as_string
from ..agent import Agent
from ..uhmap_env_wrapper import UhmapEnv, ScenarioConfig
from .UhmapAdversialConf import SubTaskConfig
from .cython_func import tear_num_arr
from .SubtaskCommonFn import UhmapCommonFn


class UhmapAdversial(UhmapCommonFn, UhmapEnv):
    '''
    对抗场景主类

    继承自 UhmapCommonFn（通用功能函数）和 UhmapEnv（环境封装基类），
    实现了智能体观测构建和奖励计算等功能。

    Attributes:
        SubTaskConfig: 子任务配置类（从 UhmapAdversialConf 导入）
        uid_binary: 预计算的 UID 二进制编码表
    '''
    def __init__(self, rank) -> None:
        super().__init__(rank)
        self.observation_space = self.make_obs(get_shape=True)
        self.SubTaskConfig = SubTaskConfig
        # 验证导入的 SubTaskConfig 文件名与当前类名匹配
        assert os.path.basename(inspect.getfile(SubTaskConfig)) == type(self).__name__ + 'Conf.py', \
            ('make sure you have imported the correct SubTaskConfig class')

    def extract_key_gameobj(self, resp):
        '''
        从游戏响应中提取关键游戏物体（如据点）

        Args:
            resp (dict): 游戏引擎的完整响应

        Returns:
            list: 关键物体数组
        '''
        keyObjArr = resp['dataGlobal']['keyObjArr']
        return keyObjArr

    def gen_reward_and_win(self, resp):
        '''
        根据游戏事件生成奖励并判定胜负

        奖励规则：
            - 每击杀一个敌方智能体：击杀方团队 +0.1，被击杀方团队 -0.05
            - 获胜方团队额外 +1，失败方 -1
            - 平局（双方同归于尽）双方均 -1

        超时判定（WinTeam < 0）：
            - 按存活智能体数量判定
            - 存活数相等时按总血量判定
            - 总血量仍相等则判定平局

        Args:
            resp (dict): 游戏引擎的完整响应

        Returns:
            tuple: (reward, WinningResult)
                - reward (list[float]): 长度为 n_teams 的奖励列表
                - WinningResult (dict or None): 胜负结果字典
                    {'team_ranking': [0,1] 或 [1,0] 或 [-1,-1], 'end_reason': str}
        '''
        reward = [0] * self.n_teams
        events = resp['dataGlobal']['events']
        WinningResult = None
        for event in events:
            event_parsed = self.parse_event(event)
            if event_parsed['Event'] == 'Destroyed':
                # 智能体被摧毁：死亡方团队扣分，击杀方团队加分
                team = self.find_agent_by_uid(event_parsed['UID']).team
                reward[team] -= 0.05      # 死亡方
                reward[1 - team] += 0.10   # 击杀方

            if event_parsed['Event'] == 'EndEpisode':
                EndReason = event_parsed['EndReason']
                WinTeam = int(event_parsed['WinTeam'])

                if WinTeam < 0:
                    # 超时结束：按存活智能体数量判定
                    agents_left_each_team = [0 for _ in range(self.n_teams)]
                    for a in self.agents:
                        if a.alive:
                            agents_left_each_team[a.team] += 1
                    WinTeam = np.argmax(agents_left_each_team)

                    # <<1>> 存活数相等 → 按总血量判定
                    if agents_left_each_team[WinTeam] == agents_left_each_team[1 - WinTeam]:
                        hp_each_team = [0 for _ in range(self.n_teams)]
                        for a in self.agents:
                            if a.alive:
                                hp_each_team[a.team] += a.hp
                        WinTeam = np.argmax(hp_each_team)

                        # <<2>> 总血量也相等 → 平局
                        if hp_each_team[WinTeam] == hp_each_team[1 - WinTeam]:
                            WinTeam = -1

                if WinTeam >= 0:
                    WinningResult = {
                        "team_ranking": [0, 1] if WinTeam == 0 else [1, 0],
                        "end_reason": EndReason
                    }
                    reward[WinTeam] += 1
                    reward[1 - WinTeam] -= 1
                else:
                    # 平局：双方均扣分
                    WinningResult = {
                        "team_ranking": [-1, -1],
                        "end_reason": EndReason
                    }
                    reward = [-1 for _ in range(self.n_teams)]
        return reward, WinningResult

    @staticmethod
    def item_random_mv(src, dst, prob, rand=False):
        '''
        以一定概率将 src 中的元素随机移动到 dst

        用于实现"可见性随机抖动"——部分可见的实体可能随机变得不可见，
        模拟感知的不确定性。

        Args:
            src: 源数组（要移出的元素）
            dst: 目标数组（接收移入的元素）
            prob: 每个元素被移出的概率
            rand: 是否先打乱 src

        Returns:
            tuple: (移出后的 src, 接收后的 dst)
        '''
        assert len(src.shape) == 1
        assert len(dst.shape) == 1
        if rand:
            np.random.shuffle(src)
        len_src = len(src)
        n_mv = (np.random.rand(len_src) < prob).sum()
        item_mv = src[range(len_src - n_mv, len_src)]
        src = src[range(0, 0 + len_src - n_mv)]
        dst = np.concatenate((item_mv, dst))
        return src, dst

    @staticmethod
    def get_binary_array(n_int, n_bits=8, dtype=np.float32):
        '''
        将整数数组转换为二进制编码矩阵

        将每个整数编码为 n_bits 位的二进制表示，用于 UID 的独热式编码。

        Args:
            n_int: 整数数组
            n_bits: 编码位数
            dtype: 输出类型

        Returns:
            np.ndarray: 形状 (*n_int.shape, n_bits) 的二进制编码矩阵
        '''
        arr = np.zeros((*n_int.shape, n_bits), dtype=dtype)
        for i in range(n_bits):
            arr[:, i] = (n_int % 2 == 1).astype(int)
            n_int = n_int / 2
            n_int = n_int.astype(np.int8)
        return arr

    def make_obs(self, resp=None, get_shape=False):
        '''
        构建所有智能体的中心化观测

        从游戏引擎响应中提取所有智能体的状态，按距离排序构建每个智能体
        的局部观测。每个智能体的观测包括：
            - 自身信息（UID 二进制编码、索引、队伍、存活状态等）
            - 最近 N 个友方单位的信息（按距离排序，自身排第一）
            - 最近 N 个敌方单位的信息（按距离排序，区分可视/不可视）
            - 最近的关键游戏物体信息

        Args:
            resp (dict, optional): 游戏引擎响应（get_shape=True 时不需提供）
            get_shape (bool): 是否仅返回观测维度（用于构建 observation_space）

        Returns:
            int 或 np.ndarray:
                - get_shape=True: 返回观测核心维度 CORE_DIM
                - get_shape=False: 返回形状为 (n_agents, n_entities, CORE_DIM) 的观测张量
        '''
        CORE_DIM = 23
        assert ScenarioConfig.obs_vec_length == CORE_DIM
        if get_shape:
            return CORE_DIM

        # 临时参数
        OBS_RANGE_PYTHON_SIDE = 1500       # 可视范围
        MAX_NUM_OPP_OBS = 5                # 最大敌方观测数
        MAX_NUM_ALL_OBS = 5                # 最大友方观测数

        # 计算距离矩阵
        pos3d_arr = np.zeros(shape=(self.n_agents, 3), dtype=np.float32)
        for i, agent in enumerate(self.agents):
            pos3d_arr[i] = agent.pos3d
        # 使用游戏引擎计算的距离矩阵（加速）
        dis_mat = resp['dataGlobal']['distanceMat']
        alive_all = np.array([agent.alive for agent in self.agents])
        try:
            dis_mat[~alive_all, :] = +np.inf   # 死亡的智能体距离设为 inf
            dis_mat[:, ~alive_all] = +np.inf
        except:
            pass

        # 队伍归属数组
        team_belonging = np.array([agent.team for agent in self.agents])

        # 收集所有智能体的原始观测
        obs_arr = RawObsArray(key='Agent')

        # 预计算 UID 二进制编码（10 位）
        if not hasattr(self, "uid_binary"):
            self.uid_binary = self.get_binary_array(np.arange(self.n_agents), 10)

        for i, agent in enumerate(self.agents):
            assert agent.location is not None
            assert agent.uid == i

            # [0~9] UID 的 10 位二进制编码
            obs_arr.append(self.uid_binary[i])
            # [10~13] 基础属性
            obs_arr.append([
                agent.index,          # 10: 队内索引
                agent.team,           # 11: 队伍编号
                agent.alive,          # 12: 存活状态
                agent.uid_remote,     # 13: 远程 UID
            ])
            # [14~16] 3D 位置
            obs_arr.append(agent.pos3d)
            # [17~19] 3D 速度
            obs_arr.append(agent.vel3d)
            # [20~22] 附加属性
            obs_arr.append([
                agent.hp,             # 20: 血量
                agent.yaw,            # 21: 偏航角
                agent.max_speed,      # 22: 最大速度
            ])

        obs_ = obs_arr.get()
        new_obs = my_view(obs_, [self.n_agents, -1])

        assert CORE_DIM == new_obs.shape[-1]

        # 初始化所有智能体的观测张量
        OBS_ALL_AGENTS = np.zeros(shape=(
            self.n_agents,
            MAX_NUM_OPP_OBS + MAX_NUM_ALL_OBS,
            CORE_DIM
        ))

        # 为每个智能体构建局部观测
        for i, agent in enumerate(self.agents):
            if not agent.alive:
                # 死亡智能体的观测全部设为 NaN
                OBS_ALL_AGENTS[i, :] = np.nan
                continue

            dis2all = dis_mat[i, :]                    # 到所有实体的距离
            is_ally = (team_belonging == agent.team)    # 友方掩码

            # ====== 敌方观测构建 ======
            a2h_dis = dis2all[~is_ally]                 # 到敌方的距离
            h_alive = alive_all[~is_ally]               # 敌方存活状态
            h_feature = new_obs[~is_ally]               # 敌方特征
            h_iden_sort = np.argsort(a2h_dis)[:MAX_NUM_OPP_OBS]  # 按距离取最近的 N 个
            a2h_dis_sorted = a2h_dis[h_iden_sort]
            h_alive_sorted = h_alive[h_iden_sort]
            h_vis_mask = (a2h_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & h_alive_sorted  # 可视掩码

            h_vis_index = h_iden_sort[h_vis_mask]       # 可视敌方
            h_invis_index = h_iden_sort[~h_vis_mask]    # 不可视敌方
            # 随机抖动（当前 prob=0，即不抖动）
            h_vis_index, h_invis_index = self.item_random_mv(
                src=h_vis_index, dst=h_invis_index, prob=0, rand=True
            )
            h_ind = np.concatenate((h_vis_index, h_invis_index))
            h_msk = np.concatenate((
                h_vis_index < 0,           # <0 → False（不可视被掩盖）
                h_invis_index >= 0         # >=0 → True（不可视的特征置零）
            ))
            a2h_feature_sort = h_feature[h_ind]
            a2h_feature_sort[h_msk] = 0
            # 不足 N 个时用 NaN 填充
            if len(a2h_feature_sort) < MAX_NUM_OPP_OBS:
                a2h_feature_sort = np.concatenate((
                    a2h_feature_sort,
                    np.ones(shape=(MAX_NUM_OPP_OBS - len(a2h_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)

            # ====== 友方观测构建 ======
            a2f_dis = dis2all[is_ally]                  # 到友方的距离
            f_alive = alive_all[is_ally]                # 友方存活状态
            f_feature = new_obs[is_ally]                # 友方特征
            f_iden_sort = np.argsort(a2f_dis)[:MAX_NUM_ALL_OBS]  # 按距离取最近的 N 个
            a2f_dis_sorted = a2f_dis[f_iden_sort]
            f_alive_sorted = f_alive[f_iden_sort]
            f_vis_mask = (a2f_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & f_alive_sorted

            # 分离自身和友方：距离最近的为自身
            f_vis_index = f_iden_sort[f_vis_mask]
            self_vis_index = f_vis_index[:1]             # 自身（距离最近）
            f_vis_index = f_vis_index[1:]                # 其他友方
            f_invis_index = f_iden_sort[~f_vis_mask]
            f_vis_index, f_invis_index = self.item_random_mv(
                src=f_vis_index, dst=f_invis_index, prob=0, rand=True
            )
            f_ind = np.concatenate((self_vis_index, f_vis_index, f_invis_index))
            f_msk = np.concatenate((
                self_vis_index < 0,
                f_vis_index < 0,
                f_invis_index >= 0
            ))
            self_ally_feature_sort = f_feature[f_ind]
            self_ally_feature_sort[f_msk] = 0
            if len(self_ally_feature_sort) < MAX_NUM_ALL_OBS:
                self_ally_feature_sort = np.concatenate((
                    self_ally_feature_sort,
                    np.ones(shape=(MAX_NUM_ALL_OBS - len(self_ally_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)

            # 合并友方和敌方观测
            OBS_ALL_AGENTS[i, :] = np.concatenate(
                (self_ally_feature_sort, a2h_feature_sort), axis=0
            )

        # ====== 关键游戏物体观测 ======
        MAX_OBJ_NUM_ACCEPT = 1
        self.N_Obj = len(self.key_obj)
        if self.N_Obj > 0:
            OBJ_UID_OFFSET = 32768          # 物体 UID 偏移量，与智能体 UID 区分

            obs_arr = RawObsArray(key='GameObj')

            for i, obj in enumerate(self.key_obj):
                assert obj['uId'] - OBJ_UID_OFFSET == i
                # 物体使用负的 UID 二进制编码（与智能体区分）
                obs_arr.append(-self.uid_binary[i])
                obs_arr.append([
                    obj['uId'] - OBJ_UID_OFFSET,    # 物体索引
                    -1,                              # 队伍（-1 表示非智能体）
                    True,                            # 存活状态
                    obj['uId'] - OBJ_UID_OFFSET,    # UID
                ])
                # 位置、速度和朝向
                obs_arr.append([
                    obj['location']['x'], obj['location']['y'], obj['location']['z']
                ])
                obs_arr.append([
                    obj['velocity']['x'], obj['velocity']['y'], obj['velocity']['z'],
                    -1,                              # hp（-1 表示非智能体）
                    obj['rotation']['yaw'],          # yaw
                    0,                               # max_speed
                ])

            OBS_GameObj = my_view(obs_arr.get(), [len(self.key_obj), -1])
            OBS_GameObj = OBS_GameObj[:MAX_OBJ_NUM_ACCEPT, :]
            # 广播到所有智能体
            OBS_GameObj = repeat_at(OBS_GameObj, insert_dim=0, n_times=self.n_agents)
            OBS_ALL_AGENTS = np.concatenate((OBS_ALL_AGENTS, OBS_GameObj), axis=1)

        return OBS_ALL_AGENTS

    def init_ground(self, agent_info, pos_ro):
        '''
        初始化地面智能体（标准车辆）

        在指定位置创建一辆标准地面车辆，具有中等速度、中等伤害和随机血量。

        Args:
            agent_info (dict): 智能体配置信息
            pos_ro (float): 初始旋转角度

        Returns:
            dict: 智能体属性字典（发送给游戏引擎）
        '''
        N_COL = 2
        agent_class = agent_info['type']
        team = agent_info['team']
        n_team_agent = 10
        tid = agent_info['tid']
        uid = agent_info['uid']

        # 计算初始位置：按 2 列排开，队伍 0 和队伍 1 分居两侧
        x = 0 + 800 * (tid - n_team_agent // 2) // N_COL
        y = (400 * (tid % N_COL) + 2000) * (-1) ** (team + 1)
        x, y = np.matmul(
            np.array([x, y]),
            np.array([[np.cos(pos_ro), -np.sin(pos_ro)], [np.sin(pos_ro), np.cos(pos_ro)]])
        )
        z = 500                       # 略高于地面
        yaw = 90 if team == 0 else -90  # 面向对方
        assert np.abs(x) < 15000.0 and np.abs(y) < 15000.0

        agent_property = copy.deepcopy(AgentPropertyDefaults)
        agent_property.update({
            'DebugAgent': False,
            'MaxMoveSpeed': 600,                             # 最大速度
            'AgentScale': {'x': 0.75, 'y': 0.75, 'z': 0.75}, # 缩放尺寸
            "DodgeProb": 0.0,                                # 闪避概率
            "ExplodeDmg": 45,                                 # 爆炸伤害
            'AgentTeam': team,
            'ClassName': agent_class,
            'WeaponCD': 1,                                    # 武器冷却
            "PerceptionRange": 2500,                          # 感知范围
            "GuardRange": 1700,                               # 警戒范围
            "FireRange": 1400,                                # 开火范围
            'RSVD1': '',
            'RSVD2': '-InitAct=ActionSet2::Idle;AsFarAsPossible',  # 初始行为
            'AgentHp': np.random.randint(low=90, high=110),   # 随机血量 90~110
            'IndexInTeam': tid,
            'UID': uid,
            'Color': '(R=0,G=1,B=0,A=1)' if team == 0 else '(R=0,G=0,B=1,A=1)',
            'InitLocation': {'x': x, 'y': y, 'z': z},
            'InitRotator': {'pitch': 0, 'roll': 0, 'yaw': yaw},
        }),
        return agent_property

    def init_ground_tank(self, agent_info, pos_ro):
        '''
        初始化地面智能体（坦克）

        与标准车辆相比，坦克速度更慢、血量和伤害更高。

        Args:
            agent_info (dict): 智能体配置信息
            pos_ro (float): 初始旋转角度

        Returns:
            dict: 智能体属性字典
        '''
        N_COL = 2
        agent_class = agent_info['type']
        team = agent_info['team']
        n_team_agent = 10
        tid = agent_info['tid']
        uid = agent_info['uid']

        x = 0 + 800 * (tid - n_team_agent // 2) // N_COL
        y = (400 * (tid % N_COL) + 2000) * (-1) ** (team + 1)
        x, y = np.matmul(
            np.array([x, y]),
            np.array([[np.cos(pos_ro), -np.sin(pos_ro)], [np.sin(pos_ro), np.cos(pos_ro)]])
        )
        z = 500
        yaw = 90 if team == 0 else -90
        assert np.abs(x) < 15000.0 and np.abs(y) < 15000.0

        agent_property = copy.deepcopy(AgentPropertyDefaults)
        agent_property.update({
            'DebugAgent': False,
            'MaxMoveSpeed': 400,                             # 更慢的速度
            'AgentScale': {'x': 0.75, 'y': 0.75, 'z': 0.75},
            "DodgeProb": 0.0,
            "ExplodeDmg": 75,                                 # 更高的爆炸伤害
            'AgentTeam': team,
            'ClassName': agent_class,
            'WeaponCD': 1,
            "PerceptionRange": 2000,
            "GuardRange": 1400,
            "FireRange": 750,                                 # 更短的开火范围
            'RSVD1': '',
            'RSVD2': '-InitAct=ActionSet2::Idle;AsFarAsPossible',
            'AgentHp': np.random.randint(low=180, high=220), # 更高的血量 180~220
            'IndexInTeam': tid,
            'UID': uid,
            'Color': '(R=0,G=1,B=0,A=1)' if team == 0 else '(R=0,G=0,B=1,A=1)',
            'InitLocation': {'x': x, 'y': y, 'z': z},
            'InitRotator': {'pitch': 0, 'roll': 0, 'yaw': yaw},
        }),
        return agent_property

    def init_air(self, agent_info, pos_ro):
        '''
        初始化空中智能体（无人机）

        与地面单位相比，无人机速度快、血量低、射程远。

        Args:
            agent_info (dict): 智能体配置信息
            pos_ro (float): 初始旋转角度

        Returns:
            dict: 智能体属性字典
        '''
        N_COL = 2
        agent_class = agent_info['type']
        team = agent_info['team']
        n_team_agent = 10
        tid = agent_info['tid']
        uid = agent_info['uid']

        x = 0 + 800 * (tid - n_team_agent // 2) // N_COL
        y = 2000 * (-1) ** (team + 1)
        x, y = np.matmul(
            np.array([x, y]),
            np.array([[np.cos(pos_ro), -np.sin(pos_ro)], [np.sin(pos_ro), np.cos(pos_ro)]])
        )
        z = 1000                        # 更高的起始高度
        yaw = 90 if team == 0 else -90
        assert np.abs(x) < 15000.0 and np.abs(y) < 15000.0

        agent_property = copy.deepcopy(AgentPropertyDefaults)
        agent_property.update({
            'DebugAgent': False,
            'MaxMoveSpeed': 900,                              # 更快的速度
            'AgentScale': {'x': 0.75, 'y': 0.75, 'z': 0.75},
            "DodgeProb": 0.0,
            "ExplodeDmg": 10,                                  # 较低的爆炸伤害
            'AgentTeam': team,
            'ClassName': agent_class,
            'WeaponCD': 3,                                     # 更长的武器冷却
            "PerceptionRange": 2500,
            "GuardRange": 1800,
            "FireRange": 1700,                                 # 更远的射程
            'RSVD1': '-ring1=2500 -ring2=1800 -ring3=1700',
            'RSVD2': '-InitAct=ActionSet2::Idle;StaticAlert',
            'AgentHp': np.random.randint(low=40, high=60),    # 较低的血量 40~60
            'IndexInTeam': tid,
            'UID': uid,
            'Color': '(R=0,G=1,B=0,A=1)' if team == 0 else '(R=0,G=0,B=1,A=1)',
            'InitLocation': {'x': x, 'y': y, 'z': z},
            'InitRotator': {'pitch': 0, 'roll': 0, 'yaw': yaw},
        }),
        return agent_property
