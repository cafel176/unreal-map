# -*- coding: utf-8 -*-
"""
UHMAP LS算法集合 (UHMP Land-Sea Algorithm Collection)
======================================================

该文件包含多种用于UHMP（无人海地平台）场景的基础算法实现。
这些算法主要用于测试、调试和作为基线对比。

包含的主要算法类:
1. DummyAlgConfig - 算法配置类（占位符）
2. DummyAlgorithmBase - 基础算法基类，提供通用接口
3. DummyAlgorithmSeqFire - 顺序开火算法（集火攻击策略）
4. DummyAlgorithmIdle - 空闲待命算法
5. DummyAlgorithmMarch - 行军移动算法（巡逻策略）
6. DummyAlgorithmLinedAttack - 编队攻击算法（协同作战）

辅助函数:
- assign_opponent(): 使用匈牙利算法为智能体分配对手
- vector_shift_towards(): 向量偏移计算

算法特点:
- 所有算法都继承自DummyAlgorithmBase基类
- 实现了interact_with_env()方法与环境交互
- 支持多线程并行环境
- 动作输出格式统一为数字编码

使用方式:
    # 在配置文件中选择算法
    Algorithm = "uhmap_ls.DummyAlgorithmSeqFire"
    
    # 或在代码中直接实例化
    from ALGORITHM.script_ai.uhmap_ls import DummyAlgorithmSeqFire
    algorithm = DummyAlgorithmSeqFire(n_agent=3, n_thread=8, space=space, team=1)

作者: UHMP 团队
创建时间: 2024年
"""

import copy
import numpy as np
from UTIL.tensor_ops import distance_mat_between
from scipy.optimize import linear_sum_assignment  # 匈牙利算法，最优匹配
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from config import GlobalConfig


class DummyAlgConfig():
    """算法配置类 - 保留字段供未来扩展"""
    reserve = ""


class DummyAlgorithmBase():
    """
    算法基类 - 所有具体算法的父类
    
    提供标准化的接口和基础功能:
    - 初始化参数管理
    - 前向传播接口（神经网络相关）
    - 设备转换接口
    - 与环境交互的基础框架
    
    Attributes:
        n_agent (int): 每个线程中的智能体数量
        n_thread (int): 并行环境线程数量
        team (int): 队伍标识（0: 红队/防守方, 1: 蓝队/进攻方）
        ScenarioConfig: 场景配置对象
        attack_order (dict): 攻击顺序记录 {线程ID: [目标UID列表]}
        team_agent_uid (list): 当前队伍的智能体UID列表
        
    Note:
        子类必须重写interact_with_env()方法以实现具体逻辑
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化算法基类
        
        Args:
            n_agent (int): 每个线程的智能体数量
            n_thread (int): 并行线程数
            space (dict): 动作空间定义
            mcv: 可视化监控器（可选）
            team (int): 队伍标识
        """
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.team = team
        self.ScenarioConfig = GlobalConfig.ScenarioConfig
        self.attack_order = {}  # 存储各线程的攻击目标顺序
        self.team_agent_uid = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[team]

    def forward(self, inp, state, mask=None):
        """前向传播方法（神经网络接口），基类未实现"""
        raise NotImplementedError

    def to(self, device):
        """设备转换方法（PyTorch兼容）"""
        return self
    
    def interact_with_env(self, State_Recall):
        """
        与环境交互 - 基础实现，返回全零动作
        
        Args:
            State_Recall (dict): 环境状态字典，包含:
                - 'Latest-Obs': 最新观察数据
                - 'ENV-PAUSE': 环境暂停标志数组
                
        Returns:
            tuple: (actions, info)
                - actions (np.ndarray): 动作数组，形状(智能体数, 线程数, 动作维度)
                - info (dict): 附加信息（空字典）
                
        Note:
            暂停线程的动作会被设置为NaN
        """
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        
        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        
        n_active_thread = sum(ENV_ACTIVE)

        # 创建零动作数组：(线程数, 智能体数, 动作维度)
        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        # 将暂停线程的动作设为NaN
        actions[ENV_PAUSE] = np.nan
        
        # 转置维度以便后续处理：(线程数, 智能体数) → (智能体数, 线程数)
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}


class DummyAlgorithmSeqFire(DummyAlgorithmBase):
    """
    顺序开火算法 - 集火攻击策略
    
    策略描述:
    - 在每回合开始时随机打乱敌方目标列表
    - 所有己方存活智能体按顺序集火同一个目标
    - 目标被击毁后自动切换到下一个目标
    - 适用于需要集中火力快速消灭敌人的场景
    
    优点: 火力集中，可快速形成局部优势
    缺点: 可能导致火力浪费（多个单位同时攻击同一目标）
    """
    
    def interact_with_env(self, State_Recall):
        """顺序开火算法的环境交互实现"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        
        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        
        n_active_thread = sum(ENV_ACTIVE)

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                continue  # 跳过暂停的线程

            # 如果该线程刚重置，重新生成随机的攻击目标列表
            if State_Recall['Env-Suffered-Reset'][thread]:
                opp_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[1-self.team]
                opp_uid_range = list(copy.deepcopy(opp_uid_range))
                np.random.shuffle(opp_uid_range)  # 随机打乱目标顺序
                self.attack_order[thread] = opp_uid_range
            
            step_cnt = State_Recall['Current-Obs-Step'][thread]
            info = State_Recall['Latest-Team-Info']
            raw_info = State_Recall['Latest-Team-Info'][thread]['dataArr']
            
            # 定义判断智能体是否存活的内部函数
            def uid_alive(uid):
                return raw_info[uid]['agentAlive']

            # 按照预定的攻击顺序，找到第一个还存活的目标进行集火
            for uid in self.attack_order[thread]:
                if uid_alive(uid):
                    # 所有智能体都攻击这个目标（集火效果）
                    actions[thread, :] = encode_action_as_digits(
                        'SpecificAttacking', 'N/A', 
                        x=None, y=None, z=None, 
                        UID=uid, T=None, T_index=None
                    )
                    break  # 找到目标后跳出循环

        # 设置暂停线程动作为NaN并转置
        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}



class DummyAlgorithmIdle(DummyAlgorithmBase):
    """
    空闲待命算法 - 智能体保持静止或执行默认行为
    
    策略描述:
    - 回合开始时执行一次"激进追击"待命动作
    - 其他时候保持空闲（无动作）
    - 用于测试和基准对比
    """
    
    def interact_with_env(self, State_Recall):
        """空闲算法的实现"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_ACTIVE)
        AirCarrierUID = 2  # 航空母舰UID（预留）

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                continue

            # 回合刚开始时设置待机动作
            if State_Recall['Env-Suffered-Reset'][thread]:
                # 执行"激进追击"待命模式
                actions[thread, :] = encode_action_as_digits(
                    'Idle', 'AggressivePersue', 
                    x=None, y=None, z=None, 
                    UID=None, T=None, T_index=None
                )
            else:
                # 其他时候保持空闲
                actions[thread, :] = encode_action_as_digits(
                    'N/A', 'N/A', 
                    x=None, y=None, z=None, 
                    UID=None, T=None, T_index=None
                )

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}



class DummyAlgorithmMarch(DummyAlgorithmBase):
    """
    行军移动算法 - 单方向巡逻策略
    
    策略描述:
    - 根据初始位置决定巡逻方向（+Y或-Y轴）
    - 所有智能体沿同一方向直线移动
    - 回合开始时先执行一次待机动作
    - 用于测试基本移动功能
    """
    
    def interact_with_env(self, State_Recall):
        """行军算法的实现"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_ACTIVE)
        AirCarrierUID = 2

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        # 初始化巡逻方向（只设置一次）
        if not hasattr(self, 'march_direction'):
            self.march_direction = '+Y'

        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                continue

            if State_Recall['Env-Suffered-Reset'][thread]:
                # 重置时根据位置选择方向
                a_agent_uid = self.team_agent_uid[0]
                # 如果Y坐标<0则向+Y方向走，否则向-Y方向走
                self.march_direction = '+Y' if State_Recall['Latest-Team-Info'][thread]['dataArr'][a_agent_uid]['agentLocation']['y'] < 0 else '-Y'
                # 先执行一次待机动作
                actions[thread, :] = encode_action_as_digits(
                    'Idle', 'AggressivePersue', 
                    x=None, y=None, z=None, 
                    UID=None, T=None, T_index=None
                )

            else:
                # 沿选定方向巡逻移动
                if self.march_direction == '+Y':
                    actions[thread, :] = encode_action_as_digits(
                        'PatrolMoving', 'Dir+Y', 
                        x=None, y=None, z=None, 
                        UID=None, T=None, T_index=None
                    )
                else:
                    actions[thread, :] = encode_action_as_digits(
                        'PatrolMoving', 'Dir-Y', 
                        x=None, y=None, z=None, 
                        UID=None, T=None, T_index=None
                    )

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}





def assign_opponent(opp_pos_arr, opp_id_arr, leader_pos_arr, leader_id_arr):
    """
    使用匈牙利算法分配对手（一对一最优匹配）
    
    为每个领导者（通常是无人机）分配一个最近的敌方单位作为目标，
    使得总距离最小。
    
    Args:
        opp_pos_arr (np.ndarray): 敌方位置数组 (N, 2) 或 (N, 3)
        opp_id_arr (list): 敌方ID列表
        leader_pos_arr (np.ndarray): 我方领导者位置数组 (M, 2) 或 (M, 3)
        leader_id_arr (list): 我方领导者ID列表
        
    Returns:
        dict: 分配结果字典 {leader_id: assigned_opp_id}
        
    Example:
        >>> opp_pos = np.array([[100,200], [300,400]])
        >>> leader_pos = np.array([[0,0], [50,50]])
        >>> result = assign_opponent(opp_pos, ['e1','e2'], leader_pos, ['l1','l2'])
        >>> print(result)  # {'l1': 'e1', 'l2': 'e2'}
        
    Note:
        - 使用scipy.optimize.linear_sum_assignment实现匈牙利算法
        - 无穷大距离会被替换为大数值1e10
    """
    result = {}
    dis_mat = distance_mat_between(leader_pos_arr, opp_pos_arr)
    dis_mat[dis_mat == np.inf] = 1e10  # 处理无穷远距离
    indices, assignments = linear_sum_assignment(dis_mat)
    for i, j, a in zip(range(len(indices)), indices, assignments):
        assert i == j  # 确保索引正确
        result[leader_id_arr[i]] = opp_id_arr[a]
    return result


class DummyAlgorithmLinedAttack(DummyAlgorithmBase):
    """
    编队攻击算法 - 无人机引导的协同作战策略
    
    策略描述:
    - 将智能体分组，每组由一架无人机领导
    - 无人机使用匈牙利算法为每组分配攻击目标
    - 地面UGV跟随无人机的分配目标进行攻击
    - 无人机自身负责指挥或直接参与攻击
    
    编队结构:
    - 无人机（Leader）：负责目标分配和指挥
    - 地面UGV（Group Member）：跟随无人机目标进行攻击
    
    适用场景:
    - 多对多的复杂战斗环境
    - 需要协调火力分布的情况
    """
    
    def interact_with_env(self, State_Recall):
        """编队攻击算法的主逻辑"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        
        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        n_active_thread = sum(ENV_ACTIVE)

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                continue

            # 调用每个线程的具体决策逻辑
            actions[thread] = self.decide_each_thread(
                thread = thread,
                step_cnt = State_Recall['Current-Obs-Step'][thread],
                raw_info = State_Recall['Latest-Team-Info'][thread]['dataArr'],
                Env_Suffered_Reset = State_Recall['Env-Suffered-Reset'][thread]
            )

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}

    def uid_alive(self, raw_info, uid):
        """检查指定UID的智能体是否存活"""
        return raw_info[uid]['agentAlive']

    def decide_each_thread(self, **kwargs):
        """
        单个线程的详细决策逻辑
        
        Args:
            **kwargs: 包含以下键的字典
                - thread (int): 当前线程索引
                - step_cnt (int): 当前回合步数
                - raw_info (list): 原始观察信息数组
                - Env_Suffered_Reset (bool): 是否刚重置
                
        Returns:
            np.ndarray: 该线程所有智能体的动作数组 (n_agent, 8)
        """
        act_each_agent = np.zeros(shape=(self.n_agent, 8))
        self_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]

        Env_Suffered_Reset = kwargs['Env_Suffered_Reset']
        thread = kwargs['thread']
        step_cnt = kwargs['step_cnt']
        raw_info = kwargs['raw_info']

        # 获取敌方信息
        opp_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[1-self.team]
        pos_arr_2d = np.array([_info['agentLocationArr'][:2] for _info in raw_info])
        opp_pos_arr = pos_arr_2d[opp_uid_range]

        # 分类我方单位：无人机（领导者）和地面车（组员）
        self_air_uid_range = [
            info['uId'] for info in raw_info 
            if info['agentAlive'] and info['agentTeam'] == self.team and info['type']=='RLA_UAV_Support'
        ]
        N_leader = len(self_air_uid_range)
        self_ground_uid_range = [
            info['uId'] for info in raw_info 
            if info['agentAlive'] and info['agentTeam'] == self.team and info['type']!='RLA_UAV_Support'
        ]
        
        if N_leader > 0:
            # 有无人机的情况：使用编队模式
            self_air_pos_arr = pos_arr_2d[self_air_uid_range]
            
            # 使用匈牙利算法分配目标
            assignments = assign_opponent(
                opp_pos_arr=opp_pos_arr, 
                opp_id_arr=opp_uid_range, 
                leader_pos_arr=self_air_pos_arr, 
                leader_id_arr=self_air_uid_range
            )

            # 为每个编队分配攻击任务
            for group in range(N_leader):
                attack_uid = assignments[self_air_uid_range[group]]
                # 找到属于该组的地面成员（按模运算分组）
                group_member_uids = [uid for uid in self_ground_uid_range if uid % N_leader == group]

                # 地面成员攻击分配到的目标
                for group_member_uid in group_member_uids:
                    agent_team_index = raw_info[group_member_uid]['indexInTeam']
                    act_each_agent[agent_team_index] = encode_action_as_digits(
                        'SpecificAttacking', 'N/A', 
                        x=None, y=None, z=None, 
                        UID=attack_uid, T=None, T_index=None
                    )

                # 无人机的行为：如果有下属则移动到中心点，否则自己攻击
                leader_uid = self_air_uid_range[group]
                agent_team_index = raw_info[leader_uid]['indexInTeam']
                z_leader = raw_info[leader_uid]['agentLocationArr'][2]
                if len(group_member_uids) > 0:
                    # 计算组成员的中心位置，无人机前往该位置
                    team_center_pos = np.mean(pos_arr_2d[group_member_uids], axis=0)
                    act_each_agent[agent_team_index] = encode_action_as_digits(
                        'PatrolMoving', 'N/A', 
                        x=team_center_pos[0], y=team_center_pos[1], z=z_leader, 
                        UID=None, T=None, T_index=None
                    )
                else:
                    # 没有成员，无人机也参与攻击
                    act_each_agent[agent_team_index] = encode_action_as_digits(
                        'SpecificAttacking', 'N/A', 
                        x=None, y=None, z=None, 
                        UID=attack_uid, T=None, T_index=None
                    )

            return act_each_agent
        else:
            # 无无人机的情况：所有地面单位攻击最近的目标
            center_pos_kd = pos_arr_2d[self_ground_uid_range].mean(0, keepdims=True)
            dis = distance_mat_between(center_pos_kd, opp_pos_arr)
            target_index = np.argmin(dis.squeeze())
            attack_uid = opp_uid_range[target_index]

            group_member_uids = self_ground_uid_range

            for group_member_uid in group_member_uids:
                agent_team_index = raw_info[group_member_uid]['indexInTeam']
                act_each_agent[agent_team_index] = encode_action_as_digits(
                    'SpecificAttacking', 'N/A', 
                    x=None, y=None, z=None, 
                    UID=attack_uid, T=None, T_index=None
                )

            return act_each_agent


def vector_shift_towards(pos, toward_pos, offset):
    """
    向量偏移函数 - 从pos向toward_pos方向偏移offset距离
    
    Args:
        pos (np.ndarray): 起始位置向量
        toward_pos (np.ndarray): 目标方向位置
        offset (float): 偏移距离
        
    Returns:
        np.ndarray: 偏移后的新位置
        
    Example:
        >>> pos = np.array([0, 0])
        >>> target = np.array([10, 0])
        >>> new_pos = vector_shift_towards(pos, target, 5)
        >>> print(new_pos)  # [5, 0]
    """
    delta = toward_pos - pos  # 方向向量
    delta = delta / (np.linalg.norm(delta) + 1e-10)  # 归一化
    return pos + delta * offset  # 偏移
