"""
攻击哨站预编程基线算法 (Attack Post Pre-programmed Baseline)
该文件实现了一个基于位置信息的攻击哨站策略
作者: UHMP 团队
创建时间: 2024年
"""

import numpy as np
from UTIL.colorful import *
from UTIL.tensor_ops import my_view, __hash__
from config import GlobalConfig
from MISSION.uhmap.actionset_v3 import strActionToDigits, ActDigitLen

class AlgorithmConfig:
    """算法配置类
    用于存储算法相关的配置参数
    """
    preserve = ''  # 预留字段，用于未来扩展

class DummyAlgorithmBase():
    """基础虚拟算法类
    所有具体算法的基类，提供通用的接口和基本实现
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化算法基类
        
        参数:
            n_agent: 每个线程中的智能体数量
            n_thread: 并行线程数量
            space: 动作空间定义
            mcv: 可视化监控器（可选）
            team: 所属队伍（0: 红队, 1: 蓝队）
        """
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.ScenarioConfig = GlobalConfig.ScenarioConfig  # 场景配置
        self.attack_order = {}  # 攻击顺序记录
        self.team = team  # 队伍标识

    def forward(self, inp, state, mask=None):
        """前向传播方法（神经网络相关）
        在基于学习的算法中实现，这里抛出异常
        """
        raise NotImplementedError

    def to(self, device):
        """设备转换方法（用于PyTorch）
        将模型移动到指定设备
        """
        return self
    
    def interact_with_env(self, State_Recall):
        """
        与环境交互的基础方法
        
        参数:
            State_Recall: 包含环境状态信息的字典
        
        返回:
            actions: 智能体动作数组
            info: 额外的信息字典
        """
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']  # 环境暂停状态
        ENV_ACTIVE = ~ENV_PAUSE  # 环境活跃状态

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        
        n_active_thread = sum(ENV_ACTIVE)  # 活跃线程数量

        # 创建动作数组，形状为 (线程数, 智能体数, 动作维度)
        actions = np.zeros(shape=(self.n_thread, self.n_agent, ActDigitLen))

        # 将暂停线程的动作设置为NaN（在multi_team.py中会再次处理）
        actions[ENV_PAUSE] = np.nan

        # 交换维度: (线程数, 智能体数) -> (智能体数, 线程数)
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}

class AttackPostPreprogramBaseline(DummyAlgorithmBase):
    """攻击哨站预编程基线算法
    
    基于智能体位置信息的简单攻击策略：
    - 计算队伍中所有智能体的平均X坐标
    - X坐标大于平均值的智能体执行攻击动作
    - X坐标小于平均值的智能体执行待机守卫动作
    """
    
    def interact_with_env(self, State_Recall):
        """
        与环境交互的具体实现
        
        策略逻辑:
        1. 获取队伍中所有智能体的X坐标
        2. 计算有效的X坐标平均值
        3. 根据智能体位置与平均值的比较决定动作
        
        参数:
            State_Recall: 包含环境状态信息的字典
        
        返回:
            actions: 智能体动作数组
            info: 额外的信息字典
        """
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        ENV_PAUSE = State_Recall['ENV-PAUSE']  # 环境暂停状态
        ENV_ACTIVE = ~ENV_PAUSE  # 环境活跃状态
        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_ACTIVE)  # 活跃线程数量
        AirCarrierUID = 2  # 航空母舰UID（当前未使用）

        # 创建动作数组，形状为 (线程数, 智能体数, 动作维度)
        actions = np.zeros(shape=(self.n_thread, self.n_agent, ActDigitLen))
        # 获取当前队伍智能体的UID范围
        self_agent_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]

        # 遍历所有线程
        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                # 如果该线程停止，不做任何处理
                continue
                
            # 提取当前线程中队伍智能体的X坐标
            x_arr = np.array([d['agentLocationArr'][0] for d in np.array(State_Recall['Latest-Team-Info'][thread]['dataArr'])[self_agent_uid_range]])
            # 过滤掉无效的坐标值
            x_arr_valid = np.array([x for x in x_arr if np.isfinite(x)])
            # 计算有效的X坐标平均值
            x_avg = x_arr_valid.mean()
            
            # 为每个智能体分配动作
            for index, x in enumerate(x_arr):
                if not np.isfinite(x): 
                    pass  # 跳过无效坐标的智能体

                # 决策逻辑：位置靠前的智能体攻击，位置靠后的智能体守卫
                if x > x_avg - 1000:  # 阈值偏移1000单位
                    # 执行特定攻击动作（攻击目标T1-0）
                    actions[thread, index] = strActionToDigits(f'ActionSet2::SpecificAttacking;T1-0')
                else:
                    # 执行待机守卫动作
                    actions[thread, index] = strActionToDigits(f'ActionSet2::Idle;DynamicGuard')

        # 将暂停线程的动作设置为NaN（在multi_team.py中会再次处理）
        actions[ENV_PAUSE] = np.nan
        return actions, {}