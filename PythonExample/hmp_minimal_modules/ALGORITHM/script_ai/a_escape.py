"""
逃脱场景预编程基线算法 (Escape Pre-programmed Baseline)
该文件实现了逃脱场景中红蓝两队的不同策略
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

class EscapeGreenPreprogramBaseline(DummyAlgorithmBase):
    """逃脱场景绿队（蓝队）预编程基线算法
    
    绿队策略：所有智能体执行特定攻击动作
    在逃脱场景中，绿队通常扮演追击者角色
    """
    
    def interact_with_env(self, State_Recall):
        """
        绿队与环境交互的具体实现
        
        策略逻辑:
        - 所有活跃的绿队智能体执行相同的攻击动作
        - 攻击目标为T1-0（红队的第一个目标）
        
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
                
            # 提取当前线程中队伍智能体的X坐标（用于调试或未来扩展）
            x_arr = np.array([d['agentLocationArr'][0] for d in np.array(State_Recall['Latest-Team-Info'][thread]['dataArr'])[self_agent_uid_range]])
            # 过滤掉无效的坐标值
            x_arr_valid = np.array([x for x in x_arr if np.isfinite(x)])
            # 计算有效的X坐标平均值（当前未使用）
            x_avg = x_arr_valid.mean()
            
            # 为每个智能体分配动作
            for index, x in enumerate(x_arr):
                if not np.isfinite(x): 
                    pass  # 跳过无效坐标的智能体

                # 所有绿队智能体执行相同的攻击动作
                actions[thread, index] = strActionToDigits(f'ActionSet2::SpecificAttacking;T1-0')

        # 将暂停线程的动作设置为NaN（在multi_team.py中会再次处理）
        actions[ENV_PAUSE] = np.nan
        return actions, {}
    
class EscapeRedPreprogramBaseline(DummyAlgorithmBase):
    """逃脱场景红队预编程基线算法
    
    红队策略：基于智能体索引的分组移动策略
    - 前2个智能体向左移动（X轴负方向）
    - 其余智能体向右移动（X轴正方向）
    在逃脱场景中，红队通常扮演逃脱者角色
    """
    
    def interact_with_env(self, State_Recall):
        """
        红队与环境交互的具体实现
        
        策略逻辑:
        - 根据智能体索引进行分组
        - 前2个智能体向左移动（形成掩护或分散注意力）
        - 其余智能体向右移动（主要逃脱方向）
        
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

        # 创建动作数组，形状为 (线程数, 智能体数, 动作维度)
        actions = np.zeros(shape=(self.n_thread, self.n_agent, ActDigitLen))
        # 获取当前队伍智能体的UID范围
        self_agent_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]

        # 遍历所有线程
        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                # 如果该线程停止，不做任何处理
                continue
                
            # 提取当前线程中队伍智能体的X坐标（用于调试或未来扩展）
            x_arr = np.array([d['agentLocationArr'][0] for d in np.array(State_Recall['Latest-Team-Info'][thread]['dataArr'])[self_agent_uid_range]])
            # 过滤掉无效的坐标值
            x_arr_valid = np.array([x for x in x_arr if np.isfinite(x)])
            # 计算有效的X坐标平均值（当前未使用）
            x_avg = x_arr_valid.mean()
            
            # 为每个智能体分配动作
            for index, x in enumerate(x_arr):
                if not np.isfinite(x): 
                    pass  # 跳过无效坐标的智能体
                
                # 决策逻辑：根据智能体索引分组移动
                if index < 2:
                    # 前2个智能体向左移动（X轴负方向）
                    actions[thread, index] = strActionToDigits(f'ActionSet4::MoveToDirection;X=-1.0 Y=0.0 Z=0.0')
                else:
                    # 其余智能体向右移动（X轴正方向）
                    actions[thread, index] = strActionToDigits(f'ActionSet4::MoveToDirection;X=+1.0 Y=0.0 Z=0.0')

        # 将暂停线程的动作设置为NaN（在multi_team.py中会再次处理）
        actions[ENV_PAUSE] = np.nan
        return actions, {}