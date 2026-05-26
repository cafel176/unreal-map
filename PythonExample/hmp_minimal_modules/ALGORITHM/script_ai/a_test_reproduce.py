"""
测试重现算法 (Test Reproduce Algorithm)
该文件实现了一个测试算法，用于验证环境的重现性和一致性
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


# 预定义颜色列表（红、绿、蓝）
# 用于测试智能体颜色变化的重现性
pre_def_color = [
    '(R=1,G=0,B=0,A=1)',  # 红色
    '(R=0,G=1,B=0,A=1)',  # 绿色
    '(R=0,G=0,B=1,A=1)',  # 蓝色
]

# 预定义的智能体选择列表，用于测试重现性
# 每个列表包含多个回合的智能体选择数据，用于验证环境的一致性
sel_l =  [
    # 第一回合选择数据
    [-8, -8, -4, -3, -5, -5, -4, -2, 0, 0, 1, 2, 3, 0, 4, 4, 3, 5, 6, 8, -7, -5, -6, -6, -3, -3, -2, -1, -1, 0, 1, 1, 0, 4, 5, 6, 5, 6, 6, 4, -7, -6, -5, -6, -3, -4, -3, -2, -1, 0, 0, -1, 0, 1, 4, 3, 5, 6, 5, 6, -7, -8, -5, -4, -4, -2, -1, 0, 0, -1, 0, 1, 2, 0, 3, 5, 2, 4, 4, 8, -7, -6, -5, -6, -3, -4, 0, -2, -1, 0, -1, -1, 1, 2, 1, 2, 6, 4, 3, 5, -7, -6, -5, -4, -4, -3, -3, -2, -3, 1, 1, 1, 3, 2, 2, 6, 5, 3, 5, 7, -5, -5, -2, -3, -4, -2, -4, -1, 0, -1, 0, 0, 2, 1, 5, 1, 2, 3, 6, 6, -7, -6, -7, -5, -4, -1, -2, -5, -2, -1, -1, 1, 1, 4, 3, 4, 4, 4, 5, 7, -8, -5, -4, -2, -3, -1, 0, -1, 1, -1, 2, -1, 3, 1, 0, 2, 5, 4, 4, 5, -6, -5, -3, -4, -3, -4, -2, 0, -1, -3, 0, 2, 2, -1, 2, 5, 5, 3, 5, 4],
    # 第二回合选择数据
    [-5, -6, -3, -4, -3, -4, -2, -2, -1, 1, -1, 2, 1, 2, 5, 4, 3, 2, 5, 8, -8, -8, -6, -2, -3, -2, -3, -1, 1, -2, 2, 1, 1, 3, 3, 3, 3, 4, 7, 6, -6, -5, -5, -7, -2, -2, -2, -4, -2, -1, 0, 1, 2, 2, 5, 3, 7, 5, 4, 7, -8, -8, -3, -4, -4, -4, -3, -3, -2, 1, -2, 1, 2, 1, 2, 4, 4, 5, 6, 7, -7, -6, -4, -3, -4, -3, -1, 1, -1, 0, 0, 0, 4, 2, 2, 3, 4, 5, 5, 5, -5, -5, -5, -3, -2, -2, -3, -2, -1, 0, 0, 2, 3, 3, 3, 2, 5, 5, 4, 6, -8, -6, -6, -3, -3, -2, 0, -2, -1, 2, 0, 2, 2, 2, 3, 2, 1, 4, 4, 7, -8, -6, -6, -3, -2, -3, -2, -1, 1, -1, 2, 3, 1, 2, 2, 3, 2, 3, 3, 8, -6, -6, -5, -2, -2, -2, -2, -1, 0, -1, -1, 2, 3, 2, 0, 3, 3, 5, 6, 8, -7, -5, -3, -5, -5, -4, -1, -2, 0, 0, 1, 1, 0, 1, 1, 3, 4, 3, 3, 5],
    # 第三回合选择数据
    [-8, -8, -5, -6, -1, -2, -2, 0, -2, -2, 0, 2, 2, 2, 5, 2, 3, 6, 7, 6, -8, -8, -4, -5, -4, -5, -2, -1, -1, -1, 1, 0, 3, 1, 3, 5, 5, 7, 5, 7, -7, -6, -5, -5, -7, -2, -1, 0, -1, -2, 1, 1, 0, 1, 3, 3, 6, 4, 5, 7, -8, -7, -6, -4, -3, -3, -2, -1, -1, -1, 0, 1, 0, 0, 3, 3, 4, 5, 5, 8, -6, -5, -6, -3, -4, -3, -3, -2, -1, 1, 0, 0, 1, 2, 2, 4, 5, 5, 4, 5, -8, -4, -7, -6, -3, -2, -3, -3, 1, 0, 0, 1, 1, 2, 2, 4, 4, 5, 6, 6, -5, -5, -3, -5, -4, -4, -1, -1, -1, -1, 0, 1, 4, 4, 6, 3, 4, 4, 5, 7, -6, -7, -5, -4, -3, -4, -1, -2, 0, -1, 1, 1, 1, 3, 2, 3, 4, 3, 3, 5, -7, -8, -5, -5, -3, -3, -3, -3, -2, 0, 0, 2, 1, 2, 3, 2, 3, 4, 7, 6, -8, -5, -4, -4, -4, -4, -1, -4, 0, -1, 1, 0, 0, 1, 4, 1, 3, 4, 6, 6],
    # 第四回合选择数据
    [-7, -6, -4, -6, -4, -4, -4, -2, -2, 1, -1, 1, 3, 3, 3, 4, 3, 6, 6, 8, -7, -5, -6, -7, -4, -3, -4, -2, 0, -1, 0, 2, 2, 0, 3, 4, 5, 5, 6, 7, -7, -6, -7, -3, -4, -3, -1, -5, -1, 0, -1, 1, 1, 2, 2, 3, 5, 5, 8, 6, -6, -6, -6, -4, -3, -2, -4, -2, -2, 2, 1, 1, 2, 0, 3, 4, 5, 5, 5, 7, -7, -5, -4, -3, -7, -2, -2, -2, -1, 0, 1, 1, 1, 4, 4, 4, 5, 4, 4, 6, -5, -5, -5, -4, -2, -3, -4, -1, 0, -1, -2, 1, 0, 2, 3, 3, 5, 6, 7, 6, -7, -5, -5, -2, -3, -3, -3, 1, 0, -2, 0, -1, 2, 2, 3, 4, 4, 4, 6, 7, -8, -6, -6, -4, -4, -2, -2, -2, -2, -1, 0, 0, 1, 2, 2, 3, 4, 2, 5, 5, -6, -4, -5, -4, -3, -3, -1, -1, -2, -2, 0, 1, 2, 2, 4, 5, 6, 5, 6, 5, -7, -5, -4, -2, -3, -4, -2, -2, -2, -1, 2, 1, 1, 2, 3, 3, 4, 4, 4, 6],
]
class TestReproduce(DummyAlgorithmBase):
    """测试重现算法
    
    该算法用于验证环境的重现性和一致性，通过预定义的选择列表
    控制智能体的颜色变化，验证每个回合的行为是否一致。
    
    算法逻辑:
    - 跟踪回合数变化
    - 根据预定义的选择列表为每个智能体分配颜色
    - 验证智能体位置与预定义选择的对应关系
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化测试重现算法
        
        参数:
            n_agent: 每个线程中的智能体数量
            n_thread: 并行线程数量
            space: 动作空间定义
            mcv: 可视化监控器（可选）
            team: 所属队伍（0: 红队, 1: 蓝队）
        """
        super().__init__(n_agent, n_thread, space, mcv, team)
        self.episode = -1  # 回合计数器
    
    def interact_with_env(self, State_Recall):
        """
        与环境交互的具体实现
        
        策略逻辑:
        1. 检测环境重置事件，更新回合计数器
        2. 根据当前回合的预定义选择列表为智能体分配颜色
        3. 计算智能体位置对应的选择值
        4. 验证预定义选择与实际计算的匹配度
        
        参数:
            State_Recall: 包含环境状态信息的字典
        
        返回:
            actions: 智能体动作数组
            info: 额外的信息字典
        """
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        ENV_PAUSE = State_Recall['ENV-PAUSE']  # 环境暂停状态
        RST = State_Recall['Env-Suffered-Reset']  # 环境重置状态
        ENV_ACTIVE = ~ENV_PAUSE  # 环境活跃状态
        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        # 检测环境重置事件，更新回合计数器
        if all(RST):
            self.episode += 1

        # 创建动作数组，形状为 (线程数, 智能体数, 动作维度)
        actions = np.zeros(shape=(self.n_thread, self.n_agent, ActDigitLen))
        # 获取当前队伍智能体的UID范围
        self_agent_uid_range = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]

        # 遍历所有线程
        for thread in range(self.n_thread):
            if ENV_PAUSE[thread]: 
                continue  # 跳过暂停线程
            
            sel_l_ = []  # 存储当前线程的计算选择值
            # 提取当前线程中队伍智能体的X坐标
            x_arr_ = np.array([d['agentLocationArr'][0] for d in np.array(State_Recall['Latest-Team-Info'][thread]['dataArr'])[self_agent_uid_range]])
            
            # 为每个智能体分配动作
            for a in range(self.n_agent):
                sel = sel_l[self.episode][a]  # 从预定义列表获取选择值
                sel_ = (x_arr_[a] + 35) // 70  # 根据位置计算选择值
                sel_l_.append(int(sel_))  # 记录计算的选择值
                
                # 根据选择值分配颜色动作（取模3确保在3种颜色之间循环）
                actions[thread, a] = strActionToDigits(f'ActionSet1::ChangeColor;{pre_def_color[int(sel)%3]}')

        # 打印验证信息：比较预定义选择和实际计算的选择
        print(sel_l[self.episode][:10], sel_l_[:10])
        print(sel_l_)
        
        # 将暂停线程的动作设置为NaN（在multi_team.py中会再次处理）
        actions[ENV_PAUSE] = np.nan
        return actions, {}

