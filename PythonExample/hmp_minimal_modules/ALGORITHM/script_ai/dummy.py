# -*- coding: utf-8 -*-
"""
Dummy算法基类及实现 (Dummy Algorithm Base & Implementations)
==============================================================

该文件定义了UHMP算法框架的基础类和一个简单的测试算法实现。

主要组件:
1. DummyAlgConfig - 算法配置类（占位符）
2. DummyAlgorithmBase - 基础算法抽象类
   - 提供标准化的初始化和接口
   - 实现通用的环境交互框架
3. DummyAlgorithm - 测试用简单算法
   - 交替执行两种不同的动作模式
   - 用于验证环境接口和数据流

使用场景:
- 作为新算法的父类模板
- 单元测试和集成测试
- 验证环境数据格式

作者: UHMP 团队
"""

import numpy as np
from UTIL.tensor_ops import copy_clone

class DummyAlgConfig():
    """算法配置类 - 保留字段供扩展"""
    reserve = ""

class DummyAlgorithmBase():
    """
    基础算法类 - 所有UHMP算法的标准接口
    
    该类定义了算法必须实现的接口:
    - __init__(): 初始化参数和环境配置
    - forward(): 前向传播（神经网络接口）
    - to(): 设备转换（PyTorch兼容）
    - interact_with_env(): 与环境交互的主方法
    
    Attributes:
        n_agent (int): 每个线程的智能体数量
        n_thread (int): 并行线程数量
        ScenarioConfig: 全局场景配置对象
        
    Note:
        interact_with_env()是核心方法，必须在子类中重写
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """初始化基础算法"""
        from config import GlobalConfig
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.ScenarioConfig = GlobalConfig.ScenarioConfig

    def forward(self, inp, state, mask=None):
        """前向传播（神经网络相关，基类未实现）"""
        raise NotImplementedError

    def to(self, device):
        """设备转换"""
        return self
    
    def interact_with_env(self, State_Recall):
        """
        与环境交互的基础实现 - 返回全零动作
        
        Args:
            State_Recall (dict): 包含观察数据的环境状态字典
            
        Returns:
            tuple: (actions, info)
                - actions: 形状(n_agent, n_thread)的动作数组
                - info: 空字典
                
        Note:
            暂停线程的动作会被设为NaN
        """
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        
        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        
        n_active_thread = sum(ENV_ACTIVE)

        # 验证观察数据与活跃线程数匹配
        assert len(State_Recall['Latest-Obs']) == n_active_thread, ('make sure we have the right batch of obs')

        actions = np.zeros(shape=(self.n_thread, self.n_agent))

        # 暂停线程设为NaN
        actions[ENV_PAUSE] = np.nan
        
        # 转置维度
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}


class DummyAlgorithm(DummyAlgorithmBase):
    """
    简单测试算法 - 交替执行两种动作模式
    
    行为描述:
    - 偶数步(2k): 执行动作类型5 + 循环目标选择(0-4)
    - 奇数步(2k+1): 动作类型5 + 不同循环目标
    
    用途:
    - 验证动作编码和解码流程
    - 测试环境的数据流是否正常
    - 作为新算法开发的起点模板
    """
    
    def interact_with_env(self, State_Recall):
        """简单测试算法的主逻辑"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')
        
        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')
        
        n_active_thread = sum(ENV_ACTIVE)

        assert len(State_Recall['Latest-Obs']) == n_active_thread, ('make sure we have the right batch of obs')

        # 创建4维动作数组：(线程, 智能体, [AT, TT, HT, SP])
        actions = np.zeros(shape=(self.n_thread, self.n_agent, 4))

        env0_step = State_Recall['Current-Obs-Step']
        
        # 根据步数奇偶性交替执行不同动作
        if env0_step%2==0:
            actions[..., 0] = 1   # AT=1
            for i in range(5): 
                actions[:, i, 1] = i  # TT: 0-4循环
            actions[..., 2] = 0   # HT=0
            actions[..., 3] = 0   # SP=0
        else:
            actions[..., 0] = 5   # AT=5
            for i in range(5): 
                actions[:, i, 1] = i  # TT: 0-4循环
            actions[..., 2] = 0
            actions[..., 3] = 0

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}
