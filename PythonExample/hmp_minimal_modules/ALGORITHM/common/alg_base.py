"""
算法基础类 (Algorithm Base Class)

这是整个算法体系的根基类，定义了所有算法共有的基本属性和接口。

位置: ALGORITHM/common/alg_base.py
层级: 最顶层基类
继承关系:
    AlgorithmBase (本文件) → RLAlgorithmBase (rl_alg_base.py) → PPO_MA 等

职责:
1. 初始化和管理基本的算法元信息（智能体数、线程数、空间配置等）
2. 提供 interact_with_env 的抽象接口声明
3. 桥接全局配置 (GlobalConfig) 与具体算法实现
"""

import os
import time
import torch
import traceback
import numpy as np
from config import GlobalConfig       # 全局配置管理器
from UTIL.colorful import *           # 彩色终端输出工具


class AlgorithmBase():
    """
    算法基础类 (Algorithm Base Class)

    所有强化学习算法的公共祖先类。负责:
    - 存储环境和智能体的基本配置信息
    - 提供动作空间和观测空间的访问接口
    - 管理设备 (CPU/GPU) 配置
    - 连接全局监控和日志系统

    Args:
        n_agent (int): 智能体/Agent 的数量（如 MOBA 中每队的英雄数量）
        n_thread (int): 并行环境线程/实例的数量（用于 Vectorized Environment）
        space (dict): 状态-动作空间定义，格式:
            {
                'act_space': <gym.Space>,  # 动作空间（Discrete/MultiDiscrete 等）
                'obs_space': <gym.Space>,  # 观测空间（Box/Dict 等）
            }
        mcv (object, optional): 监控可视化控制器 (Monitor Control Viewer)
            用于记录和可视化训练过程中的各项指标
        team (object, optional): 队伍/阵营相关的配置信息（多队伍场景使用）

    Attributes:
        n_thread (int): 并行环境线程数
        n_agent (int): 智能体数量
        team (object): 队伍配置
        act_space (gym.Space): 动作空间定义
        obs_space (gym.Space): 观测空间定义
        ScenarioConfig (object): 场景配置（从 GlobalConfig 获取）
            包含如 RewardAsUnity, AvailActProvided 等场景特定设置
        mcv (object): 监控可视化对象
        device (torch.device): 计算设备（CPU 或 CUDA）
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化算法基础属性

        Args:
            见类文档
        """
        # ----- 环境和智能体基本配置 -----
        self.n_thread = n_thread    # 并行环境实例数量（VectorizedEnv 的 env 数量）
        self.n_agent = n_agent      # 每个环境中的智能体数量
        self.team = team            # 队伍/分组信息（多智能体/多队伍场景使用）

        # ----- 空间定义 -----
        # 动作空间: 定义智能体可以执行的动作集合及其结构
        # 例如 Discrete(N) 表示 N 个离散动作，MultiDiscrete([n1,n2,...]) 表示多维离散动作
        self.act_space = space['act_space']

        # 观测空间: 定义智能体接收到的观测数据的结构和范围
        # 例如 Box(low, high, shape) 表示连续观测空间
        self.obs_space = space['obs_space']

        # ----- 全局配置桥接 -----
        # ScenarioConfig 包含场景特定的配置参数，如:
        # - RewardAsUnity: 是否使用团队统一奖励
        # - AvailActProvided: 环境是否提供可用动作掩码
        # - 其他场景相关超参数
        self.ScenarioConfig = GlobalConfig.ScenarioConfig

        # ----- 监控系统 -----
        self.mcv = mcv  # Monitor Control Viewer，用于记录训练曲线等可视化数据

        # ----- 计算设备 -----
        # 决定 PyTorch 张量运算在 CPU 还是 GPU 上执行
        self.device = GlobalConfig.device  # 通常为 torch.device('cuda') 或 torch.device('cpu')

    def interact_with_env(self, team_intel):
        """
        与环境交互的抽象接口（必须在子类中实现）

        这是算法与环境通信的核心方法，每次环境需要决策时都会调用此方法。

        典型实现流程（以 PPO 为例）:
        1. 从 team_intel 中提取当前观测 (observation)
        2. 对观测进行预处理（归一化、特征提取等）
        3. 通过策略网络 (Policy Network) 前向传播获取动作分布
        4. 从动作分布中采样或贪婪选择动作
        5. 返回动作给环境执行

        Args:
            team_intel: 队伍情报对象，通常包含:
                - 最新观测数据 (observations)
                - 可用动作掩码 (available actions mask)
                - 其他环境状态信息

        Returns:
            待定（由子类定义）: 通常是动作张量或动作列表

        Raises:
            NotImplementedError: 如果子类没有实现此方法
        """
        raise NotImplementedError
