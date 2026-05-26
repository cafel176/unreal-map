# -*- coding: utf-8 -*-
"""
UHMAP LS MP算法 - 多人协作策略 (Multi-Player Collaboration Strategy)
========================================================================

该文件实现了UHMP LS（Land-Sea）场景的多智能体协同算法。
重点在于多智能体之间的任务分配和协调配合。

核心功能:
1. 使用匈牙利算法进行最优目标分配
2. 支持领导者-跟随者编队模式
3. 实现动态的任务重分配机制
4. 提供向量运算辅助函数

算法特点:
- 基于距离最优的匹配算法
- 支持动态环境适应
- 可扩展的任务分配框架

主要类和函数:
- assign_opponent(): 对手分配函数
- vector_shift_towards(): 向量偏移计算
- 各DummyAlgorithmXxx: 具体算法实现类

使用方式:
    from ALGORITHM.script_ai.uhmap_ls_mp import <AlgorithmClass>
    
作者: UHMP 团队
"""

import copy, atexit
import numpy as np
from UTIL.tensor_ops import distance_mat_between
from scipy.optimize import linear_sum_assignment
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from config import GlobalConfig


class DummyAlgConfig():
    """算法配置类"""
    reserve = ""
