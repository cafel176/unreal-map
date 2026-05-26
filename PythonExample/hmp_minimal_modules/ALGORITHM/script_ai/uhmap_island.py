# -*- coding: utf-8 -*-
"""
UHMAP Island算法 - 海岛场景专用策略 (Island Scenario Algorithm)
=====================================================================

该文件实现了UHMP海岛（Island）场景的专用控制算法。
海岛场景是一种特定的任务环境，具有独特的地形和目标配置。

主要特点:
- 针对岛屿地形的特殊移动策略
- 适配海岛场景的目标分配逻辑
- 优化的路径规划算法

使用方式:
    在海岛场景配置中使用此算法:
    Algorithm = "script_ai.uhmap_island.<AlgorithmClass>"
    
作者: UHMP 团队
"""

from cmath import isinf, pi
from turtle import done
import numpy as np
import math
from MISSION.uhmap.action_v3 import strActionToDigits, ActDigitLen
from config import GlobalConfig


class DummyAlgConfig():
    """算法配置类"""
    reserve = ""
