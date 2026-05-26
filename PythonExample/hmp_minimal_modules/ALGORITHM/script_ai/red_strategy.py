# -*- coding: utf-8 -*-
"""
红队（防守方）策略模块 (Red Team Defense Strategy)
==================================================

该模块实现了红队（防守方）的防御战术决策算法。
主要功能是根据战场态势，为红队的UGV（无人地面车辆）
选择最优的防御目标位置和行动模式。

核心策略：
1. 预测蓝队无人机占领关键点的时间
2. 计算红队UGV到达关键点的拦截时间
3. 使用匈牙利算法进行最优目标分配（一对一对抗）
4. 根据时间差决定进攻或防御模式：
   - 如果能在无人机占领前到达 → 进攻模式（攻击蓝队UGV）
   - 如果无法及时到达 → 防御模式（拦截/驱逐无人机）

算法特点：
- 基于时间窗口的决策逻辑
- 考虑单位最大移动速度
- 支持多对多的最优匹配
- 动态适应友军和敌军的存活状态变化

使用方式:
    from ALGORITHM.script_ai.red_strategy import defense_combat
    
    target_pos, target_id, mode = defense_combat(
        self_data, ally_data, enemy_data, 
        key_points, blue_alive, red_alive
    )

作者: UHMP 团队
创建时间: 2024年
最后修改: 2024年
"""

import numpy as np
import math
from scipy.optimize import linear_sum_assignment  # 匈牙利算法，用于最优分配


def defense_combat(self_data, ally_agents_data, enemy_agents_data, key_points, blue_alive, red_alive):
    """
    红队（防守方）主决策函数
    
    该函数是红队策略的核心，根据当前战场态势做出战术决策。
    
    算法流程:
    1. 提取双方智能体的位置和状态信息
    2. 计算蓝队无人机到各关键点的时间预估
    3. 计算红队UGV到各关键点的拦截时间
    4. 使用匈牙利算法进行红-蓝UGV的最优配对
    5. 比较占领时间和拦截时间，决定作战模式
    6. 输出目标位置、目标ID和作战模式标志

    Args:
        self_data (dict): 当前要决策的红队UGV数据
            格式示例: {'321': {'X': x, 'Y': y, 'Z': z, 'Yaw': yaw, 'Blood': blood}}
            
        ally_agents_data (dict): 友方其他红队UGV数据
            格式同self_data，不包含当前UGV
            
        enemy_agents_data (dict): 敌方（蓝队）所有智能体数据
            包含2个UGV + 1个无人机
            格式: {
                '211': {'X': x1, 'Y': y1, 'Z': z1, ...},
                '221': {'X': x2, 'Y': y2, 'Z': z2, ...},
                '231': {'X': x3, 'Y': y3, 'Z': z3, ...}  # 无人机
            }
            
        key_points (list): 关键点（夺控点）坐标列表
            格式: [[x1, y1, z1], [x2, y2, z2]]
            通常有2个关键点
            
        blue_alive (list): 蓝队UGV存活状态列表
            格式: [bool_UGV0, bool_UGV1]
            True表示存活，False表示已阵亡
            
        red_alive (list): 红队UGV存活状态列表
            格式: [bool_UGV0, bool_UGV1]
            索引对应关系：0→'311', 1→'321'

    Returns:
        tuple: 决策结果三元组 (target_position, target_id, flag)
        
        target_position (np.ndarray): 目标位置坐标 [x, y, z]
            - 进攻模式：目标蓝队UGV的位置
            - 防御模式：蓝队无人机的位置（用于拦截）
            - 特殊情况：保持当前位置
            
        target_id (int/np.int64): 目标ID索引
            - 对应enemy_agents_data中的敌方UGV索引
            - 用于后续追踪和状态更新
            
        flag (str): 作战模式标识
            - 'offense': 进攻模式，主动攻击敌方UGV
              （条件：能够在无人机占领前完成拦截）
            - 'defense': 防御模式，优先保护关键点
              （条件：无法及时阻止无人机占领）

    Algorithm Details:
        时间计算公式:
            time = distance / max_velocity
        
        匈牙利算法应用:
            将红蓝UGV之间的距离矩阵作为成本矩阵，
            寻找总距离最小的完美匹配方案，
            实现最优的一对一目标分配。

        决策阈值:
            if (drone_arrival_time >= min(red_intercept_time)):
                mode = 'offense'
            else:
                mode = 'defense'

    Example:
        >>> result = defense_combat(
        ...     self_data={'321': {...}},
        ...     ally_data={'311': {...}},
        ...     enemy_data={'211':..., '221':..., '231':...},
        ...     key_points=[[700, -3300], [-3000, 700]],
        ...     blue_alive=[True, True],
        ...     red_alive=[True, True]
        ... )
        >>> pos, tid, mode = result
        >>> print(f"目标位置: {pos}, 模式: {mode}")

    Note:
        - 所有距离和时间计算都在XY平面内（忽略高度Z）
        - 移动速度使用固定的最大速度值（未考虑加速度限制）
        - 无人机占领时间额外包含固定的时间常数time_to_win
        - 已阵亡的单位在计算中被排除或赋予极大值惩罚
    """
    
    # ========== 参数配置区 ==========
    
    # 红队（防守方）UGV最大速度
    # 单位: 游戏世界单位/秒
    # 影响拦截时间的计算结果
    red_car_max_vel = 600
    
    # 蓝队（进攻方）UGV最大速度
    # 用于参考，当前未直接使用
    blue_car_max_vel = 600
    
    # 蓝队无人机最大速度
    # 用于计算无人机到达关键点的时间
    blue_drone_max_vel = 600
    
    # 无人机占领关键点所需的基础时间
    # 单位: 秒
    # 即使无人机到达关键点后，仍需此时间才能完成占领动作
    # 这给了防守方额外的反应时间窗口
    time_to_win = 2.0
    
    # 驱离范围（驱离载荷的作用半径）
    # 单位: 游戏世界单位
    # 当红队UGV进入此范围时，可以驱离正在占领的无人机
    expel_range = 1200
    
    # 有效射击距离
    # 单位: 游戏世界单位
    # 当与敌方距离小于此值时可以开火攻击
    fire_dist = 2000

    # ========== 数据预处理 ==========
    
    # 收集所有敌方智能体的三维坐标
    all_enemy_agent_pos = []
    for agent_id, dict_value in enemy_agents_data.items():
        all_enemy_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
    
    """
    # 注释：收集敌方朝向信息（当前版本未使用）
    all_enemy_agent_yaw = []
    for agent_id, dict_value in enemy_agents_data.items():
        if agent_id != '231':  # 排除无人机
            all_enemy_agent_yaw.append([dict_value['Yaw']])
    """

    # 构建完整的友军数据字典（包含自身+盟友）
    if '311' in self_data.keys():
        # 当前决策的是311号车，盟友是321
        friend_agents_data = dict(self_data, **ally_agents_data)
    if '311' in ally_agents_data.keys():
        # 当前决策的是321号车，盟友是311
        friend_agents_data = dict(ally_agents_data, **self_data)
    
    # 收集所有友方智能体的三维坐标
    all_friend_agent_pos = []
    for agent_id, dict_value in friend_agents_data.items():
        all_friend_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
    
    """
    # 注释：收集友军朝向信息（当前版本未使用）
    all_friend_agent_yaw = []
    for agent_id, dict_value in friend_agents_data.items():
        all_friend_agent_yaw.append([dict_value['Yaw']])
    """

    # ========== 数据转换与初始化 ==========
    
    # 将Python列表转换为NumPy数组以便向量化运算
    target_location = np.array(key_points)           # 关键点坐标数组 (2, 3)
    red_car_current_pos = np.array(all_friend_agent_pos)  # 红队UGV当前位置 (2, 3)
    blue_car_current_pos = np.array(all_enemy_agent_pos[0:2])  # 蓝队UGV位置 (2, 3)
    blue_drone_current_pos = np.array([all_enemy_agent_pos[-1]])  # 蓝队无人机位置 (1, 3)

    # ========== 蓝队无人机时间预估 ==========
    
    # 计算蓝队无人机到每个关键点的二维平面距离
    # 结果形状: (1, 2) - 1个无人机 × 2个关键点
    blue_drone_dist_to_go = np.array([[np.linalg.norm(blue_drone_current_pos[a][:2] - target_location[b][:2]) for b in range(2)]
                                      for a in range(1)])
    
    # 计算无人机到达各关键点的时间（距离 / 最大速度）
    blue_drone_time_to_go = blue_drone_dist_to_go / blue_drone_max_vel
    
    # 如果已经非常接近某个关键点（时间<0.2秒），设置为一个很大的负数
    # 这样可以在后续比较时确保该点被视为"已被占领"
    if blue_drone_time_to_go[0][0] < 0.2:
        blue_drone_time_to_go[0][0] = -1000
    if blue_drone_time_to_go[0][1] < 0.2:
        blue_drone_time_to_go[0][1] = -1000

    # ========== 红队UGV拦截时间计算 ==========
    
    # 计算红队UGV到每个关键点的有效距离
    # 注意：这里减去了expel_range（驱离范围），表示需要进入驱离范围才算成功
    # 结果形状: (2, 2) - 2个红队UGV × 2个关键点
    red_car_dist_to_go = np.array(
        [[np.linalg.norm(red_car_current_pos[a][:2] - target_location[b][:2]) - expel_range for b in range(2)]
         for a in range(2)])
    
    # 计算红队UGV到达各关键点的拦截时间
    red_car_time_to_go = red_car_dist_to_go / red_car_max_vel
    
    # 如果某红队UGV已阵亡，将其拦截时间设为极大值（无法执行任务）
    if red_alive[0] is False:
        red_car_time_to_go[0] = 100000
    elif red_alive[1] is False:
        red_car_time_to_go[1] = 100000

    # 初始化下一步位置（默认为当前位置）
    red_car_next_pos = red_car_current_pos
    
    # ========== 主决策逻辑 ==========
    
    # 分支判断：根据红蓝双方的存活数量组合选择不同的策略
    if 0:  #np.sum(red_alive) == 0:  # 注释掉的分支：红队全灭的情况
        target_id = np.array([1, 1])
        # 此时无可用策略，保持原位
        
    else:
        # ===== 情况1：双方都满员（2 vs 2）=====
        if np.sum(red_alive) == 2 and np.sum(blue_alive) == 2:
            # 构建红蓝UGV之间的距离矩阵 (2×2)
            # red_blue_car_relative_dist[i][j] 表示第i个红队到第j个蓝队的距离
            red_blue_car_relative_dist = np.array(
                [[np.linalg.norm(red_car_current_pos[a][:2] - blue_car_current_pos[b][:2]) for b in
                  range(2)] for a in range(2)])
            
            # 使用匈牙利算法求解最优分配
            # 目标：最小化总的配对距离（使每个红队都能最快地接近一个蓝队）
            _, col_index = linear_sum_assignment(red_blue_car_relative_dist)
            
            # 根据分配结果获取目标位置和ID
            target_pos = blue_car_current_pos[col_index]
            target_id = col_index
            
        # ===== 情况2：红队1人 vs 蓝队2人 =====
        elif np.sum(red_alive) == 1 and np.sum(blue_alive) == 2:
            if red_alive[0] is True:
                # 只有红队0号存活，计算它到两个蓝队的距离
                red_blue_car_relative_dist = np.array(
                    [[np.linalg.norm(red_car_current_pos[0][:2] - blue_car_current_pos[b][:2]) for b in range(2)]])
                # 选择最近的蓝队作为目标
                target_pos = np.array(
                    [blue_car_current_pos[np.argmin(red_blue_car_relative_dist)], red_car_current_pos[1]])
            elif red_alive[1] is True:
                # 只有红队1号存活
                red_blue_car_relative_dist = np.array(
                    [[np.linalg.norm(red_car_current_pos[1][:2] - blue_car_current_pos[b][:2]) for b in range(2)]])
                target_pos = np.array(
                    [red_car_current_pos[0], blue_car_current_pos[np.argmin(red_blue_car_relative_dist)]])
            target_id = np.array([np.argmin(red_blue_car_relative_dist), np.argmin(red_blue_car_relative_dist)])
            
        # ===== 情况3：红队2人 vs 蓝队1人 =====
        elif np.sum(red_alive) == 2 and np.sum(blue_alive) == 1:
            if blue_alive[0] is True:
                # 只有蓝队0号存活，两个红队都瞄准它（集火）
                target_pos = np.array([blue_car_current_pos[0], blue_car_current_pos[0]])
                target_id = np.array([0, 0])
            elif blue_alive[1] is True:
                # 只有蓝队1号存活
                target_pos = np.array([blue_car_current_pos[1], blue_car_current_pos[1]])
                target_id = np.array([1, 1])
                
        # ===== 情况4：双方各剩1人 (1 vs 1) =====
        elif np.sum(red_alive) == 1 and np.sum(blue_alive) == 1:
            if red_alive[0] is True:
                # 红队0号存活
                if blue_alive[0] is True:
                    # 蓝队0号存活
                    target_pos = np.array([blue_car_current_pos[0], red_car_current_pos[1]])
                    target_id = np.array([0, 0])
                elif blue_alive[1] is True:
                    # 蓝队1号存活
                    target_pos = np.array([blue_car_current_pos[1], red_car_current_pos[1]])
                    target_id = np.array([1, 1])
            elif red_alive[1] is True:
                # 红队1号存活
                if blue_alive[0] is True:
                    target_pos = np.array([red_car_current_pos[0], blue_car_current_pos[0]])
                    target_id = np.array([0, 0])
                elif blue_alive[1] is True:
                    target_pos = np.array([red_car_current_pos[0], blue_car_current_pos[1]])
                    target_id = np.array([1, 1])
                    
        else:
            # 其他特殊情况：保持原位
            red_car_next_pos = red_car_current_pos
            target_id = np.array([1, 1])

        # ===== 作战模式决策：进攻 vs 防御 =====
        
        # 计算蓝队无人机完成占领的总时间 = 到达时间 + 占领所需时间
        blue_success_time = blue_drone_time_to_go + time_to_win * 0.0
        
        # 判断条件：如果对于所有关键点，红队都能在无人机完成占领前到达
        # 则采用进攻模式；否则采用防御模式
        if (blue_success_time - np.min(red_car_time_to_go, axis=0, keepdims=True) >= 0).all() and np.sum(
                blue_alive) > 0:
            
            # ===== 进攻模式 (Offense Mode) =====
            # 可以阻止无人机占领，直接攻击蓝队UGV以消灭威胁源
            red_car_next_pos = target_pos
            flag = 'offense'
            
        else:
            # ===== 防御模式 (Defense Mode) =====
            # 无法及时阻止占领，转而保护最危险的关键点
            
            # 找到时间差最大的关键点（即最紧急的关键点）
            target_defense_index = np.argmin(
                blue_success_time - np.min(red_car_time_to_go, axis=0, keepdims=True))
            
            # 根据存活情况设置防御目标位置
            if red_alive[0] is True and red_alive[1] is True:
                # 两个红队都存活，都前往拦截无人机位置
                red_car_next_pos[0][:2] = blue_drone_current_pos[0][0:2]
                red_car_next_pos[1][:2] = blue_drone_current_pos[0][0:2]
            elif red_alive[0] is True and red_alive[1] is False:
                # 只有0号存活，前往拦截
                red_car_next_pos[0][:2] = blue_drone_current_pos[0][0:2]
            elif red_alive[0] is False and red_alive[1] is True:
                # 只有1号存活，前往拦截
                red_car_next_pos[1][:2] = blue_drone_current_pos[0][0:2]
                
            flag = 'defense'

        # ========== 返回决策结果 ==========
        
        # 根据当前决策的UGV ID返回对应的决策结果
        if '311' in self_data.keys():
            # 当前决策的是311号车，返回第0个元素的结果
            return red_car_next_pos[0], target_id[0], flag
        else:
            # 当前决策的是321号车，返回第1个元素的结果
            return red_car_next_pos[1], target_id[1], flag


if __name__ == '__main__':
    """
    测试代码 - 验证红队策略函数的功能
    
    测试场景说明：
    - 地图配置：标准双关键点地图
    - 双方配置：2v2 UGV + 1 UAV（蓝队）
    - 初始状态：全部满血存活
    
    测试目的：
    - 验证目标分配是否合理
    - 验证作战模式切换逻辑
    - 检查边界情况处理
    """
    
    # 智能体ID说明：
    # 211和221是进攻方blue小车（UGV）
    # 231是进攻方blue无人机（UAV）
    # 311和321是防守方red小车（UGV）
    
    # 当前要决策的防守方red小车的信息（这里是321号车）
    self_data = {'321': {'X': -3.0, 'Y': 2.5, 'Z': 0, 'Yaw': 10, 'Blood': 100}}
    
    # 其余防守方red小车的信息（311号车）
    ally_agents_data = {'311': {'X': 0.0, 'Y': 1.5, 'Z': 0, 'Yaw': 20, 'Blood': 100}}
    
    # 进攻方blue小车和无人机信息（完整敌方数据）
    enemy_agents_data = {
        '211': {'X': 1.5, 'Y': -2.0, 'Z': 0, 'Yaw': 30, 'Blood': 100},   # UGV 0
        '221': {'X': -2.5, 'Y': -2.5, 'Z': 0, 'Yaw': 40, 'Blood': 100},  # UGV 1
        '231': {'X': 0.7, 'Y': 3.3, 'Z': 1.5, 'Yaw': 0}                   # UAV
    }
    
    # 夺控点（关键点）坐标信息
    key_points = [[0.7, 3.3, 0], [-3.0, -0.7, 0]]
    
    # 存活状态：蓝队和红队各2个UGV的存活状态
    blue_alive = [True, True]  # [UGV0, UGV1]
    red_alive = [True, True]   # [UGV0(311), UGV1(321)]
    
    # 调用主决策函数并打印结果
    target_position, target_id, flag = defense_combat(
        self_data, ally_agents_data, enemy_agents_data, 
        key_points, blue_alive, red_alive
    )
    
    print('红队目标位置:', target_position)
    print('\r\n')
    print('目标ID:', target_id)
    print('\r\n')
    print('作战模式:', flag)
