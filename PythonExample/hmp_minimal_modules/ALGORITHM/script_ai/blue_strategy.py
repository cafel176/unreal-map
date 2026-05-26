"""
蓝队进攻策略模块 (Blue Team Offense Strategy)
该模块实现了蓝队（进攻方）的作战策略，包括UGV（无人地面车辆）和UAV（无人机）的协同作战。

主要功能:
- UGV作战策略：根据敌我状态选择攻击目标或防御姿态
- UAV作战策略：根据关键点安全性选择占领目标
- 态势评估：基于距离和安全性评估作战态势

作者: UHMP 团队
创建时间: 2024年
"""

import numpy as np
import math


def offense_combat(self_data, ally_agents_data, enemy_agents_data, key_points, blue_alive, red_alive,
                   agent_type):
    """
    蓝队进攻作战决策函数
    
    根据智能体类型（UGV或UAV）和当前战场态势，制定相应的作战策略。
    
    参数:
        self_data: 当前智能体的数据字典
        ally_agents_data: 友方智能体数据字典
        enemy_agents_data: 敌方智能体数据字典
        key_points: 关键点（夺控点）坐标列表
        blue_alive: 蓝队存活状态列表 [UGV1, UGV2]
        red_alive: 红队存活状态列表 [UGV1, UGV2]
        agent_type: 智能体类型 (0: UGV, 1: UAV)
    
    返回:
        对于UGV: (target_position, target_id, flag) - 目标位置、目标ID、作战标志
        对于UAV: target_position - 目标位置
    """
    # 防守方red小车最大速度
    red_car_max_vel = 600
    # 进攻方blue小车最大速度
    blue_car_max_vel = 600
    # 进攻方blue无人机最大速度
    blue_drone_max_vel = 600
    # 进攻方无人机占领夺控点胜利时间
    time_to_win = 2.0
    # 驱离载荷作用范围
    expel_range = 1200
    # 无人车打击距离
    fire_dist = 2000

    # 收集所有敌方智能体位置
    all_enemy_agent_pos = []
    for agent_id, dict_value in enemy_agents_data.items():
        all_enemy_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
    
    """
    # 收集所有敌方智能体偏航角（已注释）
    all_enemy_agent_yaw = []
    for agent_id, dict_value in enemy_agents_data.items():
        if agent_id != '231':
            all_enemy_agent_yaw.append([dict_value['Yaw']])
    """
    
    # 获取无人机当前位置（ID '231' 通常为无人机）
    blue_drone_current_pos = np.array([[ally_agents_data['231']['X'], ally_agents_data['231']['Y'], ally_agents_data['231']['Z']]])
    ally_agents_data.pop('231')  # 从友方数据中移除无人机，只保留UGV
    
    # 合并自身数据和友方数据
    if '211' in self_data.keys():
        friend_agents_data = dict(self_data, **ally_agents_data)
    if '211' in ally_agents_data.keys():
        friend_agents_data = dict(ally_agents_data, **self_data)
    
    # 收集所有友方智能体位置
    all_friend_agent_pos = []
    for agent_id, dict_value in friend_agents_data.items():
        all_friend_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
    
    """
    # 收集所有友方智能体偏航角（已注释）
    all_friend_agent_yaw = []
    for agent_id, dict_value in friend_agents_data.items():
        all_friend_agent_yaw.append([dict_value['Yaw']])
    """

    # 转换关键点坐标为numpy数组
    target_location = np.array(key_points)
    red_car_current_pos = np.array(all_enemy_agent_pos)
    blue_car_current_pos = np.array(all_friend_agent_pos)
    blue_car_current_pos = blue_car_current_pos  # 冗余赋值，保持代码一致性

    # UGV（无人地面车辆）策略
    if agent_type == 0:
        # 计算无人机到各个关键点的距离，用于评估无人机安全状况
        drone_keypoint_relative_dist = np.array([[np.linalg.norm(blue_drone_current_pos[0][:2] - target_location[b][:2])
                                                  for b in range(2)]])
        
        # 根据敌方存活状态和无人机安全距离决定作战模式
        if red_alive[0] is True and red_alive[1] is True:
            # 两个敌方UGV都存活，需要评估无人机安全
            dist_red_car_blue_drone = np.array(
                [[np.linalg.norm(red_car_current_pos[a][:2] - blue_drone_current_pos[0][:2])]
                 for a in range(2)])
            # 如果任何敌方UGV距离无人机小于驱离范围，则进入防御模式保护无人机
            if np.min(dist_red_car_blue_drone) < expel_range:# and np.argmin(drone_keypoint_relative_dist) < 600:
                flag = 'defense'
            else:
                flag = 'offense'
        elif red_alive[0] is True and red_alive[1] is False:
            # 只有第一个敌方UGV存活
            dist_red_car_blue_drone = np.linalg.norm(red_car_current_pos[0][:2] - blue_drone_current_pos[0][:2])
            if dist_red_car_blue_drone < expel_range:# and np.argmin(drone_keypoint_relative_dist) < 600:
                flag = 'defense'
            else:
                flag = 'offense'
        elif red_alive[0] is False and red_alive[1] is True:
            # 只有第二个敌方UGV存活
            dist_red_car_blue_drone = np.linalg.norm(red_car_current_pos[1][:2] - blue_drone_current_pos[0][:2])
            if dist_red_car_blue_drone < expel_range:# and np.argmin(drone_keypoint_relative_dist) < 600:
                flag = 'defense'
            else:
                flag = 'offense'
        elif red_alive[0] is False and red_alive[1] is False:
            # 没有敌方UGV存活，全力进攻
            flag = 'offense'
        
        # 进攻模式：选择攻击目标
        if flag == 'offense':
            if blue_alive[0] is True or blue_alive[1] is True:
                # 友方UGV存在时，计算友方UGV的中心位置用于协同作战
                if blue_alive[0] is True and blue_alive[1] is True:
                    # 两个友方UGV都存活，计算中心点作为协同作战参考点
                    center_x = (blue_car_current_pos[0][0] + blue_car_current_pos[1][0]) / 2
                    center_y = (blue_car_current_pos[0][1] + blue_car_current_pos[1][1]) / 2
                    center_z = (blue_car_current_pos[0][2] + blue_car_current_pos[1][2]) / 2
                elif blue_alive[0] is True and blue_alive[1] is False:
                    # 只有第一个友方UGV存活，以该UGV位置为中心
                    center_x = blue_car_current_pos[0][0]
                    center_y = blue_car_current_pos[0][1]
                    center_z = blue_car_current_pos[0][2]
                elif blue_alive[0] is False and blue_alive[1] is True:
                    # 只有第二个友方UGV存活，以该UGV位置为中心
                    center_x = blue_car_current_pos[1][0]
                    center_y = blue_car_current_pos[1][1]
                    center_z = blue_car_current_pos[1][2]

                blue_center = np.array([[center_x, center_y, center_z]])

                # 根据敌方存活状态选择攻击目标
                if red_alive[0] is True and red_alive[1] is True:
                    # 两个敌方UGV都存活，选择距离友方中心最近的敌方作为优先攻击目标
                    dist = np.array([[np.linalg.norm(blue_center[0][:2] - red_car_current_pos[b][:2])
                                      for b in range(2)]])
                    target_pos = red_car_current_pos[np.argmin(dist)]
                    target_id = np.argmin(dist)
                elif red_alive[0] is True and red_alive[1] is False:
                    # 只有第一个敌方UGV存活，直接攻击该目标
                    target_pos = red_car_current_pos[0]
                    target_id = 0
                elif red_alive[0] is False and red_alive[1] is True:
                    # 只有第二个敌方UGV存活，直接攻击该目标
                    target_pos = red_car_current_pos[1]
                    target_id = 1
                elif red_alive[0] is False and red_alive[1] is False:
                    # 没有敌方UGV存活，攻击第一个关键点
                    target_pos = target_location[0]
                    target_id = 1
            else:
                # 没有友方UGV存活，保持当前位置
                target_pos = blue_car_current_pos[0]
                target_id = 0
        else:
            # 防御模式：移动到无人机附近保护无人机
            target_pos = blue_drone_current_pos[0]
            # 在无人机周围设置防御位置，保持一定距离
            target_pos[0] = target_pos[0] + (-2000 * np.sign(blue_drone_current_pos[0][0]))
            target_pos[1] = target_pos[1] + (-3000 * np.sign(blue_drone_current_pos[0][1]))
            target_pos[2] = blue_car_current_pos[0][2]
            target_id = 0
        return target_pos, target_id, flag
    # UAV（无人机）策略
    elif agent_type == 1:
        # 计算无人机到各个关键点的距离，用于选择目标
        drone_keypoint_relative_dist = np.array([[np.linalg.norm(blue_drone_current_pos[0][:2] - target_location[b][:2])
                                                  for b in range(2)]])
        
        # 评估每个关键点的安全性（是否在敌方UGV的驱离范围外）
        safe_target_location = []
        for index in range(2):
            if red_alive[0] is True and red_alive[1] is True:
                # 两个敌方UGV都存活，计算到每个敌方UGV的距离
                dist = np.array([[np.linalg.norm(target_location[index][:2] - red_car_current_pos[b][:2])
                                  for b in range(2)]])
                # 如果最小距离大于驱离范围，则该关键点安全
                if np.min(dist) > expel_range:
                    safe_target_location.append(True)
                else:
                    safe_target_location.append(False)
            elif red_alive[0] is True and red_alive[1] is False:
                # 只有第一个敌方UGV存活
                dist = np.linalg.norm(target_location[index][:2] - red_car_current_pos[0][:2])
                if dist > expel_range:
                    safe_target_location.append(True)
                else:
                    safe_target_location.append(False)
            elif red_alive[0] is False and red_alive[1] is True:
                # 只有第二个敌方UGV存活
                dist = np.linalg.norm(target_location[index][:2] - red_car_current_pos[1][:2])
                if dist > expel_range:
                    safe_target_location.append(True)
                else:
                    safe_target_location.append(False)
            elif red_alive[0] is False and red_alive[1] is False:
                # 没有敌方UGV存活，两个关键点都安全
                safe_target_location = [True, True]
                break  # 不需要继续检查其他关键点

        # 根据关键点安全状况选择目标
        if safe_target_location[0] is True and safe_target_location[1] is True:
            # 两个关键点都安全，选择最安全的关键点（敌方UGV距离最远）
            red_car_dist = np.array(
                [[np.linalg.norm(red_car_current_pos[a][:2] - target_location[b][:2]) - expel_range for b in range(2)]
                 for a in range(2)])
            
            # 如果敌方UGV已阵亡，将其距离设为极大值，使其不影响决策
            if red_alive[0] is False:
                red_car_dist[0] = 100000  # 极大值，表示该敌方已不存在
            elif red_alive[1] is False:
                red_car_dist[1] = 100000  # 极大值，表示该敌方已不存在

            # 选择每个关键点与所有敌方UGV的最大距离中的最大值（最安全的关键点）
            target_defense_index = np.argmax(np.max(red_car_dist, axis=0, keepdims=True))
            
            # 计算无人机到每个关键点的距离（可选，当前策略未使用）
            blue_drone_dist_to_go = np.array(
                [[np.linalg.norm(blue_drone_current_pos[a][:2] - target_location[b][:2]) for b in range(2)]
                 for a in range(1)])
            
            # 返回最安全的关键点作为目标
            return target_location[target_defense_index]
        elif safe_target_location[0] is True and safe_target_location[1] is False:
            # 只有第一个关键点安全，选择它
            return target_location[0]
        elif safe_target_location[0] is False and safe_target_location[1] is True:
            # 只有第二个关键点安全，选择它
            return target_location[1]
        elif safe_target_location[0] is False and safe_target_location[1] is False:
            # 两个关键点都不安全，返回两个关键点的中点作为临时位置
            return np.array([(target_location[0][0] + target_location[0][1]) / 2,
                             (target_location[1][0] + target_location[1][1]) / 2])


if __name__ == '__main__':
    """
    蓝队策略模块测试代码
    用于验证offense_combat函数的功能和输出
    """
    agent_type = 0  # 测试UGV策略 (0: UGV, 1: UAV)
    
    # 智能体ID说明：
    # 211和221是进攻方blue小车（UGV）
    # 231是进攻方blue无人机（UAV）
    # 311和321是防守方red小车（UGV）
    
    # 当前要决策的blue小车的信息（自身数据）
    self_data = {'211': {'X': 1500, 'Y': -2000, 'Z': 0, 'Yaw': 30, 'Blood': 100}}
    
    # 友方智能体数据（包括无人机）
    ally_agents_data = {'221': {'X': -2500, 'Y': -2500, 'Z': 0, 'Yaw': 40, 'Blood': 100},
                        '231': {'X': 700, 'Y': 3300, 'Z': 1500, 'Yaw': 0}}
    
    # 敌方智能体数据（防守方red小车）
    enemy_agents_data = {'311': {'X': 2700.0, 'Y': 3300, 'Z': 0, 'Yaw': 20, 'Blood': 100},
                         '321': {'X': -1000, 'Y': -700, 'Z': 0, 'Yaw': 10, 'Blood': 100}}
    
    # 夺控点（关键点）坐标信息
    key_points = [[700, 3300, 0], [-2500, -700, 0]]
    
    # 存活状态：蓝队和红队各两个UGV的存活状态
    blue_alive = [True, True]  # [UGV1, UGV2] 存活状态
    red_alive = [True, True]   # [UGV1, UGV2] 存活状态
    
    # 根据智能体类型调用相应的策略函数
    if agent_type == 0:
        # UGV策略测试
        target_position, target_id, flag = offense_combat(self_data, ally_agents_data, enemy_agents_data,
                                                          key_points, blue_alive, red_alive, agent_type)
        print("UGV目标位置:", target_position)
        print('\r\n')
        print("目标ID:", target_id)
        print('\r\n')
        print("作战模式:", flag)
    elif agent_type == 1:
        # UAV策略测试
        target_position = offense_combat(self_data, ally_agents_data, enemy_agents_data,
                                         key_points, blue_alive, red_alive, agent_type)
        print("UAV目标位置:", target_position)
