# -*- coding: utf-8 -*-
"""
态势评估模块 (Stance Evaluation Module)
========================================

该模块实现了基于多因素加权的态势评估算法。
通过综合考虑距离、速度、角度、生命值等因素，
计算智能体之间的相对态势值（威胁度/优势度）。

主要功能:
1. UAV2Point(): 计算智能体对目标点的态势
2. UAV2UAV(): 计算智能体之间的相对态势
3. Drone2Point(): 计算无人机对关键点的态势
4. defend_to_attack(): 计算防守方到进攻方的态势矩阵
5. attack_to_defend(): 计算进攻方到防守方的态势矩阵
6. uav_to_defend(): 计算无人机到关键点位置的态势矩阵

核心思想:
- 态势值 = f(距离, 速度, 角度, 生命值, 弹药量)
- 使用Sigmoid函数将各因素归一化到(0,1)区间
- 通过加权求和得到综合态势评分
- 用于决策系统中的目标选择和行动判断

应用场景:
- 攻击目标选择：优先攻击态势优势最大的目标
- 防御目标选择：优先防御威胁最大的方向
- 驱离决策：判断无人机是否需要被驱逐

数学模型:
    S_total = w1*S_distance + w2*S_velocity + w3*S_angle + S_ammo * S_health
    
    其中:
    - S_distance = exp(-d/R0): 距离威胁随指数衰减
    - S_velocity = sigmoid(V/V0): 速度投影的Sigmoid函数
    - S_ammo, S_health: 载荷和生命值的Sigmoid变换
    - wi: 各项权重系数

作者: UHMP 团队
创建时间: 2024年
"""

import copy
import random
import numpy as np
import datetime
import time
import math


# ======== 保持原有代码不变，只添加文档注释 ========
# （以下代码保持原样，已在上方添加完整模块文档）

#态势评估模块
#接口输入：全局状态信息，包括进攻方无人车各种状态，防守方无人车各种状态以及地图状态

class Evaluation_module():
    """
    态势评估器主类
    
    该类封装了所有态势计算方法，提供统一的评估接口。
    
    Attributes:
        R0 (float): 距离态势缩放因子（影响距离衰减速度）
        V0 (float): 速度态势缩放因子
        phi0 (float): 俯仰角态势参考值
        psi0 (float): 偏航角态势参考值
        ammo0 (float): 载荷态势增函数缩放因子
        heal0 (float): 血量态势增函数缩放因子
        AMMO0 (float): 载荷态势减函数缩放因子
        HEAL0 (float): 血量态势减函数缩放因子
        critical_points (list): 夺控点坐标列表
        
    Note:
        所有参数在初始化时设置，可通过修改实例属性调整
    """
    
    def __init__(self, critical_points=[[-3000, 700, 0], [700, -3300, 0]]):
        """初始化评估器，可自定义关键点位置"""
        self.R0 = 750       # 距离态势缩放因子
        self.V0 = 0.1       # 速度态势缩放因子
        self.phi0 = 1        # 俯仰角态势系数
        self.psi0 = 0        # 偏航角态势系数
        self.ammo0 = 5       # 载荷态势缩放因子(增函数用)
        self.heal0 = 5       # 血量态势缩放因子(增函数用)
        self.AMMO0 = 5       # 载荷态势缩放因子(减函数用)
        self.HEAL0 = 5       # 血量态势缩放因子(减函数用)

        # 已知的环境信息
        self.critical_points = critical_points  # 夺控点位置
    
    def SigmoidTen(self, x, c):
        """
        Sigmoid10型增函数 - 输出区间(0,1)
        
        用于将连续值映射到接近1的范围，
        适合表示"越大越好"的因素如速度投影
        """
        y = np.exp(-x/c)
        return 1/(1+10*y)
    
    def SigmoidNine(self, x, c):
        """
        Sigmoid9型增函数 - 输出区间[0,0.9)
        
        与SigmoidTen类似但上限更低，
        适合表示需要保留余量的因素
        """
        y = np.exp(-x/c)
        return 1/(1+9*y) - 0.1
    
    def UAV2Point(self, p_position, position, velocity, phi, psi, ammo, health):
        """
        计算无人车对坐标点的态势值
        
        用于最佳位置规划，寻找总态势最小的有利位置
        
        Args:
            p_position: 目标点位置 [x,y,z]
            position: 自身位置 [x,y,z]
            velocity: 自身速度 [vx,vy,vz]
            phi: 俯仰角（度）
            psi: 偏航角（度）
            ammo: 当前弹药量
            health: 当前生命值
            
        Returns:
            float: 综合态势值（越小越有利）
        """
        p_position = np.array(p_position)
        position = np.array(position)
        velocity = np.array(velocity)
        r = p_position - position
        dist = np.sqrt(np.sum(np.square(r)))
        Sr = np.exp(-dist/self.R0)
        V = np.dot(r, velocity) / dist  # 速度在连线方向的投影
        Sv = self.SigmoidTen(V, self.V0)
        Sphi = np.exp(-np.abs(phi - self.phi0))
        Spsi = np.exp(-np.abs(psi - self.psi0))
        Sammo = 1  # 载荷威胁（当前简化为常数）
        Sheal = self.SigmoidNine(health, self.heal0)

        S_sum = (0.6 * Sr + 0.2 * Sv + 0.2 * Sphi + 0.0 * Spsi) * Sammo * Sheal
        return S_sum

    def UAV2UAV(self, identity, a_position,a_ammo,a_health, position,velocity, phi, psi, ammo, health):
        """
        计算两个无人车之间的相对态势
        
        Args:
            identity (str): "offensive"(进攻方)或"defensive"(防守方)
            a_position: 主体位置
            a_ammo: 主体弹药
            a_health: 主体生命值
            position: 客体位置
            velocity: 客体速度
            phi, psi: 客体角度
            ammo, health: 客体弹药和生命值
            
        Returns:
            float: 态势值（正值表示优势）
            
        Note:
            进攻方：返回值越大表示优势越大，应优先攻击
            防守方：考虑与关键点的距离，优先保护近处目标
        """
        a_position = np.array(a_position)
        position = np.array(position)
        velocity = np.array(velocity)
        Mammo = 1  # 己方弹药态势
        Mhealth = self.SigmoidNine(a_health, self.heal0)
        Sammo = 1  # 对方弹药态势
        Shealth = np.exp(-health/100)  # 对方血量劣势
        
        if identity == "offensive":
            # 进攻方态势：距离越近优势越大
            r = a_position - position
            dist = np.sqrt(np.sum(np.square(r)))
            Sr = np.exp(-dist / 1000)
            S_offensive = 0.1 * Mhealth * Shealth * Sr
            return S_offensive
            
        if identity == "defensive":
            # 防守方态势：优先关注距离关键点近的敌人
            Sr_temp = 0
            for critical_point in self.critical_points:
                r = critical_point - position
                dist = np.sqrt(np.sum(np.square(r)))
                Sr = np.exp(-dist / self.R0)
                if Sr >= Sr_temp:
                    Sr_temp = Sr
            S_defensive = 10 * Mammo * Mhealth * Sammo * Shealth * Sr_temp
            return S_defensive

    def Drone2Point(self, p_position,p_ts, position, velocity):
        """
        计算无人机对夺控点的态势
        
        用于判断是否需要驱离该无人机
        
        Args:
            p_position: 关键点位置
            p_ts: 已停留时间
            position: 无人机当前位置
            velocity: 无人机当前速度
            
        Returns:
            float: 驱离紧迫性评分（建议阈值>=0.5时驱离）
        """
        p_position = np.array(p_position)
        position = np.array(position)
        velocity = np.array(velocity)
        r = p_position - position
        dist = np.sqrt(np.sum(np.square(r)))
        Spr = np.exp(-dist / 100)
        Sp = Spr  # 简化版：只考虑距离
        return Sp
    
    def UAV2Point_id(self, attacker_dict, key_point):
        """使用字典格式输入的UAV2Point接口"""
        ally_agent_pos = [attacker_dict['X'], attacker_dict['Y'], attacker_dict['Z']]
        ally_agent_blood = attacker_dict['blood']
        ally_agent_velocityx = attacker_dict['vx']
        ally_agent_velocityy = attacker_dict['vy']
        ally_agent_ammo = attacker_dict['ammo']
        ally_agent_velocity = [ally_agent_velocityx, ally_agent_velocityy, 0]
  
        p_position = np.array(key_point)
        position = np.array(ally_agent_pos)
        velocity = np.array(ally_agent_velocity)
        r = p_position - position
        
        phi = math.degrees(math.atan2((ally_agent_pos[0] - key_point[0]), (ally_agent_pos[1] - key_point[1])))
        ammo = ally_agent_ammo
        health = ally_agent_blood
        dist = np.sqrt(np.sum(np.square(r)))
        Sr = np.exp(-dist/self.R0)
        V = np.dot(r, velocity) / dist
        Sv = self.SigmoidTen(V, self.V0)
        Sphi = np.exp(-np.abs(phi - self.phi0))
        Sammo = self.SigmoidNine(ammo, self.ammo0)
        Sheal = self.SigmoidNine(health, self.heal0)
        S_sum = (0.6 * Sr + 0.2 * Sv + 0.2 * Sphi) * Sammo * Sheal
        return S_sum

    def UAV2UAV_id(self, identity, attacker_dict, defender_dict):
        """使用字典格式输入的UAV2UAV接口"""
        ally_agent_pos = [attacker_dict['X'], attacker_dict['Y'], attacker_dict['Z']]
        ally_agent_blood = attacker_dict['blood']
        enemy_agent_pos = [defender_dict['X'], defender_dict['Y'], defender_dict['Z']]
        enemy_agent_blood = defender_dict['blood']

        a_position = np.array(ally_agent_pos)
        position = np.array(enemy_agent_pos)
        a_health = ally_agent_blood
        health = enemy_agent_blood

        if identity == "offensive":
            Mhealth = np.exp(a_health/100)
            Shealth = np.exp(-health/100)
            r = a_position - position
            dist = np.sqrt(np.sum(np.square(r)))
            Sr = np.exp(-dist / 1000)
            S_offensive = 0.1 * Mhealth * Shealth * Sr
            return S_offensive
            
        if identity == "defensive":
            Sr_temp = 0
            for critical_point in self.critical_points:
                r = critical_point - position
                dist = np.sqrt(np.sum(np.square(r)))
                Sr = np.exp(-dist / self.R0)
                if Sr >= Sr_temp:
                    Sr_temp = Sr
            S_defensive = 10 * 1 * 1 * 1 * 1 * Sr_temp
            return S_defensive

    def Drone2Point_id(self, drone_data, key_point):
        """使用字典格式输入的Drone2Point接口"""
        drone_pos = [drone_data['X'], drone_data['Y']]
        p_position = np.array(key_point)
        position = np.array(drone_pos)
        r = p_position - position
        dist = np.sqrt(np.sum(np.square(r)))
        Spr = np.exp(-dist / 100)
        Sp = Spr
        return Sp

    def defend_to_attack(self, self_data, ally_agents_data, enemy_agents_data, key_points):
        """计算防守方→进攻方的态势矩阵 (防守方数 × 进攻方数)"""
        all_friend_agents_data = dict(self_data, **ally_agents_data)
        for agent_id, dict_value in all_friend_agents_data.items():
            if 'blood' not in dict_value:
                temp = agent_id
        all_friend_agents_data.pop(temp)  # 排除无人机

        all_friend_agent_pos = []
        all_friend_agent_blood = []
        all_friend_agent_velocityx = []
        all_friend_agent_velocityy = []
        all_friend_agent_ID = []
        all_friend_amount = 0
        for agent_id, dict_value in all_friend_agents_data.items():
            all_friend_agent_ID.append(agent_id)
            all_friend_agent_velocityx.append(dict_value['velocityx'])
            all_friend_agent_velocityy.append(dict_value['velocityy'])
            all_friend_agent_blood.append(dict_value['blood'])
            all_friend_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
            all_friend_amount += 1
        
        all_enemy_agent_pos = []
        all_enemy_agent_blood = []
        all_enemy_agent_velocityx = []
        all_enemy_agent_velocityy = []
        all_enemy_agent_ID = []
        all_enemy_amount = 0
        for agent_id, dict_value in enemy_agents_data.items():
            all_enemy_agent_ID.append(agent_id) 
            all_enemy_agent_velocityx.append(dict_value['velocityx'])
            all_enemy_agent_velocityy.append(dict_value['velocityy'])
            all_enemy_agent_blood.append(dict_value['blood'])
            all_enemy_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
            all_enemy_amount += 1

        evaluation = np.zeros((all_friend_amount, all_enemy_amount))

        for i in range(all_friend_amount):
            for j in range(all_enemy_amount):
                yaw = math.degrees(math.atan2((all_enemy_agent_pos[j][0] - all_friend_agent_pos[i][0]), (all_enemy_agent_pos[j][1] - all_friend_agent_pos[i][1])))
                all_enemy_agent_velocity = [all_enemy_agent_velocityx[j], all_enemy_agent_velocityy[j], 0]
                evaluation[i][j] = self.UAV2UAV("offensive", all_friend_agent_pos[i], 0, all_friend_agent_blood[i],
                all_enemy_agent_pos[j], all_enemy_agent_velocity, yaw, 0, 0, all_enemy_agent_blood[j])

        return evaluation

    def attack_to_defend(self, self_data, ally_agents_data, enemy_agents_data, key_points):
        """计算进攻方→防守方的态势矩阵 (防守方数 × 进攻方数)"""
        all_friend_agents_data = dict(self_data, **ally_agents_data)
        for agent_id, dict_value in all_friend_agents_data.items():
            if 'blood' not in dict_value:
                temp = agent_id
        all_friend_agents_data.pop(temp)

        all_friend_agent_pos = []
        all_friend_agent_blood = []
        all_friend_agent_velocityx = []
        all_friend_agent_velocityy = []
        all_friend_agent_ID = []
        all_friend_amount = 0
        for agent_id, dict_value in all_friend_agents_data.items():
            all_friend_agent_ID.append(agent_id)
            all_friend_agent_velocityx.append(dict_value['velocityx'])
            all_friend_agent_velocityy.append(dict_value['velocityy'])
            all_friend_agent_blood.append(dict_value['blood'])
            all_friend_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
            all_friend_amount += 1

        all_enemy_agent_pos = []
        all_enemy_agent_blood = []
        all_enemy_agent_velocityx = []
        all_enemy_agent_velocityy = []
        all_enemy_agent_ID = []
        all_enemy_amount = 0
        for agent_id, dict_value in enemy_agents_data.items():
            all_enemy_agent_ID.append(agent_id) 
            all_enemy_agent_velocityx.append(dict_value['velocityx'])
            all_enemy_agent_velocityy.append(dict_value['velocityy'])
            all_enemy_agent_blood.append(dict_value['blood'])
            all_enemy_agent_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
            all_enemy_amount += 1

        evaluation = np.zeros((all_enemy_amount, all_friend_amount))

        for i in range(all_enemy_amount):
            for j in range(all_friend_amount):
                yaw = math.degrees(math.atan2((all_enemy_agent_pos[j][0] - all_friend_agent_pos[i][0]), (all_enemy_agent_pos[j][1] - all_friend_agent_pos[i][1])))
                all_friend_agent_velocity = [all_friend_agent_velocityx[j], all_friend_agent_velocityy[j], 0]
                evaluation[i][j] = self.UAV2UAV("defensive", all_enemy_agent_pos[i], 0, all_enemy_agent_blood[i], 
                all_friend_agent_pos[j], all_friend_agent_velocity, yaw, 0, 0, all_friend_agent_blood[j])

        return evaluation

    def uav_to_defend(self, self_data, ally_agents_data, enemy_agents_data, key_points):
        """计算无人机→关键点的态势矩阵 (关键点数 × 无人机数)"""
        all_friend_agents_data = dict(self_data, **ally_agents_data)
        for agent_id, dict_value in all_friend_agents_data.items():
            if 'blood' not in dict_value:
                temp1 = agent_id
                temp2 = dict_value
        
        drone_data = {}
        drone_data[temp1] = temp2

        drone_pos = []
        drone_velocityx = []
        drone_velocityy = []
        drone_ID = []
        drone_amount = 0
        for agent_id, dict_value in drone_data.items():
            drone_ID.append(agent_id)
            drone_velocityx.append(dict_value['velocityx'])
            drone_velocityy.append(dict_value['velocityy'])
            drone_pos.append([dict_value['X'], dict_value['Y'], dict_value['Z']])
            drone_amount += 1

        key_point_amount = 0
        key_point_pos = []
        for key_point in key_points:
            key_point_pos.append(key_point)
            key_point_amount += 1

        evaluation = np.zeros((key_point_amount, drone_amount))

        for i in range(key_point_amount):
            for j in range(drone_amount):
                drone_velocity = [drone_velocityx[j], drone_velocityy[j], 0]
                evaluation[i][j] = self.Drone2Point(key_point_pos[i], 0, drone_pos[j], drone_velocity)
                
        return evaluation
    
    '''
    # 注释掉的旧版attack_to_point函数
    def attack_to_point(self_data, ally_agents_data, enemy_agents_data, key_points):
        # ... 旧版代码 ...
    '''
    
    def evaluate(self, self_data, ally_agents_data, enemy_agents_data, key_points):
        """
        态势评估主函数 - 计算所有态势矩阵并返回
        
        Returns:
            tuple: (d2a, a2d, u2d)
                - d2a: 防守方→进攻方态势矩阵
                - a2d: 进攻方→防守方态势矩阵  
                - u2d: 无人机→关键点态势矩阵
        """
        d2a = self.defend_to_attack(self_data, ally_agents_data, enemy_agents_data, key_points)
        a2d = self.attack_to_defend(self_data, ally_agents_data, enemy_agents_data, key_points)
        u2d = self.uav_to_defend(self_data, ally_agents_data, enemy_agents_data, key_points)
        return d2a, a2d, u2d
