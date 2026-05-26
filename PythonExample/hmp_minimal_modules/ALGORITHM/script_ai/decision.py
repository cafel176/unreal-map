# -*- coding: utf-8 -*-
"""
决策模块 - 基于有限状态机的战术决策系统
==========================================

本模块实现了完整的战场决策系统，采用有限状态机（FSM）架构，
管理进攻方（蓝队）和防守方（红队）的所有智能体行为决策。

主要组件：
1. decision类 - 主决策控制器
   - 管理攻击方UGV（无人地面车辆）
   - 管理无人机UAV（侦察单位）
   - 管理防守方UGV
   
2. 状态机系统：
   - 进攻方状态：idle(空闲) → attack(攻击) → retreat(撤退) → dead(死亡)
   - 无人机状态：idle(空闲) → running(移动中) / hold(占领)
   - 防守方状态：idle(空闲) → attack(攻击) → expel(驱离) → retreat(撤退)

3. 任务分配器（TaskAssign）：
   - 负责为攻击方分配目标
   - 为无人机分配侦察点
   - 为防守方分配防御任务

作者: AI Assistant
创建时间: 2024
最后修改: 2024
"""

import copy
import random
import numpy as np
import datetime
import time
from ALGORITHM.script_ai.assignment import *
from ALGORITHM.script_ai.global_params import *


class decision():
	"""
	主决策类 - 战场态势分析与战术决策
	
	该类是整个决策系统的核心，负责：
	- 维护所有智能体的当前状态
	- 执行状态转换逻辑
	- 输出各智能体的目标位置和动作指令
	- 协调攻击方、无人机、防守方的协同作战
	
	Attributes:
		attackers (dict): 攻击方UGV字典 {ID: {属性}}
			属性包括: X, Y, Z(坐标), Yaw(朝向), blood(生命值), state(状态列表)
			
		drone (dict): 无人机字典
			属性同上，state格式为 [状态, 关键点索引]
			
		defenders (dict): 防守方UGV字典
			属性同 attackers
			
		assigner (TaskAssign): 任务分配器实例
			负责智能体任务分配和目标选择
			
		alive_attack (int): 存活的攻击方数量
		alive_defend (int): 存活的防守方数量

	Example:
		>>> # 创建决策实例
		>>> DecisionMake = decision(attackers_data, drone_data, defenders_data)
		>>> 
		>>> # 获取攻击方动作
		>>> attack_actions = DecisionMake.act(type='attackers')
		>>> 
		>>> # 获取防守方动作
		>>> defend_actions = DecisionMake.act(type='defenders')
	"""
	
	def __init__(self, attackers, drone, defenders):
		"""
		初始化决策系统
		
		Args:
			attackers (dict): 攻击方UGV初始数据
				格式: {
					'ID1': {'X': x1, 'Y': y1, 'Z': z1, 'Yaw': yaw1, 
					        'blood': blood1, 'state': ['idle']},
					'ID2': {...}
				}
				
			drone (dict): 无人机初始数据
				格式: {'X': x, 'Y': y, 'Z': z, 'Yaw': yaw, 
				        'blood': blood, 'state': ['idle']}
				        
			defenders (dict): 防守方UGV初始数据
				格式同 attackers
				
		Note:
			- 初始化时会创建TaskAssign实例用于后续任务分配
			- 所有智能体初始状态应为['idle']
		"""
		super(decision, self).__init__()
		self.attackers = attackers  # 存储攻击方UGV数据
		self.drone = drone          # 存储无人机数据
		self.defenders = defenders  # 存储防守方UGV数据

		# 创建任务分配器，用于协调各智能体的目标分配
		self.assigner = TaskAssign(self.attackers, self.drone, self.defenders)


	# output actions - 输出动作指令
	def act(self, type=None):
		"""
		输出动作指令 - 根据当前状态生成各智能体的目标位置
		
		该方法是决策系统的主要接口，每帧调用一次，返回所有智能体应该移动到的目标位置。
		
		Args:
			type (str): 决策类型，指定要为哪一方生成动作
				- 'attackers' (默认): 为攻击方（蓝队）生成动作
				  包括所有存活的攻击方UGV和无人机
				- 'defenders': 为防守方（红队）生成动作
				  包括所有存活的防守方UGV

		Returns:
			dict: 动作字典 {智能体ID: 目标位置[x, y, z]}
				对于攻击方: {'211': [x1,y1,z1], '221': [x2,y2,z2], 'drone': [x3,y3,z3]}
				对于防守方: {'311': [x1,y1,z1], '321': [x2,y2,z2]}
				
				目标位置的语义:
				- 死亡单位: 返回其当前位置（不移动）
				- 攻击状态: 返回敌方目标附近的位置（带偏移以保持射击距离）
				- 撤退状态: 返回安全撤退点或远离敌方的位置
				- 空闲状态: 返回当前位置（原地待命）
				
		Note:
			- 调用此方法前应确保已更新所有智能体的最新状态数据
			- 返回的目标位置会被运动控制模块用于路径规划和移动
			- 攻击方的目标位置会根据目标ID动态偏移，避免碰撞
		"""
		actions_list = {}  # 存储所有智能体的动作指令

		# 统计存活数量，用于态势评估和决策判断
		self.alive_attack = len([att for att in list(self.attackers.values()) if 'dead' not in att['state']])
		self.alive_defend = len([ded for ded in list(self.defenders.values()) if 'dead' not in ded['state']])

		# 默认处理攻击方
		if not type:
			type = 'attackers'

		if type == 'attackers':
			# ========== 攻击方（蓝队）决策逻辑 ==========
			
			# 首先执行攻击方状态转换，更新每个攻击者的当前状态
			self.attack_StateTrans()

			# 遍历每个攻击方UGV，根据当前状态生成对应的动作指令
			for ID, attr in self.attackers.items():

				# 情况1：已死亡的单位保持在原地不动
				if 'dead' in attr['state']:
					des_pos = [attr['X'], attr['Y'], attr['Z']]
					actions_list[ID] = des_pos
					continue

				# 情况2：正在攻击且已有明确目标（state[1] != '0'表示已有目标）
				if 'attack' in attr['state'] and attr['state'][1] is not '0':
					def_ID = attr['state'][1]  # 获取目标敌方ID
					opp = self.defenders[def_ID]   # 获取目标敌方数据
					# 目标位置设为目标敌方当前位置偏移(-400,-400)，保持合适的射击距离
					des_pos = [opp['X']-400, opp['Y']-400, opp['Z']]
					actions_list[ID] = des_pos

				# 情况3：正在撤退状态
				elif 'retreat' in attr['state']:
					# 检查无人机是否在执行任务（非idle状态），如果有则向远离关键点方向撤退
					if self.drone['state'][0] is not 'idle':
						select_key_points = key_points[self.drone['state'][1]]
						agent_pos = [attr['X'], attr['Y'], attr['Z']]
						# 根据相对位置计算撤退方向向量
						if select_key_points[1] - agent_pos[1] > 50 and select_key_points[0] - agent_pos[0] > 50:
							k = (select_key_points[1] - agent_pos[1]) / (select_key_points[0] - agent_pos[0])
							# 向远离关键点的方向撤退1400个单位
							des_pos = [agent_pos[0] - 1400, agent_pos[1] - 1400 * k, agent_pos[2]]
						else:
							# 如果距离很近，简单地向-X方向撤退
							des_pos = [agent_pos[0] - 1400, agent_pos[1], agent_pos[2]]
					else:
						# 无人机空闲时，撤退到预设的固定撤退点
						des_pos = ATTA_RETREAT_POS
					actions_list[ID] = des_pos

				# 情况4：空闲状态，原地不动等待指令
				elif 'idle' in attr['state']:
					des_pos = [attr['X'], attr['Y'], attr['Z']]
					actions_list[ID] = des_pos

			# ========== 攻击目标分配逻辑 ==========
			
			# 找出所有需要分配目标的攻击者（state长度>1且state[1]=='0'表示等待目标分配）
			assign_attackers = [ID for ID, attr in self.attackers.items() if (len(attr['state'])>1 and attr['state'][1] == '0')]

			# 如果有攻击者需要分配目标
			if len(assign_attackers)>0:
				# 使用任务分配器选择最优的攻击目标
				target_ID = self.assigner.assign_attack(assign_attackers)
				target = self.defenders[target_ID]

			# 为所有待分配目标的攻击者设置相同的目标位置（实现集中火力策略）
			for attacker_ID in assign_attackers:
				# 目标位置带(-300,-300)偏移，避免多个攻击者重叠
				actions_list[attacker_ID] = [target['X']-300, target['Y']-300, target['Z']]
				# 更新攻击者的目标ID记录
				self.attackers[attacker_ID]['state'][1] = target_ID


			# ========== 无人机动作决策逻辑 ==========
			
			# 执行无人机状态转换
			self.drone_StateTrans()
			if 'idle' in self.drone['state']:
				# 空闲状态：原地悬停保持当前位置
				des_pos = [self.drone['X'], self.drone['Y'], self.drone['Z']]
			elif 'running' in self.drone['state'] or 'hold' in self.drone['state']:
				# 移动中或占领状态：前往指定的关键点进行侦察/占领
				des_pos = key_points[self.drone['state'][1]]

			# 将无人机的动作指令加入动作列表
			actions_list['drone'] = des_pos


		# same as attackers - 防守方决策逻辑与攻击方类似但行为不同
		elif type == 'defenders':
			# ========== 防守方（红队）决策逻辑 ==========
			
			# 首先执行防守方状态转换
			self.defend_StateTrans()

			# 遍历每个防守方UGV，根据当前状态生成对应的动作指令
			for ID, attr in self.defenders.items():

				# 情况1：已死亡的单位保持在原地
				if 'dead' in attr['state']:
					des_pos = [attr['X'], attr['Y'], attr['Z']]
					actions_list[ID] = des_pos
					continue

				# 情况2：攻击状态，直接前往目标位置（与攻击方不同，不添加偏移）
				if 'attack' in attr['state']:
					def_ID = attr['state'][1]
					opp = self.attackers[def_ID]
					des_pos = [opp['X'], opp['Y'], opp['Z']]

				# 情况3：驱离状态，前往被入侵的关键点进行驱离
				elif 'expel' in attr['state']:
					des_pos = key_points[attr['state'][1]]

				# 情况4：撤退状态，前往预设的防守方撤退点
				elif 'retreat' in attr['state']:
					des_pos = DEF_RETREAT_POS

				# 情况5：空闲状态，前往第一个关键点进行防守
				elif 'idle' in attr['state']:
					des_pos = key_points[0]

				# 将当前单位的动作加入列表
				actions_list[ID] = des_pos


		else:
			raise ValueError('invalid type!')  # 无效的类型参数，抛出异常

		return actions_list



	# state machine - 攻击方状态机
	def attack_StateTrans(self, ):
		"""
		攻击方状态转换逻辑 - 管理每个攻击方UGV的状态变化
		
		实现有限状态机（FSM），处理以下状态转换：
		
		状态转换图:
			idle ──→ attack ──→ retreat ──→ attack
			  ↑         │           │
			  └─────────┘───────────┘
			              ↓
		            dead (终态)
		            
		转换条件:
		1. idle → attack: 有存活的防守方时自动进入攻击状态
		2. attack → idle: 目标敌方死亡，重新等待分配目标
		3. attack → retreat: 生命值过低(≤10)或无法攻击时撤退
		4. retreat → attack: 生命值恢复(>10)且有存活敌人时可重新攻击
		5. 任意 → dead: 生命值降至阈值(≤2)以下

		Note:
			- 此方法在act()中被调用
			- 每个智能体每帧都会被检查并可能更新状态
			- 状态更新会影响后续的动作生成
		"""

		# attackers - 遍历所有攻击方UGV进行状态检查
		for ID in list(self.attackers.keys()):
			attr = self.attackers[ID]

			# ========== 死亡检测 ==========
			# check alive/dead(blood thres: 2)
			if attr['blood'] <= 2 and 'dead' not in attr['state']:
				attr['blood'] = 0  # 将血量归零
				attr['state'] = ['dead']  # 标记为死亡状态
				continue  # 死亡单位不再进行其他状态检查

			# ========== 空闲→攻击转换 ==========
			# idle2attack: 空闲状态下，如果有存活的防守方，进入攻击模式
			if 'idle' in attr['state']:
				if self.alive_defend > 0:
					# 设置为攻击状态，目标ID暂时设为'0'表示等待分配
					attr['state'] = ['attack']
					def_ID = '0'
					attr['state'].append(def_ID)

				continue  # 处理完当前状态转换后跳到下一个单位

			# ========== 攻击→空闲/撤退转换 ==========
			# attack2idle/retreat(blood thres: 10)
			if 'attack' in attr['state']:
				def_ID = attr['state'][1]
				is_attack = self.assigner.is_attack(ID)  # 检查是否还能继续攻击

				# 2idle: 目标敌方已死亡，回到空闲状态重新等待分配
				if 'dead' in self.defenders[def_ID]['state']:
					attr['state'] = ['attack']
					def_ID = '0'
					attr['state'].append(def_ID)
				elif not is_attack:
					# 无法攻击（距离太远或被阻挡），转为撤退状态
					attr['state'] = ['retreat']

				continue

			# ========== 撤退→攻击转换 ==========
			# retreat2attack: 撤退中的单位在满足条件下可重新发起攻击
			if 'retreat' in attr['state']:
				# 条件：有存活敌人 且 自身血量>10（恢复到可战斗水平）
				if self.alive_defend > 0 and attr['blood'] > 10:
					is_attack = self.assigner.is_attack(ID)
					if is_attack:
						# 可以重新攻击，切换回攻击状态
						attr['state'] = ['attack']
						def_ID = '0'
						attr['state'].append(def_ID)
					# 备选方案（注释掉的代码）：根据距离判断是否可以重新攻击
					# dist_list = [np.linalg.norm(np.array([attr['X'], attr['Y'], attr['Z']]) - np.array([ded['X'], ded['Y'], ded['Z']])) for ded in self.defenders.values()]
					# min_dist = min(dist_list)
					# if min_dist > 1500:
					# 	attr['state'] = ['attack']
					# 	def_ID = '0'
					# 	attr['state'].append(def_ID)

		# 注释掉的代码：无人机初始分配（已在drone_StateTrans中实现）
		# if 'idle' in self.drone['state']:
		# self.drone['state'] = self.assigner.assign_2point()


	def drone_StateTrans(self, ):
		"""
		无人机状态转换逻辑 - 管理无人机（UAV）的状态变化
		
		无人机主要用于侦察和占领关键点，其状态转换相对简单：
		
		状态转换图:
			idle ──→ running ──→ running(切换目标)
			  ↑                    ↓
			  └──────── hold (到达目标后)
			  
		状态说明:
		- idle: 空闲待命状态
		- running: 正在移动到指定关键点
		- hold: 已到达关键点并进行占领（当前未使用此状态）
		
		转换逻辑:
		1. idle → running: 分配初始侦察任务
		2. running → running: 如果被驱离或需要切换目标，则更换关键点

		Note:
			- 无人机的决策优先保证安全
			- 当检测到被敌方威胁时会自动切换到另一个关键点
			- 关键点选择由assigner.assign_drone_ini()决定
		"""
		
		drone_pos = [self.drone['X'], self.drone['Y']]  # 获取无人机当前位置(X,Y)

		# ========== 初始任务分配 ==========
		if 'idle' in self.drone['state']:
			# 无人机空闲时，使用分配器为其分配初始侦察任务
			self.drone['state'] = self.assigner.assign_drone_ini()

		# 注释掉的代码：run2hold转换（到达目标后转为hold状态）
		# # run2hold
		# elif 'running' in self.drone['state']:
		# 	cur_point_idx = self.drone['state'][1]
		# 	cur_point_pos = key_points[cur_point_idx]
		# 	if np.linalg.norm(np.array(drone_pos) - np.array(cur_point_pos)) < 10:
		# 		self.drone['state'] = ['hold', cur_point_idx]
		# 	else:
		# 		pass
		elif 'running' in self.drone['state']:
			# ========== 移动中的无人机状态更新 ==========
			cur_point_idx = self.drone['state'][1]  # 当前目标关键点索引
			cur_point_pos = key_points[cur_point_idx]  # 获取目标关键点位置
			
			# 检查是否被敌方驱离威胁
			if self.assigner.judge_expeled():
				# 被驱离时，切换到另一个关键点（0↔1）
				self.drone['state'] = ['running', int(1 - cur_point_idx)]
				# 重新调用分配器进行完整的状态评估
				self.drone['state'] = self.assigner.assign_drone_ini()
			else:
				# 没有被驱离威胁，继续前往当前目标
				pass

	# defender - 防守方状态机
	def defend_StateTrans(self, ):
		"""
		防守方状态转换逻辑 - 管理每个防守方UGV的状态变化
		
		实现防守方的有限状态机，处理以下状态转换：
		
		状态转换图:
			idle ──→ attack/expel ──→ retreat
			  ↑           │              │
			  └───────────┘──────────────┘
			                 ↓
		               dead (终态)
		               
		状态说明:
		- idle: 空闲防守状态，在关键点附近待命
		- attack: 攻击入侵的敌方单位
		- expel: 前往关键点驱离敌方无人机
		- retreat: 撤退到安全位置恢复

		转换条件:
		1. idle → attack/expel: 根据分配器决定攻击或驱离任务
		2. attack → retreat: 生命值过低(≤10)且目标仍存活时撤退
		3. attack → idle: 目标敌方已死亡
		4. 任意 → dead: 生命值降至阈值(≤2)以下

		Note:
			- 防守方的主要任务是保护关键点不被占领
			- 驱离逻辑优先于攻击（保护关键点优先）
			- 此方法在act(type='defenders')中被调用
		"""
		
		for ID in list(self.defenders.keys()):
			attr = self.defenders[ID]

			# ========== 死亡检测 ==========
			if attr['blood'] <= 2 and 'dead' not in attr['state']:
				attr['blood'] = 0
				attr['state'] = ['dead']
				continue  # 死亡单位不再处理

			# ========== 注释掉的旧版驱离逻辑 ==========
			# # expel nearest (最近的威胁)
			# if self.assigner.assign_expel(ID) is not None:
			# 	attr['state'] = self.assigner.assign_expel(ID)
			# 	continue

			# # expel both (多个威胁)
			# if self.assigner.assign_expel() is not None:
			# 	attr['state'] = self.assigner.assign_expel()
			# 	continue
			#
			# # idle2attack (空闲转攻击)
			# if self.alive_attack>0 and self.assigner.assign_defend() is not None:
			# 	attr['state'] = self.assigner.assign_defend()
			# 	continue
			
			# ========== 主决策：使用分配器决定下一步动作 ==========
			attr['state'] = self.assigner.assign_defend(ID)

			# ========== 攻击状态下的特殊处理 ==========
			# attack2idle/retreat(blood thres: 10)
			if 'attack' in attr['state']:
				att_ID = attr['state'][1]  # 获取当前攻击目标ID

				# 2retreat: 血量过低且目标存活，撤退保命
				if attr['blood'] <= 10 and att_ID in self.attackers.keys() and self.attackers[att_ID]['blood'] > 5:
					attr['state'] = ['retreat']

				# 2idle: 目标已死亡，回到空闲状态重新等待任务
				elif 'dead' in self.attackers[att_ID]['state']:
					attr['state'] = ['idle']

			# 注释掉的备用方案：
			# else:
			# 	attr['state'] = self.assigner.assign_defend(ID)



def test():

	# test initial data
	# ally_agents_data={"221": {"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}, "231": {"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":1.5, "Yaw":0, 'blood':100, 'state': ['idle']}}
	# enemy_agents_data={"311": {"ammo": 100, "velocity": 0.8, "X":5, "Y":5, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}, "321": {"ammo": 100, "velocity": 0.8, "X":6, "Y":6, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}}

	# test dead detection √
	# ally_agents_data={"221": {"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':0, 'state': ['idle']}, "231": {"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":1.5, "Yaw":0, 'blood':1, 'state': ['retreat']}}
	# drone_data={"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':0, 'state': ['idle']}
	# enemy_agents_data={"311": {"ammo": 100, "velocity": 0.8, "X":5, "Y":5, "Z":0, "Yaw":0, 'blood':1, 'state': ['attack']}, "321": {"ammo": 100, "velocity": 0.8, "X":6, "Y":6, "Z":0, "Yaw":0, 'blood':0, 'state': ['dead']}}

	# test idle2attack √
	# ally_agents_data={"221": {"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}, "231": {"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":1.5, "Yaw":0, 'blood':100, 'state': ['idle']}}
	# drone_data={"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':0, 'state': ['idle']}
	# enemy_agents_data={"311": {"ammo": 100, "velocity": 0.8, "X":5, "Y":5, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}, "321": {"ammo": 100, "velocity": 0.8, "X":6, "Y":6, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}}

	# test attack2idle √
	# ally_agents_data={"221": {"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':100, 'state': ['attack', '311']}, "231": {"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":1.5, "Yaw":0, 'blood':100, 'state': ['attack', '311']}}
	# drone_data={"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':0, 'state': ['idle']}
	# enemy_agents_data = {}

	# test attack2retreat √
	ally_agents_data={"221": {"ammo": 100, "velocity": 0.5, "X":1, "Y":1, "Z":0, "Yaw":0, 'blood':11, 'state': ['attack', '311']}, "231": {"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":1.5, "Yaw":0, 'blood':10, 'state': ['attack', '311']}}
	drone_data={"ammo": 100, "velocity": 0.5, "X":-3, "Y":0, "Z":0, "Yaw":0, 'blood':0, 'state': ['idle']}
	enemy_agents_data={"311": {"ammo": 100, "velocity": 0.8, "X":2, "Y":1, "Z":0, "Yaw":0, 'blood':6, 'state': ['idle']}, "321": {"ammo": 100, "velocity": 0.8, "X":6, "Y":6, "Z":0, "Yaw":0, 'blood':100, 'state': ['idle']}}
	# enemy_agents_data={"311":{"ammo": 100, "velocity": 0.5, "X":2, "Y":2, "Z":0, "Yaw":0, 'blood':11, 'state': ['expel']}}

	DecisionMake = decision(ally_agents_data, drone_data, enemy_agents_data)

	attackers = DecisionMake.attackers
	defenders = DecisionMake.defenders
	drone = DecisionMake.drone

	# decision module test
	attack_actions = DecisionMake.act(type='attackers')
	defend_actions = DecisionMake.act(type='defenders')

	print('attack property: ', attackers)
	print('defend property: ', defenders)

	att_states = []
	def_states = []
	for k, v in attackers.items():
		att_states.append({k:v['state']})
	for k, v in defenders.items():
		def_states.append({k:v['state']})

	drone_state = drone['state']

	print('attack states: ', att_states)
	print('defend states: ', def_states)
	print('drone states: ', drone_state)

	print('attack actions: ', attack_actions)
	print('defend actions: ', defend_actions)



if __name__ == '__main__':

	test()

	# DecisionMake = decision(ally_agents_data, enemy_agents_data)

	# while(1):

	# 	attack_actions = DecisionMake.act(type='attackers')
	# 	defend_actions = DecisionMake.act(type='defenders')

	# 	time.sleep(0.05)
