"""任务分配模块

该模块负责为智能体分配不同的任务，包括攻击、防御、驱逐等策略。
通过评估模块计算态势值，根据智能体状态和位置动态分配任务。

主要功能:
- 攻击任务分配
- 无人机初始位置分配
- 防御任务分配
- 驱逐任务分配
- 撤退判断
"""

import copy
import random
import numpy as np
import datetime
import time
from ALGORITHM.script_ai.module_evaluation import *
from ALGORITHM.script_ai.global_params import *


class TaskAssign(object):
	"""
	任务分配类
	
	负责为攻击方、无人机和防御方分配具体的任务。
	通过评估模块计算智能体之间的态势值，根据实时状态做出决策。
	
	属性:
		attackers: 攻击方智能体字典
		drone: 无人机智能体字典
		defenders: 防御方智能体字典
		evaluator: 评估模块实例
		ratio_thres: 态势值比例阈值
	"""
	
	def __init__(self, attackers, drone, defenders):
		"""
		初始化任务分配器
		
		参数:
			attackers: 攻击方智能体字典 {ID: 属性}
			drone: 无人机智能体字典 {ID: 属性}
			defenders: 防御方智能体字典 {ID: 属性}
		"""
		super(TaskAssign, self).__init__()
		self.attackers = attackers  # 攻击方智能体
		self.drone = drone          # 无人机智能体
		self.defenders = defenders  # 防御方智能体

		self.evaluator = Evaluation_module()  # 评估模块实例

		# 参数配置
		self.ratio_thres = 1  # 态势值比例阈值，用于决策平衡

	# UGV attack(get defender target id)
	def assign_attack(self, attack_IDlist):
		"""
		为攻击方智能体分配防御目标
		
		策略: 为每个攻击者选择对其最有利的防御者作为目标
		通过计算攻击者与所有存活防御者之间的态势值，选择态势值最大的目标
		
		参数:
			attack_IDlist: 攻击方智能体ID列表
		
		返回:
			target_id: 分配的防御目标ID
		"""
		# 简单策略 -- 一对一对抗
		max_stlist = []  # 存储每个攻击者的最大态势值
		max_idlist = []  # 存储每个攻击者最大态势值对应的防御者索引
		def_idlist = []  # 存储存活的防御者ID列表
		
		# 收集所有存活的防御者ID
		for ID, attr in self.defenders.items():
			if 'dead' not in attr['state']:
				def_idlist.append(ID)
		
		# 为每个攻击者计算最优目标
		for att in attack_IDlist:
			# 计算攻击者与所有存活防御者的态势值
			inner_stance_list = [self.evaluator.UAV2UAV_id('offensive', self.attackers[att], defender) 
								for defender in self.defenders.values() if 'dead' not in defender['state']]
			# print(inner_stance_list)
			inner_max_stance = max(inner_stance_list)  # 获取最大态势值
			max_stlist.append(inner_max_stance)
			max_idlist.append(inner_stance_list.index(inner_max_stance))  # 记录最大态势值对应的索引

		# 在所有攻击者中选择态势值最大的那个攻击者-防御者对
		max_stance = max(max_stlist)
		target_id = def_idlist[max_idlist[max_stlist.index(max_stance)]]
		return target_id


	# # UAV hold(hold 1)
	# def assign_drone_initial(self, ):
	# 	# check for key points
	# 	all_defender_pos = []
	# 	min_dist = []
	# 	for attr in self.defenders.values():
	# 		all_defender_pos.append([attr['X'], attr['Y']])

	# 	if len(all_defender_pos)>0:
	# 		for key_point in key_points:
	# 			min_dist.append(min([np.linalg.norm(np.array(key_point)-np.array(enemy_pos)) for enemy_pos in all_defender_pos]))

	# 		if max(min_dist) > DRIVE_AWAY_DIST:
	# 			return ['running', min_dist.index(max(min_dist))]
	# 		else:
	# 			return ['running', 0]
	# 	else:
	# 		return ['running', 0]


	# UAV hold(running back and forth)
	def assign_drone_ini(self, ):
		"""
		为无人机分配初始目标点
		
		策略: 选择距离防御者最远的关键点，使无人机在相对安全的位置巡逻
		
		返回:
			['running', point_idx]: 运行状态和目标点索引
		"""
		# 检查关键点
		all_defender_pos = []  # 存储所有防御者位置
		min_dist = []  # 存储每个关键点到最近防御者的距离
		
		# 收集所有防御者的位置
		for attr in self.defenders.values():
			all_defender_pos.append([attr['X'], attr['Y']])

		if len(all_defender_pos) > 0:
			# 计算每个关键点到最近防御者的距离
			for key_point in key_points:
				min_dist.append(
					min([np.linalg.norm(np.array(key_point) - np.array(enemy_pos)) for enemy_pos in all_defender_pos]))
			# 选择距离防御者最远的关键点（最安全的位置）
			return ['running', min_dist.index(max(min_dist))]
		else:
			# 没有防御者时，选择第一个关键点
			return ['running', 0]
		
		# 以下是备用策略（已注释）
		# all_defender_pos = []
		# drone_dicvalue=[]
		# drone_pos=[]
		# min_dist = []
		# for attr in self.defenders.values():
		# 	all_defender_pos.append([attr['X'], attr['Y']])
		# for attr in self.drone.values():
		# 	drone_dicvalue.append(attr)
		# drone_pos.append([drone_dicvalue[2],drone_dicvalue[3]])
		# drone_pos.append([drone_dicvalue[2], drone_dicvalue[3]])
		# if len(all_defender_pos)>0:
		# 	for key_point in key_points:
		# 		drone2point=[np.linalg.norm(np.array(key_point) - np.array(pos)) for pos in drone_pos]
		# 		defender2point=[np.linalg.norm(np.array(key_point) - np.array(enemy_pos)) for enemy_pos in all_defender_pos]
		# 		min_dist.append(min([a/b for a,b in zip(drone2point,defender2point)]))
		# 	return ['running', min_dist.index(min(min_dist))]
		# else:
		# 	return ['running', 0]


	def judge_expeled(self, ):
		"""
		判断无人机当前位置是否需要被驱逐
		
		检查无人机当前所在关键点与最近防御者之间的距离，
		若距离小于驱离阈值(DRIVE_AWAY_DIST)，则认为需要被驱逐。
		
		返回:
			bool: True表示需要被驱逐，False表示安全
		"""
		all_defender_pos = []
		# drone_pos = [self.drone['X'], self.drone['Y']]
		key_point_idx = self.drone['state'][1]
		key_point_pos = key_points[key_point_idx]

		for attr in self.defenders.values():
			all_defender_pos.append([attr['X'], attr['Y']])

		min_dist = min([np.linalg.norm(np.array(key_point_pos) - np.array(def_pos)) for def_pos in all_defender_pos])

		if min_dist < DRIVE_AWAY_DIST:
			return True
		else:
			return False


	# # UGV defend(negetive defend)
	# def assign_defend(self, def_ID):
	# 	defend = self.defenders[def_ID]
	# 	defend_pos = [defend['X'], defend['Y']]

	# 	all_attacker_pos = []
	# 	all_attacker_ids = []
	# 	for ID, attr in self.attackers.items():
	# 		all_attacker_pos.append([attr['X'], attr['Y']])
	# 		all_attacker_ids.append(ID)

	# 	if len(all_attacker_pos) > 0:
	# 		dist_list = [np.linalg.norm(np.array(defend_pos)-np.array(attack_pos)) for attack_pos in all_attacker_pos]
	# 		min_dist = min(dist_list)
	# 		if min_dist < DEFEND_DIST:
	# 			return ['attack', all_attacker_ids[dist_list.index(min_dist)]]
	# 		else:
	# 			return None
	# 	else:
	# 		return None


	# UGV defend(active defend)
	# def defend(self, def_ID):

		# attack_ids = [ID for ID, attr in self.attackers.items() if 'dead' not in attr['state']]
		# defend_ids = [ID for ID, attr in self.defenders.items() if 'dead' not in attr['state']]
		#
		# alive_attack = len(attack_ids)
		# alive_defend = len(defend_ids)
		#
		# if alive_attack > 0 and alive_defend > 0 and def_ID in defend_ids:
		# 	if alive_attack == alive_defend:
		# 		idx = defend_ids.index(def_ID)
		# 		return ['attack', attack_ids[idx]]
		# 	elif alive_attack < alive_defend:
		# 		return ['attack', attack_ids[0]]
		# 	else:
		# 		return ['attack', attack_ids[0]]
		# else:
		# 	return ['idle']

		# def2att_ids = [defender['state'][1] for defender in self.defenders.values() if defender['state'][0] == 'attack']
		# avail_ids = [ID for ID in attack_ids if ID not in def2att_ids]
		#
		# if len(avail_ids)>0:
		# 	return ['attack', avail_ids[0]]
		# else:
		# 	return ['attack', def2att_ids[0]]

	# # UGV expel(nearest assign)
	# def assign_expel(self, def_ID):
	# 	drone_pos = [self.drone['X'], self.drone['Y']]
	# 	drone_min_dist = []
	# 	for key_point in key_points:
	# 		drone_min_dist.append(np.linalg.norm(np.array(key_point)-np.array(drone_pos)))

	# 	if min(drone_min_dist) < DRIVE_AWAY_DIST:
	# 		min_dist = 1000
	# 		min_id = list(self.defenders.keys())[0]
	# 		key_point_idx = drone_min_dist.index(min(drone_min_dist))
	# 		for ID, attr in self.defenders.items():
	# 			expel_dist = np.linalg.norm(np.array(key_points[key_point_idx])-np.array([attr['X'], attr['Y']]))
	# 			if expel_dist < min_dist:
	# 				min_dist = expel_dist
	# 				min_id = ID
	# 		if def_ID == min_id:
	# 			return ['expel', key_point_idx]
	# 		else:
	# 			return None
	# 	else:
	# 		return None

	# UGV expel(both)
	def expel(self, ):
		"""
		为防御方分配驱逐任务（双向版本）
		
		计算无人机到所有关键点的距离，选择距离最近的关键点作为驱逐目标点。
		防御方将前往该关键点驱离入侵的无人机。
		
		返回:
			list: ['expel', key_point_idx] - 驱逐模式和目标关键点索引
		"""
		drone_pos = [self.drone['X'], self.drone['Y']]
		drone_dist = []
		for key_point in key_points:
			drone_dist.append(np.linalg.norm(np.array(key_point)-np.array(drone_pos)))
		# if min(drone_dist) < DRIVE_AWAY_DIST:
		return ['expel', drone_dist.index(min(drone_dist))]
		# else:
		# 	return None

	# defender assign
	def assign_defend(self, def_ID):
		"""
		为防御方智能体分配任务（防御或驱逐）
		
		策略:
			1. 首先检查是否有存活攻击者进入防御距离(DEFEND_DIST)内
			2. 若有，分配最近的攻击者作为攻击目标
			3. 若无攻击者威胁，转为执行驱逐任务（驱离无人机）
		
		参数:
			def_ID: 防御方智能体ID
		
		返回:
			list: ['attack', attacker_ID] 或 ['expel', key_point_idx]
		"""
		alive_attackers = [attacker for attacker in self.attackers.values() if 'dead' not in attacker['state']]
		alive_attackers_ids = [ID for ID, attr in self.attackers.items() if 'dead' not in attr['state']]
		dist = [np.linalg.norm(np.array([att['X'], att['Y']]) - np.array([self.defenders[def_ID]['X'], self.defenders[def_ID]['Y']])) for att in alive_attackers]

		if len(dist) > 0 and min(dist) < DEFEND_DIST:
			idx = dist.index(min(dist))
			return ['attack', alive_attackers_ids[idx]]
		else:
			return self.expel()

		# alive_attacker_list = [att for att in self.attackers.values() if 'dead' not in att['state']]
		#
		# if len(alive_attacker_list) > 0:
		# 	UGV_stance = [self.evaluator.UAV2UAV_id('offensive', attacker, self.defenders[def_ID]) for attacker in alive_attacker_list]
		# 	# print(inner_stance_list)
		# 	max_UGV_stance = max(UGV_stance)
		#
		# 	drone_stance = [self.evaluator.Drone2Point_id(self.drone, keyPoint) for keyPoint in key_points]
		# 	max_drone_stance = max(drone_stance)
		#
		# 	print('UGV stance: ', max_UGV_stance)
		# 	print('drone stance: ', max_drone_stance)
		# 	print('ratio: ', max_UGV_stance/max_drone_stance)
		#
		# 	ratio = max_UGV_stance/max_drone_stance
		#
		# 	if ratio > self.ratio_thres:
		# 		assigned_state = self.defend(def_ID)
		# 	else:
		# 		assigned_state = self.expel()
		#
		# else:
		# 	assigned_state = self.expel()
		#
		# return assigned_state

	# judge retreat for attackers
	def is_retreat(self, att_ID, def_ID):
		"""
		判断攻击方是否需要撤退
		
		基于态势值判断：计算攻击者与目标防御者的态势值，
		若态势值超过撤退阈值(RETREAT_STANCE)，则判定需要撤退。
		
		参数:
			att_ID: 攻击方智能体ID
			def_ID: 防御方智能体ID（目标）
		
		返回:
			bool: True表示需要撤退，False表示可以继续攻击
			             任一方已死亡时返回False（无需撤退，直接处理死亡状态）
		"""
		if 'dead' in self.attackers[att_ID]['state'] or 'dead' in self.defenders[def_ID]['state']:
			return False
		else:
			# # dist version
			# attacker_pos = [self.attackers[att_ID]['X'], self.attackers[att_ID]['Y']]
			# dist_list = [np.linalg.norm(np.array(attacker_pos) - np.array([defender['X'], defender['Y']])) for defender \
			# 			 in self.defenders.values()]
			# if min(dist_list) < 800:
			# 	return True
			# else:
			# 	return False

			# stance_version
			stance = self.evaluator.UAV2UAV_id('offensive', self.attackers[att_ID], self.defenders[def_ID])
			if stance > RETREAT_STANCE:
				print('retreat stance: ', stance)
				return True
			else:
				return False


	def is_attack(self, att_ID):
		"""
		判断攻击方是否应该发起进攻
		
		基于态势值判断：计算攻击者与所有存活防御者的态势值，
		若最大态势值低于撤退阈值(RETREAT_STANCE)，则判定为安全可进攻状态。
		
		参数:
			att_ID: 攻击方智能体ID
		
		返回:
			bool: True表示可以进攻（态势有利），False表示不应进攻（态势不利或已死亡）
		"""
		if 'dead' in self.attackers[att_ID]['state']:
			return False
		else:
			# # dist version
			# attacker_pos = [self.attackers[att_ID]['X'], self.attackers[att_ID]['Y']]
			# dist_list = [np.linalg.norm(np.array(attacker_pos) - np.array([defender['X'], defender['Y']])) for defender \
			# 			 in self.defenders.values()]
			# if min(dist_list) > 1000:
			# 	return True
			# else:
			# 	return False

			# stance version
			stance_list = [self.evaluator.UAV2UAV_id('offensive', self.attackers[att_ID], self.defenders[def_ID]) for def_ID in \
						   self.defenders.keys() if 'dead' not in self.defenders[def_ID]['state']]
			if max(stance_list) < RETREAT_STANCE:
				print('attack stance: ', max(stance_list))
				return True
			else:
				print('retreat stance: ', max(stance_list))
				return False

# test
# if __name__ == '__main__':
#
# 	# assigner = TaskAssign()
# 	# attack_goals, defend_goals, avoid_goals, uav_point = align.assign_all(ally_agents_data, enemy_agents_data, key_points)