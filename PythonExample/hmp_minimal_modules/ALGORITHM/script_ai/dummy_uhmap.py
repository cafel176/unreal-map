# -*- coding: utf-8 -*-
"""
UHMP决策系统集成算法 (UHMAP Decision System Integration)
========================================================

该文件将decision.py和assignment.py中的决策模块集成到UHMP算法框架中，
实现了基于规则的红蓝对抗决策系统在真实环境中的运行。

核心功能:
1. DummyAlgorithmT1 - 进攻方（蓝队）决策器
   - 集成decision类的状态机逻辑
   - 将决策输出转换为环境可执行的动作编码
   - 管理攻击方UGV和无人机的协同
   
2. DummyAlgorithmT2 - 防守方（红队）决策器
   - 同样使用decision类进行防御决策
   - 实现驱离、攻击、待机等行为模式
   - 响应进攻方的战术变化

系统架构:
    ┌─────────────┐     ┌──────────────┐     ┌─────────────┐
    │  环境观察    │ ──→ │  决策系统    │ ──→ │  动作输出   │
    │ State_Recall│     │  decision.py │     │ encode_     │
    └─────────────┘     └──────────────┘     └─────────────┘

全局状态管理:
- attact_states: 攻击方UGV状态字典 {'211': [state], '221': [state]}
- drone_state: 无人机状态字典 {'231': [state]}
- defend_states: 防守方UGV状态字典 {'311': [state], '321': [state]}

状态类型:
- ['idle']: 空闲待命
- ['attack', ID]: 攻击目标ID
- ['retreat']: 撤退中
- ['dead']: 已阵亡

智能体ID说明:
- 蓝队(进攻方): 211, 221(UGV), 231(无人机)
- 红队(防守方): 311, 321(UGV)

使用方式:
    # 在配置文件中指定算法
    Algorithm = "script_ai.dummy_uhmap.DummyAlgorithmT1"  # 进攻方
    Algorithm = "script_ai.dummy_uhmap.DummyAlgorithmT2"  # 防守方
    
作者: UHMP 团队
创建时间: 2024年
"""

import numpy as np
from UTIL.tensor_ops import copy_clone
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from ALGORITHM.script_ai.decision import decision
from ALGORITHM.script_ai.assignment import *
from ALGORITHM.script_ai.global_params import *

# ======== 全局状态变量 ========
# 这些变量用于在不同线程间保持状态一致性
attact_states={'211':['idle'],'221':['idle']}      # 进攻方UGV初始状态
drone_state={'231':['idle']}                      # 无人机初始状态
defend_states={'311':['idle'],'321':['idle']}        # 防守方UGV初始状态


class DummyAlgConfig():
    """算法配置类"""
    reserve = ""


class DummyAlgorithmBase():
    """
    UHMP算法基类 - 提供标准化的接口和环境交互框架
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """初始化基础参数"""
        from config import GlobalConfig
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.ScenarioConfig = GlobalConfig.ScenarioConfig

    def forward(self, inp, state, mask=None):
        raise NotImplementedError

    def to(self, device):
        return self

    def interact_with_env(self, State_Recall):
        """基础交互方法，返回零动作"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_ACTIVE)

        assert len(State_Recall['Latest-Obs']) == n_active_thread, ('make sure we have the right batch of obs')

        actions = np.zeros(shape=(self.n_thread, self.n_agent))

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}


# ==================== 进攻方决策器 ====================
class DummyAlgorithmT1(DummyAlgorithmBase):
    """
    进攻方（蓝队）决策算法
    
    功能描述:
    1. 从环境观察数据中提取所有智能体的状态信息
    2. 构建decision类所需的输入数据格式
    3. 调用决策模块计算最优行动
    4. 将决策结果转换为动作编码输出
    5. 更新全局状态变量供下一帧使用
    
    决策流程:
    观察数据 → 数据预处理 → decision.act() → 动作编码 → 输出
    
    输出动作类型:
    - SpecificMoving: 移动到指定位置
    - SpecificAttacking: 攻击指定目标（当前未使用）
    - Idle/PatrolMoving: 待命或巡逻
    """
    
    def interact_with_env(self, State_Recall):
        """进攻方主决策函数"""
        try:
            res = self.interact_with_env_(State_Recall)
        except:
            # 异常时输出空动作
            actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))
            actions[:] = encode_action_as_digits("N/A", "N/A", x=None, y=None, z=None, UID=None, T=None, T_index=None)
            actions = np.swapaxes(actions, 0, 1)
            res = (actions, None)
        return res

    def interact_with_env_(self, State_Recall):
        """进攻方详细决策逻辑"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_PAUSE)

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        env0_step = State_Recall['Current-Obs-Step']

        obs = State_Recall['Latest-Team-Info']
        thread = 0  # 当前只使用第一个线程
        
        global attact_states
        global drone_state
        global defend_states
        
        # 环境重置时重新初始化所有状态
        if State_Recall['Env-Suffered-Reset']==[True]:
             attact_states = {'211': ['idle'], '221': ['idle']}
             drone_state = {'231': ['idle']}
             defend_states = {'311': ['idle'], '321': ['idle']}
        
        # ====== 构建防守方（红队）数据 ======
        red_agents_data = {
            '311': {
                'ammo':100, 'velocity':0, 
                'X': obs[0]['dataArr'][3]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][3]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][3]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][3]['agentHp'], 
                'state':defend_states['311']
            },
            '321': {
                'ammo':100, 'velocity':0, 
                'X': obs[0]['dataArr'][4]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][4]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][4]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][4]['agentHp'], 
                'state':defend_states['321']
            }
        }
        
        # ====== 构建进攻方（蓝队）数据 ======
        blue_agents_data = {
            '211': {
                'ammo':100, 'velocity':0, 
                'X': obs[0]['dataArr'][0]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][0]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][0]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][0]['agentHp'], 
                'state':attact_states['211']
            },
            '221': {
                'ammo':100, 'velocity':0, 
                'X': obs[0]['dataArr'][1]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][1]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][1]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][1]['agentHp'], 
                'state':attact_states['221']
            }
        }
        
        # 无人机数据
        drone_data={
            'ammo':100, 'velocity':0, 
            'X': obs[0]['dataArr'][2]['agentLocation']['x'],
            'Y': obs[0]['dataArr'][2]['agentLocation']['y'],
            'Z': obs[0]['dataArr'][2]['agentLocation']['z'],
            'Yaw': 0,
            'blood': obs[0]['dataArr'][2]['agentHp'], 
            'state':drone_state['231']
        }

        # 存活状态检查
        blue_alive = [obs[0]['dataArr'][0]['agentAlive'], obs[0]['dataArr'][1]['agentAlive']]
        red_alive = [obs[0]['dataArr'][3]['agentAlive'], obs[0]['dataArr'][4]['agentAlive']]
        
        # ====== 调用决策模块 ======
        DecisionMake = decision(blue_agents_data, drone_data, red_agents_data)
        attackers = DecisionMake.attackers
        defenders = DecisionMake.defenders
        drone = DecisionMake.drone
        
        # 分别获取攻击方和防守方的动作决策
        attack_actions = DecisionMake.act(type='attackers')
        defend_actions = DecisionMake.act(type='defenders')

        # 提取并更新状态
        att_states = [{k: v['state']} for k,v in attackers.items()]
        def_states = [{k: v['state']} for k,v in defenders.items()]

        # 更新全局状态变量（保持跨帧一致性）
        attact_states['211'] = att_states[0]['211']
        attact_states['221'] = att_states[1]['221']
        defend_states['311'] = def_states[0]['311']
        defend_states['321'] = def_states[1]['321']
        drone_state['231'] = drone['state']

        # ====== 将决策结果转为动作编码 ======
        
        # 小车211的动作生成
        if attact_states['211'][0] == 'attack':
            if attact_states['211'][1] == '311':
                actions[thread, 0] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=attack_actions['211'][0], 
                    y=attack_actions['221'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
            else:
                actions[thread, 0] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=attack_actions['211'][0], 
                    y=attack_actions['211'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
        else:
            actions[thread, 0] = encode_action_as_digits(
                "SpecificMoving", "N/A", 
                x=attack_actions['211'][0], 
                y=attack_actions['211'][1],
                z=500,
                UID=None, T=None, T_index=None
            )

        # 小车221的动作生成
        if attact_states['221'][0] == 'attack':
            if attact_states['221'][1] == '311':
                actions[thread, 1] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=attack_actions['221'][0], 
                    y=attack_actions['221'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
            else:
                actions[thread, 1] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=attack_actions['221'][0], 
                    y=attack_actions['221'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
        else:
            actions[thread, 1] = encode_action_as_digits(
                "SpecificMoving", "N/A", 
                x=attack_actions['221'][0], 
                y=attack_actions['221'][1],
                z=500,
                UID=None, T=None, T_index=None
            )
            
        # 无人机231的动作生成 - 直接移动到决策位置
        actions[thread, 2] = encode_action_as_digits(
            "SpecificMoving", "N/A",
            x=attack_actions['drone'][0],
            y=attack_actions['drone'][1],
            z=500,
            UID=None, T=None, T_index=None
        )

        # 设置暂停线程并转置维度
        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}


# ==================== 防守方决策器 ====================
class DummyAlgorithmT2(DummyAlgorithmBase):
    """
    防守方（红队）决策算法
    
    与DummyAlgorithmT1类似，但是从防守方视角执行决策。
    使用相同的decision模块但传入的队伍标识不同。
    
    区别点:
    - 输入数据中红蓝双方互换角色
    - 动作选择偏向防守和驱离
    - 目标优先级考虑关键点保护
    """
    
    def interact_with_env(self, State_Recall):
        """防守方主决策函数"""
        try:
            res = self.interact_with_env_(State_Recall)
        except:
            actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))
            actions[:] = encode_action_as_digits("N/A", "N/A", x=None, y=None, z=None, UID=None, T=None, T_index=None)
            actions = np.swapaxes(actions, 0, 1)
            res = (actions, None)
        return res

    def interact_with_env_(self, State_Recall):
        """防守方详细决策逻辑"""
        assert State_Recall['Latest-Obs'] is not None, ('make sure obs is ok')

        ENV_PAUSE = State_Recall['ENV-PAUSE']
        ENV_ACTIVE = ~ENV_PAUSE

        assert self.n_thread == len(ENV_ACTIVE), ('the number of thread is wrong?')

        n_active_thread = sum(ENV_PAUSE)

        actions = np.zeros(shape=(self.n_thread, self.n_agent, 8))

        env0_step = State_Recall['Current-Obs-Step']

        obs = State_Recall['Latest-Team-Info']
        thread = 0

        # 构建数据（注意：这里红队是"自己"，蓝队是"敌人"）
        red_agents_data = {  # 防守方自己的数据
            '311': {
                'ammo': 100, 'velocity': 0, 
                'X': obs[0]['dataArr'][3]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][3]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][3]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][3]['agentHp'], 
                'state': defend_states['311']
            },
            '321': {
                'ammo': 100, 'velocity': 0, 
                'X': obs[0]['dataArr'][4]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][4]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][4]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][4]['agentHp'], 
                'state': defend_states['321']
            }
        }
        
        blue_agents_data = {  # 进攻方敌人的数据
            '211': {
                'ammo': 100, 'velocity': 0, 
                'X': obs[0]['dataArr'][0]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][0]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][0]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][0]['agentHp'], 
                'state': attact_states['211']
            },
            '221': {
                'ammo': 100, 'velocity': 0, 
                'X': obs[0]['dataArr'][1]['agentLocation']['x'],
                'Y': obs[0]['dataArr'][1]['agentLocation']['y'],
                'Z': obs[0]['dataArr'][1]['agentLocation']['z'],
                'Yaw': 0,
                'blood': obs[0]['dataArr'][1]['agentHp'], 
                'state': attact_states['221']
            }
        }
        drone_data = {  # 敌方无人机
            'ammo': 100, 'velocity': 0,
            'X': obs[0]['dataArr'][2]['agentLocation']['x'],
            'Y': obs[0]['dataArr'][2]['agentLocation']['y'],
            'Z': obs[0]['dataArr'][2]['agentLocation']['z'],
            'Yaw': 0,
            'blood': obs[0]['dataArr'][2]['agentHp'], 
            'state': drone_state['231']
        }

        blue_alive = [obs[0]['dataArr'][0]['agentAlive'], obs[0]['dataArr'][1]['agentAlive']]
        red_alive = [obs[0]['dataArr'][3]['agentAlive'], obs[0]['dataArr'][4]['agentAlive']]
        
        # 创建决策实例（注意参数顺序：自己, 无人机, 敌人）
        DecisionMake = decision(blue_agents_data, drone_data, red_agents_data)
        attackers = DecisionMake.attackers
        defenders = DecisionMake.defenders
        drone = DecisionMake.drone
        
        attack_actions = DecisionMake.act(type='attackers')
        defend_actions = DecisionMake.act(type='defenders')

        att_states = [{k: v['state']} for k,v in attackers.items()]
        def_states = [{k: v['state']} for k,v in defenders.items()]
        
        # 更新全局状态
        attact_states['211'] = att_states[0]['211']
        attact_states['221'] = att_states[1]['221']
        defend_states['311'] = def_states[0]['311']
        defend_states['321'] = def_states[1]['321']
        drone_state['231'] = drone['state']

        # 防守方小车311的动作
        if defend_states['311'][0] == 'attack':
            if defend_states['311'][1] == '211':
                actions[thread, 0] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=defend_actions['311'][0], 
                    y=defend_actions['311'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
            else:
                actions[thread, 0] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=defend_actions['311'][0], 
                    y=defend_actions['311'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
        else:
            actions[thread, 0] = encode_action_as_digits(
                "SpecificMoving", "N/A", 
                x=defend_actions['311'][0], 
                y=defend_actions['311'][1],
                z=500,
                UID=None, T=None, T_index=None
            )

        # 防守方小车321的动作
        if defend_states['321'][0] == 'attack':
            if defend_states['321'][1] == '211':
                actions[thread, 1] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=defend_actions['321'][0], 
                    y=defend_actions['321'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
            else:
                actions[thread, 1] = encode_action_as_digits(
                    "SpecificMoving", "N/A", 
                    x=defend_actions['321'][0], 
                    y=defend_actions['321'][1],
                    z=500,
                    UID=None, T=None, T_index=None
                )
        else:
            actions[thread, 1] = encode_action_as_digits(
                "SpecificMoving", "N/A", 
                x=defend_actions['321'][0], 
                y=defend_actions['321'][1],
                z=500,
                UID=None, T=None, T_index=None
            )

        actions[ENV_PAUSE] = np.nan
        actions = np.swapaxes(actions, 0, 1)
        return actions, {}
