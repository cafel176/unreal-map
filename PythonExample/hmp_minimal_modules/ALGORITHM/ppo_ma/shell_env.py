"""
    shell_env.py — 环境壳层（Shell Environment Wrapper）
    
    ══════════════════════════════════════════════════════════════════════
    核心概念
    ══════════════════════════════════════════════════════════════════════
    
    ShellEnvWrapper 是 RL 算法与 HMP 框架环境之间的"中间层"或"壳"。
    
    它的名字 "Shell" 来自操作系统中的 shell 概念——
        用户不直接与内核(kernel)交互，而是通过 shell 发送命令。
    
    类似地:
        PPO 算法 (ReinforceAlgorithmFoundation)
            不直接处理原始的环境数据，
            而是通过 ShellEnvWrapper 这个壳来间接交互。
    
    ══════════════════════════════════════════════════════════════════════
    为什么需要这个"壳"？
    ══════════════════════════════════════════════════════════════════════
    
    原始环境数据 vs 算法需要的数据之间存在"语义鸿沟":
    
    ┌──────────────┬─────────────────────┬───────────────────────────┐
    │   环境提供     │  ShellEnv 负责转换    │   算法需要               │
    ├──────────────┼─────────────────────┼───────────────────────────┤
    │ UE4 动作元组  │  ActionConverter     │ 离散动作索引 (0~N)       │
    │ (main, sub,   │  .convert_act_arr()  │                          │
    │  x,y,z,uid)  │                     │                          │
    ├──────────────┼─────────────────────┼───────────────────────────┤
    │ 完整 obs     │  obs 预处理          │ 清洁的 obs (dead→NaN)    │
    │ (含 padding) │  my_view + NaN 处理  │                          │
    ├──────────────┼─────────────────────┼───────────────────────────┤
    │ 无 avail_act │  ActionConverter     │ avail_act 掩码           │
    │             │  .get_tp_avail_act() │ (屏蔽不可行动作)          │
    ├──────────────┼─────────────────────┼───────────────────────────┤
    │ 单帧 obs     │  [历史滚动]          │ 多帧拼接的 obs (RNN需要)  │
    │             │  roll_hisory()       │                          │
    └──────────────┴─────────────────────┴───────────────────────────┘
    
    ══════════════════════════════════════════════════════════════════════
    数据流
    ══════════════════════════════════════════════════════════════════════
    
    MMPlatform._split_intel() 拆分出的单队情报
        │
        ▼
    ShellEnvWrapper.interact_with_env(StateRecall)  ★ 入口
        │
        ├── 首次调用: 
        │   ├── 从 TeamInfo 提取 agent_type 列表
        │   ├── 创建 ActionConverter（根据子任务类型选择）
        │   └── 预计算 avail_act 掩码
        │
        ├── 观测预处理:
        │   ├── my_view(obs) → 重塑为 (n_thread, n_agent, core_dim)
        │   ├── 全零行 → NaN（标记 dead agent）
        │   └── 设置 entity_distinct 配置
        │
        ├── 训练触发判断: if not Test-Flag → self.rl_functional.train()
        │
        ├── Episode Resonance 标志生成:
        │   └── if 全部线程刚 reset → 采样 eprsn 标志存入 StateRecall
        │
        ├── 构建内部状态字典 I_StateRecall:
        │   ├── 只包含活跃线程的数据
        │   ├── 加入 avail_act, Test-Flag, _EpRsn_
        │   └── 如果环境提供了 avail_act，使用环境的版本覆盖默认的
        │
        ├── ★ 调用真正的 RL 决策:
        │   └── self.rl_functional.interact_with_env_genuine(I_StateRecall)
        │       → action_making() → (action_active, internal_recall)
        │
        ├── 动作后处理:
        │   ├── act[R] = action_active（只更新活跃线程的动作）
        │   ├── 动作合法性检查（debug 用）
        │   ├── 动作空间转换：离散 index → UE4 元组格式
        │   └── 维度转置：(n_thread, n_agent) → (n_agent, n_thread)
        │
        └── 注册 hook 回调（非测试模式）
        
    返回: (actions_list, StateRecall)
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class ShellEnvConfig              → 壳层配置
    class ActionConvertPredatorPrey   → 动作转换器: 捕食者-猎物场景（8方向移动）
    class ActionConvertLegacy          → 动作转换器: UHMAP 大规模场景（Idle+移动+攻击）
    count_list_type()                 → 辅助: 统计列表中不同类型的数量
    
    class ShellEnvWrapper             → ★ 主类: 环境外壳包装器
"""

import numpy as np
from config import GlobalConfig
from UTIL.colorful import *
from UTIL.tensor_ops import my_view, __hash__, repeat_at, gather_righthand
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from MISSION.uhmap.actionset_v3 import strActionToDigits, ActDigitLen
from .foundation import AlgorithmConfig
# from .cython_func import roll_history  # 历史滚动功能（RNN 场景下启用）


class ShellEnvConfig:
    """ShellEnv 的配置开关"""
    add_avail_act = False  # 是否在壳层添加默认可用动作掩码


class ActionConvertPredatorPrey():
    """
    捕食者-猎人场景的动作转换器。
    
    将整数动作索引转换为 UE4 可识别的动作元组。
    
    动作空间: 8 个方向的移动
    ┌─────┬───────────────────────────────┐
    │ ID  │ 动作描述                       │
    ├─────┼───────────────────────────────┤
    │  0  │ MoveToDirection(+X, 0, 0)     │ 右
    │  1  │ MoveToDirection(+X,+Y, 0)     │ 右上
    │  2  │ MoveToDirection(0, +Y, 0)     │ 上
    │  3  │ MoveToDirection(-X,+Y, 0)     │ 左上
    │  4  │ MoveToDirection(-X, 0, 0)     │ 左
    │  5  │ MoveToDirection(-X,-Y, 0)     │ 左下
    │  6  │ MoveToDirection(0, -Y, 0)     │ 下
    │  7  │ MoveToDirection(+X,-Y, 0)     │ 右下
    └─────┴───────────────────────────────┘
    """

    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME):
        """
        参数:
            SELF_TEAM_ASSUME  → 己方队伍索引 (0 或 1)
            OPP_TEAM_ASSUME   → 对方队伍索引
            OPP_NUM_ASSUME    → 对方智能体数量
        """
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # 8 方向移动动作字典
        self.dictionary_args = [
            'ActionSet4::MoveToDirection;X=1.0 Y=0.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=1.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=0.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=0.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=-1.0 Y=-1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=0.0 Y=-1.0 Z=0.0',
            'ActionSet4::MoveToDirection;X=1.0 Y=-1.0 Z=0.0',
        ] 

    def convert_act_arr(self, type, a):
        """将离散动作索引 a 转换为 UE4 数字化动作向量"""
        return strActionToDigits(self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        """
        获取该 agent 类型对应的可用动作掩码。
        
        PredatorPrey 场景所有动作都可用，返回全 1 向量。
        """
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        return ret

    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        """校验参数匹配性"""
        pass


class ActionConvertLegacy():
    """
    UHMAP 大规模战斗场景的动作转换器。
    
    动作空间结构:
    ┌────┬──────────────────┬───────────────────────────────┐
    │ ID │ main_cmd         │ sub_cmd / 说明               │
    ├────┼──────────────────┼───────────────────────────────┤
    │  0 │ N/A              │ 无效/空动作                   │
    │  1 │ Idle             │ DynamicGuard (动态警戒)       │
    │  2 │ Idle             │ StaticAlert (静止警报)        │
    │  3 │ Idle             │ AsFarAsPossible (远离敌人)     │
    │  4 │ Idle             │ StayWhenTargetInRange        │
    │  5 │ SpecificMoving   │ Dir+X (向+X移动)               │
    │  6 │ SpecificMoving   │ Dir+Y                         │
    │  7 │ SpecificMoving   │ Dir-X                         │
    │  8 │ SpecificMoving   │ Dir-Y                         │
    │ 9+ │ SpecificAttacking│ 攻击对方第 (ID-9) 号智能体     │
    └────┴──────────────────┴───────────────────────────────┘
    
    注意: 攻击动作的数量动态取决于敌方智能体数量！
    总动作数 = 9(基础) + OPP_NUM_ASSUME(攻击目标)
    """

    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME):
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        
        # 基础动作: N/A + 4种Idle + 4个移动方向 = 9个
        self.dictionary_args = [
            ('N/A',         'N/A',              None, None, None, None, None, None),   # 0
            ('Idle',        'DynamicGuard',     None, None, None, None, None, None),   # 1
            ('Idle',        'StaticAlert',      None, None, None, None, None, None),   # 2
            ('Idle',        'AsFarAsPossible',  None, None, None, None, None, None),   # 3
            ('Idle',        'StayWhenTargetInRange', None, None, None, None, None, None),   # 4
            ('SpecificMoving','Dir+X',         None, None, None, None, None, None),   # 5
            ('SpecificMoving','Dir+Y',         None, None, None, None, None, None),   # 6
            ('SpecificMoving','Dir-X',         None, None, None, None, None, None),   # 7
            ('SpecificMoving','Dir-Y',         None, None, None, None, None, None),   # 8
        ] 
        
        # 追加攻击动作: 每个敌方智能体对应一个 SpecificAttacking 动作
        for i in range(self.OPP_NUM_ASSUME):
            self.dictionary_args.append( 
                ('SpecificAttacking',   'N/A',  
                 None, None, None, None, 
                 OPP_TEAM_ASSUME,        # 目标队伍
                 i)                      # 目标 UID（在对方队伍内的索引）
            )
    

    def convert_act_arr(self, type, a):
        """
        将离散动作索引转换为 UE4 动作的数字化表示。
        
        特殊处理 — RLA_UAV_Support 兵种的限制:
            - SpecificAttacking 动作被替换为 N/A（无人机不能直接攻击）
            - Idle 动作被强制为 StaticAlert（无人机只能保持警戒）
        """
        args = self.dictionary_args[a]
        if type == 'RLA_UAV_Support':
            # 无人机兵种的特殊规则
            if args[0] == 'SpecificAttacking':
                # 替换攻击动作为空动作
                return encode_action_as_digits('N/A', 'N/A', None, None, None, None, None, None)
            if args[0] == 'Idle':
                # 强制使用 StaticAlert
                return encode_action_as_digits('Idle', 'StaticAlert', None, None, None, None, None, None)
            return encode_action_as_digits(*args)
        else:
            # 其他兵种正常转换
            return encode_action_as_digits(*self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        """
        获取可用动作掩码。
        
        默认所有动作都可用（ENABLE），但可以针对特定兵种禁用某些动作。
        
        当前实现:
            - PatrolMoving 动作全局禁用（当前场景不支持巡逻）
            - RLA_UAV_Support: 禁用 Idle、SpecificAttacking；仅允许 StaticAlert
        """
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        
        for i in range(n_act):
            args = self.dictionary_args[i]
            
            # 全局禁用的动作类型
            if args[0] == 'PatrolMoving':       
                ret[i] = DISABLE
            
            # 无人机特殊限制
            if type == 'RLA_UAV_Support':
                if args[0] == 'PatrolMoving':       ret[i] = DISABLE
                if args[0] == 'SpecificAttacking':  ret[i] = DISABLE
                if args[0] == 'Idle':               ret[i] = DISABLE
                if args[1] == 'StaticAlert':        ret[i] = ENABLE
        return ret
    
    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        """校验参数一致性"""
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME


def count_list_type(x):
    """统计列表中不同元素的数量（用于检测 agent 类型多样性）"""
    type_cnt = {}
    for xx in x:
        if xx not in type_cnt: type_cnt[xx] = 0
        type_cnt[xx] += 1
    return len(type_cnt)


class ShellEnvWrapper(object):
    """
    ★ 环境壳层包装器 —— RL 算法与原始环境之间的适配层
    
    主要职责:
        1. 动作空间映射: 整数索引 ↔ UE4 动作元组
        2. 观测预处理: 死亡 agent 标记、维度重塑
        3. 可用动作掩码管理: 基于兵种和场景限制
        4. 训练触发协调: 在决策前检查是否需要训练
        5. Episode Resonance 标志管理: 在 episode 开始时采样共振标志
        6. Hook 回调转发: 将算法注册的 hook 传回给框架
    """

    def __init__(self, n_agent, n_thread, space, mcv, rl_functional, alg_config, ScenarioConfig, team):
        """
        参数:
            n_agent       → 该队伍的智能体数量
            n_thread      → 并行环境线程数
            space         → 环境空间信息
            mcv           → 日志桥接器
            rl_functional → ReinforceAlgorithmFoundation 实例（真正的 RL 算法）
            alg_config    → AlgorithmConfig
            ScenarioConfig → ScenarioConfig（包含子任务名等信息）
            team          → 队伍索引
        """
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.team = team
        self.space = space
        self.mcv = mcv
        self.rl_functional = rl_functional
        
        # 确定观测核心维度
        if GlobalConfig.ScenarioConfig.EntityOriented:
            self.core_dim = GlobalConfig.ScenarioConfig.obs_vec_length
        else:
            self.core_dim = space['obs_space']['obs_shape']
        self.n_entity_placeholder = alg_config.n_entity_placeholder

        # 是否由环境提供可用动作掩码
        self.AvailActProvided = False
        if hasattr(ScenarioConfig, 'AvailActProvided'):
            self.AvailActProvided = ScenarioConfig.AvailActProvided 

        # 根据子任务选择动作转换器
        if GlobalConfig.ScenarioConfig.SubTaskSelection in ['UhmapLargeScale', 'UhmapHuge', 'UhmapBreakingBad']:
            ActionToDiscreteConverter = ActionConvertLegacy      # 大规模战斗场景
        else:
            ActionToDiscreteConverter = ActionConvertPredatorPrey  # 其他场景

        self.action_converter = ActionToDiscreteConverter(
                SELF_TEAM_ASSUME=team, 
                OPP_TEAM_ASSUME=(1-team), 
                OPP_NUM_ASSUME=GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM[1-team]
        )
        
        # 校验参数
        self.patience = 2000  # 动作合法性检查的容忍次数

    def interact_with_env(self, StateRecall):
        """
        ★ 主入口方法 — 被 ReinforceAlgorithmFoundation.interact_with_env() 直接调用
        
        这是每帧执行的核心流程，完成从"原始环境数据"到"最终动作输出"的全链路。
        
        详见文件头部的完整数据流图。
        """
        # ====== 首次调用时的初始化工作 ======
        if not hasattr(self, 'agent_type'):
            # 从 TeamInfo 中提取本队每个 agent 的类型（如 'RLA_CAR_Laser'）
            self.agent_uid = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]
            self.agent_type = [agent_meta['type'] 
                               for agent_meta in StateRecall['Latest-Team-Info'][0]['dataArr']
                               if agent_meta['uId'] in self.agent_uid]
            
            # 如果启用了壳层级别的 avail_act，预计算并缓存
            if ShellEnvConfig.add_avail_act:
                self.avail_act = np.stack(tuple(
                    self.action_converter.get_tp_avail_act(tp) for tp in self.agent_type
                ))
                self.avail_act = repeat_at(self.avail_act, insert_dim=0, n_times=self.n_thread)

        # 初始化动作数组（-1 表示未赋值）
        act = np.zeros(shape=(self.n_thread, self.n_agent), dtype=np.int32) - 1 
        
        # ====== 观测预处理 ======
        # 从全局情报中提取观测并重塑为 (n_thread, n_entity, core_dim)
        obs = StateRecall['Latest-Obs']
        obs = my_view(obs, [0, 0, -1, self.core_dim])
        # 全零行 → NaN（全零说明该 entity 不存在或已死亡）
        obs[(obs==0).all(-1)] = np.nan

        n_entity_raw = obs.shape[-2]
        # 设置实体分组信息（自身/队友/敌人/其他对象的范围）
        AlgorithmConfig.entity_distinct = [
            list(range(1)),                                    # 第0组: 自身（通常占1个位置）
            list(range(1,n_entity_raw)),                       # 第1组: 所有可见实体
            list(range(n_entity_raw,2*n_entity_raw))           # 第2组: 扩展区域（padding）
        ]

        # ====== 线程状态分析 ======
        P  = StateRecall['ENV-PAUSE']     # 暂停线程掩码
        R  = ~P                            # 活跃线程掩码
        RST = StateRecall['Env-Suffered-Reset']  # 刚完成 reset 的线程

        # ====== 训练触发（非测试模式）=====
        if not StateRecall['Test-Flag']: 
            self.rl_functional.train()

        # ====== Episode Resonance 标志生成 ======
        # 当所有线程同时 reset 时（新 episode 开始），为每个线程随机采样共振标志
        if RST.all(): 
            eprsn_yita = self.rl_functional.stage_planner.yita \
                if AlgorithmConfig.policy_resonance else 0
            EpRsn = np.random.rand(self.n_thread) < eprsn_yita
            StateRecall['_EpRsn_'] = EpRsn

        # ====== 构造内部状态字典（只含活跃线程）======
        obs_feed = obs[R]
        I_StateRecall = {
            'obs': obs_feed,                              # 预处理后的观测
            'avail_act': self.avail_act[R],               # 可用动作掩码
            'Test-Flag': StateRecall['Test-Flag'],        # 测试标志
            '_EpRsn_': StateRecall['_EpRsn_'][R],         # 共振标志
            'threads_active_flag': R,                      # 活跃线程标志
            'Latest-Team-Info': StateRecall['Latest-Team-Info'][R],  # 团队信息
        }
        
        # 如果环境本身提供了更精确的 avail_act，使用环境的版本
        if self.AvailActProvided:
            avail_act = np.array([
                info['avail-act'] 
                for info in np.array(StateRecall['Latest-Team-Info'][R], dtype=object)
            ])
            I_StateRecall.update({'avail_act': avail_act})

        # ====== ★ 调用真正的 RL 算法做决策 ======
        act_active, internal_recall = self.rl_functional.interact_with_env_genuine(I_StateRecall)

        # ====== 动作后处理 ======
        act[R] = act_active   # 只填充活跃线程的动作（保持暂停线程的 -1）

        # Debug: 动作合法性检查（验证输出动作都在 avail_act 允许范围内）
        if ShellEnvConfig.add_avail_act and self.patience>0:
            self.patience -= 1
            assert (gather_righthand(
                self.avail_act, 
                repeat_at(act, -1, 1), 
                check=False
            )[R]==1).all()
            
        # ====== 动作空间转换: 整数索引 → UE4 格式 ======
        # 对每个线程的每个 agent，查表转换动作
        act_converted = np.array([[ 
            self.action_converter.convert_act_arr(self.agent_type[agentid], act) 
            for agentid, act in enumerate(th) 
        ] for th in act])
        
        # 维度转置: (n_thread, n_agent) → (n_agent, n_thread)（符合框架期望格式）
        actions_list = np.swapaxes(act_converted, 0, 1)

        # ====== Hook 回调转发 ======
        # 将算法内部注册的 hook 回调传回给框架（让 process_framedata 在 reward 到达时被调用）
        if not StateRecall['Test-Flag']:
            StateRecall['_hook_'] = internal_recall['_hook_']
            assert StateRecall['_hook_'] is not None
            
        return actions_list, StateRecall 
