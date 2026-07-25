"""
外壳环境包装器（ShellEnvWrapper）
====================================
核心作用：在 真实环境 ↔ RL 算法 之间插入一层"预处理/后处理"层。

职责：
  ① 观测预处理：reshape、NaN 死亡掩码、历史帧拼接、动作可用性掩码
  ② 动作后处理：将 RL 算法输出的离散动作 ID 转换为 UE4 可理解的 ASCII 字符串
  ③ 异构智能体适配：按智能体类型（UAV / CAR / Drone...）映射不同的动作集
  ④ 策略选择：为异构智能体选择对应的策略原型网络

数据流：
  真实环境 obs → ShellEnvWrapper.preprocess() → RL 算法
  RL 算法 action → ShellEnvWrapper.postprocess() → UE4 ASCII 动作字符串

关键设计：
  - cold_start_warmup：首次调用时初始化 agent_type 等静态信息
  - ActionConvertLegacy：维护动作词典 + 动作类型映射 + 可用性掩码生成
  - 通过 _hete_pick_ / _hete_type_ / _gp_pick_ 支持异构多原型策略选择
"""
import numpy as np
from config import GlobalConfig
from UTIL.colorful import *
from UTIL.tensor_ops import my_view, __hash__, repeat_at, gather_righthand
from MISSION.uhmap.actset_lookup import encode_action_as_digits
from .foundation import AlgorithmConfig
from .cython_func import roll_hisory
from .hete_assignment import select_nets_for_shellenv


class ShellEnvConfig:
    """ShellEnv 级配置参数（硬编码）"""
    add_avail_act = False   # 是否启用动作可用性掩码校验（Debug 用）


class ActionConvertLegacy():
    """
    动作转换器（遗留版本）。
    
    将 RL 算法输出的离散动作 ID 映射为 UE4 能理解的 ASCII 动作字符串。
    动作字典包含 10 个基础动作 + N 个攻击目标（按敌方智能体数量动态扩展）。

    支持的智能体类型适配：
        - RLA_UAV_Support（支援无人机）：禁用攻击动作，仅允许 Idle+StaticAlert（悬停警戒）
        - 其他类型：全部动作可用

    Args:
        SELF_TEAM_ASSUME: 本队编号（0 或 1）
        OPP_TEAM_ASSUME: 对方队伍编号（1 - SELF_TEAM_ASSUME）
        OPP_NUM_ASSUME: 敌方可攻击目标数

    动作字典结构（dictionary_args）：
        索引 0-9: 基础动作（Idle/Dir+X/Dir+Y/Dir-X/Dir-Y 等）
        索引 10+: 攻击动作（SpecificAttacking → 攻击目标 i）
    """
    def __init__(self, SELF_TEAM_ASSUME, OPP_TEAM_ASSUME, OPP_NUM_ASSUME) -> None:
        self.SELF_TEAM_ASSUME = SELF_TEAM_ASSUME
        self.OPP_TEAM_ASSUME = OPP_TEAM_ASSUME
        self.OPP_NUM_ASSUME = OPP_NUM_ASSUME
        # 动作字典：(main_cmd, sub_cmd, x, y, z, UID, T, T_index)
        self.dictionary_args = [
            ('N/A',         'N/A',              None, None, None, None, None, None),   # 0: 空操作
            ('Idle',        'DynamicGuard',     None, None, None, None, None, None),   # 1: 动态巡逻
            ('Idle',        'StaticAlert',      None, None, None, None, None, None),   # 2: 静态警戒
            ('Idle',        'AsFarAsPossible',              None, None, None, None, None, None),   # 4: 保持距离
            ('Idle',        'StayWhenTargetInRange',        None, None, None, None, None, None),   # 5: 目标进入范围后停留
            ('SpecificMoving',      'Dir+X',    None, None, None, None, None, None),   # 7: 向 +X 移动
            ('SpecificMoving',      'Dir+Y',    None, None, None, None, None, None),   # 8: 向 +Y 移动
            ('SpecificMoving',      'Dir-X',    None, None, None, None, None, None),   # 9: 向 -X 移动
            ('SpecificMoving',      'Dir-Y',    None, None, None, None, None, None),   # 10: 向 -Y 移动
        ] 
        # 动态扩展：为每个敌方智能体添加攻击目标
        for i in range(self.OPP_NUM_ASSUME):
            self.dictionary_args.append( ('SpecificAttacking', 'N/A', None, None, None, None, OPP_TEAM_ASSUME, i) )
    
    def convert_act_arr(self, type, a):
        """
        将离散动作 ID 转换为 UE4 ASCII 动作。

        Args:
            type: 智能体类型字符串（如 'RLA_UAV_Support'）
            a: 离散动作 ID（整数）

        Returns:
            encode_action_as_digits: 8维数字向量，由 UE4 端解析为具体行为
        """
        if type == 'RLA_UAV_Support':
            # UAV 支援型特殊处理：不能攻击，只能保持 StaticAlert 警戒
            args = self.dictionary_args[a]
            if args[0] == 'SpecificAttacking':
                # 覆盖攻击动作为 N/A
                return encode_action_as_digits('N/A', 'N/A', None, None, None, None, None, None)
            if args[0] == 'Idle':
                # 所有 Idle 动作统一为 StaticAlert
                return encode_action_as_digits('Idle', 'StaticAlert', None, None, None, None, None, None)
            return encode_action_as_digits(*args)
        else:
            # 常规类型：直接查表转换
            return encode_action_as_digits(*self.dictionary_args[a])

    def get_tp_avail_act(self, type):
        """
        生成指定类型的动作可用性掩码。

        某些动作对特定类型不可用（如 UAV 不能攻击），在掩码中置 0。
        用于 RL 算法的动作选择阶段过滤无效动作。

        Args:
            type: 智能体类型字符串

        Returns:
            ret: 形状 (n_act,) 的 0/1 数组，1=可用，0=不可用
        """
        DISABLE = 0
        ENABLE = 1
        n_act = len(self.dictionary_args)
        ret = np.zeros(n_act) + ENABLE
        for i in range(n_act):
            args = self.dictionary_args[i]
            # 所有类型禁止 PatrolMoving（巡逻移动）
            if args[0] == 'PatrolMoving':       ret[i] = DISABLE
            
            if type == 'RLA_UAV_Support':
                # UAV 支援型：禁用攻击、巡逻和大部分 Idle，仅保留 StaticAlert
                if args[0] == 'PatrolMoving':       ret[i] = DISABLE
                if args[0] == 'SpecificAttacking':  ret[i] = DISABLE
                if args[0] == 'Idle':               ret[i] = DISABLE
                if args[1] == 'StaticAlert':        ret[i] = ENABLE
        return ret
    
    def confirm_parameters_are_correct(self, team, agent_num, opp_agent_num):
        """验证参数匹配：队伍编号、双方智能体数量"""
        assert team == self.SELF_TEAM_ASSUME
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert self.SELF_TEAM_ASSUME + self.OPP_TEAM_ASSUME == 1
        assert opp_agent_num == self.OPP_NUM_ASSUME


def count_list_type(x):
    """统计列表中不重复元素的数量（即异构类型数）"""
    type_cnt = {}
    for xx in x:
        if xx not in type_cnt: type_cnt[xx] = 0
        type_cnt[xx] += 1
    return len(type_cnt)


class ShellEnvWrapper(object):
    """
    外壳环境包装器：连接 HMP 环境接口与 RL 算法的桥梁。

    职责：
    1. 首次运行时的冷启动（cold_start_warmup）：初始化智能体类型等信息
    2. 交互时的预处理（interact_with_env）：
        - 观测 reshape、NaN 死亡掩码
        - 线程状态判断（暂停/运行/重置）
        - 异构智能体网络选择（_hete_pick_ / _gp_pick_）
    3. 交互后的后处理：
        - 将动作 ID 转为 UE4 可理解的 ASCII 动作序列
        - 注册 Hook 回调（用于轨迹收集）

    Args:
        n_agent: 本队智能体数
        n_thread: 并行线程（环境）数
        space: 观测/动作空间定义
        mcv: 日志记录器
        rl_functional: RL 算法主控（ReinforceAlgorithmFoundation 实例）
        alg_config: 算法配置（AlgorithmConfig）
        ScenarioConfig: 场景配置
        team: 本队编号
    """
    def __init__(self, n_agent, n_thread, space, mcv, rl_functional, alg_config, ScenarioConfig, team):
        self.n_agent = n_agent
        self.n_thread = n_thread
        self.team = team
        self.space = space
        self.mcv = mcv
        self.rl_functional = rl_functional
        # 观测核心维度
        if GlobalConfig.ScenarioConfig.EntityOriented:
            self.core_dim = GlobalConfig.ScenarioConfig.obs_vec_length
        else:
            self.core_dim = space['obs_space']['obs_shape']
        self.n_entity_placeholder = alg_config.n_entity_placeholder

        # 动作可用性掩码配置
        self.AvailActProvided = False
        if hasattr(ScenarioConfig, 'AvailActProvided'):
            self.AvailActProvided = ScenarioConfig.AvailActProvided 

        # 初始化动作转换器
        self.action_converter = ActionConvertLegacy(
                SELF_TEAM_ASSUME=team, 
                OPP_TEAM_ASSUME=(1-team), 
                OPP_NUM_ASSUME=GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM[1-team]
        )

        # ---- 异构智能体类型分析 ----
        # 从场景配置中提取所有智能体的类型字符串 → 数字编码
        agent_type_list = [a['type'] for a in GlobalConfig.ScenarioConfig.SubTaskConfig.agent_list]
        opp_type_list = [a['type'] for a in GlobalConfig.ScenarioConfig.SubTaskConfig.agent_list if a['team']!=self.team]
        self_type_list = [a['type'] for a in GlobalConfig.ScenarioConfig.SubTaskConfig.agent_list if a['team']==self.team]
        def str_array_to_num(str_arr):
            """将类型字符串列表映射为整数编码（连续编号）"""
            out_arr = []
            buffer = {}
            for str in str_arr:
                if str not in buffer:
                    buffer[str] = len(buffer)
                out_arr.append(buffer[str])
            return out_arr  
        
        # 全局异构类型编码（含双方所有智能体）
        self.HeteAgentType = str_array_to_num(agent_type_list)
        # 本队智能体的异构类型编码
        self.hete_type = np.array(self.HeteAgentType)[
            GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[team]]
        self.n_hete_types = count_list_type(self.hete_type)
        
        # 参数校验
        assert self.n_agent == len(self_type_list)
        self.action_converter.confirm_parameters_are_correct(team, self.n_agent, len(opp_type_list))
        self.patience = 2000      # 用于可用动作校验的耐心计数器
        self.epsiode_cnt = 0

    def cold_start_warmup(self, StateRecall):
        """
        冷启动初始化（首次 interact_with_env 时调用）。

        从 UE4 环境返回的第一帧数据中提取：
            - 本队智能体 UID 列表
            - 各智能体的实际类型（字符串）
            - 动作可用性掩码（若启用）
        """
        self.agent_uid = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM[self.team]
        self.agent_type = [agent_meta['type'] 
            for agent_meta in StateRecall['Latest-Team-Info'][0]['dataArr']
            if agent_meta['uId'] in self.agent_uid]
        if ShellEnvConfig.add_avail_act:
            self.avail_act = np.stack(tuple(
                self.action_converter.get_tp_avail_act(tp) for tp in self.agent_type))
            self.avail_act = repeat_at(self.avail_act, insert_dim=0, n_times=self.n_thread)

    def interact_with_env(self, StateRecall):
        """
        核心交互函数：预处理 → RL 算法 → 后处理。

        完整的交互流程：
        1. 首次运行冷启动 warmup
        2. 解析观测并 reshape，NaN 标记死亡智能体
        3. 判断线程状态（暂停/运行/刚重置）
        4. 刚重置时（RST.all()）：初始化阶段规划、异构类型编码、策略选择
        5. 构建 I_StateRecall 字典（只含运行中线程的数据）
        6. 调用 RL 算法 geniune 接口获得动作
        7. 将离散动作 ID 转为 UE4 ASCII 字符串
        8. 注册 Hook 回调（用于后续轨迹收集时的奖励填充）
        9. 返回标准化格式的动作列表和更新后的 StateRecall

        Args:
            StateRecall: 环境状态快照字典，包含：
                - Latest-Obs: 最新观测
                - ENV-PAUSE: 线程暂停标志
                - Env-Suffered-Reset: 是否刚完成重置
                - Test-Flag: 是否测试模式
                - Latest-Team-Info: 团队信息（智能体名称/血量等）

        Returns:
            actions_list: 形状 (n_agent, n_thread, 8) 的 UE4 动作数字向量
            StateRecall: 更新后的状态快照（含 Hook 回调）
        """
        # ---- Step 1: 冷启动 ----
        if not hasattr(self, 'agent_type'):
            self.cold_start_warmup(StateRecall)
            
        # ---- Step 2: 观测预处理 ----
        # 初始化为 -1（无动作）
        act = np.zeros(shape=(self.n_thread, self.n_agent), dtype=np.int) - 1
        
        obs = StateRecall['Latest-Obs']
        obs = my_view(obs,[0, 0, -1, self.core_dim])
        # NaN 死亡掩码：全零观测被视为无效（死亡），置 NaN
        obs[(obs==0).all(-1)] = np.nan

        # ---- Step 3: 线程状态解析 ----
        P  =  StateRecall['ENV-PAUSE']              # 暂停掩码
        R  = ~P                                      # 运行中掩码
        RST = StateRecall['Env-Suffered-Reset']      # 刚重置掩码
        
        # ---- Step 4: 训练/测试模式切换 ----
        if not StateRecall['Test-Flag']: 
            self.rl_functional.train()
        
        # ---- Step 5: 新 episode 初始化 ----
        # 所有线程刚完成重置 → 需要初始化阶段规划器、异构类型等
        if RST.all(): 
            # 测试模式下的快速退出机制
            if AlgorithmConfig.allow_fast_test and GlobalConfig.test_only and \
               (self.epsiode_cnt > GlobalConfig.report_reward_interval):
                import sys
                sys.exit(0)
            self.epsiode_cnt += self.n_thread

            # 策略共振（Policy Resonance）：以概率 eprsn_yita 激活共振采样
            eprsn_yita = self.rl_functional.stage_planner.yita if AlgorithmConfig.policy_resonance else 0
            EpRsn = np.random.rand(self.n_thread) < eprsn_yita
            StateRecall['_EpRsn_'] = EpRsn

            # 异构智能体标识
            StateRecall['_hete_type_'] = repeat_at(self.hete_type, 0, self.n_thread)

            # 选择策略原型网络：为每个线程/智能体分配 Actor 网络和 game piece
            # 根据智能体异构类型（hete_type_list）和当前策略的 win_rate 分布
            StateRecall['_hete_pick_'], StateRecall['_gp_pick_'] = select_nets_for_shellenv(
                                        n_types=self.n_hete_types, 
                                        policy=self.rl_functional.policy,
                                        hete_type_list=self.hete_type,
                                        n_thread = self.n_thread,
                                        n_gp=AlgorithmConfig.hete_n_net_placeholder,
                                        testing=StateRecall['Test-Flag']
                                    )
            # 打印各策略原型的 win_rate 信息
            print([(t['win_rate'], t['ckpg_cnt']) for t in self.rl_functional.policy.ckpg_info])

        # ---- Step 6: 构建 RL 算法输入 ----
        I_StateRecall = {
            'obs': obs[R],                                   # 仅运行中线程的观测
            'avail_act': self.avail_act[R],
            'Test-Flag': StateRecall['Test-Flag'], 
            '_EpRsn_': StateRecall['_EpRsn_'][R],            # 共振标志
            '_hete_pick_': StateRecall['_hete_pick_'][R],    # 异构网络选择
            '_hete_type_': StateRecall['_hete_type_'][R],    # 异构类型编码
            '_gp_pick_': StateRecall['_gp_pick_'][R],        # 策略原型选择
            'threads_active_flag': R,                        # 运行中线程标志
            'Latest-Team-Info': StateRecall['Latest-Team-Info'][R],
        }
        # 若环境提供动作可用性掩码，从 Team-Info 中提取
        if self.AvailActProvided:
            avail_act = np.array([
                info['avail-act'] for info in 
                np.array(StateRecall['Latest-Team-Info'][R], dtype=object)])
            I_StateRecall.update({'avail_act':avail_act})

        # ---- Step 7: 调用 RL 算法决策 ----
        act_active, internal_recall = self.rl_functional.interact_with_env_genuine(I_StateRecall)
        act[R] = act_active

        # ---- Step 8: 动作有效性校验 ----
        if ShellEnvConfig.add_avail_act and self.patience>0:
            self.patience -= 1
            assert (gather_righthand(self.avail_act, repeat_at(act, -1, 1), check=False)[R]==1).all()
            
        # ---- Step 9: 动作转换（离散 ID → UE4 ASCII） ----
        act_converted = np.array([[
            self.action_converter.convert_act_arr(self.agent_type[agentid], act) 
            for agentid, act in enumerate(th)] for th in act])
        
        # 转置：从 (n_thread, n_agent) → (n_agent, n_thread) 符合 UE4 接口格式
        actions_list = np.swapaxes(act_converted, 0, 1)

        # ---- Step 10: 注册 Hook 回调 ----
        # 非测试模式（或策略矩阵测试模式）下，将轨迹片段通过 hook 注册到 StateRecall
        # 后续由 task_runner 在收到环境 reward 时触发回调，完成轨迹组装
        if not StateRecall['Test-Flag']:
            StateRecall['_hook_'] = internal_recall['_hook_']
            assert StateRecall['_hook_'] is not None
        else:
            if AlgorithmConfig.policy_matrix_testing:
                StateRecall['_hook_'] = internal_recall['_hook_']
                assert StateRecall['_hook_'] is not None

        return actions_list, StateRecall 
