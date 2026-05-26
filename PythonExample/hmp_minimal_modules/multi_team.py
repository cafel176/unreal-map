"""
    多队伍平台控制器（Multi-team / Multi-algorithm Platform Controller）
    
    ══════════════════════════════════════════════════════════════════════
    核心职责
    ══════════════════════════════════════════════════════════════════════
    MMPlatform 是 task_runner.py 中"第1行：决策阶段"的具体实现者，
    位于环境（MISSION）和算法（ALGORITHM）之间，承担三大角色：
    
        1. 信息隔离器（Information Isolator）
           将全局的 obs/reward/info 按队伍拆分，确保红队看不到蓝队的观测和奖励
           
        2. 算法调度器（Algorithm Dispatcher）
           管理每支队伍使用的算法实例，统一调用各队算法产生动作
           
        3. 状态回传通道（State Loopback Channel）
       处理算法内部状态（如 RNN 隐藏状态）在回合间的持久化传递

    ══════════════════════════════════════════════════════════════════════
    数据流向图
    ══════════════════════════════════════════════════════════════════════

                    task_runner.py
                         │
                  info_runner (全局状态)
                         │
                         ▼
              ┌─────────────────────┐
              │     MMPlatform      │
              │   .act() 主入口     │
              └──────┬──────────────┘
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
     ┌────────┐ ┌────────┐ ┌────────┐
     │ 队伍0  │ │ 队伍1  │ │ ...    │
     │ PPO    │ │ RuleAI │ │        │
     │ (红队) │ │ (蓝队)  │ │        │
     └───┬────┘ └───┬────┘ └───┬────┘
         │           │          │
         ▼           ▼          ▼
     action_0   action_1    ...
         │           │          │
         └───────────┼──────────┘
                     ▼
              actions_list (合并)
                     │
                     ▼
               envs.step(actions)

    ══════════════════════════════════════════════════════════════════════
    典型使用场景
    ══════════════════════════════════════════════════════════════════════
    场景1: 同算法自博弈（Self-play）
        Team0: PPO (自己)  vs  Team1: PPO (同一个算法的不同实例)
        
    场景2: 异算法对抗（Cross-algorithm）
        Team0: PPO-MAPPO (强化学习)  vs  Team1: Script_AI (规则脚本)
        
    场景3: 多方混战（Multi-team FFA）
        Team0: HeteLeague  Team1: Random  Team2: MyAI  (三方对抗)
"""
import numpy as np
import importlib
from UTIL.data_struct import UniqueList


class MMPlatform(object):
    """
    Multi-Match Platform — 多队伍/多算法平台控制器
    
    在 HMP 框架中，一个"任务（Mission）"可以包含多个"队伍（Team）"，
    每个队伍由一组智能体（Agent）组成，可以使用不同的 AI 算法。
    MMPlatform 负责管理这些队伍与环境的交互。
    """

    def __init__(self, mcv, envs):
        """
        初始化多队伍平台。
        
        参数:
            mcv  → 日志桥接器（mcom 实例），用于记录训练曲线和数据可视化
            envs → 并行环境池（SmartPool 包装的环境实例），用于获取动作/观测空间信息
            
        初始化流程：
            1. 从 GlobalConfig.ScenarioConfig 读取队伍配置
            2. 动态导入并实例化每个队伍的算法类
            3. 配置数据格式选项（RewardAsUnity/ActAsUnity/ObsAsUnity）
        """
        from config import GlobalConfig
        
        # ===== 队伍基本配置 =====
        self.n_t = GlobalConfig.ScenarioConfig.N_TEAM                # n_t => number of teams (队伍数量)
        n_agents_each_t = GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM  # 每个队伍的智能体数量列表 [n0, n1, ...]
        
        # t_member_list: 每个队伍包含的全局智能体 ID 列表。
        # 例如 2 队伍各有 5 个智能体: [[0,1,2,3,4], [5,6,7,8,9]]
        # 用于从全局数据中提取某队的子集
        self.t_member_list = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM
        
        # t_name: 每个队伍使用的算法模块路径，格式为 "模块路径->类名"
        # 例如: "ALGORITHM.ppo_ma.foundation->Foundation"
        # 这决定了该队伍用哪个算法来控制
        self.t_name = GlobalConfig.ScenarioConfig.TEAM_NAMES
        
        # ===== 断言检查 =====
        assert self.n_t == len(self.t_name), 'Team does not match agent id'  # 队伍数必须与算法配置数一致
        assert self.n_t == len(UniqueList(self.t_name)), 'Team name must not repeat'  # 队伍名不能重复（如需同算法对弈请复制配置）
        
        # ===== 运行时配置 =====
        self.align_episode = GlobalConfig.align_episode  # 是否开启回合对齐模式
        self.n_thread = GlobalConfig.num_threads          # 并行线程数（环境实例数）
        
        # 动作输出顺序兼容性标志：
        # True  = 旧版格式 (n_agent, n_thread)
        # False = 新版格式 (n_thread, n_agent)
        self.legacy_act_order = True
        if GlobalConfig.mt_act_order == 'new_method':
            self.legacy_act_order = False
        
        # ===== 数据格式选项 =====
        # RewardAsUnity: 环境是否按**队伍**（而非单个智能体）给出奖励
        # True  → reward 形状为 (n_thread, n_team)
        # False → reward 形状为 (n_thread, n_agent)，需要按 t_member_list 提取子集
        self.RewardAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = GlobalConfig.ScenarioConfig.RewardAsUnity 
        
        # ActAsUnity: 算法是否按**队伍**（而非单个智能体）输出动作
        # True  → 算法返回联合动作 (n_thread, 1)，所有智能体执行相同动作
        # False → 算法返回独立动作 (n_thread, n_agent)
        self.ActAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'ActAsUnity'):
            self.ActAsUnity = GlobalConfig.ScenarioConfig.ActAsUnity
        
        # ObsAsUnity: 环境是否按**队伍**（而非单个智能体）给出观测
        # True  → obs 形状为 (n_thread, n_team, obs_dim)
        # False → obs 形状为 (n_thread, n_agent, obs_dim)，需要按 t_member_list 提取子集
        self.ObsAsUnity = False
        if hasattr(GlobalConfig.ScenarioConfig, 'ObsAsUnity'):
            self.ObsAsUnity = GlobalConfig.ScenarioConfig.ObsAsUnity

        # 获取环境的观测空间和动作空间信息，传递给算法初始化
        space = envs.get_space()

        # ===== 算法动态导入与实例化 =====
        # 这是 MMPlatform 最核心的功能之一：
        # 根据 TEAM_NAMES 配置，动态 import 每个队伍的算法类并创建实例
        #
        # 例如配置 TEAM_NAMES = [
        #   "ALGORITHM.ppo_ma.foundation->Foundation",   # 队伍0 用 PPO
        #   "ALGORITHM.script_ai.foundation->Foundation", # 队伍1 用规则AI
        # ]
        #
        # 执行过程：
        #   1. 按 "->" 分割得到 module_ 和 class_
        #   2. importlib.import_module(module_) 导入模块
        #   3. getattr(module_, class_) 获取类引用
        #   4. 调用构造函数传入参数创建实例
        #
        self.algo_foundations = []  # 存储每个队伍的算法实例列表
        for t in range(self.n_t):
            # 断言：该队伍的智能体 ID 数量必须等于配置的数量
            assert len(self.t_member_list[t]) == n_agents_each_t[t]
            # 断言：队伍名必须包含 "->" 分隔符（模块路径->类名 的格式）
            assert '->' in self.t_name[t]
            
            # 分割模块路径和类名
            module_, class_ = self.t_name[t].split('->')
            # 动态导入并获取类
            init_f = getattr(importlib.import_module(module_), class_)
            
            # 创建算法实例，传入关键参数：
            #   n_agent  = 该队伍的智能体数量
            #   n_thread = 并行环境线程数
            #   space    = 环境空间信息（obs/action space）
            #   mcv      = 日志桥接器
            #   team     = 当前队伍索引
            self.algo_foundations.append(
                init_f(n_agent=n_agents_each_t[t], n_thread=self.n_thread, space=space, mcv=mcv, team=t)
            )

    def act(self, runner_info):
        """
        主决策方法 —— 每帧被 task_runner.run() 调用一次。
        
        功能：
          1. 将全局状态 runner_info 按队伍拆分为各自可见的信息
          2. 依次调用每队算法的 interact_with_env() 获取动作
          3. 合并所有队伍的动作为完整 actions_list
          4. 处理算法内部的回传状态（如 RNN 隐藏状态）
          5. 对齐模式下将暂停线程的动作替换为 NaN
          
        参数:
            runner_info → info_runner 字典，来自 task_runner 的全局状态
                          包含 Latest-Obs、Latest-Reward、ENV-PAUSE 等
                          
        返回:
            (actions_list, runner_info) 
                actions_list → 形状 (n_thread, n_agent, action_dim) 的合并动作数组
                runner_info  → 可能被算法回传状态更新后的全局状态字典
        """
        actions_list = []
        
        # ===== 逐队伍循环处理 =====
        for t_name, t_members, algo_fdn, t_index in zip(
            self.t_name,           # 队伍算法名称（如 "ALGORITHM.ppo_ma.foundation->Foundation"）
            self.t_member_list,    # 该队伍的智能体 ID 列表
            self.algo_foundations, # 该队伍的算法实例
            range(self.n_t)        # 队伍索引
        ):
            # ---- 步骤1: 拆分情报（Information Splitting）----
            # 将全局的 obs/reward/info 拆分出当前队伍可见的部分。
            # 关键隔离点：队伍 A 只能看到属于队伍 A 的 obs 和 reward，
            # 无法获取队伍 B 的任何信息（防止作弊）。
            _t_intel_ = self._split_intel(runner_info, t_members, t_name, t_index)
            
            # ---- 步骤2: 算法交互获取动作 ----
            # 将拆分后的情报传给该队算法的 interact_with_env()
            # 算法内部会基于 obs 决策，返回 (_act_, _t_intel_)
            #   _act_     → 该队所有智能体的动作
            #   _t_intel_ → 可能包含算法回传的内部状态（如需持久化的隐藏变量）
            _act_, _t_intel_ = algo_fdn.interact_with_env(_t_intel_)
            
            # ---- 步骤3: 将该队动作追加到全局动作列表 ----
            actions_list = self._append_act_to_list(_act_, actions_list, t_members)
            
            # ---- 步骤4: 处理算法内部状态的回传 ----
            # 如果算法在 _t_intel_ 中写入了以 '_' 包裹的键名（如 "_hidden_"），
            # 这些是需要在回合间持久化的内部状态（如 RNN hidden state），
            # 将它们写回 runner_info 以便下一帧能再次传给算法
            if _t_intel_ is None: continue  # 无回传则跳过
            
            # 遍历所有键，筛选以 '_' 开头且以 '_' 结尾的键作为内部状态
            for key in _t_intel_:
                if key.startswith('_') and key.endswith('_'): 
                    self._update_runner(runner_info, runner_info['ENV-PAUSE'], t_name, key, _t_intel_[key])

        # ===== 动作数组维度转换 =====
        # 各队算法返回的动作经过 append/extend 后形状为:
        #   [n_agent(n_teams if ActAsUnity), n_thread]
        # 需要转置为环境期望的形状:
        #   [n_thread, n_agent(n_teams if ActAsUnity)]
        actions_list = np.swapaxes(np.array(actions_list, dtype=np.double), 0, 1) 

        # ===== align_episode 对齐模式的 NaN 填充 =====
        # 当某些线程处于暂停状态（等待其他线程完成）时，
        # 将这些线程的动作强制设为 NaN，
        # 环境收到 NaN 动作后通常会保持状态不变（冻结效果）
        ENV_PAUSE = runner_info['ENV-PAUSE']
        if ENV_PAUSE.any() and self.align_episode:
            actions_list[ENV_PAUSE,:] = np.nan
            
        return actions_list, runner_info

    def before_terminate(self, runner_info):
        """
        测试运行前的预处理钩子。
        
        在 start_a_test_run() 启动测试前调用，
        让每个算法有机会保存当前状态或做清理工作。
        典型用途：通知算法冻结 BatchNorm 统计量等。
        """
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            # 为每个队伍拆分情报（触发算法的 before_terminate 回调）
            self._split_intel(runner_info, t_members, t_name, t_index)

    def _update_runner(self, runner_info, ENV_PAUSE, t_name, key, content):
        """
        将算法回传的内部状态写入 runner_info 全局字典。
        
        参数:
            runner_info → 全局状态字典
            ENV_PAUSE   → 暂停掩码，已暂停的线程不应被覆盖
            t_name      → 队伍名称（用作键名前缀，避免不同队伍的状态冲突）
            key         → 内部状态键名（如 "_hidden_"）
            content     → 内部状态值（通常是形状为 (n_thread, ...) 的数组）
            
        工作原理:
            构造唯一键 u_key = "队伍名 + 键名"，例如:
                "ALGORITHM.ppo_ma.foundation->Foundation_hidden_"
            
            如果该键已存在且内容长度等于线程数且有暂停的线程：
                仅更新未暂停线程的值（保护已完成线程的历史状态不被覆盖）
            否则：
                直接写入新值
        """
        u_key = t_name + key  # 构造带队伍前缀的唯一键名
        
        # 条件：键已存在 && 内容是可迭代对象 && 长度==线程数 && 有线程处于暂停状态
        # 此时做部分更新——只覆盖活跃线程的位置
        if (u_key in runner_info) and hasattr(content, '__len__') and \
                len(content) == self.n_thread and ENV_PAUSE.any():
            runner_info[u_key][~ENV_PAUSE] = content[~ENV_PAUSE]
            return
        # 首次写入或无条件覆盖
        runner_info[u_key] = content
        return

    def _split_intel(self, runner_info, t_members, t_name, t_index):
        """
        **核心方法** — 将全局情报（observations/rewards/info）拆分为单队可见的子集。
        
        这是 MMPlatform 实现"信息隔离"的关键方法。它保证：
          - 队伍只能看到属于自己的智能体的 obs
          - 队伍只能收到属于自己智能体的 reward
          - 队伍无法通过 info 字典获取其他队伍的私有信息
          
        参数:
            runner_info → 全局 info_runner 字典
            t_members   → 该队伍的智能体 ID 列表（如 [0,1,2,3,4]）
            t_name      → 队伍算法名称
            t_index     → 队伍索引（用于 ObsAsUnity/RewardAsUnity 模式下的直接索引）
            
        返回:
            t_intel_basic → 该队伍专属的情报字典，包含以下字段：
                - 'Team_Name':          队伍标识
                - 'Latest-Obs':         该队可见的观测 (n_thread, n_team_agent, obs_dim)
                - 'Latest-Team-Info':   环境附加信息（所有队伍共享引用）
                - 'Env-Suffered-Reset': 回合结束标志
                - 'Terminal-Obs-Echo':  终止时刻的最终观测（用于 RNN 状态清理）
                - 'ENV-PAUSE':          暂停标志
                - 'Test-Flag':          测试模式标志
                - 'Latest-Reward':      该队的奖励
                - 'Current-Obs-Step':   当前步数
                + 所有匹配 t_name 前缀的回传内部状态
        """
        # RUNNING = ~runner_info['ENV-PAUSE']  （定义但此处未使用）

        # 当 runner_info['Latest-Team-Info'] 缺失时，Team_Info 和终止观测均为 None
        Team_Info = None
        ter_obs_echo = None
        
        # ===== 加载 Team_Info 和 Terminal-Obs-Echo =====
        if runner_info['Latest-Team-Info'] is not None:
            assert isinstance(runner_info['Latest-Team-Info'][0], dict)
            Team_Info = runner_info['Latest-Team-Info']
            
            # Terminal-Obs-Echo（终止观测回声）：
            # 当某个线程到达 done 时，环境会在 info 字典中放入 'obs-echo' 键，
            # 存储该线程的最终观测。这对 RNN 类算法很重要——
            # 它们需要在回合结束时用这个最终观测来正确地重置隐藏状态。
            ter_obs_echo = np.array([
                self.__split_obs_thread(Team_Info[thread_idx]['obs-echo'], t_index)
                if done and ('obs-echo' in Team_Info[thread_idx]) else None 
                for thread_idx, done in enumerate(runner_info['Env-Suffered-Reset'])
            ], dtype=object)

        # ===== 拆分观测（按队伍过滤智能体维度）=====
        o = self.__split_obs(runner_info['Latest-Obs'], t_index)
        
        # ===== 拆分奖励 =====
        reward = runner_info['Latest-Reward']

        # ===== 组装该队伍的基础情报字典 =====
        t_intel_basic = {
            'Team_Name':            t_name,
            'Latest-Obs':           o, 
            'Latest-Team-Info':     Team_Info,
            'Env-Suffered-Reset':   runner_info['Env-Suffered-Reset'],
            'Terminal-Obs-Echo':    ter_obs_echo, 
            'ENV-PAUSE':            runner_info['ENV-PAUSE'],
            'Test-Flag':            runner_info['Test-Flag'],
            # 奖励提取：
            #   RewardAsUnity=False → 按 t_members 智能体 ID 列表提取子集
            #   RewardAsUnity=True  → 直接按队伍索引取整列
            'Latest-Reward':        reward[:, t_members] if not self.RewardAsUnity else reward[:, t_index],
            'Current-Obs-Step':     runner_info['Current-Obs-Step']
        }

        # ===== 提取该队伍的回传内部状态 =====
        # 遍历 runner_info 中所有键，找出以当前 t_name 为前缀的键
        # 这些是之前通过 _update_runner 写入的算法内部状态（如 RNN hidden state）
        # 将前缀去掉后放入 t_intel_basic 供算法使用
        for key in runner_info:
            if not (t_name in key): continue  # 不属于当前队伍的键跳过
            
            # 去掉前缀得到短键名（例如 "ALGORITHM.xxx->_hidden_" → "_hidden_"）
            s_key = key.replace(t_name, '')
            t_intel_basic[s_key] = runner_info[key]
            
            # 特殊处理 _hook_ 键：
            # hook 是算法留下的一次性回调请求，用于在特定时机接收额外信号
            # （如精确到每步的 reward/done/obs 回调，常用于规则型 AI 或辅助训练信号）
            if (s_key != '_hook_'): continue
            if t_intel_basic['_hook_'] is not None:
                self.deal_with_hook(t_intel_basic['_hook_'], t_intel_basic)
                runner_info[key] = None       # 清空 hook（一次性使用）
                t_intel_basic['_hook_'] = None
            # 从情报字典中移除已处理的 hook
            t_intel_basic.pop('_hook_')
            
        return t_intel_basic

    def _append_act_to_list(self, _act_, actions_list, t_members):
        """
        将单队动作追加到全局动作列表中。
        
        参数:
            _act_        → 单队算法输出的动作数组
            actions_list → 已累积的全局动作列表
            t_members    → 该队伍的智能体 ID 列表
            
        动作格式说明:
            legacy_act_order=True 时:  _act_ 形状为 (n_agent, n_thread)
            legacy_act_order=False 时: _act_ 形状为 (n_thread, n_agent)，需先转置
            
            ActAsUnity=True 时:  使用 append（添加为一个整体元素）
            ActAsUnity=False 时: 使用 extend（展开每个智能体的动作逐个添加）
        """
        # 新版动作顺序需要先转置以兼容旧版格式
        if not self.legacy_act_order: 
            _act_ = np.swapaxes(_act_, 0, 1) 
            
        # 断言：动作数量必须与该队智能体数量一致
        assert _act_.shape[0]==len(t_members), ('number of actions differs number of agents!')
        
        # ActAsUnity 决定追加方式：
        #   True  → append: 整个数组作为一个元素加入（联合动作模式）
        #   False → extend: 展开每个智能体的动作逐一加入（独立动作模式）
        append_op = actions_list.append if self.ActAsUnity else actions_list.extend
        append_op(_act_)
        return actions_list

    def deal_with_hook(self, hook, t_intel_basic):
        """
        处理算法注册的一次性回调 Hook。
        
        Hook 机制允许算法在任意时刻注册一个回调函数，
        该回调将在下一帧的 _split_intel 阶段被执行，
        接收当前的 reward/done/obs/terminal-obs 等完整信息。
        
        典型应用场景：
          - 规则型 AI（Script AI）需要精确感知环境事件来做条件判断
          - 辅助训练信号（Auxiliary Loss）需要额外的监督信息
          - 调试/日志记录需要访问原始环境数据
          
        参数:
            hook          → 可调用的回调函数
            t_intel_basic → 当前队伍的完整情报字典
        """
        hook({  
            'reward':           t_intel_basic['Latest-Reward'],      # 本步奖励
            'done':             t_intel_basic['Env-Suffered-Reset'], # 是否终止
            'info':             t_intel_basic['Latest-Team-Info'],   # 环境附加信息
            'Latest-Obs':       t_intel_basic['Latest-Obs'],         # 最新观测
            'Terminal-Obs-Echo':t_intel_basic['Terminal-Obs-Echo'],  # 终止观测（done时的最后画面）
        })

    def notify_teams(self, message, **kargs):
        """
        向所有队伍广播通知消息。
        
        用于从外部（task_runner）向各队算法发送事件通知。
        典型调用场景：
          - notify_teams('test done', win_rate=..., mean_reward=...)  ← 测试完成后通知结果
          - notify_teams('save_model')                                 ← 请求保存模型
          - notify_teams('adjust_lr', new_lr=0.001)                   ← 通知调整学习率
          
        只有实现了 on_notify() 方法的算法才会响应此通知。
        kargs 中的值如果是按队伍组织的数组（如 win_rate=[0.8, 0.3]），
        会自动只提取当前队伍对应的那个标量值传给该队算法。

        参数:
            message → 通知消息字符串
            kargs   → 通知附带的关键字参数（通常包含 per-team 的数据数组）
        """
        for t_index, algo_fdn in enumerate(self.algo_foundations):
            # 跳过没有实现 on_notify 方法的算法
            if (not hasattr(algo_fdn, 'on_notify')) or (not callable(algo_fdn.on_notify)): continue
            # 从 kargs 中提取当前队伍对应的数据（假设每个值都是 per-team 数组）
            team_kargs = {k: v[t_index] for k, v in kargs.items()}
            algo_fdn.on_notify(message, **team_kargs)

    def __split_obs(self, obs, t_index):
        """
        按队伍拆分观测数组（多线程版本）。
        
        参数:
            obs     → 全局观测数组，形状 (n_thread, n_agent_or_team, obs_dim)
            t_index → 队伍索引
            
        返回:
            o → 该队伍的子观测数组
            
        拆分逻辑:
            ObsAsUnity=True  → obs[:, t_index]       直接按队伍索引切片（整队共享同一观测）
            ObsAsUnity=False → obs[:, member_list]    按智能体 ID 列表提取（每个智能体独立观测）
            obs[0]=None      → 返回 None（空观测情况）
        """
        if obs[0] is None:
            o = None
        elif self.ObsAsUnity:
            o = obs[:, t_index]
        else:   # 大多数情况下走这里：按智能体成员列表提取子集
            o = obs[:, self.t_member_list[t_index]]
        return o

    def __split_obs_thread(self, obs, t_index):
        """
        按队伍拆分观测数组（单线程版本）。
        
        与 __split_obs 的区别：
          - 输入 obs 是单个线程的观测（无 n_thread 维度）
          - 用于处理 Terminal-Obs-Echo（终止观测回声），它是逐线程提取的
          - 因此不需要第一维的线程索引
          
        参数:
            obs     → 单个线程的观测数组，形状 (n_agent_or_team, obs_dim)
            t_index → 队伍索引
            
        返回:
            o → 该队伍在该线程中的子观测
        """
        if self.ObsAsUnity:
            o = obs[t_index]
        else:   # 大多数情况下：按智能体成员列表提取
            o = obs[self.t_member_list[t_index]]
        return o
