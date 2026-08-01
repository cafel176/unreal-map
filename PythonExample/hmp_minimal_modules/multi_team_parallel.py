"""
多队伍并行平台（multi_team_parallel.py）
=================================================
核心作用：在异构多队伍（多算法）场景下，将环境观测按队伍拆分，分发给各自独立的算法
进程，再将各队伍的动作合并后返回环境，实现"一环境 + 多算法"的并行协作。

多队伍场景说明：
  某些环境（如 UHMAP 对抗场景）中，同一局游戏里有多个队伍（如红队 vs 蓝队），
  每个队伍由不同的 RL 算法控制。MMPlatform 负责：
    1. 将全局观测按队伍成员 ID 拆分为各队伍的子观测
    2. 将每个队伍的子观测交给各自的算法进程（SmartPool 多进程）
    3. 收集各队伍的决策动作，按成员位置合并为完整动作序列
    4. 处理各算法的内部状态回传（hook 回调、trajectory 奖励填充等）

核心类：
  alg_parallel_wrapper: 单队伍算法的进程包装器（在独立子进程中运行）
  MMPlatform:            多队伍并行平台主控

关键设计：
  - 算法在独立进程（SmartPool）中运行，通过进程间通信交换数据
  - hook 机制：算法留下的回调（如轨迹收集）延迟到收到 reward 后调用
  - align_episode: 各线程需对齐 episode 长度，暂停的线程强制给 NaN 动作
  - ActAsUnity / ObsAsUnity / RewardAsUnity: 统一动作/观测/奖励模式下各队伍共享
"""
import numpy as np
import importlib, copy
from UTIL.data_struct import UniqueList
from UTIL.shm_pool import SmartPool

class alg_parallel_wrapper(object):
    """
    单队伍算法的进程包装器。

    在 SmartPool 的子进程中运行一个具体的 RL 算法实例，
    对外暴露统一的 interact_with_env / call_hook_deligate 接口。

    Args:
        t_name: 算法模块路径 'module.path->ClassName'
        n_agent: 该队伍智能体数
        n_thread: 并行线程（环境）数
        space: 观测/动作空间定义
        mcv: 日志记录器（None 则自动创建）
        team: 队伍编号
    """
    def __init__(self, t_name, n_agent, n_thread, space, mcv, team) -> None:
        self.team = team
        if mcv is None: mcv = self.init_alg_logger()     # 创建算法日志器
        module_, class_ = t_name.split('->')              # 解析模块路径和类名
        init_f = getattr(importlib.import_module(module_), class_)   # 动态导入算法类
        self.alg = init_f(n_agent, n_thread, space, mcv, team)       # 实例化算法
        self._hook_deligate_ = None                       # hook 委托（回调函数）

    def interact_with_env(self, _input_):
        """
        与环境交互的包装接口。

        步骤：
            1. 调用内部算法的 interact_with_env
            2. 过滤 _t_intel_ 中非下划线开头的键（只回传内部状态）
            3. 提取 '_hook_' 键中的回调函数，替换为 'call_hook_deligate' 标记
               （因为回调函数对象无法跨进程传输，需用委托标记代替）

        Args:
            _input_: 输入给算法的环境状态（含拆分后的观测/奖励等）

        Returns:
            _act_: 该队伍的动作 (n_thread, n_agent, action_dim)
            _t_intel_: 回传的内部状态（下划线键）
        """
        _act_, _t_intel_ = self.alg.interact_with_env(_input_)
        # 过滤：只保留以下划线开头的内部状态键
        for k in list(_t_intel_.keys()):
            if not k.startswith('_'): _t_intel_.pop(k)
        # 处理 hook：回调函数不能跨进程传输，用委托标记代替
        if '_hook_' in _t_intel_ and _t_intel_['_hook_'] is not None:
            self._hook_deligate_ = _t_intel_.pop('_hook_')      # 暂存回调
            _t_intel_['_hook_'] = 'call_hook_deligate'          # 替换为标记
        return _act_, _t_intel_

    def call_hook_deligate(self, callback_arg):
        """
        调用暂存的 hook 回调（由主进程在收到 reward 后触发）。
        调用后清空委托，避免重复调用。

        Args:
            callback_arg: 回调参数（含 reward/done/info 等）
        """
        assert self._hook_deligate_ is not None
        self._hook_deligate_(callback_arg)
        self._hook_deligate_ = None

    # -- you may delete it or replace it with Tensorboard --
    def init_alg_logger(self):
        """
        初始化算法的日志记录器。
        每个队伍有独立的日志目录和图像文件。

        Returns:
            mcv: mcom 日志记录器
        """
        from config import GlobalConfig as cfg
        from VISUALIZE.mcom import mcom
        logdir = cfg.logdir
        if cfg.activate_logger:
            mcv = mcom( path=f'{logdir}/logger/{self.team}/',      # 队伍日志目录
                        image_path=f'{logdir}/team-{self.team}.jpg', # 队伍图像
                        rapid_flush=True,
                        draw_mode=cfg.draw_mode,
                        tag='[multi_team_parallel.py]',
                        resume_mod=cfg.resume_mod)
        mcv.rec_init(color='k')
        return mcv

class MMPlatform(object):
    """
    多队伍并行平台主控。

    职责：
        1. 解析场景配置中的队伍/智能体/算法信息
        2. 用 SmartPool 为每个队伍启动独立算法进程
        3. 每步交互：拆分观测 → 分发各队伍 → 收集动作 → 合并
        4. 处理算法内部状态回传与 hook 回调

    Args:
        mcv: 平台级日志记录器
        envs: 环境实例（用于获取空间定义）
    """
    def __init__(self, mcv, envs):
        from config import GlobalConfig
        self.n_t =           GlobalConfig.ScenarioConfig.N_TEAM                # 队伍数
        n_agents_each_t =    GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM     # 每队智能体数
        self.t_member_list = GlobalConfig.ScenarioConfig.AGENT_ID_EACH_TEAM    # 每队成员 ID 列表
        self.t_name =        GlobalConfig.ScenarioConfig.TEAM_NAMES            # 每队算法名
        assert self.n_t == len(self.t_name), 'Team does not match agent id'    # 校验队伍数
        assert self.n_t == len(UniqueList(self.t_name)), 'Team name must not repeat' # 算法名不可重复
        self.align_episode = GlobalConfig.align_episode   # 是否对齐 episode
        self.n_thread =      GlobalConfig.num_threads     # 并行线程数
        self.legacy_act_order = True                      # 旧版动作顺序
        if GlobalConfig.mt_act_order == 'new_method':
            self.legacy_act_order = False                 # 新版动作顺序
        self.RewardAsUnity = False  # 统一奖励模式：环境给每队整体奖励而非逐 agent
        if hasattr(GlobalConfig.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = GlobalConfig.ScenarioConfig.RewardAsUnity 
        self.ActAsUnity = False     # 统一动作模式：所有队伍共享统一动作集
        if hasattr(GlobalConfig.ScenarioConfig, 'ActAsUnity'):
            self.ActAsUnity = GlobalConfig.ScenarioConfig.ActAsUnity
        self.ObsAsUnity = False     # 统一观测模式：所有队伍观测维度相同
        if hasattr(GlobalConfig.ScenarioConfig, 'ObsAsUnity'):
            self.ObsAsUnity = GlobalConfig.ScenarioConfig.ObsAsUnity

        space = envs.get_space()    # 获取观测/动作空间定义
        arg_list = []
        self.algo_foundations = []  # 各算法的实例（本平台保留引用）
        # ---- 为每个队伍准备算法初始化参数 ----
        for t in range(self.n_t):
            assert len(self.t_member_list[t]) == n_agents_each_t[t]
            assert '->' in self.t_name[t]
            arg_list.append((
                self.t_name[t],          # 算法模块路径
                n_agents_each_t[t],      # 该队智能体数
                self.n_thread,           # 线程数
                space,                   # 空间定义
                None,                    # mcv（自动创建）
                t,                       # 队伍编号
            ))

        # ---- 用 SmartPool 为每个队伍启动独立算法进程 ----
        print('[multi_team_parallel] distributing algorithm to independent process')
        self.alg_parallel_exe = SmartPool(fold=1, proc_num=self.n_t, base_seed=GlobalConfig.seed)
        self.alg_parallel_exe.add_target(
            name='alg_parallel_exe', 
            lam=alg_parallel_wrapper, 
            args_list=arg_list
        )
        print('[multi_team_parallel] distribution is done')
        pass


    def act(self, runner_info):
        """
        每一步交互主入口：拆分观测 → 分发 → 收集动作 → 合并。

        Args:
            runner_info: 环境状态快照（含 Latest-Obs / Latest-Reward / ENV-PAUSE 等）

        Returns:
            actions_list: 合并后的完整动作数组 (n_thread, n_agent, action_dim)
            runner_info:  更新后的环境状态快照（含算法内部状态回传）
        """
        actions_list = []

        _t_intel_feed_list_ = []
        # ---- Step 1: 为每个队伍拆分观测/奖励/信息 ----
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            _t_intel_ = self._split_intel(runner_info, t_members, t_name, t_index)
            _t_intel_feed_list_.append(_t_intel_)
        
        # ---- Step 2: 将各队伍的子状态分发到对应算法进程执行决策 ----
        results = self.alg_parallel_exe.exec_target(name='alg_parallel_exe', dowhat='interact_with_env', args_list=_t_intel_feed_list_, ensure_safe=True)
        # 解包各队伍的 (动作, 内部状态)
        _act_mt_, _t_intel_mt_ = zip(*results)

        # ---- Step 3: 合并动作并回传内部状态 ----
        for t_name, t_members, _act_, _t_intel_, t_index in zip(self.t_name, self.t_member_list, _act_mt_, _t_intel_mt_, range(self.n_t)):
            # 将该队伍动作追加到总动作列表
            actions_list = self._append_act_to_list(_act_, actions_list, t_members)
            # 处理内部状态回传（仅处理以下划线开头且结尾的键）
            if _t_intel_ is None: continue
            for key in _t_intel_:
                if key.startswith('_') and key.endswith('_'): 
                    self._update_runner(runner_info, runner_info['ENV-PAUSE'], t_name, key, _t_intel_[key])
        pass

        # ---- Step 4: 转置动作维度 ----
        # 从 [n_agent(或队伍), n_thread] → [n_thread, n_agent(或队伍)]
        actions_list = np.swapaxes(np.array(actions_list, dtype=np.double), 0, 1) 

        # ---- Step 5: align_episode 模式下暂停线程强制 NaN 动作 ----
        ENV_PAUSE = runner_info['ENV-PAUSE']
        if ENV_PAUSE.any() and self.align_episode: actions_list[ENV_PAUSE,:] = np.nan
        return actions_list, runner_info

    def before_terminate(self, runner_info):
        """
        终止前处理：确保各队伍状态已正确拆分（预留接口）。
        """
        for t_name, t_members, t_index in zip(self.t_name, self.t_member_list, range(self.n_t)):
            self._split_intel(runner_info, t_members, t_name, t_index)


    def _update_runner(self, runner_info, ENV_PAUSE, t_name, key, content):
        """
        将算法的内部状态回传到 runner_info。

        若该状态已存在且长度匹配线程数，且存在暂停线程，则只更新运行中线程的部分。

        Args:
            runner_info: 环境状态快照（被修改）
            ENV_PAUSE:   暂停线程掩码
            t_name:      队伍名
            key:         状态键
            content:     状态值
        """
        u_key = t_name+key   # 用队伍名+键 避免队伍间冲突
        if (u_key in runner_info) and hasattr(content, '__len__') and \
                len(content)==self.n_thread and ENV_PAUSE.any():
            # 部分更新：只更新运行中的线程
            runner_info[u_key][~ENV_PAUSE] = content[~ENV_PAUSE]
            return
        runner_info[u_key] = content   # 整体更新
        return

    # seperate observation between teams
    def _split_intel(self, runner_info, t_members, t_name, t_index):
        """
        按队伍拆分全局信息（观测/奖励/团队信息/终止观测）。

        Args:
            runner_info: 环境状态快照
            t_members:   该队伍的成员 ID 列表
            t_name:      队伍名
            t_index:     队伍索引

        Returns:
            t_intel_basic: 该队伍的子状态字典
        """
        # RUNNING = ~runner_info['ENV-PAUSE']
        Team_Info = None
        ter_obs_echo = None
        # ---- Step 1: 加载团队信息与终止观测 ----
        if runner_info['Latest-Team-Info'] is not None:
            assert isinstance(runner_info['Latest-Team-Info'][0], dict)
            Team_Info = runner_info['Latest-Team-Info']
            # 若某线程刚结束（Env-Suffered-Reset），提取其终止观测（obs-echo）
            ter_obs_echo = np.array([None for _ in range(self.n_thread)], dtype=object)
            for thread_idx, done in enumerate(runner_info['Env-Suffered-Reset']):
                if done and ('obs-echo' in Team_Info[thread_idx]):
                    ter_obs_echo[thread_idx] = self.__split_obs_thread(Team_Info[thread_idx]['obs-echo'], t_index)

        # 去除 obs-echo（避免传给算法的信息冗余）
        Team_Info_Downstream = copy.deepcopy(Team_Info)
        for i in range(len(Team_Info_Downstream)):
            if 'obs-echo' in Team_Info_Downstream[i]:
                Team_Info_Downstream[i].pop('obs-echo')

        # ---- Step 2: 拆分观测、奖励 ----
        o = self.__split_obs(runner_info['Latest-Obs'], t_index)
        reward = runner_info['Latest-Reward']

        # ---- Step 3: 组装队伍子状态 ----
        t_intel_basic = {
            'Team_Name':            t_name,
            'Latest-Obs':           o, 
            'Latest-Team-Info':     Team_Info_Downstream,
            'Env-Suffered-Reset':   runner_info['Env-Suffered-Reset'],
            'Terminal-Obs-Echo':    ter_obs_echo, 
            'ENV-PAUSE':            runner_info['ENV-PAUSE'],
            'Test-Flag':            runner_info['Test-Flag'],
            'Latest-Reward':        reward[:, t_members] if not self.RewardAsUnity else reward[:, t_index],
            'Current-Obs-Step':     runner_info['Current-Obs-Step']
        }

        # ---- Step 4: 处理算法 hook 回调 ----
        key = f'{t_name}_hook_'
        if (key in runner_info) and (runner_info[key] is not None):
            t_intel_basic['_hook_'] = runner_info[key]
            self.deal_with_hook(t_intel_basic['_hook_'], t_intel_basic, t_index)   # 立即处理 hook
            runner_info[key] = None          # 清除已处理的 hook
            t_intel_basic['_hook_'] = None   # 从子状态移除 hook
            t_intel_basic.pop('_hook_')

        # t_intel_basic = self.filter_running(t_intel_basic, RUNNING)
        return t_intel_basic

    def _append_act_to_list(self, _act_, actions_list, t_members):
        """
        将某队伍的动作追加到总动作列表。

        Args:
            _act_: 该队伍动作
            actions_list: 总动作列表（被修改）
            t_members: 该队伍成员 ID

        Returns:
            actions_list: 更新后的总动作列表
        """
        if not self.legacy_act_order: _act_ = np.swapaxes(_act_, 0, 1)   # 新版顺序需转置
        assert _act_.shape[0]==len(t_members), ('number of actions differs number of agents!')
        # ActAsUnity 模式下整体追加，否则逐个 extend
        append_op = actions_list.append if self.ActAsUnity else actions_list.extend
        append_op(_act_)
        return actions_list

    def deal_with_hook(self, hook, t_intel_basic, t_index):
        """
        处理算法留下的 hook 回调。

        用 reward/done/info 等作为参数调用 hook，
        使算法能在收到奖励后完成轨迹收集等后续工作。

        Args:
            hook: 回调函数或 'call_hook_deligate' 标记
            t_intel_basic: 队伍子状态
            t_index: 队伍索引
        """
        # 组装回调参数
        arg = { 'reward':t_intel_basic['Latest-Reward'], 
                'done': t_intel_basic['Env-Suffered-Reset'],
                'info': t_intel_basic['Latest-Team-Info'],
                'Latest-Obs':t_intel_basic['Latest-Obs'],
                'Terminal-Obs-Echo': t_intel_basic['Terminal-Obs-Echo'],
        }
        if hook == 'call_hook_deligate':
            # 跨进程 hook：委托到算法进程执行 call_hook_deligate
            self.alg_parallel_exe.exec_target(
                name='alg_parallel_exe', 
                dowhat='call_hook_deligate', 
                args_list=[arg],
                index_list=[t_index],   # 只作用于指定队伍进程
                ensure_safe=True
            )
        else:
            # 同进程 hook：直接调用
            hook(arg)

    def notify_teams(self, message, **kargs):
        """
        向所有队伍广播一条通知（如测试结束的 win_rate）。

        调用各算法的 on_notify 回调（若存在）。

        Args:
            message: 通知内容
            **kargs: 附加参数（如 win_rate / mean_reward）
        """
        for algo_fdn in self.algo_foundations:
            if (not hasattr(algo_fdn, 'on_notify')) or (not callable(algo_fdn.on_notify)): continue
            algo_fdn.on_notify(message, **kargs)

    def __split_obs(self, obs, t_index):
        """
        按队伍拆分观测（主观测）。

        Args:
            obs: 全局观测 [n_thread, n_team/n_agent, coredim]
            t_index: 队伍索引

        Returns:
            o: 该队伍的观测切片
        """
        # obs [n_thread, n_team/n_agent, coredim]
        if obs[0] is None:
            o = None
        elif self.ObsAsUnity:
            o = obs[:, t_index]   # 统一观测模式：按队伍索引取
        else:   # in most cases  常规模式：按成员 ID 列表取
            o = obs[:, self.t_member_list[t_index]]
        return o

    def __split_obs_thread(self, obs, t_index):
        """
        按队伍拆分观测（单线程终止观测）。

        Args:
            obs: 单线程终止观测 [n_team/n_agent, coredim]
            t_index: 队伍索引

        Returns:
            o: 该队伍的终止观测切片
        """
        # obs [n_thread, n_team/n_agent, coredim]
        if self.ObsAsUnity:
            o = obs[t_index]
        else:   # in most cases
            o = obs[self.t_member_list[t_index]]
        return o
