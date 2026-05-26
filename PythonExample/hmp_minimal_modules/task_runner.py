"""
    描述：HMP 任务运行器，协调环境和算法的交互
    读代码前请注意：
    一般来说，HMP 任务运行器有两种工作模式：
        self.align_episode = False: 线程在终止状态时立即重启，线程之间不互相等待
        self.align_episode = True: 线程在终止状态时暂停，等待所有线程结束后再一起重置
"""

import time, os
import numpy as np
from UTIL.colorful import *
from UTIL.exp_helper import upload_exp
from config import GlobalConfig as cfg
from MISSION.env_router import make_parallel_envs
class Runner(object):
    def __init__(self, process_pool):
        self.process_pool = process_pool
        self.envs = make_parallel_envs(process_pool)          # 并行环境启动
        self.mcv = self.get_a_logger(cfg.note)                # 多智能体静默日志桥接激活
        if cfg.mt_parallel: from multi_team_parallel import MMPlatform  # 并行决策过程
        else:               from multi_team          import MMPlatform
        self.platform_controller = MMPlatform(self.mcv, self.envs)  # 阻止队伍间信息访问
        self.info_runner = {}                                       # 实时 obs、reward、info 等信息的字典
        self.n_agent  =  sum(cfg.ScenarioConfig.N_AGENT_EACH_TEAM)
        self.n_team  =   len(cfg.ScenarioConfig.N_AGENT_EACH_TEAM)
        # 请指定：环境是否给出每个队伍（而非每个智能体）的奖励？
        self.RewardAsUnity = False  
        if hasattr(cfg.ScenarioConfig, 'RewardAsUnity'):
            self.RewardAsUnity = cfg.ScenarioConfig.RewardAsUnity
        # 让测试环境休眠（未使用时）以节省内存？
        self.test_env_sleepy = False
        if hasattr(cfg.ScenarioConfig, 'CanTurnOff'):
            self.test_env_sleepy = cfg.ScenarioConfig.CanTurnOff
        self.n_thread = cfg.num_threads
        self.n_frame =  cfg.n_parallel_frame
        self.note =     cfg.note   # 实验备注
        self.hb_on =    cfg.heartbeat_on and stdout.isatty()    # 显示环境步进心跳
        self.current_n_frame = 0
        self.current_n_episode = 0
        self.max_n_episode = cfg.max_n_episode
        # 关注智能体的奖励监控
        self.train_time_testing = cfg.train_time_testing
        self.test_interval = cfg.test_interval
        self.test_only = cfg.test_only
        self.align_episode = cfg.align_episode
        self._exit_early_ = False
        self._init_interested_agent_logging() 

    # -------------------------------------------------------------------------
    # ------------------------------ 主循环 ---------------------------------
    # -------------------------------------------------------------------------
    def run(self):
        """
        HMP 的核心仿真主循环 —— 每一帧（frame）的执行流程如下：

        ┌─────────────────────────────────────────────────────────────────────┐
        │                        单帧执行流程图                                 │
        │                                                                     │
        │   ┌──────────┐    actions_list     ┌──────────┐   obs,reward,done  │
        │   │ Algorithm │ ─────────────────► │  Env(s)  │ ◄────────────────  │
        │   │ (算法侧)  │                    │ (环境侧)  │                     │
        │   │          │ ◄───────────────── │          │                     │
        │   │ obs,info │    更新后的状态      │ reward,  │                     │
        │   └──────────┘                    │ done,info│                     │
        │                                   └──────────┘                     │
        │                                        │                           │
        │                                   update_runner()                  │
        │                                   （状态更新 & 回合管理）           │
        └─────────────────────────────────────────────────────────────────────┘

        关键概念说明：
            - frame (帧)：所有并行环境各执行一步，称为一帧。总共运行 n_frame 帧。
            - episode (回合)：单个环境从 reset 到 done 为一个回合。
              当 align_episode=True 时，每帧内所有线程同步开始和结束。
              当 align_episode=False 时，每个线程独立运行，完成后立即重置。
            - thread (线程)：对应一个并行环境实例，共 num_threads 个。
            - info_runner：全局状态字典，在各组件间传递观测、奖励、完成标志等信息。
        """
        # ===== 初始化阶段 =====
        # self.info_runner 中所有项的形状：(n_thread, n_agent/n_team, ...)
        # 初始化包括：设置 Test-Flag、清空历史奖励列表、首次 reset 环境、初始化各项状态数组等
        self.init_runner()

        # 记录起始时间，用于计算 FPS（每秒帧数）
        tic = time.time()

        # ===== 主循环：逐帧驱动仿真 =====
        # 循环次数 = n_parallel_frame (默认 5,000,000 帧)
        # 每次循环 = 所有并行环境各走一步 = 一帧
        for cnt in range(self.n_frame):

            # ═════════════ 第1行：决策阶段（Algorithm）═════════════
            # 将当前状态 info_runner 传给 platform_controller（多队伍平台控制器）
            # 控制器内部会将 obs 分发给各队的算法，算法返回 actions_list（动作列表）
            # 同时控制器负责：
            #   1. 阻塞队伍间的信息访问（防止作弊，如红队不能看到蓝队内部状态）
            #   2. 处理算法内部的状态回传（如 RNN 隐藏状态在回合间传递）
            # 返回值：
            #   actions_list → 形状 (n_thread, n_agent, action_dim)，每个智能体的动作
            #   info_runner → 更新后的全局状态（可能包含算法写入的额外信息）
            actions_list, self.info_runner = self.platform_controller.act(self.info_runner)

            # ═════════════ 第2行：环境步进阶段（MISSION）═════════════
            # 将动作发送给所有并行环境（通过 SmartPool 跨进程调用 env.step()）
            # 环境根据动作推进一个时间步，返回：
            #   obs    → 下一时刻的观测（传给算法作为下一步输入）
            #   reward → 本步获得的奖励（用于训练策略网络）
            #   done   → 各线程是否结束的布尔掩码 (n_thread,)
            #   info   → 额外信息字典（胜负结果、队伍排名等）
            #
            # 特殊情况（align_episode=True 时）：
            #   已完成的线程会被标记 ENV-PAUSE=True，
            #   其对应的 action 会被替换为 NaN，
            #   使这些环境"冻结"——仍然 step 但状态不改变，
            #   直到所有线程都完成后再统一 reset 重启
            obs, reward, done, info = self.envs.step(actions_list)

            # ═════════════ 第3行：状态更新阶段═════════════
            # 核心职责：
            #   1. 将新的 obs/reward/info 写入 info_runner，供下一帧使用
            #   2. 检测哪些线程到达了 done（回合终点）
            #   3. 对完成的线程：累加帧数、记录回合总奖励、更新胜率统计
            #   4. 如果 align_episode=True：暂停已完成的线程等待其他线程对齐
            #   5. 如果所有线程都完成了且对齐模式开启：统一取消暂停，全部重启
            #   6. 定期触发关注智能体的奖励报告（每隔 report_interval 回合）
            #   7. 定期启动测试运行（每隔 test_interval 回合），用当前策略进行纯评估
            #   8. 如果累计回合数超过 max_n_episode：设置提前退出标志
            self.info_runner = self.update_runner(done, obs, reward, info)

            # 计算 FPS 并显示心跳动画
            toc = time.time(); dt = toc-tic; tic = toc
            if self.hb_on: print('\r [task runner]: FPS %d, episode steping %s       '%(
                self.get_fps(dt), self.heartbeat()), end='', flush=True)

            # 提前退出检查（由 update_runner 在达到最大回合数时设置）
            if self._exit_early_: print('exit_early'); break
        # 主循环结束，所有帧已跑完或被提前终止
        return

    def init_runner(self):
        """
        初始化训练模式的状态字典 info_runner。

        此方法在 run() 的主循环开始前调用一次，负责：
          1. 设置运行模式标志（训练 vs 测试）
          2. 清空历史统计列表（奖励、胜率、排名）
          3. 首次重置所有并行环境，获取初始观测
          4. 初始化所有状态追踪数组

        ┌─────────────────────────────────────────────────────────────────┐
        │              info_runner 字典结构一览                             │
        ├──────────────────────┬──────────────────────────────────────────┤
        │ 键名                  │ 形状 / 类型 / 用途                       │
        ├──────────────────────┼──────────────────────────────────────────┤
        │ Test-Flag            │ bool, True=测试模式, False=训练模式       │
        │ Recent-Reward-Sum    │ list, 累积的回合总奖励（用于定期报告）     │
        │ Recent-Win           │ list, 累积的胜负结果 (0/1)                │
        │ Recent-Team-Ranking  │ list, 累积的多队伍排名                    │
        │ Latest-Obs           │ (n_thread, n_agent, obs_dim) 最新观测     │
        │ Latest-Team-Info     │ (n_thread,) 最新环境附加信息字典          │
        │ Env-Suffered-Reset   │ (n_thread,) bool, 该线程本轮是否已完成reset│
        │ ENV-PAUSE            │ (n_thread,) bool, 该线程是否被暂停(对齐用)│
        │ Current-Obs-Step     │ (n_thread,) int, 当前回合内已执行的步数   │
        │ Latest-Reward        │ (n_thread, n_agent/team) 最新单步奖励     │
        │ Latest-Reward-Sum    │ (n_thread, n_agent/team) 回合累积奖励      │
        │ Thread-Episode-Cnt   │ (n_thread,) int, 每个线程完成的回合总数   │
        └──────────────────────┴──────────────────────────────────────────┘
        """
        # ===== 运行模式标记 =====
        # 告诉算法侧当前是否为"纯测试"模式。
        # test_only=True 时，算法不应更新策略网络参数，只做推理评估
        self.info_runner['Test-Flag'] = self.test_only

        # ===== 历史统计列表（每个 report_interval 周期清空一次）=====
        # Recent-Reward-Sum: 存储最近一个报告周期内每个完成回合的总奖励
        self.info_runner['Recent-Reward-Sum'] = []
        # Recent-Win: 存储最近一个报告周期内每个回合的胜负结果 (1=胜, 0=负)
        self.info_runner['Recent-Win'] = []
        # Recent-Team-Ranking: 存储多队伍场景下每队的排名（仅多队伍时有值）
        self.info_runner['Recent-Team-Ranking'] = []

        # ===== 首次环境重置 =====
        # 对所有并行环境调用 reset()，获取初始观测状态
        # 返回值可能是元组 (obs, team_info) 或仅 obs，取决于具体任务实现
        obs_info = self.envs.reset()
        self.info_runner['Latest-Obs'], self.info_runner['Latest-Team-Info'] = obs_info if isinstance(obs_info, tuple) else (obs_info, None)

        # ===== 线程生命周期追踪 =====
        # Env-Suffered-Reset: 标记该线程在本轮对齐周期中是否已经完成了 done→reset。
        #   初始值全为 True，因为 reset() 后所有环境都是"刚重置"状态。
        #   在 update_runner() 中，每当检测到 done 时会先检查此标记，
        #   如果已经是 True 说明上次的 reset 还没被处理过（首次进入）。
        self.info_runner['Env-Suffered-Reset'] = np.array([True for _ in range(self.n_thread)])

        # ENV-PAUSE: 控制线程暂停/运行的开关（仅在 align_episode=True 时生效）。
        #   False = 正常运行中；True = 已暂停，等待其他线程完成。
        #   当 align_episode=True 且某线程到达 done 时，会被设为 True，
        #   直到所有线程都暂停后统一全部设为 False 重启。
        self.info_runner['ENV-PAUSE']          = np.array([False for _ in range(self.n_thread)])

        # Current-Obs-Step: 记录当前回合内每个线程已经执行了多少步（即 episode length）。
        #   当线程 done 并 reset 后归零。用于计算平均回合长度。
        self.info_runner['Current-Obs-Step']   = np.array([0 for _ in range(self.n_thread)])

        # ===== 奖励追踪数组 =====
        # Latest-Reward: 存储**最新一步**的即时奖励（每帧覆盖更新）
        # Latest-Reward-Sum: 存储**当前回合内的累计奖励**（每步累加，done后归零）
        self.info_runner['Latest-Reward']      = np.zeros(shape=(self.n_thread, self.n_agent))
        self.info_runner['Latest-Reward-Sum']  = np.zeros(shape=(self.n_thread, self.n_agent))

        # Thread-Episode-Cnt: 记录每个线程累计完成了多少个完整的回合（只增不减）
        self.info_runner['Thread-Episode-Cnt'] = np.array([0 for _ in range(self.n_thread)])

        # ===== RewardAsUnity 特殊处理 =====
        # 当环境按队伍（而非单个智能体）给出奖励时，奖励数组的第二维是 n_team 而非 n_agent
        if self.RewardAsUnity:
            self.info_runner['Latest-Reward']  = np.zeros(shape=(self.n_thread, self.n_team))
            self.info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_team))
        return

    def update_runner(self, done, obs, reward, info):
        """
        训练模式下的状态更新器 —— 每帧调用一次，是 Runner 的核心状态管理函数。

        职责概览：
          ① 将新数据写入 info_runner（obs/reward/info）
          ② 累加步数和奖励
          ③ 检测 done（回合结束），执行回合收尾统计
          ④ 管理 align_episode 对齐逻辑（暂停/重启线程）
          ⑤ 触发定期奖励报告 & 测试运行
          ⑥ 检查是否达到最大回合数以提前退出

        参数说明：
          done   → (n_thread, ) 布尔数组/布尔数组数组，每个线程是否到达终止状态。
                   注意：done[i] 可能本身是一个数组（多智能体各自独立 done），
                   需要用 .all() 判断整个线程是否所有智能体都 done。
          obs    → (n_thread, ...) 新观测数据
          reward → (n_thread, n_agent 或 n_team) 本步奖励
          info   → (n_thread,) dict 或 None，环境附加信息

        返回：更新后的 info_runner 字典

        ┌──────────────────────────────────────────────────────────────┐
        │                    单帧更新流程图                             │
        │                                                              │
        │  输入: (done, obs, reward, info)                             │
        │     │                                                        │
        │     ▼                                                        │
        │  ╔═══════════════════════════════════╗                      │
        │  ║  Phase 1: 数据写入（仅活跃线程）   ║                      │
        │  ║  - 用 ENV-PAUSE 掩码 R 过滤       ║                      │
        │  ║  - 写入 Latest-Obs/Team-Info/Reward║                     │
        │  ║  - 累加 Reward-Sum 和 Step 计数   ║                      │
        │  ╚══════════════════╤═════════════════╝                      │
        │                      ▼                                        │
        │  ╔═══════════════════════════════════╗                      │
        │  ║  Phase 2: 逐线程检测 done         ║                      │
        │  ║  for i in range(n_thread):        ║                      │
        │  ║    ├─ 未done / 已暂停 → skip      ║                      │
        │  ║    └─ 首次检测到 done:            ║                      │
        │  ║       ├─ 累计全局帧数&回合计数     ║                      │
        │  ║       ├─ 记录回合总奖励到历史列表  ║                      │
        │  ║       ├─ 记录胜/负 & 排名         ║                      │
        │  ║       ├─ 归零回合级计数器          ║                      │
        │  ║       ├─ [对齐模式] 标记暂停       ║                      │
        │  ║       ├─ [定期] 触发奖励报告       ║                      │
        │  ║       └─ [定期] 启动测试运行       ║                      │
        │  ╚══════════════════╤═════════════════╝                      │
        │                      ▼                                        │
        │  ╔═══════════════════════════════════╗                      │
        │  ║  Phase 3: 全局同步检查             ║                      │
        │  ║  - 所有线程暂停? → 全部取消暂停    ║  ← align_episode 重启│
        │  ║  - 回合数超限?  → 设置退出标志     ║                      │
        │  ╚══════════════════╤═════════════════╝                      │
        │                      ▼                                        │
        │              返回 info_runner                                │
        └──────────────────────────────────────────────────────────────┘
        """

        # ===== Phase 1: 数据写入 =====
        # P = 暂停掩码（True 表示该线程已暂停），R = 运行掩码（True 表示该线程活跃）
        # 只有活跃的线程才需要写入新数据；已暂停的线程保持原状态不变
        P = self.info_runner['ENV-PAUSE']
        R = ~P  # 取反：非暂停 = 活跃

        assert info is not None

        # 首次调用时 Latest-Team-Info 可能为 None（初始化时设为 None），
        # 此时直接用第一次收到的 info 填充
        if self.info_runner['Latest-Team-Info'] is None:
            self.info_runner['Latest-Team-Info'] = info

        # 仅向活跃线程写入最新观测、环境信息、即时奖励
        self.info_runner['Latest-Obs'][R] = obs[R]
        self.info_runner['Latest-Team-Info'][R] = info[R]
        self.info_runner['Latest-Reward'][R] = reward[R]
        # 注意：reward 形状取决于 RewardAsUnity 设置：
        #   False → (n_thread, n_agent) 每个智能体独立奖励
        #   True  → (n_thread, n_team)   按队伍聚合的统一奖励

        # 累加当前回合的总奖励（每步叠加）
        self.info_runner['Latest-Reward-Sum'][R] += reward[R]

        # 当前回合步数 +1（用于追踪每个 episode 的长度）
        self.info_runner['Current-Obs-Step'][R] += 1

        # ===== Phase 2: 逐线程检测 done 并处理回合结束 =====
        for i in range(self.n_thread):
            # 更新 done 状态：
            # done[i].all() — 因为一个线程内可能包含多个智能体，
            # 只有当该线程内**所有**智能体都 done 时，才算这个线程结束了当前回合
            self.info_runner['Env-Suffered-Reset'][i] = done[i].all()

            # --- 跳过条件 ---
            # 条件1: P[i]=True → 该线程已经处于暂停状态（上轮已处理过done），无需重复处理
            # 条件2: done非全True → 该线程尚未到达回合终点，继续正常运行
            if P[i] or (not self.info_runner['Env-Suffered-Reset'][i]): continue

            # === 到达这里说明：线程 i 在本帧首次检测到 done（回合刚结束）===

            # ---- 统计全局进度 ----
            # current_n_frame: 累计总帧数 += 该回合的步数
            self.current_n_frame += self.info_runner['Current-Obs-Step'][i]
            # current_n_episode: 累计总回合数 +1
            self.current_n_episode += 1

            # ---- 记录本轮回合的历史统计数据 ----
            # 将该线程的本回合总奖励追加到历史列表（供定期报告使用）
            self.info_runner['Recent-Reward-Sum'].append(self.info_runner['Latest-Reward-Sum'][i].copy())

            # 提取该线程的环境终结信息字典（含胜负、排名等）
            term_info = self.info_runner['Latest-Team-Info'][i]

            # 记录胜负结果：
            # 如果 info 中有 'win' 字段且为 True，记为 win=1（胜）；否则 win=0（负）
            # 单队伍场景下通常使用此字段判断训练目标是否达成
            win = 1 if 'win' in term_info and term_info['win']==True else 0
            self.info_runner['Recent-Win'].append(win)

            # 多队伍场景下记录排名：
            # team_ranking 是一个数组，表示各队在本回合中的最终名次
            # 例如 [0, 1] 表示 队伍0第一名，队伍1第二名
            if 'team_ranking' in term_info:
                self.info_runner['Recent-Team-Ranking'].append(term_info['team_ranking'].copy())

            # ---- 回合级计数器归零 ----（准备开始新的回合）
            self.info_runner['Latest-Reward-Sum'][i] = 0
            self.info_runner['Current-Obs-Step'][i] = 0
            # 线程自身的累计完成回合数 +1（只增不减，用于测试时计算 num_runs）
            self.info_runner['Thread-Episode-Cnt'][i] += 1

            # ---- align_episode 对齐机制 ----
            # 如果开启了回合对齐模式，将已完成线程标记为"暂停"
            # 暂停后该线程在后续帧中不再更新数据（Phase 1 的掩码 R 会过滤掉它），
            # 直到所有线程都完成后统一取消暂停
            if self.align_episode:
                self.info_runner['ENV-PAUSE'][i] = True

            # ---- 定期触发：关注智能体的奖励报告 ----
            # 每隔 report_interval（默认=num_threads）个回合报告一次：
            #   - 各队平均回合奖励
            #   - 历史最高奖励
            #   - 胜率或排名第一的比例
            #   报告完后清空历史列表，开始新一轮收集
            if self.current_n_episode % self.report_interval == 0:
                self._checkout_interested_agents(self.info_runner)
                self.info_runner['Recent-Reward-Sum'] = []
                self.info_runner['Recent-Win'] = []
                self.info_runner['Recent-Team-Ranking'] = []

            # ---- 定期触发：启动一轮测试运行 ----
            # 条件同时满足时触发：
            #   1. train_time_testing=True （配置允许在训练中穿插测试）
            #   2. test_only=False           （不是纯测试模式）
            #   3. 当前回合数 % test_interval == 0 （到了测试周期）
            #
            # 测试流程：
            #   1. before_terminate() → 通知算法保存当前策略快照（如冻结 BN 层等）
            #   2. start_a_test_run()  → 用独立的测试环境跑 test_epoch 个回合
            #   3. 测试结束后结果会通知给算法侧（用于调整学习率等）
            if self.train_time_testing and (not self.test_only) and (self.current_n_episode % self.test_interval == 0):
                self.platform_controller.before_terminate(self.info_runner)
                self.start_a_test_run()

        # ===== Phase 3: 全局同步检查 =====
        # 对齐模式下：当且仅当所有线程都已暂停（ENV-PAUSE 全为 True），
        # 说明这一轮对齐周期结束了，统一将所有线程取消暂停（全部设为 False）
        # 下一帧时所有线程将从 reset 后的新状态同步开始新回合
        if self.align_episode and self.info_runner['ENV-PAUSE'].all():
            self.info_runner['ENV-PAUSE'][:] = False

        # ===== 终止条件检查 =====
        # 当累计完成的回合数超过配置的最大值时，设置 _exit_early_ 标志
        # 主循环 run() 会在下一帧检测到此标志并 break 退出
        if self.current_n_episode >= self.max_n_episode:
            self._exit_early_ = True

        return self.info_runner




    # ------------------------------------------------------------------------------------------------------------------------------------------
    # -------------------------- 关于测试运行流程，几乎是上述代码的镜像 ----------------------------
    # ------------------------------------------------------------------------------------------------------------------------------------------
    # -- 我知道下面这些代码可以和上面合并以简化 --
    # -- 但我决定不合并，以便更容易阅读和调试 --
    if cfg.train_time_testing:
        def start_a_test_run(self):
            print靛('\r[task runner]: test run started!')
            self.init_test_runner()
            # 循环直到所有环境完成
            assert cfg.test_epoch%self.n_thread == 0, ('please set test_epoch as (n_thread * N)!')
            num_runs = cfg.test_epoch // self.n_thread
            print靛('\r[task run]: 测试运行将执行 %d 回合'%cfg.test_epoch)
            while True:
                actions_list, self.test_info_runner = self.platform_controller.act(self.test_info_runner)
                obs, reward, done, info = self.test_envs.step(actions_list)
                self.test_info_runner = self.update_test_runner(done, obs, reward, info)
                if self.hb_on: print('\r [task runner]: testing %s  '%self.heartbeat(
                    style=3, beat=self.test_info_runner['Current-Obs-Step']), end='', flush=True)
                # 如果测试运行到达终点，记录奖励和胜率：
                if (self.test_info_runner['Thread-Episode-Cnt']>=num_runs).all():
                    # 获取平均奖励
                    t_win_rates, t_rewards = self._checkout_interested_agents(self.test_info_runner, testing=True)
                    self.platform_controller.before_terminate(self.test_info_runner)
                    self.platform_controller.notify_teams('test done', win_rate=t_win_rates, mean_reward=t_rewards)
                    # 关闭所有测试环境
                    if self.test_env_sleepy: self.test_envs.sleep()
                    return

        def init_test_runner(self):
            """
            初始化测试模式的状态字典 test_info_runner。

            与 init_runner() 的区别：
              - 使用独立的 test_envs（测试专用环境实例），不影响训练环境
              - 使用独立的 test_info_runner 字典，不污染训练状态
              - Test-Flag = True（告诉算法侧：现在是纯评估模式，不要更新策略）
              - 不包含定期报告和测试触发逻辑（这些由 start_a_test_run 统一管理）
              - 缺少 Env-Suffered-Reset 初始设为 True 的语义（测试环境中 done 后自动 reset）

            调用时机：每次 start_a_test_run() 开头调用，确保每次测试都从干净状态开始
            """
            # ===== 测试环境的懒初始化 =====
            # 首次进入测试时创建独立的并行环境池，标记为 'test'
            # 之后复用同一份测试环境（避免重复创建的开销）
            if not hasattr(self, 'test_envs'):
                self.test_envs = make_parallel_envs(self.process_pool, marker='test')

            # ===== 初始化测试专用的状态字典 =====
            self.test_info_runner = {}

            # ENV-PAUSE: 与训练模式相同，用于对齐控制
            self.test_info_runner['ENV-PAUSE'] = np.array([False for _ in range(self.n_thread)])

            # Test-Flag = True！这是与训练模式最关键的区别。
            # 算法侧检测到此标志后应：
            #   - 关闭梯度计算（torch.no_grad()）
            #   - 使用确定性策略（如 greedy 而非 epsilon-greedy）
            #   - 不更新网络参数
            self.test_info_runner['Test-Flag'] = True

            # 历史统计列表（测试结束时一次性清空并报告，不像训练模式那样周期性报告）
            self.test_info_runner['Recent-Win'] = []
            self.test_info_runner['Recent-Reward-Sum'] = []
            self.test_info_runner['Recent-Team-Ranking'] = []

            # 首次重置测试环境，获取初始观测
            test_obs_info = self.test_envs.reset()
            self.test_info_runner['Latest-Obs'], self.test_info_runner['Latest-Team-Info'] = test_obs_info if isinstance(test_obs_info, tuple) else (test_obs_info, None)

            # 以下数组含义同 init_runner()
            self.test_info_runner['Env-Suffered-Reset'] = np.array([True for _ in range(self.n_thread)])
            self.test_info_runner['Latest-Reward'] = np.zeros(shape=(self.n_thread, self.n_agent))
            self.test_info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_agent))
            self.test_info_runner['Current-Obs-Step'] = np.array([0 for _ in range(self.n_thread)])
            self.test_info_runner['Thread-Episode-Cnt'] = np.array([0 for _ in range(self.n_thread)])

            # RewardAsUnity 特殊处理（同训练模式）
            if self.RewardAsUnity:
                self.test_info_runner['Latest-Reward'] = np.zeros(shape=(self.n_thread, self.n_team))
                self.test_info_runner['Latest-Reward-Sum'] = np.zeros(shape=(self.n_thread, self.n_team))
            return
            
        def update_test_runner(self, done, obs, reward, info):
            """
            测试模式下的状态更新器 —— update_runner() 的测试版镜像。

            与 update_runner() 的核心差异（精简了以下功能）：

            ┌────────────────────────────┬───────────────────┬────────────────────┐
            │ 功能                       │ update_runner     │ update_test_runner │
            ├────────────────────────────┼───────────────────┼────────────────────┤
            │ 操作的目标字典             │ info_runner       │ test_info_runner   │
            │ 使用的环境实例             │ self.envs         │ self.test_envs     │
            │ 累计全局帧数 current_n_frame│ ✅ 有              │ ❌ 无（不影响训练） │
            │ 累计全局回合计数           │ ✅ 有              │ ❌ 无               │
            │ 定期奖励报告               │ ✅ 每N回合触发    │ ❌ 无（结束时统一报）│
            │ 触发嵌套测试运行          │ ✅ 有              │ ❌ 无（防止递归）   │
            │ 提前退出标志 _exit_early_   │ ✅ 有              │ ❌ 无               │
            │ align_episode 对齐重启      │ ✅ 有              │ ✅ 有（相同逻辑）   │
            │ 回合统计(奖励/胜负/排名)    │ ✅ 追加到列表      │ ✅ 追加到列表       │
            │ Thread-Episode-Cnt 计数     │ ✅ 有              │ ✅ 有（用于判断   │
            │                            │                   │    测试是否完成）   │
            └────────────────────────────┴───────────────────┴────────────────────┘

            参数和返回值：与 update_runner() 完全相同的语义
            """
            # ===== Phase 1: 数据写入（与训练模式完全一致，只是操作对象不同）=====
            P = self.test_info_runner['ENV-PAUSE']
            R = ~P
            assert info is not None
            if self.test_info_runner['Latest-Team-Info'] is None:
                self.test_info_runner['Latest-Team-Info'] = info
            self.test_info_runner['Latest-Obs'][R] = obs[R]
            self.test_info_runner['Latest-Team-Info'][R] = info[R]
            self.test_info_runner['Latest-Reward'][R] = reward[R]
            self.test_info_runner['Latest-Reward-Sum'][R] += reward[R]
            self.test_info_runner['Current-Obs-Step'][R] += 1

            # ===== Phase 2: 逐线程检测 done =====
            for i in range(self.n_thread):
                self.test_info_runner['Env-Suffered-Reset'][i] = done[i].all()
                # 跳过条件同 update_runner(): 已暂停 或 尚未done
                if P[i] or (not self.test_info_runner['Env-Suffered-Reset'][i]): continue

                # === 线程 i 本回合结束 ===
                # 注意：与 update_runner 不同，这里不累计全局帧数/回合计数，
                # 因为这是测试运行，不应影响训练进度的统计

                # 记录本回合总奖励到历史列表
                self.test_info_runner['Recent-Reward-Sum'].append(self.test_info_runner['Latest-Reward-Sum'][i].copy())

                # 归零回合级计数器
                self.test_info_runner['Latest-Reward-Sum'][i] = 0
                self.test_info_runner['Current-Obs-Step'][i] = 0
                self.test_info_runner['Thread-Episode-Cnt'][i] += 1

                # 记录胜/负 & 排名
                term_info = self.test_info_runner['Latest-Team-Info'][i]
                win = 1 if 'win' in term_info and term_info['win']==True else 0
                self.test_info_runner['Recent-Win'].append(win)
                if 'team_ranking' in term_info:
                    self.test_info_runner['Recent-Team-Ranking'].append(term_info['team_ranking'].copy())

                # 对齐模式下的暂停处理（同训练模式）
                if self.align_episode:
                    self.test_info_runner['ENV-PAUSE'][i] = True

            # ===== Phase 3: 全局同步检查 =====
            # 与训练模式完全一致的对齐重启逻辑
            if self.align_episode and self.test_info_runner['ENV-PAUSE'].all():
                self.test_info_runner['ENV-PAUSE'][:] = False

            return self.test_info_runner




    # -- 如果你非常关心运行你算法的智能体... --
    # -- 如果在算法层已建立监控，可以删除这些方法 --
    def _init_interested_agent_logging(self):
        self.report_interval = cfg.report_reward_interval
        self.interested_agents_uid = cfg.interested_agent_uid
        self.interested_team = cfg.interested_team
        self.top_rewards = None
        self.test_top_rewards = None
        return

    def _checkout_interested_agents(self, info_runner, testing=False):
        # (1). 记录平均奖励
        if not testing: self.mcv.rec(self.current_n_episode, 'time')
        prefix = 'test' if testing else ''
        recent_rewards = np.stack(info_runner['Recent-Reward-Sum'])
        mean_reward_each_team = []
        if self.RewardAsUnity:
            for interested_team in range(self.n_team):
                mean_reward_each_team.append(recent_rewards[:, interested_team].mean().copy())
        else:
            for interested_team in range(self.n_team):
                tean_agent_uid = cfg.ScenarioConfig.AGENT_ID_EACH_TEAM[interested_team]
                mean_reward_each_team.append(recent_rewards[:, tean_agent_uid].mean().copy())

        for team in range(self.n_team):
            self.mcv.rec(mean_reward_each_team[team], f'{prefix} reward of=team-{team}')

        # (2). 刷新历史最高奖励
        if not testing: 
            if self.top_rewards is None: self.top_rewards = mean_reward_each_team
            top_rewards_list_pointer = self.top_rewards
        else:
            if self.test_top_rewards is None: self.test_top_rewards = mean_reward_each_team
            top_rewards_list_pointer = self.test_top_rewards
        for team in range(self.n_team):
            if mean_reward_each_team[team] > top_rewards_list_pointer[team]:
                top_rewards_list_pointer[team] = mean_reward_each_team[team]
            self.mcv.rec(top_rewards_list_pointer[team], f'{prefix} top reward of=team-{team}')

        # (3). 记录胜率（单队伍）或排名率（多队伍）
        # for team in range(self.n_team):
        teams_ranking = info_runner['Recent-Team-Ranking']
        win_rate_each_team = [0]*self.n_team
        if len(teams_ranking)>0:
            for team in range(self.n_team):
                rank_itr_team = np.array(teams_ranking)[:, team]
                win_rate = (rank_itr_team==0).mean()  # 0 表示排名第一
                win_rate_each_team[team] = win_rate
                self.mcv.rec(win_rate, f'{prefix} top-rank ratio of=team-{team}')
        else:
            team = 0; assert self.n_team == 1, "There is only one team"
            win_rate_each_team[team] = np.array(info_runner['Recent-Win']).mean()
            win_rate = np.array(info_runner['Recent-Win']).mean()
            self.mcv.rec(win_rate, f'{prefix} win rate of=team-{team}')

        # 绘制图表
        self.mcv.rec_show()
        if testing: 
            print_info = ['\r[task runner]: 第 %d 回合的测试结果。'%(self.current_n_episode)]
        else:
            print_info = ['\r[task runner]: (%s) 完成 %d 回合，%d 帧。'%(self.note, self.current_n_episode, self.current_n_frame)]

        for team in range(self.n_team): 
            print_info.append(' | team-%d: win rate: %.3f, recent reward %.3f'%(team, win_rate_each_team[team], mean_reward_each_team[team]))
        print靛(''.join(print_info))
            
        return win_rate_each_team, mean_reward_each_team


    # -- 以下内容不重要 --
    # -- 你可以删除它或用 Tensorboard 替代 --
    @staticmethod
    def get_a_logger(note):
        from VISUALIZE.mcom import mcom
        logdir = cfg.logdir
        if cfg.activate_logger:
            mcv = mcom( path='%s/logger/'%logdir,
                        digit=16,
                        rapid_flush=True,
                        draw_mode=cfg.draw_mode,
                        tag='[task_runner.py]',
                        resume_mod=cfg.resume_mod)
            cfg.data_logger = mcv
        mcv.rec_init(color='b')
        return mcv

    def heartbeat(self, style=0, beat=None):
        # 默认 ⠁⠈⠐⠠⢀⡀⠄⠂
        width = os.get_terminal_size().columns
        if style==0: sym = ['⠁','⠈','⠐','⠠','⢀','⡀','⠄','⠂',]
        elif style==1: sym = ['◐ ','◓ ','◑ ','◒ ']
        elif style==2: sym = ['▁','▂','▃','▄','▅','▆','▇','█']
        elif style==3: sym = ['💐','🌷','🌸','🌹','🌺','🌻','🌼',]
        if beat is None: beat = self.info_runner['Current-Obs-Step']
        beat = beat % len(sym)
        beat = beat[:int(width*0.2)]
        beat.astype(int)
        beat = [sym[t] for t in beat]
        return ''.join(beat)

    
    def get_fps(self, dt):
        new_fps = int(self.n_thread/dt)
        if not hasattr(self, 'fps_smooth'):
            self.fps_smooth = new_fps
        else:
            self.fps_smooth = self.fps_smooth*0.98 + new_fps*0.02
        return int(self.fps_smooth)