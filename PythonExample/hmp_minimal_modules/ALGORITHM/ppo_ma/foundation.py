"""
    foundation.py — PPO-MAPPO 算法的核心胶水层（Glue Layer）
    
    ══════════════════════════════════════════════════════════════════════
    架构角色
    ══════════════════════════════════════════════════════════════════════
    
    ReinforceAlgorithmFoundation 是整个 PPO_MA 算法模块的"总指挥"，
    负责组装和协调所有子模块：
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                    ReinforceAlgorithmFoundation                  │
    │                     (本文件 — 总指挥)                             │
    │                                                                  │
    │   ┌──────────────┐  ┌────────────┐  ┌────────────────────┐      │
    │   │ ShellEnvWrapper│  │    Net     │  │   StagePlanner     │      │
    │   │ (环境壳)      │  │ (Actor-    │  │   (策略共振调度)    │      │
    │   │ 动作转换/历史  │  │  Critic)   │  │                    │      │
    │   │ 滚动/obs预处理│  │ 神经网络   │  │ 控制 yita 变化     │      │
    │   └──────┬───────┘  └─────┬──────┘  └──────────┬─────────┘      │
    │          │                │                      │               │
    │          ▼                ▼                      ▼               │
    │   ┌──────────────┐  ┌────────────┐  ┌────────────────────┐      │
    │   │     PPO       │  │BatchTrajMgr│  │   CCategorical     │      │
    │   │ (训练引擎)    │  │ (轨迹管理) │  │   (共振采样器)     │      │
    │   │ loss计算/更新  │  │ GAE return │  │ ε-greedy采样      │      │
    │   └──────────────┘  └────────────┘  └────────────────────┘      │
    └─────────────────────────────────────────────────────────────────┘
    
    ══════════════════════════════════════════════════════════════════════
    数据流（每个训练 step）
    ══════════════════════════════════════════════════════════════════════
    
    MMPlatform.act()
        │
        ▼
    ShellEnvWrapper.interact_with_env()           ← 本文件不直接调用，由 shell_env 中转
        │  - 历史滚动 (roll history)
        │  - obs 预处理 (dead agent → NaN)
        │  - 提取 avail_act
        ▼
    interact_with_env_genuine()                   ← ★ 本文件的核心入口
        │
        ▼
    action_making()                               ← ★ 决策核心
        │  - 读取 obs, avail_act, eprsn 标志
        │  - 调用 self.policy.act() → 得到 action, value, log_prob
        │  - 将结果存入 traj_framefrag
        │  - 注册 _hook_ 回调（等 reward 到达后触发 process_framedata）
        ▼
    返回 (action, StateRecall) 给 MMPlatform
        │
        ... （环境执行动作，返回 next_obs, reward, done）...
        │
        ▼
    hook 触发 → RLAlgorithmBase.traj_waiting_hook()
        │
        ▼
    process_framedata()                          ← 本文件
        │  - 合并 frame_data + reward/done
        │  - 计算 GAE return（在 trajectory.py 中）
        │  - 送入 BatchTrajManager
        ▼
    当轨迹池满 → PPO.train_on_traj()             ← ppo.py
        │  - 多 epoch 更新网络权重
        │
        ▼
    save_model()                                  ← 可选
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class AlgorithmConfig          ← 配置类（支持 jsonc 注入覆盖）
    
    辅助函数:
        str_array_to_num()         ← 字符串→数字映射工具
        itemgetter()                ← 字典多键提取器
    
    class ReinforceAlgorithmFoundation(RLAlgorithmBase)  ← 主类
        __init__()                 ← 组装所有子模块
        interact_with_env()        ← 接口方法（转发给 shell_env）
        interact_with_env_genuine()← 真正的决策入口
        action_making()            ★ 核心决策逻辑
        train()                    ← 训练触发判断
        save_model() / load_model()← 模型持久化
        process_framedata()        ← Rollout 数据处理
        mask_paused_env()          ← 暂停线程屏蔽
        _create_config_fly() / _config_on_the_fly()  ← 运行时配置热修改
"""

import os, time, torch, traceback, shutil
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import repeat_at
from ALGORITHM.common.rl_alg_base import RLAlgorithmBase


class AlgorithmConfig:
    '''
        AlgorithmConfig: PPO-MAPPO 的算法超参数配置
        
        ══════════════════════════════════════════════════════════
        配置注入机制
        ══════════════════════════════════════════════════════════
        这个类的类属性可以通过 jsonc 文件覆盖！
        
        使用方式: python main.py --cfg my_config.jsonc
        
        jsonc 文件中写:
        {
            "ALGORITHM": {
                "ppo_ma": {
                    "foundation": {
                        "lr": 0.0003,          // 覆盖默认的 1e-4
                        "ppo_epoch": 32,        // 覆盖默认的 16
                        ...
                    }
                }
            }
        }
        
        框架在启动时会自动将 jsonc 中的值合并到这个类上。
        这就是 "ConfigOnTheFly" 和 jsonc 注入的基础。
        
        (详见 UTIL/config_args.py 中的高级 trick 实现)
    '''

    # ====== PPO 基础超参数 ======
    gamma = 0.99              # 折扣因子：未来奖励的衰减率 (越接近1越看重长期收益)
    tau = 0.95                # GAE (Generalized Advantage Estimation) 的偏差-方差权衡参数
                              #   tau=1 → 完全 Monte Carlo（高方差无偏差）
                              #   tau=0 → 完全 TD(0)（低方差有偏差）
                              #   0.95 是常用折中值

    train_traj_needed = 512   # 每次训练需要的轨迹数量
                              #   收集满 512 条完整 episode 后才执行一次 PPO update
                              #   这个值越大，每次更新的数据越多，但收集时间越长

    TakeRewardAsUnity = False # 是否按队伍维度接收奖励（而非单个智能体）
    use_normalization = True  # 是否对输入观测做 BatchNorm/RunningNorm 归一化
    add_prob_loss = False     # 是否添加概率分布均匀性损失（防止策略退化为确定性）

    n_entity_placeholder = 10  # 占位符实体数量（Entity-Oriented 观测时使用）
                               #   用于固定观测张量中实体维度的 padding 大小

    load_checkpoint = False    # 是否加载预训练模型检查点
    load_specific_checkpoint = ''  # 检查点路径（空则用默认路径）

    # ====== PPO 特有超参数 ======
    clip_param = 0.2          # PPO clipping 参数 ε
                              #   限制策略更新幅度: ratio ∈ [1-ε, 1+ε]
                              #   防止一次更新破坏已学到的知识
    ppo_epoch = 16            # 每次 PPO update 的 epoch 数
                              #   对同一批数据重复使用 16 次来更新网络
                              #   越高 → 样本利用率越高，但过拟合风险越大
    n_pieces_batch_division = 1  # 将 batch 分成几块计算（GPU 显存不足时增大此值）

    value_loss_coef = 0.1     # value loss 在总 loss 中的权重系数
    entropy_coef = 0.05       # entropy bonus（熵正则）系数
                              #   鼓励探索，防止策略过早收敛到确定性
    max_grad_norm = 0.5       #梯度裁剪最大范数（防止梯度爆炸）
    lr = 1e-4                 # Adam 优化器学习率

    # ====== 高级功能开关 ======
    prevent_batchsize_oom = False  # 是否启用动态 batch size 缩放防 OOM
                                   #   当 GPU 显存不足时自动缩小 batch size

    gamma_in_reward_forwarding = False     # reward 前向传播时是否乘以 gamma
    gamma_in_reward_forwarding_value = 0.99  # 上述功能使用的 gamma 值

    net_hdim = 24            # 网络隐藏层维度
    dual_conc = True         # 是否使用双重拼接（特征工程相关）

    # ----- 以下为自动加载字段，不应手动修改 -----
    n_entity_placeholder = 'auto load, do not change'   # 由 ScenarioConfig 自动填充
    n_agent = 'auto load, do not change'                # 由初始化参数填充
    entity_distinct = 'auto load, do not change'        # 由观测格式推断

    ConfigOnTheFly = True    # 启用运行时配置热修改（通过 cmd_io.txt 文件）

    policy_resonance = False # 是否启用策略共振（Policy Resonance）功能
                             #   启用后会引入 StagePlanner + CCategorical

    use_avail_act = True     # 是否使用可用动作掩码（屏蔽不可行的动作）
    debug = False            # 调试模式


def str_array_to_num(str_arr):
    """
    字符串数组 → 数字数组映射。
    
    用于将离散的字符串标签映射为连续整数索引。
    
    示例:
        ['ship', 'waterdrop', 'ship', 'waterdrop'] → [0, 1, 0, 1]
    
    参数:
        str_arr → 字符串列表
    返回:
        out_arr → 整数列表（首次出现分配新ID，复用已有ID）
    """
    out_arr = []
    buffer = {}   # 缓存: {字符串: 已分配的数字}
    for str in str_arr:
        if str not in buffer:
            buffer[str] = len(buffer)  # 首次出现 → 分配新 ID
        out_arr.append(buffer[str])
    return out_arr


def itemgetter(*items):
    """
    多键字典提取器（与 operator.itemgetter 功能相同但更安全）。
    
    如果 key 不存在于字典中返回 None 而非抛出 KeyError。
    
    使用示例:
        getter = itemgetter('a', 'b', 'c')
        result = getter({'a': 1, 'c': 3})  # → (1, None, 3)
    """
    def g(obj): return tuple(obj[item] if item in obj else None for item in items)
    return g


class ReinforceAlgorithmFoundation(RLAlgorithmBase):
    """
    PPO-MAPPO 强化学习算法的顶层实现类。
    
    继承自 RLAlgorithmBase（继承链: AlgorithmBase → RLAlgorithmBase → 本类）
    
    生命周期:
        __init__(): 创建所有子组件（ShellEnv, Net, PPO, TrajManager, StagePlanner）
        
        每个 env step:
            interact_with_env()
              → shell_env.interact_with_env()  (历史滚动 + obs 预处理)
              → interact_with_env_genuine()
                → action_making()              (神经网络推理 + hook 注册)
                
        当 reward 到达时 (hook 触发):
            process_framedata()                (合并数据 + 送入轨迹池)
            
        当轨迹池满时:
            train()                            (触发 PPO 更新)
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """
        初始化 PPO 算法的所有组件。
        
        参数:
            n_agent  → 该队伍的智能体数量
            n_thread → 并行环境线程数 (= GlobalConfig.num_threads)
            space    → 环境空间信息 {'obs_space': ..., 'act_space': ...}
            mcv      → 日志桥接器（用于记录训练曲线/可视化）
            team     → 当前队伍索引
            
        组件创建顺序（依赖关系很重要!）:
            1. ShellEnvWrapper  ← 需要 n_agent, n_thread, space, team
            2. StagePlanner     ← 只需要 mcv
            3. Net (policy)     ← 需要 rawob_dim, n_action, stage_planner
            4. PPO (trainer)    ← 需要 policy, ppo_config, mcv
            5. BatchTrajManager ← 需要 n_env, traj_limit, trainer_hook
        """
        from .shell_env import ShellEnvWrapper, ActionConvertLegacy
        from .net import Net
        super().__init__(n_agent, n_thread, space, mcv, team)
        AlgorithmConfig.n_agent = n_agent

        # ========== 1. ShellEnv: 环境外壳 ==========
        # 负责将原始观测转换为 RL 友好格式:
        #   - dead agent 的 obs → NaN 替换
        #   - 历史观测滚动拼接（如果需要 RNN 输入）
        #   - 动作空间转换（离散 index ↔ UE4 动作元组）
        #   - 可用动作掩码提取
        self.shell_env = ShellEnvWrapper(n_agent, n_thread, space, mcv, self, AlgorithmConfig, GlobalConfig.ScenarioConfig, self.team)

        n_actions = len(self.shell_env.action_converter.dictionary_args)

        # 确定 input dimension（观测向量的长度）
        if self.ScenarioConfig.EntityOriented: 
            AlgorithmConfig.n_entity_placeholder = GlobalConfig.ScenarioConfig.obs_n_entity
            rawob_dim = self.ScenarioConfig.obs_vec_length
        else: 
            rawob_dim = space['obs_space']['obs_shape']

        # ========== 2. StagePlanner: 策略共振调度器 ==========
        # 控制策略共振的训练阶段切换（yita 从 0 渐增到 yita_max）
        from .stage_planner import StagePlanner
        self.stage_planner = StagePlanner(mcv=mcv)

        # ========== 3. Net: Actor-Critic 神经网络 ==========
        # 共享 encoder + 独立 actor head + 独立 critic head
        self.policy = Net(rawob_dim=rawob_dim, n_action=n_actions, stage_planner=self.stage_planner)
        self.policy = self.policy.to(self.device)

        # ========== 4. PPO Trainer & Trajectory Manager ==========
        # PPO: 负责 loss 计算和梯度更新
        from .ppo import PPO
        self.trainer = PPO(self.policy, ppo_config=AlgorithmConfig, mcv=mcv)
        
        # BatchTrajManager: 管理 rollout 数据收集、存储、GAE 计算、batch 构建
        from .trajectory import BatchTrajManager
        self.traj_manager = BatchTrajManager(
            n_env=n_thread, 
            traj_limit=int(GlobalConfig.ScenarioConfig.MaxEpisodeStep),
            trainer_hook=self.trainer.train_on_traj
        )
        self.stage_planner.trainer = self.trainer  # 让 StagePlanner 能控制 PPO 冻结

        # ========== 5. 校验与恢复 ==========
        self.check_reward_type(AlgorithmConfig)   # 确认 RewardAsUnity 配置正确
        self.load_model(AlgorithmConfig)          # 加载预训练模型（如配置了的话）

        # ========== 6. 运行时配置热修改 ==========
        if AlgorithmConfig.ConfigOnTheFly:
            self._create_config_fly()

    def action_making(self, StateRecall, test_mode):
        """
        ★ 核心决策方法 — 执行一次神经网络前向推理并产生动作
        
        这是每帧被调用的最内层函数，负责：
          1. 从 StateRecall 中提取观测、可用动作掩码、共振标志
          2. 调用 self.policy.act() 执行推理
          3. 将推理结果存入 traj_framefrag（部分数据暂存，等 reward 后合并）
          4. 注册 hook 回调（让 process_framedata 在 reward 到达后被调用）
        
        参数:
            StateRecall → 当前线程的状态字典，包含:
                           'obs'              : 当前观测
                           'threads_active_flag': 活跃线程掩码
                           'avail_act'        : 可用动作掩码
                           '_EpRsn_'          : Episode Resonance 标志
            test_mode   → 是否测试模式（True=贪婪选择，不添加探索噪声）
            
        返回:
            (action, StateRecall)
            action      → 形状 (n_thread, n_agent, 1) 的离散动作数组
            StateRecall → 已注册 hook 的状态字典
        """
        # 确保 hook 已被清理（上一帧应该已经消费掉了）
        assert ('_hook_' not in StateRecall)
        
        # ---- Step 1: 从状态字典中提取关键信息 ----
        obs, threads_active_flag, avail_act, eprsn = \
            itemgetter('obs', 'threads_active_flag', 'avail_act', '_EpRsn_')(StateRecall)
            
        assert obs is not None, ('Make sure obs is ok')
        assert len(obs) == sum(threads_active_flag), ('check batch size')
        if AlgorithmConfig.use_avail_act: assert avail_act is not None

        # 将Episode Resonance 标志广播到每个 agent 维度
        # eprsn shape: (n_thread,) → (n_thread, n_agent)
        eprsn = repeat_at(eprsn, -1, self.n_agent)
        thread_index = np.arange(self.n_thread)[threads_active_flag]

        # ---- Step 2: 神经网络推理（无梯度） ----
        with torch.no_grad():
            action, value, action_log_prob = self.policy.act(
                obs=obs,
                test_mode=test_mode,
                avail_act=avail_act,
                eprsn=eprsn,
            )

        # ---- Step 3: 将推理结果存入帧片段（准备送入轨迹管理器） ----
        # 键名约定:
        #   以 '_' 开头和结尾的键 → 需要对齐 n_thread 维度（用于暂停线程屏蔽）
        #   其他键 → 普通数据
        traj_framefrag = {
            "_SKIP_":        ~threads_active_flag,   # 暂停线程掩码（取反）
            "value":         value,                  # Critic 输出的状态价值 V(s)
            "avail_act":     avail_act,              # 可用动作掩码
            "actionLogProb": action_log_prob,        # log π(a|s)，PPO clip 需要用
            "obs":           obs,                    # 当前观测（GAE 计算需要参考？）
            "action":        action,                 # 采样的动作
        }
        if avail_act is not None: 
            traj_framefrag.update({'avail_act':  avail_act})

        # ---- Step 4: 注册 hook（延迟回调机制） ----
        # 这个 hook 会在下一帧（当 reward 到达时）被 deal_with_hook() 调用，
        # 此时 traj_framefrag 会与 reward/done/info 合并，形成完整的 rollout 数据
        if not test_mode: 
            StateRecall['_hook_'] = self.commit_traj_frag(traj_framefrag, req_hook=True)

        return action.copy(), StateRecall

    def interact_with_env(self, StateRecall):
        '''
            与 MARL 框架的标准接口 —— 必须实现的方法
            
            本实现直接转发给 shell_env，由它负责：
              - 历史观测滚动（RNN 场景下需要）
              - 死亡 agent 处理（obs 置 NaN）
              - 动作空间转换（index → UE4 格式）
        '''
        return self.shell_env.interact_with_env(StateRecall)

    def interact_with_env_genuine(self, StateRecall):
        '''
            ShellEnv 准备工作完成后调用的真正决策入口。
            
            主要职责：
              1. 判断是否需要触发训练（通过 self.train()）
              2. 调用 action_making() 执行实际决策
              
            参数:
                StateRecall → 已被 shell_env 预处理过的状态字典
            返回:
                (action, internal_recall) → 动作 + 内部回传状态
        '''
        return self.action_making(StateRecall, StateRecall['Test-Flag'])

    def train(self):
        '''
            判断并执行训练流程。
            
            训练条件（必须同时满足）:
              1. 轨迹池中的完整轨迹数 >= train_traj_needed（默认512）
              2. StagePlanner 允许当前执行训练（策略共振模式下可能冻结训练）
            
            训练内容:
              1. 收集所有完成的轨迹
              2. 计算GAE returns（在 trajectory.py 的 finalize() 中完成）
              3. 调用 PPO.train_on_traj() 执行多 epoch 更新
              4. 清空轨迹池
              5. 更新 StagePlanner 状态（推进策略共振进度）
              6. 检查运行时配置修改
        '''
        if self.traj_manager.can_exec_training():
            if self.stage_planner.can_exec_trainning():
                self.traj_manager.train_and_clear_traj_pool()
            else:
                # StagePlanner 不允许训练时，只清空池子（丢弃数据）
                self.traj_manager.clear_traj_pool()
                
            # 检查是否有用户通过 cmd_io.txt 下达的热修改指令
            if AlgorithmConfig.ConfigOnTheFly: self._config_on_fly()
            
            # 更新策略共振阶段规划（yita 递增等）
            self.stage_planner.update_plan()

    def save_model(self, update_cnt, info=None):
        '''
            保存模型检查点到磁盘。
            
            触发时机:
              1. 定期保存（每 N 次 update）
              2. 测试完成后（info 包含测试结果摘要）
              3. 用户通过命令行触发的手动保存
            
            保存位置:
              - {logdir}/model.pt              → 最新模型（始终覆盖）
              - {logdir}/history_cpt/model_{update_cnt}_{info}.pt → 历史存档（永不删除）
            
            保存内容:
              - policy.state_dict()      → Actor-Critic 网络全部参数
              - optimizer.state_dict()   → Adam 优化器状态（含 momentum 等）
        '''
        if not os.path.exists('%s/history_cpt/' % GlobalConfig.logdir): 
            os.makedirs('%s/history_cpt/' % GlobalConfig.logdir)

        # 保存最新版本（覆盖写入）
        pt_path = '%s/model.pt' % GlobalConfig.logdir
        print绿('saving model to %s' % pt_path)
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.trainer.optimizer.state_dict(),
        }, pt_path)

        # 复制一份到历史存档目录（追加式命名）
        info = str(update_cnt) if info is None else ''.join([str(update_cnt), '_', info])
        pt_path2 = '%s/history_cpt/model_%s.pt' % (GlobalConfig.logdir, info)
        shutil.copyfile(pt_path, pt_path2)

        print绿('save_model fin')

    def load_model(self, AlgorithmConfig):
        '''
            从磁盘加载模型检查点。
            
            支持两种模式:
              1. 默认路径: {logdir}/model.pt
              2. 自定义路径: {logdir}/{manual_dir}
            
            注意:
              - 加载时需指定 map_location（cpu/cuda），否则跨设备加载会报错
              - strict=True 要求 checkpoint 的 key 必须与 model 完全匹配
              - optimizer 也需要恢复（Adam 的 momentum buffer 对训练稳定性很重要）
        '''
        if AlgorithmConfig.load_checkpoint:
            manual_dir = AlgorithmConfig.load_specific_checkpoint
            ckpt_dir = '%s/model.pt' % GlobalConfig.logdir if manual_dir == '' else '%s/%s' % (GlobalConfig.logdir, manual_dir)
            cuda_n = 'cpu' if 'cpu' in self.device else self.device
            strict = True
            
            cpt = torch.load(ckpt_dir, map_location=cuda_n)
            self.policy.load_state_dict(cpt['policy'], strict=strict)
            # PyTorch issue #3852: optimizer 恢复需要特殊处理
            self.trainer.optimizer.load_state_dict(cpt['optimizer'])

            print黄('loaded checkpoint:', ckpt_dir)

    def process_framedata(self, traj_framedata):
        ''' 
            ★ Hook 触发时的数据处理 —— 将帧片段组装成完整 rollout 并送入轨迹池
            
            这是 commit_traj_frag() → traj_waiting_hook() → process_framedata() 调用链的终点。
            此时有完整的数据: obs + action + value + log_prob **+ reward + done + info**
            
            处理步骤:
              1. 剥离非张量数据（info, Latest-Obs 不能存入轨迹）
              2. 如果是队伍级奖励，复制给每个智能体
              3. 键名重命名（done → _DONE_, Terminal-Obs-Echo → _TOBS_）
              4. 屏蔽暂停线程的数据
              5. 送入 BatchTrajManager.feed_traj_framedata()
            
            关于键名约定:
              以 '_' 开头和结尾的键（如 _DONE_, _SKIP_, _TOBS_）需要对齐 (n_thread, ...)，
              这些键会在 mask_paused_env() 中被特殊处理——只保留活跃线程的数据。
        '''
        # 剥离不需要存入轨迹的非张量数据
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in traj_framedata:
                traj_framedata.pop(k)
                
        # 队伍级奖励 → 智能体级复制（RewardAsUnity 模式下奖励是 per-team 标量）
        if self.ScenarioConfig.RewardAsUnity:
            traj_framedata['reward'] = repeat_at(traj_framedata['reward'], insert_dim=-1, n_times=self.n_agent)
            
        # 键名重命名: 匹配轨迹管理器的期望名称
        traj_framedata['_DONE_'] = traj_framedata.pop('done')          # done 标志
        traj_framedata['_TOBS_'] = traj_framedata.pop(
            'Terminal-Obs-Echo') if 'Terminal-Obs-Echo' in traj_framedata else None  # 终止时刻观测
        
        # 屏蔽暂停线程（这些线程的数据不应参与训练）
        traj_framedata = self.mask_paused_env(traj_framedata)
        
        # 送入轨迹管理器（内部会分发到各环境的 trajectory 对象）
        self.traj_manager.feed_traj_framedata(traj_framedata)

    def mask_paused_env(self, frag):
        '''
            屏蔽暂停/冻结线程的数据。
            
            当 align_episode 模式开启时，某些线程可能处于等待状态（其他线程还在跑）。
            这些暂停线程的数据是陈旧的或无意义的，需要在送入轨迹前剔除。
            
            处理方式:
              - _SKIP_ 为 False（活跃）的线程保留
              - _SKIP_ 为 True（暂停）的线程从所有非 "_" 键的数据中删除
              - 以 "_" 开头的键跳过（它们有自己的对齐机制）
            
            优化: 如果没有线程被暂停（running.all()），直接原样返回
        '''
        running = ~frag['_SKIP_']
        if running.all():
            return frag  # 所有线程都活跃，无需处理
        for key in frag:
            if not key.startswith('_') and hasattr(frag[key], '__len__') and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]
        return frag

    def _create_config_fly(self):
        '''创建运行时配置热修改的命令文件'''
        logdir = GlobalConfig.logdir
        self.input_file_dir = '%s/cmd_io.txt' % logdir
        if not os.path.exists(self.input_file_dir):
            with open(self.input_file_dir, 'w+', encoding='utf8') as f: 
                f.writelines(["# Write cmd at next line: ", ""])

    def _config_on_fly(self):
        '''
            运行时配置热修改 —— 通过 cmd_io.txt 文件动态改变超参数！
            
            工作原理:
              训练过程中，用户可以直接编辑 {logdir}/cmd_io.txt 文件，
              写入任意 Python 语句（如 AlgorithmConfig.lr = 0.001）。
              每次训练结束后，本函数会读取该文件：
                - 以 '#' 开头或空行 → 忽略（注释）
                - 有效 Python 语句 → exec() 执行（实时生效！）
                - 执行成功 → 标记为 [execute successfully]
                - 执行失败 → 打印 traceback，标记为 [execute failed]
            
            典型用途:
              - 训练中途发现 lr 太大 → 写 "AlgorithmConfig.lr = 1e-5"
              - 想 save_model → 写 "self.save_model(999)"
              - 调试时查看变量 → 写 "print(AlgorithmConfig.xxx)"
            
            ⚠️ 安全警告: exec() 可以执行任意代码，仅限受信任环境下使用
        '''
        if not os.path.exists(self.input_file_dir): return

        with open(self.input_file_dir, 'r', encoding='utf8') as f:
            cmdlines = f.readlines()

        cmdlines_writeback = []
        any_change = False

        for cmdline in cmdlines:
            if cmdline.startswith('#') or cmdline=="\n" or cmdline==" \n":
                cmdlines_writeback.append(cmdline)   # 注释/空行原样保留
            else:
                any_change = True
                try:
                    print亮绿('[foundation.py] ------- executing: %s ------'%cmdline)
                    exec(cmdline)                       # ★ 直接执行 Python 语句
                    cmdlines_writeback.append('# [execute successfully]\t'+cmdline)
                except:
                    print红(traceback.format_exc())
                    cmdlines_writeback.append('# [execute failed]\t'+cmdline)

        if any_change:
            # 将处理结果写回（标记已执行的命令，避免重复执行）
            with open(self.input_file_dir, 'w+', encoding='utf8') as f:
                f.writelines(cmdlines_writeback)
