"""
    trajectory.py — 轨迹存储、处理与 GAE (Generalized Advantage Estimation) Return 计算
    
    ══════════════════════════════════════════════════════════════════════
    核心概念
    ══════════════════════════════════════════════════════════════════════
    
    在 PPO 训练中，"轨迹"(Trajectory) 或 "Rollout" 指的是:
        一个智能体在一个 episode 中从初始状态到终止状态的完整交互记录。
        
    每条轨迹包含的时间步数据:
    
    ┌──────┬─────────┬────────┬───────────┬──────────┬──────────┐
    │ step │   obs   │ action │  value    │  reward  │ done     │
    ├──────┼─────────┼────────┼───────────┼──────────┼──────────┤
    │  t=0 │ obs_0   │ act_0  │ V(s_0)    │ r_0      │ False    │
    │  t=1 │ obs_1   │ act_1  │ V(s_1)    │ r_1      │ False    │
    │  ... │  ...    │  ...   │   ...     │  ...     │  ...     │
    │  t=T │ obs_T   │ act_T  │ V(s_T)    │ r_T      │ True ★   │
    └──────┴─────────┴────────┴───────────┴──────────┴──────────┘
    
    本文件负责:
        1. **存储**: 逐帧收集数据到 trajectory 对象中
        2. **后处理**: 死亡 agent 处理、reward 前向传播、threat 计算
        3. **GAE Return**: 计算 advantage 的目标值（这是最关键的数学操作）
        4. **池管理**: 管理多个 trajectory 对象的收集、完成、提交训练
    
    ══════════════════════════════════════════════════════════════════════
    GAE (Generalized Advantage Estimation)
    ══════════════════════════════════════════════════════════════════════
    
    GAE 是一种计算优势函数(Advantage Function)的方法，由 Schulman et al., 2016 提出。
    
    优势函数的定义:
        A(s,a) = Q(s,a) - V(s)
                = 实际获得的回报 - 价值函数的估计
    
    为什么需要 A(s,a)?
        - V(s) 只告诉我们"这个状态有多好"
        - A(s,a) 告诉我们"在这个状态下选了这个动作，比平均水平好/差多少"
        - PPO 的 policy loss 直接优化: maximize E[log π(a|s) × A(s,a)]
          → 如果 A>0（动作比平均好），增加该动作的概率
          → 如果 A<0（动作比平均差），降低该动作的概率
    
    GAE 公式:
    
        δ_t = r_t + γ × V(s_{t+1}) - V(s_t)       ← TD residual (时序差分误差)
        
        A_t = Σ_{l=0}^∞ (γτ)^l δ_{t+l}              ← 加权求和（指数衰减）
        
        其中:
          γ = gamma (折扣因子, 默认0.99): 控制多看重未来奖励
          τ = tau   (GAE参数, 默认0.95): 控制偏差-方差权衡
             τ→1: 高方差无偏差（接近 Monte Carlo）
             τ→0: 低方差有偏差（接近 TD(0)）
    
    Return (目标值):
        R_t = A_t + V(s_t)                          ← 用于 Critic 的训练目标
        
    反向递推实现（本文件的 gae_finalize_return 方法）:
    
        for step from T-1 downto 0:
            if step == T-1:  # 最后一帧
                δ = r_T + γ × bootstrap_value - V(s_T)
                gae = δ                              # 初始 GAE = 最后的 TD error
            else:
                δ = r_t + γ × V(s_{t+1}) - V(s_t)   # TD residual
                gae = δ + γ × τ × gae               # 递推: 新 GAE = 当前 δ + 衰减的旧 GAE
            
            returns[t] = gae + V(s_t)                 # return = advantage + value
    
    ══════════════════════════════════════════════════════════════════════
    数据流总览
    ══════════════════════════════════════════════════════════════════════
    
    每个 env step (task_runner 主循环):
    
    foundation.process_framedata(traj_frag)
        │
        ▼
    BatchTrajManager.feed_traj_framedata(traj_frag)
        │
        ├── 如果 traj_frag 缺少 reward (首次调用):
        │   → 缓存到 _traj_lock_buf，返回 unlock_fn 作为 hook
        │
        ├── 如果 traj_frag 完整 (hook 触发后):
        │   ▼
        │   batch_update(traj_frag)
        │       │
        │       ├── 遍历每个 env thread:
        │       │   ├── traj.remember(key, content)  存储每帧数据
        │       │   ├── traj.time_shift()            时间指针前进
        │       │   └── if done:
        │       │       ├── set_terminal_obs(tobs)   记录最终观测
        │       │       ├── 将 trajectory 移入 traj_pool
        │       │       └── 创建新的空 trajectory
        │
    当 pool 大小 >= train_traj_needed 时:
    │
    ▼
    BatchTrajManager.train_and_clear_traj_pool()
        │
        ▼
    TrajPoolManager.absorb_finalize_pool(pool)
        │
        ├── 对每个 trajectory:
        │   ├── cut_tail()         截断预留空间
        │   │   └── 删除 NaN 时间步
        │   │   └── reward 前向传播（死亡帧的 reward 合并到前一帧）
        │   │
        │   └── finalize()         ★ 后处理 + GAE
        │       ├── dead_mask 检测（obs 全 NaN = 死亡）
        │       ├── reward_push_forward()  死亡 reward 前传
        │       ├── threat 计算（存活计数器）
        │       └── gae_finalize_return()  ★ GAE return 计算
        │
        ▼
    返回 [traj_pool] 给 PPO.train_on_traj()
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class trajectory(TRAJ_BASE)     ← 单条轨迹的数据容器与处理器
        __init__()                  构造（设置最大长度和环境 ID）
        early_finalize()           提前终结（非正常结束时调用）
        set_terminal_obs()         设置终止观测
        cut_tail()                  ★ 截断 + 清洗数据
        reward_push_forward()       ★ 死亡 reward 前向传播
        finalize()                  ★ 完整后处理流程
        gae_finalize_return()       ★★ GAE return 计算（核心数学！）
    
    class TrajPoolManager         ← 轨迹池管理（吸收+完成化）
        absorb_finalize_pool()     批量完成化所有轨迹
    
    class TrajManagerBase         ← 基础轨迹管理器
        __init__()
        __check_integraty()        数据完整性检查
        batch_update()             批量更新（分发数据到各 trajectory）
        traj_remember()            单条数据的记忆操作
    
    class BatchTrajManager(TrajManagerBase)  ← 批量轨迹管理器（实际使用）
        feed_traj_framedata()      帧数据入口（支持 hook 锁机制）
        clear_traj_pool()          清空池子
        train_and_clear_traj_pool() 训练并清空
        can_exec_training()        是否可以开始训练
        unlock_fn()                hook 解锁回调
"""

# cython: language_level=3
from config import GlobalConfig
import numpy as np
from numpy.core.numeric import indices
from .foundation import AlgorithmConfig
from ALGORITHM.common.traj import TRAJ_BASE
import copy
from UTIL.colorful import *
from UTIL.tensor_ops import __hash__, my_view, np_one_hot, np_repeat_at, np_softmax, scatter_with_nan


class trajectory(TRAJ_BASE):
    """
    单条轨迹（单个环境线程的单个 episode）的数据容器。
    
    继承自 TRAJ_BASE（公共基类），提供:
        - remember(key, content): 逐帧记录数据
        - time_shift(): 时间指针推进
        - 各个预分配的数据数组（通过 key_dict 管理）
        
    本类扩展了以下功能:
        - cut_tail(): 截断并清洗原始数据
        - reward_push_forward(): 处理死亡 agent 的 reward
        - finalize(): 完整的后处理流水线
        - gae_finalize_return(): GAE return 计算
    """

    def __init__(self, traj_limit, env_id):
        """
        参数:
            traj_limit → 该轨迹的最大长度（通常 = MaxEpisodeStep）
            env_id     → 所属的环境线程 ID
        """
        super().__init__(traj_limit, env_id)
        self.reference_track_name = 'value'  # 用 value track 来判断有效数据范围

    def early_finalize(self):
        """提前终结（episode 非正常结束时的备用接口）"""
        assert not self.readonly_lock   # unfinished traj
        self.need_reward_bootstrap = True

    def set_terminal_obs(self, tobs):
        """记录 episode 终止时刻的最终观测（用于 RNN 隐藏状态清理）"""
        self.tobs = copy.deepcopy(tobs)

    def cut_tail(self):
        """
        ★ 轨迹截断与清洗 — finalize() 之前必须调用此方法。
        
        处理内容:
          1. 调用父类的 cut_tail()（截去超长预留空间）
          2. 根据 reference track ('value') 中的 NaN 定位无效时间点
          3. 删除所有 track 中的无效时间步
          4. reward 前向传播：死亡帧的 reward 合并到前一个有效帧
          
        关于 reward 前向传播的必要性:
          当 agent 在 T 时刻死亡:
            - T 时刻及之后的 obs 全为 NaN（无意义）
            - 但 T 时刻可能有 reward（如死亡惩罚）
            - 这个 reward 应该归属到 T-1 时刻（最后一次有效决策的时刻）
            - 所以将 r[T] 加到 r[T-1] 上，并将 r[T] 设为 NaN
        """
        super().cut_tail()
        TJ = lambda key: getattr(self, key)
        
        # 根据 value track 中的 NaN 定位无效时间点
        reference_track = getattr(self, self.reference_track_name)
        
        if self.need_reward_bootstrap:
            assert False, ('it should not go here if everything goes as expected')
            T = np.where(~np.isnan(reference_track.squeeze()))[0][-1]
            self.boot_strap_value = {
                'bootstrap_value': TJ('value').squeeze()[T].copy(), 
            }
            assert not hasattr(self,'tobs')
            self.set_terminal_obs(TJ('g_obs')[T].copy())
            reference_track[T] = np.nan

        # 标记无效时间点（value 为 NaN 的位置）
        p_invalid = np.isnan(my_view(reference_track, [0, -1])).any(axis=-1)
        p_valid = ~p_invalid
        
        if p_invalid.all():
            # 整条轨迹都无效（极端情况）
            self.deprecated_flag = True
            return

        # ====== Reward 前向传播 ======
        # 从后向前遍历: 如果当前帧无效，把它的 reward 加到前一帧上
        reward = TJ('reward')
        for i in reversed(range(self.time_pointer)):
            if p_invalid[i] and i != 0:
                reward[i-1] += reward[i]; 
                reward[i] = np.nan
        setattr(self, 'reward', reward)

        # 截断所有 track 到只包含有效时间步
        for key in self.key_dict: 
            setattr(self, key, TJ(key)[p_valid])
        return

    def reward_push_forward(self, dead_mask):
        """
        ★ 死亡 Reward 前向传播 — finalize() 中调用
        
        与 cut_tail() 中的简单版本不同，这里考虑了 gamma 折扣。
        
        参数:
            dead_mask → 形状 (T,) 的布尔数组，True 表示该帧 agent 已死
            
        逻辑:
          从最后一帧往前遍历:
            if dead_mask[i] == True (第i帧已死亡):
                r[i-1] += γ * r[i]   (死亡帧的 reward 折叠到前一帧，带折扣)
                r[i] = 0             (死亡帧 reward 归零)
                
        可选模式 (gamma_in_reward_forwarding=True):
            使用自定义的 gamma_in_reward_forwarding_value (默认0.99)
            而不是 AlgorithmConfig.gamma (默认也是0.99，但可不同)
        """
        if AlgorithmConfig.gamma_in_reward_forwarding:
            gamma = AlgorithmConfig.gamma_in_reward_forwarding_value 
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(
                    dead_mask[i], 
                    self.reward[i]*gamma,   # 死亡帧: 折叠到前一帧
                    0                        # 正常帧: 不变
                )
                self.reward[i] = np.where(
                    dead_mask[i], 
                    0,                       # 死亡帧: 清零
                    self.reward[i]           # 正常帧: 保持
                )
        else:
            # 无折扣版本（直接折叠）
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i], 0)
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])
        return

    # new finalize
    def finalize(self):
        """
        ★ 轨迹完整后处理 — 这是单条轨迹在送入 PPO 前的最终处理步骤。
        
        流程:
          1. 标记为只读
          2. 检测 dead mask（哪些时间步 agent 已经死亡）
          3. 调用 reward_push_forward() 处理死亡 reward
          4. 计算 threat 特征（后续可能用于辅助任务）
          5. 调用 gae_finalize_return() 计算 GAE return ★★★
        """
        self.readonly_lock = True
        assert not self.deprecated_flag
        TJ = lambda key: getattr(self, key) 
        assert not np.isnan(TJ('reward')).any()

        # ---- Step 1: 检测 dead mask ----
        tmp = np.isnan(my_view(self.obs, [0,0,-1]))
        dead_mask = tmp.all(-1)   # obs 全 NaN = agent 死亡

        # ---- Step 2: Reward 前向传播 ----
        self.reward_push_forward(dead_mask)

        # ---- Step 3: Threat 计算 ----
        # threat 表示"从当前位置到未来最近死亡时刻还有多少步"
        # 用于衡量当前处境的危险程度（可选的辅助特征）
        threat = np.zeros(shape=dead_mask.shape) - 1
        assert dead_mask.shape[0] == self.time_pointer
        
        for i in reversed(range(self.time_pointer)):
            # 从后往前累加"还活着的步数"
            if i+1 < self.time_pointer:
                threat[:(i+1)] += (~(dead_mask[i+1]&dead_mask[i])).astype(np.int)
            elif i+1 == self.time_pointer:
                threat[:] += (~dead_mask[i]).astype(np.int)

        SAFE_LIMIT = 11  # threat 上限裁剪（防止异常值）
        threat = np.clip(threat, -1, SAFE_LIMIT)
        setattr(self, 'threat', np.expand_dims(threat, -1))

        # ---- Step 4: ★ GAE Return 计算 ----
        self.gae_finalize_return(reward_key='reward', value_key='value', new_return_name='return')
        return

    def gae_finalize_return(self, reward_key, value_key, new_return_name):
        """
        ★★ 核心 —— GAE (Generalized Advantage Estimation) Return 计算
        
        这是最重要的数学操作！它将 reward 序列和 value 序列转换为
        PPO/Critic 训练所需的 target return。
        
        数学公式回顾:
            
            δ_t = r_t + γ × V(s_{t+1}) - V(s_t)        (TD residual)
            
            A_t = Σ_{l=0}^{T-t-1} (γτ)^l × δ_{t+l}    (GAE: 加权 TD residuals)
            
            R_t = A_t + V(s_t)                         (return = advantage + value)
            
        反向递推实现:
            从最后一步倒着往前算:
            
            最后一步(t=T-1):
                δ = r_T + γ × bootstrap - V(s_T)    (bootstrap=0 或 boot_strap_value)
                gae = δ                               (初始 GAE)
                
            中间步骤(t):
                δ = r_t + γ × V(s_{t+1}) - V(s_t)   (TD error)
                gae = δ + γ × τ × gae                (递推: 衰减累积)
                
            最终:
                return[t] = gae + V(s_t)              (target for Critic)
                
        参数:
            reward_key       → reward 数组在 trajectory 中的键名
            value_key        → value 数组的键名
            new_return_name   → 计算结果的存储键名（通常是 'return'）
        """
        # ----- GAE 超参数 -----
        gamma = AlgorithmConfig.gamma   # 折扣因子 (0.99)
        tau = AlgorithmConfig.tau       # GAE 平衡参数 (0.95)

        # ----- 准备数据 -----
        rewards = getattr(self, reward_key)
        value = getattr(self, value_key)
        length = rewards.shape[0]
        assert rewards.shape[0]==value.shape[0]

        # 维度对齐: 如果 reward 比 value 少一维（per-team vs per-agent），扩展
        if rewards.ndim == value.ndim-1: 
            rewards = np.expand_dims(rewards, -1)

        # 初始化 return 数组（全零，下面逐个填充）
        setattr(self, new_return_name, np.zeros_like(value))
        self.key_dict.append(new_return_name)

        returns = getattr(self, new_return_name)
        
        # Bootstrap value: 用于最后一帧之后的估计
        # 正常情况下 bootstrap=0（done 之后没有未来奖励）
        # 如果 need_reward_bootstrap=True（截断的 episode），使用最后一步的 V(s)
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        # ====== ★ 反向递推计算 GAE Return ======
        for step in reversed(range(length)):
            if step==(length-1):  
                # 最后一帧: 使用 bootstrap 作为 "V(s_{T+1})"
                value_preds_delta = rewards[step] + gamma * boot_strap - value[step]
                gae = value_preds_delta                     # 初始 GAE = 最后的 TD error
            else:
                # 其他帧: 使用下一步的实际 V(s)
                value_preds_delta = rewards[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae  # 递推
                
            returns[step] = gae + value[step]  # return = advantage + value



# =====================================================================
#  轨迹池管理
# =====================================================================

class TrajPoolManager(object):
    """
    轨迹池管理器 — 负责 batch 完成（finalize）一批 trajectory 对象。
    
    由 BatchTrajManager.train_and_clear_traj_pool() 调用。
    """

    def __init__(self):
        """
        初始化轨迹池管理器。
        
        设置批次计数器 cnt=0，该计数器在 absorb_finalize_pool() 中自增，
        用于日志区分不同批次的轨迹完成化操作。
        """
        self.cnt = 0  # 已处理的批次计数

    def absorb_finalize_pool(self, pool):
        """
        吸收并完成化一个轨迹池中的所有轨迹。
        
        流程:
            1. 对每个 trajectory 调用 cut_tail()（清洗数据）
            2. 过滤掉 deprecated 的无效轨迹
            3. 对剩余轨迹调用 finalize()（含 GAE 计算）
            4. 返回任务列表和清洗后的池子
            
        参数:
            pool → List[trajectory]，待完成的轨迹列表
            
        返回:
            (task_list, cleaned_pool)
            task_list      → ['train'] （指示接下来要执行的任务类型）
            cleaned_pool   → 完成后的轨迹列表（可直接送给 PPO）
        """
        for traj_handle in pool:
            traj_handle.cut_tail()
        # 过滤掉被标记为 deprecated 的无效轨迹
        pool = list(filter(lambda traj: not traj.deprecated_flag, pool))
        # 对每个有效轨迹执行完整后处理
        for traj_handle in pool: 
            traj_handle.finalize()
        self.cnt += 1
        task = ['train']
        return task, pool




class TrajManagerBase(object):
    """
    基础轨迹管理器 — 管理多个并行环境的轨迹生命周期。
    
    核心数据结构:
        live_trajs: List[trajectory] — 每个环境线程一个活跃轨迹对象
        traj_pool:  List[trajectory] — 已完成的轨迹缓冲池（等待凑够数量训练）
        
    生命周期示意:
        
        Env Thread 0:  live_traj[0] ──收集数据──▶ done ──▶ 移入 traj_pool ──▶ 新建 live_traj[0]
        Env Thread 1:  live_traj[1] ──收集数据──▶ ...    ──▶ ...
        ...
        Env Thread N:  live_traj[N] ──收集数据──▶ ...    ──▶ ...
                                                    │
                                            when len(pool) >= needed
                                                    ▼
                                              train_on_traj(pool)
    """

    def __init__(self, n_env, traj_limit):
        """
        参数:
            n_env      → 并行环境数量 (= num_threads)
            traj_limit → 单条轨迹最大长度 (= MaxEpisodeStep)
        """
        self.n_env = n_env
        self.traj_limit = traj_limit
        self.update_cnt = 0
        self.traj_pool = []                   # 已完成的轨迹缓冲池
        self.registered_keys = []             # 已见过的字段名（完整性检查用）
        
        # 为每个环境创建一个活跃轨迹
        self.live_trajs = [
            trajectory(self.traj_limit, env_id=i) for i in range(self.n_env)
        ]
        self.live_traj_frame = [0 for _ in range(self.n_env)]  # 每个轨迹的当前长度
        self._traj_lock_buf = None          # hook 锁缓存（用于两阶段数据组装）
        self.patience = 1000

    def __check_integraty(self, traj_frag):
        """
        数据完整性检查——确保每次收到的帧片段包含一致的字段集合。
        
        只在前 1000 次调用时检查（之后跳过以节省开销）。
        """
        if self.patience < 0: 
            return 
        self.patience -= 1
        for key in traj_frag:
            if key not in self.registered_keys and (not key.startswith('_')):
                self.registered_keys.append(key)
        for key in self.registered_keys:
            assert key in traj_frag, ('this key sometimes disappears from the traj_frag:', key)

    def batch_update(self, traj_frag):
        """
        ★ 批量更新 —— 将一帧的数据分发到各环境的 trajectory 中。
        
        这是数据进入轨迹存储系统的主入口。
        
        参数:
            traj_frag → 一帧的完整数据字典，包含:
                         _SKIP_:  暂停线程掩码
                         _DONE_:  结束标志
                         _TOBS_:  终止观测
                         以及 obs/action/value/reward/log_prob 等
        
        工作原理:
            1. 提取 done/skip/tobs 标志
            2. 遍历每个环境线程（跳过暂停的）:
                a. 将该线程对应的数据存入 live_trajs[env_i]
                b. 时间指针 +1
                c. 如果 done=True:
                   - 记录 terminal_obs
                   - 将该轨迹移入 traj_pool
                   - 为该环境创建新的空轨迹
        """
        done = traj_frag['_DONE_']; traj_frag.pop('_DONE_')    # done 标志
        skip = traj_frag['_SKIP_']; traj_frag.pop('_SKIP_')      # 暂停标志
        tobs = traj_frag['_TOBS_']; traj_frag.pop('_TOBS_')      # 终止观测

        if isinstance(done, bool): done = [done for i in range(self.n_env)]
        if isinstance(skip, bool): skip = [skip for i in range(self.n_env)]
        n_active = sum(~skip)

        # 分发数据到各环境的轨迹
        cnt = 0
        for env_i in range(self.n_env):
            if skip[env_i]: continue  # 跳过暂停线程
            
            frag_index = cnt; cnt += 1
            env_index = env_i
            traj_handle = self.live_trajs[env_index]
            
            # 存储每个字段的该线程数据
            for key in traj_frag:
                self.traj_remember(
                    traj_handle, key=key, 
                    content=traj_frag[key],
                    frag_index=frag_index, 
                    n_active=n_active
                )
            
            self.live_traj_frame[env_index] += 1
            traj_handle.time_shift()
            
            # Episode 结束处理
            if done[env_i]:
                assert tobs[env_i] is not None  # 必须有 terminal obs
                traj_handle.set_terminal_obs(tobs[env_i])  # 记录终止观测
                self.traj_pool.append(traj_handle)         # 移入已完成池
                # 为该环境创建新轨迹（下个 episode 使用）
                self.live_trajs[env_index] = trajectory(self.traj_limit, env_id=env_index)
                self.live_traj_frame[env_index] = 0

    def traj_remember(self, traj, key, content, frag_index, n_active):
        """
        将单个字段的数据写入 trajectory 的指定位置。
        
        支持三种数据格式:
        1. None → 存入 None
        2. dict → 递归展开为嵌套键 (key > subkey)
        3. array-like → 取出 frag_index 位置的值并存入
        """
        if content is None: 
            traj.remember(key, None)
        elif isinstance(content, dict):
            for sub_key in content: 
                self.traj_remember(
                    traj, "".join((key , ">" , sub_key)), 
                    content=content[sub_key], 
                    frag_index=frag_index, 
                    n_active=n_active
                )
        else:
            assert n_active == len(content), ('length error')
            traj.remember(key, content[frag_index])


class BatchTrajManager(TrajManagerBase):
    """
    批量轨迹管理器 —— 实际使用的完整版本。
    
    在 TrajManagerBase 基础上增加了:
        - Hook 锁机制（支持两阶段数据组装: 先存 action/obs，等 reward 到达后合并）
        - 训练触发逻辑（pool 够大时自动触发 PPO 更新）
        - 与 PPO trainer 的对接
    """

    def __init__(self, n_env, traj_limit, trainer_hook):
        """
        参数:
            n_env         → 并行环境数
            traj_limit    → 单条轨迹最大长度
            trainer_hook   → PPO.train_on_traj 函数引用（用于训练回调）
        """
        super().__init__(n_env, traj_limit)
        self.trainer_hook = trainer_hook
        self.traj_limit = traj_limit
        self.train_traj_needed = AlgorithmConfig.train_traj_needed  # 触发训练的最少轨迹数
        self.pool_manager = TrajPoolManager()

    def update(self, traj_frag, index):
        """
        单线程更新接口（旧版 API，当前未使用）。
        
        与 batch_update() 不同，这里按指定的 index 列表更新，
        而非遍历所有环境线程。
        """
        assert traj_frag is not None
        for j, env_i in enumerate(index):
            traj_handle = self.live_trajs[env_i]
            for key in traj_frag:
                if traj_frag[key] is None:
                    assert False, key
                if isinstance(traj_frag[key], dict):
                    for sub_key in traj_frag[key]:
                        content = traj_frag[key][sub_key][j]
                        traj_handle.remember(key + ">" + sub_key, content)
                else:
                    content = traj_frag[key][j]
                    traj_handle.remember(key, content)
            self.live_traj_frame[env_i] += 1
            traj_handle.time_shift()
        return

    def feed_traj_framedata(self, traj_frag, require_hook=False):
        """
        ★ 帧数据入口 —— 支持 hook 锁的两阶段数据组装机制。
        
        两阶段机制解释:
        
        阶段1 (action_making 发出):
            traj_frag 包含: {obs, action, value, log_prob, avail_act}
            缺失: {reward, done, info}  ← 这些要在 env.step() 之后才有
            
            此时 require_hook=True:
                → 将不完整的 frag 缓存到 _traj_lock_buf
                → 返回 unlock_fn 作为 hook 回调
                
        阶段2 (hook 触发时, deal_with_env 调用 unlock_fn):
            此时传入完整的 frag: {reward, done, info}
            → unlock_fn 将缓存的旧 frag 和新到达的数据合并
            → 合并后的完整 frag 送入 batch_update()
            
        这种设计的原因:
            action_making() 和 reward 到达发生在不同的代码路径中,
            hook 是连接两者的桥梁。
        """
        # 确保 lock buffer 是空的（上一轮应该已经消费掉了）
        assert self._traj_lock_buf is None
        
        if require_hook: 
            # ====== 阶段1: 不完整数据，需要等待 reward ======
            assert '_SKIP_' in traj_frag
            assert '_DONE_' not in traj_frag       # 还没有 done
            assert 'reward' not in traj_frag       # 还没有 reward
            self._traj_lock_buf = traj_frag       # 缓存起来
            return self.unlock_fn                 # 返回解锁函数作为 hook
        else:
            # ====== 阶段2或完整模式: 数据已完整 ======
            assert '_DONE_' in traj_frag
            assert '_SKIP_' in traj_frag
            self.batch_update(traj_frag=traj_frag)
            return

    def clear_traj_pool(self):
        """清空轨迹池（不执行训练，仅丢弃数据）"""
        print('do update %d'%self.update_cnt)
        _, self.traj_pool = self.pool_manager.absorb_finalize_pool(pool=self.traj_pool)
        self.traj_pool = []
        return self.update_cnt
        
    def train_and_clear_traj_pool(self):
        """
        ★ 训练并清空轨迹池 —— 当 pool 足够大时由 foundation.py:train() 调用。
        
        流程:
            1. 调用 TrajPoolManager.absorb_finalize_pool():
               - 对每条轨迹做 cut_tail + finalize (含 GAE)
               - 返回完成后的轨迹列表
            2. 对每个任务类型调用 trainer_hook（目前只有 'train'):
               - PPO.train_on_traj(completed_pool, 'train')
            3. 清空 pool
            4. 增加 update_cnt
        """
        print('do update %d'%self.update_cnt)

        # 完成（finalize）所有轨迹
        current_task_l, self.traj_pool = self.pool_manager.absorb_finalize_pool(pool=self.traj_pool)
        
        # 对每种任务类型执行对应的回调
        for current_task in current_task_l:
            ppo_update_cnt = self.trainer_hook(self.traj_pool, current_task)

        self.traj_pool = []
        self.update_cnt += 1
        return self.update_cnt

    def can_exec_training(self):
        """
        判断是否可以开始训练。
        
        条件: 已完成的轨迹数量 >= train_traj_needed (默认512)
        """
        if len(self.traj_pool) >= self.train_traj_needed:  
            return True
        else:  
            return False 

    def unlock_fn(self, traj_frag):
        """
        Hook 解锁回调 —— 将新到达的数据（reward/done/info）与之前缓存的 action/obs 数据合并。
        
        由 RLAlgorithmBase.traj_waiting_hook() → deal_with_env() 调用链触发。
        """
        assert self._traj_lock_buf is not None
        # 将新数据合并进缓存的不完整 fragment
        traj_frag.update(self._traj_lock_buf)
        self._traj_lock_buf = None  # 清空锁缓存
        
        # 校验合并后的数据是完整的
        assert '_DONE_' in traj_frag
        assert '_SKIP_' in traj_frag
        
        # 送入正常的批处理流程
        self.batch_update(traj_frag=traj_frag)
