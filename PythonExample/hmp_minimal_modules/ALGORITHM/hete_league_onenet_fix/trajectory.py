# cython: language_level=3
"""
轨迹管理与 GAE（广义优势估计）计算模块
=============================================
核心作用：管理 RL 训练用的轨迹数据（单条轨迹 → 轨迹池管理器 → PPO 训练器）。

数据流：
  1. 每条并行环境的交互数据被逐帧记录到 trajectory 对象
  2. 一个 episode 结束后，trajectory 被标记为 readonly，放入 traj_pool
  3. TrajPoolManager.absorb_finalize_pool() 对已完成的轨迹做最终处理：
     - cut_tail：截断尾部预留空间，处理 NaN 死亡掩码，前推奖励
     - finalize：计算 GAE（Generalized Advantage Estimation）return
  4. BatchTrajManager 管理 n_env 个 live trajectory 的逐帧写入、
     完成后的触发 PPO 训练

类层次：
  TRAJ_BASE (ALGORITHM/common/traj.py)          ← 轨迹基类（字段注册/时间步/内存预分配）
    └─ trajectory (本文件)                      ← 异构场景定制 + GAE 计算
  TrajManagerBase (本文件)                       ← 单活轨迹管理基类
    └─ BatchTrajManager (本文件)                 ← 批量轨迹管理 + 训练触发

关键算法：GAE（Generalized Advantage Estimation）
  return_t = A_t + V_t
  A_t = δ_t + (γλ)δ_{t+1} + (γλ)^2δ_{t+2} + ...
  其中 δ_t = r_t + γV_{t+1} - V_t（TD 残差）
  γ = gamma（折扣因子），λ = tau（GAE 平滑参数）

异构适配：
  trajectory 存储了 hete_type/hete_pick/gp_sel_summary 等异构智能体特有字段，
  供 ppo_sampler 和 ppo 训练器使用。
"""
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
    单条异构智能体轨迹（继承 TRAJ_BASE）。

    负责：
    ① 记录每个时间步的 obs/action/reward/value/hete_type 等字段
    ② 处理死亡智能体的奖励前推（reward_push_forward）
    ③ 计算 GAE return（gae_finalize_return）
    ④ 截断无效帧（cut_tail）

    异构特有字段（由父类 TRAJ_BASE 的 remember() 动态注册）：
        hete_type:      智能体类型编码
        hete_pick:      异构网络选择索引
        gp_sel_summary: 策略原型（game piece）选择索引
        hete_obs:       异构观测特征

    Args:
        traj_limit: 轨迹最大长度（MaxEpisodeStep）
        env_id: 所属环境编号
    """
    def __init__(self, traj_limit, env_id):
        super().__init__(traj_limit, env_id)
        # reference_track_name: 用于 cut_tail 时判断有效帧的参考字段（默认 value）
        self.reference_track_name = 'value'

    def early_finalize(self):
        """
        标记轨迹为"未完成但需要提前结束"。
        用于对齐 episode 模式下某些线程提前结束时，需要 bootstrap 估计。
        """
        assert not self.readonly_lock   # 轨迹未锁定
        self.need_reward_bootstrap = True

    def set_terminal_obs(self, tobs):
        """保存 episode 结束时的 terminal 观测（用于 bootstrap）"""
        self.tobs = copy.deepcopy(tobs)

    def cut_tail(self):
        """
        截断轨迹尾部无效帧。
        
        流程：
        1. 调用父类 TRAJ_BASE.cut_tail() 截断预分配空间
        2. 若 need_reward_bootstrap，对提前结束的轨迹做 bootstrap 处理
        3. 根据 reference_track（value）的 NaN 标记找出无效时间步
        4. 若有死亡掩码（NaN → 智能体已死亡），将死亡帧的奖励前推到前一帧
        5. 裁剪 NaN 时间步，保留有效帧
        """
        super().cut_tail()              # 截断预分配空间
        TJ = lambda key: getattr(self, key)

        # ---- Step 1: 处理 need_reward_bootstrap ----
        # 当轨迹因对齐 episode 提前结束时，找到最后一个有效帧，
        # 记录其 value 作为 bootstrap_value，用于 GAE 计算中的 terminal bootstrap
        reference_track = getattr(self, self.reference_track_name)
        if self.need_reward_bootstrap:
            assert False, ('理论上不会执行到这里')
            # 找到最后一个非 NaN 位置
            T = np.where(~np.isnan(reference_track.squeeze()))[0][-1]
            self.boot_strap_value = {
                'bootstrap_value': TJ('value').squeeze()[T].copy(), 
            }
            assert not hasattr(self,'tobs')
            self.set_terminal_obs(TJ('g_obs')[T].copy())
            reference_track[T] = np.nan

        # ---- Step 2: 根据 NaN 标记删除无效帧 ----
        p_invalid = np.isnan(my_view(reference_track, [0, -1])).any(axis=-1)
        p_valid = ~p_invalid
        if p_invalid.all():   # 全部帧无效 → 标记为废弃轨迹
            self.deprecated_flag = True
            return

        # ---- Step 3: 奖励前推 ----
        # 死亡帧的奖励前推到前一帧（因为智能体死亡后观测变为 NaN，但奖励仍属于死亡时刻）
        reward = TJ('reward')
        for i in reversed(range(self.time_pointer)):
            if p_invalid[i] and i != 0:
                reward[i-1] += reward[i]; reward[i] = np.nan
        setattr(self, 'reward', reward)

        # ---- Step 4: 裁剪 NaN 帧，保留有效帧 ----
        for key in self.key_dict: 
            setattr(self, key, TJ(key)[p_valid])

    def reward_push_forward(self, dead_mask):
        """
        奖励前推：将死亡时刻的奖励前推到存活时刻。

        当智能体在第 t 帧死亡时，第 t 帧的观测变为 NaN（无效），
        但第 t 帧的奖励（来自前一步的动作）仍然有效，需前推到第 t-1 帧。

        Args:
            dead_mask: 形状 (time_pointer,) 的 bool 数组，True=该帧智能体死亡
        """
        if AlgorithmConfig.gamma_in_reward_forwarding:
            # 带折扣的前推：死亡帧的奖励乘以 gamma 后再前推
            gamma = AlgorithmConfig.gamma_in_reward_forwarding_value 
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i]*gamma, 0)
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])
        else:
            # 无折扣前推（直接累加）
            for i in reversed(range(self.time_pointer)):
                if i==0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i], 0)
                self.reward[i]    = np.where(dead_mask[i], 0, self.reward[i])

    def finalize(self):
        """
        轨迹最终化（在全部帧写入完成后调用）。

        流程：
        1. 锁定轨迹为只读
        2. 标记废弃（deprecated_flag）的轨迹不处理
        3. 计算死亡掩码（根据 obs 中的 NaN）
        4. 执行奖励前推（reward_push_forward）
        5. 计算 threat 字段：智能体受到的持续威胁计分
        6. 使用 GAE 计算 return

        threat 字段：
            统计智能体连续处于死亡威胁下的帧数上限（SAFE_LIMIT=11），
            用于辅助策略理解"受攻击持续时间"特征。
        """
        self.readonly_lock = True
        assert not self.deprecated_flag
        TJ = lambda key: getattr(self, key) 
        assert not np.isnan(TJ('reward')).any()

        # ---- Step 1: 计算死亡掩码 ----
        tmp = np.isnan(my_view(self.obs, [0,0,-1]))
        dead_mask = tmp.all(-1)

        # ---- Step 2: 奖励前推 ----
        self.reward_push_forward(dead_mask)

        # ---- Step 3: 计算 threat 计分 ----
        # 从后往前扫描，对连续死亡的帧累积 threat 分数
        threat = np.zeros(shape=dead_mask.shape) - 1
        assert dead_mask.shape[0] == self.time_pointer
        for i in reversed(range(self.time_pointer)):
            if i+1 < self.time_pointer:
                threat[:(i+1)] += (~(dead_mask[i+1]&dead_mask[i])).astype(np.int)
            elif i+1 == self.time_pointer:
                threat[:] += (~dead_mask[i]).astype(np.int)

        SAFE_LIMIT = 11
        threat = np.clip(threat, -1, SAFE_LIMIT)
        setattr(self, 'threat', np.expand_dims(threat, -1))

        # ---- Step 4: GAE 计算 return ----
        self.gae_finalize_return(reward_key='reward', value_key='value', new_return_name='return')

    def gae_finalize_return(self, reward_key, value_key, new_return_name):
        """
        使用 GAE（Generalized Advantage Estimation）计算 return。

        GAE 公式：
            δ_t = r_t + γ * V(s_{t+1}) - V(s_t)     # TD 残差
            A_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...  # 累积优势
            return_t = A_t + V(s_t)                   # return = 优势 + 价值

        参数：
            gamma: 折扣因子（AlgorithmConfig.gamma）
            tau:   GAE λ 参数（AlgorithmConfig.tau），控制偏差-方差权衡
                λ=0: 完全 bootstrap（高偏差、低方差）
                λ=1: 蒙特卡洛 return（低偏差、高方差）

        Args:
            reward_key: 奖励字段名（'reward'）
            value_key:  价值字段名（'value'）
            new_return_name: 返回字段名（'return'），计算结果将存入轨迹
        """
        gamma = AlgorithmConfig.gamma 
        tau = AlgorithmConfig.tau

        rewards = getattr(self, reward_key)
        value = getattr(self, value_key)
        length = rewards.shape[0]
        assert rewards.shape[0]==value.shape[0]

        # 维度对齐
        if rewards.ndim == value.ndim-1: 
            rewards = np.expand_dims(rewards, -1)

        # 初始化 return 数组
        setattr(self, new_return_name, np.zeros_like(value))
        self.key_dict.append(new_return_name)

        returns = getattr(self, new_return_name)

        # 若需要 bootstrap，使用保存的 terminal value
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        # 从后向前递推 GAE
        for step in reversed(range(length)):
            if step==(length-1):  # 最后一帧：没有 next_value，用 bootstrap
                value_preds_delta = rewards[step] + gamma * boot_strap      - value[step]
                gae = value_preds_delta
            else:
                value_preds_delta = rewards[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae
            returns[step] = gae + value[step]


class TrajPoolManager(object):
    """
    轨迹池管理器。

    职责：
        接收已完成的 trajectory 列表，依次执行：
        ① cut_tail：截断尾部，处理死亡掩码
        ② 过滤废弃轨迹（deprecated）
        ③ finalize：计算 GAE return

    Attributes:
        cnt: 处理的轨迹池批次数
    """
    def __init__(self):
        self.cnt = 0

    def absorb_finalize_pool(self, pool):
        """
        处理一个轨迹池中的所有 trajectory。

        Args:
            pool: 已完成轨迹的列表

        Returns:
            task: 任务列表 ['train']
            pool: 处理后的轨迹池（废弃轨迹已被过滤）
        """
        for traj_handle in pool:
            traj_handle.cut_tail()
        pool = list(filter(lambda traj: not traj.deprecated_flag, pool))
        for traj_handle in pool: 
            traj_handle.finalize()
        self.cnt += 1
        task = ['train']
        return task, pool


class TrajManagerBase(object):
    """
    单活轨迹管理基类。

    管理 n_env 条 live trajectory（正在收集中的轨迹），
    每帧调用 batch_update() 将新数据 feed 到对应的 trajectory 中。

    数据属性：
        traj_pool: 已完成的轨迹列表（等待 TrajPoolManager 处理）
        live_trajs: 当前正在收集中的 trajectory 列表（长度 = n_env）
        registered_keys: 已注册的字段名集合（用于完整性校验）

    Args:
        n_env: 并行环境数
        traj_limit: 轨迹最大长度
    """
    def __init__(self, n_env, traj_limit):
        self.n_env = n_env
        self.traj_limit = traj_limit
        self.update_cnt = 0
        self.traj_pool = []                                        # 已完成轨迹池
        self.registered_keys = []                                  # 注册字段列表
        self.live_trajs = [trajectory(self.traj_limit, env_id=i) for i in range(self.n_env)]  # 活轨迹
        self.live_traj_frame = [0 for _ in range(self.n_env)]     # 各轨迹的当前帧计数
        self._traj_lock_buf = None                                  # 用于拆分 hook 的临时缓冲区
        self.patience = 1000                                       # 完整性检查的耐心次数
        pass
    
    def __check_integraty(self, traj_frag):
        """
        完整性检查：验证 traj_frag 包含所有已注册的字段。
        新字段会被自动注册到 registered_keys。
        """
        if self.patience < 0: 
            return  # 超过耐心次数后不再检查
        self.patience -= 1
        for key in traj_frag:
            if key not in self.registered_keys and (not key.startswith('_')):
                self.registered_keys.append(key)
        for key in self.registered_keys:
            assert key in traj_frag, ('字段丢失:', key)

    def batch_update(self, traj_frag):
        """
        批量更新所有活轨迹（每帧调用一次）。

        从 traj_frag 中解析出 _DONE_/_SKIP_/_TOBS_ 等控制标志，
        将各帧数据写入对应的 live_trajs。

        Args:
            traj_frag: 轨迹片段字典，包含：
                - 所有观测/动作/价值等字段（按线程维度组织）
                - _DONE_: 各线程是否完成 episode
                - _SKIP_: 各线程是否被暂停
                - _TOBS_: 完成时的 terminal 观测
        """
        self.__check_integraty(traj_frag)
        done = traj_frag['_DONE_']; traj_frag.pop('_DONE_')  # episode 完成标志
        skip = traj_frag['_SKIP_']; traj_frag.pop('_SKIP_')  # 线程暂停标志
        tobs = traj_frag['_TOBS_']; traj_frag.pop('_TOBS_')  # terminal 观测

        # 标量 → 列表
        if isinstance(done, bool): done = [done for i in range(self.n_env)]
        if isinstance(skip, bool): skip = [skip for i in range(self.n_env)]
        n_active = sum(~skip)

        # ---- 将数据逐帧写入活轨迹 ----
        cnt = 0
        for env_i in range(self.n_env):
            if skip[env_i]: continue
            frag_index = cnt; cnt += 1
            env_index = env_i
            traj_handle = self.live_trajs[env_index]
            for key in traj_frag:
                self.traj_remember(traj_handle, key=key, content=traj_frag[key],
                                   frag_index=frag_index, n_active=n_active)
            self.live_traj_frame[env_index] += 1
            traj_handle.time_shift()

            # 若此线程的 episode 完成，将轨迹移入 traj_pool
            if done[env_i]:
                assert tobs[env_i] is not None
                traj_handle.set_terminal_obs(tobs[env_i])
                self.traj_pool.append(traj_handle)
                # 创建新的活轨迹
                self.live_trajs[env_index] = trajectory(self.traj_limit, env_id=env_index)
                self.live_traj_frame[env_index] = 0

    def traj_remember(self, traj, key, content, frag_index, n_active):
        """
        将一帧数据写入 trajectory。
        支持扁平键名和二级字典（key>sub_key）两种格式。

        Args:
            traj: trajectory 对象
            key: 字段名
            content: 字段值（若为 dict，递归展开为 key>sub_key 格式）
            frag_index: 当前帧在活跃线程中的索引
            n_active: 活跃线程数
        """
        if content is None: 
            traj.remember(key, None)
        elif isinstance(content, dict):
            # 二级字典 → 递归展开为 'mainkey>subkey' 格式
            for sub_key in content: 
                self.traj_remember(traj, "".join((key , ">" , sub_key)), 
                                   content=content[sub_key], 
                                   frag_index=frag_index, n_active=n_active)
        else:
            assert n_active == len(content), ('长度不匹配')
            traj.remember(key, content[frag_index])


class BatchTrajManager(TrajManagerBase):
    """
    批量轨迹管理器（集成训练触发）。

    在 TrajManagerBase 的基础上增加：
    ① 通过 trainer_hook 将轨迹池传递给 PPO 训练器
    ② hook 机制的 unlock_fn（延迟数据补全）
    ③ 训练条件触发（can_exec_training：轨迹数量 >= train_traj_needed）

    Notes:
        feed_traj_framedata 支持两种模式：
        - require_hook=False: 轨迹片段完整（含 reward），直接 batch_update
        - require_hook=True:  轨迹片段不完整（缺 reward），锁定等待后续补全
    
    Args:
        n_env: 并行环境数
        traj_limit: 轨迹最大长度
        trainer_hook: PPO 训练器回调函数（train_on_traj）
    """
    def __init__(self, n_env, traj_limit, trainer_hook):
        super().__init__(n_env, traj_limit)
        self.trainer_hook = trainer_hook
        self.traj_limit = traj_limit
        self.train_traj_needed = AlgorithmConfig.train_traj_needed
        self.pool_manager = TrajPoolManager()

    def update(self, traj_frag, index):
        """
        按指定索引更新部分活轨迹。
        与 batch_update 整批更新不同，此方法只更新 index 指定的环境。

        Args:
            traj_frag: 轨迹片段
            index: 需要更新的环境索引列表
        """
        assert traj_frag is not None
        for j, env_i in enumerate(index):
            traj_handle = self.live_trajs[env_i]
            for key in traj_frag:
                if traj_frag[key] is None:
                    assert False, key
                if isinstance(traj_frag[key], dict):
                    # 二级字典
                    for sub_key in traj_frag[key]:
                        content = traj_frag[key][sub_key][j]
                        traj_handle.remember(key + ">" + sub_key, content)
                else:
                    content = traj_frag[key][j]
                    traj_handle.remember(key, content)
            self.live_traj_frame[env_i] += 1
            traj_handle.time_shift()

    def feed_traj_framedata(self, traj_frag, require_hook=False):
        """
        数据入口：接收一帧轨迹片段并写入活轨迹。

        两种模式：
        - require_hook=False（完整模式）: traj_frag 包含全部数据（含 reward）
        - require_hook=True（hook 模式）: traj_frag 不完整，锁定并返回 unlock_fn，
          等待后续的 reward 补全后统一写入

        Args:
            traj_frag: 轨迹片段
            require_hook: 是否使用 hook 机制

        Returns:
            若 require_hook=True，返回 unlock_fn 回调函数
            否则返回 None
        """
        assert self._traj_lock_buf is None
        if require_hook: 
            # Hook 模式：轨迹片段不完整（缺 reward），先锁定等待
            assert '_SKIP_' in traj_frag
            assert '_DONE_' not in traj_frag
            assert 'reward' not in traj_frag
            self._traj_lock_buf = traj_frag
            return self.unlock_fn
        else:
            # 完整模式：直接写入
            assert '_DONE_' in traj_frag
            assert '_SKIP_' in traj_frag
            self.batch_update(traj_frag=traj_frag)
            return

    def clear_traj_pool(self):
        """
        清空轨迹池（仅截断/最终化，不触发训练）。
        用于测试模式或手动管理场景。
        """
        print('更新 %d'%self.update_cnt)
        _, self.traj_pool = self.pool_manager.absorb_finalize_pool(pool=self.traj_pool)
        self.traj_pool = []
        return self.update_cnt

    def train_and_clear_traj_pool(self):
        """
        训练并清空轨迹池。

        流程：
        1. 用 TrajPoolManager 处理所有已完成轨迹
        2. 调用 trainer_hook（即 PPO.train_on_traj）
        3. 清空轨迹池
        4. 更新计数

        Returns:
            更新后的 update_cnt
        """
        print('更新 %d'%self.update_cnt)

        current_task_l, self.traj_pool = self.pool_manager.absorb_finalize_pool(
            pool=self.traj_pool)
        for current_task in current_task_l:
            ppo_update_cnt = self.trainer_hook(self.traj_pool, current_task)

        self.traj_pool = []
        self.update_cnt += 1
        return self.update_cnt

    def can_exec_training(self):
        """判断是否满足训练触发条件（轨迹数量 >= train_traj_needed）"""
        if len(self.traj_pool) >= self.train_traj_needed:  
            return True
        else:  
            return False

    def unlock_fn(self, traj_frag):
        """
        Hook 模式的解锁函数。
        在收到缺失的 reward 数据后，补全之前锁定的轨迹片段并批量写入。
        """
        assert self._traj_lock_buf is not None
        traj_frag.update(self._traj_lock_buf)   # 合并之前锁定的数据
        self._traj_lock_buf = None
        assert '_DONE_' in traj_frag
        assert '_SKIP_' in traj_frag
        self.batch_update(traj_frag=traj_frag)
