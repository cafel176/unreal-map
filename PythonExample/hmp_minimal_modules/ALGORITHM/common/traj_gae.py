# cython: language_level=3
"""
轨迹管理与 GAE Return 计算模块 (Trajectory Management & GAE)

本模块实现了强化学习中 Rollout 数据的完整生命周期管理:

核心组件:
1. **trajectory 类**: 单条轨迹的数据容器，存储一个完整 episode 的交互数据
2. **TrajManagerBase**: 轨迹池管理基类，管理多个并行环境的轨迹
3. **BatchTrajManager**: 批量轨迹管理器，支持训练触发和轨迹池清理

关键功能:
- 轨迹数据的动态记录与存储
- 死亡智能体的掩码处理（reward 前推机制）
- GAE (Generalized Advantage Estimation) 计算 return 和 advantage
- 策略共振 (Policy Resonance) 模式的多级别 value/return 支持
- 轨迹有效性验证与废弃处理

数据流:
    环境 → traj_frag → TrajManager.batch_update() → trajectory.remember()
                                            ↓
                              (收集满足够数量后)
                                            ↓
              BatchTrajManager.train_and_clear_traj_pool()
                                            ↓
              trajectory.finalize() → GAE 计算返回值 → 送入 PPO 训练
"""

import numpy as np
import copy
from UTIL.colorful import *
from UTIL.tensor_ops import my_view, repeat_at, gather_righthand  # 张量操作工具
from ALGORITHM.common.traj import TRAJ_BASE                       # 导入轨迹基础类


class trajectory(TRAJ_BASE):
    """
    单条轨迹数据容器 (Single Trajectory Data Container)

    继承自 TRAJ_BASE，在基础轨迹功能之上增加了:
    - 智能体存活状态管理 (dead_mask)
    - Reward 前推机制（死亡智能体的 reward 传递给前一时刻的自己）
    - GAE Return 计算（支持标准模式和策略共振模式）
    - 威胁度计算 (threat)
    - 轨迹裁剪与有效性验证

    Attributes:
        agent_alive_reference (str): 存活状态字段名，默认 'alive'
        alg_cfg: 算法配置对象，包含 gamma, tau 等 GAE 参数
        tobs: 终端观测（episode 结束时的最终状态）
        need_reward_bootstrap: 是否需要 bootstrap value estimation
        dead_mask_check: 类变量，控制死亡掩码检查是否启用
        deprecated_flag: 标记该轨迹是否应被废弃
    """
    dead_mask_check = True  # 类级别的开关：确认死亡掩码是否正常工作

    def __init__(self, traj_limit, env_id, alg_cfg):
        """
        初始化轨迹

        Args:
            traj_limit (int): 轨迹最大长度（时间步上限）
            env_id (int): 所属环境的 ID 编号
            alg_cfg: 算法配置对象，包含训练超参数
        """
        super().__init__(traj_limit, env_id)
        self.agent_alive_reference = 'alive'  # 存活状态字段的属性名
        self.alg_cfg = alg_cfg                 # 引用算法配置

    def early_finalize(self):
        """
        提前终结标记

        当轨迹因异常情况需要提前结束时调用。
        标记此轨迹需要 reward bootstrap（用估计值替代缺失的末尾数据）。
        """
        assert not self.readonly_lock   # 确保轨迹还未被锁定为只读
        self.need_reward_bootstrap = True  # 启用 bootstrap 模式

    def set_terminal_obs(self, tobs):
        """
        设置终端观测 (Terminal Observation)

        在 episode 结束时调用，保存最终状态用于 Bootstrap Value Estimation。

        Args:
            tobs: episode 结束时的最终状态观测
        """
        # 使用深拷贝避免后续修改影响原始数据
        self.tobs = copy.deepcopy(tobs)

    def cut_tail(self):
        """
        截断轨迹尾部 + 无效时间点清理

        处理流程:
        1. 调用父类方法截去预分配但未使用的空间
        2. 根据 alive 掩码检测无效时间点（所有智能体都死亡的时刻）
        3. 对于非完全有效的轨迹，将无效位置的 reward 向前推移
        4. 裁剪掉所有无效时间点的数据
        5. 更新 time_pointer 为有效时间步数
        """
        # Step 1: 调用父类的基础截断（移除未使用的预留空间）
        super().cut_tail()

        # 辅助函数: 通过键名获取对应的属性值
        TJ = lambda key: getattr(self, key)

        # Step 2: 获取智能体存活状态矩阵
        # 形状: (time_pointer, n_agent)，True 表示存活，False 表示已死亡
        agent_alive = getattr(self, self.agent_alive_reference)
        assert len(agent_alive.shape) == 2, "存活状态应为 2D (时间, 智能体)"

        # 正常情况下不应进入 bootstrap 分支
        if self.need_reward_bootstrap:
            assert False, ('如果一切正常不应到达这里')

        # Step 3: 判断每个时间点是否有至少一个存活的智能体
        p_valid = agent_alive.any(axis=-1)      # 每时刻至少一人生效 → True
        p_invalid = ~p_valid                    # 所有人都阵亡 → True（无效时刻）

        is_fully_valid_traj = (p_valid[-1] == True)  # 最后时刻有效说明是完整轨迹

        # 如果整个轨迹都是无效的（极端情况），标记为废弃
        if p_invalid.all():
            self.deprecated_flag = True
            return

        # Step 4: 对于不完全有效的轨迹，执行 reward 前推
        # 场景: 某个时刻某智能体死亡，其 reward 应该传递给前一时刻的自己
        if not is_fully_valid_trait:
            reward = TJ('reward')
            # 从后向前遍历，将无效位置的 reward 加到前一个有效位置
            for i in reversed(range(self.time_pointer)):
                if p_invalid[i] and i != 0:     # 当前位置无效且不是第一步
                    reward[i-1] += reward[i]    # reward 前推
                    reward[i] = np.nan          # 原位置置为 NaN
            setattr(self, 'reward', reward)     # 写回更新后的 reward

        # Step 5: 裁剪所有字段，只保留有效时间点的数据
        for key in self.key_dict:
            setattr(self, key, TJ(key)[p_valid])

        # Step 6: 更新时间指针为有效步数
        if not is_fully_valid_traj:
            self.time_pointer = p_valid.sum()
        # 完成

    def reward_push_forward(self, dead_mask):
        """
        Reward 前推操作 - 将死亡智能体的 reward 向前传递

        在 finalize 阶段调用，用于正确处理死亡后的 reward 分配。

        逻辑:
        - 从最后一帧向前遍历
        - 若 dead_mask[i] 为 True（该帧中智能体已死），则:
            - 将 reward[i] * gamma^discount 加到 reward[i-1]
            - 将 reward[i] 清零

        这确保了死亡时刻的 terminal reward 能被合理地归因到之前的决策。

        Args:
            dead_mask (ndarray): 死亡掩码，形状 (time, n_agent)
                True 表示该时刻该智能体已死亡
        """
        if self.alg_cfg.gamma_in_reward_forwarding:
            # 使用折扣因子进行前推（带衰减）
            gamma = self.alg_cfg.gamma_in_reward_forwarding_value
            for i in reversed(range(self.time_pointer)):
                if i == 0: continue  # 第一步无法再向前推
                # dead_mask[i]==True 时: reward[i] * gamma 加到 reward[i-1]，reward[i] 置零
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i]*gamma, 0)
                self.reward[i] = np.where(dead_mask[i], 0, self.reward[i])
        else:
            # 不使用折扣因子，直接全量前推
            for i in reversed(range(self.time_pointer)):
                if i == 0: continue
                self.reward[i-1] += np.where(dead_mask[i], self.reward[i], 0)
                self.reward[i] = np.where(dead_mask[i], 0, self.reward[i])
        return


    '''
        轨迹终结处理 (Finalize)

        这是轨迹生命周期中的关键步骤，在所有数据收集完成后、送入训练之前调用。

        处理内容:
        1. 锁定轨迹（禁止后续写入）
        2. 数据完整性检查（无 NaN reward）
        3. 生成死亡掩码并执行 reward 前推
        4. 计算威胁度指标 (threat)
        5. 执行 GAE 计算 return（标准模式或策略共振模式）
    '''
    def finalize(self):
        """终结轨迹并进行 GAE Return 计算"""
        # Step 1: 锁定为只读
        self.readonly_lock = True
        assert not self.deprecated_flag  # 不应处理废弃的轨迹

        # 辅助函数
        TJ = lambda key: getattr(self, key)

        # Step 2: 检查 reward 中是否存在 NaN
        assert not np.isnan(TJ('reward')).any(), "Reward 中存在 NaN!"

        # Step 3: 获取死亡掩码
        # agent_alive: True=存活, False=死亡; 取反得到 dead_mask
        agent_alive = getattr(self, self.agent_alive_reference)
        dead_mask = ~agent_alive

        # 首次运行时检查: 确认确实存在智能体死亡的机制
        if trajectory.dead_mask_check:
            trajectory.dead_mask_check = False
            if not dead_mask.any():
                assert False, "确认一下: 你的场景中智能体真的不会死亡吗？如果是请删除此检查"

        # Step 4: 执行 reward 前推（处理死亡智能体的 reward 分配）
        self.reward_push_forward(dead_mask)

        # Step 5: 计算威胁度 (threat)
        # threat 衡量的是"当前时刻距离最近一次有人死亡过了多久"
        # 用途: 作为辅助特征帮助策略网络理解局势紧迫程度
        threat = np.zeros(shape=dead_mask.shape) - 1  # 初始化为 -1

        assert dead_mask.shape[0] == self.time_pointer  # 时间维度匹配

        # 反向累加: 从后向前统计连续存活步数
        for i in reversed(range(self.time_pointer)):
            if i+1 < self.time_pointer:
                # 中间步骤: 如果当前或下一步有变化（有人死亡或复活），threat+1
                threat[:(i+1)] += (~(dead_mask[i+1] & dead_mask[i])).astype(np.int)
            elif i+1 == self.time_pointer:
                # 最后一步: 只要当前存活就 +1
                threat[:] += (~dead_mask[i]).astype(np.int)

        # 裁剪到安全范围 [−1, 8]，防止数值过大
        SAFE_LIMIT = 8
        threat = np.clip(threat, -1, SAFE_LIMIT)

        # 扩展维度以便与其他特征对齐: (T, n_agent) -> (T, n_agent, 1)
        setattr(self, 'threat', np.expand_dims(threat, -1))

        # Step 6: GAE Return 计算
        # 根据是否启用策略共振选择不同的计算模式
        if self.alg_cfg.use_policy_resonance:
            # 策略共振模式: 使用多级别的 BAL (Balanced) value 进行计算
            self.gae_finalize_return_pr(
                reward_key='reward',
                value_key='BAL_value_all_level',
                new_return_name='BAL_return_all_level'
            )
        else:
            # 标准 PPO 模式: 使用单一 value 进行计算
            self.gae_finalize_return(
                reward_key='reward',
                value_key='value',
                new_return_name='return'
            )
        return


    '''
        ========== GAE Return 计算（标准模式）==========

        Generalized Advantage Estimation (GAE) 是一种平衡偏差-方差权衡的优势函数估计方法。

        核心公式:
            δ_t = r_t + γ * V(s_{t+1}) - V(s_t)           (TD Error)
            A_t = Σ_{l=0}^{∞} (γ*λ)^l * δ_{t+l}           (GAE Advantage)
            R_t = A_t + V(s_t)                             (Return = Advantage + Value)

        其中:
            γ (gamma): 折扣因子，决定未来奖励的重要程度
            λ (tau/GAE lambda): 平衡参数
                - λ→0: 低方差高偏差（类似 TD 学习）
                - λ→1: 高方差低偏差（类似 Monte Carlo）
                - 通常取 0.95 左右

        Args:
            reward_key (str): reward 字段名
            value_key (str): value 字段名（Critic 输出的状态价值）
            new_return_name (str): 计算结果的存储字段名
    '''
    def gae_finalize_return(self, reward_key, value_key, new_return_name):
        """
        使用 GAE 算法计算 Return（标准模式）

        计算过程（从最后一步反向递推）:
            最后一帧: gae = r_last + γ * bootstrap - V_last
            其他帧:   gae = (r_t + γ*V_{t+1} - V_t) + γ*λ*gae_{t+1}
            return_t = gae + V_t
        """
        # --- 读取 GAE 参数 ---
        gamma = self.alg_cfg.gamma   # 折扣因子，通常 0.99
        tau = self.alg_cfg.tau       # GAE lambda 参数，通常 0.95

        # --- 读取原始数据 ---
        rewards = getattr(self, reward_key)  # 奖励序列
        value = getattr(self, value_key)     # 价值序列

        # --- 维度校验 ---
        length = rewards.shape[0]
        assert rewards.shape[0] == value.shape[0]

        # 自动处理维度不匹配的情况（如 reward 缺少最后一维）
        if rewards.ndim == value.ndim-1:
            rewards = np.expand_dims(rewards, -1)

        # --- 初始化结果数组 ---
        setattr(self, new_return_name, np.zeros_like(value))
        self.key_dict.append(new_return_name)
        returns = getattr(self, new_return_name)

        # --- Bootstrap value（用于截断处理的轨迹）---
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        # === 核心: 反向递推计算 GAE ===
        for step in reversed(range(length)):
            if step == (length - 1):
                # 最后一帧: 使用 bootstrap value 或 0 作为下一状态的估值
                value_preds_delta = rewards[step] + gamma * boot_strap - value[step]
                gae = value_preds_delta
            else:
                # 普通帧: 标准 TD error + 衰减累积
                value_preds_delta = rewards[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae  # GAE 递推公式

            # Return = Advantage + Baseline Value
            returns[step] = gae + value[step]


    '''
        ========== GAE Return 计算（策略共振模式）==========
        
        Policy Resonance (策略共振) 是本项目的一项创新，
        允许在不同"精度级别"上同时维护多套 value estimate。

        核心思想:
        - 不同训练阶段可能需要不同精度的 value 估计
        - 早期阶段: 粗略估计即可，允许更多探索
        - 后期阶段: 需要精确估计以精细优化
        
        实现:
        - BAL_value_all_level: 多级别价值估计，形状 (T, n_agent, precision_levels)
        - 每个级别独立计算 GAE return
        - 训练时根据当前阶段随机选择一个级别使用

        Args:
            同 gae_finalize_return，但 value_key 对应的是多维价值
    '''
    def gae_finalize_return_pr(self, reward_key, value_key, new_return_name):
        """
        使用 GAE 算法计算 Return（策略共振 / 多精度模式）

        与标准模式的区别:
        1. Value 是多维度的 (T, n_agent, precision_levels)
        2. 每个 precision level 独立计算一套 return
        3. 最终通过 randl（随机级别索引）选择具体使用哪一级
        """
        # --- 读取参数 ---
        gamma = self.alg_cfg.gamma
        tau = self.alg_cfg.tau

        # --- 深拷贝并重塑 Value ---
        # 原始形状可能为 (T, n_agent, precision_levels) 或其他变体
        BAL_value_all_level = copy.deepcopy(getattr(self, value_key))
        # 重塑为 (batch=T*n_agent, precision_levels, 1) 以便批量处理
        value = my_view(BAL_value_all_level, [0, -1, 1])

        # --- 处理 Reward: 广播到所有精度级别 ---
        rewards_cp = copy.deepcopy(getattr(self, reward_key))
        if rewards_cp.ndim == value.ndim-1:
            rewards_cp = np.expand_dims(rewards_cp, -1)
        assert rewards_cp.shape[-1] == 1  # reward 的最后一维应为 1

        n_agent = rewards_cp.shape[-2]
        assert BAL_value_all_level.shape[-2] == n_agent
        assert BAL_value_all_level.shape[-1] == self.alg_cfg.distribution_precision

        # 将 reward 复制到所有精度级别
        rewards_cp = repeat_at(rewards_cp.squeeze(-1), -1, self.alg_cfg.distribution_precision)
        rewards_cp = my_view(rewards_cp, [0, -1, 1])

        # --- GAE 计算（逻辑同标准模式，但在多级别上并行）---
        length = rewards_cp.shape[0]
        returns = np.zeros_like(value)
        boot_strap = 0 if not self.need_reward_bootstrap else self.boot_strap_value['bootstrap_'+value_key]

        for step in reversed(range(length)):
            if step == (length - 1):
                value_preds_delta = rewards_cp[step] + gamma * boot_strap - value[step]
                gae = value_preds_delta
            else:
                value_preds_delta = rewards_cp[step] + gamma * value[step + 1] - value[step]
                gae = value_preds_delta + gamma * tau * gae
            returns[step] = gae + value[step]

        # --- 重塑回 (T, n_agent, precision_levels) 并保存 ---
        returns = my_view(returns, [0, n_agent, self.alg_cfg.distribution_precision])
        setattr(self, new_return_name, returns)  # 存储: BAL_return_all_level
        self.key_dict.append(new_return_name)

        # --- 选择具体使用的级别 ---
        # randl 是随机生成的级别索引，用于在训练时实现"策略共振"
        def select_value_level(BAL_all_level, randl):
            """
            根据随机级别索引从多级别数据中选择特定级别

            Args:
                BAL_all_level (ndarray): 全级别数据 (T, n_agent, n_levels)
                randl (ndarray): 级别索引 (T,) 或可广播的形状

            Returns:
                选定级别的数据 (T, n_agent, 1)
            """
            n_agent = BAL_all_level.shape[1]
            tmp_index = np.expand_dims(repeat_at(randl, -1, n_agent), -1)
            return gather_righthand(src=BAL_all_level, index=tmp_index, check=False)

        # 分别选择 value 和 return 的对应级别
        self.value_selected = select_value_level(
            BAL_all_level=self.BAL_value_all_level,
            randl=self.randl
        )
        self.return_selected = select_value_level(
            BAL_all_level=self.BAL_return_all_level,
            randl=self.randl
        )


'''
================================================================================
                        轨迹池管理模块 (Trajectory Pool Manager)
================================================================================
'''


class TrajManagerBase(object):
    """
    轨迹池管理基类 (Base Trajectory Manager)

    管理 N 个并行环境实例的轨迹收集、存储和维护。

    核心职责:
    1. 维护 live_trajs: 每个环境一条正在活跃的轨迹
    2. 当某个环境 episode 结束时，将该轨迹移入 traj_pool（已完成轨迹池）
    3. 提供数据完整性检查机制

    Attributes:
        alg_cfg: 算法配置
        n_env (int): 并行环境数量
        traj_limit (int): 单条轨迹最大长度
        update_cnt (int): 已执行的训练更新次数
        traj_pool (list): 已完成待训练的轨迹列表
        registered_keys (list): 已注册的数据字段名（用于完整性校验）
        live_trajs (list): 各环境当前活跃的轨迹对象列表
        live_traj_frame (list): 各环境当前轨迹的时间步计数
        patience (int): 完整性检查的有效步数
    """

    def __init__(self, n_env, traj_limit, alg_cfg):
        """
        初始化轨迹管理器

        Args:
            n_env (int): 并行环境数量
            traj_limit (int): 单条轨迹最大长度限制
            alg_cfg: 算法配置对象
        """
        self.alg_cfg = alg_cfg
        self.n_env = n_env                          # 环境实例数
        self.traj_limit = traj_limit                # 轨迹长度上限
        self.update_cnt = 0                         # 训练轮次计数器
        self.traj_pool = []                         # 已完成的轨迹池
        self.registered_keys = []                   # 已注册的字段名（用于完整性校验）
        
        # 为每个环境创建一条初始活跃轨迹
        self.live_trajs = [
            trajectory(self.traj_limit, env_id=i, alg_cfg=self.alg_cfg)
            for i in range(self.n_env)
        ]
        self.live_traj_frame = [0 for _ in range(self.n_env)]  # 各环境的帧计数
        self._traj_lock_buf = None                           # 轨迹锁缓冲区
        self.patience = 1000                                 # 校验容错步数

    def __check_integraty(self, traj_frag):
        """
        检查轨迹片段的数据完整性

        功能:
        1. 记录首次出现的字段名到 registered_keys
        2. 后续每次检查所有已注册字段是否都存在于当前片段中

        用于调试: 检测某些字段在某些时间步突然消失的问题

        Args:
            traj_frag (dict): 待检查的轨迹片段
        """
        if self.patience < 0:
            return  # 超过容错次数后停止检查

        self.patience -= 1

        # 注册新出现的字段
        for key in traj_frag:
            if key not in self.registered_keys and (not key.startswith('_')):
                self.registered_keys.append(key)

        # 检查已注册字段是否全部存在
        for key in self.registered_keys:
            assert key in traj_frag, ('这个字段有时会从 traj_frag 中消失:', key)


    def batch_update(self, traj_frag):
        """
        批量更新所有环境的轨迹数据

        这是每一步环境交互后的核心数据处理入口。

        处理流程:
        1. 提取特殊标志位 (done/skip/tobs)
        2. 将布尔标量扩展为列表（适配多环境）
        3. 遍历每个活跃环境，将数据填入对应轨迹
        4. 处理 done 事件: 结束旧轨迹、创建新轨迹

        Args:
            traj_frag (dict): 包含所有环境这一步数据的字典
                键名示例: obs, action, reward, done, value, ...
                特殊键: _DONE_, _SKIP_, _TOBS_
                数组第一维大小应为 n_active (活跃环境数)
        """
        # ---- 提取特殊标志位并从 frag 中移除 ----
        done = traj_frag['_DONE_']; traj_frag.pop('_DONE_')   # Episode 结束标志
        skip = traj_frag['_SKIP_']; traj_frag.pop('_SKIP_')   # 跳过/冻结标志
        tobs = traj_frag['_TOBS_']; traj_frag.pop('_TOBS_')   # 终端观测

        # ---- 布尔标量转列表（兼容单环境情况）----
        if isinstance(done, bool):
            done = [done for _ in range(self.n_env)]
        if isinstance(skip, bool):
            skip = [skip for _ in range(self.n_env)]

        # 统计活跃环境数量
        n_active = sum(~skip)

        # ---- 遍历每个环境，填充轨迹数据 ----
        cnt = 0  # 活跃环境计数器（用于索引 frag 中的数据）
        for env_i in range(self.n_env):
            if skip[env_i]:
                continue  # 跳过冻结的环境

            # 获取当前环境和其在 frag 数据中的索引位置
            frag_index = cnt; cnt += 1
            env_index = env_i
            traj_handle = self.live_trajs[env_index]  # 该环境的活跃轨迹

            # 将每个字段的数据记入轨迹
            for key in traj_frag:
                self.traj_remember(
                    traj_handle,
                    key=key,
                    content=traj_frag[key],
                    frag_index=frag_index,  # 在 batch 中的位置
                    n_active=n_active       # 活跃总数（用于校验）
                )

            # 更新该环境的帧计数
            self.live_traj_frame[env_index] += 1
            traj_handle.time_shift()  # 推进轨迹的时间指针

            # ---- 处理 Episode 结束事件 ----
            if done[env_i]:
                assert tobs[env_i] is not None  # 必须提供终端观测
                # 保存终端观测
                traj_handle.set_terminal_obs(tobs[env_i])
                # 将完成轨迹移入轨迹池
                self.traj_pool.append(traj_handle)
                # 创建新的空轨迹替换旧的
                self.live_trajs[env_index] = trajectory(
                    self.traj_limit, env_id=env_index, alg_cfg=self.alg_cfg
                )
                # 重置帧计数
                self.live_traj_frame[env_index] = 0

    def traj_remember(self, traj, key, content, frag_index, n_active):
        """
        将单个字段的数据记入指定轨迹

        支持三种数据类型:
        1. None: 记录空值
        2. dict: 递归展开嵌套字典（如 {'info': {'subkey': data}} → 'info>subkey'）
        3. array/tensor: 取出对应环境的部分存入

        Args:
            traj (trajectory): 目标轨迹对象
            key (str): 字段名
            content: 字段内容（可以是任意类型）
            frag_index (int): 当前环境在 batch 中的索引
            n_active (int): 活跃环境总数（用于校验数据长度）
        """
        if content is None:
            # 空值: 直接记录 None
            traj.remember(key, None)
        elif isinstance(content, dict):
            # 嵌套字典: 递归展开，用 '>' 连接层级
            for sub_key in content:
                self.traj_remember(
                    traj,
                    "".join((key, ">", sub_key)),
                    content=content[sub_key],
                    frag_index=frag_index,
                    n_active=n_active
                )
        else:
            # 普通数组: 校验长度后取出对应环境的切片
            assert n_active == len(content), ('数据长度错误')
            traj.remember(key, content[frag_index])  # 只取当前环境的数据



class BatchTrajManager(TrajManagerBase):
    """
    批量轨迹管理器 (Batch Trajectory Manager with Training Trigger)

    在 TrajManagerBase 的基础上增加训练触发能力:
    - 监控轨迹池大小
    - 当积累足够多的轨迹时触发训练
    - 训练完成后清空轨迹池

    典型使用流程:
    ```
    while training:
        manager.feed_traj(traj_fragment)     # 每步喂入数据
        if manager.can_exec_training():      # 检查是否满足训练条件
            manager.train_and_clear_pool()   # 触发训练并清理
    ```

    Additional Attributes:
        trainer_hook: 训练回调函数，接收轨迹池数据并执行实际的网络更新
    """

    def __init__(self, n_env, traj_limit, trainer_hook, alg_cfg):
        """
        初始化批量轨迹管理器

        Args:
            n_env (int): 并行环境数量
            traj_limit (int): 单条轨迹最大长度
            trainer_hook (callable): 训练回调函数，签名: hook(traj_pool_list, mode_str)
            alg_cfg: 算法配置对象
        """
        super().__init__(n_env, traj_limit, alg_cfg)
        self.trainer_hook = trainer_hook  # 训练回调（通常指向 PPO 的 train 函数）
        self.traj_limit = traj_limit

    def feed_traj(self, traj_frag, require_hook=False):
        """
        喂入轨迹数据（对外主入口）

        Args:
            traj_frag (dict): 一帧的轨迹数据
            require_hook (bool): 是否要求 hook 回调（已废弃，始终为 False）
        """
        if require_hook:
            raise ModuleNotFoundError("不再支持 hook 模式")
        assert self._traj_lock_buf is None  # 确保没有锁冲突
        assert '_DONE_' in traj_frag         # 必须包含 done 标志
        assert '_SKIP_' in traj_frag         # 必须包含 skip 标志

        # 调用父类的批量更新方法
        self.batch_update(traj_frag=traj_frag)
        return


    def train_and_clear_traj_pool(self):
        """
        触发训练并清理轨迹池

        流程:
        1.对所有已完成轨迹执行 cut_tail()（截断尾部）
        2. 过滤掉废弃的轨迹
        3.对所有轨迹执行 finalize()（GAE 计算等）
        4. 调用 trainer_hook 进行实际训练
        5. 清空轨迹池，增加更新计数

        Returns:
            int: 本次更新后的累计更新次数 (update_cnt)
        """
        print('do update %d' % self.update_cnt)

        # Step 1: 截断所有轨迹的尾部（去除预分配的空白空间）
        for traj_handle in self.traj_pool:
            traj_handle.cut_tail()

        # Step 2: 过滤废弃轨迹（如完全无效的轨迹）
        self.traj_pool = list(filter(lambda traj: not traj.deprecated_flag, self.traj_pool))

        # Step 3: 终结处理（GAE 计算、reward 前推等）
        for traj_handle in self.traj_pool:
            traj_handle.finalize()

        # Step 4: 调用训练回调，将轨迹池交给算法进行学习
        self.trainer_hook(self.traj_pool, 'train')

        # Step 5: 清空轨迹池，准备下一轮收集
        self.traj_pool = []
        self.update_cnt += 1

        return self.update_cnt


    def can_exec_training(self):
        """
        检查是否可以开始训练

        判定依据: 轨迹池中的已完成轨迹数量是否达到阈值

        Returns:
            bool: True 表示可以触发训练，False 表示还需继续收集
        """
        num_traj_needed = self.alg_cfg.train_traj_needed  # 触发训练所需的最小轨迹数
        if len(self.traj_pool) >= num_traj_needed:
            return True
        else:
            return False
