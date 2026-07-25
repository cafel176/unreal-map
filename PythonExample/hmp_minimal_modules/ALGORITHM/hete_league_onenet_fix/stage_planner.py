"""
阶段规划器（StagePlanner）
=============================
核心作用：管理训练过程的阶段切换，协调"策略共振"（Policy Resonance, PR）机制的激活与调度。

什么是策略共振（Policy Resonance）？
    策略共振是一种**逐步引入探索策略**的训练方法，灵感来源于物理学中的"共振"概念。
    训练分为两个阶段：
    1. 前期（非共振期）：使用标准策略，纯探索+利用
    2. 后期（共振期）：引入一个"共振探索策略"，以概率 yita 在标准策略和探索策略之间切换，
       通过冻结共享编码器、仅训练策略头部的方式，让探索策略的输出分布逐渐向最优方向偏移。

yita（共振概率）的调度方式：
    支持三种模式（通过 yita_shift_method 配置）：
    1. '-cos'：余弦曲线震荡，yita 在 0 ~ yita_max 之间周期性变化（周期 = yita_shift_cycle）
    2. '-sin'：正弦曲线震荡，同上（相位偏移 π/2）
    3. 'slow-inc'：线性递增，每次 update 增加 yita_inc_per_update，直到 yita_max

与其他模块的交互：
    - 被 foundation.py 的 ReinforceAlgorithmFoundation 持有
    - 每次 PPO 更新后调用 update_plan()
    - shell_env.py 根据 stage_planner.yita 决定是否开启共振采样（EpRsn）
    - 策略网络中根据 is_resonance_active() 选择 _logit2act 或 _logit2act_rsn 采样
"""

import math
from .foundation import AlgorithmConfig
from UTIL.colorful import *


class PolicyRsnConfig:
    """
    策略共振的静态配置参数。

    这些是经验性的默认值，可通过 AlgorithmConfig 覆盖：
        resonance_start_at_update: 在第几次 PPO 更新后激活共振
        yita_min_prob: yita 的最小值（>= 1/n_action 以保证基础探索）
        yita_max: yita 的最大值（共振概率上限）
        yita_inc_per_update: slow-inc 模式的每步增量
        freeze_critic: 共振期是否也冻结 Critic（默认 False）
        yita_shift_method: 'slow-inc' / '-cos' / '-sin'
        yita_shift_cycle: 余弦/正弦曲线的震荡周期（单位：PPO 更新次数）
    """
    resonance_start_at_update = 10       # 第 10 次更新后激活共振
    yita_min_prob = 0.15                 # yita 最小值（应 >= 1/n_action）
    yita_max = 0.75                      # yita 最大值
    yita_inc_per_update = 0.0075         # 每更新一次增加的量（约 500 次达到 0.75）
    freeze_critic = False                # 共振期是否冻结 Critic

    yita_shift_method = '-sin'           # yita 变化方式
    yita_shift_cycle = 1000              # 余弦/正弦周期


class StagePlanner:
    """
    训练阶段规划器。

    管理：
    ① 策略共振的开启时机（resonance_start_at_update）
    ② 共振概率 yita 的调度（slow-inc / -cos / -sin）
    ③ 共享编码器的冻结/解冻（共振期冻结 body，只训练头部）
    ④ 训练时机控制（等待归一化层稳定后再开始训练）

    状态机：
        [初始] update_cnt=0, resonance_active=False, yita=0
            ↓ update_cnt > resonance_start_at_update
        [激活共振] activate_pr()
            ↓ resonance_active=True, freeze_body=True
            ↓ 每次 update → _update_yita() 更新 yita
        [训练] 如果 freeze_critic=True，还额外冻结 Critic

    Args:
        mcv: 日志记录器
    """
    def __init__(self, mcv) -> None:
        # ---- 策略共振初始化 ----
        if AlgorithmConfig.policy_resonance:
            self.resonance_active = False   # 共振未激活
            self.yita = 0                   # 初始共振概率为 0
            self.yita_min_prob = PolicyRsnConfig.yita_min_prob
        # ---- 其他标志 ----
        self.freeze_body = False            # 是否冻结共享编码器
        self.update_cnt = 0                 # PPO 更新计数器
        self.mcv = mcv                      # 日志记录器

        # ---- 训练时机控制 ----
        # wait_norm_stable：RL 算法初始化后，前 N 次 skip 训练，让归一化层收集足够统计量
        if AlgorithmConfig.wait_norm_stable:
            self.wait_norm_stable_cnt = 2   # 跳过前 2 次训练
        else:
            self.wait_norm_stable_cnt = 0
        return

    def is_resonance_active(self):
        """返回当前是否处于共振期"""
        return self.resonance_active
    
    def is_body_freeze(self):
        """返回共享编码器是否被冻结"""
        return self.freeze_body
    
    def get_yita(self):
        """返回当前共振概率 yita"""
        return self.yita
    
    def get_yita_min_prob(self):
        """返回 yita 最小值"""
        return PolicyRsnConfig.yita_min_prob

    def can_exec_trainning(self):
        """
        判断当前是否可以执行训练。

        归一化稳定期：训练开始前需等待归一化层收集足够统计量，
        跳过前 wait_norm_stable_cnt 次训练请求。
        """
        if self.wait_norm_stable_cnt > 0:
            print亮绿('等待归一化层稳定，跳过训练！')
            self.wait_norm_stable_cnt -= 1
            return False
        else:
            return True

    def update_plan(self):
        """
        每次 PPO 更新后调用，更新阶段规划。

        根据当前是否处于共振期，调用不同的子函数：
            - 共振期：更新 yita 值并记录日志
            - 非共振期：检查是否达到激活共振的条件，达标则激活
        """
        self.update_cnt += 1
        if AlgorithmConfig.policy_resonance:
            if self.resonance_active:
                self.when_pr_active()      # 共振期：更新 yita
            elif not self.resonance_active:
                self.when_pr_inactive()    # 非共振期：检查激活条件
        return

    def activate_pr(self):
        """
        激活策略共振。

        效果：
            1. resonance_active = True
            2. freeze_body = True（冻结共享编码器）
            3. 若 PolicyRsnConfig.freeze_critic 配置，也冻结 Critic 网络
        """
        self.resonance_active = True
        self.freeze_body = True
        if PolicyRsnConfig.freeze_critic:
            self.trainer.freeze_body()     # 通知 PPO 训练器冻结 Critic

    def when_pr_inactive(self):
        """
        非共振期的阶段逻辑：
            检查 update_cnt 是否超过 resonance_start_at_update，
            若达标则激活共振。
        """
        assert not self.resonance_active
        if PolicyRsnConfig.resonance_start_at_update >= 0:
            if self.update_cnt > PolicyRsnConfig.resonance_start_at_update:
                # 时间到，激活共振
                self.activate_pr()
        # 日志
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def when_pr_active(self):
        """
        共振期的阶段逻辑：
            更新 yita 值（根据配置的变化曲线），记录日志。
        """
        assert self.resonance_active
        self._update_yita()
        # 日志
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def _update_yita(self):
        """
        根据 yita_shift_method 更新共振概率 yita。

        三种模式：
        - '-cos': yita = cos(2π * update_cnt / cycle) * yita_max，取正半部分
        - '-sin': yita = sin(2π * update_cnt / cycle) * yita_max，取正半部分
            注意这里实际 t = -sin(...)，相当于 cos 向右平移 π/2
        - 'slow-inc': yita += inc_per_update，线形递增到 yita_max
        """
        if PolicyRsnConfig.yita_shift_method == '-cos':
            # 余弦震荡：yita 在 0 ~ yita_max 之间周期性变化
            self.yita = PolicyRsnConfig.yita_max
            t = -math.cos(2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt) * PolicyRsnConfig.yita_max
            if t<=0:
                self.yita = 0
            else:
                self.yita = t
            print亮绿('yita 更新:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == '-sin':
            # 正弦震荡（与 cos 相位差 π/2）
            self.yita = PolicyRsnConfig.yita_max
            t = -math.sin(2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt) * PolicyRsnConfig.yita_max
            if t<=0:
                self.yita = 0
            else:
                self.yita = t
            print亮绿('yita 更新:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == 'slow-inc':
            # 线性递增
            self.yita += PolicyRsnConfig.yita_inc_per_update
            if self.yita > PolicyRsnConfig.yita_max:
                self.yita = PolicyRsnConfig.yita_max
            print亮绿('yita 更新:', self.yita)
        else:
            assert False, f"不支持的 yita_shift_method: {PolicyRsnConfig.yita_shift_method}"
