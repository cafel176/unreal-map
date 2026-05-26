"""
    stage_planner.py — 策略共振（Policy Resonance）阶段规划器
    
    ══════════════════════════════════════════════════════════════════════
    核心概念: 什么是策略共振（Policy Resonance）？
    ══════════════════════════════════════════════════════════════════════
    
    策略共振是 HMP 框架提出的一种训练技巧，灵感来自物理学的"共振"现象：
        当驱动频率接近系统固有频率时，振幅会急剧增大。
        
    在 RL 中的类比:
        - "固有频率" → 策略网络已经学到的最优动作分布
        - "驱动力"     → 以 yita 概率强制选择 argmax 动作
        - "共振"       → 让策略更快收敛到高价值区域
    
    ══════════════════════════════════════════════════════════════════════
    训练阶段划分
    ══════════════════════════════════════════════════════════════════════
    
    StagePlanner 将整个训练过程分为两个阶段:
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                                                                  │
    │   阶段1: 普通训练 (Inactive)                                     │
    │   ════════════════════                                          │
    │                                                                  │
    │   update: 0 ~ resonance_start_at_update (默认10)                 │
    │                                                                  │
    │   yita = 0                                                       │
    │   行为 = 标准 PPO（完全随机采样探索）                             │
    │                                                                  │
    │   目的: 让策略充分探索状态空间，积累多样化的经验                   │
    │         类比: 学生先广泛阅读各种资料                              │
    │                                                                  │
    │   ────────────────────────────────────────────────────────       │
    │                                                                  │
    │   阶段2: 策略共振 (Active)                                       │
    │   ═════════════════                                             │
    │                                                                  │
    │   update: resonance_start_at_update ~ 结束                       │
    │                                                                  │
    │   yita 从 0 渐增到 yita_max (默认 0.75)                          │
    │   行为 = 以 yita 概率选 argmax + 以 (1-yita) 概率从修改后分布采样  │
    │                                                                  │
    │   可选: freeze_critic=True 时冻结 Critic 的共享编码器参数          │
    │                                                                  │
    │   目的: 用"教师信号"(argmax)引导策略快速聚焦到高质量动作           │
    │         类比: 老师以一定概率直接告诉学生正确答案                  │
    │                                                                  │
    │   yita 的变化曲线由 yita_shift_method 决定（见下文）              │
    │                                                                  │
    └──────────────────────────────────────────────────────────────────┘
    
    ══════════════════════════════════════════════════════════════════════
    yita 变化曲线的三种模式
    ══════════════════════════════════════════════════════════════════════
    
    模式1: '-cos' (余弦波形)
    ┌─ yita
    │    ╱╲    ╱╲    ╱╲
    │   ╱  ╲  ╱  ╲  ╱  ╲
    │  ╱    ╲╱    ╲╱    ╲___  周期性震荡
    │ ╱                      （每个周期有一半时间 yita>0）
    │────────────────────────→ update
    │
    特点: 周期性激活/停用共振，让策略在"自由探索"和"被引导"之间交替
    
    模式2: '-sin' (正弦波形) — 与 cos 相位差 π/2
    ┌─ yita
    │  ___╱╲    ╱╲    ╱╲
    │     ╱  ╲  ╱  ╲  ╱  ╲
    │    ╱    ╲╱    ╲╱    ╲
    │───╱                     周期性震荡
    │
    │────────────────────────→ update
    
    模式3: 'slow-inc' (缓慢线性增长)
    ┌─ yita
    │                          ┌──── yita_max
    │                         ╱|
    │                        ╱ |
    │                       ╱  |
    │                      ╱   |
    │____________________╱    |_____
    │
    │────────────────────────→ update
    │
    特点: 单调递增，一旦达到最大值就保持不变
          适合"先充分探索，后逐步利用"的训练哲学
    
    ══════════════════════════════════════════════════════════════════════
    与其他模块的关系
    ══════════════════════════════════════════════════════════════════════
    
    ┌─────────────┐     yita      ┌────────────────┐
    │StagePlanner  │ ──────────▶ │ CCategorical    │
    │(本文件)      │              │ (ccategorical.py)│
    │             │              │  控制采样概率    │
    │.yita        │              └────────────────┘
    │.yita_min_prob├─ 最小概率 ▶ ─┘
    │             │
    │.is_resonance_│── 状态标志 ─▶ Net._act()
    │  active()   │               选择 _logit2act_rsn vs _logit2act
    │             │
    │.trainer     │── 引用 ──▶  可调用 trainer.freeze_body()
    └─────────────┘               冻结 Critic 共享编码器
    
    调用链:
        foundation.py: train()
            → self.stage_planner.update_plan()     ← 每次训练后更新 yita
                → self.when_pr_active/inactive()
                    → self._update_yita()            ← 计算 yita 新值
        
        net.py: _act()
            → self.is_resonance_active()            ← 判断是否使用共振采样
            → self.ccategorical.sample(dist, eprsn) ← 使用当前 yita 执行采样
            
        shell_env.py: interact_with_env()
            → self.stage_planner.yita               ← 采样 Episode Resonance 标志
"""

import math
from .foundation import AlgorithmConfig
from UTIL.colorful import *


class PolicyRsnConfig:
    """
    策略共振的超参数配置。
    
    属性说明:
        resonance_start_at_update → 在第几次 update 后激活共振（给普通 PPO 预热期）
                                    默认=10，意味着前 10 次 update 是纯标准 PPO
                                    
        yita_min_prob → 修改后分布中 argmax 动作保留的最小概率
                        必须 >= 1/n_action（否则某些动作永远无法被选中）
                        默认=0.15（当 n_action≈9~11 时合理）
                        
        yita_max → yita 的最大值/振幅
                   当 yita 达到此值时，有 75% 的概率强制选 argmax
                   注意: 这不代表完全贪婪！因为还有 (1-yita)=25% 的探索概率
                   
        yita_inc_per_update → 'slow-inc' 模式下每次 update 的增量
                               0.0075 * 500 ≈ 0.75（约500次update达到最大值）
                               
        freeze_critic → 是否在共振激活后冻结 Critic 的共享编码器参数
                        True: 只有 Actor 继续学习，Critic 使用固定特征提取器
                        False: Actor 和 Critic 都继续学习
                        
        yita_shift_method → yita 变化模式: '-cos' / '-sin' / 'slow-inc'
        yita_shift_cycle  → 余弦/正弦模式的周期（单位: update 次数）
                           默认=1000，即每 1000 次 update 完成一个完整周期
    """
    resonance_start_at_update = 10
    yita_min_prob = 0.15   # should be >= (1/n_action)
    yita_max = 0.75
    yita_inc_per_update = 0.0075 # (increase to 0.75 in 500 updates)
    freeze_critic = False
    
    yita_shift_method = '-sin'    # 默认使用正弦波形
    yita_shift_cycle = 1000


class StagePlanner:
    """
    策略共振阶段规划器 — 管理 yita 参数的生命周期和训练阶段切换。
    
    状态机:
    ┌──────────────┐   update_cnt > start_at   ┌──────────────┐
    │  INACTIVE    │ ─────────────────────────▶ │   ACTIVE     │
    │  (普通PPO)   │                            │  (策略共振)   │
    │  yita = 0    │                            │  yita > 0    │
    │  正常探索    │                            │  argmax引导   │
    └──────────────┘                            └──────────────┘
    """

    def __init__(self, mcv):
        """
        初始化阶段规划器。
        
        参数:
            mcv → 日志桥接器（用于记录 yita 和 resonance 状态曲线）
        """
        if AlgorithmConfig.policy_resonance:
            self.resonance_active = False    # 初始状态：未激活
            self.yita = 0                   # 初始 yita = 0（无共振效果）
            self.yita_min_prob = PolicyRsnConfig.yita_min_prob
        else:
            # 如果全局配置未启用 policy_resonance，这些属性不会被使用
            pass
            
        self.freeze_body = False           # 是否已冻结 body（共享编码器）
        self.update_cnt = 0                 # 已执行的 update 计数
        self.mcv = mcv
        self.trainer = None                 # PPO 训练器引用（后续由 foundation 注入）

    def is_resonance_active(self):
        """返回当前是否处于策略共振激活状态"""
        return self.resonance_active
    
    def is_body_freeze(self):
        """返回是否已冻结 body"""
        return self.freeze_body

    def get_yita(self):
        """获取当前 yita 值"""
        return self.yita
    
    def get_yita_min_prob(self):
        """获取 yita 最小概率值"""
        return PolicyRsnConfig.yita_min_prob

    def can_exec_trainning(self):
        """返回是否允许执行训练。目前始终允许（子类可覆盖此方法实现更复杂的调度）"""
        return True

    def update_plan(self):
        """
        ★ 每次训练后被调用的主入口 —— 更新阶段状态和 yita 值。
        
        由 foundation.py:train() 在每次 PPO update 后调用。
        """
        self.update_cnt += 1
        if AlgorithmConfig.policy_resonance:
            if self.resonance_active:
                self.when_pr_active()       # 共振激活时的处理
            elif not self.resonance_active:
                self.when_pr_inactive()     # 未激活时的处理
        return

    def activate_pr(self):
        """
        激活策略共振。
        
        操作:
            1. 设置 resonance_active = True
            2. 设置 freeze_body = True
            3. 如果配置了 freeze_critic，通知 PPO 训练器冻结 body
        """
        self.resonance_active = True
        self.freeze_body = True
        if PolicyRsnConfig.freeze_critic:
            self.trainer.freeze_body()

    def when_pr_inactive(self):
        """
        未激活状态下的每步处理。
        
        主要逻辑: 检查是否到达激活条件（update_cnt > threshold），
                 若是则调用 activate_pr() 切换到激活状态。
                 
        同时记录日志（resonance 标志和 yita 值）供可视化监控。
        """
        assert not self.resonance_active
        
        if PolicyRsnConfig.resonance_start_at_update >= 0:
            if self.update_cnt > PolicyRsnConfig.resonance_start_at_update:
                self.activate_pr()  # 时间到了，激活！
        
        # 日志记录
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def when_pr_active(self):
        """
        激活状态下的每步处理。
        
        主要逻辑: 更新 yita 值（根据选择的 shift method），
                 并记录日志。
        """
        assert self.resonance_active
        self._update_yita()  # ★ 核心操作
        
        # 日志记录
        pr = 1 if self.resonance_active else 0
        self.mcv.rec(pr, 'resonance')
        self.mcv.rec(self.yita, 'self.yita')

    def _update_yita(self):
        """
        ★ 根据 yita_shift_mode 计算 yita 的新值。
        
        三种模式的具体计算公式:
        
        模式 '-cos':  yita = max(0, -cos(2π × update_cnt / cycle) × yita_max)
        模式 '-sin':  yita = max(0, -sin(2π × update_cnt / cycle) × yita_max)
        模式 'slow-inc': yita = min(yita_max, yita + inc_per_update)
        
        所有模式下 yita ∈ [0, yita_max]
        """
        if PolicyRsnConfig.yita_shift_method == '-cos':
            # 余弦波形: 从 0 开始上升 → yita_max → 回落到 0 → 循环
            self.yita = PolicyRsnConfig.yita_max
            t = -math.cos(
                2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt
            ) * PolicyRsnConfig.yita_max
            if t<=0:
                self.yita = 0
            else:
                self.yita = t
            print亮绿('yita update:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == '-sin':
            # 正弦波形: 从 0 开始（负半波截断）→ 上升到 yita_max → 回落
            self.yita = PolicyRsnConfig.yita_max
            t = -math.sin(
                2*math.pi/PolicyRsnConfig.yita_shift_cycle * self.update_cnt
            ) * PolicyRsnConfig.yita_max
            if t<=0:
                self.yita = 0
            else:
                self.yita = t
            print亮绿('yita update:', self.yita)

        elif PolicyRsnConfig.yita_shift_method == 'slow-inc':
            # 线性增长: 每步增加固定量，达到上限后保持不变
            self.yita += PolicyRsnConfig.yita_inc_per_update
            if self.yita > PolicyRsnConfig.yita_max:
                self.yita = PolicyRsnConfig.yita_max
            print亮绿('yita update:', self.yita)
        else:
            assert False  # 未知的 shift mode
