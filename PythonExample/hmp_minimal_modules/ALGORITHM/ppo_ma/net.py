"""
    net.py — Actor-Critic 神经网络定义
    
    ══════════════════════════════════════════════════════════════════════
    网络架构总览
    ══════════════════════════════════════════════════════════════════════
    
    本文件实现了 MAPPO (Multi-Agent PPO) 的共享 Actor-Critic 网络。
    
    ┌──────────────────────────────────────────────────────────────────┐
    │                        Net 架构图                                 │
    │                                                                   │
    │   输入: obs (n_thread, n_entity, rawob_dim)                       │
    │          ↓                                                        │
    │   ┌─────────────────────────────────────┐                        │
    │   │     共享观测编码器 (obs_encoder)      │  ← Actor & Critic 共用 │
    │   │  Linear(rawob_dim, h_dim) + ReLU     │                        │
    │   │  Linear(h_dim, h_dim)               │                        │
    │   └──────────────┬──────────────────────┘                        │
    │                  ↓                                                │
    │   ┌─────────────────────────────────────┐                        │
    │   │     自注意力层 (attention_layer)      │  ← Agent间信息交互     │
    │   │  SimpleAttention(k=q=v=baec)        │                        │
    │   │  mask: dead agent 不参与 attention   │                        │
    │   └──────────────┬──────────────────────┘                        │
    │                  ↓ baec (n_thread, n_entity, h_dim)              │
    │         ┌────────┴────────┐                                      │
    │         ▼                 ▼                                      │
    │   ┌──────────┐     ┌───────────┐                                │
    │   │  Actor   │     │  Critic   │                                │
    │   │  Head    │     │  Encoder  │                                │
    │   ├──────────┤     ├───┬───────┤                                │
    │   │ Flatten  │     │CT Enc    │ CT Attn │                      │
    │   │ + MLP    │     │(独立)    │(独立)   │                      │
    │   │ → logits │     └────┬─────┘         │                      │
    │   └────┬─────┘          ▼               ▼                      │
    │        ▼           get_value → V(s)                             │
    │   Categorical                                                  │
    │   Distribution                                                   │
    │        ↓                                                        │
    │   action, log_prob, entropy                                     │
    │                                                                   │
    └──────────────────────────────────────────────────────────────────┘
    
    ══════════════════════════════════════════════════════════════════════
    设计要点
    ══════════════════════════════════════════════════════════════════════
    
    1. Entity-Oriented 观测:
       输入不是扁平的 obs 向量，而是 (n_entity, rawob_dim) 的实体级结构化数据
       每个 entity 可以是 agent 自身、队友、敌人、或其他游戏对象
       
    2. 共享 Encoder:
       Actor 和 Critic 共享底层的 obs_encoder + attention_layer
       这减少了参数量，且让 Critic 能利用 Actor 学到的特征表示
       
    3. 独立 Head:
       Actor head 输出 n_action 维的 action logits（每个 agent 一个策略）
       Critic encoder 和 attention 是独立的（不与 Actor 共享），最终输出标量 value
       
    4. Attention Masking:
       死亡 agent 的 obs 被设为 NaN → 检测为 mask_dead=True 
       → 在 attention 中被屏蔽，不影响其他 agent 的决策
       
    5. 策略共振支持:
       当 policy_resonance 启用时，使用 CCategorical 替代标准 Categorical
       实现 ε-greedy 风格的共振采样（详见 ccategorical.py）
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class Net(nn.Module)
        __init__()              构建网络各层
        act()                   推理接口（numpy in → numpy out, 无梯度）
        evaluate_actions()      训练评估接口（计算旧动作在新策略下的 log_prob）
        _act()                  ★ 核心前向传播逻辑
        _logit2act_rsn()        带策略共振的 logit→action 转换
        _logit2act()            标准 logit→action 转换
        _get_act_log_probs()    计算 log π(a|s)
"""

import torch, math, copy
import numpy as np
import torch.nn as nn
from torch.distributions.categorical import Categorical
from UTIL.colorful import print亮绿
from UTIL.tensor_ops import Args2tensor_Return2numpy, Args2tensor, __hashn__, my_view
from UTIL.tensor_ops import pt_inf
from UTIL.exp_helper import changed
from .ccategorical import CCategorical
from .foundation import AlgorithmConfig
from ALGORITHM.common.attention import SimpleAttention
from ALGORITHM.common.norm import DynamicNormFix
from ALGORITHM.common.net_manifest import weights_init


class Net(nn.Module):
    """
    Actor-Critic 共享编码器神经网络
    
    网络组件:
        self.obs_encoder       : 共享观测编码器 (rawob_dim → h_dim → h_dim)
        self.attention_layer    : 共享自注意力层（agent 之间交互信息）
        self.policy_head        : Actor 策略头 (flatten → h_dim → h_dim/2 → n_action)
        self.ct_encoder         : Critic 独立编码器
        self.ct_attention_layer : Critic 独立注意力层
        self.get_value          : Critic 价值头 (h_dim → 1)
        
    可选组件（policy_resonance 启用时）:
        self.ccategorical       : 策略共振采样器
    """

    def __init__(self, rawob_dim, n_action, **kwargs):
        """
        参数:
            rawob_dim   → 原始观测向量维度（单个 entity 的特征长度）
            n_action    → 离散动作空间大小
            kwargs['stage_planner'] → StagePlanner 实例（策略共振需要）
        """
        super().__init__()
        
        # --- 可训练计数器（非参数，仅用于追踪更新次数）---
        self.update_cnt = nn.Parameter(
            torch.zeros(1, requires_grad=False, dtype=torch.long), requires_grad=False)
            
        self.use_normalization = AlgorithmConfig.use_normalization
        self.use_policy_resonance = AlgorithmConfig.policy_resonance
        self.n_action = n_action
        
        # --- 策略共振初始化 ---
        if self.use_policy_resonance:
            self.ccategorical = CCategorical(kwargs['stage_planner'])
            self.is_resonance_active = lambda: kwargs['stage_planner'].is_resonance_active()

        h_dim = AlgorithmConfig.net_hdim  # 隐藏层维度（默认24）

        # ========== 观测归一化层 ==========
        if self.use_normalization:
            # DynamicNormFix: 运行时统计的归一化（类似 BatchNorm 但不用 batch 统计量）
            # exclude_one_hot=True:  不对 one-hot embedding 做归一化
            # exclude_nan=True:      自动跳过 NaN 值（dead agent 的 obs）
            self._batch_norm = DynamicNormFix(
                rawob_dim, only_for_last_dim=True, exclude_one_hot=True, exclude_nan=True)

        n_entity = AlgorithmConfig.n_entity_placeholder  # 实体数量占位符

        # ========== Actor-Critic 共享部分 ==========
        # 共享观测编码器: 将原始 obs 编码为 h_dim 特征
        self.obs_encoder = nn.Sequential(
            nn.Linear(rawob_dim, h_dim), 
            nn.ReLU(inplace=True), 
            nn.Linear(h_dim, h_dim)
        )
        # 共享自注意力层: 让不同 agent 的信息互相"看到"
        self.attention_layer = SimpleAttention(h_dim=h_dim)

        # ========== Actor 独有部分 ==========
        # 先把所有 entity 的特征 flatten 拼接，再过 MLP 得到动作 logits
        _size = n_entity * h_dim  # flatten 后的维度
        self.policy_head = nn.Sequential(
            nn.Linear(_size, h_dim), 
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim//2), 
            nn.ReLU(inplace=True),
            nn.Linear(h_dim//2, self.n_action)  # 输出每个动作的 logit
        )

        # ========== Critic 独有部分 ==========
        # Critic 有自己独立的编码器和注意力层（不与 Actor 共享！）
        # 这是 MAPPO 的设计选择：Critic 需要更全局的视角来准确估计价值
        _size = n_entity * h_dim
        self.ct_encoder = nn.Sequential(
            nn.Linear(_size, h_dim), 
            nn.ReLU(inplace=True), 
            nn.Linear(h_dim, h_dim)
        )
        self.ct_attention_layer = SimpleAttention(h_dim=h_dim)
        # 价值头: h_dim → 标量 V(s)
        self.get_value = nn.Sequential(
            nn.Linear(h_dim, h_dim), 
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, 1)
        )

        self.is_recurrent = False  # 本网络不支持 RNN（无隐藏状态传递）
        self.apply(weights_init)   # Xavier/Kaiming 初始化

    @Args2tensor_Return2numpy
    def act(self, *args, **kargs):
        """推理模式接口：numpy 输入 → numpy 输出，自动禁用梯度"""
        return self._act(*args, **kargs)
    
    @Args2tensor
    def evaluate_actions(self, *args, **kargs):
        """评估模式接口：用于 PPO 计算新策略下旧动作的 log_prob（需保留梯度）"""
        return self._act(*args, **kargs, eval_mode=True)

    def _act(self, obs=None, test_mode=None, eval_mode=False, eval_actions=None, avail_act=None, agent_ids=None, eprsn=None):
        """
        ★ 核心 —— 网络前向传播
        
        数据流:
        
        obs (n_thread, n_entity, rawob_dim)
            │
            ▼
        [可选] DynamicNormFix 归一化
            │
            ▼
        NaN → 0 （dead agent 的 obs 填零，同时记录 mask_dead）
            │
            ▼
        obs_encoder: Linear → ReLU → Linear
            │  → baec (n_thread, n_entity, h_dim)
            ▼
        attention_layer (mask_dead 屏蔽死亡 agent)
            │  → baec (同 shape，但每个 agent 融合了其他 alive agent 的信息)
            ▼
        ┌───────────────────┬──────────────────────────┐
        │     Actor 分支     │     Critic 分支           │
        ├───────────────────┼──────────────────────────┤
        │ my_view flatten    │ my_view flatten          │
        │ policy_head MLP    │ ct_encoder (独立的!)      │
        │                    │ ct_attention (独立的!)    │
        │ logits             │ get_value → V(s)         │
        │     │              │                           │
        │     ▼              │                           │
        │ logit2act()        │                           │
        │ → action           │                           │
        │ → log_prob         │                           │
        │ → entropy          │                           │
        └───────────────────┴──────────────────────────┘
        
        参数:
            obs          → 观测张量 (n_thread, n_entity, rawob_dim)
            test_mode    → 测试模式（True=贪婪选最大概率动作，不探索）
            eval_mode    → 评估模式（True=返回额外信息供 PPO loss 使用）
            eval_actions → 评估模式下指定的动作（用其计算新策略下的 log_prob）
            avail_act    → 可用动作掩码 (n_thread, n_entity, n_action)，1=可用,0=禁止
            agent_ids    → agent ID（构造 one-hot 用，本实现中未直接使用）
            eprsn        → Episode Resonance 标志（策略共振用）
            
        返回:
            eval_mode=False: (action, value, actionLogProb)
            eval_mode=True:  (value, actionLogProb, distEntropy, probs, others)
        """
        eval_act = eval_actions if eval_mode else None
        others = {}
        
        # ---- Step 0: 观测归一化（如果启用）----
        if self.use_normalization:
            if torch.isnan(obs).all(): pass       # 全 NaN 说明所有 agent 都死了，跳过
            else: 
                obs = self._batch_norm(obs, freeze=(eval_mode or test_mode))
                # freeze=True 时冻结 running statistics（测试/评估时不更新）

        # ---- Step 1: 处理死亡 agent ----
        mask_dead = torch.isnan(obs).any(-1)     # 检测哪些 agent 的 obs 含 NaN
        if mask_dead.dim() > 2:
            mask_dead = mask_dead.any(-1)         # 确保mask为2D [n_thread, n_entity]
        obs = torch.nan_to_num_(obs, 0)         # NaN → 0（让网络能正常计算）

        # ====== Actor-Critic 共享编码器 ======
        baec = self.obs_encoder(obs)             # (n_thread, n_entity, rawob_dim) → (..., h_dim)
        baec = self.attention_layer(
            k=baec, q=baec, v=baec, mask=mask_dead)  # 自注意力，死 agent 不参与

        # ====== Actor 分支: 动作选择 ======
        at_bac = my_view(baec,[0,0,-1])          # (n_thread, n_entity*h_dim) flatten
        logits = self.policy_head(at_bac)        # → (n_thread, n_agent, n_action)
        
        # 选择动作采样方式：
        #   - 策略共振激活时 → _logit2act_rsn（ε-greedy 共振采样）
        #   - 否则 → _logit2act（标准 Categorical 采样）
        logit2act = self._logit2act_rsn \
            if self.use_policy_resonance and self.is_resonance_active() \
            else self._logit2act
        
        act, actLogProbs, distEntropy, probs = logit2act(
            logits, 
            eval_mode=eval_mode,
            test_mode=test_mode, 
            eval_actions=eval_act, 
            avail_act=avail_act,
            eprsn=eprsn
        )
        
        # ====== Critic 分支: 价值估计 ======
        ct_bac = my_view(baec,[0,0,-1])          # 同样 flatten
        ct_bac = self.ct_encoder(ct_bac)          # Critic 自己的编码器
        ct_bac = self.ct_attention_layer(
            k=ct_bac, q=ct_bac, v=ct_bac, mask=mask_dead)  # Critic 自己的注意力
        value = self.get_value(ct_bac)            # → (n_thread, n_agent, 1)
        
        if not eval_mode: 
            return act, value, actLogProbs         # 推理模式: 只返回需要的值
        else:             
            return value, actLogProbs, distEntropy, probs, others  # 评估模式: 返回全部

    def _logit2act_rsn(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None, eprsn=None):
        """
        带策略共振的 Logits → Action 转换。
        
        与标准版 (_logit2act) 的区别:
          - 使用 CCategorical 替代 Categorical
          - 支持 ε-greedy 共振采样（eprsn 标志控制是否强制 argmax）
        
        详见 ccategorical.py 中 random_process_with_clamp3() 的注释。
        """
        if avail_act is not None: 
            # 可用动作掩码: 将不可用动作的 logit 设为 -inf
            logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        
        # 使用 CCategorical 创建分布（内部会处理策略共振逻辑）
        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)
        
        if not test_mode: 
            # 训练模式: 从修改后的分布中采样（或按 eprsn 强制 argmax）
            act = self.ccategorical.sample(act_dist, eprsn) if not eval_mode else eval_actions
        else:             
            # 测试模式: 直接贪心选择最大概率动作
            act = torch.argmax(act_dist.probs, axis=2)
        
        # 计算 log π(a|s)——这是 PPO clip loss 的核心输入之一
        actLogProbs = self._get_act_log_probs(act_dist, act) 
        # 计算策略熵——用于 entropy bonus 正则项
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act(self, logits_agent_cluster, eval_mode, test_mode, eval_actions=None, avail_act=None, **kwargs):
        """
        标准 Logits → Action 转换（无策略共振）。
        
        流程:
          1. 应用可用动作掩码（如有）
          2. 构建 Categorical 分布
          3. 训练模式: 从分布中采样动作
          4. 测试模式: 贪心取 argmax
          5. 计算 log prob 和 entropy
        """
        if avail_act is not None: 
            logits_agent_cluster = torch.where(avail_act>0, logits_agent_cluster, -pt_inf())
        act_dist = Categorical(logits=logits_agent_cluster)
        
        if not test_mode:  
            act = act_dist.sample() if not eval_mode else eval_actions
        else:              
            act = torch.argmax(act_dist.probs, axis=2)
            
        actLogProbs = self._get_act_log_probs(act_dist, act)
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    @staticmethod
    def _get_act_log_probs(distribution, action):
        """
        计算动作在给定分布下的对数概率: log π(a|s)
        
        注意: action 有一维多余的维度 (-1)，需要 squeeze 掉后再 unsqueeze 回去
        以保持形状一致性: (n_thread, n_agent, 1)
        """
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)
