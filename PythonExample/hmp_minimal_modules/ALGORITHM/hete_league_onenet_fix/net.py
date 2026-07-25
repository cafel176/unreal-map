"""
单智能体策略网络与中央评论家网络模块
===============================
本模块定义了两个核心网络结构：

1. Net — 单智能体策略网络（Actor + 共享编码器）
   网络结构：
   - 共享编码器：obs_encoder (Linear→ReLU→Linear) + 注意力层
   - Actor 头部：超网络 (hyper_net) → 策略头部 (policy_head)
   - 支持动作可用性掩码 (avail_act) 和共振采样

2. NetCentralCritic — 中央评论家网络（Critic）
   网络结构：
   - 共享编码器：obs_encoder (Linear→ReLU→Linear) + 注意力层
   - Critic 头部：超网络 → 编码器 → 注意力 → 价值输出 (get_value)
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
from ALGORITHM.common.hyper_net import HyperNet


class Net(nn.Module):
    '''
    单个智能体的策略网络

    包含共享的特征编码器、Actor 策略头部。
    支持观测归一化、注意力和超网络。

    Attributes:
        update_cnt: 更新次数计数器
        use_normalization: 是否使用观测归一化
        use_policy_resonance: 是否使用策略共振
        ccategorical: 共振类别分布
        obs_encoder: 观测编码器
        attention_layer: 自注意力层
        hyper_net: 超网络（根据条件信息动态生成中间表示）
        policy_head: 策略输出头
    '''
    def __init__(self, rawob_dim, n_action, **kwargs):
        super().__init__()
        self.update_cnt = nn.Parameter(
            torch.zeros(1, requires_grad=False, dtype=torch.long),
            requires_grad=False
        )
        self.use_normalization = AlgorithmConfig.use_normalization
        self.use_policy_resonance = AlgorithmConfig.policy_resonance
        self.n_action = n_action

        # 策略共振初始化
        if self.use_policy_resonance:
            self.ccategorical = CCategorical(kwargs['stage_planner'])
            self.is_resonance_active = lambda: kwargs['stage_planner'].is_resonance_active()

        h_dim = AlgorithmConfig.net_hdim

        # 观测归一化
        if self.use_normalization:
            self._batch_norm = DynamicNormFix(
                rawob_dim, only_for_last_dim=True,
                exclude_one_hot=True, exclude_nan=True
            )

        n_entity = AlgorithmConfig.n_entity_placeholder

        # ====== Actor-Critic 共享编码器 ======
        self.obs_encoder = nn.Sequential(
            nn.Linear(rawob_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim)
        )
        self.attention_layer = SimpleAttention(h_dim=h_dim)

        # ====== Actor 头部 ======
        _size = n_entity * h_dim
        self.hyper_net = HyperNet(
            embed_dim=h_dim, hyper_input_dim=6, x_input_dim=_size
        )
        self.policy_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, self.n_action)
        )

        self.is_recurrent = False
        self.apply(weights_init)

    def act(self, *args, **kargs):
        '''运行时动作采样'''
        return self._act(*args, **kargs)

    def evaluate_actions(self, *args, **kargs):
        '''评估模式（保留梯度用于训练）'''
        return self._act(*args, **kargs, eval_mode=True)

    def _act(self, obs=None, test_mode=None, eval_mode=False,
             eval_actions=None, avail_act=None, agent_ids=None,
             eprsn=None, obs_hfeature=None):
        '''
        核心前向传播

        流程：
            1. 观测归一化
            2. 用共享编码器编码观测
            3. 自注意力融合实体信息
            4. 超网络根据条件信息处理特征
            5. 策略头部输出 logits
            6. 采样动作

        Args:
            obs: 观测张量
            test_mode: 测试模式标志
            eval_mode: 评估模式标志
            eval_actions: 评估时使用的动作（用于计算 log_prob）
            avail_act: 动作可用性掩码
            agent_ids: 智能体 ID
            eprsn: 共振标志
            obs_hfeature: 异构特征

        Returns:
            tuple: (act, value_placeholder, actLogProbs) 或
                   (value_placeholder, actLogProbs, distEntropy, probs, others)
        '''
        assert (self.ready_to_go)
        mask_dead = torch.isnan(obs).any(-1)       # 检测死亡智能体

        if self.static:
            assert self.gp >= 1

        eval_act = eval_actions if eval_mode else None
        others = {}

        # 观测归一化
        if self.use_normalization:
            if torch.isnan(obs).all():
                pass
            else:
                obs = self._batch_norm(obs, freeze=(eval_mode or test_mode or self.static))
            obs_hfeature_norm = obs_hfeature

        mask_dead = torch.isnan(obs).any(-1)
        obs = torch.nan_to_num_(obs, 0)            # NaN → 0

        # ====== 共享特征提取 ======
        baec = self.obs_encoder(obs)
        baec = self.attention_layer(k=baec, q=baec, v=baec, mask=mask_dead)

        # ====== Actor 计算 ======
        at_bac = my_view(baec, [0, 0, -1])
        at_bac_hn = self.hyper_net(at_bac, hyper_x=obs_hfeature_norm)
        logits = self.policy_head(at_bac_hn)

        # 选择动作采样器
        logit2act = self._logit2act_rsn if (
            self.use_policy_resonance and self.is_resonance_active()
        ) else self._logit2act

        # 应用动作采样
        act, actLogProbs, distEntropy, probs = logit2act(
            logits, eval_mode=eval_mode,
            greedy=(test_mode or self.static),
            eval_actions=eval_act, avail_act=avail_act, eprsn=eprsn
        )

        if not eval_mode:
            return act, 'vph', actLogProbs
        else:
            return 'vph', actLogProbs, distEntropy, probs, others

    def _logit2act_rsn(self, logits_agent_cluster, eval_mode, greedy,
                       eval_actions=None, avail_act=None, eprsn=None):
        '''带共振采样的动作选择'''
        if avail_act is not None:
            logits_agent_cluster = torch.where(
                avail_act > 0, logits_agent_cluster, -pt_inf()
            )
        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)
        if not greedy:
            act = self.ccategorical.sample(act_dist, eprsn) \
                if not eval_mode else eval_actions
        else:
            act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act)
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act(self, logits_agent_cluster, eval_mode, greedy,
                   eval_actions=None, avail_act=None, **kwargs):
        '''标准 Categorical 动作选择'''
        if avail_act is not None:
            logits_agent_cluster = torch.where(
                avail_act > 0, logits_agent_cluster, -pt_inf()
            )
        act_dist = Categorical(logits=logits_agent_cluster)
        if not greedy:
            act = act_dist.sample() if not eval_mode else eval_actions
        else:
            act = torch.argmax(act_dist.probs, axis=2)
        actLogProbs = self._get_act_log_probs(act_dist, act)
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None
        return act, actLogProbs, distEntropy, act_dist.probs

    @staticmethod
    def _get_act_log_probs(distribution, action):
        '''计算动作的对数概率'''
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)


class NetCentralCritic(nn.Module):
    '''
    中央评论家网络

    评估全局状态的价值。网络结构包括：
        - 共享编码器（与 Actor 相同）
        - 超网络（根据条件信息调整特征）
        - Critic 头部：编码器 → 注意力 → 价值输出

    输出：每个智能体的状态价值估计
    '''
    def __init__(self, rawob_dim, n_action, **kwargs):
        super().__init__()
        self.update_cnt = nn.Parameter(
            torch.zeros(1, requires_grad=False, dtype=torch.long),
            requires_grad=False
        )
        self.use_normalization = AlgorithmConfig.use_normalization
        self.use_policy_resonance = AlgorithmConfig.policy_resonance
        self.n_action = n_action

        if self.use_policy_resonance:
            self.ccategorical = CCategorical(kwargs['stage_planner'])

        h_dim = AlgorithmConfig.net_hdim

        if self.use_normalization:
            self._batch_norm = DynamicNormFix(
                rawob_dim, only_for_last_dim=True,
                exclude_one_hot=True, exclude_nan=True
            )

        n_entity = AlgorithmConfig.n_entity_placeholder

        # ====== 共享特征提取 ======
        self.obs_encoder = nn.Sequential(
            nn.Linear(rawob_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim)
        )
        self.attention_layer = SimpleAttention(h_dim=h_dim)

        # ====== Critic 头部 ======
        _size = n_entity * h_dim
        self.hyper_net = HyperNet(
            embed_dim=h_dim, hyper_input_dim=6, x_input_dim=_size
        )
        self.ct_encoder = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, h_dim)
        )
        self.ct_attention_layer = SimpleAttention(h_dim=h_dim)
        self.get_value = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.ReLU(inplace=True),
            nn.Linear(h_dim, 1)
        )

        self.is_recurrent = False
        self.apply(weights_init)

    def estimate_state(self, obs=None, test_mode=None, eval_mode=False,
                       eval_actions=None, avail_act=None, agent_ids=None,
                       eprsn=None, obs_hfeature_critic=None):
        '''
        估计状态价值

        Args:
            obs: 观测
            obs_hfeature_critic: Critic 使用的异构特征

        Returns:
            torch.Tensor: 每个智能体的价值估计，形状 (batch, n_agent, 1)
        '''
        if self.use_normalization:
            if torch.isnan(obs).all():
                pass
            else:
                obs = self._batch_norm(obs, freeze=(eval_mode or test_mode))
            obs_hfeature_norm = obs_hfeature_critic

        mask_dead = torch.isnan(obs).any(-1)
        obs = torch.nan_to_num_(obs, 0)

        # 共享编码
        baec = self.obs_encoder(obs)
        baec = self.attention_layer(k=baec, q=baec, v=baec, mask=mask_dead)

        # Critic 计算
        ct_bac = my_view(baec, [0, 0, -1])
        ct_bac_hn = self.hyper_net(ct_bac, hyper_x=obs_hfeature_norm)
        ct_bac = self.ct_encoder(ct_bac_hn)
        ct_bac = self.ct_attention_layer(k=ct_bac, q=ct_bac, v=ct_bac)
        value = self.get_value(ct_bac)
        return value
