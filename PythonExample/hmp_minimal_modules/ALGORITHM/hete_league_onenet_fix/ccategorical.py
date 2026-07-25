"""
共振类别分布模块（Resonance Categorical）
===============================
本模块实现了一种改进的类别分布采样策略——共振采样（Resonance Sampling）。

核心思想：
    标准 Categorical 采样以概率 p_i 选择动作 i，其中概率最大的动作为 argmax。
    共振采样在探索时，以一定概率 yita（共振系数）"抑制"最大概率动作，
    将原本分配给最大概率的概率质量重新分配给其他动作，从而鼓励探索次优动作。

三种实现：
    1. random_process — 基础共振采样（已弃用）
    2. random_process_allow_big_yita — 允许大 yita 的版本（已弃用）
    3. random_process_with_clamp3 — 当前使用的版本，支持概率下界钳制

使用方式：
    self.ccategorical = CCategorical(stage_planner)
    act_dist = self.ccategorical.feed_logits(logits)  # 创建分布
    act = self.ccategorical.sample(dist, eprsn)       # 共振采样
"""
from torch.distributions.categorical import Categorical
import torch
from .foundation import AlgorithmConfig
from UTIL.tensor_ops import repeat_at, _2tensor
from torch.distributions import kl_divergence

EPS = 1e-9


def random_process_with_clamp3(probs, yita, yita_min_prob, rsn_flag):
    '''
    带概率下界钳制的共振采样（当前使用的版本）

    流程：
        1. 找到概率最大的动作位置（argmax）
        2. 如果 rsn_flag=True（共振模式）：直接返回贪心动作
        3. 如果 rsn_flag=False（探索模式）：
           a. 计算新的概率上限 p_hat = (pmax - yita) / (1 - yita)
           b. 将 p_hat 钳制到 [yita_min_prob, +inf)
           c. 重新归一化其他动作的概率
           d. 从修改后的分布中采样

    Args:
        probs: 动作概率分布，形状 (batch, n_agent, n_action)
        yita: 共振系数，控制抑制强度
        yita_min_prob: 概率下界，防止数值问题
        rsn_flag: 是否处于共振模式（True=贪心，False=探索）

    Returns:
        torch.Tensor: 采样的动作索引
    '''
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(dim=-1, index=max_place, value=1).bool()
        pmax = probs[mask_max].reshape(max_place.shape)
        # 贪心动作
        assert max_place.shape[-1] == 1
        act_max = max_place.squeeze(-1)
        # 共振采样：抑制最大概率，重新分配概率质量
        yita_arr = torch.ones_like(pmax) * yita
        p_hat = (pmax - yita_arr) / ((1 - yita_arr) + EPS)  # 新的概率上限
        p_hat = p_hat.clamp(min=yita_min_prob)                # 钳制下界
        k = (1 - p_hat) / ((1 - pmax) + EPS)                 # 归一化系数
        probs *= k
        probs[mask_max] = p_hat.reshape(-1)
        dist = Categorical(probs=probs)
        act_samp = dist.sample()
        hit_e = _2tensor(rsn_flag)
        # 共振模式返回贪心动作，否则返回采样动作
        return torch.where(hit_e, act_max, act_samp)


class CCategorical():
    '''
    共振类别分布包装类

    与 StagePlanner 配合，根据训练阶段动态调整共振系数 yita。
    提供与标准 Categorical 兼容的接口。

    Attributes:
        planner: StagePlanner 实例，提供 yita 和 yita_min_prob
    '''
    def __init__(self, planner):
        self.planner = planner

    def sample(self, dist, eprsn):
        '''
        从分布中进行共振采样

        Args:
            dist: Categorical 分布对象
            eprsn: 共振标志，True 表示使用共振模式，False 表示探索模式

        Returns:
            torch.Tensor: 采样的动作索引
        '''
        probs = dist.probs.clone()
        return random_process_with_clamp3(
            probs, self.planner.yita, self.planner.yita_min_prob, eprsn
        )

    def register_rsn(self, rsn_flag):
        '''注册共振标志（已弃用）'''
        self.rsn_flag = rsn_flag

    def feed_logits(self, logits):
        '''
        从 logits 创建 Categorical 分布

        Args:
            logits: 动作 logits

        Returns:
            Categorical: 类别分布对象
        '''
        try:
            return Categorical(logits=logits)
        except:
            print('error')
