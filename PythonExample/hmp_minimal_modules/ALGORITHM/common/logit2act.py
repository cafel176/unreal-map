"""
动作采样与策略梯度的连接模块
===============================
Logit2Act 模块负责将神经网络输出的 logits（动作概率对数）转换为实际的动作，
同时计算相应的策略梯度所需的动作对数概率（log_prob）和策略熵。

核心功能:
    1. _logit2act — 基于 Categorical 分布的标准离散动作采样
    2. _logit2act_rsn — 基于自定义 ccategorical 的共振（Resonance）动作采样
    3. 支持 eval_mode 下的动作评估（固定动作计算 log_prob）
    4. 通过掩码（avail_act）屏蔽非法动作
    5. 支持 greedy 模式（直接取 argmax）和随机采样模式

工作流程:
    logits → 添加动作可用性掩码 → 构建分布 → 采样/argmax → 计算 log_prob/熵
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from UTIL.tensor_ops import my_view, Args2tensor_Return2numpy, Args2tensor
from UTIL.tensor_ops import pt_inf


class Logit2Act(nn.Module):
    '''
    动作采样模块

    将 logits 转换为离散动作，支持标准 Categorical 分布和自定义 ccategorical 分布。
    提供两个入口：
        - act() — 运行时采样（输出转为 numpy）
        - evaluate_actions() — 评估时计算（输出保留 Tensor，用于梯度计算）

    Attributes:
        ccategorical: 可选的共振（Resonance）动作分布类
    '''
    def __init__(self, *args, **kwargs):
        super().__init__()

    def _logit2act_rsn(self, logits_agent_cluster, eval_mode, greedy,
                       eval_actions=None, avail_act=None, eprsn=None):
        '''
        基于共振（Resonance）机制的动作采样

        使用自定义的 ccategorical 分布进行采样，支持共振探索策略。
        共振策略通过控制探索参数 eprsn 来调节探索的方向性。

        Args:
            logits_agent_cluster: 动作 logits，形状 (batch, n_agent, n_action)
            eval_mode: 是否为评估模式
            greedy: 是否使用贪心策略（argmax）
            eval_actions: 评估模式下预先指定的动作（用于计算 log_prob）
            avail_act: 动作可用性掩码（>0 表示可用，<=0 表示不可用）
            eprsn: 共振探索参数

        Returns:
            tuple: (act, actLogProbs, distEntropy, act_probs)
                - act: 采样的动作索引
                - actLogProbs: 动作的对数概率
                - distEntropy: 策略熵（仅在 eval_mode=True 时有效）
                - act_probs: 各动作的概率分布
        '''
        # 应用动作可用性掩码：将不可用动作的 logits 设为 -inf
        if avail_act is not None:
            logits_agent_cluster = torch.where(avail_act > 0, logits_agent_cluster, -pt_inf())

        # 构建类别分布
        act_dist = self.ccategorical.feed_logits(logits_agent_cluster)

        # 采样动作
        if not greedy:
            act = self.ccategorical.sample(act_dist, eprsn) if not eval_mode else eval_actions
        else:
            act = torch.argmax(act_dist.probs, axis=2)

        # 计算动作的对数概率（策略梯度将从这里反向传播）
        actLogProbs = self._get_act_log_probs(act_dist, act)

        # 计算策略熵（用于熵正则化，仅在评估模式）
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None

        return act, actLogProbs, distEntropy, act_dist.probs

    def _logit2act(self, logits_agent_cluster, eval_mode, greedy,
                   eval_actions=None, avail_act=None, **kwargs):
        '''
        基于标准 Categorical 分布的动作采样

        使用 PyTorch 内置的 Categorical 分布进行离散动作采样。
        不支持共振探索，但更简洁通用。

        Args:
            logits_agent_cluster: 动作 logits，形状 (batch, n_agent, n_action)
            eval_mode: 是否为评估模式
            greedy: 是否使用贪心策略
            eval_actions: 评估模式下预先指定的动作
            avail_act: 动作可用性掩码

        Returns:
            tuple: (act, actLogProbs, distEntropy, act_probs)
        '''
        # 应用动作可用性掩码
        if avail_act is not None:
            logits_agent_cluster = torch.where(avail_act > 0, logits_agent_cluster, -pt_inf())

        # 构建标准 Categorical 分布
        act_dist = Categorical(logits=logits_agent_cluster)

        # 采样动作
        if not greedy:
            act = act_dist.sample() if not eval_mode else eval_actions
        else:
            act = torch.argmax(act_dist.probs, axis=2)

        # 计算动作对数概率
        actLogProbs = self._get_act_log_probs(act_dist, act)

        # 计算策略熵
        distEntropy = act_dist.entropy().mean(-1) if eval_mode else None

        return act, actLogProbs, distEntropy, act_dist.probs

    @staticmethod
    def _get_act_log_probs(distribution, action):
        '''
        计算动作在指定分布下的对数概率

        Args:
            distribution: 概率分布对象（需实现 log_prob 方法）
            action: 动作张量，形状 (batch, n_agent, 1)

        Returns:
            torch.Tensor: 动作的对数概率，形状与 action 相同
        '''
        # squeeze(-1) 去掉 action 的最后一维，因为 log_prob 不需要它
        # unsqueeze(-1) 恢复维度以保持输出的形状一致性
        return distribution.log_prob(action.squeeze(-1)).unsqueeze(-1)

    @Args2tensor_Return2numpy
    def act(self, *args, **kargs):
        '''
        运行时动作采样（numpy 接口）

        自动将 numpy 输入转为 GPU Tensor，执行采样后将结果转回 numpy。
        适用于与环境交互时的动作生成。

        Args:
            同 _logit2act 或 _logit2act_rsn，具体取决于子类实现

        Returns:
            numpy 数组形式的动作和概率信息
        '''
        return self._act(*args, **kargs)

    @Args2tensor
    def evaluate_actions(self, *args, **kargs):
        '''
        评估模式动作计算（Tensor 接口）

        保留 Tensor 类型以便梯度反向传播。
        适用于训练过程中计算策略损失。

        Args:
            同 _act，但 eval_mode 被设置为 True

        Returns:
            Tensor 形式的动作和对数概率
        '''
        return self._act(*args, **kargs, eval_mode=True)
