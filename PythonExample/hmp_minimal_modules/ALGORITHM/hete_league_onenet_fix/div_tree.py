"""
划分树模块（Division Tree）
===============================
DivTree 实现了一种多智能体策略的层级分化机制。

核心思想：
    在训练初期，所有智能体共享同一个策略网络（同质策略）。
    随着训练的进行，DivTree 逐步将智能体划分为不同的组，
    每组使用独立的策略网络参数，从而实现策略的异质化。

划分树结构：
    - 共 max_level 层（floor(log2(n_agents))）
    - 第 0 层：所有智能体共享一个网络
    - 第 1 层：智能体被划分为 2 个组
    - 第 k 层：智能体被划分为最多 k+1 个组
    - 划分方案由 get_division_tree() 随机生成

网络迁移：
    当划分层级变化时，被分配到新组的智能体会继承原组网络的参数。
    这确保了策略的平滑过渡，避免因网络切换导致的性能骤降。
"""
import torch
import torch.nn as nn
import numpy as np
from ALGORITHM.common.mlp import LinearFinal
from UTIL.tensor_ops import (
    add_onehot_id_at_last_dim, add_onehot_id_at_last_dim_fixlen,
    repeat_at, _2tensor, gather_righthand, scatter_righthand
)


class DivTree(nn.Module):
    '''
    划分树网络

    根据划分树的层级，为不同智能体分配不同的策略网络（头部）。

    Attributes:
        n_agent (int): 智能体总数
        div_tree (np.ndarray): 划分树矩阵，形状 (max_level+1, n_agent)
            每行表示该层级下每个智能体被分配到的网络索引
        n_level (int): 总层级数
        max_level (int): 最大层级（最后一层的索引）
        current_level (int): 当前层级（0 = 全共享，max_level = 全独立）
        nets (nn.ModuleList): n_agent 个策略网络头
    '''
    def __init__(self, input_dim, h_dim, n_action):
        super().__init__()

        from .foundation import AlgorithmConfig
        self.n_agent = AlgorithmConfig.n_agent
        self.div_tree = get_division_tree(self.n_agent)      # 生成划分树
        self.n_level = len(self.div_tree)
        self.max_level = len(self.div_tree) - 1
        self.current_level = 0
        self.init_level = AlgorithmConfig.div_tree_init_level  # 初始层级
        if self.init_level < 0:
            self.init_level = self.max_level
        self.current_level_floating = 0.0

        # 创建 n_agent 个独立网络头
        # 注意：这不是为每个智能体定义独立网络，而是所有智能体从 nets[0] 开始
        get_net = lambda: nn.Sequential(
            nn.Linear(h_dim + self.n_agent, h_dim),
            nn.ReLU(inplace=True),
            LinearFinal(h_dim, n_action)
        )
        self.nets = torch.nn.ModuleList(modules=[
            get_net() for _ in range(self.n_agent)
        ])

    def set_to_init_level(self, auto_transfer=True):
        '''逐步切换到初始化层级'''
        if self.init_level != self.current_level:
            for i in range(self.current_level, self.init_level):
                self.change_div_tree_level(i + 1, auto_transfer)

    def change_div_tree_level(self, level, auto_transfer=True):
        '''
        将划分树切换到指定层级

        当层级增加时，新被分配的网络从原网络复制参数，实现知识迁移。

        Args:
            level: 目标层级
            auto_transfer: 是否自动迁移网络参数
        '''
        print('performing div tree level change (%d -> %d/%d) \n' %
              (self.current_level, level, self.max_level))
        self.current_level = level
        self.current_level_floating = level
        assert len(self.div_tree) > self.current_level, ('Reach max level already!')
        if not auto_transfer:
            return
        # 找出需要迁移的网络对
        transfer_list = []
        for i in range(self.n_agent):
            previous_net_index = self.div_tree[self.current_level - 1, i]
            post_net_index = self.div_tree[self.current_level, i]
            if post_net_index != previous_net_index:
                transfer = (previous_net_index, post_net_index)
                if transfer not in transfer_list:
                    transfer_list.append(transfer)
        # 执行参数复制
        for transfer in transfer_list:
            from_which_net = transfer[0]
            to_which_net = transfer[1]
            self.nets[to_which_net].load_state_dict(
                self.nets[from_which_net].state_dict()
            )
            print('transfering model parameters from %d-th net to %d-th net' %
                  (from_which_net, to_which_net))

    def forward(self, x_in, agent_ids):
        '''
        前向传播

        Args:
            x_in: 输入特征，形状 (..., n_agent, core_dim)
            agent_ids: 智能体 ID

        Returns:
            tuple: (output, None)
                - output: 动作 logits
        '''
        # 在输入末尾拼接独热编码的智能体 ID
        x0 = add_onehot_id_at_last_dim_fixlen(
            x_in, fixlen=self.n_agent, agent_ids=agent_ids
        )

        if self.current_level == 0:
            # 所有智能体共享同一个网络
            x2 = self.nets[0](x0)
            return x2, None
        else:
            # 每个智能体根据划分树使用不同的网络
            res = []
            for i in range(self.n_agent):
                use_which_net = self.div_tree[self.current_level, i]
                res.append(self.nets[use_which_net](x0[..., i, :]))
            x2 = torch.stack(res, -2)
            return x2, None


def _2div(arr):
    '''
    对一维数组进行二分划分

    将数组中连续相同值的段尽可能均分，分配新的索引值给后半部分。

    示例：
        [0, 0, 0, 0] → [0, 0, 1, 1]  （4个分2组，每组2个）
        [0, 0, 1, 1] → [0, 1, 1, 2]  （继续划分）

    Args:
        arr: 输入的一维整数数组

    Returns:
        np.ndarray: 划分后的数组
    '''
    arr_res = arr.copy()
    arr_pieces = []
    pa = 0
    st = 0
    needdivcnt = 0
    # 找出所有连续相同值的段
    for i, a in enumerate(arr):
        if a != pa:
            arr_pieces.append([st, i])
            if (i - st) != 1:
                needdivcnt += 1
            pa = a
            st = i
    arr_pieces.append([st, len(arr)])
    if (len(arr) - st) != 1:
        needdivcnt += 1

    # 对每个需要划分的段执行二分
    offset = range(len(arr_pieces), len(arr_pieces) + needdivcnt)
    p = 0
    for arr_p in arr_pieces:
        length = arr_p[1] - arr_p[0]
        if length == 1:
            continue
        half_len = int(np.ceil(length / 2))
        for j in range(arr_p[0] + half_len, arr_p[1]):
            arr_res[j] = offset[p]
        p += 1
    return arr_res


def get_division_tree(n_agents):
    '''
    生成完整的划分树

    从全0（所有智能体共享一个网络）开始，逐层二分划分，
    直到每个智能体都拥有独立的网络索引。

    最后根据随机打乱的顺序重新排列，使得相邻的智能体
    不总是被分到同一组。

    Args:
        n_agents: 智能体数量

    Returns:
        np.ndarray: 划分树矩阵，形状 (max_level+1, n_agents)
    '''
    # 随机打乱智能体顺序
    agent2divitreeindex = np.arange(n_agents)
    np.random.shuffle(agent2divitreeindex)

    max_div = np.ceil(np.log2(n_agents)).astype(int)
    levels = np.zeros(shape=(max_div + 1, n_agents), dtype=int)
    # 逐层生成划分
    for ith, level in enumerate(levels):
        if ith == 0:
            continue
        res = _2div(levels[ith - 1, :])
        levels[ith, :] = res
    # 按照随机顺序重排
    res_levels = levels.copy()
    for i, div_tree_index in enumerate(agent2divitreeindex):
        res_levels[:, i] = levels[:, div_tree_index]
    return res_levels
