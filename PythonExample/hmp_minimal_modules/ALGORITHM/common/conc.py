"""
Concentration (集中注意力) 模块

实现了一种面向多智能体场景的注意力机制，让每个智能体能够"聚焦"于
环境中最重要的若干个其他智能体（或实体）。

两种变体:
1. **Concentration**: CT (Concentration Type) 版本，使用 CT_W_* 前缀参数
2. **ConcentrationHete**: AT (Attention/Heterogeneous?) 版本，使用 AT_W_* 前缀参数
   
   两者在结构上几乎相同，区别主要在于参数命名（可能用于区分同构/异构场景）。

核心思想:
- 每个 Agent (Self) 需要从环境中选择性地关注其他 Agent/Others
- 不是平等地对待所有 Others，而是根据注意力分数选择 Top-K 个最相关的
- 双分支输出:
  - Motivational Branch (激励分支): 加权聚合信息，用于"动机/意图"建模
  - Forward Branch (前向分支): Top-K 拼接信息，用于"决策/行动"计算

应用场景:
- MOBA 游戏: 英雄选择关注哪些敌方/友方单位
- RTS 游戏: 单位选择攻击哪些目标
- 多机器人协作: 机器人选择与哪些队友通信

数据流:
```
vs (Self state) ──┐
                   ├── Attention(Q,K) ── score (注意力权重)
ve (Others state)─┘
                         │
        ┌────────────────┼────────────────┐
        ▼                                 ▼
Motivational Branch                 Forward Branch
(score · V → MLP)              (TopK concat → MLP)
        │                                 │
        ▼                                 ▼
   v_M_final (激励特征)            v_C_final (决策特征)
```
"""

import math
import torch
import time
import random
import torch.nn as nn
import torch.nn.functional as F
from UTIL.tensor_ops import my_view, __hash__, __hashn__, pad_at_dim, gather_righthand
# my_view: 张量重塑, pad_at_dim: 指定维度填充, gather_righthand: 按索引取元素


class Concentration(nn.Module):
    """
    集中注意力模块 - CT 版本 (Concentration Module)

    让 Self 智能体通过注意力机制选择性聚焦于 Others 中的 Top-K 个实体。

    Architecture:
        Input: vs (Self hidden state), ve (Others hidden states), ve_dead (death mask)
          │
          ├── Q = vs @ W_query, K = ve @ W_key
          ├── score = softmax(Q·K^T / sqrt(d))  (屏蔽已死亡实体)
          │
          ├── [Motivational Branch]
          │     Va = score · (ve @ W_val)
          │     v_M = MLP([vs; Va])  →  v_M_final
          │
          └── [Forward Branch]
                idx = argsort(score, descending=True)[:n_focus_on]
                ve_C = gather(ve, idx)  # Top-K others' states
                v_C = MLP([vs; ve_C])  →  v_C_final

    Args:
        n_focus_on (int): 要关注的实体数量 (Top-K 中的 K)
        h_dim (int): 隐藏状态维度（Self 和 Others 的特征维度）
        skip_connect (bool): 是否使用跳跃连接（将额外特征拼接到 ve/vs 上）
        skip_connect_dim (int): 跳跃连接特征的额外维度
        adopt_selfattn (bool): 是否在 forward branch 中加一层自注意力（已废弃）

    Attributes:
        CT_W_query (Parameter): Query 投影矩阵 (h_dim × h_dim)
        CT_W_key (Parameter): Key 投影矩阵 (h_dim × h_dim)
        CT_W_val (Parameter): Value 投影矩阵 (h_dim × h_dim)
        CT_motivate_mlp (Sequential): 激励分支的两层 MLP (Linear→ReLU)
        AT_forward_mlp (Sequential): 前向分支的两层 MLP (Linear→ReLU)
    """

    def __init__(self, n_focus_on, h_dim, skip_connect=False, skip_connect_dim=0, adopt_selfattn=False):
        super().__init__()
        # --- 基本配置 ---
        self.n_focus_on = n_focus_on      # 关注数量 (Top-K)
        self.skip_connect = skip_connect    # 是否启用跳跃连接
        self.skip_dim = h_dim + skip_connect_dim  # 拼接后的总维度
        self.adopt_selfattn = adopt_selfattn      # 自注意力开关（已废弃）

        # --- 注意力投影矩阵 ---
        self.CT_W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))  # Query 投影
        self.CT_W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))    # Key 投影
        self.CT_W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))   # Value 投影

        # --- MLP 网络 ---
        # 激励分支: [Self; WeightedOthers] → h_dim (先 2x 再回到 h_dim)
        self.CT_motivate_mlp = nn.Sequential(
            nn.Linear(h_dim * 2, h_dim),
            nn.ReLU(inplace=True)
        )
        # 前向分支: [Self; TopK_Others] → h_dim
        self.AT_forward_mlp = nn.Sequential(
            nn.Linear((n_focus_on + 1) * self.skip_dim, h_dim),
            nn.ReLU(inplace=True)
        )

        # 自注意力已不再支持
        if self.adopt_selfattn:
            assert False, ('不再支持自注意力模式')

        # Xavier 初始化
        self.init_parameters()


    def init_parameters(self):
        """Xavier 均匀初始化所有可训练参数"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)


    def forward(self, vs, ve, ve_dead, skip_connect_ze=None, skip_connect_zs=None):
        """
        前向传播

        Args:
            vs (Tensor): Self 智能体的隐藏状态
                形状: (batch, 1, h_dim) — 注意第二维是 1（只有一个 Self）
            ve (Tensor): Other 实体的隐藏状态集合
                形状: (batch, n_others, h_dim)
            ve_dead (Tensor): Others 的死亡掩码
                形状: (batch, n_others)，True 表示已死亡
            skip_connect_ze (Tensor, optional): Others 的跳跃连接特征
                形状: (batch, n_others, skip_connect_dim)
            skip_connect_zs (Tensor, optional): Self 的跳跃连接特征
                形状: (batch, 1, skip_connect_dim)

        Returns:
            tuple: (v_C_final, v_M_final)
                - v_C_final (Tensor): 前向分支输出，形状 (batch, h_dim)
                - v_M_final (Tensor): 激励分支输出，形状 (batch, h_dim)
        """
        mask = ve_dead  # 死亡掩码

        # ====== Step 1: 计算注意力分数 ======
        Q = torch.matmul(vs, self.CT_W_query)   # Self → Query
        K = torch.matmul(ve, self.CT_W_key)     # Others → Key

        # Scaled Dot-Product Attention
        norm_factor = 1 / math.sqrt(Q.shape[-1])  # 1/sqrt(d_k)
        compat = norm_factor * torch.matmul(Q, K.transpose(2, 3))  # (B, 1, n_other)

        assert compat.shape[-2] == 1, "Query 序列长度必须为 1"
        compat = compat.squeeze(-2)  # (B, n_other)

        # 屏蔽已死亡的实体: 设为 -inf（softmax 后趋近于 0）
        compat[mask.bool()] = -math.inf

        # Softmax 得到注意力权重
        score = F.softmax(compat, dim=-1)  # (B, n_other)

        # 处理 NaN: 如果所有 other 都死了，softmax 输出 nan → 修正为 0
        score = torch.nan_to_num(score, 0)

        # ====== Step 2: 激励分支 (Motivational Branch) ======
        # 目的: 获取一个全局加权聚合的上下文表示，反映"整体环境态势感知"
        Va = torch.matmul(
            score.unsqueeze(-2),  # (B, 1, n_other)
            torch.matmul(ve, self.CT_W_val)  # (B, n_other, h_dim) Value 投影
        )  # (B, 1, h_dim) — 加权聚合的 Others 表示

        # 拼接 Self 和聚合 Others，通过 MLP 得到激励特征
        v_M = torch.cat((vs, Va), -1).squeeze(-2)  # (B, h_dim*2) → squeeze → (B, h_dim*2)
        v_M_final = self.CT_motivate_mlp(v_M)      # (B, h_dim)

        # ====== Step 3: 前向分支 (Forward Branch) ======
        # 目的: 选择 Top-K 最相关的 Others，拼接详细信息供决策使用

        # 3a. 按注意力分数降序排列，取 Top-K 索引
        score_sort_index = torch.argsort(score, dim=-1, descending=True)  # (B, n_other)
        score_sort_drop_index = score_sort_index[..., :self.n_focus_on]  # (B, K)

        # 3b. （可选）跳跃连接: 拼接额外特征
        if self.skip_connect:
            ve = torch.cat((ve, skip_connect_ze), -1)  # Others + extra
            vs = torch.cat((vs, skip_connect_zs), -1)  # Self + extra

        # 3c. 按 Top-K 索引 gathering Others 的状态
        ve_C = gather_righthand(src=ve, index=score_sort_drop_index, check=False)  # (B, K, dim)

        # 3d. 处理 Others 数量不足 K 的情况（padding 填充）
        need_padding = (score_sort_drop_index.shape[-1] != self.n_focus_on)
        if need_padding:
            print('the n_focus param is larger than input, advise: pad observation instead of pad here')
            ve_C = pad_at_dim(ve_C, dim=-2, n=self.n_focus_on)  # 填充到 K 个

        # 3e. 拼接 Self + Top-K Others
        v_C_stack = torch.cat((vs, ve_C), dim=-2)  # (B, 1+K, dim)

        # （已废弃的自注意力路径）
        if self.adopt_selfattn:
            v_C_stack = self.AT_Attention(v_C_stack, mask=None)

        # 3f. 展平并通过 MLP
        v_C_flat = my_view(v_C_stack, [0, 0, -1])  # (B, (1+K)*dim)
        assert v_C_stack.dim() == 4  # 应为 4D: (B, n_head?, seq_len, dim) —— 实际不用 head
        v_C_final = self.AT_forward_mlp(v_C_flat)  # (B, h_dim)

        return v_C_final, v_M_final




class ConcentrationHete(nn.Module):
    """
    集中注意力模块 - 异构版本 (Concentration Heterogeneous Version)

    结构与 Concentration 几乎完全相同，区别在于:
    - 参数前缀: AT_W_* 替代 CT_W_*
    - MLP 前缀: AT_motivate_mlp / AT_forward_mlp 替代 CT_*
    - 设计意图: 可能用于异构多智能体场景（不同类型的智能体有不同的参数集）

    详细文档请参考 Concentration 类，两者的接口和行为一致。
    """

    def __init__(self, n_focus_on, h_dim, skip_connect=False, skip_connect_dim=0, adopt_selfattn=False):
        super().__init__()
        self.n_focus_on = n_focus_on
        self.skip_connect = skip_connect
        self.skip_dim = h_dim + skip_connect_dim

        # AT 版本的投影矩阵（命名不同，作用相同）
        self.AT_W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.AT_W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.AT_W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))

        # AT 版本的 MLP
        self.AT_motivate_mlp = nn.Sequential(nn.Linear(h_dim * 2, h_dim), nn.ReLU(inplace=True))
        self.AT_forward_mlp = nn.Sequential(nn.Linear((n_focus_on+1)*self.skip_dim, h_dim), nn.ReLU(inplace=True))

        self.adopt_selfattn = adopt_selfattn
        if self.adopt_selfattn:
            assert False, ('no longer support')
        self.init_parameters()


    def init_parameters(self):
        """Xavier 均匀初始化"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)


    def forward(self, vs, ve, ve_dead, skip_connect_ze=None, skip_connect_zs=None):
        """
        前向传播（与 Concentration.forward 逻辑完全一致）

        Args:
            vs (Tensor): Self 隐藏状态，形状 (batch, 1, h_dim)
            ve (Tensor): Others 隐藏状态，形状 (batch, n_others, h_dim)
            ve_dead (Tensor): 死亡掩码，形状 (batch, n_others)
            skip_connect_ze (Tensor, optional): Others 跳跃连接特征
            skip_connect_zs (Tensor, optional): Self 跳跃连接特征

        Returns:
            tuple: (v_C_final, v_M_final) — 决策特征和激励特征
        """
        mask = ve_dead

        # 注意力计算
        Q = torch.matmul(vs, self.AT_W_query)
        K = torch.matmul(ve, self.AT_W_key)

        norm_factor = 1 / math.sqrt(Q.shape[-1])
        compat = norm_factor * torch.matmul(Q, K.transpose(2, 3))

        assert compat.shape[-2] == 1
        compat = compat.squeeze(-2)

        # 屏蔽死亡实体
        compat[mask.bool()] = -math.inf
        score = F.softmax(compat, dim=-1)

        # NaN 处理
        score = torch.nan_to_num(score, 0)

        # ====== 激励分支 ======
        Va = torch.matmul(score.unsqueeze(-2), torch.matmul(ve, self.AT_W_val))
        v_M = torch.cat((vs, Va), -1).squeeze(-2)
        v_M_final = self.AT_motivate_mlp(v_M)

        # ====== 前向分支 ======
        # Top-K 选择
        score_sort_index = torch.argsort(score, dim=-1, descending=True)
        score_sort_drop_index = score_sort_index[..., :self.n_focus_on]

        # 跳跃连接
        if self.skip_connect:
            ve = torch.cat((ve, skip_connect_ze), -1)
            vs = torch.cat((vs, skip_connect_zs), -1)

        # Gathering Top-K
        ve_C = gather_righthand(src=ve, index=score_sort_drop_index, check=False)

        # Padding（如果 Others 数量不足 K）
        need_padding = (score_sort_drop_index.shape[-1] != self.n_focus_on)
        if need_padding:
            print('the n_focus param is larger than input, advise: pad observation instead of pad here')
            ve_C = pad_at_dim(ve_C, dim=-2, n=self.n_focus_on)

        # 拼接 + MLP
        v_C_stack = torch.cat((vs, ve_C), dim=-2)

        if self.adopt_selfattn:
            v_C_stack = self.AT_Attention(v_C_stack, mask=None)

        v_C_flat = my_view(v_C_stack, [0, 0, -1]); assert v_C_stack.dim()==4
        v_C_final = self.AT_forward_mlp(v_C_flat)

        return v_C_final, v_M_final
