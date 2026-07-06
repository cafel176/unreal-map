"""
多头注意力机制模块 (Multi-Head Attention)

本模块实现了两种注意力机制：
1. MultiHeadAttention: 标准多头注意力，支持多注意力头并行计算
2. SimpleAttention: 简化版单头注意力，适用于轻量级场景

参考论文: "Attention is All You Need" (Vaswani et al., 2017)
代码参考: https://github.com/wouterkool/attention-tsp
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from torch.distributions.multivariate_normal import MultivariateNormal
from UTIL.tensor_ops import my_view  # 自定义张量视图工具函数


class MultiHeadAttention(nn.Module):
    """
    多头自注意力机制 (Multi-Head Self-Attention)

    将输入通过多个独立的注意力头进行投影，每个头学习不同的表示子空间，
    最后将所有头的输出拼接并通过输出投影矩阵。

    核心公式:
        Attention(Q, K, V) = softmax(QK^T / sqrt(d_k)) * V
        MultiHead(Q, K, V) = Concat(head_1, ..., head_h) * W_out

    Args:
        n_heads (int): 注意力头的数量，如 8
        input_dim (int): 输入特征的维度
        embed_dim (int, optional): 输出嵌入维度。若提供，则使用 W_out 投影
        val_dim (int, optional): 每个头的 Value 投影维度。默认为 embed_dim // n_heads
        key_dim (int, optional): 每个 Key 的投影维度。默认等于 val_dim

    Attributes:
        W_query (Parameter): Query 投影矩阵，形状 (n_heads, input_dim, key_dim)
        W_key (Parameter): Key 投影矩阵，形状 (n_heads, input_dim, key_dim)
        W_val (Parameter): Value 投影矩阵，形状 (n_heads, input_dim, val_dim)
        W_out (Optional[Parameter]): 输出投影矩阵，形状 (n_heads, key_dim, embed_dim)
        norm_factor (float): 缩放因子 = 1 / sqrt(key_dim)，防止点积值过大
    """
    # 代码参考来源: attention-tsp 图神经网络编码器
    def __init__(
            self,
            n_heads,
            input_dim,
            embed_dim=None,
            val_dim=None,
            key_dim=None
    ):
        super(MultiHeadAttention, self).__init__()

        # --- 参数校验与默认值设置 ---
        if val_dim is None:
            assert embed_dim is not None, "必须提供 embed_dim 或 val_dim"
            val_dim = embed_dim // n_heads  # 默认：每个 Value 维度 = 总维度 / 头数
        if key_dim is None:
            key_dim = val_dim  # Key 和 Value 默认使用相同维度

        # --- 存储超参数 ---
        self.n_heads = n_heads          # 注意力头数量
        self.input_dim = input_dim      # 输入特征维度
        self.embed_dim = embed_dim      # 输出嵌入维度（可选）
        self.val_dim = val_dim          # 每个头的 Value 维度
        self.key_dim = key_dim          # 每个 Key 的维度

        # 缩放因子: 防止点积结果过大导致 softmax 饱和（参考 "Attention is All You Need"）
        self.norm_factor = 1 / math.sqrt(key_dim)

        # --- 可训练参数 ---
        # Q/K/V 投影矩阵，每头独立一套投影权重
        # 形状说明: (n_heads, input_dim, key/val_dim)
        self.W_query = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_key = nn.Parameter(torch.Tensor(n_heads, input_dim, key_dim))
        self.W_val = nn.Parameter(torch.Tensor(n_heads, input_dim, val_dim))

        # 如果指定了输出维度，添加输出投影层
        if embed_dim is not None:
            self.W_out = nn.Parameter(torch.Tensor(n_heads, key_dim, embed_dim))

        # 初始化所有参数
        self.init_parameters()

    def init_parameters(self):
        """
        使用均匀分布初始化所有可训练参数

        初始化范围: [-1/sqrt(d), 1/sqrt(d)]，其中 d 为最后一维大小
        这种初始化方式可以保持激活值的方差稳定
        """
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))  # 基于 Xavier 初始化思想
            param.data.uniform_(-stdv, stdv)

    def forward(self, q, k=None, v=None, mask=None, return_attn=False, return_attn_weight=False):
        """
        前向传播入口 - 自动处理高维输入（batch 内嵌套）

        支持两种输入模式:
        1. 低维输入 (≤3D): 直接调用核心计算
        2. 高维输入 (>3D): 先展平前两维为 batch，计算后恢复原始形状

        Args:
            q (Tensor): Query 张量，形状 (*, n_query, input_dim) 或 (batch, n_query, input_dim)
            k (Tensor, optional): Key 张量，默认 None 表示自注意力（k=q）
            v (Tensor, optional): Value 张量，默认 None 表示 v=k
            mask (Tensor, optional): 注意力掩码，True 表示屏蔽该位置
                形状 (*, n_query, graph_size) 或 (batch, n_query, graph_size)
            return_attn (bool): 是否返回注意力权重
            return_attn_weight (bool): 是否返回原始未 softmax 的兼容度分数

        Returns:
            Tensor: 输出特征，形状 (*, n_query, embed_dim) 或 (batch, n_query, embed_dim)
            [Tensor]: 可选，注意力权重 (仅当 return_attn=True)
        """
        # 低维情况：直接调用核心计算函数
        if q.dim()<=3:
            out = self.forward_(q, k, v, mask, return_attn, return_attn_weight)
            if return_attn:
                out, attn = out
                assert attn.shape[0]==1  # 确保只有单个 batch 维度
                attn = attn.squeeze(0)   # 移除多余的 head 维度
                return out, attn
            return out

        # 高维情况：先展平 batch 维度
        hyper_dim = q.shape[:-2]  # 记录额外的维度信息用于后续恢复
        q = my_view(q, [-1, *q.shape[-2:]])  # 展平为 (batch, n_query, input_dim)
        if k is not None:
            k = my_view(k, [-1, *k.shape[-2:]])
        if v is not None:
            v = my_view(v, [-1, *v.shape[-2:]])
        if mask is not None:
            mask = my_view(mask, [-1, *mask.shape[-2:]])

        # 调用核心计算
        out = self.forward_(q, k, v, mask, return_attn, return_attn_weight)

        # 恢复原始形状
        if return_attn:
            out, attn = out
            if hyper_dim is not None:
                out = out.view(*hyper_dim, *out.shape[-2:])     # 恢复输出的额外维度
                attn = attn.view(*hyper_dim, *attn.shape[-2:])  # 恢复注意力的额外维度
            return out, attn
        else:
            if hyper_dim is not None:
                out = out.view(*hyper_dim, *q.shape[-2:])
            return out

    def forward_(self, q, k=None, v=None, mask=None, return_attn=False, return_attn_weight=False):
        """
        核心前向传播计算 - 单个 batch 的注意力计算

        完整计算流程:
        1. 线性投影: 将输入映射到 Q/K/V 空间
        2. 计算兼容度: Q * K^T / sqrt(d)
        3. 应用掩码（可选）
        4. Softmax 归一化得到注意力权重
        5. 加权求和: Attention * V
        6. 输出投影（如果设置了 embed_dim）

        Args:
            q (Tensor): Query，形状 (batch_size, n_query, input_dim)
            k (Tensor): Key/Value，形状 (batch_size, n_graph_size, input_dim)
            v (Tensor): Value，形状同 k（若不传则默认 v=k）
            mask (Tensor): 掩码张量，形状 (batch_size, n_query, graph_size)
                          True 表示不允许注意力（负邻接掩码）
            return_attn (bool): 是否返回注意力权重矩阵
            return_attn_weight (bool): 是否返回原始兼容度分数（需 n_heads=1）

        Returns:
            out (Tensor): 注意力输出，形状 (batch_size, n_query, embed_dim)
            [attn (Tensor)]: 注意力权重，形状 (n_heads, batch_size, n_query, graph_size)
        """
        # 自注意力模式: 如果没有传入 k/v，则使用 q 本身作为 k 和 v
        if k is None:
            k = q
        if v is None:
            v = k

        # ---- 步骤 1: 获取张量尺寸 ----
        # k 的形状应为 (batch_size, graph_size, input_dim)
        batch_size, graph_size, input_dim = k.size()
        n_query = q.size(1)  # query 序列长度
        assert q.size(0) == batch_size       # batch 大小必须一致
        assert q.size(2) == input_dim        # 特征维度必须一致
        assert input_dim == self.input_dim, "输入嵌入维度不匹配"

        # 展平 batch 维度以便与共享的投影矩阵相乘
        # 形状: (batch_size*graph_size, input_dim)
        kflat = k.contiguous().view(-1, input_dim)
        qflat = q.contiguous().view(-1, input_dim)
        vflat = v.contiguous().view(-1, input_dim)

        # 定义 reshape 目标形状: (n_heads, batch_size, seq_len, feature_dim)
        shp = (self.n_heads, batch_size, graph_size, -1)      # K/V 的形状
        shp_q = (self.n_heads, batch_size, n_query, -1)       # Q 的形状

        # ---- 步骤 2: 线性投影到 Q/K/V 子空间 ----
        # 利用广播机制: matmul 会自动处理 (batch*n, d) @ (n, d_in, d_out) -> (n, batch*n, d_out)
        Q = torch.matmul(qflat, self.W_query).view(shp_q)  # (n_heads, batch, n_query, key_dim)
        K = torch.matmul(kflat, self.W_key).view(shp)       # (n_heads, batch, graph_size, key_dim)
        V = torch.matmul(vflat, self.W_val).view(shp)       # (n_heads, batch, graph_size, val_dim)

        # ---- 步骤 3: 计算 Scaled Dot-Product Attention 兼容度 ----
        # compat[i,h,j,k] = Q[i,h,j] · K[i,h,k] / sqrt(d_k)
        # 形状: (n_heads, batch_size, n_query, graph_size)
        compatibility = self.norm_factor * torch.matmul(Q, K.transpose(2, 3))

        # 特殊模式: 返回原始兼容度分数（不经过 softmax）
        # 要求必须是单头注意力
        if return_attn_weight:
            assert self.n_heads == 1, "返回注意力权重仅支持单头"
            if mask is not None:
                mask = mask.view(1, batch_size, n_query, graph_size).expand_as(compatibility)
                compatibility[mask.bool()] = -math.inf  # 被屏蔽的位置设为负无穷
            return compatibility.squeeze(0)  # 移除 head 维度

        # ---- 步骤 4: 应用注意力掩码 ----
        # 被屏蔽的位置设为 -inf，softmax 后变为 0
        if mask is not None:
            # 扩展 mask 以匹配所有注意力头的维度
            mask = mask.view(1, batch_size, n_query, graph_size).expand_as(compatibility)
            compatibility[mask.bool()] = -math.inf

        # ---- 步骤 5: Softmax 归一化 ----
        # 在最后一个维度（graph_size/key 序列）上做 softmax
        attn = F.softmax(compatibility, dim=-1)

        # 处理特殊情况: 如果某个节点没有任何邻居，softmax 会产生 nan
        # 将这些 nan 位置修正为 0
        if mask is not None:
            attnc = attn.clone()
            attnc[mask.bool()] = 0  # 强制被屏蔽位置的注意力为 0
            attn = attnc

        # ---- 步骤 6: 加权聚合 Value 向量 ----
        # heads 形状: (n_heads, batch_size, n_query, val_dim)
        # 注意: 输入必须确保 V 中不存在 nan（否则 0*nan = nan）
        heads = torch.matmul(attn, V)

        # ---- 步骤 7: 输出投影 ----
        # 将所有头的输出拼接后通过 W_out 投影
        # 1. 重排: (n_heads, batch, n_query, val_dim) -> (batch, n_query, n_heads*val_dim)
        # 2. 投影: (batch, n_query, n_heads*val_dim) @ (n_heads*key_dim, embed_dim)
        # 3. 结果: (batch, n_query, embed_dim)
        out = torch.mm(
            heads.permute(1, 2, 0, 3).contiguous().view(-1, self.n_heads * self.val_dim),
            self.W_out.view(-1, self.embed_dim)
        ).view(batch_size, n_query, self.embed_dim)

        # ---- 返回结果 ----
        if return_attn:
            return out, attn  # 同时返回输出和注意力权重
        return out




class SimpleAttention(nn.Module):
    """
    简化的单头注意力机制 (Simple Single-Head Attention)

    与 MultiHeadAttention 相比:
    - 仅支持单头计算（无 n_heads 参数）
    - 不区分 Q/K/V 的不同投影维度
    - 代码更简洁，适合轻量级场景或快速原型验证

    Args:
        h_dim (int): 输入/输出隐藏层的维度

    Attributes:
        W_query (Parameter): Query 投影矩阵，形状 (h_dim, h_dim)
        W_key (Parameter): Key 投影矩阵，形状 (h_dim, h_dim)
        W_val (Parameter): Value 投影矩阵，形状 (h_dim, h_dim)
    """

    def __init__(self, h_dim):
        super().__init__()
        # 单头情况下 Q/K/V 共享相同的隐藏维度
        self.W_query = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.W_key = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.W_val = nn.Parameter(torch.Tensor(h_dim, h_dim))
        self.init_parameters()

    def init_parameters(self):
        """Xavier 均匀初始化"""
        for param in self.parameters():
            stdv = 1. / math.sqrt(param.size(-1))
            param.data.uniform_(-stdv, stdv)

    def forward(self, k, q, v, mask=None):
        """
        简化版前向传播

        Args:
            k (Tensor): Key 输入
            q (Tensor): Query 输入
            v (Tensor): Value 输入
            mask (Tensor, optional): 注意力掩码

        Returns:
            Tensor: 加权聚合后的输出

        计算流程:
        1. Q/K/V 线性变换
        2. 计算缩放点积兼容度: Q*K^T / sqrt(d)
        3. 应用掩码（被遮蔽位置设为 -inf）
        4. Softmax + NaN 处理（无邻居节点时 softmax 输出 nan，修正为 0）
        5. 加权求和: score * V
        """
        # 线性投影
        Q = torch.matmul(q, self.W_query)
        K = torch.matmul(k, self.W_key)
        V = torch.matmul(v, self.W_val)

        # 缩放点积注意力分数
        norm_factor = 1 / math.sqrt(Q.shape[-1])
        compat = norm_factor * torch.matmul(Q, K.transpose(-1, -2))

        # 应用掩码: 被屏蔽位置设为负无穷（softmax 后趋近于 0）
        if mask is not None:
            _mask = mask.bool()
            # 确保mask维度与compat匹配：compat是 [*, n_query, n_key]
            if _mask.dim() == compat.dim() and _mask.shape[-1] != compat.shape[-1]:
                _mask = _mask[..., :compat.shape[-1]]  # 截断最后一维对齐
            compat[_mask] = -math.inf

        # Softmax 并处理 NaN: 当节点无有效邻居时，softmax 全部是 -inf 导致 nan
        # 使用 nan_to_num 将 nan 替换为 0
        score = torch.nan_to_num(F.softmax(compat, dim=-1), 0)

        # 加权求和得到最终输出
        return torch.matmul(score, V)
