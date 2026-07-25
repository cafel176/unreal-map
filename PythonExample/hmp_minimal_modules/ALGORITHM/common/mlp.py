"""
多层感知机网络模块
===============================
提供三种常用神经网络组件：
    1. SimpleMLP — 简单的多层感知机，支持可选的前置动态归一化
    2. ResLinear — 带残差连接的线性块（Pre-LN 风格）
    3. LinearFinal — 专为策略网络输出层设计的线性层（配合小增益正交初始化）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from .norm import DynamicNorm


class SimpleMLP(nn.Module):
    '''
    简单多层感知机（MLP）

    一个两层的全连接网络（输入→隐藏→输出），隐藏层使用 ReLU 激活。
    可选择在输入层之前添加 DynamicNorm 动态归一化。

    Args:
        in_dim (int): 输入特征维度
        out_dim (int): 输出特征维度
        hidden_dim (int): 隐藏层维度，默认128
        use_normalization (bool): 是否在输入层前添加动态归一化，默认False

    Shape:
        - Input: (..., in_dim)
        - Output: (..., out_dim)
    '''
    def __init__(self, in_dim, out_dim, hidden_dim=128, use_normalization=False):
        super().__init__()
        activation_func = nn.ReLU

        if use_normalization:
            # 带前置动态归一化的 MLP
            self.mlp = nn.Sequential(
                DynamicNorm(in_dim, only_for_last_dim=True, exclude_one_hot=True),
                nn.Linear(in_dim, hidden_dim),
                activation_func(inplace=True),
                nn.Linear(hidden_dim, out_dim)
            )
        else:
            # 标准双层 MLP
            self.mlp = nn.Sequential(
                nn.Linear(in_dim, hidden_dim),
                activation_func(inplace=True),
                nn.Linear(hidden_dim, out_dim)
            )

    def forward(self, x):
        return self.mlp(x)


class ResLinear(nn.Module):
    '''
    残差线性块（ResLinear）

    采用 Pre-LN 风格的残差连接结构：输入 → Linear + ReLU → Linear → + 残差 → ReLU。
    可选地在最前面增加一个输入变换线性层，用于将输入维度映射到 io_dim。

    Args:
        io_dim (int): 输入/输出的共同维度（残差连接要求输入输出同维）
        h_dim (int): 中间隐藏层维度
        need_input_tf (bool): 是否需要输入变换层（当输入维度≠io_dim时使用）
        input_tf_dim (int): 输入变换层的输入维度（仅在need_input_tf=True时有效）
        inplace_relu (bool): ReLU 是否 inplace 操作

    Shape:
        - Input: (..., io_dim) 或 (..., input_tf_dim)（若 need_input_tf=True）
        - Output: (..., io_dim)
    '''
    def __init__(self, io_dim, h_dim, need_input_tf=False,
                 input_tf_dim=None, inplace_relu=True) -> None:
        super(ResLinear, self).__init__()
        self.need_input_tf = need_input_tf
        if need_input_tf:
            # 输入变换层，将 input_tf_dim 映射到 io_dim
            self.f0 = nn.Linear(input_tf_dim, io_dim)

        # 残差块：Linear → ReLU → Linear
        self.f1 = nn.Linear(io_dim, h_dim)
        self.lkrelu = nn.ReLU(inplace=True) if inplace_relu else nn.ReLU(inplace=False)
        self.f2 = nn.Linear(h_dim, io_dim)

    def forward(self, xo):
        '''
        前向传播

        如果 need_input_tf=True，先将输入通过 f0 变换到 io_dim 维度。
        然后执行残差块：f1 → ReLU → f2 → + 残差 → ReLU。

        Args:
            xo: 输入张量

        Returns:
            torch.Tensor: 输出张量，维度与 io_dim 相同
        '''
        if self.need_input_tf:
            xo = self.f0(xo)                # 输入维度变换
        x = self.lkrelu(self.f1(xo))         # 隐藏层 + 激活
        x = self.f2(x) + xo                  # 残差连接
        x = self.lkrelu(x)                   # 输出激活
        return x


class LinearFinal(nn.Module):
    '''
    最终输出线性层

    此模块的行为与 nn.Linear 完全相同，但使用了不同的类名 "LinearFinal"，
    以便在 net_manifest.weights_init 中匹配到特殊的初始化策略
    （小增益正交初始化 gain=0.01，使初始策略接近均匀分布，利于早期探索）。

    __constants__ 中声明的属性会被 TorchScript 序列化时保留。

    Args:
        in_features (int): 输入特征维度
        out_features (int): 输出特征维度
        bias (bool): 是否包含偏置项，默认True

    Shape:
        - Input: (..., in_features)
        - Output: (..., out_features)
    '''
    __constants__ = ['in_features', 'out_features']
    in_features: int
    out_features: int
    weight: torch.Tensor

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super(LinearFinal, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias)

    def extra_repr(self) -> str:
        return 'in_features={}, out_features={}, bias={}'.format(
            self.in_features, self.out_features, self.bias is not None
        )
