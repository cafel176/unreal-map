"""
超网络（HyperNetwork）模块
===============================
超网络是一种特殊的神经网络结构，其核心思想是：用一个网络（超网络）来生成
另一个网络（目标网络）的权重参数。这使得目标网络的行为可以根据超网络的输入
（即 hyper_x）进行动态调整，实现了"条件化参数生成"。

本模块提供两种实现：
    1. HyperNet — 单隐藏层的超网络结构，参考 QMIX 论文中的超网络设计
    2. MyHyperNet — 可配置多层的通用超网络，支持任意深度的层结构

典型应用场景：
    - 多智能体协作中，根据全局状态动态生成每个智能体的网络参数
    - 条件化策略（Conditional Policy），根据环境上下文动态调整行为
"""
from re import X
import torch
import torch.nn as nn
import torch.nn.functional as F
from UTIL.tensor_ops import my_view


class HyperNet(nn.Module):
    '''
    超网络（单隐藏层版本）

    参考 QMIX 论文中的超网络设计。超网络根据 hyper_x（通常是全局状态）
    动态生成目标网络的权重 w 和偏置 b，使得目标网络对不同的输入条件
    表现出不同的行为。

    网络结构（生成一个两层目标网络）:
        - hyper_w1: 生成第一层权重 (hyper_input_dim → x_input_dim * embed_dim)
        - hyper_b1: 生成第一层偏置 (hyper_input_dim → embed_dim)
        - hyper_w2: 生成第二层权重 (hyper_input_dim → embed_dim * embed_dim)
        - hyper_b2: 生成第二层偏置 (hyper_input_dim → 1)

    Args:
        x_input_dim: 目标网络输入维度
        embed_dim: 目标网络隐藏层维度
        hyper_input_dim: 超网络输入维度（通常为全局状态维度）

    Shape:
        - x: (..., x_input_dim) — 目标网络的输入
        - hyper_x: (..., hyper_input_dim) — 超网络的输入（条件）
        - Output: (..., 1) — 目标网络的输出
    '''
    def __init__(self, **kwargs):
        super(HyperNet, self).__init__()

        self.x_input_dim = kwargs['x_input_dim']
        self.embed_dim = kwargs['embed_dim']
        self.hyper_input_dim = kwargs['hyper_input_dim']

        # ---- 第一层权重生成器 ----
        # 输出维度 = x_input_dim * embed_dim，之后 reshape 为 (x_input_dim, embed_dim)
        self.hyper_w1 = nn.Sequential(
            nn.Linear(self.hyper_input_dim, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, self.x_input_dim * self.embed_dim)
        )
        # 第一层偏置生成器
        self.hyper_b1 = nn.Sequential(nn.Linear(self.hyper_input_dim, self.embed_dim))

        # ---- 第二层权重生成器 ----
        self.hyper_w2 = nn.Sequential(
            nn.Linear(self.hyper_input_dim, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, self.embed_dim * self.embed_dim)
        )
        # 第二层偏置生成器（输出维度为1，最终输出为标量）
        self.hyper_b2 = nn.Sequential(
            nn.Linear(self.hyper_input_dim, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, 1)
        )

    def forward(self, x, hyper_x):
        '''
        前向传播

        根据 hyper_x 动态生成目标网络的权重，然后用这些权重处理输入 x。

        Args:
            x: 目标网络的输入，形状 (batch, n_agent, x_input_dim)
            hyper_x: 条件输入，形状 (batch, n_agent, hyper_input_dim)

        Returns:
            torch.Tensor: 目标网络输出，形状 (batch, n_agent, 1)
        '''
        assert hyper_x.dim() == 3

        # 生成第一层权重并 reshape: (..., x_input_dim, embed_dim)
        w1 = my_view(self.hyper_w1(hyper_x), [0, 0, self.x_input_dim, self.embed_dim])
        # 生成第一层偏置并添加维度用于广播: (..., 1, embed_dim)
        b1 = self.hyper_b1(hyper_x).unsqueeze(-2)

        # 生成第二层权重并 reshape: (..., embed_dim, embed_dim)
        w2 = my_view(self.hyper_w2(hyper_x), [0, 0, self.embed_dim, self.embed_dim])
        # 生成第二层偏置: (..., 1, 1)
        b2 = self.hyper_b2(hyper_x).unsqueeze(-2)

        # 目标网络计算
        x = x.unsqueeze(-2)                           # (..., 1, x_input_dim)
        hidden = F.elu(torch.matmul(x, w1) + b1)       # (..., 1, embed_dim)
        y = torch.matmul(hidden, w2) + b2              # (..., 1, 1)

        return y.squeeze(-2)                            # (..., 1)


class MyHyperNet(nn.Module):
    '''
    可配置多层深度的通用超网络

    与 HyperNet 固定为两层不同，MyHyperNet 允许通过 layer_out_dims 参数
    指定任意深度的目标网络结构。每一层的权重和偏置都由一个独立的超网络生成。

    Args:
        x_in_dim: 目标网络输入维度
        hyber_in_dim: 超网络输入维度
        layer_out_dims: 每层的输出维度列表（决定了目标网络的深度和宽度）
                       例如 [32, 1] 表示2层网络，隐藏层32维，输出1维
        hyber_hid_dim: 超网络的隐藏层维度

    Shape:
        - x: (..., x_in_dim)
        - hyper_x: (..., hyber_in_dim)
        - Output: (..., layer_out_dims[-1])
    '''
    def __init__(self, x_in_dim, hyber_in_dim, layer_out_dims, hyber_hid_dim):
        super(MyHyperNet, self).__init__()

        self.x_in_dim = x_in_dim
        self.layer_out_dims = layer_out_dims
        self.hyber_in_dim = hyber_in_dim
        self.hyber_hid_dim = hyber_hid_dim
        self.n_layer = len(self.layer_out_dims)

        # 构建每层的维度元组：[(in_0, out_0), (in_1, out_1), ...]
        self.layer_dim_dict = [(x_in_dim, layer_out_dims[0])] + \
            [(d_in, d_out) for d_in, d_out in zip(layer_out_dims[:-1], layer_out_dims[1:])]

        # 每层的权重生成器：hyber_in_dim → hyber_hid_dim → d_in * d_out
        self.weight_each_layer = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hyber_in_dim, self.hyber_hid_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.hyber_hid_dim, d_in * d_out)
            )
            for d_in, d_out in self.layer_dim_dict
        ])

        # 每层的偏置生成器：hyber_in_dim → hyber_hid_dim → d_out
        self.bias_each_layer = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.hyber_in_dim, self.hyber_hid_dim),
                nn.ReLU(inplace=True),
                nn.Linear(self.hyber_hid_dim, d_out)
            )
            for d_in, d_out in self.layer_dim_dict
        ])

    def forward(self, x, hyper_x):
        '''
        前向传播

        逐层生成权重、计算前向传播。最后一层不使用激活函数，
        中间层使用 ReLU 激活。

        Args:
            x: 目标网络输入，形状 (..., x_in_dim)
            hyper_x: 条件输入，形状 (..., hyber_in_dim)

        Returns:
            torch.Tensor: 目标网络输出，形状 (..., layer_out_dims[-1])
        '''
        assert hyper_x.dim() == 3
        x = x.unsqueeze(-2)  # (..., 1, x_in_dim)

        for i in range(self.n_layer):
            d_in, d_out = self.layer_dim_dict[i]

            # 生成当前层的权重和偏置
            w = my_view(self.weight_each_layer[i](hyper_x), [0, 0, d_in, d_out])
            b = self.bias_each_layer[i](hyper_x).unsqueeze(-2)

            # 前向传播：x * w + b
            x = torch.matmul(x, w) + b

            # 激活函数（最后一层不使用）
            is_last_layer = (i == (self.n_layer - 1))
            if not is_last_layer:
                x = F.relu(x, inplace=True)

        return x.squeeze(-2)  # (..., d_out)
