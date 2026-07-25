"""
神经网络参数初始化配置清单模块
===============================
定义神经网络各层/模块的权重初始化策略。通过一个类型名称到初始化函数的映射表，
为不同类型的网络层指定特定的初始化方法。

初始化策略:
    - Linear 层: 正交初始化（orthogonal_），偏置项均匀初始化
    - LinearFinal 层（最后一层）: 正交初始化但增益极小（0.01），使初始输出接近零
    - 其他模块: 默认无需特殊初始化（None），使用框架自带初始化

使用方式:
    在模型定义中调用 weights_init 函数，会自动根据模块类型查找对应的初始化策略。
    例如:
        model.apply(weights_init)
"""
import torch.nn as nn


def weights_init(m):
    '''
    神经网络模块的权重初始化函数

    根据模块的类型名称（class name）查找预定义的初始化策略并执行。
    适用于作为 model.apply(weights_init) 的回调函数。

    支持的模块类型:
        - Linear: 使用正交初始化 + 偏置均匀分布
        - LinearFinal: 使用极小增益正交初始化（适合策略网络的输出层）
        - 其他模块（Net, BatchNorm1d, ReLU 等）: 无特殊初始化，使用默认值

    Args:
        m (nn.Module): 待初始化的神经网络模块（由 model.apply 传入）

    Raises:
        AssertionError: 如果模块类型不在 initial_fn_dict 的键中
    '''
    def init_Linear(m, final_layer=False):
        '''
        初始化 Linear 层的权重和偏置

        Args:
            m (nn.Linear): 线性层模块
            final_layer (bool): 是否为最后一层
                - 普通层: gain=1，标准的正交初始化
                - 最后一层: gain=0.01，使初始输出接近零，有利于早期探索
        '''
        # 权重使用正交初始化
        nn.init.orthogonal_(m.weight.data)
        if final_layer:
            # 最后一层使用非常小的增益，避免初始时的大幅随机动作
            nn.init.orthogonal_(m.weight.data, gain=0.01)
        # 偏置项在 [-0.02, 0.02] 范围内均匀初始化
        if m.bias is not None:
            nn.init.uniform_(m.bias.data, a=-0.02, b=0.02)

    # 类型名称到初始化函数的映射表
    # None 表示使用框架默认初始化，无需额外操作
    initial_fn_dict = {
        # ========== 网络容器 ==========
        'Net': None,                    # 自定义网络主体
        'NetCentralCritic': None,       # 中心化评论家网络
        'DataParallel': None,           # 数据并行包装
        'Sequential': None,             # 顺序容器
        'ModuleList': None,             # 模块列表
        'ModuleDict': None,             # 模块字典

        # ========== 激活函数 ==========
        'Tanh': None,                   # 双曲正切激活
        'ReLU': None,                   # ReLU 激活
        'LeakyReLU': None,              # 带泄漏的 ReLU 激活
        'Softmax': None,                # Softmax 函数

        # ========== 归一化层 ==========
        'BatchNorm1d': None,            # 1D 批归一化
        'DynamicNorm': None,            # 动态归一化
        'DynamicNormFix': None,         # 固定参数的动态归一化

        # ========== 注意力机制 ==========
        'MultiHeadAttention': None,     # 多头注意力
        'SimpleAttention': None,        # 简单注意力
        'SelfAttention_Module': None,   # 自注意力模块

        # ========== MLP 相关 ==========
        'SimpleMLP': None,              # 简单多层感知机
        'Linear': init_Linear,          # 线性层 → 正交初始化
        'LinearFinal': lambda m: init_Linear(m, final_layer=True),  # 最终线性层 → 小增益正交
        'ResLinear': None,              # 残差线性层

        # ========== 概率分布 ==========
        'Concentration': None,          # 概率集中度参数
        'ConcentrationHete': None,      # 异质概率集中度参数

        # ========== 其他网络结构 ==========
        'Pnet': None,                   # 策略网络
        'EXTRACT': None,                # 特征提取器
        'HyperNet': None,               # 超网络
        'MyHyperNet': None,             # 自定义超网络
        'DivTree': None,                # 分叉树结构
    }

    classname = m.__class__.__name__
    # 确保所有模块类型都有对应的初始化策略（即使是 None）
    assert classname in initial_fn_dict.keys(), (
        'how to handle the initialization of this class? ', classname
    )
    init_fn = initial_fn_dict[classname]
    if init_fn is None:
        return       # 使用框架默认初始化
    init_fn(m)       # 执行自定义初始化
