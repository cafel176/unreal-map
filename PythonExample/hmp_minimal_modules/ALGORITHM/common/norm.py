"""
动态归一化模块 (Dynamic Normalization)

作者: CASIA, fuqingxu

实现了一种运行时可学习的归一化方法，其特点是:
1. **统计量作为网络参数**: 均值和方差存储为 nn.Parameter，
   可以随模型一起保存和加载
2. **在线更新**: 使用 Welford 在线算法逐步更新均值和方差，
   无需存储全部历史数据
3. **智能排除**:
   - exclude_one_hot: 自动检测并跳过 one-hot 编码特征（值为 -1, 0, 1）的归一化
   - exclude_nan: 排除包含 NaN 的样本

适用场景:
- 强化学习中观测空间的在线标准化
- 数据流式处理中的自适应归一化
- 分布可能随时间变化的动态环境

警告: 此模块在多 GPU 设置下可能会有问题（因为参数在不同进程间不完全同步）
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions.categorical import Categorical
from torch.distributions.multivariate_normal import MultivariateNormal
from UTIL.tensor_ops import my_view                    # 自定义张量重塑工具
from UTIL.tensor_ops import Args2tensor_Return2numpy  # numpy/tensor 自动转换装饰器


class DynamicNorm(nn.Module):
    """
    基础版动态归一化 (Dynamic Normalization - Basic Version)

    使用在线算法维护运行均值和方差，对输入进行 Z-score 标准化。

    数学公式:
        y = clip((x - μ) / sqrt(σ² + ε), -10, 10)

    其中 μ 和 σ² 通过 Welford 在线算法持续更新。

    Args:
        input_size (int): 输入特征维度（最后一维的大小）
        only_for_last_dim (bool): 是否只对最后一维做归一化（目前仅支持 True）
        exclude_one_hot (bool): 是否自动排除 one-hot 特征（值为 -1, 0, 1 的维度）
        exclude_nan (bool): 是否在统计计算中排除含 NaN 的样本

    Attributes:
        mean (Parameter): 运行均值向量，形状 (input_size,)，不可梯度更新
        var (Parameter): 运行方差向量，形状 (input_size,)，不可梯度更新
        n_sample (Parameter): 已处理的样本总数计数器
        one_hot_filter (Parameter): one-hot 特征过滤掩码，True 表示跳过该维度
        patience (int): 初始化阶段的容错步数
    """
    # ! 警告! 此模块会影响多 GPU 设置！
    def __init__(self, input_size, only_for_last_dim, exclude_one_hot=True, exclude_nan=False):
        super().__init__()
        assert only_for_last_dim  # 目前仅支持对最后维度做归一化

        # --- 配置选项 ---
        self.exclude_one_hot = exclude_one_hot  # 是否排除 one-hot 特征
        self.input_size = input_size              # 输入维度
        self.exclude_nan = exclude_nan            # 是否排除 NaN 样本
        self.patience = 1000                      # 初始化阶段容错步数

        # --- 统计量参数（requires_grad=False 表示不参与反向传播）---
        self.mean = nn.Parameter(torch.zeros(input_size, requires_grad=False), requires_grad=False)
        self.var = nn.Parameter(torch.ones(input_size, requires_grad=False), requires_grad=False)
        self.n_sample = nn.Parameter(torch.zeros(1, requires_grad=False, dtype=torch.long), requires_grad=False)

        # One-hot 过滤掩码: True 表示该维度是 one-hot，需要跳过
        if self.exclude_one_hot:
            self.one_hot_filter = nn.Parameter(
                torch.ones(input_size, requires_grad=False, dtype=torch.bool), requires_grad=False
            )

    def forward(self, x, get_mu_var=False):
        """
        前向传播 - 执行归一化并更新统计量

        流程:
        1. 校验输入维度
        2. （训练模式）使用 Welford 在线算法更新均值和方差
        3. （可选）自动检测并标记 one-hot 维度
        4. 执行 Z-score 归一化并裁剪到 [-10, 10]

        Args:
            x (Tensor): 输入张量，任意形状，但最后一维必须是 input_size
            get_mu_var (bool): 若为 True，返回当前的均值和方差而非归一化结果

        Returns:
            Tensor: 归一化后的张量，形状与 x 相同
                   或 (mean, var) 元组（当 get_mu_var=True 时）
        """
        # 校验输入维度匹配
        assert self.input_size == x.shape[-1], ('维度不匹配', self.input_size, 'x.shape[-1]', x.shape[-1])

        # 将输入展平为二维 (total_samples, input_size)，方便批量统计
        _2dx = x.detach().reshape(-1, self.input_size)

        # 可选: 排除包含任何 NaN 的样本行
        if self.exclude_nan:
            _2dx = _2dx[~torch.isnan(_2dx).any(axis=-1)]

        this_batch_size = _2dx.shape[0]

        # 空批次的防御处理: 使用当前统计量直接归一化
        if this_batch_size <= 0:
            print('Warning! An empty batch just being normalized')
            x = torch.clip_((x - self.mean) / torch.sqrt_(self.var + 1e-8), -10, 10)
            return x

        # ====== 训练模式: 更新运行统计量 ======
        if self.training:
            with torch.no_grad():  # 统计更新不需要梯度
                # 计算当前批次的均值和方差（有偏估计，即除以 N 而非 N-1）
                this_batch_mean = torch.mean(_2dx, dim=0)   # 当前批次均值
                this_batch_var = torch.var(_2dx, dim=0, unbiased=False)  # 当前批次方差

                # 检测 NaN（数据异常时的安全检查）
                if torch.isnan(this_batch_var).any():
                    assert False, ('检测到 NaN 值！可以开启 exclude_nan 选项来避免')
                assert _2dx.dim() == 2  # 确保数据已正确展平为 2D

                # === Welford 在线更新算法 ===
                # 参考: https://en.wikipedia.org/wiki/Algorithms_for_calculating_variance#Welford's_online_algorithm
                delta = this_batch_mean - self.mean           # 新旧均值的差值
                tot_count = self.n_sample + this_batch_size   # 累计总样本数

                # 更新均值（加权平均）
                new_mean = self.mean + delta * this_batch_size / tot_count

                # 更新方差（使用并行合并公式）
                m_a = self.var * (self.n_sample)              # 历史方差贡献
                m_b = this_batch_var * (this_batch_size)      # 当前批次方差贡献
                M2 = (
                    m_a + m_b +
                    torch.square_(delta) *
                    self.n_sample * this_batch_size /
                    (self.n_sample + this_batch_size)         # 均值偏移带来的修正项
                )
                new_var = M2 / (self.n_sample + this_batch_size)

                # === One-hot 特征检测与排除 ===
                # 检测逻辑: 如果某列的所有值都只在 {-1, 0, 1} 中，则认为是 one-hot 编码
                if self.exclude_one_hot:
                    # one_hot_filter 初始全为 True，一旦发现某列不是 one-hot 就设为 False
                    self.one_hot_filter.data &= ~(((_2dx != 0) & (_2dx != 1) & (_2dx != -1)).any(dim=0))

                # === 应用更新的统计量 ===
                # 对于 one-hot 维度，保留原始值不变；其他维度使用新计算的值
                self.mean.data = torch.where(self.one_hot_filter, self.mean, new_mean) if self.exclude_one_hot else new_mean

                # 方差裁剪: 防止过小（数值不稳定）或过大（归一化后信号太弱）
                new_var_clip = torch.clamp(new_var, min=0.01, max=1000)
                self.var.data = torch.where(self.one_hot_filter, self.var, new_var_clip) if self.exclude_one_hot else new_var_clip

                # 更新累计样本数
                self.n_sample.data = tot_count

        # ====== 可选: 返回统计量 ======
        if get_mu_var:
            return self.mean, self.var

        # ====== 执行归一化 ======
        # 公式: y = clip((x - mean) / sqrt(var + eps), -10, 10)
        x = torch.clip_((x - self.mean) / torch.sqrt_(self.var + 1e-8), -10, 10)
        return x


class DynamicNormFix(nn.Module):
    """
    进阶版动态归一化 (Dynamic Normalization with Variance Fixing)

    在 DynamicNorm 的基础上增加了一个关键改进:
    **方差异常修正 (Variance Fixing)** - 解决非正态分布数据的归一化问题

    问题背景:
    当输入数据不符合正态分布时（如多模态、重尾分布），标准差的估计会不准确，
    导致归一化后的值超出合理范围。例如 MOBA 游戏中的某些观测特征可能是离散的或
    有明显的离群值。

    解决方案:
    引入 var_fix（修正方差）概念，基于历史最大最小值来估算一个"安全的"方差下界。
    这确保了即使真实数据分布偏离正态假设，归一化结果也不会过于极端。

    核心参数:
    - T1 (5): 正态分布假设下的标准差倍率（理想情况下归一化后应在 ±T1 内）
    - T2 (10): 允许的最大绝对值（硬限制）
    - TD ((T2²-T1²)/T2²): 泄漏因子，控制修正方差的保守程度

    Args:
        input_size (int): 输入特征维度
        only_for_last_dim (bool): 是否只对最后一维归一化
        exclude_one_hot (bool): 是否排除 one-hot 特征
        exclude_nan (bool): 是否排除 NaN 样本

    Additional Attributes:
        var_fix (Parameter): 修正后的方差（考虑了分布非正态性的影响）
        min (Parameter): 历史观测的最小值（指数移动平均）
        max (Parameter): 历史观测的最大值（指数移动平均）
    """
    # ! 警告! 此模块会影响多 GPU 设置！
    def __init__(self, input_size, only_for_last_dim, exclude_one_hot=True, exclude_nan=False):
        super().__init__()
        assert only_for_last_dim
        self.exclude_one_hot = exclude_one_hot
        self.input_size = input_size
        self.exclude_nan = exclude_nan
        self.patience = 1000              # 初始化容错步数
        self.var_fix_wait = 1000          # 等待足够样本后再开始方差修正

        # --- 基础统计量（同 DynamicNorm）---
        self.mean = nn.Parameter(torch.zeros(input_size, requires_grad=False), requires_grad=False)
        self.var = nn.Parameter(torch.ones(input_size, requires_grad=False), requires_grad=False)

        # --- 修正方差相关参数 ---
        self.var_fix = nn.Parameter(torch.ones(input_size, requires_grad=False), requires_grad=False)  # 修正后的方差
        self.min = nn.Parameter(torch.ones(input_size, requires_grad=False)+float('inf'), requires_grad=False)  # 历史最小值
        self.max = nn.Parameter(torch.ones(input_size, requires_grad=False)-float('inf'), requires_grad=False)  # 历史最大值
        self.n_sample = nn.Parameter(torch.zeros(1, requires_grad=False, dtype=torch.long), requires_grad=False)

        # One-hot 过滤
        if self.exclude_one_hot:
            self.one_hot_filter = nn.Parameter(
                torch.ones(input_size, requires_grad=False, dtype=torch.bool), requires_grad=False
            )

        # --- 方差修正的超参数 ---
        # T1: 理想情况下，正态分布数据归一化后 99.7% 应落在 ±T1 (=±5σ) 内
        # T2: 允许的最大绝对值上限
        # TD: 泄漏因子 = 1 - (T1/T2)²，决定修正方差的保守程度
        self.T1 = 5
        self.T2 = 10
        self.TD = (self.T2**2 - self.T1**2) / self.T2**2  # = 0.75

        self.first_run = True   # 标记是否还在初始化阶段
        self.debug = False      # 调试开关

    # 兼容 numpy 输入的装饰器版本
    @Args2tensor_Return2numpy
    def np_forward(self, x, freeze=False, get_mu_var=False):
        """兼容 numpy 数组调用的接口"""
        return self.forward(x, freeze, get_mu_var)

    def forward(self, x, freeze=False, get_mu_var=False):
        """
        前向传播 - 带方差修正的归一化

        Args:
            x (Tensor/numpy): 输入张量或数组
            freeze (bool): 是否冻结统计量更新（eval 模式下通常设为 True）
            get_mu_var (bool): 是否返回当前统计量

        Returns:
            Tensor: 归一化结果，或 (mean, var_fix) 元组

        归一化公式（使用修正方差）:
            y = (x - mean) / sqrt(var_fix + ε)
        """
        # 维度校验
        assert self.input_size == x.shape[-1], ('维度不匹配', self.input_size, 'x.shape[-1]', x.shape[-1])

        # 展平输入
        _2dx = x.detach().reshape(-1, self.input_size)
        if self.exclude_nan:
            _2dx = _2dx[~torch.isnan(_2dx).any(axis=-1)]
        _2dx_view = my_view(_2dx, [-1, 0])  # 用于逐特征取最值
        this_batch_size = _2dx.shape[0]

        # 空批次处理
        if this_batch_size <= 0:
            print('Warning! An empty batch just being normalized')
            x = torch.clip_((x - self.mean) / torch.sqrt_(self.var_fix + 1e-8), -10, 10)
            return x

        # ====== 训练模式: 更新统计量 ======
        if self.training and (not freeze):
            with torch.no_grad():
                # --- 基础统计量更新（Welford 算法）---
                this_batch_mean = torch.mean(_2dx, dim=0)
                this_batch_var = torch.var(_2dx, dim=0, unbiased=False)

                if torch.isnan(this_batch_var).any():
                    assert False, ('检测到 NaN 值！可以开启 exclude_nan 选项来避免')
                assert _2dx.dim() == 2

                delta = this_batch_mean - self.mean
                tot_count = self.n_sample + this_batch_size

                # 更新均值
                new_mean = self.mean + delta * this_batch_size / tot_count

                # 更新原始方差（未修正的）
                m_a = self.var * (self.n_sample)
                m_b = this_batch_var * (this_batch_size)
                M2 = m_a + m_b + torch.square_(delta) * self.n_sample * this_batch_size / (self.n_sample + this_batch_size)
                new_var = M2 / (self.n_sample + this_batch_size)

                # One-hot 检测与排除
                if self.exclude_one_hot:
                    self.one_hot_filter.data &= ~(((_2dx != 0) & (_2dx != 1) & (_2dx != -1)).any(dim=0))

                # 应用均值和方差更新
                self.mean.data = torch.where(self.one_hot_filter, self.mean, new_mean) if self.exclude_one_hot else new_mean
                self.var.data = torch.where(self.one_hot_filter, self.var, new_var) if self.exclude_one_hot else new_var

                # ========== 方差修正核心逻辑 ==========
                # 获取当前批次的各特征最大/最小值
                max_tmp, _ = _2dx_view.max(0)  # 各维度的最大值
                min_tmp, _ = _2dx_view.min(0)  # 各维度的最小值

                # 初始化阶段: 取全局最大最小值
                if self.patience > 0:
                    self.patience -= 1
                    self.first_run = False
                    self.max.data = torch.maximum(max_tmp, self.max)   # 历史最大值
                    self.min.data = torch.minimum(min_tmp, self.min)   # 历史最小值
                else:
                    # 稳定运行阶段: 指数移动平均更新最大最小值
                    # 权重 = this_batch_size / tot_count（新数据占比）
                    self.max.data = self.max + (torch.maximum(max_tmp, self.max) - self.max) * this_batch_size / tot_count
                    self.min.data = self.min + (torch.minimum(min_tmp, self.min) - self.min) * this_batch_size / tot_count

                # --- 计算修正方差 var_fix ---
                # dm: 数据范围（取 max-mean 和 mean-min 中较大者）
                dm = torch.maximum((self.max - self.mean), (self.mean - self.min))

                # 基于范围估算的方差下界:
                # 假设数据在 [-dm, dm] 范围内均匀分布，要使归一化后 |x| < T2，
                # 则需要的最小方差为 (dm/T2)²
                std_threshold_2 = dm / self.T2
                var2 = std_threshold_2**2  # 最小允许方差

                # 泄漏融合: var_fix = max(原始方差, 泄漏项)
                # 泄漏项 = TD * var + var2，保证 var_fix 不会太小
                leak = self.TD * self.var + var2
                new_var_fix = torch.maximum(self.var, leak)

                # 应用修正方差（one-hot 维度保持不变）
                self.var_fix.data = torch.where(
                    self.one_hot_filter, self.var_fix, new_var_fix
                ) if self.exclude_one_hot else new_var_fix

                # 更新样本计数
                self.n_sample.data = tot_count

        # ====== 返回统计量或执行归一化 ======
        if get_mu_var:
            return self.mean, self.var_fix

        # 使用修正方差进行归一化（不做 clip 裁剪，与基础版不同）
        return (x - self.mean) / torch.sqrt_(self.var_fix + 1e-8)


'''
=============================================================================
测试脚本（已注释掉，供开发调试使用）

用法:
1. 创建 DynamicNormFix 实例
2. 模拟三峰分布数据（左/中/右三个聚类）
3. 观察归一化效果是否合理

测试场景:
- 左侧小集群: std=0.01, offset=-0.01, 5 个样本
- 中央大集群: std=0.01, offset=0, 500 个样本
- 右侧小集群: std=0.01, offset=1, 5 个样本
=============================================================================
'''
