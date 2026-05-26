"""
PPO 轨迹池采样器 (PPO Trajectory Pool Sampler)

负责将多条已完成轨迹组装成一个统一的 Batch，
并提供 Mini-batch 迭代采样功能供 PPO 训练使用。

核心职责:
1. **数据聚合**: 将多个 trajectory 对象中的同名字段拼接成大 Batch
2. **Advantage 标准化**: 计算 advantage 并标准化（减均值除标准差）
3. **Mini-batch 划分**: 将大 Batch 拆分为多个 mini-batch 供 epoch 内迭代
4. **OOM 保护**: 可选的 GPU 显存不足保护机制（自适应减小 batch size）
5. **迭代器接口**: 提供 reset_and_get_iter() 方法返回 Python generator

数据流示意:
```
traj_pool (N 条轨迹)
    ↓ TrajPoolSampler.__init__()
container (合并后的字典: obs/action/reward/value/return/advantage/...)
    ↓ reset_and_get_iter()
mini-batch 1, mini-batch 2, ..., mini-batch K (yield 给 PPO optimizer)
```

典型用法:
```python
sampler = TrajPoolSampler(
    n_div=10,                    # 分成 10 个 mini-batch
    traj_pool=finished_trajs,    # 已完成的轨迹列表
    flag='train',
    req_dict=['obs', 'action', 'reward', ...],  # 需要提取的字段
    req_dict_rename=['obs', 'action', 'reward', ...],  # 重命名后的字段名
)

for mini_batch in sampler.reset_and_get_iter():
    # mini_batch 是一个字典，包含各字段的 mini-batch 数据
    policy_loss = compute_ppo_loss(mini_batch)
    loss.backward()
```
"""

import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from random import randint, sample
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler  # PyTorch 采样工具
from UTIL.colorful import *
from UTIL.tensor_ops import _2tensor, __hash__, repeat_at, _2cpu2numpy
from UTIL.tensor_ops import my_view, scatter_with_nan, sample_balance
from config import GlobalConfig as cfg
from UTIL.gpu_share import GpuShareUnit  # GPU 共享单元（用于 OOM 检测）


class TrajPoolSampler():
    """
    PPO 轨迹池采样器

    将轨迹池转换为可供 PyTorch 优化的 Mini-batch 格式。

    Args:
        n_div (int): 将大 Batch 划分为多少份 mini-batch（即 PPO 的 epoch 数）
        traj_pool (list): 已完成并 finalize 的 trajectory 对象列表
        flag (str): 模式标识，目前仅支持 'train'
        req_dict (list): 需要从轨迹中提取的字段名列表
        req_dict_rename (list): 对应的重命名列表（输出字典中的键名）
        prevent_batchsize_oom (bool): 是否启用 OOM 保护（自适应减小 batch size）
        mcv (object, optional): 监控可视化对象

    Attributes:
        container (dict): 合并后的大 Batch 数据字典，键名为 req_dict_rename 中的名字
        big_batch_size (int): 大 Batch 的总样本数（所有轨迹的总时间步之和）
        mini_batch_size (int): 每个 mini-batch 的目标样本数 = ceil(big_batch_size / n_div)
        MaxSampleNum (class variable): OOM 保护的历史最大样本数记录
    """

    def __init__(self, n_div, traj_pool, flag, req_dict, req_dict_rename,
                 prevent_batchsize_oom=False, mcv=None):
        """
        初始化采样器

        主要工作:
        1. 配置参数校验
        2. 动态发现嵌套字段（如 'obs' 可能包含 'obs>visual', 'obs>vector' 子字段）
        3. 从所有轨迹中提取并拼接指定字段
        4. 计算 advantage 并标准化
        5. 确定 mini-batch 大小
        """
        self.n_pieces_batch_division = n_div             # mini-batch 划分份数
        self.prevent_batchsize_oom = prevent_batchsize_oom  # OOM 开关
        self.mcv = mcv                                   # 监控对象

        # OOM 模式下只能分成 1 份（因为要整体缩小 batch size）
        if self.prevent_batchsize_oom:
            assert self.n_pieces_batch_division == 1, 'OOM 模式下 n_div 必须为 1'

        # --- 内部状态 ---
        self.num_batch = None       # batch 数量（由 __len__ 返回）
        self.container = {}         # 合并后的大 Batch 字典
        self.warned = False         # 是否已发出过警告
        assert flag == 'train'      # 目前仅支持训练模式

        # ================================================================
        # 字段名处理
        # ================================================================
        # req_dict: 从轨迹中读取的原始字段名
        # req_dict_rename: 输出到 container 中的重命名
        #
        # 示例:
        #   req_dict = ['obs', 'state', 'action', 'actionLogProb',
        #               'return', 'reward', 'threat', 'value']
        #   req_dict_rename = ['obs', 'state', 'action', 'actionLogProb',
        #                      'return', 'reward', 'threat', 'state_value']
        #   注意: 'value' 被重命名为 'state_value'

        # 如果环境提供了可用动作掩码，追加到请求列表
        if cfg.ScenarioConfig.AvailActProvided:
            req_dict.append('avail_act')
            req_dict_rename.append('avail_act')

        # 定义内部使用的标准化字段名
        return_rename = "return"           # Return 字段的输出名
        value_rename = "state_value"       # Value 字段的输出名
        advantage_rename = "advantage"     # Advantage 字段的输出名

        # 动态发现嵌套字段
        # 例如: req_dict 要求 'obs'，但轨迹中实际存储为 'obs>visual' 和 'obs>vector'
        # 这里会将这些子字段也加入请求列表
        for key_index, key in enumerate(req_dict):
            key_name = req_dict[key_index]
            key_rename = req_dict_rename[key_index]

            if not hasattr(traj_pool[0], key_name):
                # 字段不存在于顶层 → 搜索嵌套子字段
                real_key_list = [
                    real_key for real_key in traj_pool[0].__dict__
                    if (key_name + '>') in real_key
                ]
                assert len(real_key_list) > 0, ('请检查变量是否正确提供!', key, key_index)
                # 将发现的子字段追加到请求列表
                for real_key in real_key_list:
                    mainkey, subkey = real_key.split('>')
                    req_dict.append(real_key)
                    req_dict_rename.append(key_rename + '>' + subkey)

        self.big_batch_size = -1  # 初始化（将在下面确定）

        # ================================================================
        # 核心操作: 从所有轨迹中提取并拼接数据
        # ================================================================
        for key_index, key in enumerate(req_dict):
            key_name = req_dict[key_index]
            key_rename = req_dict_rename[key_index]

            # 跳过轨迹中不存在的字段（可能是条件字段）
            if not hasattr(traj_pool[0], key_name):
                continue

            # 沿着第 0 轴（时间维）拼接所有轨迹的同名字段
            # 例如: traj_1.obs=(100,64) + traj_2.obs=(80,64) → (180, 64)
            set_item = np.concatenate(
                [getattr(traj, key_name) for traj in traj_pool],
                axis=0
            )

            # 校验: 所有字段拼接后的第一维长度必须一致
            if not (self.big_batch_size == set_item.shape[0] or (self.big_batch_size < 0)):
                print('error: 字段长度不一致!')
            assert self.big_batch_size == set_item.shape[0] or (self.big_batch_size < 0), (
                key, key_index
            )

            self.big_batch_size = set_item.shape[0]

            # 存入 container，使用重命名后的键
            self.container[key_rename] = set_item

        # ================================================================
        # 计算 Advantage
        # ================================================================
        # 公式: advantage = return - value（TD residual 的近似）
        self.container[advantage_rename] = (
            self.container[return_rename] - self.container[value_rename]
        )

        # Advantage 标准化（稳定训练的关键技巧！）
        # 减少不同批次间的 scale 差异，使 PPO 的 clipping 更有效
        self.container[advantage_rename] = (
            (self.container[advantage_rename] - self.container[advantage_rename].mean())
            / (self.container[advantage_resize].std() + 1e-5)  # ε 防止除零
        )

        # ================================================================
        # 确定 Mini-batch 大小
        # ================================================================
        # 每个 mini-batch 的目标样本数 = 总样本数向上取整 / 划分份数
        self.mini_batch_size = math.ceil(self.big_batch_size / self.n_pieces_batch_division)

        # 标志: 是否已打印过丢弃样本警告
        self.do_once_fin = False


    def __len__(self):
        """返回 mini-batch 的数量（等于 n_div）"""
        return self.n_pieces_batch_division

    def reminder(self, n_sample):
        """
        打印样本丢弃警告（OOM 保护模式下使用）

        当因 GPU 显存不足而被迫丢弃部分样本时，打印警告信息。
        如果丢弃率超过 20%，抛出断言错误提示用户关注。

        Args:
            n_sample (int): 实际能使用的样本数（可能小于 big_batch_size）
        """
        if not self.do_once_fin:
            self.do_once_fin = True
            # 计算丢弃百分比
            drop_percent = (self.big_batch_size - n_sample) / self.big_batch_size * 100

            # 记录到监控系统
            if self.mcv is not None:
                self.mcv.rec(drop_percent, 'drop percent')

            # 根据严重程度选择输出方式和处理策略
            if drop_percent > 20:
                print_ = print亮红
                print_('droping %.1f percent samples..' % (drop_percent))
                assert False, "GPU OOM! 丢失样本过多!"  # 严重: 直接报错
            else:
                print_ = print
                print_('droping %.1f percent samples..' % (drop_percent))  # 轻微: 仅警告

    def get_sampler(self):
        """
        获取 PyTorch BatchSampler

        根据是否启用 OOM 保护返回不同的采样器:
        - 普通: 使用完整数据集，按 mini_batch_size 划分
        - OOM 保护: 自适应减小可用样本数

        Returns:
            BatchSampler: PyTorch 的批采样器
        """
        if not self.prevent_batchsize_oom:
            # 普通模式: 随机打乱索引，按 mini_batch_size 分批
            # drop_last=False: 最后一批即使不足也保留
            sampler = BatchSampler(
                SubsetRandomSampler(range(self.big_batch_size)),
                self.mini_batch_size,
                drop_last=False
            )
        else:
            # OOM 保护模式: 先确定安全的最大样本数
            max_n_sample = self.determine_max_n_sample()
            n_sample = min(self.big_batch_size, max_n_sample)
            self.reminder(n_sample)  # 打印丢弃警告

            # 使用缩减后的样本集创建采样器
            sampler = BatchSampler(
                SubsetRandomSampler(range(n_sample)),
                n_sample,               # OOM 模式下直接把所有剩余数据作为一个 batch
                drop_last=False
            )
        return sampler


    def reset_and_get_iter(self):
        """
        重置采样器并返回 Mini-batch 迭代器

        每次调用都会重新随机打乱顺序（SubsetRandomSampler 的特性），
        保证每个 epoch 的数据顺序不同。

        同时负责重组嵌套字典结构:
        - 将 'parent>child' 格式的扁平键重新组合成嵌套字典
        - 例如: {'obs>visual': arr1, 'obs>vector': arr2} → {'obs': {'visual': arr1, 'vector': arr2}}

        Yields:
            dict: 一个 mini-batch 的数据字典，键名为 req_dict_rename 中的名字
                  每个值是对应字段的子集（numpy 数组）
        """
        # 创建新的采样器（每次调用都重新随机化）
        self.sampler = self.get_sampler()

        # 遍历每个 mini-batch
        for indices in self.sampler:
            selected = {}

            # 从大 Batch 中按索引选取 mini-batch 数据
            for key in self.container:
                selected[key] = self.container[key][indices]

            # 重组嵌套字典结构
            for key in [key for key in selected if '>' in key]:
                mainkey, subkey = key.split('>')
                if not mainkey in selected:
                    selected[mainkey] = {}  # 创建父级字典
                selected[mainkey][subkey] = selected[key]
                del selected[key]  # 移除扁平键

            yield selected  # 产出这个 mini-batch


    def determine_max_n_sample(self):
        """
        确定安全的最大样本数（OOM 保护核心逻辑）

        使用二进制搜索式的自适应策略:
        1. 初始化 50 个候选阈值（线性增长）
        2. 如果从未发生 OOM: 使用完整 batch size
        3. 如果发生过 OOM: 回退到上一个成功的阈值

        这是一个类级别的状态机（MaxSampleNum 是 class variable），
        跨所有实例共享 OOM 历史。

        Returns:
            int: 安全的最大样本数
        """
        assert self.prevent_batchsize_oom  # 仅在 OOM 模式下调用

        if not hasattr(TrajPoolSampler, 'MaxSampleNum'):
            # 首次运行: 初始化 50 个候选阈值
            # 阈值序列: [big_batch*2%, 4%, 6%, ..., 100%]
            TrajPoolSampler.MaxSampleNum = [
                int(self.big_batch_size * (i + 1) / 50) for i in range(50)
            ]
            max_n_sample = self.big_batch_size  # 首次尝试使用完整大小

        elif TrajPoolSampler.MaxSampleNum[-1] > 0:
            # 末尾值 > 0: 说明从未发生 OOM（或最近一次没发生）
            if self.big_batch_size > TrajPoolSampler.MaxSampleNum[-1]:
                # 当前 batch 变大了: 追加新的候选阈值
                TrajPoolSampler.MaxSampleNum.append(self.big_batch_size)
            max_n_sample = self.big_batch_size  # 尝试完整大小
        else:
            # 末尾值 <= 0: 说明上次发生了 OOM
            # 回退到倒数第二个阈值（上一个成功的大小）
            assert TrajPoolSampler.MaxSampleNum[-2] > 0
            max_n_sample = TrajPoolSampler.MaxSampleNum[-2]

        return max_n_sample
