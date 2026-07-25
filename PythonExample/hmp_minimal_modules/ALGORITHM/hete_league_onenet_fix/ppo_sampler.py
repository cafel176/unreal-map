"""
PPO 轨迹池采样器（TrajPoolSampler）
======================================
核心作用：将多条已完成的轨迹数据合并成大 batch，提供 Mini-batch 迭代器供 PPO 训练使用。

数据流：
  1. 输入：多条完整 trajectory（来自 BatchTrajManager 收集的池子）
  2. 组装：按字段拼接（concat）所有轨迹数据 → 存入 self.container 字典
  3. 正则化：计算 advantage = return - value，并做整 batch 归一化
  4. 采样：提供 reset_and_get_iter()，返回 Mini-batch 迭代器

与 ppo_ma/ppo_sampler.py 的关系：
  本文件是 hete_league 的独立副本，底层逻辑相同，但字段名和处理方式针对
  异构智能体场景（hete_type、hete_pick、gp_sel_summary 等字段）做了定制。

OOM 保护机制：
  prevent_batchsize_oom 模式会动态调小 batch 大小以适配 GPU 显存限制。
"""
import torch, math, traceback
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from random import randint, sample
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from UTIL.colorful import *
from UTIL.tensor_ops import _2tensor, __hash__, repeat_at
from config import GlobalConfig as cfg
from UTIL.gpu_share import GpuShareUnit

class TrajPoolSampler():
    """
    PPO 训练采样器：
    将 traj_pool（多条已完成 trajectory）中的各字段拼接为统一大 Batch，
    计算并标准化 advantage，然后按 Mini-batch 拆分供 PPO epoch 迭代训练。

    Args:
        n_div: mini-batch 划分份数
        traj_pool: 多条 completed trajectory 的列表
        flag: 必须为 'train'
        prevent_batchsize_oom: 是否启用 OOM 保护（自适应减小 batch size）
        mcv: 可视化日志记录器

    工作流:
        1. __init__: 将所有 trajectory 按 field 拼接 → 计算 advantage → 标准化
        2. reset_and_get_iter: 创建 BatchSampler，每次 yield 一个 mini-batch
    """
    def __init__(self, n_div, traj_pool, flag, prevent_batchsize_oom=False, mcv=None):
        # n_pieces_batch_division: 将完整大 batch 分为多少份 mini-batch
        # (这里 hete_league 固定为 1，即整 batch 梯度下降)
        self.n_pieces_batch_division = n_div

        # OOM 保护标志：若为 True，检测到 OOM 后自动缩小 batch size 重试
        self.prevent_batchsize_oom = prevent_batchsize_oom    
        self.mcv = mcv
        if self.prevent_batchsize_oom:
            assert self.n_pieces_batch_division==1, ('OOM 保护模式要求 n_div=1')

        self.num_batch = None
        self.container = {}          # 存储拼接后的大 batch 数据
        self.warned = False
        assert flag=='train'

        # ★ 轨迹中需要提取的字段列表（要求在所有 trajectory 中均存在）
        #   hete_type: 智能体异构类型编码
        #   gp_sel_summary: 各智能体选择的"策略原型"（game piece）索引
        #   avail_act: 可用动作掩码
        #   obs: 观测
        #   action: 执行的动作
        #   actionLogProb: 动作的对数概率
        #   return: GAE 计算的 return
        #   reward: 奖励
        #   hete_pick: 异构网络选择索引
        #   value: Critic 估计的状态价值
        req_dict =        ['hete_type', 'gp_sel_summary', 'avail_act', 'obs', 'action', 'actionLogProb', 'return', 'reward', 'hete_pick', 'value']
        req_dict_rename = ['hete_type', 'gp_sel_summary', 'avail_act', 'obs', 'action', 'actionLogProb', 'return', 'reward', 'hete_pick', 'state_value']
        return_rename = "return"
        value_rename =  "state_value"
        advantage_rename = "advantage"

        # 处理重命名字段：当字段名包含 '>'（表示子键，如 obs>sub_key）
        # 说明实际存储的是二级字典，需将它们也纳入提取列表
        for key_index, key in enumerate(req_dict):
            key_name =  req_dict[key_index]
            key_rename = req_dict_rename[key_index]
            if not hasattr(traj_pool[0], key_name):
                real_key_list = [real_key for real_key in traj_pool[0].__dict__ if (key_name+'>' in real_key)]
                assert len(real_key_list) > 0, ('检查变量是否提供!', key,key_index)
                for real_key in real_key_list:
                    mainkey, subkey = real_key.split('>')
                    req_dict.append(real_key)
                    req_dict_rename.append(key_rename+'>'+subkey)
        self.big_batch_size = -1  # 将被设为第一字段的拼接后长度，后续字段需一致
        
        # ---- Step 1: 将所有 trajectory 按字段拼接（axis=0 方向） ----
        # 对每个字段，将各轨迹的数据在时间步维度上串联，形成大 batch
        for key_index, key in enumerate(req_dict):
            key_name =  req_dict[key_index]
            key_rename = req_dict_rename[key_index]
            if not hasattr(traj_pool[0], key_name): continue
            # np.concatenate: (traj1_frame + traj2_frame + ..., n_agent, feat_dim)
            set_item = np.concatenate([getattr(traj, key_name) for traj in traj_pool], axis=0)
            # 验证长度一致性（所有字段的第一个维度长度必须相同）
            if not (self.big_batch_size==set_item.shape[0] or (self.big_batch_size<0)):
                print('error')
            assert self.big_batch_size==set_item.shape[0] or (self.big_batch_size<0), (key,key_index)
            self.big_batch_size = set_item.shape[0]
            self.container[key_rename] = set_item    # 存入 container

        # ---- Step 2: 计算 advantage 并做 batch 内标准化 ----
        # advantage = return - value（TD 残差的另一种形式）
        # 标准化：减均值除以标准差，稳定训练
        self.container[advantage_rename] = self.container[return_rename] - self.container[value_rename]
        self.container[advantage_rename] = ( self.container[advantage_rename] - self.container[advantage_rename].mean() ) / (self.container[advantage_rename].std() + 1e-5)

        # ---- Step 3: 计算每个 mini-batch 的大小 ----
        self.mini_batch_size = math.ceil(self.big_batch_size / self.n_pieces_batch_division)  

    def __len__(self):
        """返回 mini-batch 的份数"""
        return self.n_pieces_batch_division

    def determine_max_n_sample(self):
        """
        OOM 保护：自适应确定最大采样数。
        
        维护一个历史采样数列表 MaxSampleNum（类级别），
        每次遇到 OOM 将最近一次标记为 -1，回溯到上一次安全值。
        
        Returns:
            max_n_sample: 本次可以安全采样的最大样本数
        """
        assert self.prevent_batchsize_oom
        if not hasattr(TrajPoolSampler,'MaxSampleNum'):
            # 首次初始化：从当前 batch size 开始，分 50 档递增
            TrajPoolSampler.MaxSampleNum =  [int(self.big_batch_size*(i+1)/50) for i in range(50)]
            max_n_sample = self.big_batch_size
        elif TrajPoolSampler.MaxSampleNum[-1] > 0:  
            # 从未 OOM：随 batch size 增长动态扩展
            if self.big_batch_size > TrajPoolSampler.MaxSampleNum[-1]: 
                TrajPoolSampler.MaxSampleNum.append(self.big_batch_size)
            max_n_sample = self.big_batch_size
        else:
            # 发生过 OOM：取上一次安全值
            assert TrajPoolSampler.MaxSampleNum[-2] > 0
            max_n_sample = TrajPoolSampler.MaxSampleNum[-2]
        return max_n_sample

    def reset_and_get_iter(self):
        """
        创建并返回 Mini-batch 迭代器。
        
        正常模式：SubsetRandomSampler（随机索引）+ BatchSampler（分组）
        OOM 保护模式：截取前 max_n_sample 个样本，避免 GPU 显存溢出

        Yields:
            selected: dict，包含当前 mini-batch 的所有字段（Tensor）
                对于包含 '>' 的字段名，自动重组为二级字典 {mainkey: {subkey: data}}
        """
        if not self.prevent_batchsize_oom:
            # ---- 正常模式：随机采样 ----
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(self.big_batch_size)), 
                self.mini_batch_size, 
                drop_last=False
            )
        else:
            # ---- OOM 保护模式：限制采样数 ----
            max_n_sample = self.determine_max_n_sample()
            n_sample = min(self.big_batch_size, max_n_sample)
            if not hasattr(self,'reminded'):
                self.reminded = True
                drop_percent = (self.big_batch_size-n_sample)/self.big_batch_size*100
                if self.mcv is not None:
                    self.mcv.rec(drop_percent, 'drop percent')
                if drop_percent > 20: 
                    print_ = print亮红
                    print_('丢弃 %.1f%% 样本..'%(drop_percent))
                    assert False, "GPU 显存溢出!"
                else:
                    print_ = print
                    print_('丢弃 %.1f%% 样本..'%(drop_percent))
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(n_sample)), 
                n_sample, 
                drop_last=False
            )

        # ---- 迭代产生 mini-batch ----
        for indices in self.sampler:
            selected = {}
            for key in self.container:
                selected[key] = self.container[key][indices]
            # 处理二级字典：将 'field>sub' 还原为 {field: {sub: data}}
            for key in [key for key in selected if '>' in key]:
                mainkey, subkey = key.split('>')
                if not mainkey in selected: selected[mainkey] = {}
                selected[mainkey][subkey] = selected[key]
                del selected[key]
            yield selected
