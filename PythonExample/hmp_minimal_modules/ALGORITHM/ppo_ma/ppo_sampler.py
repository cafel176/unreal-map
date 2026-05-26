"""
    ppo_sampler.py — PPO 轨迹池采样器
    
    ══════════════════════════════════════════════════════════════════════
    核心职责
    ══════════════════════════════════════════════════════════════════════
    
    TrajPoolSampler 负责:
        1. 将 N 条完整轨迹（trajectory）的数据合并成一个大 batch
        2. 计算 advantage（优势函数）并标准化
        3. 将大 batch 划分为多个 mini-batch 供 PPO 多 epoch 训练
        4. （可选）动态缩减 batch size 防止 GPU OOM
    
    ══════════════════════════════════════════════════════════════════════
    数据流
    ══════════════════════════════════════════════════════════════════════
    
    输入: traj_pool (List[trajectory])
        ┌──────────┐ ┌──────────┐     ┌──────────┐
        │ traj_0   │ │ traj_1   │ ... │ traj_M   │
        │ obs:T×D  │ │ obs:T×D  │     │ obs:T'×D │
        │ act:T×1  │ │ act:T×1  │     │ act:T'×1 │
        │ val:T×1  │ │ val:T×1  │     │ val:T'×1 │
        │ rwd:T×1  │ │ rwd:T×1  │     │ rwd:T'×1 │
        │ ret:T×1  │ │ ret:T×1  │     │ ret:T'×1 │
        │ logp:T×1 │ │ logp:T×1 │     │ logp:T'×1│
        │ avai:T×A │ │ avai:T×A │     │ avai:T'×A│
        └─────┬────┘ └─────┬────┘     └─────┬────┘
              │            │                │
              └────────────┼────────────────┘
                           ▼
              np.concatenate(axis=0)
                           │
                           ▼
              ┌─────────────────────────────┐
              │       container (dict)        │
              │  'obs':      (N_total, D)    │  ← 所有轨迹沿时间维拼接
              │  'action':   (N_total, 1)    │
              │  'value':    (N_total, 1)    │  ← state_value (Critic输出)
              │  'reward':   (N_total, 1)    │
              │  'return':   (N_total, 1)    │  ← GAE return (在trajectory.py中算好)
              │  'actionLogProb':(N_total,1) │
              │  'avail_act':(N_total, A)    │
              │  'advantage':(N_total, 1)    │  ← ★ 此处计算并标准化
              └─────────────┬───────────────┘
                            │
                            ▼
              BatchSampler (随机打乱 → 分割 mini-batch)
                            │
                    ┌───────┴───────┐
                    ▼               ▼
             mini-batch_0     mini-batch_1 ...
             
    ══════════════════════════════════════════════════════════════════════
    Advantage 标准化
    ══════════════════════════════════════════════════════════════════════
    
    advantage = return - value   (原始优势 = GAE return - Critic 估计值)
    
    然后标准化:
        adv_normalized = (adv - mean(adv)) / (std(adv) + 1e-5)
        
    为什么需要标准化?
        - PPO 的 policy loss = -ratio * advantage
        - 如果 advantage 的尺度不稳定，梯度也会不稳定
        - 标准化后 advantage ≈ N(0,1)，使训练更稳定
        - 这是 PPO 实践中的标准操作（几乎所有实现都有）
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class TrajPoolSampler
        __init__()                  合并轨迹 + 计算 advantage + 标准化
        __len__()                   返回 batch 分割数
        determine_max_n_sample()    动态确定最大样本数（防OOM）
        reset_and_get_iter()        创建迭代器，yield mini-batch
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
    轨迹池采样器 — 将多条轨迹合并、计算 advantage、分割为 mini-batch
    
    属性:
        n_pieces_batch_division  → 将大 batch 分成的份数（默认=1，即不分）
        prevent_batchsize_oom   → 是否启用防 OOM 动态缩减
        big_batch_size           → 合并后的总样本数 (所有轨迹的长度之和)
        container                 → 字典: {键名: 拼接后的数据数组}
        mini_batch_size          → 每个 mini-batch 的样本数 ≈ big_batch_size / n_div
    """

    def __init__(self, n_div, traj_pool, flag, prevent_batchsize_oom=False, mcv=None):
        """
        参数:
            n_div                    → batch 分割份数
            traj_pool                → List[trajectory]，每条 trajectory 是一个完整的 episode 数据对象
            flag                     → 标记字符串，目前固定为 'train'
            prevent_batchsize_oom    → 是否启用 OOM 保护
            mcv                      → 日志桥接器
        """
        self.n_pieces_batch_division = n_div
        self.prevent_batchsize_oom = prevent_batchsize_oom    
        self.mcv = mcv
        
        if self.prevent_batchsize_oom:
            assert self.n_pieces_batch_division==1, ('?')  # OOM保护模式下不允许分批

        self.num_batch = None
        self.container = {}       # 存储所有合并后的数据
        self.warned = False
        
        assert flag=='train'
        
        # ---- 定义需要的字段名及其重命名映射 ----
        req_dict = ['avail_act', 'obs', 'action', 'actionLogProb', 'return', 'reward', 'value']
        req_dict_rename = ['avail_act', 'obs', 'action', 'actionLogProb', 'return', 'reward', 'state_value']
        # 注意 'value' → 'state_value' 重命名：避免与 Python 内置冲突
        return_rename = "return"
        value_rename = "state_value"
        advantage_rename = "advantage"

        # ---- 处理嵌套字典键（如 'obs>agent0', 'obs>agent1' 等 Entity-Oriented 格式）----
        for key_index, key in enumerate(req_dict):
            key_name = req_dict[key_index]
            key_rename = req_dict_rename[key_index]
            
            if not hasattr(traj_pool[0], key_name):
                # 如果简单键不存在，尝试查找嵌套格式（key>subkey）
                real_key_list = [real_key for real_key in traj_pool[0].__dict__ if (key_name+'>' in real_key)]
                assert len(real_key_list) > 0, ('check variable provided!', key, key_index)
                for real_key in real_key_list:
                    mainkey, subkey = real_key.split('>')
                    req_dict.append(real_key)
                    req_dict_rename.append(key_rename+'>'+subkey)

        self.big_batch_size = -1  # 将在下面被设置为实际值

        # ====== 核心步骤: 将所有轨迹的数据沿时间维度拼接 ======
        for key_index, key in enumerate(req_dict):
            key_name = req_dict[key_index]
            key_rename = req_dict_rename[key_index]
            
            if not hasattr(traj_pool[0], key_name): continue
            
            # 沿 axis=0 拼接: [traj0_data; traj1_data; ...; trajM_data]
            set_item = np.concatenate([getattr(traj, key_name) for traj in traj_pool], axis=0)
            
            if not (self.big_batch_size==set_item.shape[0] or (self.big_batch_size<0)):
                print('error')
            assert self.big_batch_size==set_item.shape[0] or (self.big_batch_size<0), (key,key_index)
            self.big_batch_size = set_item.shape[0]
            self.container[key_rename] = set_item

        # ====== 计算 Advantage 并标准化 ======
        # advantage = return - value (GAE return 已在 trajectory.py 中计算完毕)
        self.container[advantage_rename] \
            = self.container[return_rename] - self.container[value_rename]
        # 标准化为零均值单位方差
        self.container[advantage_rename] = (
            self.container[advantage_rename] - self.container[advantage_rename].mean()
        ) / (self.container[advantage_rename].std() + 1e-5)

        # 计算 mini-batch 大小
        self.mini_batch_size = math.ceil(self.big_batch_size / self.n_pieces_batch_division)

    def __len__(self):
        """返回 batch 分割数量"""
        return self.n_pieces_batch_division

    def determine_max_n_sample(self):
        """
        动态确定最大允许样本数（防止 GPU OOM）。
        
        工作原理:
          维护一个静态变量 MaxSampleNum 数组，记录历史最大安全样本数：
          
          首次调用: 初始化为 [big*1/50, big*2/50, ..., big*50/50]
          
          如果从未 OOM: 返回完整 batch size
          
          如果发生 OOM: 回退到上一个记录的安全值
                       （通过将 MaxSampleNum[-1] 设为负数来标记 OOM）
        
        这个方法实现了自适应的"二分搜索"式 batch size 缩减。
        """
        assert self.prevent_batchsize_oom
        if not hasattr(TrajPoolSampler,'MaxSampleNum'):
            # 初始化: 创建一个从 small → big 的候选列表
            TrajPoolSampler.MaxSampleNum = [
                int(self.big_batch_size*(i+1)/50) for i in range(50)
            ]
            max_n_sample = self.big_batch_size
        elif TrajPoolSampler.MaxSampleNum[-1] > 0:  
            # 从未 OOM 过，如果 batch 变大了就追加新记录
            if self.big_batch_size > TrajPoolSampler.MaxSampleNum[-1]: 
                TrajPoolSampler.MaxSampleNum.append(self.big_batch_size)
            max_n_sample = self.big_batch_size
        else:
            # 已经发生过 OOM，回退到上一次的安全值
            assert TrajPoolSampler.MaxSampleNum[-2] > 0
            max_n_sample = TrajPoolSampler.MaxSampleNum[-2]
        return max_n_sample

    def reset_and_get_iter(self):
        """
        创建并返回一个生成器（iterator），每次 yield 一个 mini-batch。
        
        使用 PyTorch 的 BatchSampler + SubsetRandomSampler 实现:
          1. SubsetRandomSampler: 随机打乱索引顺序（每个 epoch 打乱一次）
          2. BatchSampler: 按固定大小切分为 mini-batch
          
        返回:
            generator，每次 yield 一个 dict: {键名: 该 mini-batch 的子数组}
            
        特殊处理:
          - 包含 '>' 的键名会被拆解为嵌套字典结构（还原 Entity-Oriented 格式）
          - OOM 保护模式下可能只使用部分样本
        """
        if not self.prevent_batchsize_oom:
            # 正常模式: 使用全部样本
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(self.big_batch_size)), 
                self.mini_batch_size, 
                drop_last=False
            )
        else:
            # OOM 保护模式: 可能缩减样本数量
            max_n_sample = self.determine_max_n_sample()
            n_sample = min(self.big_batch_size, max_n_sample)
            
            if not hasattr(self,'reminded'):
                self.reminded = True
                drop_percent = (self.big_batch_size-n_sample)/self.big_batch_size*100
                if self.mcv is not None:
                    self.mcv.rec(drop_percent, 'drop percent')
                if drop_percent > 20: 
                    print_ = print亮红
                    print_('droping %.1f percent samples..'%(drop_percent))
                    assert False, "GPU OOM!"
                else:
                    print_ = print
                    print_('droping %.1f percent samples..'%(drop_percent))
                    
            self.sampler = BatchSampler(
                SubsetRandomSampler(range(n_sample)), 
                n_sample, 
                drop_last=False
            )

        # ====== 迭代器主体: 逐个 yield mini-batch ======
        for indices in self.sampler:
            selected = {}
            # 用打乱的索引从 container 中提取子集
            for key in self.container:
                selected[key] = self.container[key][indices]
                
            # 还原嵌套字典格式: 'obs>agent0': data → {'obs': {'agent0': data}}
            for key in [key for key in selected if '>' in key]:
                mainkey, subkey = key.split('>')
                if not mainkey in selected: selected[mainkey] = {}
                selected[mainkey][subkey] = selected[key]
                del selected[key]
            yield selected
