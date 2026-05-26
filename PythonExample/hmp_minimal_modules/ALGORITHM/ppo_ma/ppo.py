"""
    ppo.py — PPO 训练核心引擎（Loss 计算 + 优化器更新）
    
    ══════════════════════════════════════════════════════════════════════
    核心职责
    ══════════════════════════════════════════════════════════════════════
    
    PPO 类是整个训练循环的"发动机"，负责:
        1. 接收完整的轨迹池数据
        2. 构建计算图（前向传播 → loss 计算）
        3. 反向传播 + 梯度裁剪 + 优化器更新
        4. 多 epoch 重复使用同一批数据
        5. 日志记录与监控
    
    ══════════════════════════════════════════════════════════════════════
    PPO Loss 的数学公式（本实现版本: Dual-Clip PPO 变体）
    ══════════════════════════════════════════════════════════════════════
    
    标准 PPO Clip (Schill et al., 2017):
    
        ratio = exp( log_π_new(a|s) - log_π_old(a|s) )
        
        L_CLIP = min( ratio × A, 
                      clip(ratio, 1-ε, 1+ε) × A )
        
        其中 ε = clip_param (本配置中 = 0.2)
    
    本实现的 Dual-Clip 变体 (第159-161行):
    
        当 A > 0 (好动作，想增加概率):
            E_clip = clamp( E, max=log(1+ε) )     ← 上限裁剪
        当 A < 0 (坏动作，想降低概率):
            E_clip = clamp( E, min=log(1-ε), max=log(5) )  ← 双向裁剪!
                                                        ↑ 额外上限防止极端惩罚
        
        ratio = exp(E_clip)
        policy_loss = -(ratio × advantage).mean()
    
    总损失:
        L_total = L_policy - α × H(π) + β × L_value
        
        其中:
          L_policy  = Actor 策略损失（上面计算的 clip loss）
          H(π)      = 策略熵（鼓励探索）
          L_value   = Critic 价值损失 = MSE(V(s), R_target)
          α         = entropy_coef (= 0.05)
          β         = value_loss_coef (= 0.1，但代码中硬编码为 1.0)
    
    ══════════════════════════════════════════════════════════════════════
    训练循环流程图
    ══════════════════════════════════════════════════════════════════════
    
    BatchTrajManager.train_and_clear_traj_pool()
        │
        ▼
    PPO.train_on_traj(traj_pool, 'train')
        │
        ├── try: GPU 显存足够时
        │       │
        │       ▼
        │   train_on_traj_()  ★ 实际训练逻辑
        │       │
        │       ├── 创建 TrajPoolSampler (合并轨迹 + 计算 advantage)
        │       │
        │       └── for epoch in range(ppo_epoch=16):  ★ 多 epoch 更新
        │               │
        │               ├── sampler.reset_and_get_iter() → 获取 mini-batch 迭代器
        │               ├── optimizer.zero_grad()
        │               ├── sample = next(sample_iter)     # 取一个 mini-batch
        │               ├── establish_pytorch_graph()      # 前向 + loss
        │               ├── loss.backward()                # 反向传播
        │               ├── clip_grad_norm_(max_grad_norm) # 梯度裁剪
        │               └── optimizer.step()              # 参数更新
        │               
        │               └── early break 条件: valid_percent < 70%
        │                   （策略变化太大时提前终止本轮更新）
        │
        └── except OOM: 显存不足时
                ↓
            缩减 batch size 并重试
                ↓
            如果仍然失败 → 抛出异常
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class PPO
        __init__()                  初始化优化器、超参数、GPU 共享单元
        train_on_traj()             外部入口（含 OOM 保护的重试逻辑）
        train_on_traj_()            ★ 实际训练循环
        establish_pytorch_graph()   ★ 构建 PyTorch 计算图（loss 计算）
        freeze_body()               冻结共享 encoder（可选功能）
        log_trivial() / log_trivial_finalize()  日志记录
"""

import torch, math, traceback
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
from random import randint, sample
from torch.utils.data.sampler import BatchSampler, SubsetRandomSampler
from UTIL.colorful import *
from UTIL.tensor_ops import _2tensor, __hash__, __hashn__
from config import GlobalConfig as cfg
from UTIL.gpu_share import GpuShareUnit
from .ppo_sampler import TrajPoolSampler
from VISUALIZE.mcom import mcom


class PPO():
    """
    Proximal Policy Optimization (PPO) 训练器 — Dual-Clip 变体
    
    属性:
        policy_and_critic     → Actor-Critic 网络实例（Net 对象）
        clip_param             → PPO clipping 参数 ε（默认 0.2）
        ppo_epoch             → 每批数据的重复训练轮数（默认 16）
        n_pieces_batch_division→ batch 分割份数（默认 1）
        value_loss_coef       → value loss 权重（定义了但未在最终 loss 中直接使用）
        entropy_coef          → 熵正则系数（默认 0.05）
        max_grad_norm         → 梯度裁剪阈值（默认 0.5）
        lr                    → Adam 学习率（默认 1e-4）
        optimizer             → Adam 优化器实例
        gpu_share_unit        → GPU 资源共享单元（多进程训练时的互斥锁）
    """

    def __init__(self, policy_and_critic, ppo_config, mcv=None):
        """
        初始化 PPO 训练器。
        
        参数:
            policy_and_critic → Net() 实例（Actor-Critic 网络）
            ppo_config        → AlgorithmConfig 配置对象
            mcv               → 日志桥接器
        """
        self.policy_and_critic = policy_and_critic
        self.clip_param = ppo_config.clip_param           # ε = 0.2
        self.ppo_epoch = ppo_config.ppo_epoch              # 16 epochs/batch
        self.use_avail_act = ppo_config.ppo_epoch           # [sic] 复用字段
        self.n_pieces_batch_division = ppo_config.n_pieces_batch_division
        self.value_loss_coef = ppo_config.value_loss_coef
        self.entropy_coef = ppo_config.entropy_coef
        self.max_grad_norm = ppo_config.max_grad_norm
        self.add_prob_loss = ppo_config.add_prob_loss
        self.prevent_batchsize_oom = ppo_config.prevent_batchsize_oom
        self.lr = ppo_config.lr
        
        # 收集所有可训练参数
        self.all_parameter = list(policy_and_critic.named_parameters())
        self.parameter = [p for p_name, p in self.all_parameter]
        
        # 创建 Adam 优化器
        self.optimizer = optim.Adam(self.parameter, lr=self.lr)

        self.g_update_delayer = 0
        self.g_initial_value_loss = 0
        
        # 日志与计数
        self.mcv = mcv
        self.ppo_update_cnt = 0       # 总共执行了多少次 update（每次 train_on_traj +1）
        self.batch_size_reminder = True
        self.trivial_dict = {}        # 临时日志存储

        assert self.n_pieces_batch_division == 1
        # GPU 共享单元：用于多进程/分布式场景下的 GPU 资源互斥
        self.gpu_share_unit = GpuShareUnit(cfg.device, gpu_party=cfg.gpu_party)

    def train_on_traj(self, traj_pool, task):
        """
        PPO 训练的外部入口 —— 带 OOM 自动恢复机制。
        
        工作原理:
          尝试执行 train_on_trait_()，如果遇到 CUDA OOM 错误：
            1. 打印错误信息
            2. 如果启用了 prevent_batchsize_oom:
               - 将 TrajPoolSampler.MaxSampleNum 末尾标记为 -1（表示此大小会 OOM）
               - 清空 CUDA cache
               - 递归重试（下次调用时会自动缩小 batch size）
            3. 否则: 断言失败（停止训练）
            
        参数:
            traj_pool → List[trajectory]，已完成 GAE return 计算的轨迹列表
            task      → 字符串标志（目前固定为 'train'）
            
        返回:
            ppo_update_cnt → 本次训练后的累计更新次数
        """
        while True:
            try:
                with self.gpu_share_unit:
                    self.train_on_traj_(traj_pool, task) 
                break # 运行到这说明显存充足
            except RuntimeError as err:
                print(traceback.format_exc())
                if self.prevent_batchsize_oom:
                    # 标记当前 batch size 会导致 OOM
                    if TrajPoolSampler.MaxSampleNum[-1] < 0: 
                        TrajPoolSampler.MaxSampleNum.pop(-1)  # 弹出旧的负数标记
                    assert TrajPoolSampler.MaxSampleNum[-1] > 0
                    TrajPoolSampler.MaxSampleNum[-1] = -1  # 标记为 OOM
                    print亮红('Insufficient gpu memory, using previous sample size !')
                else:
                    assert False  # 未启用 OOM 保护，直接失败
            torch.cuda.empty_cache()

    def train_on_traj_(self, traj_pool, task):
        """
        ★ PPO 训练的核心循环 —— 多 epoch 更新网络权重
        
        流程:
          1. 创建采样器（合并轨迹、计算 advantage、标准化、分割 mini-batch）
          2. for epoch in range(ppo_epoch):  ← 默认16次
                a. 重置迭代器（每个 epoch 重新随机打乱顺序）
                b. 取一个 mini-batch
                c. 构建计算图 → 得到 loss
                d. loss * 0.5（学习率缩放技巧，等效于 halving lr）
                e. backward()
                f. 梯度裁剪（防止梯度爆炸）
                g. optimizer.step()
                h. 检查 early break 条件
        """
        ppo_valid_percent_list = []  # 记录每个 epoch 的"有效clip比例"
        
        # --- Step 1: 创建采样器 ---
        sampler = TrajPoolSampler(
            n_div=1, 
            traj_pool=traj_pool, 
            flag=task, 
            prevent_batchsize_oom=self.prevent_batchsize_oom, 
            mcv=self.mcv
        )

        # --- Step 2: 多 Epoch 训练循环 ---
        for e in range(self.ppo_epoch):
            sample_iter = sampler.reset_and_get_iter()
            self.optimizer.zero_grad()
            
            # 取一个 mini-batch（注意: 当前代码只取了第一个 mini-batch，
            # 因为 n_pieces_batch_division=1 时只有一个 mini-batch）
            sample = next(sample_iter)
            
            # ★ Step 3: 构建计算图并计算 loss ---
            loss_final, others = self.establish_pytorch_graph(task, sample, e)
            loss_final = loss_final*0.5  # 缩放 loss（等效于减小有效学习率）
            
            if e==0: 
                print('[PPO.py] Memory Allocated %.2f GB'%(torch.cuda.memory_allocated()/1073741824))
                
            # Step 4: 反向传播
            loss_final.backward()
            
            # 记录日志
            ppo_valid_percent_list.append(others.pop('PPO valid percent').item())
            self.log_trivial(dictionary=others); others = None
            
            # Step 5: 梯度裁剪 + 参数更新
            nn.utils.clip_grad_norm_(self.parameter, self.max_grad_norm)
            self.optimizer.step()
            
            # ---- Early Break: 策略变化过大时提前终止 ----
            if ppo_valid_percent_list[-1] < 0.70: 
                print亮黄('policy change too much, epoch terminate early'); break 
        
        pass # finish all epoch update

        # 打印所有 epoch 的 valid percent 统计
        print亮黄(np.array(ppo_valid_percent_list))
        self.log_trivial_finalize()

        self.ppo_update_cnt += 1
                
        return self.ppo_update_cnt

    def freeze_body(self):
        """冻结共享编码器（obs_encoder, attention_layer）的参数"""
        assert False, "function forbidden"
        self.freeze_body = True
        self.parameter_pv = [
            p_name for p_name, p in self.all_parameter 
            if not any(p_name.startswith(kw) for kw in ('obs_encoder', 'attention_layer'))
        ]
        self.parameter = [
            p for p_name, p in self.all_parameter 
            if not any(p_name.startswith(kw) for kw in ('obs_encoder', 'attention_layer'))
        ]
        self.optimizer = optim.Adam(self.parameter, lr=self.lr)
        print('change train object')

    def log_trivial(self, dictionary):
        """暂存单条日志指标"""
        for key in dictionary:
            if key not in self.trivial_dict: self.trivial_dict[key] = []
            item = dictionary[key].item() if hasattr(dictionary[key], 'item') else dictionary[key]
            self.trivial_dict[key].append(item)

    def log_trivial_finalize(self, print=True):
        """
        汇总并输出所有 epoch 的平均日志指标。
        
        输出格式示例:
            [ppo.py]  Value loss Abs:0.123,  PPO valid percent:0.850,  CT_net_loss:0.015,  AT_net_loss:0.008,
        
        同时通过 mcom 可视化系统发送数据用于 TensorBoard/WandB 绘制曲线。
        """
        for key in self.trivial_dict:
            self.trivial_dict[key] = np.array(self.trivial_dict[key])
        
        print_buf = ['[ppo.py] ']
        for key in self.trivial_dict:
            self.trivial_dict[key] = self.trivial_dict[key].mean()  # 所有 epoch 取平均
            print_buf.append(' %s:%.3f, '%(key, self.trivial_dict[key]))
            if self.mcv is not None:  
                self.mcv.rec(self.trivial_dict[key], key)  # 发送到可视化系统
        if print: print紫(''.join(print_buf))
        if self.mcv is not None:
            self.mcv.rec_show()  # 刷新可视化
        self.trivial_dict = {}

    def establish_pytorch_graph(self, flag, sample, n):
        """
        ★ 构建 PyTorch 计算图 —— PPO Loss 的完整计算过程
        
        这是 PPO 最核心的方法！包含:
          1. 数据提取和张量转换
          2. 前向传播（用新策略评估旧动作）
          3. Policy Loss（Dual-Clip PPO）
          4. Value Loss（MSE）
          5. Entropy Bonus
          6. 各项损失的加权组合
          
        参数:
            flag   → 任务标志 ('train')
            sample → 一个 mini-batch 的数据字典（来自 TrajPoolSampler）
            n      → 当前 epoch 编号（未在本方法中使用）
            
        返回:
            (loss_final, others)
            loss_final → 最终标量损失值（可调用 .backward()）
            others    → 包含各项子损失的字典（供日志记录）
        """
        # ====== Step 1: 从 numpy 转换为 PyTorch tensor ======
        obs = _2tensor(sample['obs'])                    # (batch, n_entity, rawob_dim)
        advantage = _2tensor(sample['advantage'])         # (batch, n_agent, 1)
        action = _2tensor(sample['action'])               # (batch, n_agent, 1)
        oldPi_actionLogProb = _2tensor(sample['actionLogProb'])  # 旧策略的 log π(a|s)
        real_value = _2tensor(sample['return'])           # GAE return 目标值
        avail_act = _2tensor(sample['avail_act']) if 'avail_act' in sample else None

        batch_agent_size = advantage.shape[0]*advantage.shape[1]

        assert flag == 'train'

        # ====== Step 2: 前向传播（evaluate mode）======
        # 用当前（新）策略网络重新评估旧动作，得到新的 log_prob 和 value
        newPi_value, newPi_actionLogProb, entropy, probs, others = \
            self.policy_and_critic.evaluate_actions(
                obs=obs, 
                eval_actions=action,      # ★ 用旧动作来评估！
                test_mode=False, 
                avail_act=avail_act)

        entropy_loss = entropy.mean()

        # ====== Step 3: 可选的概率分布均匀性惩罚 ======
        # 防止策略退化为确定性（所有概率集中在单一动作上）
        n_actions = probs.shape[-1]
        if self.add_prob_loss: 
            assert n_actions <= 15
        penalty_prob_line = (1/n_actions)*0.12  # 允许的最大均匀概率偏差
        probs_loss = (penalty_prob_line - torch.clamp(probs, min=0, max=penalty_prob_line)).mean()
        if not self.add_prob_loss:
            probs_loss = torch.zeros_like(probs_loss)

        # ====== Step 4: Dual-Clip PPO 核心 ★ ======
        # E = log_π_new(a|s) - log_π_old(a|s)  (新旧策略的概率比的对数)
        E = newPi_actionLogProb - oldPi_actionLogProb
        
        # Dual Clipping（双向裁剪）:
        #   当 advantage > 0（好动作）: 只限制上界（防止过度增加概率）
        #   当 advantage < 0（坏动作）: 限制上下界（防止过度降低 + 防止极端惩罚）
        E_clip = torch.zeros_like(E)
        E_clip = torch.where(
            advantage > 0, 
            torch.clamp(E, max=np.log(1.0+self.clip_param)),   # 上界: log(1+0.2)
            E_clip
        )
        E_clip = torch.where(
            advantage < 0, 
            torch.clamp(E, min=np.log(1.0-self.clip_param), max=np.log(5)),  # 双界 + 上限=5
            E_clip
        )
        
        # 从裁剪后的 log-ratio 还原回 ratio
        ratio = torch.exp(E_clip)
        
        # Policy Loss = -E[ratio × advantage]
        # 负号因为要最大化目标函数（等价于最小化负值）
        policy_loss = -(ratio*advantage).mean()

        # ====== Step 5: Value Loss (Critic) ======
        # MSE between predicted V(s) and target return (GAE)
        value_loss = 0.5 * F.mse_loss(real_value, newPi_value)

        # ====== Step 6: 组合总 Loss ======
        AT_net_loss = policy_loss - entropy_loss*self.entropy_coef  # Actor: clip loss - entropy bonus
        CT_net_loss = value_loss * 1.0                             # Critic: MSE loss

        loss_final = AT_net_loss + CT_net_loss

        # ====== Step 7: 计算监控指标 ======
        # PPO Valid Percent: 有多少比例的数据没有被 clip 裁剪
        # 这个值越低说明策略变化越大（越接近破坏 trust region 的边界）
        ppo_valid_percent = ((E_clip == E).int().sum()/batch_agent_size)

        # Value Loss Abs: 绝对误差（比 MSE 更直观）
        nz_mask = real_value!=0
        value_loss_abs = (real_value[nz_mask] - newPi_value[nz_mask]).abs().mean()
        
        others = {
            'Value loss Abs':      value_loss_abs,
            'PPO valid percent':   ppo_valid_percent,
            'CT_net_loss':         CT_net_loss,
            'AT_net_loss':         AT_net_loss,
        }

        return loss_final, others
