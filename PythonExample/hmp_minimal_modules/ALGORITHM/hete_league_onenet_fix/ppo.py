"""
PPO (Proximal Policy Optimization) 训练器主线
==============================================
核心作用：使用 PPO 算法训练策略网络（Actor）和价值网络（Critic）。

算法流程：
  1. train_on_traj: 从 BatchTrajManager 获取完整的轨迹池，调用 GPU 保护机制
  2. train_on_traj_: 核心训练函数
     a. 用 TrajPoolSampler 组装轨迹为统一 Batch
     b. 多次 PPO epoch 迭代
     c. 每次迭代：采一个 mini-batch → 建计算图 → 反向传播 → 梯度裁剪 → optimizer.step
  3. establish_pytorch_graph: 构建 PPO 损失函数
     采用 dual-clip PPO（双边裁剪）：
       advantage > 0: 限制 prob_ratio 上限（防止过度乐观更新）
       advantage < 0: 限制 prob_ratio 下限 + 上限（防止过度悲观更新）

异构自适应学习率（type_agent_diff_lr）：
  当配置指定时，不同智能体类型的子网络使用不同的学习率（通过 lr_div 缩放），
  策略网络各 head 与中央 Critic 网络使用独立的学习率调度。

与 ppo_ma/ppo.py 的关系：
  本文件是 hete_league 的独立副本，核心 loss 计算逻辑相同，
  但在异构场景下新增了对 hete_type / hete_pick / gp_sel_summary 等异构信息的处理。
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
    完整的 PPO 训练器。

    负责：
    ① 参数初始化与优化器配置（支持异构差异化学习率）
    ② 从轨迹池读取数据、构建 PPO 损失、反向传播
    ③ 梯度裁剪、学习率调度、OOM 保护
    ④ 训练日志记录（loss / reward 分组统计）

    Args:
        policy_and_critic: 整合的策略+价值网络（Pnet，包含 Actor 网络、Critic 网络）
        ppo_config: PPO 超参数配置（来自 AlgorithmConfig → JSONC 配置）
        mcv: 可视化日志记录器

    关键配置项（从 ppo_config 读取）：
        ppo_config.clip_param          - PPO 裁剪阈值 ε
        ppo_config.ppo_epoch           - 每个轨迹池的 PPO epoch 数
        ppo_config.value_loss_coef     - 价值损失系数
        ppo_config.entropy_coef        - 熵正则系数
        ppo_config.max_grad_norm       - 梯度裁剪阈值
        ppo_config.lr                  - 初始学习率
        ppo_config.add_prob_loss       - 是否添加概率惩罚项
        ppo_config.prevent_batchsize_oom - OOM 保护开关
        ppo_config.type_agent_diff_lr  - 是否对不同智能体类型使用不同学习率
    """
    def __init__(self, policy_and_critic, ppo_config, mcv=None):
        self.policy_and_critic = policy_and_critic

        # ---- PPO 超参数复制 ----
        self.clip_param = ppo_config.clip_param                    # PPO 裁剪阈值（ε）
        self.ppo_epoch = ppo_config.ppo_epoch                      # 每次训练迭代的 PPO epoch 数
        self.use_avail_act = ppo_config.ppo_epoch                  # ★ 注意：字段名有误，实际是 ppo_epoch 值被赋给 use_avail_act（可能是历史遗留问题）
        self.n_pieces_batch_division = ppo_config.n_pieces_batch_division  # mini-batch 划分份数
        self.value_loss_coef = ppo_config.value_loss_coef          # 价值损失系数（当前未显式用于 loss）
        self.entropy_coef = ppo_config.entropy_coef                # 熵正则系数
        self.max_grad_norm = ppo_config.max_grad_norm              # 梯度裁剪阈值
        self.add_prob_loss = ppo_config.add_prob_loss              # 是否添加概率惩罚
        self.prevent_batchsize_oom = ppo_config.prevent_batchsize_oom  # OOM 保护
        self.lr = ppo_config.lr                                    # 学习率
        self.all_parameter = list(policy_and_critic.named_parameters())  # 所有可训练参数（含名称）
        self.parameter = [p for p_name, p in self.all_parameter]   # 仅参数列表（535 个参数）

        # ---- 异构差异化学习率 ----
        # 若启用，每个策略原型（_nets_flat_placeholder_）使用自己的 lr_div 缩放学习率，
        # Critic 网络使用基础学习率，使不同类型智能体的学习速率自适应
        if ppo_config.type_agent_diff_lr:
            others_parameters = [v for k,v in self.all_parameter if '_nets_flat' not in k]
            # 每个子网络各有一套独立的学习率
            adam_lr_list = [
                {'params': list(n.parameters()), 'lr':self.lr*n.lr_div} for n in policy_and_critic._nets_flat_placeholder_
            ] + [{'params': list(policy_and_critic._critic_central.parameters()), 'lr':self.lr}]
            assert sum([len(list(d['params'])) for d in adam_lr_list]) == len(self.all_parameter)
            self.optimizer = optim.Adam(adam_lr_list, lr=self.lr)
        else:
            # 统一学习率
            self.optimizer = optim.Adam(self.parameter, lr=self.lr)

        # ---- 训练状态跟踪 ----
        self.g_update_delayer = 0
        self.g_initial_value_loss = 0
        
        # 轮流训练式（当前未启用详细逻辑）
        self.mcv = mcv                                              # 主日志记录器
        self.ppo_update_cnt = 0                                     # PPO 更新计数器
        self.batch_size_reminder = True
        self.trivial_dict = {}                                      # 用于临时存储各类 loss 的列表

        # Hete-league 固定 n_div=1（全 batch 梯度下降）
        assert self.n_pieces_batch_division == 1

        # GPU 共享锁：通过文件锁 + .json 注册表实现同机多进程 GPU 排队
        self.gpu_share_unit = GpuShareUnit(cfg.device, gpu_party=cfg.gpu_party)

        # 独立 PPO 训练日志记录器（红色轨迹曲线）
        self.mcv2 = mcom( path='%s/logger/ppo/'%cfg.logdir,
                          image_path='%s/detail_reward.jpg'%cfg.logdir,
                          rapid_flush=True,
                          draw_mode=cfg.draw_mode,
                          tag='[ppo.py]' )
        self.mcv2.rec_init(color='g')

    def freeze_body(self):
        """
        StagePlanner 调用：冻结共享编码器，仅训练策略头部（AT_）和 Critic（CT_）部分。
        用于策略共振阶段，隔离"探索策略"与"共享表示"的学习。
        """
        self.freeze_body = True
        # 仅保留 AT_policy_head 参数（Actor 策略头部）
        self.at_parameter = [p for p_name, p in self.all_parameter if 'AT_policy_head' in p_name]
        self.at_optimizer = optim.Adam(self.at_parameter, lr=self.lr)
        # 仅保留 CT_ 前缀参数（Critic 网络）
        self.ct_parameter = [p for p_name, p in self.all_parameter if 'CT_' in p_name]
        self.ct_optimizer = optim.Adam(self.ct_parameter, lr=self.lr*10.0)
        print('切换训练对象：已冻结共享编码器')

    def train_on_traj(self, traj_pool, task):
        """
        训练入口（带 GPU 显存保护）。
        在 GpuShareUnit 上下文中执行实际训练函数 train_on_traj_，
        若 OOM 则回退 batch size 并重试。

        Args:
            traj_pool: BatchTrajManager 收集完整的轨迹列表
            task: 训练任务标识（'train'）
        """
        while True:
            try:
                with self.gpu_share_unit:
                    self.train_on_traj_(traj_pool, task) 
                break  # 运行到这说明显存充足
            except RuntimeError as err:
                print(traceback.format_exc())
                if self.prevent_batchsize_oom:
                    # 遇到 OOM：将 TrajPoolSampler 的 MaxSampleNum 最后一个值标记为 -1
                    # 表示此大小不可用，下次回溯到更小的安全值
                    if TrajPoolSampler.MaxSampleNum[-1] < 0: 
                        TrajPoolSampler.MaxSampleNum.pop(-1)
                    assert TrajPoolSampler.MaxSampleNum[-1] > 0
                    TrajPoolSampler.MaxSampleNum[-1] = -1
                    print亮红('GPU 显存不足，回退到前一次采样大小！')
                else:
                    assert False
            torch.cuda.empty_cache()

    def log_reward_rich(self, traj_pool, mcv2):
        """
        按策略原型（game piece）分组统计奖励并记录日志。
        帮助判断不同策略原型的表现差异（frontend 表示尚未分配原型的初期轨迹）。

        Args:
            traj_pool: 已完成轨迹列表
            mcv2: PPO 专用的 mcom 日志记录器
        """
        tags = {}
        for traj in traj_pool:
            traj.reward_sum = sum(traj.reward[:,0])
            gp_list = traj.gp_sel_summary[0]   # 各时间步的策略原型选择索引
            if (gp_list==0).all():
                # gp_sel_summary 全为 0 → 尚未分配原型，属于前期探索阶段
                tag = 'frontend'
                if tag not in tags: tags[tag] = []
                tags[tag].append(traj.reward_sum)
            else:
                # 按原型索引和对应 win_rate 分组
                gp = max(gp_list)
                wr = self.policy_and_critic.ckpg_info[gp-1]['win_rate']
                tp = np.argmax(gp_list)
                tag = 'tp:%d wr:%.2f'%(tp, wr)
                if tag not in tags: tags[tag] = []
                tags[tag].append(traj.reward_sum)
        tags = dict(sorted(tags.items()))
        for k in tags:
            mcv2.rec(np.array(tags[k]).mean(), k)
        mcv2.rec_show()

    def train_on_traj_(self, traj_pool, task):
        """
        实际 PPO 训练函数（被 train_on_traj 的 GPU 保护层包裹）。

        流程：
            1. log_reward_rich: 分组日志
            2. TrajPoolSampler: 拼接轨迹池 → 统一大 Batch
            3. 多次 PPO epoch:
                - 采一个 mini-batch
                - establish_pytorch_graph: 构建损失计算图
                - loss.backward()
                - clip_grad_norm
                - optimizer.step()
            4. 更新策略原型计数器（ckpg_info），标记已更新的网络
            5. 清空 GPU 缓存

        Args:
            traj_pool: 轨迹池
            task: 'train'

        Returns:
            ppo_update_cnt: 更新计数
        """
        self.log_reward_rich(traj_pool, self.mcv2)
        ppo_valid_percent_list = []

        # Step 1: 用 TrajPoolSampler 将所有轨迹按字段拼接、计算 advantage
        sampler = TrajPoolSampler(
            n_div=1, traj_pool=traj_pool, flag=task, 
            prevent_batchsize_oom=self.prevent_batchsize_oom, mcv=self.mcv
        )

        # Step 2: 多次 PPO epoch
        for e in range(self.ppo_epoch):
            sample_iter = sampler.reset_and_get_iter()
            self.optimizer.zero_grad()

            # 取一个 mini-batch
            sample = next(sample_iter)

            # 构建计算图并计算 loss
            loss_final, others = self.establish_pytorch_graph(task, sample, e)
            loss_final = loss_final * 0.5    # ★ 0.5 缩放因子（可视为 loss 的 soft 衰减）
            
            if e==0: 
                print('[PPO.py] GPU 显存分配 %.2f GB'%(torch.cuda.memory_allocated()/1073741824))
            
            loss_final.backward()

            # 记录 PPO 有效更新比例（裁剪率）并日志
            ppo_valid_percent_list.append(others.pop('PPO valid percent').item())
            self.log_trivial(dictionary=others); others = None

            # 梯度裁剪后执行一步优化
            nn.utils.clip_grad_norm_(self.parameter, self.max_grad_norm)
            self.optimizer.step()
            
            # 提前终止条件：PPO 有效比例 < 70% → 策略变化过大，立即停止当前 epoch
            if ppo_valid_percent_list[-1] < 0.70: 
                print亮黄('策略变化过大，提前终止 epoch'); break

        print亮黄(np.array(ppo_valid_percent_list))
        self.log_trivial_finalize()
        
        # Step 3: 遍历各策略原型网络，标记已更新的网络
        net_updated = [any([p.grad is not None for p in t.parameters()]) 
                       for t in (self.policy_and_critic._nets_flat_placeholder_)]
        self.optimizer.zero_grad(set_to_none=True)
        self.ppo_update_cnt += 1
        for updated, net in zip(net_updated, self.policy_and_critic._nets_flat_placeholder_):
            if updated:
                net.update_cnt.data[0] = self.ppo_update_cnt
        self.policy_and_critic.on_update(self.ppo_update_cnt)
        
        torch.cuda.empty_cache()
        return self.ppo_update_cnt

    def freeze_body(self):
        """冻结 body（共享编码器），仅训练头部。此函数在子类中被禁用。"""
        assert False, "函数已禁用"
        self.freeze_body = True
        self.parameter_pv = [p_name for p_name, p in self.all_parameter if not any(
            p_name.startswith(kw) for kw in ('obs_encoder', 'attention_layer'))]
        self.parameter = [p for p_name, p in self.all_parameter if not any(
            p_name.startswith(kw) for kw in ('obs_encoder', 'attention_layer'))]
        self.optimizer = optim.Adam(self.parameter, lr=self.lr)
        print('切换训练对象')

    def log_trivial(self, dictionary):
        """累积各类 loss 值到列表"""
        for key in dictionary:
            if key not in self.trivial_dict: self.trivial_dict[key] = []
            item = dictionary[key].item() if hasattr(dictionary[key], 'item') else dictionary[key]
            self.trivial_dict[key].append(item)

    def log_trivial_finalize(self, print=True):
        """将累积的 loss 值平均后输出日志并记录"""
        for key in self.trivial_dict:
            self.trivial_dict[key] = np.array(self.trivial_dict[key])
        
        print_buf = ['[ppo.py] ']
        for key in self.trivial_dict:
            self.trivial_dict[key] = self.trivial_dict[key].mean()
            print_buf.append(' %s:%.3f, '%(key, self.trivial_dict[key]))
            if self.mcv is not None:  self.mcv.rec(self.trivial_dict[key], key)
        if print: print紫(''.join(print_buf))
        if self.mcv is not None:
            self.mcv.rec_show()
        self.trivial_dict = {}

    def establish_pytorch_graph(self, flag, sample, n):
        """
        核心：构建 PPO 损失计算图（dual-clip PPO variant）。

        ★ Dual-Clip PPO 原理：
        标准 PPO 的 clipping 是单边的（对概率比 r_t(θ) 做 [1-ε, 1+ε] 裁剪），
        而 dual-clip 对 advantage 的正负分别处理：
          - advantage > 0（好动作）: 仅限制上限（避免过度乐观），无下限
          - advantage < 0（坏动作）: 限制下限（log(1-ε)）和上限（log(5)），对称性更强

        损失项组成：
          1. policy_loss (AT_net_loss) = -mean(ratio * advantage) + entropy_bonus
          2. value_loss (CT_net_loss) = MSE(return, predicted_value)
          3. (可选) probs_loss = 概率惩罚，防止策略输出极端概率分布

        Args:
            flag: 'train'
            sample: Mini-batch 数据字典（包含 obs/action/advantage 等）
            n: 当前 epoch 编号

        Returns:
            loss_final: 总损失（AT + CT）
            others: 字典，包含各子 loss 和 PPO 有效比例，用于日志
        """
        # ---- 数据准备 ----
        obs = _2tensor(sample['obs'])
        advantage = _2tensor(sample['advantage'])
        action = _2tensor(sample['action'])
        oldPi_actionLogProb = _2tensor(sample['actionLogProb'])
        real_value = _2tensor(sample['return'])
        hete_pick = _2tensor(sample['hete_pick'])          # 异构网络选择索引
        hete_type = _2tensor(sample['hete_type'])           # 智能体类型编码
        gp_sel_summary = _2tensor(sample['gp_sel_summary']) # 策略原型选择摘要
        avail_act = _2tensor(sample['avail_act']) if 'avail_act' in sample else None

        batch_agent_size = advantage.shape[0]*advantage.shape[1]

        assert flag == 'train'

        # ---- 前向传播：评估新策略与价值 ----
        newPi_value, newPi_actionLogProb, entropy, probs, others = \
            self.policy_and_critic.evaluate_actions(
                obs=obs, 
                eval_actions=action,           # 旧策略采样的动作
                test_mode=False, 
                avail_act=avail_act,
                hete_pick=hete_pick,
                hete_type=hete_type,
                gp_sel_summary=gp_sel_summary)
        entropy_loss = entropy.mean()

        # ---- (可选) 概率惩罚项 ----
        # 防止策略网络输出过于尖锐的概率分布（接近 one-hot），
        # 在 1/n_action（均匀分布）附近施加 soft 惩罚
        n_actions = probs.shape[-1]
        if self.add_prob_loss: assert n_actions <= 15
        penalty_prob_line = (1/n_actions)*0.12
        probs_loss = (penalty_prob_line - torch.clamp(probs, min=0, max=penalty_prob_line)).mean()
        if not self.add_prob_loss:
            probs_loss = torch.zeros_like(probs_loss)

        # ---- Dual-Clip PPO 核心 ----
        # E = log(π_new(a|s)) - log(π_old(a|s))（重要性采样权重的对数形式）
        E = newPi_actionLogProb - oldPi_actionLogProb
        E_clip = torch.zeros_like(E)
        # advantage > 0: 仅裁剪上限 exp(E) ≤ 1+ε  → E ≤ log(1+ε)
        E_clip = torch.where(advantage > 0, torch.clamp(E, max=np.log(1.0+self.clip_param)), E_clip)
        # advantage < 0: 裁剪下限 E ≥ log(1-ε) 且上限 E ≤ log(5)（固定上限）
        E_clip = torch.where(advantage < 0, torch.clamp(E, min=np.log(1.0-self.clip_param), max=np.log(5)), E_clip)
        ratio  = torch.exp(E_clip)     # 裁剪后的概率比
        policy_loss = -(ratio*advantage).mean()

        # ---- 价值损失（MSE） ----
        value_loss = 0.5 * F.mse_loss(real_value, newPi_value)

        # ---- 总损失 = Actor 损失 + Critic 损失 ----
        AT_net_loss = policy_loss - entropy_loss*self.entropy_coef  # + probs_loss*20（注释掉）
        CT_net_loss = value_loss * 1.0
        loss_final = AT_net_loss + CT_net_loss

        # ---- 统计指标 ----
        ppo_valid_percent = ((E_clip == E).int().sum()/batch_agent_size)  # 未裁剪的比例

        nz_mask = real_value!=0
        value_loss_abs = (real_value[nz_mask] - newPi_value[nz_mask]).abs().mean()

        others = {
            'Value loss Abs': value_loss_abs,      # 价值预测绝对误差
            'PPO valid percent': ppo_valid_percent, # 策略未裁剪比例（越大说明更新越温和）
            'CT_net_loss': CT_net_loss,             # Critic 损失
            'AT_net_loss': AT_net_loss,             # Actor 损失
        }

        return loss_final, others
