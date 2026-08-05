"""
QMIX 多智能体 Q-Learning 网络实现（qmix_net.py）
=======================================================
核心作用：提供一个**基于 Q 值分解的多智能体价值学习网络**（QMIX 算法的简化实现）。

与 PPO 的关系：
  本文件位于 ppo_ma 目录下，但它并不是 PPO 算法的一部分，而是一个**独立的、可选的
  价值学习方法**（Q-Learning 家族）。它在多智能体场景中为每个 agent 维护独立的 Q 网络，
  通过 Q 值分解（per-agent Q 网络 + 中央状态）学习最优动作价值函数。

设计特点：
  1. **每 agent 独立 Q 网络**：`q_networks` 为 num_agents 个独立的前馈网络
  2. **经验回放（Replay Buffer）**：标准 DQN 式样本缓冲
  3. **ε-greedy 探索**：以 epsilon 概率随机探索，否则选择 argmax Q 值
  4. **独立优化器**：每个 Q 网络有独立 Adam 优化器
  5. **DDQN 式目标**：用 next_state 的 max Q 值做 TD 目标（无 target network，为简化版）
  6. **L1 损失（Huber 的一种）**：使用 l1_loss 计算 TD 误差

接口约定（与 HMP 框架 RL 算法对齐）：
  select_action()    → 决策接口（对应 PPO 的 _act）
  evaluate_actions() → 训练入口（对应 PPO 的 _update，此处重定向到 _update）
  store_transition() → 存储一条经验（PPO 中不存在，QMIX 专有）
"""
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from Utils.tensor_ops import _2tensor
from collections import namedtuple
from Utils.tensor_ops import pt_inf
from torch.distributions.categorical import Categorical

# 定义经验回放缓冲区
Transition = namedtuple('Transition', ('state', 'action', 'next_state', 'reward', 'done'))


class ReplayBuffer:
    """
    经验回放缓冲区（循环队列）。
    以环形数组方式存储经验，满则覆盖最旧的经验。

    Args:
        capacity: 缓冲区容量（经验条数上限）
    """
    def __init__(self, capacity):
        self.capacity = capacity          # 容量
        self.memory = []                   # 存储列表（长度 <= capacity）
        self.position = 0                  # 当前写入位置（环形指针）

    def push(self, *args):
        """
        写入一条经验到缓冲区。
        若未满则先扩展长度；用 position 环形覆盖。

        Args:
            *args: (state, action, next_state, reward, done) 五元组
        """
        if len(self.memory) < self.capacity:
            self.memory.append(None)               # 未满时扩展
        self.memory[self.position] = Transition(*args)  # 覆盖 position 处
        self.position = (self.position + 1) % self.capacity  # 环形推进

    def sample(self, batch_size):
        """从缓冲区随机采样 batch_size 条经验（有放回）"""
        return random.sample(self.memory, batch_size)

    def __len__(self):
        """返回当前缓冲的经验条数"""
        return len(self.memory)


# 定义Q网络
class QNetwork(nn.Module):
    """
    单个 agent 的 Q 网络（前馈 MLP）。
    输入状态，输出每个离散动作的 Q 值。

    结构：Linear(input_dim→512) → ReLU → Linear(512→256) → ReLU → Linear(256→output_dim)
    无输出激活函数（Q 值可为任意实数）。

    Args:
        input_dim:  输入状态维度（即每个 agent 的观测维度）
        output_dim: 输出动作数（离散动作空间大小）
    """
    def __init__(self, input_dim, output_dim):
        super(QNetwork, self).__init__()
        self.fc1 = nn.Linear(input_dim, 512)    # 第一层：压缩到 512
        self.fc2 = nn.Linear(512, 256)          # 第二层：压缩到 256
        self.fc3 = nn.Linear(256, output_dim)   # 输出层：映射到动作 Q 值

    def forward(self, x):
        """
        前向传播：输入状态 → 输出各动作 Q 值。

        Args:
            x: 状态向量 (..., input_dim)

        Returns:
            Q 值向量 (..., output_dim)
        """
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)          # 无激活，直接输出 Q 值
        return x


# 定义QMIX算法
class QMIX(nn.Module):
    """
    QMIX 多智能体价值学习算法主类。

    为每个 agent 维护一个独立 Q 网络 + 独立优化器 + 共享经验回放。

    Args:
        num_agents:  智能体数量
        state_dim:   每个 agent 的观测/状态维度
        action_space: 离散动作空间大小
        device:      计算设备（cuda/cpu）
    """
    def __init__(self, num_agents, state_dim, action_space, device):
        super().__init__()
        self.num_agents = num_agents          # 智能体数
        self.state_dim = state_dim            # 状态维度
        self.action_space = action_space      # 动作空间大小
        self.device = device
        self.num_thread = 0                   # 并行线程数（select_action 时记录）
        # 为每个 agent 初始化一个独立 Q 网络
        self.q_networks = torch.nn.ModuleList(
            modules=[QNetwork(self.state_dim, self.action_space) for _ in range(self.num_agents)])
        # 初始化经验回放缓冲区（容量 10000）
        self.replay_buffer = ReplayBuffer(capacity=10000)

        # 为每个 Q 网络创建独立 Adam 优化器（lr=0.001）
        self.optimizers = [optim.Adam(q_net.parameters(), lr=0.001) for q_net in self.q_networks]
        # 用字典包装优化器（便于按索引访问 'optimizer1'..'optimizerN'）
        self.optimizers_dict = {'optimizer' + str(index + 1): optimizer for index, optimizer in
                                enumerate(self.optimizers)}

    def select_action(self, states, test_mode, avail_act, epsilon=0.1):
        """
        决策接口：根据当前状态为所有 agent 选择动作。

        流程（逐线程逐 agent）：
            1. 遍历每个线程 thread 的状态
            2. 对每个 agent，取其独立 Q 网络计算 Q 值
            3. ε-greedy：随机探索 or 选择 argmax
            4. 应用 avail_act 掩码（非法动作置 -inf）
            5. Categorical(logits) → 采样 or argmax（取决于 test_mode）
            6. 汇总所有线程所有 agent 的动作

        Args:
            states:    (num_thread, num_agents, state_dim) 的状态张量
            test_mode: True=贪婪取 argmax，False=从分布采样
            avail_act: (num_thread, num_agents, action_space) 可用动作掩码
            epsilon:   ε-greedy 探索率

        Returns:
            action_list: (num_thread, num_agents) 的 numpy 动作数组
        """
        flag = True
        q_value = None
        self.num_thread = states.shape[0]                        # 记录线程数
        action_list = torch.empty(1, self.num_agents).to(self.device)  # 初始化动作列表
        # ---- 逐线程处理 ----
        for i in range(self.num_thread):
            state_thread = states[i].reshape(self.num_agents, self.state_dim)  # 该线程各 agent 状态
            avail_act_thread = torch.tensor(avail_act[i],dtype=torch.int64).to(self.device)  # 掩码
            # ---- 逐 agent 计算 Q 值 ----
            for q_network, state in zip(self.q_networks, state_thread):
                state_tensor = torch.tensor(state, dtype=torch.float32).to(self.device)
                state_tensor = torch.nan_to_num_(state_tensor, 0).to(self.device)  # NaN→0

                if random.random() < epsilon:
                    # ε-greedy 探索：随机动作，构造 one-hot Q 值
                    action = random.randint(0, self.action_space - 1)
                    q_values = torch.zeros(self.action_space).to(self.device)
                    q_values[action] = 1
                else:
                    # 利用：用 Q 网络预测各动作 Q 值（无梯度）
                    with torch.no_grad():
                        q_values = q_network(state_tensor).to(self.device)
                # 按 agent 顺序拼接 Q 值
                if flag:
                    q_value = q_values.unsqueeze(0)
                    flag = False
                else:
                    q_value = torch.cat((q_value, q_values.unsqueeze(0)))
            # 应用 avail_act 掩码：不可用动作的 Q 值设为 -inf
            if avail_act is not None: q_value = torch.where(avail_act_thread > 0, q_value, -pt_inf()).to(self.device)

            # 从 Q 值构造分类分布
            act_dist = Categorical(logits=q_value.unsqueeze(0))
            if not test_mode:
                actions = act_dist.sample()          # 训练：概率采样
            else:
                actions = torch.argmax(act_dist.probs, dim=2)  # 测试：贪心
            # 汇总到 action_list
            if i == 0:
                action_list = actions
            else:
                action_list = torch.cat((action_list, actions), 0)

            q_value = None   # 重置
            flag = True

        return action_list.cpu().numpy()   # 转 numpy 返回

    def evaluate_actions(self, *args, **kargs):
        """训练入口（HMP 框架约定接口），重定向到 _update"""
        return self._update(*args, **kargs)

    def _update(self, state_batch, action_batch, avail_act_batch, next_state_batch, reward_batch, done_batch, gamma,
                max_grad_norm):
        """
        训练核心：对每个 agent 的 Q 网络做一步 Q-Learning 更新（TD 误差）。

        Q-Learning 更新公式（DDQN 式目标）：
            q_target = reward + γ · max_a' Q(s', a') · (1 - done)
            loss = L1( Q(s, a), q_target )

        流程：
            1. 对每个 agent i：
                a. 提取该 agent 的 state / next_state / action / avail_act / reward / done
                b. 用 next_state 预测 Q 值，取 max → 构建 TD 目标（no_grad）
                c. 用 state 预测 Q 值，gather 取所选动作的 Q
                d. 计算 L1 损失，反向传播，梯度裁剪，更新第 i 个优化器
            2. 返回所有 agent 的平均损失

        Args:
            state_batch:     (batch, num_agents, n_entity, state_dim)
            action_batch:    (batch, num_agents) 所选动作索引
            avail_act_batch: (batch, num_agents, action_space) 掩码
            next_state_batch:(batch, num_agents, n_entity, state_dim)
            reward_batch:    (batch, num_agents)
            done_batch:      (batch, num_agents) 是否终止
            gamma:           折扣因子
            max_grad_norm:   梯度裁剪阈值

        Returns:
            mean_loss: 所有 agent 的平均 L1 损失
        """
        loss_list = []
        # ---- 逐 agent 独立更新 ----
        for i in range(self.num_agents):
            # 提取第 i 个 agent 的数据，展平 state 维度
            state = state_batch[:, i, :, :].reshape(state_batch.shape[0], -1)
            next_state = next_state_batch[:, i, :, :].reshape(next_state_batch.shape[0], -1)
            state = torch.nan_to_num_(state, 0)          # NaN→0
            next_state = torch.nan_to_num_(next_state, 0)
            action = action_batch[:, i].to(torch.int64)  # 所选动作
            avail_act = avail_act_batch[:, i, :]          # 掩码
            reward = reward_batch[:, i]                   # 奖励
            done = done_batch[:, i]                       # 终止标志

            # ---- 构建 TD 目标（不更新梯度）----
            with torch.no_grad():
                q_values_next = self.q_networks[i](next_state)   # 预测 next Q 值
                if avail_act is not None: q_values_next = torch.where(avail_act > 0, q_values_next, -pt_inf())  # 掩码
                q_values_next = q_values_next.max(1)[0]           # 取 max over actions
                q_targets = reward + gamma * q_values_next * ~done  # TD 目标（done 时只算 reward）

            # ---- 前向：预测当前状态所选动作的 Q ----
            q_values = self.q_networks[i](state)
            loss = nn.functional.l1_loss(q_values.gather(1, action.unsqueeze(1)), q_targets.unsqueeze(1))  # L1 loss
            loss_list.append(loss.item())

            # ---- 反向传播 + 梯度裁剪 + 更新第 i 个优化器 ----
            self.optimizers[i].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
            self.optimizers[i].step()

        # 平均损失 = 总损失 / (batch × agent)
        mean_loss = np.array(loss_list).sum() / (state_batch.shape[0] * state_batch.shape[1])
        return mean_loss

    def store_transition(self, transition):
        """存储一条经验到回放缓冲区"""
        self.replay_buffer.push(*transition)
