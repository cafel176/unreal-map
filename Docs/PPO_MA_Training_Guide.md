# PPO-MA 强化学习训练指南

> 本文档详细解释 `ppo_ma` 模块中多智能体强化学习算法的完整训练流程。

---

## 目录

- [一、什么是 PPO-MA?](#一什么是-ppo-ma)
- [二、模块架构总览](#二模块架构总览)
- [三、完整训练流程详解](#三完整训练流程详解)
  - [阶段 1：观测获取与预处理](#阶段-1观测获取与预处理)
  - [阶段 2：神经网络推理](#阶段-2神经网络推理)
  - [阶段 3：动作返回与数据收集](#阶段-3动作返回与数据收集)
  - [阶段 4：轨迹存储与后处理](#阶段-4轨迹存储与后处理)
  - [阶段 5：GAE Return 计算](#阶段-5gae-return-计算)
  - [阶段 6：PPO 参数更新](#阶段-6ppo-参数更新)
- [四、PPO Loss 数学公式](#四ppo-loss-数学公式)
- [五、策略共振 (Policy Resonance)](#五策略共振-policy-resonance)
- [六、关键超参数汇总](#六关键超参数汇总)
- [附录](#附录)

---

## 一、什么是 PPO-MA?

**PPO-MA** = **P**roximal **P**olicy **O**ptimization - **M**ulti-**A**gent（近端策略优化 - 多智能体版本）

### 核心特点

| 特性 | 说明 |
|------|------|
| 算法类型 | Policy Gradient（策略梯度） |
| 适用场景 | 多智能体协作/竞争环境（如 MOBA、RTS） |
| 网络架构 | Actor-Critic 双网络 |
| 特色功能 | **策略共振**（Policy Resonance）、**Dual-Clip PPO** |

---

## 二、模块架构总览

```
ppo_ma/
├── foundation.py       # 基础配置类
├── shell_env.py        # Shell 环境（观测→推理接口）
├── net.py              # 神经网络定义
├── ppo.py              # PPO 训练逻辑核心
├── trajectory.py       # 轨迹数据结构
├── ppo_sampler.py      # 轨迹采样器
├── stage_planner.py    # 训练阶段规划器
├── ccategorical.py     # Categorical 分布扩展
├── div_tree.py         # 多样化树
└── cython_func.pyx     # Cython 加速函数
```

### 各模块职责

| 文件 | 职责 |
|------|------|
| `foundation.py` | 存储超参数、提供 ConfigOnTheFly 动态调整接口 |
| `shell_env.py` | 对外暴露 `step()` 接口，协调观测处理和网络推理 |
| `net.py` | 定义 Actor 网络（策略）和 Critic 网络（价值） |
| `ppo.py` | 实现 GAE 计算 + Dual-Clip PPO 更新 |
| `trajectory.py` | 定义 Transition 数据类，存储单步数据 |
| `ppo_sampler.py` | 管理 Buffer，采样 Mini-batch |
| `stage_planner.py` | 根据训练进度划分阶段，控制 yita 参数变化 |
| `ccategorical.py` | 扩展 Categorical 支持 entropy / log_prob 等操作 |
| `div_tree.py` | 多样化探索树，维护动作多样性 |
| `cython_func.pyx` | Cython 编译的高性能数值计算函数 |

---

## 三、完整训练流程详解

### 整体数据流图

```
环境状态 → shell_env.step() → 预处理(obs) → net.forward() → 动作分布
                                                    ↓
                                              采样动作 → 环境
                                                    ↓
                                              收集(reward, done)
                                                    ↓
                                        trajectory.append(transition)
                                                    ↓
                              ┌─────────────────────┘
                              ↓ (收集满 n 步后)
                    ppo.update(trajectories)
                              ↓
                    ├─ GAE 计算 advantage
                    ├─ PPO Loss 计算
                    └─ 反向传播更新参数
```

---

### 阶段 1：观测获取与预处理

**入口**: `shell_env.py` → `step()`

```python
# shell_env.py 核心流程
def step(self, obs):
    obs = self.preprocess(obs)        # 1. 观测预处理（归一化等）
    action_dist, value = self.net(obs) # 2. 网络前向传播
    action = action_dist.sample()      # 3. 从分布中采样动作
    return action                       # 4. 返回动作给环境
```

#### 预处理步骤：
1. 将原始观测转换为张量
2. 归一化 / 标准化
3. 可能包含特征提取（如 CNN 处理图像观测）

---

### 阶段 2：神经网络推理（核心！）

**文件**: `net.py`

#### Actor 网络（策略网络）

```
输入: observation (obs_dim)
  │
  ├── Linear(hidden_size) → ReLU
  ├── Linear(hidden_size) → ReLU
  │
  └── Linear(action_size) → CCategorical()
                              │
                         输出: 动作概率分布 π(a|s)
```

#### Critic 网络（价值网络）

```
输入: observation (obs_dim)
  │
  ├── Linear(hidden_size) → ReLU
  ├── Linear(hidden_size) → ReLU
  │
  └── Linear(1)
      │
  输出: 状态价值 V(s)
```

#### 关键点：
- **Actor 输出不是单一动作，而是概率分布**
- 使用自定义的 `CCategorical` 类支持离散动作空间
- Critic 估计当前状态的期望回报 $V(s)$

---

### 阶段 3：动作返回与数据收集

**文件**: `ppo_sampler.py`, `trajectory.py`

每一步执行后，收集以下数据存入 Trajectory：

```python
@dataclass
class Transition:
    obs: Tensor          # 当前观测
    action: Tensor       # 执行的动作
    reward: float        # 获得的奖励
    value: float         # Critic 输出的 V(s)
    log_prob: float      # log π(a|s)，用于 PPO ratio 计算
    done: bool           # 是否 episode 结束
    action_logit: Tensor # 动作的 logits（用于 re-compute）
    action_input_mask:   # 动作掩码（无效动作屏蔽）
```

**收集循环伪代码**：

```python
for step in range(train_traj_needed):
    obs = env.get_obs()
    action, value = shell_env.step(obs)
    next_obs, reward, done, info = env.step(action)

    transition = Transition(
        obs=obs,
        action=action,
        reward=reward,
        value=value,
        log_prob=log_prob,
        done=done,
        ...
    )
    buffer.append(transition)
```

---

### 阶段 4：轨迹存储与后处理

**文件**: `ppo_sampler.py`

收集满 `train_traj_needed` 条轨迹后：

1. **堆叠张量**：将 list of Transitions 转为 batched Tensors
2. **计算 GAE Advantage**：使用奖励和价值估计计算优势函数
3. **标准化 Advantage**：减去均值除以标准差，稳定训练

```python
def sample(self):
    # 1. 堆叠数据
    batch = self.make_batch()

    # 2. 计算 returns 和 advantages
    batch.advantages, batch.returns = self.compute_gae(
        batch.rewards, batch.values, batch.dones
    )

    # 3. 标准化 advantage
    batch.advantages = (batch.advantages - batch.advantages.mean()) / (
        batch.advantages.std() + 1e-8
    )

    return batch
```

---

### 阶段 5：GAE Return 计算 ⭐

**Generalized Advantage Estimation** 是 PPO 的核心技术之一。

#### 数学原理

**TD Error（时序差分误差）**:

$$\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)$$

其中：
- $r_t$ : 第 t 步的即时奖励
- $\gamma$ : 折扣因子（gamma）
- $V(s_{t+1})$ : 下一状态的价值估计
- $V(s_t)$ : 当前状态的价值估计

**GAE Advantage（广义优势估计）**:

$$A_t^{GAE(\gamma,\lambda)} = \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l}$$

其中 $\lambda$ (tau) 是 GAE 参数，控制偏差-方差权衡：
- $\lambda \to 0$: 低方差，高偏差（类似 Monte Carlo）
- $\lambda \to 1$: 高方差，低偏差（类似 TD(0)）

**实际实现（反向递推）**：

```python
def compute_gae(rewards, values, dones, gamma=0.99, tau=0.95):
    advantages = []
    gae = 0

    # 反向遍历（从最后一步到第一步）
    for t in reversed(range(len(rewards))):
        if dones[t]:
            mask = 0.0
        else:
            mask = 1.0

        # TD Error
        delta = rewards[t] + gamma * values[t+1] * mask - values[t]

        # GAE 累加
        gae = delta + gamma * tau * gae * mask
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = advantages + values  # A(s) + V(s) = R(s)

    return advantages, returns
```

#### 为什么用 GAE？

| 方法 | 方差 | 偏差 |
|------|------|------|
| Monte Carlo ($\lambda=1$) | 高 | 低 |
| TD(0) ($\lambda=0$) | 低 | 高 |
| **GAE (推荐 $\lambda=0.95$)** | **平衡** | **平衡** |

---

### 阶段 6：PPO 参数更新 ⭐⭐⭐

**文件**: `ppo.py` → `update()`

这是整个算法的核心！PPO 通过限制策略更新幅度来保证训练稳定性。

#### PPO 核心思想

普通 Policy Gradient 的目标：

$$J(\theta) = E[\nabla_\theta \log\pi_\theta(a|s) \cdot A(s,a)]$$

问题：如果学习率太大，策略可能"崩溃"，导致性能骤降。

**PPO 的解决方案**：在目标函数中加入 clipping，限制新策略偏离旧策略的程度。

#### Dual-Clip PPO 目标函数

本项目使用的是 **Dual-Clip PPO**（双裁剪变体），比原始 PPO 更加稳定。

**Probability Ratio（概率比率）**:

$$r_t(\theta) = \frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_{old}}(a_t|s_t)} = \exp(\log\pi_\theta - \log\pi_{old})$$

**Dual Clipping（双裁剪）**:

$$\text{surrogate}_t =
\begin{cases}
(1+\epsilon) A_t & \text{if } A_t > 0 \text{ and } r_t > 1+\epsilon \\
r_t A_t & \text{if } \epsilon^{-1} \leq r_t \leq 1+\epsilon \\
(1-\epsilon) A_t & \text{if } A_t < 0 \text{ and } r_t < 1-\epsilon \\
\text{yita} \cdot r_t A_t & \text{if } A_t < 0 \text{ and } r_t < 1-\epsilon \quad \leftarrow \text{第二裁剪!}
\end{cases}
$$

其中：
- $\epsilon$ (`clip_param`) = 第一裁剪系数（通常 0.2）
- `yita` = 第二裁剪系数（通常 3.0，用于惩罚极端负优势的动作）

**可视化理解**:

```
surrogate ↑
    │    ╱╲
    │   ╱  ╲
    │  ╱    ╲_______ ← 上界: (1+ε)A
    │ ╱      ╲
    │╱────────╲_____ ← 下界: yita·r·A (当 r<1-ε 且 A<0)
    │          ╲
    │___________╲___ ← (1-ε)A
    └─────────────→ r_t
```

#### 完整 Loss 函数

$$L^{CLIP}(\theta) = \hat{E}_t [\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t)]$$

加上额外项：

$$L^{total} = L^{policy} + c_1 L^{VF} - c_2 H[\pi_\theta(\cdot|s_t)]$$

其中：
- **$L^{policy}$**: clipped surrogate objective（上面推导的）
- **$L^{VF}$**: Value function loss = $(V_\theta(s_t) - \hat{V}_t)^2$（MSE loss）
- **$H$**: Entropy bonus（鼓励探索）
- **$c_1$, $c_2$**: 系数（通常 c1=0.5, c2=0.01）

**实际代码实现**：

```python
def update(self, trajectories):
    # 1. 从旧策略获取 log_probs
    with torch.no_grad():
        old_log_probs, old_values = self.compute_old_outputs(trajectories)

    # 2. 多 epoch 更新（通常 10 epoch）
    for _ in range(epochs):
        for mini_batch in data_loader:
            # 前向传播
            action_dist, value = self.net(mini_batch.obs)
            new_log_probs = action_dist.log_prob(mini_batch.action)
            entropy = action_dist.entropy()

            # 概率比率
            ratio = torch.exp(new_log_probs - old_log_probs)

            # Dual-Clip surrogate
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - clip_param, 1 + clip_param) * advantages
            surr3 = yita * surr1  # 第二裁剪

            policy_loss = -torch.min(
                torch.max(surr1, surr2),
                torch.where(advantages < 0, surr3, surr2)
            ).mean()

            # Value loss
            value_loss = F.mse_loss(value, target_returns)

            # Total loss
            loss = policy_loss + vf_coef * value_loss - ent_coef * entropy

            # 反向传播
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_grad_norm)
            optimizer.step()
```

---

## 四、PPO Loss 数学公式总结

| 公式项 | 表达式 | 说明 |
|--------|--------|------|
| **Probability Ratio** | $r_t = \frac{\pi_\theta(a\|s)}{\pi_{old}(a\|s)}$ | 新旧策略概率比 |
| **Clipping Range** | $[1-\epsilon, 1+\epsilon]$ | 通常 $\epsilon=0.2$ |
| **Policy Loss** | $L^{clip} = -E[\min(rA, \text{clip}(r)A)]$ | 负号因为要最大化 |
| **Value Loss** | $L^{VF} = (V_\theta(s) - \hat{V})^2$ | MSE 回归损失 |
| **Entropy Bonus** | $H = -\sum \pi(a\|s) \log \pi(a\|s)$ | 鼓励探索多样性 |
| **Total Loss** | $L = L^{clip} + c_1 L^{VF} - c_2 H$ | 最终优化目标 |

---

## 五、策略共振 (Policy Resonance)

**文件**: `stage_planner.py`

这是本项目的**特色创新**之一！

### 核心思想

传统 RL 训练中，超参数是固定的。但**不同训练阶段应该有不同的探索策略**：

- **早期**：需要大量探索 → 高熵，宽松的 clip
- **中期**：平衡利用与探索 → 中等参数
- **后期**：精细优化 → 低熵，严格约束

### 实现方式

通过动态调整 **yita** 参数来控制策略共振强度：

```python
class StagePlanner:
    def __init__(self, total_steps):
        self.stages = [
            (0, 0.2 * total_steps, {"yita": 1.5}),   # 阶段1：温和
            (0.2 * total_steps, 0.7 * total_steps, {"yita": 3.0}),  # 阶段2：标准
            (0.7 * total_steps, 1.0, {"yita": 2.0}),  # 阶段3：收敛
        ]

    def get_params(self, current_step):
        for start, end, params in self.stages:
            if start <= current_step < end:
                return params
        return default_params
```

### yita 的三种模式

| 训练阶段 | yita 值 | 效果 |
|----------|---------|------|
| **探索期** (0-20%) | ~1.5 | 放宽负样本惩罚，鼓励尝试新动作 |
| **发展期** (20-70%) | ~3.0 | 标准 Dual-Clip，稳定提升 |
| **收敛期** (70-100%) | ~2.0 | 加强约束，防止策略退化 |

---

## 六、关键超参数汇总

| 参数名 | 默认值 | 作用 | 所在文件 |
|--------|--------|------|----------|
| `gamma` | 0.99 | 折扣因子，决定未来奖励的重要程度 | `foundation.py` |
| `tau` (λ) | 0.95 | GAE 参数，控制偏差-方差权衡 | `foundation.py` |
| `train_traj_needed` | 1024 | 每次更新的轨迹数量 | `foundation.py` |
| `clip_param` (ε) | 0.2 | PPO 裁剪范围 | `foundation.py` |
| `epoch` | 10 | 每次采样的重复更新次数 | `foundation.py` |
| `lr` | 3e-4 | 学习率 | `foundation.py` |
| `yita` | 3.0 | Dual-Clip 第二裁剪系数 | `stage_planner.py` |
| `vf_coef` | 0.5 | Value Loss 权重 | `ppo.py` |
| `ent_coef` | 0.01 | Entropy Bonus 权重 | `ppo.py` |
| `max_grad_norm` | 0.5 | 梯度裁剪阈值 | `ppo.py` |
| `hidden_size` | 256 | 网络隐藏层维度 | `net.py` |

---

## 附录

### A. ConfigOnTheFly 动态调参

`foundation.py` 提供运行时修改超参数的能力：

```python
# 训练过程中动态调整学习率
config = FoundationConfig()
config.set("lr", 1e-4)  # 降低学习率加速收敛
```

### B. div_tree.py 多样化树

用于维护智能体间的**行为多样性**，避免所有智能体收敛到相同策略。

### C. cython_func.pyx 性能优化

将高频数值计算（如 GAE）编译为 Cython 扩展，显著加速训练。

---

> **文档版本**: v1.0  
> **生成日期**: 2026-06-11  
> **源码目录**: `PythonExample/hmp_minimal_modules/ALGORITHM/ppo_ma/`
