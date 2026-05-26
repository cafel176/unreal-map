"""
base_env.py —— 环境基类与原始观测数组工具
==========================================

【模块概览】
本文件定义了 HMP 框架中所有具体环境必须继承的抽象基类 BaseEnv，
以及用于收集和拼接异构原始观测数据的容器类 RawObsArray。

【类的职责划分】
┌─────────────────────────────────────────────────────────────────┐
│  BaseEnv（第 2-27 行）                                          │
│  ───────────────────────                                        │
│  所有环境的「接口契约」—— 定义 step()/reset() 的签名规范，        │
│  强制子类实现核心方法。类似于 OpenAI Gym 的 gym.Env 基类。       │
│                                                                 │
│  RawObsArray（第 30-61 行）                                      │
│  ─────────────────────────                                        │
│  观测数据收集器 —— 用于在首次 reset() 时动态探测 obs 维度，         │
│  并将多个智能体的观测拼接为统一 numpy 数组。                      │
│  采用"首次收集 → 后续复用"的两阶段策略优化内存分配。              │
└─────────────────────────────────────────────────────────────────┘

【继承关系图】
                    BaseEnv (本文件)
                   /        |         \
                  /         |          \
    UhmapEnv   CollectiveAssault  AirFightEnv   ... (具体环境实现)
    
    每个具体环境：
    1. 继承 BaseEnv
    2. 在 __init__ 中设置 observation_space 和 action_space
    3. 实现 step() 和 reset()
"""

import numpy as np


class BaseEnv(object):
    """
    环境抽象基类 —— HMP 框架中所有仿真环境的接口契约
    
    【设计理念】
    本基类比 OpenAI Gym 的 Env 更轻量，只定义最核心的 step/reset 接口，
    不强制要求注册 space 对象（但建议子类设置）。
    
    【子类必须实现的方法】
    ┌──────────┬────────────────────────────────────────────────────┐
    │ 方法      │ 说明                                              │
    ├──────────┼────────────────────────────────────────────────────┤
    │ step(act)│ 执行一步仿真：接收动作 → 推进状态 → 返回四元组     │
    │ reset()  │ 重置环境到初始状态 → 返回初始观测                   │
    └──────────┴────────────────────────────────────────────────────┘
    
    【step() 返回值规范】
    返回一个四元组 (obs, reward, done, info)，各字段含义如下：
    
    ┌──────────┬────────────────────────────────────────────────────┐
    │ 字段     │ 类型/形状                                           │ 用途                     │
    ├──────────┼────────────────────────────────────────────────────┤─────────────────────────┤
    │ obs      │ Tensor, shape=(n_agent, ...)                       │ 所有智能体的观测向量      │
    │ reward   │ Tensor, shape=(n_agent,1) 或 (n_team, 1)           │ 奖励信号（见下方说明）   │
    │ done     │ bool                                               │ 本回合是否结束            │
    │ info     │ dict                                               │ 额外调试/诊断信息        │
    └──────────┴────────────────────────────────────────────────────┴─────────────────────────┘
    
    【reward 形状的关键区别 —— RewardAsUnity 模式】
    
    HMP 框架支持两种奖励聚合模式，通过 GlobalConfig.RewardAsUnity 控制：
    
    ┌────────────────────┬──────────────────────────────────────────┐
    │ 模式                │ reward 形状                               │ 含义                    │
    ├────────────────────┼──────────────────────────────────────────┤─────────────────────────┤
    │ RewardAsUnity=False│ (n_agent, 1)                              │ 每个智能体独立奖励        │
    │ （默认）            │                                          │ 算法看到每个 agent 的 r  │
    ├────────────────────┼──────────────────────────────────────────┤─────────────────────────┤
    │ RewardAsUnity=True │ (n_team, 1)                               │ 按团队聚合的奖励          │
    │                    │ 单团队时为 (1, 1)                         │ 算法看到每个 team 的 r   │
    └────────────────────┴──────────────────────────────────────────┴─────────────────────────┘
    
    ⚠️ 重要约束：
    当 RewardAsUnity=True 且只有 1 个团队时，reward 必须是二维的 (1, 1)，
    不能是一维标量！否则后续的张量广播会出错。
    
    错误写法: return (obs, +1.0, done, info)          ← 标量，会报错
    正确写法: return (obs, np.array([+1.0]), done, info)  ← shape=(1,)
    更稳妥:   return (obs, np.array([[+1.0]]), done, info) ← shape=(1,1)
    
    【使用示例 — 子类实现模板】
    ```python
    class MyEnv(BaseEnv):
        def __init__(self, rank):
            super().__init__(rank)
            self.observation_space = spaces.Box(low=0, high=1, shape=(10,))
            self.action_space = spaces.Discrete(4)
            self.n_agents = 5
        
        def step(self, act):
            # act: 各智能体的动作，shape 通常为 (n_agent,) 或 (n_agent, act_dim)
            # ... 执行仿真逻辑 ...
            obs = self._compute_obs()       # shape: (n_agent, 10)
            reward = self._compute_reward()  # shape: (n_agent, 1) 或 (1, 1)
            done = self._check_terminal()    # bool
            info = {'extra': 'data'}         # dict
            return obs, reward, done, info
        
        def reset(self):
            # ... 重置内部状态 ...
            obs = self._compute_obs()        # shape: (n_agent, 10)
            info = {'episode_start': True}   # dict
            return obs, info
    ```
    """

    def __init__(self, rank) -> None:
        """
        初始化环境基类
        
        参数:
            rank (int): 当前环境实例的进程/线程编号。
                        在多进程并行训练中，每个进程持有一个独立的 BaseEnv 子类实例，
                        rank 用于区分它们（例如加载不同的随机种子或地图变体）。
        
        属性说明:
            observation_space: 观测空间的 gym.Space 定义（子类应覆盖）
            action_space: 动作空间的 gym.Space 定义（子类应覆盖）
            rank: 进程编号，从 env_router.py 的 make_parallel_envs() 传入
        """
        self.observation_space = None  # 子类应在 __init__ 中设置为具体的 gym.Space
        self.action_space = None       # 子类应在 __init__ 中设置为具体的 gym.Space
        self.rank = rank               # 进程/线程标识符

    def step(self, act):
        """
        执行单步仿真 —— 核心交互接口
        
        这是强化学习中 Agent ↔ Environment 交互的最关键方法。
        框架在每个仿真帧调用一次：Agent 给出动作 → 环境执行并返回结果。
        
        参数:
            act: 智能体的动作输入
                 - 形状通常为 (n_agent, action_dim) 或 (n_agent,)
                 - 具体格式由各环境的 action_space 决定
                 - 由 multi_team.py 中的算法决策后传入
        
        返回值: 四元组 (obs, reward, done, info)
        
            obs (Tensor): 观测数据
                - shape = (n_agent, *obs_dim)
                - 例如 5 个智能体、每个观测 64 维 → shape=(5, 64)
                - 这是算法下一时刻决策的输入
            
            reward (Tensor): 奖励信号
                - RewardAsUnity=False 时: shape=(n_agent, 1) —— 每个智能体各自奖励
                - RewardAsUnity=True 时:  shape=(n_team, 1)  —— 团队级聚合奖励
                - ⚠️ 单团队 Unity 模式下必须是 (1, 1)，不能是标量!
                
                示例代码（RewardAsUnity + 单团队场景）:
                    >> RewardForTheOnlyTeam = +1
                    >> RewardForAllTeams = np.array([RewardForTheOnlyTeam, ])  # shape=(1,)
                    >> return (ob, RewardForAllTeams, done, info)              # 使用这种形式
            
            done (bool): 回合终止标志
                - True: 当前 episode 结束，框架将调用 reset() 开始新回合
                - False: 继续下一步仿真
                
            info (dict): 附加信息字典
                - 可包含任意调试数据、中间状态、性能指标等
                - 框架不强制要求特定键，但常用 'episode_r' 记录累计奖励
        
        注意事项:
            本方法为抽象方法，子类必须实现。直接调用将抛出 NotImplementedError。
        """
        raise NotImplementedError
        # --- 以下为返回值格式的参考示例（不会被执行，仅作文档用途） ---
        
        # 警告：如果你只有 1 个团队且启用了 RewardAsUnity，
        # 必须确保 reward 的 shape 为 [n_team=1, 1]，即二维数组！
        # 
        # 正确做法示例:
        # >> RewardForTheOnlyTeam = +1                          # 标量奖励值
        # >> RewardForAllTeams = np.array([RewardForTheOnlyTeam, ])  # 转为 shape=(1,) 的一维数组
        # >> return (ob, RewardForAllTeams, done, info)         # ✅ RewardAsUnity 模式的返回方式
        # >> return (ob, RewardForAllAgents, done, info)        # 非 RewardAsUnity 模式的返回方式

    def reset(self):
        """
        重置环境到初始状态 —— 新回合起点
        
        每个 episode 开始时（包括第一次启动和 done=True 之后），
        框架调用此方法将环境恢复到初始配置。
        
        返回值: 二元组 (obs, info)
        
            obs (Tensor): 初始观测
                - shape = (n_agent, *obs_dim)
                - 与 step() 返回的 obs 格式完全一致
                - 这是算法在本回合的第一个决策输入
            
            info (dict): 重置时的附加信息
                - 可包含初始化参数、种子值等
        
        注意事项:
            - 本方法为抽象方法，子类必须实现
            - reset() 应确保环境的内部状态被**完全清零/重新初始化**
            - 多次调用 reset() 应产生相同统计分布的初始状态（除非显式改变种子）
        """
        raise NotImplementedError
        return ob, info  # 参考返回格式



class RawObsArray(object):
    """
    原始观测数组收集器 —— 动态维度探测与高效拼接容器
    
    【解决的问题】
    在 HMP 框架中，某些复杂环境（如 UHMAP）的观测不是简单的固定长度张量，
    而是"异构观测列表"—— 不同类型的传感器数据（雷达、视觉、状态等）
    首先分别收集，最后需要拼接到一起形成完整的 obs 向量。
    
    RawObsArray 提供了两阶段收集策略来优雅地解决这个问题：
    
    ┌─────────────────────────────────────────────────────────────────┐
    │                    两阶段工作流程                                │
    │                                                                  │
    │  阶段一：「探测期」（nosize=True）                                │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  首次运行时，还不知道总观测维度                             │    │
    │  │  → 将每段 buf 用 Python list append 收集                  │    │
    │  │  → get() 时 concatenate 得到完整数组                      │    │
    │  │  → 同时记录总长度到 raw_obs_size[key] 类变量中             │    │
    │  └─────────────────────────────────────────────────────────┘    │
    │                          ↓ 缓存维度后                           │
    │  阶段二：「复用期」（nosize=False）                               │
    │  ┌─────────────────────────────────────────────────────────┐    │
    │  │  后续每次创建实例时，已知总维度                             │    │
    │  │  → 预分配 numpy zeros 数组（精确大小）                    │    │
    │  │  → append() 直接用切片赋值写入（零拷贝式填充）             │    │
    │  │  → 避免 list.append + concatenate 的开销                   │    │
    │  └─────────────────────────────────────────────────────────┘    │
    └─────────────────────────────────────────────────────────────────┘
    
    【典型使用场景 —— UHMAP 环境 reset 流程】
    ```python
    # 在环境的 reset() 方法中:
    raw_obs = RawObsArray(key='uhmap_main')
    
    # 收集各类传感器数据（顺序很重要!）
    raw_obs.append(radar_data)       # 第 1 段
    raw_obs.append(visual_data)      # 第 2 段  
    raw_obs.append(state_data)       # 第 3 段
    # ... 更多段 ...
    
    # 最终获取拼接后的完整观测
    full_obs = raw_obs.get()  # numpy array, shape=(total_dim,)
    ```
    
    【类变量 vs 实例变量的分工】
    ┌─────────────────┬──────────────────────────────────────────────────┐
    │ 变量             │ 类型    │ 作用                                 │
    ├─────────────────┼─────────┼──────────────────────────────────────┤
    │ raw_obs_size    │ 类变量  │ dict, 跨实例缓存各 key 的总维度       │
    │                 │         │ key='default' → 第一次运行自动记录    │
    │                 │         │ 后续同 key 实例直接读取已缓存的维度    │
    ├─────────────────┼─────────┼──────────────────────────────────────┤
    │ guards_group    │ 实例变量│ 存储当前实例的观测数据                 │
    │                 │         │ 探测期为 list, 复用期为 ndarray       │
    ├─────────────────┼─────────┼──────────────────────────────────────┤
    │ nosize          │ 实例变量│ bool, 标记当前是否处于探测期           │
    ├─────────────────┼─────────┼──────────────────────────────────────┤
    │ p               │ 实例变量│ int, 复用期的写入位置指针             │
    └─────────────────┴─────────┴──────────────────────────────────────┘
    """
    
    raw_obs_size = {}   # 【类变量】全局共享的维度缓存字典
                        # key: 字符串标识符（如 'uhmap_main', 'default'）
                        # value: int, 该 key 对应的总观测维度
                        # 一旦某 key 首次完成 get()，其维度就被永久缓存

    def __init__(self, key='default'):
        """
        初始化原始观测收集器
        
        参数:
            key (str): 观测维度的缓存键名，默认 'default'
                      相同 key 的不同实例共享同一个缓存的维度值。
                      使用场景：
                        - 'default': 简单环境，只有一种观测类型
                        - 'uhmap_radar': UHMAP 雷达专用观测
                        - 'uhmap_visual': UHMAP 视觉专用观测
                        - 等等...
        
        初始化逻辑分支:
            如果 key 不在 raw_obs_size 中（首次使用该 key）:
                → 进入「探测模式」(nosize=True)
                → guards_group 初始化为空 list，等待 append 收集数据
            
            如果 key 已存在于 raw_obs_size 中（之前已探测过）:
                → 进入「复用模式」(nosize=False)
                → guards_group 预分配为全零 float32 数组（大小=已知维度）
                → p=0 初始化写入位置指针
        """
        self.key = key
        if self.key not in self.raw_obs_size:
            # === 探测模式：首次使用此 key，维度未知 ===
            self.guards_group = []          # 用 Python list 暂存各段数据
            self.nosize = True              # 标记：尚未确定最终维度
        else:
            # === 复用模式：维度已知，预分配精确大小的数组 ===
            self.guards_group = np.zeros(shape=(self.raw_obs_size[self.key]), dtype=np.float32)
            self.nosize = False             # 标记：维度已确定，可高效写入
            self.p = 0                       # 写入位置指针，初始指向数组开头

    def append(self, buf):
        """
        追加一段观测数据到收集器
        
        参数:
            buf (np.array or list): 待追加的观测片段
                                    可以是 numpy 数组或可转为数组的列表
                                    元素类型应为数值型 (int/float)
        
        行为差异（取决于当前模式）:
        
            ┌──────────────────────────────────────────────────────────┐
            │ 探测模式 (nosize=True)                                   │
            │   → 将 buf 作为元素 append 到 guards_group list          │
            │   → 不做任何拷贝优化（反正之后要 concatenate）           │
            │   → 多次 append 后 list = [buf1, buf2, buf3, ...]        │
            ├──────────────────────────────────────────────────────────┤
            │ 复用模式 (nosize=False)                                  │
            │   → 将 buf 的内容切片复制到 guards_group[p:p+L]         │
            │   → p 指针后移 L 位（L = len(buf)）                     │
            │   → 高效的内存直接写入，无额外分配                       │
            └──────────────────────────────────────────────────────────┘
        
        ⚠️ 重要约束：
        各次 append 的 buf 总长度之和不能超过 raw_obs_size[key]！
        否则复用模式下会触发 IndexError（数组越界）。
        这要求调用者保证每次 reset() 时 append 的段序列完全一致。
        """
        if self.nosize:
            # 探测模式：list.append 暂存
            self.guards_group.append(buf)
        else:
            # 复用模式：numpy 切片赋值（零拷贝式批量写入）
            L = len(buf)
            self.guards_group[self.p:self.p+L] = buf[:]   # 将 buf 内容写入 [p, p+L) 区间
            self.p += L                                     # 指针前进

    def get(self):
        """
        获取完整的拼接后观测数组
        
        返回值:
            np.ndarray: 完整的观测向量，dtype=float32
                       shape = (total_dimension,), total_dimension 为所有 append 的 buf 长度之和
        
        行为差异:
            探测模式 (nosize=True):
                1. 将 guards_group list 中的所有段 np.concatenate 为一个大数组
                2. 将结果长度记录到 raw_obs_size[self.key]（永久缓存！）
                3. 返回拼接后的数组
                
                ⚠️ 副作用：本次 get() 后，该 key 的维度就被"锁定"了。
                   下一次创建同 key 的 RawObsArray 实例时会进入复用模式。
            
            复用模式 (nosize=False):
                直接返回已填充好的 guards_group 数组（无需任何拼接操作）
        """
        if self.nosize:
            # 探测模式：首次拼接，并缓存维度供后续实例使用
            self.guards_group = np.concatenate(self.guards_group)
            self.raw_obs_size[self.key] = len(self.guards_group)  # 🔒 缓存维度！
        return self.guards_group

    def get_group_size(self):
        """
        获取当前收集器的数据长度
        
        返回值:
            int: 当前已收集数据的总长度
                探测模式: list 的元素个数（append 次数，非总元素数）
                复用模式: 预分配数组的大小（即 raw_obs_size[key]）
        """
        return len(self.guards_group)

    def get_raw_obs_size(self):
        """
        获取指定 key 的已缓存观测维度
        
        返回值:
            int: 该 key 对应的原始观测总维度
        
        异常:
            AssertionError: 如果该 key 尚未完成过 get()（维度尚未被探测/缓存）
                            这通常表示调用顺序错误——在首次 reset() 完成之前就查询了维度
        """
        assert self.key in self.raw_obs_size
        return self.raw_obs_size[self.key]
