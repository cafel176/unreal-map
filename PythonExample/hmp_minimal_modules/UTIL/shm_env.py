"""
shm_env.py —— 共享内存环境包装器 / 多进程并行环境池
=====================================================

【模块概览】
本文件是 HMP 框架中连接「Python 主进程」与「多进程仿真环境」的关键桥梁。
它提供两个核心类：

  1) EnvWithRay（子进程侧）—— 每个工作进程中运行的环境包装器
     负责管理单个环境实例的生命周期，处理 step/reset/自动重置等逻辑

  2) SuperpoolEnv（主进程侧）—— 多环境的统一接口
     将分布在多个进程中的 N 个环境封装为一个统一的 step()/reset() 接口，
     对上层调用者完全透明地隐藏了多进程通信的复杂性

【在 HMP 架构中的位置】
┌─────────────────────────────────────────────────────────────────────┐
│                        task_runner.py (主线程)                       │
│                                                                     │
│   envs = SuperpoolEnv(process_pool, env_args_dict_list)  ◀── 本文件 │
│                                                                     │
│   # 训练循环中调用：                                                │
│   obs, rews, dones, infos = envs.step(actions)    ← 统一接口        │
│   obs, infos = envs.reset()                       ← 统一接口        │
│                                                                     │
│   ┌─────────────┐  ┌─────────────┐  ┌─────────────┐               │
│   │ Worker Proc 0│  │ Worker Proc 1│  │ Worker Proc N│              │
│   │ EnvWithRay   │  │ EnvWithRay   │  │ EnvWithRay   │             │
│   │ ┌──────────┐ │  │ ┌──────────┐ │  │ ┌──────────┐ │            │
│   │ │UhmapEnv_0 │ │  │ │UhmapEnv_1 │ │  │ │UhmapEnv_N │ │           │
│   │ └──────────┘ │  │ └──────────┘ │  │ └──────────┘ │            │
│   └──────┬───────┘  └──────┬───────┘  └──────┬───────┘            │
│          │                 │                │                      │
│          └────────────────┼────────────────┘                      │
│                           ▼                                       │
│                  SmartPool (共享内存/管道通信层)                     │
│                   shm_pool.pyx / win_pool.py                       │
└─────────────────────────────────────────────────────────────────────┘

【核心设计模式 — 远程代理/命令分发】

SuperpoolEnv 通过 SmartPool 的两个核心 API 与子进程交互：
  - add_target(): 在每个子进程中创建一个命名对象（如 name='env' 的 EnvWithRay 实例）
  - exec_target(): 在所有子进程中远程调用指定对象的方法，并收集返回值

这种设计使得主进程可以像操作本地对象一样操作分布式环境。

【命名历史说明】
类名中的 "Ray" 是历史遗留——最初基于 Ray 框架实现远程调用。
后来被作者自研的 shm/pipe 方案取代（性能远优于 Ray），但类名保留未改。
注释中也提到："we don't use it any more despite the class name"。
"""

import numpy as np
import time

from MISSION.env_router import make_env_function
"""make_env_function: 环境工厂函数，根据 env_name+rank 创建具体的环境实例"""

from UTIL.colorful import print亮红
"""print亮红: 红色高亮打印工具，用于输出错误/警告信息"""


# =============================================================================
# 辅助工具：快速 numpy 数组构造
# =============================================================================
N = lambda x: np.array(x)
"""
快捷函数：将输入 x 转换为 numpy 数组
用于在需要数组字面量时简化书写

示例:
    N([1,2,3]) → np.array([1,2,3])
"""

# =============================================================================
# SmartPool API 使用说明（供参考）
# =============================================================================
# SuperPool.add_target: 
#     在每个工作进程内部，初始化一个指定类的实例对象
#     示例:
#     self.SuperPool.add_target(name='env', lam=EnvWithRay, args_list=env_args_dict_list)
#
# SuperPool.exec_target:
#     在每个工作进程中，让指定名称的对象调用其方法，并收集返回结果
#     示例:
#     self.SuperPool.exec_target(name='env', dowhat='step', args_list=actions)
#     self.SuperPool.exec_target(name='env', dowhat='reset')


# =============================================================================
# 子进程侧：单环境包装器
# =============================================================================
# ⚠️ 重要：这个类的实例在每个子进程（Worker Process）内部独立运行！
# 它不是在主进程中运行的。主进程通过 SmartPool 远程调用其方法。
#
# 性能对比说明：
# Ray is much slower compare to our shm/pipe solution,
# we don't use it any more despite the class name
# （Ray 比我们的共享内存/管道方案慢很多，尽管保留了类名但不再使用 Ray）
class EnvWithRay(object):
    """
    单环境包装器 —— 运行在每个子进程内部，管理一个环境实例
    
    【职责】
    1. 环境初始化：通过 make_env_function 工厂创建具体的环境实例
    2. Step 包装：处理 NaN 动作（暂停）、自动 reset、obs-echo 保存等增强逻辑
    3. Reset/Sleep/Render 代理：将调用转发给底层真实环境
    
    【关键特性 — 自动 Reset 机制】
    当 env.step() 返回 done=True 时，本类会**自动**执行 reset()，
    并将 terminal obs 保存在 info['obs-echo'] 中供 RNN 等需要终态观测的算法使用。
    这使得上层的 task_runner 不需要手动管理 episode 边界。
    
    【关键特性 — Echo 回显机制】
    每次正常 step 后，保存 (ob, reward, done, info) 到 self.echo。
    当收到 NaN 动作（表示"暂停此环境"）时，直接返回上一次的 echo 结果，
    避免对已暂停的环境执行无效的 step 操作。
    
    【生命周期】
    ┌────────────────────────────────────────────────────────────┐
    │  子进程启动                                                  │
    │      ↓                                                      │
    │  SmartPool 调用 __init__(env_args_dict)                    │
    │      ↓                                                      │
    │  make_env_function(env_name, rank) → 创建真实环境            │
    │      ↓                                                      │
    │  [循环] exec_target('step', act) → step() → 返回结果        │
    │         [如果 done=True] → 自动 reset()                     │
    │      ↓                                                      │
    │  exec_target('sleep') → sleep() → 清理资源                  │
    │      ↓                                                      │
    │  __del__() → del self.env → 环境析构                         │
    └────────────────────────────────────────────────────────────┘
    """

    def __init__(self, env_args_dict):
        """
        初始化子进程内的环境实例
        
        参数:
            env_args_dict (dict): 环境参数字典，包含以下关键字段：
                - env_name (str): 环境标识符（如 'uhmap'）
                - proc_index (int): 进程编号（训练为正数 i，测试为负数 -(i+1)）
                - marker (str): 环境标记（'' 或 'test'）
        
        初始化流程:
        1. 从字典提取 env_name 和 proc_index
        2. 调用 make_env_function() 获取环境工厂闭包
        3. 执行工厂闭包创建真实的 BaseEnv 子类实例
        4. 缓存 observation_space 和 action_space（供主进程查询用）
        5. 初始化 echo 为 None（尚未有有效回显数据）
        """
        env_name = env_args_dict['env_name']
        proc_index = env_args_dict['proc_index']
        
        # 调用工厂函数获取环境创建闭包，然后立即执行以创建实例
        env_init_fn = make_env_function(env_name=env_name, rank=proc_index)
        self.env = env_init_fn()
        # 此时环境已经完全初始化（对于 UHMP 环境，UE4 进程也已启动并完成 TCP 握手）
        
        # 缓存空间定义（供 get_obs_space/get_act_space 查询）
        self.observation_space = self.env.observation_space
        self.action_space = self.env.action_space
        
        # echo 缓存：存储最近一次 step 的完整返回结果
        # 初始为 None，第一次 step 前如果收到 NaN 动作会触发 assert
        self.echo = None

    def __del__(self):
        """
        析构函数 —— 清理环境资源
        
        当子进程结束或对象被垃圾回收时自动调用。
        显式删除底层环境实例，确保 UE4 子进程等外部资源被正确释放。
        """
        # print亮红('[shm_env.py] exec EnvWithRay exit')
        if hasattr(self,'env'): 
            del self.env

    def step(self, act):
        """
        执行一步仿真（含自动重置和暂停处理）
        
        这是整个框架中被最频繁调用的方法之一——每个训练步都会对所有环境调用一次。
        
        参数:
            act (np.ndarray): 当前环境的动作输入
            
        返回值:
            tuple: (ob, reward, done, info) — 标准 RL 四元组
        
        【完整的 step 处理流程】
        
        ┌────────────────────────────────────────────────────────────┐
        │  1. NaN 检测（环境暂停机制）                                │
        │     如果动作包含 NaN → 直接返回上次 echo（跳过本次 step）  │
        ├────────────────────────────────────────────────────────────┤
        │  2. 调用底层 env.step(act)                                 │
        │     获取原始的四元组 (ob, reward, done, info)              │
        ├────────────────────────────────────────────────────────────┤
        │  3. 类型安全转换                                          │
        │     如果 ob 是 list → 强制转为 np.array (object dtype)      │
        ├────────────────────────────────────────────────────────────┤
        │  4. Done 处理 & 自动 Reset                                 │
        │     如果 done=True:                                        │
        │       a. 保存 terminal obs 到 info['obs-echo']            │
        │       b. 自动调用 env.reset() 开启新回合                   │
        │       c. 合并 reset 返回的 info                            │
        ├────────────────────────────────────────────────────────────┤
        │  5. Echo 更新                                             │
        │     将本次结果存入 self.echo 供下次可能的暂停使用           │
        ├────────────────────────────────────────────────────────────┤
        │  6. 返回四元组                                            │
        └────────────────────────────────────────────────────────────┘
        
        【NaN 动作的语义】
        当上层逻辑希望"暂停某个环境但不终止它"时，会传入包含 NaN 的动作。
        典型使用场景：
        - 测试阶段某些环境不需要继续运行
        - 动态调整并行环境数量时的优雅降级
        
        【obs-echo 的用途】
        info['obs-echo'] 保存了 done=True 那一步的 terminal observation（终态观测）。
        这对于以下算法至关重要：
        - PPO/GAE：需要终态 value 来计算 bootstrap estimate
        - RNN/LSTM：需要终态 hidden state 来正确处理 episode 边界
        - Q-Learning：需要终态 obs 来计算 TD target
        
        【reset 返回值的兼容性处理】
        不同环境的 reset() 返回格式可能不同：
        - 大多数: ob (单一观测)
        - 部分(如 StarCraft): (ob, info_reset) 元组
        本方法统一处理这两种情况。
        """
        # ======== Phase 1: NaN 检测 — 环境暂停机制 ========
        if np.isnan(act).any(): 
            # 动作包含 NaN → 环境被要求暂停
            # 直接返回上一次的有效结果（echo），不执行实际 step
            assert self.echo is not None, "首次 step 前不能收到 NaN 动作"
            return self.echo

        # ======== Phase 2: 调用底层环境的 step 方法 ========
        ob, reward, done, info = self.env.step(act)
        
        # ======== Phase 3: 类型安全转换 ========
        if isinstance(ob, list): 
            print('warning, ob is list, which is low-efficient')
            ob = np.array(ob, dtype=obj)
        
        # ======== Phase 4: Done 处理 & 自动 Reset ========
        if np.any(done):
            # --- 4a. 保存 terminal obs ---
            # 将终态观测存入 info 字典，键名为 'obs-echo'
            if info is None:
                info = {'obs-echo': ob}
            else:
                assert isinstance(info, dict), ('oh? info is not dictionary? did not expect that...')
                info.update({'obs-echo': ob.copy()})
            
            # --- 4b. 自动 reset 环境，开启新回合 ---
            ob = self.env.reset()
            
            # --- 4c. 处理不同格式的 reset 返回值 ---
            if isinstance(ob, tuple):
                # StarCraft 等环境的 reset() 返回 (ob, info_reset) 元组
                ob, info_reset = ob
                # 合并 reset 时产生的额外信息到已有 info 中
                info = self.dict_update(info, info_reset)

        # ======== Phase 5: Echo 更新 ========
        # 无论是否发生 done，都保存本次结果作为下次的潜在回显
        self.echo = [ob, reward, done, info]
        
        # ======== Phase 6: 返回四元组给主进程 ========
        return (ob, reward, done, info)

    def dict_update(self, info, info_reset):
        """
        合并 reset 信息到已有的 info 字典中（处理键冲突）
        
        【问题场景】
        当 done 触发自动 reset 时，info 字典中可能已经有一些信息（如 obs-echo、reward 等），
        而 reset() 也返回了自己的 info_reset（可能包含新的键）。
        如果两边有相同的键，直接 update 会覆盖掉原有信息。
        
        【解决方案】
        对冲突的键，先将原有值重命名为 '{key}-echo'（保留历史），再写入新值。
        
        示例:
            info = {'episode_r': 10.0, 'obs-echo': ...}
            info_reset = {'episode_r': 0.0, 'new_key': 'val'}
            
            → 冲突检测: 'episode_r' 同时存在于两者
            → 重命名: info['episode_r-echo'] = info.pop('episode_r')  # 旧值存为 echo
            → 合并: info.update(info_reset)  # 新值覆盖
            → 最终: {'episode_r': 0.0, 'episode_r-echo': 10.0, 'obs-echo': ..., 'new_key': 'val'}
        
        参数:
            info (dict): 已有的信息字典（来自 done 处理步骤）
            info_reset (dict): reset 返回的新信息字典
        
        返回值:
            dict: 合并后的信息字典
        """
        for key in info_reset:
            if key in info: 
                # 键冲突：将原值保存为 '{key}-echo'
                info[key+'-echo'] = info.pop(key)
        info.update(info_reset)
        return info

    def reset(self):
        """代理调用底层环境的 reset() 方法"""
        return self.env.reset()

    def sleep(self):
        """代理调用底层环境的 sleep() 方法（终止/休眠环境）"""
        return self.env.sleep()

    def render(self):
        """代理调用底层环境的 render() 方法（渲染画面）"""
        return self.env.render()

    def close(self):
        """关闭环境（当前为空操作，保留接口兼容性）"""
        return None

    def get_act_space(self):
        """获取动作空间定义（用于主进程查询空间信息）"""
        return self.action_space

    def get_obs_space(self):
        """获取观测空间定义（用于主进程查询空间信息）"""
        return self.observation_space

    def get_act_space_str(self):
        """
        获取动作空间的字符串表示（跨进程安全版本）
        
        为什么需要字符串版本？gym.Space 对象包含 Python 对象引用，
        无法通过 pickle/shm 安全地在进程间传递。转为字符串后可安全传输。
        """
        return str(self.action_space)

    def get_obs_space_str(self):
        """
        获取观测空间的字符串表示（跨进程安全版本）
        参见 get_act_space_str() 的说明。
        """
        return str(self.observation_space)



# =============================================================================
# 主进程侧：多环境统一接口
# =============================================================================
# ⚠️ 重要：这个类的实例只在主进程中运行！
# 它通过 SmartPool 远程调度各子进程中的 EnvWithRay 实例。
class SuperpoolEnv(object):
    """
    共享内存/管道环境池 —— 多进程并行环境的统一接口
    
    【职责】
    本类是 task_runner.py 与实际仿真环境之间的唯一交互点。
    它将分布在 N 个子进程中的 N 个环境实例，封装为一个统一的、
    类似于 gym.VectorEnv 的接口（step/reset/sleep）。
    
    上层调用者完全不需要知道：
    - 环境实际运行在不同的进程中
    - 进程间通信是通过共享内存还是管道
    - 底层的 step/reset 是如何被序列化和分发的
    
    【与 gym.VectorEnv 的对比】
    ┌──────────────────┬─────────────────────┬──────────────────────────┐
    │ 特性              │ gym.VectorEnv       │ SuperpoolEnv (本类)      │
    ├──────────────────┼─────────────────────┼──────────────────────────┤
    │ 进程模型          │ 同一进程内多线程     │ 多进程（真并行）          │
    │ 通信方式          │ 函数调用             │ SmartPool (shm/pipe)     │
    │ GIL 限制          │ 受限（Python GIL）   │ 不受限（真正并行）        │
    │ 适用场景          │ 轻量级快速环境       │ 重量级仿真（UHMAP/UE4）  │
    │ 数据传输效率      │ 内存拷贝            │ 共享内存零拷贝（Linux）  │
    └──────────────────┴─────────────────────┴──────────────────────────┘
    
    【API 设计原则】
    输入输出全部使用 numpy 数组：
    - step(actions): actions 是 (n_envs, ...) 数组 → 返回 4 个 (n_envs, ...) 数组
    - reset(): 无参数 → 返回 obs 和 info 数组
    
    这种设计使得 task_runner 可以直接对返回结果进行向量化运算。
    
    【使用方式示例（task_runner.py 中）】
    ```python
    from UTIL.shm_env import SuperpoolEnv
    
    # 创建（在 main.py 中一次性完成）
    envs = SuperpoolEnv(process_pool, env_args_dict_list)
    
    # 在训练循环中使用
    for step_i in range(max_steps):
        actions = algorithm.decide(obs)           # (n_envs, n_agents, act_dim)
        obs, rewards, dones, infos = envs.step(actions)  # 各 shape=(n_envs, ...)
        if any(dones):
            obs, infos = envs.reset()            # 只重置 done 的环境
    ```
    """
    
    def __init__(self, process_pool, env_args_dict_list, spaces=None):
        """
        初始化环境池 —— 在各子进程中创建环境实例
        
        【初始化流程图】
        ┌────────────────────────────────────────────────────────────┐
        │  1. 保存 SmartPool 引用和环境参数列表                       │
        │  2. 从参数列表推断 marker（训练/测试标识）                  │
        │  3. 构造唯一的对象名（'env' + marker）                     │
        │  4. 调用 SuperPool.add_target():                          │
        │     → 在每个子进程中创建 EnvWithRay 实例                   │
        │     → 每个 EnvWithRay 内部创建真实的 BaseEnv 子类实例      │
        │  5. 获取空间定义（observation_space, action_space）         │
        │     → 优先尝试直接传输 Space 对象                           │
        │     → 若失败则回退到字符串传输                             │
        └────────────────────────────────────────────────────────────┘
        
        参数:
            process_pool (SmartPool): SmartPool 进程池实例
                                      来自 main.py 中的 pool = SmartPool(...)
            env_args_dict_list (list of tuples): 环境参数元组列表
                长度 = num_threads（并行环境数量）
                每个元素是 ({env_name, proc_index, marker}, ) 单元素元组
                由 make_parallel_envs() 构建
            spaces (dict or None): 可选的预定义空间配置（当前未使用）
            
        属性说明:
            SuperPool: SmartPool 引用，用于后续的 exec_target 调用
            num_envs: 环境总数（等于 num_threads）
            env_name_marker: 环境标记（'' 或 'test'）
            env: 注册到 SmartPool 的目标对象名称（如 'env' 或 'envtest'）
            observation_space: 观测空间定义
            action_space: 动作空间定义
            
        【add_target 的内部过程】
        当调用 SuperPool.add_target(name='env', lam=EnvWithRay, args_list=list) 时：
        1. SmartPool 将 EnvWithRay 类和 args_list 序列化
        2. 发送到每个工作子进程
        3. 每个子进程反序列化后，对自己的那一份 args_list[idx] 调用 EnvWithRay.__init__
        4. 之后该对象可以通过 name='env' 被 exec_target 远程调用
        """
        self.SuperPool = process_pool
        self.num_envs = len(env_args_dict_list)
        
        # 从第一个环境的参数中提取 marker 标识
        # marker 用于区分同一类型的不同用途环境（训练 vs 测试）
        self.env_name_marker = env_args_dict_list[0][0]['marker']
        
        # 构建唯一的目标对象名（避免训练和测试环境注册名冲突）
        self.env = 'env' + self.env_name_marker  
        # 例如: marker='' → name='env'; marker='test' → name='envtest'

        # ★★★ 核心操作：在所有子进程中创建 EnvWithRay 实例 ★★★
        self.SuperPool.add_target(
            name=self.env,           # 目标对象的注册名称
            lam=EnvWithRay,          # 要实例化的类
            args_list=env_args_dict_list  # 每个子进程得到的参数（按索引分配）
        )
        
        # 获取空间定义（从任意一个子进程查询即可，因为所有环境同构）
        try:
            # 首选：尝试直接传输 gym.Space 对象（部分 Space 可 pickle 序列化）
            self.observation_space = self.SuperPool.exec_target(
                name=self.env, dowhat='get_obs_space'
            )[0]  # 取第 0 个进程的结果
            self.action_space = self.SuperPool.exec_target(
                name=self.env, dowhat='get_act_space'
            )[0]
        except:
            # 回退：Space 对象无法跨进程传输（通常因为含有 lambda/closure 引用）
            # 改用字符串形式传输（仅保留结构信息，不完全等同于原 Space 对象）
            print亮红('Gym Space is unable to transfer between processes, using string instead')
            self.observation_space = self.SuperPool.exec_target(
                name=self.env, dowhat='get_obs_space_str'
            )[0]
            self.action_space = self.SuperPool.exec_target(
                name=self.env, dowhat='get_act_space_str'
            )[0]
        return

    def get_space(self):
        """
        获取环境的空间定义字典
        
        返回值:
            dict: {
                'obs_space': observation_space,  # 观测空间
                'act_space': action_space        # 动作空间
            }
        """
        return {'obs_space': self.observation_space, 'act_space': self.action_space}

    def step(self, actions):
        """
        并行执行所有环境的一步仿真
        
        【功能说明】
        将动作列表分发到各个子进程，每个进程对自己管理的环境执行 step()，
        然后收集所有结果并堆叠为统一的 numpy 数组。
        
        参数:
            actions (list of np.ndarray): 各环境的动作列表
                                         length = num_envs
                                         每个元素的 shape 取决于环境的具体格式
                                         通常为 (n_agent, action_dim) 或类似
        
        返回值: 四元组 (obs, rews, dones, infos)
            obs (np.ndarray): shape=(num_envs, *obs_dim) 所有环境的观测堆叠
            rews (np.ndarray): shape=(num_envs, *rew_dim) 所有环境的奖励堆叠
            dones (np.ndarray): shape=(num_envs,) 所有环境的完成标志堆叠
            infos (np.ndarray/tuple): shape=(num_envs,) 所有环境的附加信息堆叠
            
        【内部执行流程】
        ┌────────────────────────────────────────────────────────────┐
        │  1. SuperPool.exec_target(                                │
        │       name='env', dowhat='step', args_list=actions        │
        │     )                                                     │
        │     → 将 actions[i] 发送给第 i 个子进程                   │
        │     → 第 i 个子进程调用 EnvWithRay.step(actions[i])       │
        │     → 收集所有返回的 (ob, rew, done, info) 元组           │
        │                                                             │
        │  2. 解包结果: zip(*results) → 分离为 4 个列表             │
        │                                                             │
        │  3. np.stack(): 将 4 个列表分别堆叠为数组                   │
        │                                                             │
        │  4. 返回堆叠后的四元组                                     │
        └────────────────────────────────────────────────────────────┘
        
        【关于 ENV_PAUSE（已注释掉的暂停机制）】
        原设计中支持通过发送 NaN 动作来暂停特定环境：
        ```python
        # ENV_PAUSE = [np.isnan(thread_act).any() for thread_act in actions]
        # if any(ENV_PAUSE):
        #     # 有环境被暂停 → 使用特殊处理路径
        # else:
        #     # 全部正常运行 → stack 返回
        ```
        该功能目前已被禁用（注释掉），所有环境统一走 np.stack 路径。
        
        【异常处理】
        如果 np.stack 失败（通常是因为不同环境返回的 obs/rew 形状不一致），
        会触发 assert False 并打印详细信息用于调试。
        """
        # ENV_PAUSE = [np.isnan(thread_act).any() for thread_act in actions]
        
        # ★ 核心：远程调用所有子进程的 step 方法
        results = self.SuperPool.exec_target(
            name=self.env,       # 目标对象名
            dowhat='step',       # 要调用的方法名
            args_list=actions    # 每个子进程收到的参数
        )
        
        # 解包：将 [(ob0,r0,d0,i0), (ob1,r1,d1,i1), ...] 转为 4 个独立列表
        obs, rews, dones, infos = zip(*results)

        # 堆叠为 numpy 数组（向量化友好）
        # if any(ENV_PAUSE):
        #     assert not all(ENV_PAUSE)
        #     return self.stack(ENV_PAUSE, obs, rews, dones, infos)
        # else:
        try:
            return np.stack(obs), np.stack(rews), np.stack(dones), np.stack(infos)
        except:
            # 堆叠失败：可能是不同环境返回的数据形状不一致
            assert False, ('unalign! ', obs, rews, dones)


    def reset(self):
        """
        并行重置所有环境
        
        【功能说明】
        向所有子进程发送 reset 命令，收集初始观测。
        支持两种返回格式的自适应处理：
        - 格式 A: reset() 只返回 ob → stack 为单一数组
        - 格式 B: reset() 返回 (ob, info) 元组 → 分别 stack 后返回双元组
        
        返回值:
            格式 A: np.ndarray, shape=(num_envs, *obs_dim) — 仅观测数组
            格式 B: tuple of (np.ndarray, np.ndarray) — (观测数组, 信息数组)
            
        注意：大多数 UHMAP 环境使用格式 B（reset 返回 (ob, info) 元组）。
        """
        results = self.SuperPool.exec_target(name=self.env, dowhat='reset')
        
        # 检测返回值格式
        if isinstance(results[0], tuple):
            # 格式 B: (ob, info) 元组
            obs, infos = zip(*results)
            return np.stack(obs), np.stack(infos)
        else:
            # 格式 A: 仅 ob
            return np.stack(results)

    def sleep(self):
        """
        让所有环境进入休眠状态
        
        向所有子进程发送 sleep 命令，使它们各自调用 env.sleep()，
        从而终止底层的 UE4 进程或释放其他资源。
        
        用于测试结束后清理资源，或在运行过程中动态减少并行数。
        """
        self.SuperPool.exec_target(name=self.env, dowhat='sleep')
