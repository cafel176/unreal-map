"""
env_router.py —— 环境路由器 / 环境工厂模块
============================================

【核心职责】
本模块是 HMP 框架的「环境注册与分发中心」，负责根据 GlobalConfig.env_name 配置项，
在运行时动态加载对应的环境实现，并完成以下工作：

    1) ScenarioConfig 加载：从目标模块中导入该环境的全局配置类
    2) Env 工厂函数生成：返回一个 lambda，调用时创建指定 rank 的单实例环境
    3) 并行环境池构建：通过 SuperpoolEnv 将多进程环境封装为统一接口

【设计模式】—— 工厂方法 + 服务定位器 + 插件架构
┌─────────────────────────────────────────────────────────────────┐
│                        调用链路图                                 │
│                                                                  │
│   config.yaml (env_name: "uhmap")                                │
│        │                                                         │
│        ▼                                                         │
│   ┌──────────────┐     ┌──────────────────┐                     │
│   │ load_Scenario│────▶│ importlib 动态导入 │──▶ GlobalConfig.  │
│   │ Config()     │     │ 目标模块           │   ScenarioConfig   │
│   └──────────────┘     └──────────────────┘                     │
│        │                                                         │
│        ▼                                                         │
│   ┌──────────────────┐     ┌──────────────────┐                 │
│   │ make_env_function│────▶│ 返回 lambda:      │                 │
│   │ (name, rank)     │     │ env_init(name, r) │                 │
│   └──────────────────┘     └──────────────────┘                 │
│        │                                                         │
│        ▼                                                         │
│   ┌──────────────────────────────────────────┐                  │
│   │ make_parallel_envs(process_pool, marker) │                  │
│   │   ├─ 特殊环境预处理 (DLL/Cython/Docker)  │                  │
│   │   └─ SuperpoolEnv(池, 参数列表)          │                  │
│   └──────────────────────────────────────────┘                  │
│        │                                                         │
│        ▼                                                         │
│   envs （统一的 step/reset/act 接口）                             │
└─────────────────────────────────────────────────────────────────┘

【支持的环境列表】
| 环境键名              | 说明                          | 特殊依赖            |
|----------------------|------------------------------|---------------------|
| uhmap                | UHMAP 军事仿真（主项目）       | Cython 编译         |
| collective_assult    | 集体突击（标准版）             | 无                  |
| dca_multiteam        | DCA 多团队                    | Cython 编译         |
| collective_assult_debug| 集体突击调试版               | Cython 编译         |
| air_fight            | 空战模拟                      | pyarmor DLL 加载    |
| bvr                 | BVR（超视距空战）             | Docker-in-Docker    |
| native_gym           | 原生 Gym 环境（支持子场景）    | '->' 子场景分隔符    |
| starcraft2 / sc2     | 星际争霸2                      | PySC2              |
| unity_game           | Unity 游戏环境                | Unity ML-Agents     |
| sr_tasks->*          | SR 任务系列（cargo等）         | '->' 子场景分隔符    |
| mathgame             | 数学游戏                       | 无                  |
"""

# =============================================================================
# 场景配置类（ScenarioConfig）的导入路径映射表
# =============================================================================
# 【作用】
# 每个 env_name 对应一个二元组：(Python 模块导入路径, ScenarioConfig 类名)
#
# 【使用时机】
# 在 main.py 启动时，由 load_ScenarioConfig() 函数读取此表，
# 通过 importlib 动态导入目标模块中的 ScenarioConfig 类，
# 并挂载到 GlobalConfig.ScenarioConfig 上供全局访问。
#
# 【ScenarioConfig 是什么？】
# ScenarioConfig 是每个环境自定义的配置数据类，通常包含：
#   - n_agents: 智能体数量
#   - space_obs / space_act: 观测空间和动作空间的 gym.Space 定义
#   - 其他环境特有参数（如地图大小、奖励权重等）
#
import_path_ref = {
    # ---- UHMAP 军事仿真系列 ----
    "collective_assult": ("MISSION.collective_assult.collective_assult_parallel_run",          'ScenarioConfig'),       # 集体突击（标准版）
    "dca_multiteam": ("MISSION.dca_multiteam.collective_assult_parallel_run",                   'ScenarioConfig'),       # DCA 多团队协同
    "collective_assult_debug": ("MISSION.collective_assult_debug.collective_assult_parallel_run", 'ScenarioConfig'),    # 集体突击调试版（含额外日志）

    # ---- 空战模拟系列 ----
    "air_fight": ("MISSION.air_fight.environment.air_fight_compat",                            'ScenarioConfig'),       # 近距空战格斗

    # ---- 原生 Gym 兼容系列 ----
    "native_gym": ("MISSION.native_gym.native_gym_config",                                     'ScenarioConfig'),       # 标准 OpenAI Gym 接口封装

    # ---- 星际争霸2 系列 ----
    "starcraft2": ("MISSION.starcraft.sc2_env_wrapper",                                        'ScenarioConfig'),       # SC2 完整版键名
    "sc2": ("MISSION.starcraft.sc2_env_wrapper",                                               'ScenarioConfig'),       # SC2 简写键名

    # ---- Unity 游戏系列 ----
    "unity_game": ("MISSION.unity_game.unity_game_wrapper",                                    'ScenarioConfig'),       # Unity ML-Agents 接口

    # ---- SR 任务系列（支持子场景，用 '->' 分隔） ----
    "sr_tasks->cargo": ("MISSION.sr_tasks.multiagent.scenarios.cargo",                         'ScenarioConfig'),       # SR-货物运输任务
    "sr_tasks->hunter_invader": ("MISSION.sr_tasks.multiagent.scenarios.hunter_invader",       'ScenarioConfig'),       # SR-猎人入侵者任务
    "sr_tasks->hunter_invader3d": ("MISSION.sr_tasks.multiagent.scenarios.hunter_invader3d",   'ScenarioConfig'),       # SR-3D猎人入侵者
    "sr_tasks->hunter_invader3d_v2": ("MISSION.sr_tasks.multiagent.scenarios.hunter_invader3d_v2",'ScenarioConfig'),    # SR-3D猎人入侵者v2

    # ---- BVR 超视距空战 ----
    "bvr": ("MISSION.bvr_sim.init_env",                                                        'ScenarioConfig'),       # Beyond Visual Range 空战

    # ---- 数学游戏（测试用简单环境） ----
    "mathgame": ("MISSION.math_game.env",                                                      'ScenarioConfig'),       # 数学运算游戏

    # ---- UHMAP 主环境 ----
    "uhmap": ("MISSION.uhmap.uhmap_env_wrapper",                                               'ScenarioConfig'),       # UHMAP 军事仿真主环境
}

# =============================================================================
# 环境初始化函数（Env Init Function）的导入路径映射表
# =============================================================================
# 【作用】
# 每个 env_name 对应一个二元组：(Python 模块导入路径, 环境创建函数名)
#
# 【与 import_path_ref 的区别】
# - import_path_ref → 导入的是「配置类」ScenarioConfig（描述环境参数）
# - env_init_function_ref → 导入的是「工厂函数」make_xxx_env（负责实际创建环境实例）
#
# 【调用方式】
# make_env_function() 读取此表，获取工厂函数后，将其包装为 lambda(env_name, rank)
# 该 lambda 被 SmartPool/SuperpoolEnv 在各子进程中调用，以创建独立的环境实例。
#
# 【注意】sr_tasks 系列的 key 不带 -> 后缀，因为所有子场景共用同一个 sr_tasks_env 工厂函数
#
env_init_function_ref = {
    # ---- 集体突击系列：共享同一工厂函数 ----
    "collective_assult": ("MISSION.collective_assult.collective_assult_parallel_run",          'make_collective_assult_env'),
    "dca_multiteam": ("MISSION.dca_multiteam.collective_assult_parallel_run",                  'make_collective_assult_env'),
    "collective_assult_debug": ("MISSION.collective_assult_debug.collective_assult_parallel_run", 'make_collective_assult_env'),

    # ---- 空战 ----
    "air_fight": ("MISSION.air_fight.environment.air_fight_compat",                            'make_air_fight_env'),

    # ---- 原生 Gym ----
    "native_gym": ("MISSION.native_gym.native_gym_config",                                     'env_init_function'),

    # ---- 星际争霸2 ----
    "starcraft2": ("MISSION.starcraft.sc2_env_wrapper",                                        'make_sc2_env'),
    "sc2": ("MISSION.starcraft.sc2_env_wrapper",                                               'make_sc2_env'),

    # ---- Unity 游戏 ----
    "unity_game": ("MISSION.unity_game.unity_game_wrapper",                                    'make_env'),

    # ---- SR 任务系列：所有子场景共用同一个入口函数 ----
    "sr_tasks": ("MISSION.sr_tasks.multiagent.scenario",                                       'sr_tasks_env'),

    # ---- BVR 超视距空战 ----
    "bvr": ("MISSION.bvr_sim.init_env",                                                        'make_bvr_env'),

    # ---- 数学游戏 ----
    "mathgame": ("MISSION.math_game.env",                                                      'make_math_env'),

    # ---- UHMAP 主环境 ----
    "uhmap": ("MISSION.uhmap.uhmap_env_wrapper",                                               'make_uhmap_env'),
}


##################################################################################################################################
##################################################################################################################################

# 延迟导入：将重量级依赖放在映射表定义之后，避免循环导入
from config import GlobalConfig       # 全局配置单例，包含 env_name, num_threads 等
import importlib, os                   # importlib 用于动态模块导入；os 用于系统命令执行
from UTIL.colorful import print亮蓝   # 彩色打印工具（蓝色高亮输出）


def load_ScenarioConfig():
    """
    动态加载并注册当前环境的 ScenarioConfig 配置类
    
    【功能说明】
    根据 GlobalConfig.env_name 查找 import_path_ref 映射表，
    使用 importlib.import_module() 动态导入目标 Python 模块，
    再通过 getattr() 从模块中提取 ScenarioConfig 类，
    最终将其赋值给 GlobalConfig.ScenarioConfig 供全框架访问。
    
    【调用时机】
    - main.py 启动流程早期调用一次
    - make_env_function() 内部也会调用以确保配置已加载
    
    【异常处理】
    如果 env_name 不在映射表中，触发 assert 失败并提示需要添加路径。
    
    【代码示例 — 等效操作】
    >>> # 假设 env_name = "uhmap"
    >>> import_path = "MISSION.uhmap.uhmap_env_wrapper"
    >>> module = importlib.import_module(import_path)
    >>> ScenarioConfig_class = getattr(module, 'ScenarioConfig')
    >>> GlobalConfig.ScenarioConfig = ScenarioConfig_class  # 注册到全局配置
    """
    if GlobalConfig.env_name not in import_path_ref:
        assert False, ('need to find path of ScenarioConfig')
    import_path, ScenarioConfig = import_path_ref[GlobalConfig.env_name]
    GlobalConfig.ScenarioConfig = getattr(importlib.import_module(import_path), ScenarioConfig)


def make_env_function(env_name, rank):
    """
    为指定环境和进程秩（rank）创建环境实例的工厂函数（闭包）
    
    【功能说明】
    本函数不直接创建环境，而是返回一个无参 lambda。
    该 lambda 被调用时才会真正实例化环境。
    这种「延迟创建」+「闭包捕获参数」的设计使得 SmartPool 可以
    在子进程中按需创建各自独立的环境副本。
    
    【参数说明】
    ┌──────────┬──────────────────────────────────────────────────────┐
    │ 参数     │ 说明                                                │
    ├──────────┼──────────────────────────────────────────────────────┤
    │ env_name │ 环境名称字符串，可能含 '->' 子场景分隔符             │
    │          │ 例如："uhmap" 或 "sr_tasks->cargo" 或 "native_gym->CartPole-v1" │
    │ rank     │ 当前环境的进程编号（0 ~ num_threads-1），             │
    │          │ 用于区分同类型的多实例环境（如多线程并行中的第 i 个） │
    └──────────┴──────────────────────────────────────────────────────┘
    
    【返回值】
    lambda: () -> Env Instance
    一个无参可调用对象，调用时返回已初始化的环境实例
    
    【子场景处理逻辑】
    对于 native_gym 和 sr_tasks 系列，env_name 格式为 "类别->具体场景"：
    1. 用 split('->') 拆分为 ref_env_name（查找键）和 env_name（传入工厂的实际名）
    2. 用 ref_env_name 查 env_init_function_ref 表获取工厂函数
    3. 调用时将拆分后的完整 env_name 传给工厂函数
    
    示例流程：
        env_name = "native_gym->CartPole-v1"
            ↓ split('->')
        ref_env_name = "native_gym"   ← 查表用这个
        env_name = "CartPole-v1"      ← 传给工厂函数用这个
    """
    # 第一步：确保 ScenarioConfig 已加载到全局配置中
    load_ScenarioConfig()
    
    # 第二步：保存原始 env_name 用于查表（ref = reference，参考键名）
    ref_env_name = env_name

    # 第三步：处理带 '->' 子场景分隔符的环境名
    if 'native_gym' in env_name:
        # native_gym 支持任意 Gym 环境，格式如 "native_gym->CartPole-v1"
        assert '->' in env_name, "native_gym 必须使用 '->' 指定具体Gym环境"
        ref_env_name, env_name = env_name.split('->')
    elif 'sr_tasks' in env_name:
        # sr_tasks 支持多种子场景，格式如 "sr_tasks->cargo"
        assert '->' in env_name, "sr_tasks 必须使用 '->' 指定具体子场景"
        ref_env_name, env_name = env_name.split('->')

    # 第四步：从映射表中查找工厂函数的模块路径和函数名
    import_path, func_name = env_init_function_ref[ref_env_name]
    
    # 第五步：动态导入模块并获取工厂函数对象
    env_init_function = getattr(importlib.import_module(import_path), func_name)
    
    # 第六步：返回闭包 lambda，捕获 env_name 和 rank 供后续调用
    return lambda: env_init_function(env_name, rank)



def make_parallel_envs(process_pool, marker=''):
    """
    创建并行环境池（SuperpoolEnv 包装器），并在创建前执行环境特有的预处理
    
    【功能说明】
    这是 HMP 框架中创建环境集合的主入口函数。它负责：
    1. 确保 ScenarioConfig 已加载
    2. 根据线程数构建每个进程的环境参数列表
    3. 执行特定环境的预处理操作（DLL加载、Cython编译、Docker检查等）
    4. 通过 SuperpoolEnv 将环境分布到 process_pool 的各个进程中
    
    【参数说明】
    ┌──────────────┬────────────────────────────────────────────────────┐
    │ 参数         │ 说明                                              │
    ├──────────────┼────────────────────────────────────────────────────┤
    │ process_pool │ SmartPool 进程池实例，用于跨进程分配环境             │
    │ marker       │ 环境标记字符串，通常为 ''（训练模式）或 'test'（测试）│
    │              │ 影响 proc_index 的符号：训练时为正，测试时为负       │
    └──────────────┴────────────────────────────────────────────────────┘
    
    【返回值】
    SuperpoolEnv 实例：封装了多个并行环境，提供统一的 step()/reset() 接口
    
    【proc_index 符号约定】
    ┌────────────────┬───────────────────────────────────────────┐
    │ 模式            │ proc_index 取值                           │
    ├────────────────┼───────────────────────────────────────────┤
    │ 训练 (marker='')│ i = 0, 1, 2, ..., num_threads-1  （正数） │
    │ 测试 (marker='test')│ -(i+1) = -1, -2, ..., -num_threads（负数）│
    └────────────────┴───────────────────────────────────────────┘
    负数索引让环境内部可以区分训练和测试模式，从而采取不同策略（如关闭探索噪声）。
    
    【环境预处理清单】
    不同环境需要在主进程中预先完成的特殊操作：
    
    ┌──────────────────────┬──────────────────────────────────────────┐
    │ 环境名               │ 预处理操作                               │
    ├──────────────────────┼──────────────────────────────────────────┤
    │ air_fight           │ 加载 pyarmor 加密的 DLL 运行时            │
    │ bvr                 │ Docker-in-Docker 权限检查（sudo + docker）│
    │ collective_*_debug  │ 预编译 Cython 加速模块（激光命中计算）    │
    │ dca_multiteam       │ 同上（Cython 模块预编译）                 │
    │ uhmap               │ 预编译 Cython 拆分数字模块                │
    │ 其他环境            │ 无需特殊预处理                            │
    └──────────────────────┴──────────────────────────────────────────┘
    
    【为什么预处理必须在主进程？】
    某些 DLL 或 Cython .so/.pyd 文件如果只在子进程中首次 import 时编译，
    可能会遇到共享内存段归属、文件锁竞争等问题。在主进程 preload 可以
    确保这些二进制资产只初始化一次并被所有子进程继承。
    """
    from UTIL.shm_env import SuperpoolEnv  # 共享内存环境包装器
    from config import GlobalConfig         # 再次引入确保可用
    from MISSION.env_router import load_ScenarioConfig  # 确保配置已加载

    # === 步骤1：加载场景配置 ===
    load_ScenarioConfig()

    # === 步骤2：构建每个进程的环境参数列表 ===
    # 每个元组包含一个字典，内含三个关键字段：
    #   - env_name: 环境标识（来自全局配置）
    #   - proc_index: 进程索引（训练正/测试负）
    #   - marker: 模式标记（''=训练, 'test'=测试）
    env_args_dict_list = [({
        'env_name':GlobalConfig.env_name, 
        'proc_index':i if 'test' not in marker else -(i+1), 
        'marker':marker
    },) for i in range(GlobalConfig.num_threads)]

    # === 步骤3：环境特定的预处理（Preload） ===
    
    # --- air_fight: pyarmor 加密 DLL 预加载 ---
    # air_fight 环境的核心逻辑被打包为加密的 .pyd/.so 文件，
    # pyarmor_runtime() 负责解密并初始化运行时引擎。
    # 这一步必须在主进程中完成，否则子进程无法正确加载加密模块。
    if GlobalConfig.env_name == 'air_fight':
        from MISSION.air_fight.environment.pytransform import pyarmor_runtime
        pyarmor_runtime()

    # --- bvr: Docker-in-Docker 权限检查 ---
    # BVR 环境运行在 Docker 容器内，但需要控制宿主机的 Docker 引擎
    # 来管理 BVR 仿真容器的生命周期。这里验证 docker-in-docker 通道是否畅通。
    if GlobalConfig.env_name == 'bvr':
        print亮蓝('[env_router]: here goes the docker in docker check.')
        YOUR_ROOT_PASSWORD = 'clara'  # sudo 密码（生产环境应从安全存储读取）
        os.system("echo %s|sudo -S date"%YOUR_ROOT_PASSWORD)  # 预先获取 sudo 缓存凭据
        res = os.popen("sudo docker ps").read()  # 尝试列出容器
        if "CONTAINER ID" not in res:
            # 如果无法连接宿主机 Docker socket，说明 din-d 挂载失败
            print亮蓝('[env_router]: Error checking docker in docker, can not control host docker interface!')
            raise "Error checking docker in docker, can not control host docker interface!"
        pass

    # --- collective_assult_debug: Cython 激光命中计算模块预编译 ---
    # laser_hit_improve3 是用 Cython 编写的高性能激光交战判定函数，
    # 首次 import 会触发 .pyx → .c → .so/.pyd 的编译链。
    if GlobalConfig.env_name == 'collective_assult_debug':
        from MISSION.collective_assult_debug.cython_func import laser_hit_improve3

    # --- dca_multiteam: 同上，共享同一个 Cython 模块 ---
    if GlobalConfig.env_name == 'dca_multiteam':
        from MISSION.dca_multiteam.cython_func import laser_hit_improve3

    # --- uhmap: Cython 数字拆分模块预编译 ---
    # tear_number_apart 用于高效解析 UHMAP 协议中的复合数字字段
    if GlobalConfig.env_name == 'uhmap':
        from MISSION.uhmap.SubTasks.cython_func import tear_number_apart
    
    # === 步骤4：创建并行环境池 ===
    # SuperpoolEnv 将 env_args_dict_list 中的每个参数元组分发到 process_pool 的
    # 各个工作进程中，每个进程调用 make_env_function 创建自己的环境实例。
    # 无论线程数为1还是大于1，统一使用 SuperpoolEnv 封装（单线程时退化为本地模式）
    if GlobalConfig.num_threads > 1:
        envs = SuperpoolEnv(process_pool, env_args_dict_list)
    else:
        envs = SuperpoolEnv(process_pool, env_args_dict_list)

    return envs
