"""
uhmap_env_wrapper.py —— UHMAP 军事仿真环境包装器
==================================================

【模块概览】
本文件是 HMP 框架与 Unreal Engine 4 军事仿真平台（UHMAP）之间的桥梁层。
它负责：
  1) 环境工厂函数：根据 SubTaskSelection 动态创建具体的环境实例
  2) 场景配置类（ScenarioConfig）：定义所有 UHMAP 特有的超参数
  3) 环境基类（UhmapEnv）：管理 UE4 子进程的完整生命周期
     （启动 → TCP 握手 → step/reset 循环 → 终止）

【架构位置】
┌─────────────────────────────────────────────────────────────────────┐
│                        HMP 框架调用链                               │
│                                                                     │
│   main.py                                                            │
│     → make_parallel_envs() [env_router.py]                          │
│       → make_uhmap_env()  ◀── 本文件的工厂函数                      │
│         → UhmapEnv(rank)    ◀── 本文件的核心环境类                  │
│           → activate_simulation()  启动 UE4 子进程                   │
│           → step() / reset()        通过 TCP 与 UE4 通信            │
│           → terminate_simulation() 关闭连接                         │
└─────────────────────────────────────────────────────────────────────┘

【UHMAP 是什么？】
UHMAP（Unified Heterogeneous Multi-Agent Platform）是一个基于 UE4 的军事仿真平台，
用于模拟红蓝军对抗、协同作战等场景。它作为独立进程运行，
通过 TCP 协议与本 Python 模块交换观测数据和动作指令。

【子任务系统（SubTask）】
UHMAP 支持多种作战场景，每种场景对应一个 SubTask 类：
  - UhmapBreakingBad: 默认场景
  - 其他场景在 MISSION/uhmap/SubTasks/ 目录下定义

【关键概念】
- Headless Server: 无渲染的服务器模式，用于大规模并行训练
- Render Client: 有图形界面的客户端，用于可视化调试
- TcpPort: HMP ↔ UE 数据交互端口
- VisPort: UE 内部可视化端口
"""

# =============================================================================
# 标准库导入
# =============================================================================
import json, os, subprocess, time, stat, platform, importlib

# =============================================================================
# 第三方库导入
# =============================================================================
import numpy as np

# =============================================================================
# 项目内部模块导入
# =============================================================================
from UTIL.colorful import print蓝, print靛, print亮红   # 彩色打印工具
from UTIL.network import (
    TcpClientP2PWithCompress,      # 带压缩的 P2P TCP 客户端（与UE4通信的核心组件）
    find_free_port_no_repeat,      # 查找未被占用的空闲端口号
    get_host_ip                     # 获取本机 IP 地址
)
from UTIL.config_args import ChainVar   # 链式变量——当依赖变量变更时自动重新计算
from config import GlobalConfig         # 全局配置单例
from ..common.base_env import BaseEnv    # 所有环境的抽象基类（step/reset 接口）
from .actset_lookup import binary_friendly, dictionary_n_actions  # 动作空间相关工具
from .agent import Agent               # UHMAP 智能体数据结构


# =============================================================================
# 环境工厂函数 —— 已注册到 env_router.py 的 env_init_function_ref 中
# =============================================================================
def make_uhmap_env(env_id, rank):
    """
    UHMAP 环境工厂函数 —— 根据子任务选择创建对应的环境实例
    
    【设计模式】—— 工厂方法 + 策略选择
    本函数不直接决定返回哪个类，而是根据 ScenarioConfig.SubTaskSelection 配置项，
    动态选择并实例化对应的子任务环境类。
    
    【参数说明】
    ┌────────┬─────────────────────────────────────────────────────┐
    │ 参数   │ 说明                                               │
    ├────────┼─────────────────────────────────────────────────────┤
    │ env_id │ 环境标识符字符串（如 "uhmap"），由 env_router 传入  │
    │ rank   │ 当前环境的进程编号（0 ~ num_threads-1）             │
    └────────┴─────────────────────────────────────────────────────┘
    
    【返回值】
    BaseEnv 子类实例：具体类型取决于 SubTaskSelection 配置
    
    【分支逻辑】
    
    ┌─────────────────────────────────────────────────────────────┐
    │ SubTaskSelection == 'UhmapEnv'                              │
    │   → 返回 UhmapEnv(rank)                                     │
    │   使用本文件中定义的通用 UHMAP 环境                           │
    ├─────────────────────────────────────────────────────────────┤
    │ SubTaskSelection == '其他值'                                │
    │   → 从 MISSION/uhmap/SubTasks/{ST}.py 动态加载 ST 类        │
    │   → 返回 ST_CLASS(rank)                                     │
    │   使用用户自定义的子任务环境                                 │
    └─────────────────────────────────────────────────────────────┘
    
    【注册信息】
    此函数在 env_router.py 的 env_init_function_ref 中注册为：
    "uhmap": ("MISSION.uhmap.uhmap_env_wrapper", "make_uhmap_env")
    """
    if ScenarioConfig.SubTaskSelection == 'UhmapEnv':
        # 默认情况：使用本文件定义的通用 UHMAP 环境类
        return UhmapEnv(rank)
    else:
        # 自定义子任务：从 SubTasks 目录动态加载指定类
        ST = ScenarioConfig.SubTaskSelection
        assert os.path.exists(f'./MISSION/uhmap/SubTasks/{ST}.py'), "Unknown subtask!"
        # 使用相对导入（相对于 MISSION.uhmap 包），获取同名类
        ST_CLASS = getattr(importlib.import_module(f'.SubTasks.{ST}', package='MISSION.uhmap'), ST)
        return ST_CLASS(rank)


def get_subtask_conf(subtask):
    """
    获取子任务的配置类
    
    【功能说明】
    根据 subtask 名称，动态加载对应的配置模块并返回其中的 SubTaskConfig 类。
    配置模块命名约定：SubTask 名称 + "Conf" 后缀。
    
    例如:
        subtask = "UhmapBreakingBad"
        → 加载 MISSION/uhmap/SubTasks/UhmapBreakingBadConf.py
        → 返回其中的 SubTaskConfig 类
    
    【参数】
        subtask (str): 子任务名称（通常来自 UnrealLevel 或 SubTaskSelection）
    
    【返回值】
        type: SubTaskConfig 配置类本身（非实例）
              该类包含 obs_vec_length、obs_n_entity、agent_list 等字段
    """
    ST = subtask
    assert os.path.exists(f'./MISSION/uhmap/SubTasks/{ST}Conf.py'), "Configuration not found!"
    ST_CONF_CLASS = getattr(importlib.import_module(f'.SubTasks.{ST}Conf', package='MISSION.uhmap'), 'SubTaskConfig')
    return ST_CONF_CLASS




# =============================================================================
# 辅助函数：智能体 ID 分配
# =============================================================================
def usual_id_arrangment(N_AGENT_EACH_TEAM):
    """
    为每个团队的智能体分配全局唯一的连续 ID 范围
    
    【功能说明】
    将各团队的智能体数量列表转换为每个团队的全局 ID 区间。
    这是多智能体系统中标识智能体的标准方式。
    
    【参数】
        N_AGENT_EACH_TEAM (list[int]): 各团队智能体数量的列表
                                      例: [5, 3] 表示团队0有5个agent，团队1有3个
    
    【返回值】
        list[range]: 每个团队的 ID 区间列表
        
    【示例】
        >>> usual_id_arrangment([5, 3])
        [range(0, 5), range(5, 8)]
        # 团队0: agent_0 ~ agent_4 (共5个)
        # 团队1: agent_5 ~ agent_7 (共3个)
        
    【ID 编排规则】
    - 全局 ID 从 0 开始连续编号
    - 团队内部的 ID 是连续的
    - 团队之间按列表顺序依次排列
    - 总 agent 数 = sum(N_AGENT_EACH_TEAM)
    """
    AGENT_ID_EACH_TEAM = []
    p = 0  # 当前已分配的最大 ID（下一个可用起始 ID）
    for team_agent_num in N_AGENT_EACH_TEAM:
        AGENT_ID_EACH_TEAM.append(range(p, p + team_agent_num))
        p += team_agent_num
    return AGENT_ID_EACH_TEAM


# =============================================================================
# 场景配置类 —— 已注册到 env_router.py 的 import_path_ref 中
# =============================================================================
class ScenarioConfig(object):  
    """
    UHMAP 场景配置类 —— 定义该环境的全部超参数和运行时选项
    
    【核心特性 — ChainVar 链式变量】
    本类大量使用 ChainVar（链式变量）机制。ChainVar 是一种声明式的「响应式变量」：
    - 当被 chained_with 的基础变量发生变化时，ChainVar 会自动重新计算其值
    - 这使得通过 --cfg JSONC 文件覆盖部分配置时，所有派生量会自动同步更新
    
    示例：
        N_AGENT_EACH_TEAM = [10, ]          ← 基础变量（可被 JSONC 覆盖）
        N_TEAM_cv = ChainVar(lambda x: len(x), chained_with=['N_AGENT_EACH_TEAM'])
                                                    ↑
                                          当 N_AGENT_EACH_TEAM 变化时，N_TEAM_cv 自动重算
    
    【配置分区】
    配置字段分为三个逻辑区域：
    
    ┌─────────────────────────────────────────────────────────────────┐
    │ Part 1: HMP 核心框架所需的配置                                   │
    │   - 智能体数量 & 团队结构                                       │
    │   - 动作/奖励/观测的聚合模式                                    │
    │   - 算法选择                                                     │
    ├─────────────────────────────────────────────────────────────────┤
    │ Part 2: 环境自身所需的配置                                        │
    │   - UE4 引擎参数（时间膨胀、帧率、关卡名）                       │
    │   - 网络端口 & 进程路径                                         │
    │   - 子任务选择                                                   │
    ├─────────────────────────────────────────────────────────────────┤
    │ Part 3: 部分算法所需的额外配置                                    │
    │   - 观测格式标志                                                 │
    │   - 动作空间大小                                                 │
    └─────────────────────────────────────────────────────────────────┘
    
    【JSONC 注入覆盖】
    通过 `python main.py --cfg my_config.jsonc` 可以覆盖本类的任何字段。
    JSONC 支持 JSON + 注释语法。覆盖时 ChainVar 会自动级联更新。
    """
    
    # =========================================================================
    # Part 1: HMP 核心框架所需配置
    # =========================================================================
    
    # --- 智能体 & 团队结构 ---
    N_AGENT_EACH_TEAM = [10, ]
    """list[int]: 每个团队的智能体数量列表。长度 = 团队数。默认单团队 10 个 agent"""
    
    AGENT_ID_EACH_TEAM = usual_id_arrangment(N_AGENT_EACH_TEAM)
    """list[range]: 每个团队的全局 ID 区间，由 usual_id_arrangment() 自动计算"""
    
    N_TEAM = len(N_AGENT_EACH_TEAM)
    """int: 团队总数，由 N_AGENT_EACH_TEAM 列表长度决定"""

    # ---- 链式变量（跟随 N_AGENT_EACH_TEAM 自动更新） ----
    AGENT_ID_EACH_TEAM_cv = ChainVar(
        lambda N_AGENT_EACH_TEAM: usual_id_arrangment(N_AGENT_EACH_TEAM), 
        chained_with=['N_AGENT_EACH_TEAM']
    )
    """ChainVar: 当 N_AGENT_EACH_TEAM 被 JSONC 覆盖时，自动重算 ID 分配"""
    
    N_TEAM_cv = ChainVar(
        lambda N_AGENT_EACH_TEAM: len(N_AGENT_EACH_TEAM), 
        chained_with=['N_AGENT_EACH_TEAM']
    )
    """ChainVar: 当 N_AGENT_EACH_TEAM 变更时，自动更新团队数"""

    # --- 算法选择 ---
    TEAM_NAMES = ['ALGORITHM.None->None',]
    """
    list[str]: 每个团队使用的算法标识符
    格式: "算法模块名->算法类名"
    例: ['ALGORITHM.MAPPO->MAPPO', 'ALGORITHM.QMIX->QMIX']
    多团队时可分别为每个团队指定不同算法
    """

    '''
    ## ActAsUnity —— 动作聚合模式
    ## 当动作数组长度 == 团队数时设为 True
    ## 当动作数组长度 == 智能体数时设为 False
    '''
    ActAsUnity = False
    """
    bool: 动作是否按团队聚合
    - False (默认): 算法输出 (n_agent, ...) 形状的动作，每个 agent 一个动作
    - True: 算法输出 (n_team, ...) 形状的动作，整个团队共享一个动作
    """

    '''
    ## RewardAsUnity —— 奖励聚合模式
    ## 当奖励数组长度 == 智能体数时设为 False
    ## 当奖励数组长度 == 1 时设为 True
    '''
    RewardAsUnity = True
    """
    bool: 奖励是否按团队聚合（UHMAP 默认开启）
    - False: 返回 shape=(n_agent, 1)，每个 agent 独立奖励
    - True (UHMAP默认): 返回 shape=(n_team, 1)=(1,1)，团队级统一奖励
    ⚠️ 单团队 Unity 模式下 reward 必须是二维 (1,1)!
    """

    '''
    ## ObsAsUnity —— 观测聚合模式
    ## 当观测数组长度 == 智能体数时设为 False
    ## 当观测数组长度 == 团队数时设为 True
    '''
    ObsAsUnity = False
    """
    bool: 观测是否按团队聚合
    - False (默认): 每个独立获得自己的 obs，shape=(n_agent, *obs_dim)
    - True: 整个团队共享一个 obs，shape=(n_team, *obs_dim)
    """

    # =========================================================================
    # Part 2: 环境自身所需配置
    # =========================================================================
    
    MaxEpisodeStep = 100
    """int: 每个 episode 最大步数限制，超过后强制 done=True"""
    
    render = False
    """
    bool: 是否启用 UE4 图形渲染
    - False: 使用 Headless Server（无界面服务器），适合大规模训练
    - True: 使用 Render Client（带窗口客户端），适合可视化调试
    """

    TcpAddr = '127.0.0.1'
    """str: UE4 服务器的监听地址。训练时通常用 localhost；分布式训练时可改为主机IP"""
    
    UhmapPort = 21051
    """
    int: HMP 数据交换的 TCP 基础端口号
    注意：当 AutoPortOverride=True 时，实际端口可能与此不同（自动分配空闲端口）
    """

    UnrealLevel = 'UhmapBreakingBad'
    """str: UE4 关卡/地图名称，决定了加载哪个战场场景"""
    
    SubTaskSelection = 'UhmapBreakingBad'
    """
    str: 子任务选择标识
    决定了 make_uhmap_env() 创建哪种具体的环境实现。
    设为 'UhmapEnv' 则使用通用的 UhmapEnv 类；
    设为其他值则从 SubTasks 目录动态加载对应类。
    """
    
    SubTaskConfig = get_subtask_conf(UnrealLevel)
    """type: 子任务配置类（由 get_subtask_conf() 动态加载），含 obs_vec_length 等"""
    
    SubTaskConfig_cv = ChainVar(
        lambda UnrealLevel: get_subtask_conf(UnrealLevel), 
        chained_with=['SubTaskSelection']
    )
    """ChainVar: 当切换关卡时，自动重载对应的子任务配置"""

    UElink2editor = False
    """
    bool: 是否连接到正在运行的 UE4 编辑器（而非启动新进程）
    - False (默认): 自动启动独立的 UE4 Server/Render 进程
    - True: 复用已在编辑器中打开的 UE 实例（开发调试用）
    """

    AutoPortOverride = True
    """
    bool: 是否自动分配空闲端口（避免端口冲突）
    - True (默认): 自动查找可用端口，支持多线程并行时不冲突
    - False: 强制使用 UhmapPort 和手动指定的端口
    通常 AutoPortOverride 是 UElink2editor 的反值（编辑器模式下不能自动分配端口）
    """
    AutoPortOverride_cv = ChainVar(
        lambda UElink2editor: (not UElink2editor), 
        chained_with=['UElink2editor']
    )
    """ChainVar: 编辑器模式自动关闭自动端口分配"""

    StepGameTime = 0.5  
    """
    float: 每步仿真的游戏内时间（秒）
    这不是精确值！精确步长公式：
        real_step_time = floor(StepGameTime / TimeDilation * FrameRate) * TimeDilation / FrameRate
    即实际步长会被量化到帧率的整数倍
    """

    UhmapServerExe = 'F:/UHMP/Build/WindowsServer/UHMPServer.exe'
    """str: 无头服务器可执行文件的路径（render=False 时使用）。必须包含 'Server' 关键字"""
    
    UhmapRenderExe = ''
    """str: 渲染客户端可执行文件的路径（render=True 时使用）。必须包含 'NoEditor' 关键字。空则无法渲染"""

    TimeDilation = 1.0    
    """
    float: UE4 时间膨胀系数 —— 控制引擎计算速度
    >1.0 表示加速仿真（游戏内时间比真实时间快）
    必须满足: TimeDilation 为 1 的整数倍或二进制友好值（见 Butterfly Effect 约束）
    """

    FrameRate = 25.6 
    """
    float: UE4 渲染帧率（每秒帧数）
    ⚠️ 必须满足约束: TimeDilation=1*n 时, FrameRate=25.6*n
    即 FrameRate 应始终是 TimeDilation 的 25.6 倍
    这个约束源于避免浮点精度导致的"蝴蝶效应"误差累积
    """
    FrameRate_cv = ChainVar(
        lambda TimeDilation: (TimeDilation/1 * 25.6), 
        chained_with=['TimeDilation']
    )
    """ChainVar: TimeDilation 变化时自动调整帧率保持比例关系"""

    UhmapStartCmd = []
    """list[str]: 启动 UE 进程时的额外命令行参数（追加在标准参数之后）"""

    # =========================================================================
    # Part 3: 部分算法所需配置
    # =========================================================================
    
    StateProvided = False
    """
    bool: 环境是否额外提供全局状态（global state）
    - False: 只有各 agent 的局部观测
    - True: 在 obs 之外还提供全局状态（供 CTDE 类算法如 MAPPO/QMix 使用）
    """

    AvailActProvided = False
    """
    bool: 环境是否提供可用动作掩码（action mask）
    - False: 所有动作都可用
    - True: 提供 mask 矩阵标记哪些动作当前不可选（加速掩码学习）
    """

    EntityOriented = True
    """
    bool: 观测是否以实体（entity）为中心组织
    - True (UHMAP默认): obs 按 [实体1数据, 实体2数据, ...] 排列
    - False: obs 是扁平化的特征向量
    影响 multi_team.py 中 obs 的解析方式
    """

    ActionFormat = 'ASCII' 
    """
    str: 动作编码格式
    - 'ASCII': 动作编码为 ASCII 字符（如 'm'=移动, 'a'=攻击）
    - 'Multi-Digit': 多位十进制数字编码
    - 'Single-Digit': 单位数字编码（0-9）
    UHMAP 默认使用 ASCII 格式以支持丰富的动作集
    """

    n_actions = dictionary_n_actions
    """int|dict: 动作空间大小。UHMAP 使用字典映射方式定义各类型的可选动作数"""

    obs_vec_length = get_subtask_conf(UnrealLevel).obs_vec_length
    """int: 单个智能体的观测向量总长度（维度），由子任务配置提供"""
    
    obs_vec_length_cv = ChainVar(
        lambda UnrealLevel: get_subtask_conf(UnrealLevel).obs_vec_length, 
        chained_with=['SubTaskSelection']
    )
    """ChainVar: 切换关卡时自动更新观测维度"""

    obs_n_entity = get_subtask_conf(UnrealLevel).obs_n_entity
    """int: 观测中包含的实体数量（如友军数+敌军数+地标数等），由子任务配置提供"""
    
    obs_n_entity_cv = ChainVar(
        lambda UnrealLevel: get_subtask_conf(UnrealLevel).obs_n_entity, 
        chained_with=['SubTaskSelection']
    )
    """ChainVar: 切换关卡时自动更新实体数量"""

    UhmapVersion = '2.3'
    """str: UHMAP 版本号，用于匹配服务端和客户端的二进制兼容性"""

    CanTurnOff = False
    """bool: 是否允许关闭某些功能（预留扩展位）"""

    HeteAgents = False
    """
    bool: 是否启用异构智能体模式
    - False (默认): 所有 agent 共享相同的观测/动作空间
    - True: 不同 agent 可能有不同大小的 obs/act space
    """

    DemoType = "Default" 
    """str: 演示类别标识，用于区分不同的演示/评估模式"""


# =============================================================================
# 解析辅助器基类（抽象接口）
# =============================================================================
class UhmapEnvParseHelper:
    """
    UHMAP 环境响应数据解析器的抽象基类
    
    【职责】
    定义两个抽象方法，供 UhmapEnv 的子类实现具体的协议解析逻辑：
    - parse_response_ob_info(): 将 UE4 返回的原始 JSON 响应解析为 obs/info
    - make_obs(): 从解析后的原始数据构建最终的张量观测
    
    【为什么单独抽离？】
    不同的子任务（UhmapBreakingBad、其他自定义场景）可能有完全不同的
    观测协议和数据格式。将解析逻辑隔离到这个 mixin 类中，
    使得 UhmapEnv 可以专注于进程管理（启动/终止/TCP通信），
    而子类只需覆写解析方法即可。
    
    【继承用法示例】
    ```python
    class BreakingBadEnv(UhmapEnv, UhmapEnvParseHelper):
        def parse_response_ob_info(self, response):
            # 实现 BreakingBad 场景特有的解析逻辑
            ...
        def make_obs(self):
            # 构建 BreakingBad 场景的观测张量
            ...
    ```
    """
    
    def parse_response_ob_info(self, response):
        """
        解析 UE4 返回的 TCP 响应，提取观测和附加信息
        
        参数:
            response (str/dict): UE4 通过 TCP 发送的原始响应数据
                                通常是 JSON 格式的字符串
        
        返回值:
            tuple: (parsed_obs_data, info_dict) 解析后的观测数据和元信息字典
        """
        raise NotImplementedError

    def make_obs(self):
        """
        从原始数据构建最终的观测张量
        
        本方法在 parse_response_ob_info() 之后调用，
        将原始的字典/列表数据转换为算法可直接使用的 numpy 张量。
        
        返回值:
            np.ndarray: 形状为 (n_agents, obs_dim) 或符合 ObsAsUnity 设置的张量
        """
        raise NotImplementedError


# =============================================================================
# 核心：UHMAP 环境实现类
# =============================================================================
class UhmapEnv(BaseEnv, UhmapEnvParseHelper):
    """
    UHMAP 仿真环境主类 —— 管理 UE4 子进程的完整生命周期
    
    【继承关系】
    BaseEnv ─────────→ 提供 step()/reset() 抽象接口 + rank 属性
    UhmapEnvParseHelper → 提供 parse_response_ob_info()/make_obs() 抽象接口
    
    【核心职责】
    1. 进程管理：启动/监控/终止 UE4 Server 或 Render Client 子进程
    2. 网络通信：建立和维护与 UE4 的 TCP 连接，发送动作、接收观测
    3. 生命周期控制：simulation_life 计数器实现定期重启防止内存泄漏
    4. 并发协调：traffic_light 机制确保线程 0 先完成初始化
    
    【进程架构图】
    ┌─────────────────────────────────────────────────────────────┐
    │                    Python 主进程                             │
    │                                                             │
    │   thread_0: UhmapEnv(rank=0)  ──TCP──▶ UE4_Server_0         │
    │   thread_1: UhmapEnv(rank=1)  ──TCP──▶ UE4_Server_1         │
    │   thread_2: UhmapEnv(rank=2)  ──TCP──▶ UE4_Server_2         │
    │   ...                                                       │
    │                                                             │
    │   每个 thread 持有独立的 UhmapEnv 实例和对应的 UE4 子进程     │
    └─────────────────────────────────────────────────────────────┘
    
    【初始化流程（__init__）】
    1. 设置基本属性（rank, n_agents, n_teams）
    2. 等待 traffic_signal（非 rank=0 的线程等待 rank=0 先完成）
    3. 调用 activate_simulation():
       a. 分配空闲端口
       b. 启动 UE4 子进程（subprocess.Popen）
       c. 建立 TCP 连接并握手
    4. rank=0 写入 traffic_signal 通知其他线程可以继续
    """
    
    def __init__(self, rank) -> None:
        """
        初始化 UHMAP 环境
        
        参数:
            rank (int): 当前环境实例的线程/进程编号
                        用于区分同一机器上的多个并行环境实例
        
        初始化步骤详解:
        """
        super().__init__(rank)
        self.id = rank  # 环境实例的唯一标识
        
        # 渲染开关：只有 rank=0 且全局配置允许时才开启渲染
        # （多个渲染窗口同时弹出没有意义且浪费 GPU 资源）
        self.render = ScenarioConfig.render and (self.id==0)
        
        # 计算总的智能体数量（所有团队的 agent 总和）
        self.n_agents = sum(ScenarioConfig.N_AGENT_EACH_TEAM)
        
        # 断言：agent 数量必须与子任务配置中的 agent_list 长度一致
        # 这是一个重要的安全检查，防止配置不一致导致后续数组越界
        assert self.n_agents == len(ScenarioConfig.SubTaskConfig.agent_list), 'agent number defination error'
        
        # 团队数量
        self.n_teams = ScenarioConfig.N_TEAM
        
        # UE4 子进程句柄（初始化为 None，activate_simulation 后赋值）
        self.sim_thread = None
        
        # TCP 客户端句柄（初始化为 None，连接成功后赋值）
        self.client = None
        
        # observation_space 和 action_space 由具体子类设置
        # （因为不同子任务的 obs/act 维度不同）
        
        if ScenarioConfig.StateProvided:
            # 如果环境提供全局状态，在此处额外设置 state_shape
            pass

        # === 内存泄漏保护：仿真生命期计数器 ===
        # UHMAP 基于 UE4，长期运行可能出现内存缓慢泄漏。
        # 每经过 max_simulation_life 次 reset 后，强制终止旧进程并重启新的。
        self.max_simulation_life = 2048  # 最大 episode 数，之后强制重启
        self.simulation_life = self.max_simulation_life  # 剩余生命计数

        # === 交通灯机制：串行化初始化以避免服务器内存拥堵 ===
        # 问题：如果 N 个线程同时启动 UE4 进程，服务器可能因瞬时内存压力崩溃
        # 解决：让 rank!=0 的线程等待，直到 rank=0 完成初始化后再继续
        traffic_light = './TEMP/uhmap_thread_0_init_ok_%s'%GlobalConfig.machine_info['ExpUUID'][:8]
        if rank != 0:
            # 非 0 号线程：轮询等待信号文件出现
            while not os.path.exists(traffic_light): time.sleep(1)

        # 执行实际的仿真激活（启动进程 + 建立 TCP 连接）
        self.activate_simulation(self.id, find_port=True)

        # === 0 号线程完成后写入信号文件 ===
        # 允许其他等待的线程继续执行
        if rank == 0:
            with open(traffic_light, mode='w+') as f: f.write(traffic_light)



    def __del__(self):
        """
        析构函数 —— 确保 UE4 子进程被正确清理
        
        当 UhmapEnv 对象被垃圾回收时自动调用。
        发送终止命令给 UE4 并关闭 TCP 连接。
        """
        self.terminate_simulation()

    def activate_simulation(self, rank, find_port=True):
        """
        启动仿真环境 —— 执行完整的「端口分配 → 进程启动 → TCP 握手」流程
        
        【完整流程图】
        ┌─────────────────────────────────────────────────────────────┐
        │  Phase 1: 端口分配                                         │
        │  ├── find_port=True?                                       │
        │  │   ├── AutoPortOverride=True? → 自动查找空闲 hmp_ue_port │
        │  │   └── 否则 → 使用 UhmapPort 固定端口                    │
        │  └── 非 editor 模式? → 再分配一个 ue_vis_port              │
        ├─────────────────────────────────────────────────────────────┤
        │  Phase 2: 参数校验（蝴蝶效应防护）                          │
        │  ├── TimeDilation <= 128?                                  │
        │  ├── 1/FrameRate 二进制友好?                                │
        │  └── TimeDilation/256 二进制友好?                           │
        ├─────────────────────────────────────────────────────────────┤
        │  Phase 3: 可执行文件准备                                    │
        │  ├── 选择 Server 还是 Render exe?                          │
        │  ├── Linux/Windows 路径转换                                │
        │  └── 不存在? → 自动下载或等待下载完成                       │
        ├─────────────────────────────────────────────────────────────┤
        │  Phase 4: 启动子进程 (subprocess.Popen)                    │
        │  ├── Headless: UHMPServer.exe (无窗口)                      │
        │  └── Render: UHMPRender.exe (-ResX -ResY -WINDOWED)        │
        ├─────────────────────────────────────────────────────────────┤
        │  Phase 5: TCP 连接握手                                     │
        │  ├── 创建 TcpClientP2PWithCompress                         │
        │  └── 最多重试 150 次（每次间隔 1 秒）                       │
        ├─────────────────────────────────────────────────────────────┤
        │  Phase 6: 清理端口占用                                      │
        │  └── 连接成功后释放端口保留                                │
        └─────────────────────────────────────────────────────────────┘
        
        参数:
            rank (int): 当前线程编号（仅用于日志打印）
            find_port (bool): 是否需要分配新端口
                            True: __init__ 首次调用时分配
                            False: 重启复用时跳过分配（沿用之前的端口）
        """
        print('thread %d initializing'%rank)
        self.sim_thread = 'activiting'  # 标记状态：正在激活中

        # ======== Phase 1: 端口分配 ========
        if find_port:
            self.render = ScenarioConfig.render 
            
            # HMP 数据交换端口：Python ↔ UE4 传递 obs/action 的通道
            self.hmp_ue_port = ScenarioConfig.UhmapPort
            if ScenarioConfig.AutoPortOverride:
                # 自动查找空闲端口，返回 (端口号, 释放函数) 元组
                self.hmp_ue_port, release_port_fn = find_free_port_no_repeat()
            
            # UE 内部可视化端口：用于远程查看 UE4 渲染画面
            if not ScenarioConfig.UElink2editor:
                self.ue_vis_port, release_port_fn = find_free_port_no_repeat()
                
                print蓝('Port %d will be used by hmp, port %d will be used by UE internally'%(self.hmp_ue_port, self.ue_vis_port))
            
            # 如果是非渲染模式且非 editor 模式，提示用户如何手动启动可视化
            if (not self.render) and (not ScenarioConfig.UElink2editor):
                print蓝('To visualize on Windows, run "./UHMP.exe -OpenLevel=%s:%d -WINDOWED -TimeDilation=%.8f -FrameRate=%.8f -IOInterval=%.8f -DebugMod=False -LockGameDuringCom=True"'%(
                    get_host_ip(), self.ue_vis_port, ScenarioConfig.TimeDilation, ScenarioConfig.FrameRate, ScenarioConfig.StepGameTime))
            
            # 组装 (IP, Port) 元组供后续 TCP 连接使用
            self.ip_port = (ScenarioConfig.TcpAddr, self.hmp_ue_port)
        
        
        # ======== Phase 2 & 3 & 4: 启动 UE4 子过程（非 editor 模式） ========
        if not ScenarioConfig.UElink2editor:
            assert ScenarioConfig.AutoPortOverride
            
            # --- 蝴蝶效应校验 ---
            # * A Butterfly Effect problem *:
            # UE4 使用 float（而非 double）来计算时间增量 dt = 1/FrameRate，
            # 浮点截断误差会在长时间运行后被放大累积（蝴蝶效应）。
            # 因此必须保证 Frame率和 TimeDilation 的组合是"二进制友好"的，
            # 即其二进制表示不会产生过多的舍入误差。
            print('checking ScenarioConfig args problems ...') 
            assert ScenarioConfig.TimeDilation <= 128, "* TimeDilation <= 128 *"
            assert binary_friendly(1/ScenarioConfig.FrameRate), "* A Butterfly Effect problem *"
            assert binary_friendly(ScenarioConfig.TimeDilation/256), "* A Butterfly Effect problem *"

            # --- 选择可执行文件路径 ---
            # 实际步长公式（供参考）:
            # real_step_time = np.floor(
            #     ScenarioConfig.StepGameTime / ScenarioConfig.TimeDilation * ScenarioConfig.FrameRate
            # ) * ScenarioConfig.TimeDilation / ScenarioConfig.FrameRate
            
            if not self.render:
                # 无头服务器模式（训练用，无图形输出）
                simulation_exe = ScenarioConfig.UhmapServerExe
                assert 'Server' in simulation_exe, "Headless 模式必须使用 Server 可执行文件"
            else: 
                # 渲染客户端模式（调试/演示用）
                simulation_exe = ScenarioConfig.UhmapRenderExe
                assert 'NoEditor' in simulation_exe, "渲染模式必须使用 NoEditor 可执行文件"

            # --- 操作系统自适应路径转换 ---
            if platform.system()=="Linux":
                if self.render: 
                    assert False, "You really want to render on Linux? If so, remove this line."
                if simulation_exe.endswith('.exe'): 
                    # Windows 路径 → Linux 路径: /Windows/xxx.exe → /Linux/xxx.sh
                    simulation_exe = simulation_exe.replace('/Windows', '/Linux')
                    simulation_exe = simulation_exe.replace('.exe','.sh')
                # 展开 '~' 为用户主目录
                simulation_exe = os.path.expanduser(simulation_exe)
            else:   # Windows
                if simulation_exe.endswith('.sh'): 
                    # Linux 路径 → Windows 路径
                    simulation_exe = simulation_exe.replace('/Linux', '/Windows')
                    simulation_exe = simulation_exe.replace('.sh', '.exe')
                if simulation_exe.startswith('/home'): 
                    # Linux 绝对路径转为 Windows 相对路径
                    simulation_exe = './TEMP' + simulation_exe

            # --- 自动下载（可执行文件不存在时）---
            if not os.path.exists(simulation_exe):
                if self.rank == 0:
                    # 只有 rank=0 负责下载，其他线程等待
                    from .auto_download import download_client_binary
                    download_client_binary(
                        desired_path=simulation_exe, 
                        desired_version=ScenarioConfig.UhmapVersion, 
                        is_render_client=self.render
                    )
                else:
                    # 非 0 号线程：每 60 秒检查一次文件是否已被 0 号下载完
                    while True:
                        time.sleep(60)
                        if os.path.exists(simulation_exe): break

            # --- Linux 下赋予执行权限 ---
            if platform.system()=="Linux":
                st = os.stat(simulation_exe)
                os.chmod(simulation_exe, st.st_mode | stat.S_IEXEC)

            # ======== Phase 4: 启动子进程 ========
            if (not self.render) and simulation_exe != '':
                # --- Headless Server 启动命令 ---
                self.sim_thread = subprocess.Popen([
                    simulation_exe,
                    '-TcpPort=%d'%self.hmp_ue_port,       # HMP 数据交换端口
                    '-Port=%d'%self.ue_vis_port,            # UE 内部可视化端口
                    '-OpenLevel=%s'%ScenarioConfig.UnrealLevel,  # 要加载的关卡名
                    '-TimeDilation=%.8f'%ScenarioConfig.TimeDilation,  # 时间膨胀系数
                    '-FrameRate=%.8f'%ScenarioConfig.FrameRate,       # 帧率
                    '-IOInterval=%.8f'%ScenarioConfig.StepGameTime,   # IO 间隔（每步游戏时间）
                    '-Seed=%d'%int(np.random.rand()*1e5),  # 随机种子
                                                           # 注意：若主线程已设定随机种子，
                                                           # 则此处的 np.random.rand() 结果是确定性的
                    '-DebugMod=False',
                    '-ABSLOG=%s'%os.path.abspath('./TEMP/uhmap/%s/%d.log'%(
                        GlobalConfig.machine_info['ExpUUID'][:8], rank
                    )),  # 绝对日志路径（按实验 UUID 和 rank 分目录）
                    '-Version=%s'%ScenarioConfig.UhmapVersion,  # 版本号（校验兼容性）
                    '-LockGameDuringCom=True',  # 通信期间锁定游戏时钟（确保确定性）
                ], stdout=subprocess.DEVNULL)  # 标准输出丢弃（避免刷屏）
                print('UHMAP (Headless) started ...')
                
            elif self.render and simulation_exe != '':
                # --- Render Client 启动命令（额外带分辨率和窗口参数）---
                self.sim_thread = subprocess.Popen([
                    simulation_exe,
                    '-TcpPort=%d'%self.hmp_ue_port,
                    '-Port=%d'%self.ue_vis_port,
                    '-OpenLevel=%s'%ScenarioConfig.UnrealLevel, 
                    '-TimeDilation=%.8f'%ScenarioConfig.TimeDilation, 
                    '-FrameRate=%.8f'%ScenarioConfig.FrameRate,
                    '-IOInterval=%.8f'%ScenarioConfig.StepGameTime,
                    '-Seed=%d'%int(np.random.rand()*1e5),
                    '-DebugMod=False',
                    '-ABSLOG=%s'%os.path.abspath('./TEMP/uhmap/%s/%d.log'%(
                        GlobalConfig.machine_info['ExpUUID'][:8], rank
                    )),
                    '-Version=%s'%ScenarioConfig.UhmapVersion,
                    '-LockGameDuringCom=True',
                    "-ResX=1280",     # 渲染分辨率宽度
                    "-ResY=720",      # 渲染分辨率高度
                    "-WINDOWED"       # 窗口模式（非全屏）
                ], stdout=subprocess.DEVNULL)
                print('UHMAP (Render) started ...')
            else:
                print('Cannot start Headless Server Or GUI Server!')
                assert False, 'Cannot start Headless Server Or GUI Server!'
        else:
            # --- Editor 模式：连接到已有的 UE4 编辑器 ---
            print('Trying to link to unreal editor ...')
            assert not ScenarioConfig.AutoPortOverride  # editor 模式不能用自动端口

        # ======== Phase 5: TCP 握手 ========
        # 等待一小段时间让 UE4 进程完成初始化（越后面的线程等越久，错开峰值）
        time.sleep(1+np.abs(self.id)/100)
        
        # 创建压缩 TCP 客户端并尝试连接
        self.client = TcpClientP2PWithCompress(self.ip_port)
        MAX_RETRY = 150  # 最大重试次数（约 2.5 分钟）
        for i in range(MAX_RETRY):
            try: 
                self.client.manual_connect()
                print('handshake complete %d'%rank)
                break  # 连接成功，退出循环
            except: 
                # 根据重试次数给出不同级别的提示
                if i>25:
                    print('Thread %d: Trying to connect to unreal engine. Related library not in memory, going to take some minutes. Retry %d ...'%(rank, i))
                elif i>75:
                    print('Thread %d: Waiting too long, please reduce parallel threads (num_threads), Retry %d ... | 请减小num_threads运行一次, 让动态库载入内存, 然后恢复num_threads即可'%(rank, i))
                elif i >= MAX_RETRY-1:
                    assert False, ('uhmap connection timeout, please reduce parallel threads (num_threads) !')
                time.sleep(1)

        # ======== Phase 6: 释放端口保留 ========
        # 端口已经 bind 成功了，不需要再保留了（释放给其他用途复用）
        if find_port:
            if ScenarioConfig.AutoPortOverride: 
                release_port_fn(self.hmp_ue_port)
            if not ScenarioConfig.UElink2editor:
                release_port_fn(self.ue_vis_port)
        
        # 初始化内部时间计数器
        self.t = 0
        print('thread %d initialize complete'%rank)


    def terminate_simulation(self):
        """
        终止仿真 —— 向 UE4 发送关闭命令并断开连接
        
        【优雅退出流程】
        1. 通过 TCP 发送 JSON 格式的终止命令（end_unreal_engine）
        2. UE4 收到命令后自行清理并退出
        3. 关闭 TCP 客户端连接
        4. 清空引用（sim_thread 和 client 置为 None）
        
        【为什么不直接 kill 进程？】
        直接使用 sim_thread.terminate() 可能导致：
        - UE4 共享内存段未释放（影响后续进程）
        - 日志文件未 flush（丢失最后的诊断信息）
        - 临时文件残留
        因此优先使用"请求式关闭"，让 UE4 自己清理干净。
        
        【终止命令格式】
        {
            'valid': True,                  // 命令有效性标记
            'DataCmd': 'end_unreal_engine', // 命令类型：结束引擎
            'TimeStepMax': ...,             // 最大步数（携带配置信息）
            'TimeStep': 0,                  // 当前步数
            'Actions': None                 // 无动作（终止信号）
        }
        """
        if hasattr(self,'sim_thread') and (self.sim_thread is not None) and (self.client is not None):
            # 通过 TCP 发送终止命令给 UE4 端（而非暴力 kill 进程）
            self.client.send_dgram_to_target(json.dumps({
                'valid': True,
                'DataCmd': 'end_unreal_engine',
                'TimeStepMax': ScenarioConfig.MaxEpisodeStep,
                'TimeStep' : 0,
                'Actions': None,
            }))
            # 关闭 TCP 客户端连接
            self.client.close()
            # 清空引用
            self.sim_thread = None
            self.client = None


    # override reset function
    def reset(self):
        """
        重置环境 —— 开始新的 episode（含防内存泄漏的周期性重启机制）
        
        【正常行为】
        每次调用时递减 simulation_life 计数器，通知 UE4 进入下一回合。
        具体重置逻辑由子类的 reset() 实现（本类只处理生命周期管理）。
        
        【防泄漏重启机制】
        当 simulation_life 耗尽（< 0）时：
        1. 打印 "restarting simutation" 日志
        2. 调用 terminate_simulation() 关闭旧的 UE4 进程
        3. 重置 simulation_life 为 max_simulation_life
        4. 调用 activate_simulation() 启动全新的 UE4 进程
        5. 之后新的 reset() 调用在全新进程中正常工作
        
        【为什么是 2048？】
        max_simulation_life = 2048 意味着约 2048 个 episode 后重启。
        这是经验值：足够大不影响训练效率，又足够小避免严重的内存泄漏。
        用户可根据实际情况调整此值。
        """
        self.simulation_life -= 1
        if self.simulation_life < 0:
            # 生命周期耗尽，触发重启
            print('restarting simutation')
            self.terminate_simulation()
            self.simulation_life = self.max_simulation_life
            # 重新激活仿真（find_port=False 表示不复用旧端口，但也不需要新分配）
            self.activate_simulation(self.id, find_port=False)

    def sleep(self):
        """
        让环境进入休眠状态 —— 立即终止仿真进程
        
        【用途】
        当某个线程不再需要运行时（例如测试结束后），调用此方法
        快速释放 UE4 进程占用的资源（GPU 显存、CPU、内存等）。
        
        与 reset() 的区别：
        - reset(): 结束当前 episode，开始新 episode（进程继续运行）
        - sleep(): 彻底杀死进程，不再运行（需要重新 activate 才能恢复）
        """
        # 直接将 life 设为负数（触发 reset 中的终止逻辑）
        self.simulation_life = -1
        self.terminate_simulation()

    # override step function
    def step(self, act):
        """
        执行一步仿真 —— 抽象方法，由子类实现
        
        UhmapEnv 本身不实现具体的 step 逻辑，
        因为不同子任务（BreakingBad 等）的 obs 解析和 reward 计算差异巨大。
        子类需要同时覆写：
        - parse_response_ob_info(): 解析 UE4 响应
        - make_obs(): 构建观测张量
        - step(): 完整的 act → send → recv → obs/reward/done/info 流程
        
        返回值约定（RewardAsUnity=True 时）:
            (ob, RewardForAllTeams, done, info)  # reward shape=(n_team=1, 1)
        """
        raise NotImplementedError
        # return (ob, RewardForAllTeams,  done, info)  # RewardAsUnity 模式的返回方式
