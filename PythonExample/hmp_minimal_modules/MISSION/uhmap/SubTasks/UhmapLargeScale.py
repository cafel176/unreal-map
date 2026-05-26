"""
UhmapLargeScale.py —— UHMAP 大规模地面对抗场景
=================================================

【场景概述】
本文件定义了「大规模对抗」场景（Large-Scale Battle），是 UHMAP 框架中
智能体数量最多的标准场景之一：

    队伍0（绿方）：10 个地面载具（5 激光车 + 5 机枪车）
    队伍1（蓝方）：10 个地面载具（5 激光车 + 5 机枪车）
    总计：20 个 RL 控制的智能体同时作战

【继承体系 — 菱形继承（Diamond Inheritance）】

┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│                    BaseEnv (base_env.py)                            │
│                      │ step() / reset() 抽象接口                     │
│                      ▼                                              │
│                 UhmapEnv (uhmap_env_wrapper.py)                     │
│               ┌─────┴─────┐                                        │
│               │           │  进程管理 / TCP 通信 / 生命周期         │
│               ▼           ▼                                        │
│     UhmapCommonFn      （本类直接也继承 UhmapEnv）                   │
│     (SubtaskCommonFn)        ▲                                     │
│       │ reset/step/make_obs │                                      │
│       │ gen_reward_and_win   │                                      │
│       ▼                      │                                      │
│   ┌──────────────────────────┴────────────────────────┐             │
│   │              UhmapLargeScale (本文件)              │             │
│   │                                                   │             │
│   │  覆盖的方法:                                       │             │
│   │    • gen_reward_and_win()  ← 大规模场景专用奖励规则 │             │
│   │    • make_obs()            ← CORE_DIM=23, 简化观测  │             │
│   │    • extract_key_gameobj() ← 关键物件提取          │             │
│   │    • init_ground()         ← 地面载具初始化         │             │
│   │    • init_air()            ← 空中单位初始化(预留)   │             │
│   │    • item_random_mv()      ← 可见性抖动(静态方法)   │             │
│   │    • get_binary_array()    ← UID二进制编码(静态方法)│             │
│   └───────────────────────────────────────────────────┘             │
└─────────────────────────────────────────────────────────────────────┘

【与 SubtaskCommonFn 默认实现的对比】

┌──────────────────────────┬─────────────────────┬──────────────────────┐
│ 特性                       │ SubtaskCommonFn     │ UhmapLargeScale      │
├──────────────────────────┼─────────────────────┼──────────────────────┤
│ 智能体数量                │ 通常 ~8-12          │ **20** (10 vs 10)   │
│ 兵种类型                  │ Ship + Waterdrop    │ RLA_CAR + CAR_Laser  │
│ CORE_DIM（单实体观测维度）  │ 38 (含数字拆分扩展)  │ **23** (精简版)     │
│ 观测邻居数                │ 10 (敌+我各5)       │ **11** (我1+友4+敌5+物1)│
│ 奖励函数                  │ Waterdrop vs Ship    │ 简化的 Destroyed 奖励 │
│ 胜负判定                  │ EndReason 多种情况   │ 同上 + 超时存活/HP判定│
│ 关键物件(GameObj)支持      │ 无                  │ **有** (MAX_OBJ=1)   │
│ 空中单位支持              │ 无                  │ **有** (init_air)     │
│ 动作格式                  │ Multi-Digit         │ Multi-Digit         │
└──────────────────────────┴─────────────────────┴──────────────────────┘

【配置来源：UhmapLargeScaleConf.py】

SubTaskConfig.agent_list 结构：
┌──────┬──────┬─────┬─────┬─────────────┬──────────────────┬──────────────────┐
│ team │ tid │ uid │ type            │ init_fn_name      │ 说明              │
├──────┼─────┼─────┼─────────────────┼───────────────────┼───────────────────┤
│ 0    │ 0-9 │ 0-9 │ RLA_CAR_Laser   │ init_ground       │ 绿方激光车(奇数tid)│
│ 0    │ 0-9 │ 0-9 │ RLA_CAR         │ init_ground       │ 绿方机枪车(偶数tid)│
│ 1    │ 0-9 │10-19│ RLA_CAR_Laser   │ init_ground       │ 蓝方激光车(奇数tid)│
│ 1    │ 0-9 │10-19│ RLA_CAR         │ init_ground       │ 蓝方机枪车(偶数tid)│
└──────┴─────┴─────┴─────────────────┴───────────────────┴───────────────────┘

关键参数:
    obs_vec_length = 23      # 单实体的核心观测维度
    obs_n_entity = 11        # 每个智能体的观测邻居数 (self=1 + ally=4 + hostile=5 + obj=1)
    ActionFormat = 'Multi-Digit'  # 动作编码格式
"""

# =============================================================================
# 标准库导入
# =============================================================================
import json      # JSON 序列化/反序列化（与 UE4 的 TCP 通信协议）
import copy      # 深拷贝（agent_property 初始化时避免污染默认配置 AgentPropertyDefaults）
import re        # 正则表达式（事件字符串解析——虽然本类的 gen_reward 直接用 dict 格式）
import inspect   # 内省工具（验证 SubTaskConfig 文件名与类名匹配）
import os        # 文件路径操作（os.basename 用于配置校验）

# =============================================================================
# 第三方库导入
# =============================================================================
import numpy as np

# =============================================================================
# 项目内部模块导入
# =============================================================================
# my_view: numpy 数组 reshape 工具（类似 np.reshape 但对连续性要求更宽松，
#         用于将拼接后的原始观测 reshape 为规整张量）
# repeat_at: 在指定维度重复数组（用于将 GameObj 观测广播到所有智能体的视角）
from UTIL.tensor_ops import my_view, repeat_at

# RawObsArray: 原始观测收集器——动态维度探测与高效拼接容器
from ...common.base_env import RawObsArray

# digit2act_dictionary: 数字→动作字典映射（Single-Digit 格式动作转换）
# AgentPropertyDefaults: 智能体属性默认值字典（UE4 FAgentProperty 的 Python 镜像）
from ..actset_lookup import digit2act_dictionary, AgentPropertyDefaults

# decode_action_as_string: Multi-Digit 格式动作解码为字符串（重复导入两次是遗留代码）
from ..actset_lookup import decode_action_as_string, decode_action_as_string

# Agent: UHMAP 智能体数据类——存储位置、速度、HP、存活状态等属性
from ..agent import Agent

# UhmapEnv: UHMAP 环境基类（进程管理、TCP 通信、生命周期控制）
# ScenarioConfig: 全局场景配置单例（含 N_AGENT_EACH_TEAM、obs_vec_length 等）
from ..uhmap_env_wrapper import UhmapEnv, ScenarioConfig

# UhmapLargeScaleConf: 本场景专属的子任务配置类（20 个智能体的 agent_list 定义）
from .UhmapLargeScaleConf import SubTaskConfig

# tear_num_arr: Cython 加速的数字拆分函数（已弃用注释状态，保留导入兼容性）
from .cython_func import tear_num_arr

# UhmapCommonFn: 子任务通用功能基类（提供默认的 reset/step/gen_reward/make_obs 骨架实现）
from .SubtaskCommonFn import UhmapCommonFn


# =============================================================================
# 核心类：UHMAP 大规模对抗场景
# =============================================================================
class UhmapLargeScale(UhmapCommonFn, UhmapEnv):
    """
    UHMAP 大规模地面/空地协同对抗场景环境
    
    【设计定位】
    这是 UHMAP 框架中用于测试多智能体算法在"大规模"设置下表现的基准场景。
    相比 SubtaskCommonFn 中的默认 Waterdrop/Ship 小规模场景，本场景的特点：
    
    1. 智能体数量翻倍（20 vs ~8-12），考验算法的可扩展性
    2. 异构兵种混合（RLA_CAR_Laser + RLA_CAR），需要策略处理不同能力单元
    3. 支持关键物件（GameObj）观测，引入额外的战略目标
    4. 精简的观测维度（CORE_DIM=23 vs 38），降低计算开销以支撑更多实体
    5. 支持地面和空中两种初始化模式（init_ground / init_air）
    
    【菱形继承说明】
    本类同时继承 UhmapCommonFn 和 UhmapEnv，形成菱形继承：
        BaseEnv → UhmapEnv ─┬→ UhmapLargeScale（本类）
                           └→ UhmapCommonFn ─→ UhmapLargeScale（本类）
    
    Python MRO（方法解析顺序）确保：
    - UhmapCommonFn.reset()/step() 优先于 UhmapEnv 的同名方法
    - 本类覆写的方法优先于两个父类
    """
    
    def __init__(self, rank):
        """
        初始化大规模对抗场景实例
        
        【执行流程】
        1. 调用父类 UhmapCommonFn.__init__() 完成基础初始化
           （包括 UE4 仿真进程启动、TCP 连接建立、ScenarioConfig 加载等）
        2. 预计算 observation_space 形状（通过 make_obs(get_shape=True)）
        3. 绑定本场景专属的 SubTaskConfig 配置
        4. 校验配置文件的命名规范
        
        【参数说明】
        ┌───────┬──────────────────────────────────────────────────────────┐
        │ 参数   │ 说明                                                     │
        ├───────┼──────────────────────────────────────────────────────────┤
        │ rank   │ 当前环境的进程编号（0 ~ num_threads-1），                 │
        │        │ 由 make_parallel_envs() 通过 env_args_dict_list 传入     │
        │        │ 用于区分同类型的多个并行环境实例                         │
        └───────┴──────────────────────────────────────────────────────────┘
        
        【返回值】
        无返回值。初始化完成后实例可直接调用 reset()/step()。
        
        【配置名校验逻辑】
        assert os.path.basename(inspect.getfile(SubTaskConfig)) == type(self).__name__+'Conf.py'
        
        这行断言确保：
        - 类名 "UhmapLargeScale" 对应的配置文件必须命名为 "UhmapLargeScaleConf.py"
        - 防止复制粘贴时忘记修改 import 路径导致的配置错误
        """
        super().__init__(rank)
        
        # 预计算观测空间形状：调用 make_obs 并传入 get_shape=True 标志
        # 此时不需要真实数据，只返回 CORE_DIM 维度值（整数 23）
        self.observation_space = self.make_obs(get_shape=True)
        
        # 绑定本场景的子任务配置（来自 UhmapLargeScaleConf.py）
        # 包含 agent_list（20 个智能体的 team/tid/type/init_fn 定义）、
        # obs_vec_length=23、obs_n_entity=11、ActionFormat='Multi-Digit'
        self.SubTaskConfig = SubTaskConfig
        
        # 安全校验：确保导入的 SubTaskConfig 类确实来自正确命名的配置文件
        # 例如 UhmapLargeScale 类必须对应 UhmapLargeScaleConf.py
        assert os.path.basename(inspect.getfile(SubTaskConfig)) == type(self).__name__+'Conf.py', \
                ('make sure you have imported the correct SubTaskConfig class')

    # =========================================================================
    # 关键物件提取
    # =========================================================================
    def extract_key_gameobj(self, resp):
        """
        从 UE4 响应中提取关键物件列表
        
        【功能说明】
        从 TCP 响应的 dataGlobal 字段中取出 keyObjArr（关键物件数组）。
        关键物件是指场景中的非智能体重要对象（如旗帜、据点、补给点等），
        它们不是由 RL 控制，但影响奖励或胜负判定。
        
        【参数说明】
        ┌──────┬────────────────────────────────────────────────────────┐
        │ 参数  │ 说明                                                    │
        ├──────┼────────────────────────────────────────────────────────┤
        │ resp │ UE4 返回的完整 JSON 响应字典，包含以下结构：              │
        │      │ {                                                      │
        │      │   'dataGlobal': {                                       │
        │      │     'keyObjArr': [ {uId, location, velocity, ...}, ... ],│
        │      |     'distanceMat': [[...]],                             │
        │      |     'events': ['<event>...</event>', ...],              │
        │      |   },                                                    │
        │      |   'dataPerAgent': [...],                                │
        │      | }                                                      │
        └──────┴────────────────────────────────────────────────────────┘
        
        【返回值】
        list: 关键物件字典列表，每个元素包含该物件的 uId、location、velocity 等
        
        【调用时机】
        由父类 UhmapEnv.parse_response_ob_info() 或 UhmapCommonFn.reset()/step()
        在每次收到 UE4 响应后调用，结果存入 self.key_obj 供 make_obs() 使用。
        """
        keyObjArr = resp['dataGlobal']['keyObjArr']
        return keyObjArr

    # =========================================================================
    # 奖励生成与胜负判定
    # =========================================================================
    def gen_reward_and_win(self, resp):
        """
        计算当前步骤/回合结束时的奖励和胜负结果
        
        【功能说明】
        解析 UE4 发送的事件流（Destroyed / EndEpisode），根据事件类型
        分配即时奖励并判定最终胜负。这是 RL 训练的核心信号源。
        
        【设计原则】
        - UE4 端只负责触发事件（谁被摧毁了、为什么结束），不定义具体数值
        - Python 端完全掌控奖励数值的设计（便于调参和 Ablation Study）
        - 奖励按队伍聚合（RewardAsUnity 模式），每队一个标量 reward
        
        【参数说明】
        resp: UE4 的完整 JSON 响应字典（同 extract_key_gameobj）
        
        【返回值】
        tuple: (reward_list, WinningResult_dict)
            - reward_list: [team0_reward, team1_reward] 浮点数列表
            - WinningResult_dict: {'team_ranking': [...], 'end_reason': str} 或 None
        
        【事件处理流程图】
        ┌─────────────────────────────────────────────────────────────────┐
        │  遍历 events[]                                                  │
        │      │                                                          │
        │      ├──► 'Destroyed' 事件                                     │
        │      │     被毁方:  reward -= 0.05  (惩罚被击杀)                │
        │      │     击杀方:  reward += 0.10  (鼓励击杀，击杀>死亡)        │
        │      │                                                          │
        │      └──► 'EndEpisode' 事件（回合结束）                          │
        │            │                                                     │
        │            ├── WinTeam >= 0（明确胜负）                          │
        │            │     胜方:  reward += 1.0  (大额胜利奖励)            │
        │            │     负方:  reward -= 1.0  (大额失败惩罚)            │
        │            │     返回 team_ranking                               │
        │            │                                                     │
        │            └── WinTeam < 0（超时平局）                           │
        │                  ↓                                              │
        │            第1层判定: 存活人数多的队伍胜                           │
        │                  ↓ (如果人数相同)                                 │
        │            第2层判定: 总 HP 高的队伍胜                            │
        │                  ↓ (如果 HP 也相同)                              │
            │            第3层判定: 完全平局 WinTeam=-1, 双方 reward=-1     │
        └─────────────────────────────────────────────────────────────────┘
        
        【超时判定的三级优先级】
        当 episode 因超时而结束时（WinTeam < 0）：
        
        ┌────────────────┬───────────────────────────────────────────────┐
        │ 优先级          │ 判定规则                                       │
        ├────────────────┼───────────────────────────────────────────────┤
        │ 1. 存活人数     │ agents_left_each_team[win] > [lose]           │
        │                │ 人多者胜（生存是第一要务）                       │
        ├────────────────┼───────────────────────────────────────────────┤
        │ 2. 总 HP       │ hp_each_team[win] > [lose]                     │
        │                │ 人数相同时，剩余血量多者胜（代表战斗表现更好）   │
        ├────────────────┼───────────────────────────────────────────────┤
                │ 3. 完全平局   │ WinTeam = -1, 双方 reward = -1             │
                │                │ 人数和 HP 都相同，视为双输（避免双方都不进攻）│
                └────────────────┴───────────────────────────────────────────────┘
        """
        # 初始化每队奖励为 0
        reward = [0]*self.n_teams
        
        # 提取全局事件列表（包含 Destroyed 和 EndEpisode 事件字符串）
        events = resp['dataGlobal']['events']
        WinningResult = None
        
        for event in events: 
            # 解析 XML 风格的事件字符串为字典
            # 例: "<Event>Destroyed</Event><UID>3</UID>" → {'Event':'Destroyed', 'UID':3}
            event_parsed = self.parse_event(event)
            
            # ---- 事件类型1: 智体被摧毁 ----
            if event_parsed['Event'] == 'Destroyed':
                # 找到被摧毁智能体所属的队伍
                team = self.find_agent_by_uid(event_parsed['UID']).team
                # 被摧毁方的队伍扣分（轻微惩罚）
                reward[team]    -= 0.05
                # 对手方加分（击杀收益 > 死亡损失，鼓励主动交战）
                reward[1-team]  += 0.10
            
            # ---- 事件类型2: 回合结束 ----
            if event_parsed['Event'] == 'EndEpisode':
                EndReason = event_parsed['EndReason']
                WinTeam = int(event_parsed['WinTeam'])
                
                if WinTeam < 0: 
                    # ===== 超时结束：Python 端自行判定胜负 =====
                    
                    # 第1层：统计每队存活的智能体数量
                    agents_left_each_team = [0 for _ in range(self.n_teams)]
                    for a in self.agents:
                        if a.alive: agents_left_each_team[a.team] += 1
                    WinTeam = np.argmax(agents_left_each_team)

                    # <<1>> 如果两队存活人数相等 → 进入第2层
                    if agents_left_each_team[WinTeam] == agents_left_each_team[1-WinTeam]:
                        # 第2层：统计每队存活智能体的总 HP
                        hp_each_team = [0 for _ in range(self.n_teams)]
                        for a in self.agents:
                            if a.alive: hp_each_team[a.team] += a.hp
                        WinTeam = np.argmax(hp_each_team)

                        # <<2>> 如果总 HP 也相等 → 进入第3层（完全平局）
                        if hp_each_team[WinTeam] == hp_each_team[1-WinTeam]:
                            WinTeam = -1
                
                # 根据最终判定的 WinTeam 构建返回结果
                if WinTeam >= 0:
                    # 有明确胜者
                    WinningResult = {
                        "team_ranking": [0,1] if WinTeam==0 else [1,0],
                        "end_reason": EndReason
                    }
                    # 胜负奖励（大额稀疏奖励，驱动长期策略学习）
                    reward[WinTeam] += 1
                    reward[1-WinTeam] -= 1
                else:
                    # 完全平局（超时 + 人数相等 + HP 相等）
                    WinningResult = {
                        "team_ranking": [-1, -1],  # -1 表示无排名（平局）
                        "end_reason": EndReason
                    }
                    # 双方都给负奖励（惩罚消极避战行为）
                    reward = [-1 for _ in range(self.n_teams)]
        
        return reward, WinningResult

    # =========================================================================
    # 辅助工具函数（静态方法）
    # =========================================================================
    @staticmethod
    def item_random_mv(src, dst, prob=0, rand=False):
        """
        可见性抖动工具——按概率将可见项移入不可见组（模拟传感器噪声）
        
        【功能说明】
        在邻居选择算法中，已经按距离排序分出了「可见」(src) 和「不可见」(dst) 两组索引。
        本函数模拟传感器的不可靠性：以 prob 概率随机把一些可见项"误判"为不可见，
        从而增强策略对传感器噪声的鲁棒性。
        
        【参数说明】
        ┌──────┬──────────────────────────────────────────────────────────┐
        │ 参数  │ 说明                                                     │
        ├──────┼──────────────────────────────────────────────────────────┤
        │ src  │ 可见项索引的一维 numpy 数组（将被从中移出元素）            │
        │ dst  │ 不可见项索引的一维 numpy 数组（将被追加移入的元素）        │
        │ prob │ 每个可见项被移入不可见组的概率（0.0 = 不移动，0.3 = 30%） │
        │ rand │ 是否在移动前对 src 进行随机打乱（False = 只移动末尾元素）  │
        └──────┴──────────────────────────────────────────────────────────┘
        
        【返回值】
        tuple: (src_new, dst_new) —— 移动后的新可见组和不可见组
        
        【示例】
        >>> src = np.array([3, 5, 7, 9])    # 4个可见邻居
        >>> dst = np.array([1, 2])          # 2个不可见邻居
        >>> new_src, new_dst = item_random_mv(src, dst, prob=0.25)
        # 假设随机选中了 1 个元素移动:
        # new_src = [3, 5, 9]               # 剩余3个可见
        # new_dst = [1, 2, 7]               # 7被移入了不可见组
        """
        assert len(src.shape)==1; assert len(dst.shape)==1
        if rand: np.random.shuffle(src)
        len_src = len(src)
        # 统计本次应该移动多少个元素（伯努利试验）
        n_mv = (np.random.rand(len_src) < prob).sum()
        # 取出 src 末尾 n_mv 个元素作为待移动项
        item_mv = src[range(len_src-n_mv,len_src)]
        # 截取 src 中保留的部分
        src = src[range(0,0+len_src-n_mv)]
        # 将待移动项拼接到 dst 末尾
        dst = np.concatenate((item_mv, dst))
        return src, dst

    @staticmethod
    def get_binary_array(n_int, n_bits=8, dtype=np.float32):
        """
        整数→二进制位展开（用于 UID 编码为观测特征）
        
        【功能说明】
        将一个整数数组中的每个整数展开为其二进制表示的各位，
        结果是一个二维数组，额外增加了一个 n_bits 维度。
        这使得 UID 这种离散标识符可以被神经网络直接处理。
        
        【参数说明】
        ┌────────┬────────────────────────────────────────────────────────┐
        │ 参数    │ 说明                                                    │
        ├────────┼────────────────────────────────────────────────────────┤
        │ n_int   │ 整数 numpy 数组，如 np.arange(n_agents) = [0,1,2,...19]│
        │ n_bits  │ 二进制位数（输出每个整数的位宽），默认 8 位              │
        │ dtype   │ 输出数据类型，默认 float32（适配神经网络输入）           │
        └────────┴────────────────────────────────────────────────────────┘
        
        【返回值】
        numpy.ndarray: shape=(len(n_int), n_bits)，dtype=float32
        每行是对应输入整数的二进制表示（低位在前）
        
        【示例】
        >>> get_binary_array(np.array([0, 3, 7]), n_bits=4)
        array([[0., 0., 0., 0.],   # 0 = 0000₂
               [1., 1., 0., 0.],   # 3 = 0011₂（注意：低位在前！）
               [1., 1., 1., 0.]])  # 7 = 0111₂
        
        【在本场景中的使用】
        make_obs() 用此方法将 20 个智能体的 UID (0~19) 展开为 10 位二进制向量，
        作为观测的第一部分特征，帮助神经网络区分不同智能体的身份。
        """
        arr = np.zeros((*n_int.shape, n_bits), dtype=dtype)
        for i in range(n_bits):
            arr[:, i] = (n_int%2==1).astype(int)  # 取最低位
            n_int = n_int / 2                      # 右移一位
            n_int = n_int.astype(np.int8)           # 转回整数
        return arr

    # =========================================================================
    # 观测构建（核心方法——最复杂的方法之一）
    # =========================================================================
    def make_obs(self, resp=None, get_shape=False):
        """
        构建大规模场景的多智能体观测张量
        
        【功能说明】
        将 UE4 返回的原始 JSON 数据转换为神经网络可用的规整张量。
        本方法是整个 RL 流程中数据量最大、计算最密集的部分。
        
        【输出形状】
        (n_agents, obs_n_entity, CORE_DIM) = (20, 11, 23)
        
        即每个智能体看到：
        ┌──────────┬──────────────┬───────────────────────────────┐
        │ 区域      │ 邻居数        │ 内容                          │
        ├──────────┼──────────────┼───────────────────────────────┤
        │ Self     │ 1            │ 自己的完整特征                 │
        │ Ally     │ 4            │ 己方队友（距离最近的4个）       │
        │ Hostile  │ 5            │ 敌方敌人（距离最近的5个）       │
        │ GameObj  │ 1            │ 关键物件（如有）                │
        │ 合计     │ **11** (=obs_n_entity) │                      │
        └──────────┴──────────────┴───────────────────────────────┘
        
        【CORE_DIM=23 的特征分解】
        ┌──────────┬───────┬────────────────────────────────────┐
        │ 索引范围  │ 维度  │ 特征内容                             │
        ├──────────┼───────┼────────────────────────────────────┤
        │ [0:10]   │ 10    │ UID 二进制编码（身份标识）            │
        │ [10]     │ 1     │ index_in_team（队内序号）            │
        │ [11]     │ 1     │ team（所属队伍编号）                 │
        │ [12]     │ 1     │ alive（是否存活布尔值）             │
        │ [13]     │ 1     │ uid_remote（远程UID）               │
        │ [14:17]  │ 3     │ pos3d（x,y,z 三维位置）             │
        │ [17:20]  │ 3     │ vel3d（x,y,z 三维速度）             │
        │ [20]     │ 1     │ hp（生命值）                         │
        │ [21]     │ 1     │ yaw（偏航角/朝向）                   │
        │ [22]     │ 1     │ max_speed（最大移动速度）            │
        ├──────────┼───────┼────────────────────────────────────┤
        │ 合计      │ **23** │ = CORE_DIM                         │
        └──────────┴───────┴────────────────────────────────────┘
        
        【邻居选择算法详解】
        
        ┌─────────────────────────────────────────────────────────────────┐
        │                    单智能体的邻居选择流程                         │
        │                                                                  │
        │   所有其他智能体                                                    │
        │       │                                                           │
        │       ▼                                                           │
        │   ┌─────────────┐                                                │
        │   │ 按距离排序   │  np.argsort(distance_matrix[i,:])              │
        │   └──────┬──────┘                                                │
        │          │                                                        │
        │     ┌────┴────┐                                                   │
        │     ▼         ▼                                                   │
        │  ┌──────┐  ┌───────┐                                            │
        │  │敌方   │  │己方   │  按 team_belonging 分组                    │
        │  └──┬───┘  └───┬───┘                                            │
        │     │         │                                                  │
        │     ▼         │                                                  │
        │  取最近5个    │                                                  │
        │  ┌───┴───┐   │                                                  │
        │  │可见筛选 │   │  distance <= OBS_RANGE_PYTHON_SIDE(1500) ?     │
        │  │alive筛 │   │  alive == True ?                                  │
        │  └───┬───┘   │                                                  │
        │      │       │                                                  │
        │      ▼       ▼                                                  │
        │  ┌─────────────────────┐                                        │
        │  │ 可见的放前，不可见的放后 │  (item_random_mv 抖动)              │
        │  │ 不足的用 NaN padding  │                                        │
        │  └──────────┬──────────┘                                         │
        │             │                                                    │
        │             ▼                                                    │
        │   ┌─────────────────────┐                                        │
        │   │ 最终观测: (11, 23)   │  [self|ally×4|hostile×5|obj×1]        │
        │   └─────────────────────┘                                        │
        └─────────────────────────────────────────────────────────────────┘
        
        【参数说明】
        ┌──────────┬─────────────────────────────────────────────────────┐
        │ 参数      │ 说明                                                │
        ├──────────┼─────────────────────────────────────────────────────┤
        │ resp      │ UE4 的完整 JSON 响应（None 时从缓存读取）            │
        │ get_shape │ True=仅返回 CORE_DIM 整数（__init__ 时预计算用）    │
        │           │ False=构建完整观测张量（正常 step/reset 时调用）     │
        └──────────┴─────────────────────────────────────────────────────┘
        
        【返回值】
        - get_shape=True: int (CORE_DIM 值，即 23)
        - get_shape=False: np.ndarray, shape=(n_agents, 11, 23), dtype=float32
          已死亡的智能体整行填充 NaN
        """
        # ========== 核心观测维度常量 ==========
        CORE_DIM = 23  # 单实体的特征维度（与 UhmapLargeScaleConf.obs_vec_length 一致）
        assert ScenarioConfig.obs_vec_length == CORE_DIM
        
        # __init__ 时仅返回维度值，不进行实际计算
        if get_shape:
            return CORE_DIM

        # ========== 场景特定的临时参数 ==========
        OBS_RANGE_PYTHON_SIDE = 1500  # Python 侧的可见范围阈值（单位：UE4 世界单位）
                                    # 距离超过此值的邻居被视为"不可见"但仍可能进入观测
        MAX_NUM_OPP_OBS = 5         # 每个智能体可观察的最大敌方邻居数
        MAX_NUM_ALL_OBS = 5         # 每个智能体可观察的最大己方邻居数（不含自己）
                                   # 所以己方区域总共 = 1(自己) + 4(队友) = 5 个位置

        # ========== Step 1: 收集所有智能体的位置信息 ==========
        pos3d_arr = np.zeros(shape=(self.n_agents, 3), dtype=np.float32)
        for i, agent in enumerate(self.agents): 
            pos3d_arr[i] = agent.pos3d  # 从 Agent 对象获取最新三维坐标

        # 使用 UE4 引擎端预计算的距离矩阵（比 Python 端重新算更快）
        # dis_mat shape = (n_agents, n_agents), dis_mat[i][j] = agent_i 到 agent_j 的欧氏距离
        dis_mat = resp['dataGlobal']['distanceMat']

        # 将死亡智能体的距离设为无穷大（排除在邻居选择之外）
        alive_all = np.array([agent.alive for agent in self.agents])
        try:
            dis_mat[~alive_all,:] = +np.inf  # 死亡的智能体到任何人的距离都是 inf
            dis_mat[:,~alive_all] = +np.inf  # 任何人到死亡智能体的距离也是 inf
        except:
            pass

        # 获取每个智能体的队伍归属（用于区分敌我）
        team_belonging = np.array([agent.team for agent in self.agents])

        # ========== Step 2: 构建所有智能体的原始特征向量 ==========
        # RawObsArray 是高效容器：首次调用自动探测维度，后续复用预分配空间
        obs_arr = RawObsArray(key='Agent')

        # 缓存 UID 二进制编码（只计算一次，之后所有 reset 复用）
        # shape = (n_agents, 10): 每个 UID 用 10 位二进制表示（足够覆盖 0~1023）
        if not hasattr(self, "uid_binary"):
            self.uid_binary = self.get_binary_array(np.arange(self.n_agents), 10)

        # 为每个智能体构建 CORE_DIM=23 维的特征向量
        for i, agent in enumerate(self.agents):
            assert agent.location is not None  # 确保位置已初始化
            assert agent.uid == i               # 确保 UID 与索引一致（不变量）

            # --- 区块A: UID 二进制编码 (10维) ---
            # 将离散的整数 UID 展开为二进制特征，让网络能识别"是谁"
            obs_arr.append(
                self.uid_binary[i]  # shape=(10,), 元素 ∈ {0.0, 1.0}
            )

            # --- 区块B: 基础属性标量 (4维, 索引10-13) ---
            obs_arr.append([
                agent.index,      # 10: 队内序号（0~9）
                agent.team,       # 11: 所属队伍（0 or 1）
                agent.alive,      # 12: 存活状态（True/False → 1.0/0.0）
                agent.uid_remote, # 13: 远程 UID（UE4 端的全局唯一 ID）
            ])

            # --- 区块C: 三维位置 (3维, 索引14-16) ---
            obs_arr.append(
                agent.pos3d  # shape=(3,), [x, y, z]
                # 注释掉的旧方案: tear_num_arr(agent.pos3d, n_digits=6, base=10, mv_left=0)
                # 旧方案会将每个浮点数拆分为 6 位十进制数字（3*6=18 维），
                # 新方案直接传原始浮点数（3 维），大幅压缩观测维度
            )

            # --- 区块D: 三维速度 (3维, 索引17-19) ---
            obs_arr.append(
                agent.vel3d  # shape=(3,), [vx, vy, vz]
            )

            # --- 区块E: 战斗属性 (3维, 索引20-22) ---
            obs_arr.append([
                agent.hp,        # 20: 当前生命值
                agent.yaw,       # 21: 偏航角（朝向角度，弧度或角度）
                agent.max_speed, # 22: 最大移动速度（区分兵种的重要特征）
            ])

        # 将 RawObsArray 的 list 拼接为规整的 ndarray
        obs_ = obs_arr.get()  # shape = (n_agents, 23)
        new_obs = my_view(obs_, [self.n_agents, -1])  # reshape 确保二维
        assert CORE_DIM == new_obs.shape[-1]  # 断言最后维度确实是 23

        # ========== Step 3: 为每个智能体组装邻居观测 ==========
        # OBS_ALL_AGENTS: 最终输出张量
        # shape = (n_agents, MAX_NUM_ALL_OBS+MAX_NUM_OPP_OBS+可能的GameObj, CORE_DIM)
        #         = (n_agents, 5+5(+1), 23)  = (n_agents, 11(或12), 23)
        OBS_ALL_AGENTS = np.zeros(shape=(
            self.n_agents, 
            MAX_NUM_OPP_OBS+MAX_NUM_ALL_OBS,  # 5 + 5 = 10（不含自己，不含GameObj）
            CORE_DIM
        ))

        # ----- 为每个智能体选择邻居并排列 -----
        for i, agent in enumerate(self.agents):
            # 死亡智能体的观测全部置为 NaN（后续 mask 掉）
            if not agent.alive:
                OBS_ALL_AGENTS[i, :] = np.nan
                continue

            # --- 当前智能体 i 到所有人的距离 ---
            dis2all = dis_mat[i, :]  # shape=(n_agents,)
            
            # 创建队友掩码：True 表示属于同一队（包含自己）
            is_ally = (team_belonging == agent.team)

            # ════════════════════════════════════════════════
            # 区域1: 敌方邻居（Hostile）— 最多 5 个
            # ════════════════════════════════════════════════
            # 从距离矩阵中筛选敌方（取反 is_ally）
            a2h_dis = dis2all[~is_ally]       # 到所有敌人的距离
            h_alive = alive_all[~is_ally]      # 敌人存活状态
            h_feature = new_obs[~is_ally]      # 敌人的特征向量 (23维)

            # 按距离升序排序，取最近的前 MAX_NUM_OPP_OBS=5 个
            h_iden_sort  = np.argsort(a2h_dis)[:MAX_NUM_OPP_OBS]
            a2h_dis_sorted = a2h_dis[h_iden_sort]     # 排序后的距离
            h_alive_sorted = h_alive[h_iden_sort]     # 排序后的存活状态
            h_feature_sorted = h_feature[h_iden_sort]  # 排序后的特征

            # 可见性掩码：距离 <= 1500 且 存活 = 可见
            h_vis_mask = (a2h_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & h_alive_sorted
            
            # 分离可见组和不可见组
            h_vis_index = h_iden_sort[h_vis_mask]    # 可见的敌方索引
            h_invis_index = h_iden_sort[~h_vis_mask]  # 不可见的敌方索引
            
            # 可见性抖动（当前 prob=0, 即不移动；rand=True 表示打乱后再取末尾）
            h_vis_index, h_invis_index = self.item_random_mv(
                src=h_vis_index, dst=h_invis_index, prob=0, rand=True
            )
            
            # 合并为有序序列：可见在前，不可见在后
            h_ind = np.concatenate((h_vis_index, h_invis_index))
            
            # 构建掩码：可见区域保持原值，不可见区域清零
            # 原理: <0 的 index 来自 h_vis_index（正常索引>=0）→ False → 不清零
            #        >=0 的 index 来自 h_invis_index（正常索引>=0）→ True → 清零
            h_msk = np.concatenate((h_vis_index<0, h_invis_index>=0))
            a2h_feature_sort = h_feature[h_ind]
            a2h_feature_sort[h_msk] = 0  # 不可见邻居的特征归零（但保留位置信息）

            # 不足 MAX_NUM_OPP_OBS 时用 NaN padding 填充（表示"没有这个邻居"）
            if len(a2h_feature_sort) < MAX_NUM_OPP_OBS:
                a2h_feature_sort = np.concatenate((
                    a2h_feature_sort, 
                    np.ones(shape=(MAX_NUM_OPP_OBS-len(a2h_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)

            # ════════════════════════════════════════════════
            # 区域2: 己方邻居（Ally + Self）— 最多 5 个（含自己）
            # ════════════════════════════════════════════════
            a2f_dis = dis2all[is_ally]       # 到己方（含自己）的距离
            f_alive = alive_all[is_ally]      # 己方存活状态
            f_feature = new_obs[is_ally]      # 己方特征向量

            # 按距离排序，取最近的前 MAX_NUM_ALL_OBS=5 个（第一个一定是自己，因为距离=0）
            f_iden_sort  = np.argsort(a2f_dis)[:MAX_NUM_ALL_OBS]
            a2f_dis_sorted = a2f_dis[f_iden_sort]
            f_alive_sorted = f_alive[f_iden_sort]

            # 可见性筛选（同敌方逻辑）
            f_vis_mask = (a2f_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & f_alive_sorted
            f_vis_index = f_iden_sort[f_vis_mask]

            # 特殊处理：把自己从"可见队友"中分离出来，始终排在第一位
            self_vis_index = f_vis_index[:1]   # 第一个（距离=0）= 自己
            f_vis_index = f_vis_index[1:]      # 其余才是真正的队友

            # 不可见的队友
            f_invis_index = f_iden_sort[~f_vis_mask]

            # 可见性抖动
            f_vis_index, f_invis_index = self.item_random_mv(
                src=f_vis_index, dst=f_invis_index, prob=0, rand=True
            )
            
            # 合并顺序：自己 | 可见队友 | 不可见队友
            f_ind = np.concatenate((self_vis_index, f_vis_index, f_invis_index))
            
            # 构建掩码：自己不清零，可见队友不清零，不可见队友清零
            f_msk = np.concatenate((
                self_vis_index < 0,   # 自己（永远 False，永不清零）
                f_vis_index < 0,      # 可见队友（False，不清零）
                f_invis_index >= 0    # 不可见队友（True，清零）
            ))
            self_ally_feature_sort = f_feature[f_ind]
            self_ally_feature_sort[f_msk] = 0

            # 不足时 NaN padding
            if len(self_ally_feature_sort) < MAX_NUM_ALL_OBS:
                self_ally_feature_sort = np.concatenate((
                    self_ally_feature_sort, 
                    np.ones(shape=(MAX_NUM_ALL_OBS-len(self_ally_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)
            
            # 将己方区域(5)和敌方区域(5)拼接为完整的邻居观测(10)
            OBS_ALL_AGENTS[i,:] = np.concatenate((self_ally_feature_sort, a2h_feature_sort), axis = 0)

        # ========== Step 4: 追加关键物件（GameObj）观测 ==========
        # 关键物件是场景中的非智能体目标（如据点、资源点等）
        MAX_OBJ_NUM_ACCEPT = 1  # 最多接受 1 个关键物件的观测
        self.N_Obj = len(self.key_obj)  # 从 extract_key_gameobj() 获取的关键物件总数
        
        if self.N_Obj > 0:
            OBJ_UID_OFFSET = 32768  # UE4 中关键物件的 UID 偏移量（智能体 UID < 32768）

            # 用新的 RawObsArray 收集关键物件的特征
            obs_arr = RawObsArray(key = 'GameObj')

            for i, obj in enumerate(self.key_obj):
                # 校验物件 UID 符合预期偏移
                assert obj['uId'] - OBJ_UID_OFFSET == i
                
                # --- 物件 UID 二进制编码 (10维) ---
                # 注意：使用负号的 uid_binary（与智能体 UID 区分）
                obs_arr.append(
                    -self.uid_binary[i]
                )
                
                # --- 物件基础属性 (4维) ---
                obs_arr.append([
                    obj['uId'] - OBJ_UID_OFFSET,    # 物件局部ID（类似 index）
                    -1,                               # team = -1（不属于任何队伍）
                    True,                             # alive = True（物件通常不会"死亡"）
                    obj['uId'] - OBJ_UID_OFFSET,     # uid_remote
                ])
                
                # --- 物件位置 (3维) ---
                obs_arr.append([
                    obj['location']['x'], 
                    obj['location']['y'], 
                    obj['location']['z']
                ])

                # --- 物件速度 + 其他属性 (6维) ---
                obs_arr.append([
                    obj['velocity']['x'],   # x方向速度
                    obj['velocity']['y'],   # y方向速度
                    obj['velocity']['z'],   # z方向速度
                    -1,                     # hp = -1（物件无血量概念）
                    obj['rotation']['yaw'], # 偏航角
                    0,                      # max_speed = 0（物件不动或特殊值）
                ])

            # reshape 为 (N_Obj, 23) 并截取最多 MAX_OBJ_NUM_ACCEPT 个
            OBS_GameObj = my_view(obs_arr.get(), [len(self.key_obj), -1])
            OBS_GameObj = OBS_GameObj[:MAX_OBJ_NUM_ACCEPT, :]
            
            # 广播到所有智能体的视角（每个智能体看到相同的物件信息）
            OBS_GameObj = repeat_at(OBS_GameObj, insert_dim=0, n_times=self.n_agents)
            
            # 拼接到已有观测的末尾: (n_agents, 10, 23) + (n_agents, 1, 23) → (n_agents, 11, 23)
            OBS_ALL_AGENTS = np.concatenate((OBS_ALL_AGENTS, OBS_GameObj), axis=1)

        return OBS_ALL_AGENTS

    # =========================================================================
    # 地面载具初始化函数
    # =========================================================================
    def init_ground(self, agent_info, pos_ro):
        """
        地面载具（RLA_CAR / RLA_CAR_Laser）的初始化参数构造器
        
        【功能说明】
        根据 agent_info 中的团队、序号信息，计算该地面载具的初始位置、朝向、
        以及各项物理属性（速度、血量、射程等），返回符合 UE4 FAgentProperty 格式的字典。
        此字典将在 reset() 阶段通过 TCP 发送给 UE4，指导引擎在地图上"出生"该智能体。
        
        【部署阵型示意图】
        以队伍0（绿方）为例，10 个地面载具的初始部署：
        
        ┌──────────────────────────────────────────────────────┐
        │                                                      │
        │   y = +2400 (队伍0前方)                              │
        │      ┌───┐  ┌───┐  ┌───┐  ┌───┐  ┌───┐             │
        │      │T2 │  │T4 │  │T6 │  │T8 │  │T10│  (偶数tid,   │
        │      └───┘  └───┘  └───┘  └───┘  └───┘    第2列)   │
        │      ┌───┐  ┌───┐  ┌───┐  ┌───┐  ┌───┐             │
        │      │T1 │  │T3 │  │T5 │  │T7 │  │T9  │  (奇数tid,   │
        │      └───┘  └───┘  └───┘  └───┘  └───┘    第1列)   │
        │                                                      │
        │   ────────────────── x=0 ──────────────────           │
        │                                                      │
        │   y = -2400 (队伍1前方，镜像部署)                     │
        │      （同上布局，面朝对方）                            │
        │                                                      │
        │   两队之间距离 ≈ 4800 单位                           │
        │   同队相邻载具间距 = 800 单位（x方向）                │
        │   同队前后间距 = 400 单位（y方向，2列布局）           │
        └──────────────────────────────────────────────────────┘
        
        【参数说明】
        ┌────────────┬──────────────────────────────────────────────────┐
        │ 参数         │ 说明                                             │
        ├────────────┼──────────────────────────────────────────────────┤
        │ agent_info  │ 来自 SubTaskConfig.agent_list[i] 的字典，包含：   │
        │             │   - type: 'RLA_CAR_Laser' 或 'RLA_CAR'          │
        │             │   - team: 队伍编号 (0 或 1)                      │
        │             │   - tid:  队内序号 (0~9)                         │
        │             │   - uid:  全局唯一 ID (0~19)                     │
        │ pos_ro      │ 全局随机旋转角（由 reset() 生成），用于旋转整个   │
        │             │ 部署阵型，增加开局多样性（domain randomization） │
        └────────────┴──────────────────────────────────────────────────┘
        
        【返回值】
        dict: UE4 FAgentProperty 字典，包含约 20 个字段
        
        【两种载具的属性对比】
        ┌─────────────────────┬──────────────────┬───────────────────┐
        │ 属性                  │ RLA_CAR_Laser    │ RLA_CAR           │
        ├─────────────────────┼──────────────────┼───────────────────┤
        │ MaxMoveSpeed         │ 720              │ 600               │
        │ AgentHp              │ 95~105 (随机)    │ 145~155 (随机)    │
        │ PerceptionRange      │ 2000             │ 2500              │
        │ GuardRange           │ 1400             │ 1700              │
        │ FireRange            │ 750              │ 1400              │
        │ WeaponCD             │ 1 (快)           │ 1 (快)            │
        │ ExplodeDmg           │ 20               │ 20                │
        │ 特点                 │ 高速低血短射程    │ 低速高血长射程    │
        │ 定位                 │ 突击/侦察         │ 坦克/火力支援     │
        └─────────────────────┴──────────────────┴───────────────────┘
        """
        N_COL = 2  # 部署列数（2列交错布局）
        agent_class = agent_info['type']   # 载具类型: 'RLA_CAR_Laser' 或 'RLA_CAR'
        team = agent_info['team']          # 队伍: 0 (绿方) 或 1 (蓝方)
        n_team_agent = 10                  # 每队的智能体数量（硬编码，匹配配置）
        tid = agent_info['tid']            # 队内序号: 0 ~ 9
        uid = agent_info['uid']            # 全局 UID: 0 ~ 19
        
        # === 计算初始位置（未旋转变换前）===
        # X 方向: 以中心线(x=0)为基准，向两侧展开
        #   tid=0,1 → x=-1600; tid=2,3 → x=-800; tid=4,5 → x=0; ...
        x = 0 + 800*(tid - n_team_agent//2) // N_COL
        
        # Y 方向:
        #   第1列(tid奇数): y = +2400 (队伍0) / -2400 (队伍1) → 前排
        #   第2列(tid偶数): y = +2800 (队伍0) / -2800 (队伍1) → 后排
        y = (400 * (tid % N_COL) + 2000) * (-1)**(team+1)
        
        # 应用整体旋转变换（绕原点旋转 pos_ro 弧度）
        # 使每次 reset 的部署朝向不同，增强泛化能力
        x, y = np.matmul(
            np.array([x, y]), 
            np.array([[np.cos(pos_ro), -np.sin(pos_ro)], 
                     [np.sin(pos_ro), np.cos(pos_ro)]])
        )
        
        z = 500  # 高度略高于地面（防止 UE4 物理引擎穿透地面检测失败）
        
        # 朝向: 绿方朝右(东, yaw=90°)，蓝方朝左(西, yaw=-90°)，面对面布阵
        yaw = 90 if team==0 else -90
        
        # 安全检查: 确保位置在地图边界内（地图范围 ±15000）
        assert np.abs(x) < 15000.0 and np.abs(y) < 15000.0
        
        # 从默认模板深拷贝（避免污染全局默认值）
        agent_property = copy.deepcopy(AgentPropertyDefaults)
        
        # 更新为本智能体的特定属性
        agent_property.update({
                'DebugAgent': False,
                # 最大移动速度（Laser 车更快，适合突击）
                'MaxMoveSpeed':  720          if agent_class == 'RLA_CAR_Laser' else 600,
                # 缩放比例（影响碰撞体积和质量，谨慎修改！）
                'AgentScale'  : { 'x': 1,  'y': 1, 'z': 1, },
                # 闪避概率（0.0 = 不闪避，完全依赖策略躲避攻击）
                "DodgeProb": 0.0,
                # 死亡时的爆炸伤害（对周围单位的溅射伤害）
                "ExplodeDmg": 20,           
                # 队伍归属
                'AgentTeam': team,
                # UE4 蓝图类名（决定加载哪个模型/材质/AI行为树）
                'ClassName': agent_class,
                # 武器冷却时间（秒）
                'WeaponCD': 1,
                # 感知半径（发现敌人最远距离）
                "PerceptionRange":  2000       if agent_class == 'RLA_CAR_Laser' else 2500,
                # 警戒半径（进入此范围开始瞄准/追踪）
                "GuardRange":       1400       if agent_class == 'RLA_CAR_Laser' else 1700,
                # 开火半径（在此范围内可以射击）
                "FireRange":        750        if agent_class == 'RLA_CAR_Laser' else 1400,
                # 调试用字段：记录感知/警戒/开火的三环半径（供 UE4 日志调试）
                'RSVD1': '-Ring1=2000 -Ring2=1400 -Ring3=750' if agent_class == 'RLA_CAR_Laser' else '-Ring1=2500 -Ring2=1700 -Ring3=1400',
                # 行为树初始状态指令
                # AsFarAsPossible: 尽可能远离指定点（用于初始散开行为）
                'RSVD2': '-InitAct=ActionSet2::Idle;AsFarAsPossible',
                # 生命值（带小幅随机扰动，避免所有单位完全相同）
                'AgentHp': np.random.randint(low=95, high=105) if agent_class == 'RLA_CAR_Laser' 
                            else np.random.randint(low=145, high=155),
                # 队内排名（用于 UE4 端的小队编组逻辑）
                'IndexInTeam': tid, 
                # 全局唯一标识符
                'UID': uid, 
                # 显示颜色（绿方=绿色，蓝方=蓝色）
                'Color': '(R=0,G=1,B=0,A=1)' if team==0 else '(R=0,G=0,B=1,A=1)',
                # 初始出生位置
                'InitLocation': { 'x': x,  'y': y, 'z': z, },
                # 初始朝向
                'InitRotator': { 'pitch': 0,  'roll': 0, 'yaw': yaw, },
        }),
        return agent_property

    # =========================================================================
    # 空中载具初始化函数（预留接口）
    # =========================================================================
    def init_air(self, agent_info, pos_ro):
        """
        空中单位（飞机/无人机）的初始化参数构造器
        
        【功能说明】
        与 init_ground() 结构完全相同的空中版本，适用于空地协同对抗场景。
        当前 UhmapLargeScaleConf 配置中所有智能体都使用 init_ground(),
        此函数预留用于未来添加空中单位（如无人机侦察、战斗机护航等）。
        
        【与 init_ground() 的关键差异】
        ┌──────────────────────┬──────────────────┬───────────────────┐
        │ 属性                   │ init_ground      │ init_air          │
        ├──────────────────────┼──────────────────┼───────────────────┤
        │ Z轴高度                │ 500 (近地面)     │ **1000** (空中)  │
        │ MaxMoveSpeed          │ 600~720          │ **900** (飞行更快)│
        │ AgentHp               │ 95~155           │ **50** (更脆弱)   │
        │ WeaponCD              │ 1 (快)           │ **3** (慢, 重武器)│
        │ ExplodeDmg            │ 20               │ **10** (小爆炸)   │
        │ PerceptionRange       │ 2000~2500        │ **2500** (视野广) │
        │ GuardRange            │ 1400~1700        │ **1800**           │
        │ FireRange             │ 750~1400         │ **1700** (超视距) │
        │ Y方向部署              │ 2列交错(±2400)   │ **单线**(±2000)   │
        │ 行为树初始指令         │ AsFarAsPossible  │ **StaticAlert**   │
        │                       │ (散开机动)       │ (警戒悬停)        │
        └──────────────────────┴──────────────────┴───────────────────┘
        
        【参数说明】
        与 init_ground() 完全相同：
        ┌────────────┬──────────────────────────────────────────────────┐
        │ agent_info │ 智能体配置字典（type/team/tid/uid）               │
        │ pos_ro     │ 全局旋转角（用于域随机化部署朝向）                 │
        └────────────┴──────────────────────────────────────────────────┘
        
        【返回值】
        dict: UE4 FAgentProperty 字典（空中单位版本）
        """
        N_COL = 2
        agent_class = agent_info['type']
        team = agent_info['team']
        n_team_agent = 10
        tid = agent_info['tid']
        uid = agent_info['uid']
        
        # 空中单位 X 方向部署与地面相同
        x = 0 + 800*(tid - n_team_agent//2) // N_COL
        # Y 方向: 空中单位采用单线部署（无前后排之分），但高度更高
        y = 2000 * (-1)**(team+1)
        
        # 应用旋转变换
        x, y = np.matmul(
            np.array([x, y]), 
            np.array([[np.cos(pos_ro), -np.sin(pos_ro)], 
                     [np.sin(pos_ro), np.cos(pos_ro)]])
        )
        
        z = 1000  # 空中高度（远高于地面载具的 z=500）
        
        # 朝向同地面
        yaw = 90 if team==0 else -90
        assert np.abs(x) < 15000.0 and np.abs(y) < 15000.0
        
        agent_property = copy.deepcopy(AgentPropertyDefaults)
        agent_property.update({
                'DebugAgent': False,
                # 飞行速度更快（适合空中快速机动）
                'MaxMoveSpeed':  900,
                'AgentScale'  : { 'x': 1,  'y': 1, 'z': 1, },
                "DodgeProb": 0.0,
                # 空中爆炸伤害较小
                "ExplodeDmg": 10,           
                'AgentTeam': team,
                'ClassName': agent_class,
                # 空中武器冷却更长（重武器/导弹）
                'WeaponCD': 3,
                # 空中单位感知范围统一设定
                "PerceptionRange":  2500,
                "GuardRange":       1800,
                "FireRange":        1700,
                # 调试用三环半径
                'RSVD1': '-ring1=2500 -ring2=1800 -ring3=1700',
                # 空中行为树: StaticAlert = 警戒悬停（不像地面那样散开）
                'RSVD2': '-InitAct=ActionSet2::Idle;StaticAlert',
                # 空中单位更脆弱（容易防空火力击落）
                'AgentHp': 50,
                'IndexInTeam': tid, 
                'UID': uid, 
                'Color': '(R=0,G=1,B=0,A=1)' if team==0 else '(R=0,G=0,B=1,A=1)',
                'InitLocation': { 'x': x,  'y': y, 'z': z, },
                'InitRotator': { 'pitch': 0,  'roll': 0, 'yaw': yaw, },
        }),
        return agent_property
