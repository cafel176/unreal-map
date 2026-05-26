"""
SubtaskCommonFn.py —— UHMAP 子任务通用功能基类
=================================================

【模块概览】
本文件定义了 `UhmapCommonFn` 类，它是所有 UHMAP 子任务（如 UhmapBreakingBad、Waterdrop 等）
的具体环境实现的基础类。该类继承自 `UhmapEnv`（UE4 进程管理器），并实现了完整的
强化学习环境接口（reset/step）以及观测构建、奖励生成等核心逻辑。

【继承体系】
┌─────────────────────────────────────────────────────────────────────┐
│                                                                     │
│  BaseEnv (base_env.py)                                              │
│    └── UhmapEnv (uhmap_env_wrapper.py)                              │
│          └── UhmapCommonFn (本文件) ◀── 具体子任务类继承此基类       │
│                ├── UhmapBreakingBad                                 │
│                ├── Waterdrop / Ship 场景                            │
│                └── ... 其他自定义子任务                              │
│                                                                     │
│  UhmapEnvParseHelper (mixin 接口)                                   │
│    └── [UhmapCommonFn 实现了解析和观测构建]                         │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

【核心职责划分】
| 方法 | 职责 | 对应 RL 流程阶段 |
|------|------|------------------|
| `reset()` | 重置回合，向 UE4 发送智能体出生指令 | episode 开始 |
| `step()` | 发送动作→接收响应→解析观测→计算奖励 | 每个决策步 |
| `make_obs()` | 从原始数据构建算法可用的张量观测 | step 内部调用 |
| `gen_reward_and_win()` | 根据事件定义奖励函数和胜负判定 | step 内部调用 |
| `parse_response_ob_info()` | 粗解析 UE4 返回的 JSON 数据 | reset/step 共用 |
| `init_ship()` / `init_waterdrop()` | 定义各类型智能体的初始化参数 | reset 时调用 |

【关键设计模式】
1. **模板方法模式**：reset/step 定义骨架流程，子类可覆写 init_xxx 和 gen_reward_and_win 来自定义行为
2. **观察者-可观测分离**：make_obs 负责构建 obs 张量，gen_reward_and_win 负责 reward 逻辑
3. **事件驱动奖励**：UE4 触发事件 → Python 解析事件 → 分配奖励（而非在 C++ 端硬编码奖励）
"""

# =============================================================================
# 标准库导入
# =============================================================================
import json      # JSON 序列化/反序列化（与 UE4 的 TCP 通信协议）
import copy      # 深拷贝（agent_property 初始化时避免污染默认配置）
import re        # 正则表达式（事件字符串解析）
import os        # 文件路径操作
import inspect   # 内省工具（调试用）

# =============================================================================
# 第三方库导入
# =============================================================================
import numpy as np

# =============================================================================
# 项目内部模块导入
# =============================================================================
from UTIL.tensor_ops import my_view, repeat_at
"""
my_view: numpy 数组 reshape 工具（类似 np.reshape 但对连续性要求更宽松）
repeat_at: 在指定维度重复数组（用于将全局对象广播到每个 agent）
"""
from ...common.base_env import RawObsArray
"""RawObsArray: 原始观测收集器——动态维度探测与高效拼接容器"""

from ..actionset_v3 import digitsToStrAction
"""digitsToStrAction: 将数字动作编码转换为 ASCII 字符串格式（UE4 动作协议）"""

from ..agent import Agent
"""Agent: UHMAP 智能体数据类——存储位置、速度、HP、存活状态等属性"""

from ..uhmap_env_wrapper import UhmapEnv, ScenarioConfig
"""
UhmapEnv: UHMAP 环境基类（进程管理、TCP 通信）
ScenarioConfig: 全局场景配置单例
"""

from .cython_func import tear_num_arr
"""tear_num_arr: Cython 加速的数字拆分函数——将浮点数按位拆分为多个整数（已弃用注释状态）"""

from ..actset_lookup import digit2act_dictionary, AgentPropertyDefaults
"""
digit2act_dictionary: 数字→动作字典映射（Single-Digit 格式动作转换）
AgentPropertyDefaults: 智能体属性默认值字典（UE4 FAgentProperty 的 Python 镜像）
"""

from ..actset_lookup import decode_action_as_string, decode_action_as_string
"""decode_action_as_string: Multi-Digit 格式动作解码为字符串"""


# =============================================================================
# 核心类：UHMAP 子任务通用功能基类
# =============================================================================
class UhmapCommonFn(UhmapEnv):
    """
    UHMAP 子任务通用功能基类 —— 所有具体场景的共同父类
    
    【继承关系】
    继承自 UhmapEnv（提供进程管理：activate/terminate/sleep），并实现：
    - BaseEnv 的抽象接口：reset(), step()
    - UhmapEnvParseHelper 的抽象接口：parse_response_ob_info(), make_obs()
    
    【本类提供的完整功能】
    
    1️⃣ 环境生命周期管理（reset/step 循环）
    2️⃣ 观测构建（make_obs）：23 维核心特征 + 基于距离的邻居排序
    3️⃣ 奖励生成（gen_reward_and_win）：基于 UE4 事件的事件驱动奖励设计
    4️⃣ 响应解析（parse_response_ob_info）：UE4 JSON → 结构化 Python 数据
    5️⃣ 智能体初始化工厂（init_ship/init_waterdrop）：不同兵种的出生配置
    
    【子类覆写指南】
    要创建新的子任务场景，通常只需：
    1. 创建 SubTask 配置文件（定义 agent_list、ActionFormat 等）
    2. 覆写 gen_reward_and_win() 自定义奖励规则
    3. 添加自定义的 init_xxx() 函数定义新兵种
    4. （可选）覆写 make_obs() 修改观测结构
    """

    def reset(self):
        """
        重置环境 —— 新 episode 的起点，负责初始化所有智能体
        
        【完整执行流程】
        ┌─────────────────────────────────────────────────────────────┐
        │  Step 1: 调用父类 reset()                                    │
        │         （处理 simulation_life 计数器和防泄漏重启）          │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 2: 重置时间计数器 t = 0                               │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 3: 生成随机旋转角 pos_ro                              │
        │         （可用于整体旋转初始部署位置，增加随机性）            │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 4: 统计每队智能体数量 & 分配 UID/TID                  │
        │         遍历 agent_list，为每个 agent 设置:                 │
        │           - uid: 全局唯一编号（0 ~ n_agents-1）             │
        │           - tid: 团队内编号（0 ~ n_team_agents-1）          │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 5: 构建智能体初始化参数列表                           │
        │         对每个 agent 调用其对应的 init_fn_name() 方法        │
        │         （如 init_ship() 或 init_waterdrop()）              │
        │         收集返回的 agent_property 字典到 AgentSettingArray  │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 6: 创建 Agent 对象列表                                │
        │         将 agent_list 中的元信息封装为 Agent 类实例          │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 7: 向 UE4 发送 reset 命令                            │
        │         通过 TCP 发送 JSON，包含:                          │
        │           DataCmd='reset', NumAgents, AgentSettingArray    │
        │         UE4 收到后在地图上生成所有智能体                    │
        ├─────────────────────────────────────────────────────────────┤
        │  Step 8: 解析 UE4 响应                                     │
        │         校验生成的 agent 数量是否匹配                       │
        │         调用 parse_response_ob_info() 提取初始观测          │
        └─────────────────────────────────────────────────────────────┘
        
        【返回值】
            tuple: (obs, info) — 初始观测和附加信息
                  obs 由 make_obs() 构建，info 包含完整的 UE4 原始响应
                  
        【AgentSettingArray 的结构】
        每个 element 是一个 dict，对应 UE4 C++ 端的 FAgentProperty 结构体：
        {
            'ClassName': 'Ship_BP_C',     # UE4 蓝图类名
            'UID': 0,                     # 全局唯一 ID
            'IndexInTeam': 0,             # 团队内序号
            'AgentTeam': 0,               # 所属团队
            'InitLocation': {x,y,z},      # 出生位置
            'InitRotator': {p,r,y},       # 出生朝向
            'MaxMoveSpeed': 500,          # 最大移动速度
            'AgentScale': {x,y,z},       # 缩放比例
            'Color': '(R=0,G=1,...)',    # 显示颜色
            ...
        }
        
        【注意】
        - init_fn_name 是在 SubTaskConfig 的 agent_list 中为每个 agent 指定的
          字符串，对应本类中的某个 init_xxx() 方法名
        - 这种「配置驱动」的设计使得添加新兵种只需写一个新 init 函数，
          并在配置中引用即可，无需修改 reset() 主流程
        """
        super().reset()
        self.t = 0  # 重置内部时间步计数器
        
        # 随机旋转角度（当前未使用，预留用于整体旋转部署位置）
        pos_ro = np.random.rand()*2*np.pi
        
        # ======== Step 4-5: 统计团队人数 & 构建初始化参数 ========
        AgentSettingArray = []  # 存储所有智能体的 UE4 初始化参数

        # 统计每个团队的智能体数量，同时分配 uid 和 tid
        n_team_agent = {}
        for i, agent_info in enumerate(self.SubTaskConfig.agent_list):
            team = agent_info['team']
            if team not in n_team_agent: 
                n_team_agent[team] = 0
            # uid: 全局唯一 ID（在所有 agent 中递增）
            self.SubTaskConfig.agent_list[i]['uid'] = i  
            # tid: 团队内的局部 ID（在每个 team 内从 0 开始递增）
            self.SubTaskConfig.agent_list[i]['tid'] = n_team_agent[team]
            n_team_agent[team] += 1
            
        self.n_team_agent = n_team_agent  # 缓存团队人数统计结果
        
        # 为每个 agent 调用其专属的初始化函数，生成 UE4 属性字典
        for i, agent_info in enumerate(self.SubTaskConfig.agent_list):
            team = agent_info['team']
            agent_info['n_team_agent'] = n_team_agent[team]
            # 通过 getattr 动态获取初始化函数（如 init_ship, init_waterdrop）
            init_fn = getattr(self, agent_info['init_fn_name'])
            AgentSettingArray.append(init_fn(agent_info, pos_ro))

        # ======== Step 6: 创建 Agent Python 对象 ========
        # Agent 类封装了每个智能体的运行时状态（pos, vel, hp, alive, ...）
        self.agents = [
            Agent(team=a['team'], team_id=a['tid'], uid=a['uid']) 
            for a in self.SubTaskConfig.agent_list
        ]
        
        # ======== Step 7: 向 UE4 发送 reset 命令 ========
        # 参考 UE4 C++ 端 struct.cpp 中的 FParsedDataInput 结构体定义
        resp = self.client.send_and_wait_reply(json.dumps({
            'valid': True,
            'DataCmd': 'reset',                          # 命令类型：重置/生成智能体
            'NumAgents': len(self.SubTaskConfig.agent_list),  # 总智能体数
            'AgentSettingArray': AgentSettingArray,       # 智能体初始化参数列表（参考 FAgentProperty）
            'TimeStepMax': ScenarioConfig.MaxEpisodeStep,  # 最大步数
            'TimeStep': 0,                                # 当前步（reset 时为 0）
            'Actions': None,                              # 无动作
        }))
        resp = json.loads(resp)
        
        # 可选校验：确认加载的关卡名称正确
        # assert resp['dataGlobal']['levelName'] == 'UhmapLargeScale'
        
        # 校验：确保 UE4 生成的 agent 数量与我们请求的一致
        # 如果不一致说明部分智能体的初始位置非法（可能重叠或超出地图边界）
        assert len(resp['dataArr']) == len(AgentSettingArray), \
            "Illegal agent initial position. 非法的智能体初始化位置，一部分智能体没有生成."
        
        # ======== Step 8: 解析响应，提取初始观测 ========
        return self.parse_response_ob_info(resp)


    def step(self, act):
        """
        执行一步仿真 —— 核心交互循环的心脏
        
        【完整执行流程】
        ┌─────────────────────────────────────────────────────────────┐
        │  输入: act (n_agents,) — 各智能体的动作索引                  │
        │                                                             │
        │  Phase 1: 动作格式转换                                      │
        │  将算法输出的数字动作转为 UE4 能识别的字符串格式              │
        │  支持 Single-Digit / Multi-Digit / ASCII 三种编码           │
        │                                                             │
        │  Phase 2: TCP 通信                                         │
        │  发送 step 命令 + 动作给 UE4，等待仿真完成后的响应           │
        │                                                             │
        │  Phase 3: 观测解析                                          │
        │  parse_response_ob_info() → 提取 obs 和 raw info           │
        │                                                             │
        │  Phase 4: 奖励生成 & 结束判定                               │
        │  gen_reward_and_win() → 计算 reward + 判断是否 done        │
        │                                                             │
        │  输出: (obs, reward, done, info) — 标准 RL 四元组           │
        └─────────────────────────────────────────────────────────────┘
        
        参数:
            act (np.ndarray/list): 动作数组，长度必须等于 n_agents
                                  每个元素是一个整数动作索引
        
        返回值:
            tuple: (ob, RewardForAllTeams, done, info)
            - ob (np.ndarray): 观测张量，shape 取决于 ObsAsUnity 设置
            - RewardForAllTeams (list): 各团队奖励，length=n_teams（RewardAsUnity 模式）
            - done (bool): 本 episode 是否结束
            - info (dict): 附加信息（含胜负结果等）
            
        【TCP 通信协议 — step 命令格式】
        {
            'valid': True,
            'DataCmd': 'step',
            'TimeStep': self.t,          // 当前时间步
            'Actions': None,             // 保留字段（UHMAP 用 StringActions）
            'StringActions': ['m', 'a', ...]  // 编码后的动作字符串列表
        }
        
        【RewardAsUnity 约束】
        本函数返回的 reward 使用 RewardAsUnity 格式：
        return (ob, RewardForAllTeams, done, info)  # shape=(n_team, 1)
        """
        # 校验：动作数量必须等于智能体总数
        assert len(act) == self.n_agents

        # ======== Phase 1: 动作格式转换 ========
        # 将算法输出的数字动作索引转换为 UE4 引擎能识别的字符串格式
        if self.SubTaskConfig.ActionFormat == 'Single-Digit':
            # 单位数字格式：直接查表映射
            act_send = [digit2act_dictionary[a] for a in act]
        elif self.SubTaskConfig.ActionFormat == 'Multi-Digit':
            # 多位数字格式：解码为动作字符串
            act_send = [decode_action_as_string(a) for a in act]
        elif self.SubTaskConfig.ActionFormat == 'ASCII':            
            # ASCII 字符格式（UHMAP 默认）：数字向量 → ASCII 字符串
            act_send = [digitsToStrAction(a) for a in act]
        else:
            # 默认回退到 ASCII 格式
            act_send = [digitsToStrAction(a) for a in act]

        # ======== Phase 2: TCP 通信 — 发送动作，等待响应 ========
        resp = json.loads(self.client.send_and_wait_reply(json.dumps({
            'valid': True,
            'DataCmd': 'step',
            'TimeStep': self.t,
            'Actions': None,              # UHMP 不使用 Actions 字段
            'StringActions': act_send,     # 编码后的动作字符串列表
        })))

        # ======== Phase 3: 观测解析 ========
        # 获取 RL 算法所需的观测 + 脚本 AI 所需的信息
        ob, info = self.parse_response_ob_info(resp)

        # ======== Phase 4: 奖励生成 & 结束判定 ========
        # 根据事件计算各团队奖励，并判断是否有队伍获胜
        RewardForAllTeams, WinningResult = self.gen_reward_and_win(resp)
        if WinningResult is not None: 
            # 有明确的胜负结果 → 更新 info 并标记 done
            info.update(WinningResult)
            assert resp['dataGlobal']['episodeDone']  # UE4 也应标记 episode 结束
            done = True
        else:
            # 未分出胜负 → 继续
            done = False

        # 安全检查：如果达到最大步数，此时必须已经 done
        if resp['dataGlobal']['timeCnt'] >= ScenarioConfig.MaxEpisodeStep:
            assert done

        # 返回标准 RL 四元组（使用 RewardAsUnity 格式）
        return (ob, RewardForAllTeams, done, info)

    def parse_event(self, event):
        """
        解析 UE4 触发的关键事件字符串
        
        【设计理念 — 事件驱动架构】
        UHMP 框架采用「UE 触发事件 → Python 解析事件 → 分配奖励」的模式。
        这极大地简化了 Python 端的奖励设计流程：
        - UE4 C++ 端只负责检测游戏事件（阵亡、目标完成等）并广播
        - Python 端根据事件灵活定义奖励规则，无需修改 C++ 代码
        - 减小了 Python 端的运算量（不需要自己检测碰撞等）
        
        【事件字符串格式】
        事件字符串采用 XML 风格的标签格式：
            "<Event>EndEpisode</Event><EndReason>Team_0_AllDead</EndReason><UID>5</UID>"
        
        正则匹配后输出字典：
            {'Event': 'EndEpisode', 'EndReason': 'Team_0_AllDead', 'UID': '5'}
        
        参数:
            event (str): UE4 广播的事件原始字符串
        
        返回值:
            dict: {标签名: 值} 的事件键值对字典
            
        【常见事件类型】
        | Event 类型 | 含义 |
        |-----------|------|
        | Destroyed | 智能体被摧毁/阵亡 |
        | EndEpisode | 回合结束（某条件触发）|
        | GoalComplete | 战术目标达成 |
        
        注意事项:
        - 正则表达式 pattern 只编译一次（延迟初始化缓存）
        - 事件需要在 UE4 端预先定义和触发
        """
        # 延迟编译正则表达式（首次调用时编译，后续复用）
        if not hasattr(self, 'pattern'): 
            # 匹配 <key>value</key> 形式的标签对
            self.pattern = re.compile(r'<([^<>]*)>([^<>]*)')
        # findall 返回 [(key, value), ...] 列表，转为字典
        return {k: v for k, v in re.findall(self.pattern, event)}

    def extract_key_gameobj(self, resp):
        """
        提取非智能体的关键仿真物件信息
        
        【用途】
        除了智能体外，战场上还有重要的静态或半静态物件需要被观测：
        - 地标点（Landmark）
        - 目标区域（Target Zone）
        - 补给点（Supply Point）
        - 障碍物（Obstacle）
        
        这些物件不参与决策但影响策略（如导航参考、攻击目标等）。
        
        参数:
            resp (dict): UE4 返回的完整响应字典
        
        返回值:
            list: 关键物件数组，每个元素是包含位置/速度/旋转等属性的字典
                  通常在 make_obs() 中追加到观测末尾
        """
        keyObjArr = resp['dataGlobal']['keyObjArr']
        return keyObjArr

    def gen_reward_and_win(self, resp):
        """
        奖励生成与胜负判定 —— 定义本场景的奖励函数
        
        【设计原则】
        ⚠️ 重要约定：
        - UE4 端编程相对死板，虽然预留了奖励相关字段，
          但**请不要在 UE4 端定义具体的奖励数值**！
        - 建议：在 UE4 端定义**触发奖励的事件**（如智能体阵亡、战术目标完成）
        - 奖励的**具体数值**在本 Python 函数中灵活定义
        
        这样做的好处：
        1) 奖励调整无需重新编译 UE4
        2) 同一 UE4 场景可以配合不同的奖励方案做实验
        3) Python 端调参更方便快速
        
        【当前实现的奖励规则（Waterdrop vs Ship 场景）】
        
        ┌──────────────────────┬──────────────────────────────────────┐
        │ EndReason（结束原因）  │ Waterdrop(队1)  │ Ship(队0)        │
        ├──────────────────────┼──────────────────┼───────────────────┤
        │ ShipNumLessThanThresh │ Win (+1)        │ Lose (-1)         │
        │ Team_0_AllDead       │ Win (+1)        │ Lose (-1)         │
        │ TimeMaxCntReached    │ Lose (-1)       │ Win (+1)          │
        │ Team_1_AllDead       │ Lose (-1)       │ Win (+1)          │
        └──────────────────────┴──────────────────┴───────────────────┘
        
        参数:
            resp (dict): UE4 返回的完整响应，包含 events 列表
        
        返回值:
            tuple: (reward_list, WinningResult_dict_or_None)
            - reward_list: list of float, 长度=n_teams，各团队的累计奖励
            - WinningResult: 如果有明确胜负则为 dict，否则为 None
              WinningResult 包含:
                - 'team_ranking': 各队伍排名列表
                - 'end_reason': 结束原因字符串
                
        【扩展指南】
        要自定义奖励规则，子类应覆写此方法。示例：
        ```python
        def gen_reward_and_win(self, resp):
            reward = [0]*self.n_teams
            for event in resp['dataGlobal']['events']:
                ep = self.parse_event(event)
                if ep['Event'] == 'Destroyed':
                    # 被击毁扣分
                    dead_team = self.find_agent_by_uid(int(ep['UID'])).team
                    reward[dead_team] -= 0.05
                    reward[1-dead_team] += 0.10  # 对手得分
                elif ep['Event'] == 'GoalComplete':
                    # 完成目标加分
                    reward[int(ep['TeamID'])] += 1.0
            return reward, None  # None 表示未分出胜负
        ```
        """
        reward = [0]*self.n_teams  # 初始化各团队奖励为 0
        events = resp['dataGlobal']['events']  # 获取 UE4 触发的所有事件
        WinningResult = None  # 默认无胜负结果
        
        for event in events: 
            event_parsed = self.parse_event(event)  # 解析事件字符串为字典
            
            # --- 示例：阵亡事件奖励（已注释，供参考） ---
            # if event_parsed['Event'] == 'Destroyed':
            #     team = self.find_agent_by_uid(event_parsed['UID']).team
            #     reward[team]    -= 0.05    # 被击毁方扣分
            #     reward[1-team]  += 0.10    # 击杀方得分

            # --- 回合结束事件处理 ---
            if event_parsed['Event'] == 'EndEpisode':
                # 初始化双方战绩变量
                WaterdropWin = False   # Waterdrop 队是否获胜
                WaterdropRank = False  # Waterdrop 队排名
                WaterdropReward = 0    # Waterdrop 队奖励
                ShipWin = -1           # Ship 队是否获胜
                ShipRank = -1          # Ship 队排名
                ShipReward = 0         # Ship 队奖励
                EndReason = event_parsed['EndReason']
                
                # 根据 MISSION\uhmap\SubTasks\UhmapWaterdropConf.py 的设定:
                # team 0 是 Ship 队, team 1 是 Waterdrop 队
                if EndReason == "ShipNumLessThanTheshold" or EndReason == "Team_0_AllDead":
                    # Ship 方失败条件：船只数量低于阈值 或 Ship 队全灭
                    WaterdropWin = True; WaterdropRank = 0; WaterdropReward = 1
                    ShipWin = False; ShipRank = 1; ShipReward = -1
                elif EndReason == "TimeMaxCntReached" or EndReason == "Team_1_AllDead":
                    # Waterdrop 方失败条件：时间耗尽 或 Waterdrop 队全灭
                    WaterdropWin = False; WaterdropRank = 1; WaterdropReward = -1
                    ShipWin = True; ShipRank = 0; ShipReward = 1
                else:
                    print('unexpected end reason:', EndReason)
                    
                # 构建胜负结果信息字典
                WinningResult = {"team_ranking": [ShipRank, WaterdropRank], "end_reason": EndReason}

                # 更新奖励列表（index 0 = Ship 队, index 1 = Waterdrop 队）
                reward = [ShipReward, WaterdropReward]

        return reward, WinningResult

    def step_skip(self):
        """
        跳过一帧决策 —— 不发送动作，仅推进仿真
        
        【用途】
        用于特殊场景下的帧跳过操作。例如：
        - 等待某些异步初始化完成
        - 让物理引擎稳定几帧再开始决策
        
        【当前状态】
        该函数目前标记为"无用"，保留作为扩展接口。
        
        返回值:
            str: UE4 的 skip_frame 响应内容
        """
        return self.client.send_and_wait_reply(json.dumps({
            'valid': True,
            'DataCmd': 'skip_frame',  # 命令类型：跳帧
        }))

    def find_agent_by_uid(self, uid):
        """
        通过 UID 查找智能体对象（带缓存加速机制）
        
        【性能优化】
        首次调用时构建 uid → Agent 的映射字典（O(n) 构建成本），
        后续每次查找都是 O(1) 字典查询。
        同时支持 int 和 str 两种 UID 类型（兼容 UE4 返回的字符串格式）。
        
        参数:
            uid (int or str): 智能体的全局唯一 ID
        
        返回值:
            Agent: 对应的 Agent 对象实例
                   包含 pos3d, vel3d, hp, alive, team 等运行时属性
                   
        【缓存机制详解】
        ┌──────────────────────────────────────────────────────────┐
        │ 首次调用时:                                               │
        │   1. 检测 uid_to_agent_dict 是否不存在                      │
        │   2. 创建空字典                                           │
        │   3. 遍历 self.agents 填充 {int_uid: Agent} 映射           │
        │   4. 再填充 {str_uid: Agent} 映射（兼容字符串 UID）         │
        │ 后续调用:                                                  │
        │   直接 self.uid_to_agent_dict[uid] O(1) 查找               │
        └──────────────────────────────────────────────────────────┘
        """
        if not hasattr(self, 'uid_to_agent_dict'):
            # 首次调用：构建缓存字典
            self.uid_to_agent_dict = {}
            # int 类型 UID 映射
            self.uid_to_agent_dict.update({agent.uid: agent for agent in self.agents}) 
            # str 类型 UID 映射（UE4 有时返回字符串格式的 UID）
            if isinstance(uid, str):
                self.uid_to_agent_dict.update({str(agent.uid): agent for agent in self.agents}) 
        return self.uid_to_agent_dict[uid]



    def parse_response_ob_info(self, resp):
        """
        粗解析 UE4 返回的响应数据 —— 将原始 JSON 转换为结构化的 Python 数据
        
        【功能概述】
        本方法是 UE4 TCP 响应的第一层解析器，主要完成以下工作：
        
        1. **距离矩阵重构**：将 UE4 发送的扁平化距离数组重塑为 (N, N) 矩阵
        2. **事件预提取**：解析第一个事件的键值对（供快速查看）
        3. **逐 agent 数据清洗**：
           - 存活 agent：提取位置/速度/旋转/缩放为简洁 tuple 格式
           - 死亡 agent：将位置等信息设为 inf（无穷远），表示不可观测
        4. **Agent 对象同步更新**：将最新数据写入 self.agents[] 的运行时属性
        5. **关键物件提取**：获取地标等非智能体物件
        
        【参数】
            resp (dict): UE4 返回的完整 JSON 响应，包含：
                - valid: 响应有效性标志
                - dataGlobal: 全局数据（distanceMat, events, keyObjArr, ...）
                - dataArr: 各智能体的个体数据数组
        
        【返回值】
            tuple: (obs_tensor, info_dict)
            - obs_tensor: 由 make_obs() 构建的最终观测张量
            - info_dict: 完整的原始响应字典（含清洗后的 dataArr）
            
        【死亡 agent 的处理策略】
        为什么将死亡 agent 的位置设为 (inf, inf, inf)？
        - inf 在神经网络中会被视为"极端异常值"
        - 算法可以学会区分"活着但很远"和"已死亡"
        - 后续 make_obs() 会进一步将这些 agent 标记为 NaN
        - 避免了使用 sentinel value（如 -999）可能带来的歧义
        """
        assert resp['valid']
        
        # ---- 1. 距离矩阵重构 ----
        # UE4 为了节省带宽，将 N×N 的距离矩阵扁平化为 flat_arr 发送
        # 此处将其 reshape 回 (n_agents, n_agents) 的方阵
        resp['dataGlobal']['distanceMat'] = np.array(
            resp['dataGlobal']['distanceMat']['flat_arr']
        ).reshape(self.n_agents, self.n_agents)
        
        # ---- 2. 事件预提取（可选的快捷查看）----
        if len(resp['dataGlobal']['events']) > 0:
            # 快速解析第一个事件的 <key>value</key> 对
            tmp = [kv.split('>') for kv in resp['dataGlobal']['events'][0].split('<') if kv]
            info_parse = {t[0]: t[1] for t in tmp}

        # ---- 3. 逐 agent 数据清洗 ----
        info_dict = resp  # 保留完整响应作为 info
        for info in info_dict['dataArr']: 
            alive = info['agentAlive']

            if alive:
                # === 存活 agent：提取并格式化各项属性 ===
                # UE4 发送的坐标是嵌套字典 {'x': ..., 'y': ..., 'z': ...}
                # 这里转换为更轻量的 tuple 格式 (x, y, z)
                
                agentLocation = info.pop('agentLocation')
                agentRotation = info.pop('agentRotation')
                agentVelocity = info.pop('agentVelocity')
                agentScale = info.pop('agentScale')
                
                # 转换为 tuple（节省内存且便于后续 numpy 操作）
                info['agentLocationArr'] = (agentLocation['x'], agentLocation['y'], agentLocation['z'])
                info['agentVelocityArr'] = (agentVelocity['x'], agentVelocity['y'], agentVelocity['z'])
                info['agentRotationArr'] = (agentRotation['yaw'], agentRotation['pitch'], agentRotation['roll'])
                info['agentScaleArr'] = (agentScale['x'], agentScale['y'], agentScale['z'])
                
                # 移除不再需要的冗余字段
                info.pop('previousAction')  # 上一帧动作（Python 侧已有记录）
                info.pop('availActions')    # 可用动作掩码（暂未使用）
                # info.pop('rSVD1')          # 保留字段（已注释）
                info.pop('interaction')     # 交互状态（暂未使用）
            else:
                # === 死亡 agent：设为无穷远 ===
                # inf 表示"不可观测/不存在"
                inf = float('inf')
                info['agentLocationArr'] = (inf, inf, inf)
                info['agentVelocityArr'] = (inf, inf, inf)
                info['agentRotationArr'] = (inf, inf, inf)

        # ---- 4. Agent 对象同步更新 ----
        info = resp['dataArr']  # 清洗后的 agent 数据数组
        for i, agent_info in enumerate(info):
            # 将最新的 UE4 数据写入 Agent 对象的属性
            # Agent.update_agent_attrs() 会自动更新 pos3d, vel3d, hp, alive 等
            self.agents[i].update_agent_attrs(agent_info)

        # ---- 5. 关键物件提取 ----
        self.key_obj = self.extract_key_gameobj(resp)

        # ---- 6. 构建最终观测张量并返回 ----
        return self.make_obs(resp), info_dict



    @staticmethod
    def item_random_mv(src, dst, prob, rand=False):
        """
        按概率将源数组中的元素随机移动到目标数组
        
        【用途解释】
        这是一个用于观测构建时的"可见性抖动"工具函数。
        在 make_obs() 中，agent 可以看到周围的其他 agent。
        有些 agent 在视野范围内（visible），有些在范围外（invisible）。
        本函数的作用是将部分 visible 的 agent 随机移入 invisible 组（模拟传感器噪声），
        从而增强鲁棒性——让算法不过度依赖完美的观测排序。
        
        参数:
            src (np.ndarray): 源数组（如可见 agent 的索引数组）
            dst (np.ndarray): 目标数组（如不可见 agent 的索引数组）
            prob (float): 每个元素被移动的概率（0~1）
            rand (bool): 是否先打乱 src 再选择（True=随机选，False=从尾部取）
        
        返回值:
            tuple: (new_src, new_dst) 移动后的两个数组
            
        示例:
            src=[0,1,2,3,4], dst=[5,6], prob=0.4
            → 可能移动 2 个元素 → src=[0,1,2], dst=[4,3,5,6]
        """
        assert len(src.shape) == 1
        assert len(dst.shape) == 1
        if rand: 
            np.random.shuffle(src)  # 先随机打乱
        len_src = len(src)
        # 统计有多少个元素满足随机概率（伯努利试验）
        n_mv = (np.random.rand(len_src) < prob).sum()
        # 从 src 尾部取出要移动的元素
        item_mv = src[range(len_src-n_mv, len_src)]
        # 截断 src（去掉被移走的尾部）
        src = src[range(0, 0+len_src-n_mv)]
        # 将移动的元素拼接到 dst 头部
        dst = np.concatenate((item_mv, dst))
        return src, dst

    @staticmethod
    def get_binary_array(n_int, n_bits=8, dtype=np.float32):
        """
        将整数数组转换为二进制位展开数组
        
        【用途】
        在 make_obs() 中用于将 agent 的 UID（整数）转换为二进制向量，
        作为观测的一部分提供给算法。这可以让算法区分不同的 agent。
        
        例如 UID=5 (二进制 0000010101) → [1,0,1,0,1,0,0,0,0,0] (10 位)
        
        参数:
            n_int (np.ndarray): 整数输入数组
            n_bits (int): 二进制位数（输出维度），默认 8
            dtype (np.dtype): 输出数据类型，默认 float32
        
        返回值:
            np.ndarray: shape=(*n_int.shape, n_bits) 的二进制展开数组
                      每行是对应整数的二进制表示（低位在前）
                      
        示例:
            >>> get_binary_array(np.array([5, 3]), n_bits=4)
            array([[1., 0., 1., 0.],   # 5 = 0101 → [1,0,1,0]
                   [1., 1., 0., 0.]])   # 3 = 0011 → [1,1,0,0]
        """
        arr = np.zeros((*n_int.shape, n_bits), dtype=dtype)
        for i in range(n_bits):
            # 取最低位（模 2 判断奇偶）
            arr[:, i] = (n_int % 2 == 1).astype(int)
            # 右移一位（整数除以 2）
            n_int = n_int / 2
            n_int = n_int.astype(np.int8)  # 截断小数
        return arr



    def make_obs(self, resp=None, get_shape=False):
        """
        构建观测张量 —— 从 Agent 对象数据生成算法可直接使用的观测
        
        【这是整个文件中最复杂的方法！】
        
        【观测结构概览】
        最终输出的观测形状：(n_agents, MAX_NUM_ALL_OBS + MAX_NUM_OPP_OBS, CORE_DIM)
        
        ┌─────────────────────────────────────────────────────────────┐
        │  OBS_ALL_AGENTS[i] = [                                     │
        │    自己 + 友军 (MAX_NUM_ALL_OBS=5 个),  ← 前 5 行          │
        │    敌军     (MAX_NUM_OPP_OBS=5 个)     ← 后 5 行           │
        │    (可选) 地标物件                        ← 额外列          │
        │  ]                                                          │
        │  每行的维度 = CORE_DIM = 23                                  │
        └─────────────────────────────────────────────────────────────┘
        
        【CORE_DIM = 23 维核心特征分解】
        ┌────┬──────────────────────────────────────┬──────┬────────┐
        │索引│ 特征名                                │ 维度  │ 说明   │
        ├────┼──────────────────────────────────────┼──────┼────────┤
        │0-9 │ uid_binary (UID 的 10 位二进制)       │ 10   │ 唯一标识│
        │10  │ index (agent 在 agents 列表中的索引)  │ 1    │ 序号   │
        │11  │ team (所属团队编号)                    │ 1    │ 敌我识别│
        │12  │ alive (是否存活)                      │ 1    │ 生死状态│
        │13  │ uid_remote (远程 UID)                 │ 1    │ 远程ID │
        │14-16│ pos3d (x, y, z 三维坐标)             │ 3    │ 位置   │
        │17-19│ vel3d (vx, vy, vz 三维速度)          │ 3    │ 速度   │
        │20  │ hp (生命值/血量)                      │ 1    │ 血量   │
        │21  │ yaw (偏航角)                          │ 1    │ 朝向   │
        │22  │ max_speed (最大速度)                  │ 1    │ 速度上限│
        └────┴──────────────────────────────────────┴──────┴────────┘
        合计: 10+1+1+1+1+3+3+1+1+1 = 23 ✅
        
        【邻居选择策略 — 核心算法】
        
        对于每个存活的 agent i：
        
        1️⃣ 计算到所有其他 agent 的距离（使用 UE4 预计算的距离矩阵加速）
        
        2️⃣ 按「敌我」分组：
           - is_ally: 与 i 同队的 agent（包括 i 自己）
           - ~is_ally: 敌方 agent
        
        3️⃣ 敌方观测（后 MAX_NUM_OPP_OBS=5 个槽位）：
           a. 按距离升序排序敌方 agent
           b. 取最近的前 MAX_NUM_OPP_OBS 个
           c. 应用可见性筛选（距离 <= OBS_RANGE_PYTHON_SIDE=15000 且存活）
           d. 可见的排在前面，不可见的排后面（用 item_random_mv 抖动）
           e. 不可见位置的 feature 置零（mask out）
           f. 不足的槽位填充 NaN（padding）
        
        4️⃣ 己方观测（前 MAX_NUM_ALL_OBS=5 个槽位）：
           a. 按距离升序排序己方 agent（包括自己）
           b. 自己永远排在第一位
           c. 其余友军的可见性处理同敌方
           
        5️⃣ 关键物件观测（可选，当前 MAX_OBJ_NUM_ACCEPT=0 故禁用）：
           - 地标等非智能体物件的 CORE_DIM 特征
           - 广播到所有 agent（repeat_at）
        
        【参数】
            resp (dict): UE4 响应（需包含 distanceMat）
            get_shape (bool): 若为 True，只返回 CORE_DIM 维度而不构建实际观测
                             （用于提前探测观测大小）
        
        返回值:
            np.ndarray: shape=(n_agents, MAX_NUM_ALL_OBS+MAX_NUM_OPP_OBS, CORE_DIM)
                       死亡 agent 的整行置为 NaN
        """
        # ======== 核心观测维度常量 ========
        # CORE_DIM = 38  # 旧版维度（使用 tear_num_arr 拆分数字时更大）
        CORE_DIM = 23  # 当前版本的核心特征维度
        assert ScenarioConfig.obs_vec_length == CORE_DIM  # 必须与配置一致
        if get_shape:
            return CORE_DIM  # 仅查询维度时直接返回

        # ======== 临时参数配置 ========
        OBS_RANGE_PYTHON_SIDE = 15000  # Python 侧的观测范围阈值（单位：UE 单位）
                                       # 超过此距离的 agent 被视为"不可见"
        MAX_NUM_OPP_OBS = 5   # 最多观测的敌方 agent 数量（邻居槽位数）
        MAX_NUM_ALL_OBS = 5   # 最多观测的己方（含自己）agent 数量
        
        # ======== Step 1: 构建距离矩阵 & 基础状态数组 ========
        # 收集所有 agent 的 3D 位置
        pos3d_arr = np.zeros(shape=(self.n_agents, 3), dtype=np.float32)
        for i, agent in enumerate(self.agents): 
            pos3d_arr[i] = agent.pos3d
        
        # 使用 UE4 引擎端预计算的距离矩阵（比自己算更快，避免重复计算）
        # dis_mat shape = (n_agent, n_agent)，dis_mat[i][j] = agent_i 到 agent_j 的距离
        dis_mat = resp['dataGlobal']['distanceMat']
        
        # 存活状态数组（用于快速过滤）
        alive_all = np.array([agent.alive for agent in self.agents])
        try:
            # 死亡 agent 的距离设为正无穷（使其永远不会被选为"最近的邻居"）
            dis_mat[~alive_all, :] = +np.inf
            dis_mat[:, ~alive_all] = +np.inf
        except:
            pass
        
        # 团队归属数组（用于敌我分组）
        team_belonging = np.array([agent.team for agent in self.agents])

        # ======== Step 2: 构建 Core Feature（每个 agent 的 23 维特征） ========
        obs_arr = RawObsArray(key='Agent')  # 使用收集器拼接各段特征

        # 首次运行时预计算 UID 的二进制表示（缓存避免重复计算）
        if not hasattr(self, "uid_binary"):
            self.uid_binary = self.get_binary_array(np.arange(self.n_agents), 10)

        for i, agent in enumerate(self.agents):
            assert agent.location is not None
            assert agent.uid == i

            # --- Segment A: UID 二进制编码（10 维）---
            obs_arr.append(self.uid_binary[i])  # 0~9: UID 的 10 位二进制表示

            # --- Segment B: 基础属性（4 维）---
            obs_arr.append([
                agent.index,     # 10: agent 在列表中的索引
                agent.team,      # 11: 所属团队编号
                agent.alive,     # 12: 是否存活 (0/1)
                agent.uid_remote,# 13: 远程 UID（UE4 内部的 actor ID）
            ])

            # --- Segment C: 3D 位置（3 维）---
            # 注：旧的拆分方式（tear_num_arr）已被注释掉，现在直接传浮点坐标
            obs_arr.append(agent.pos3d)  # 14,15,16: x, y, z

            # --- Segment D: 3D 速度（3 维）---
            obs_arr.append(agent.vel3d)  # 17,18,19: vx, vy, vz

            # --- Segment E: 战斗属性（3 维）---
            obs_arr.append([
                agent.hp,        # 20: 当前生命值
                agent.yaw,       # 21: 偏航角（朝向）
                agent.max_speed, # 22: 最大移动速度
            ])
            # 总计: 10+4+3+3+3 = 23 = CORE_DIM ✅

        # 将拼接后的展平数组 reshape 为 (n_agents, CORE_DIM)
        obs_ = obs_arr.get()
        new_obs = my_view(obs_, [self.n_agents, -1])
        assert CORE_DIM == new_obs.shape[-1]  # 断言维度正确

        # ======== Step 3: 分配邻居槽位 ========
        # 最终输出容器：每个 agent 看到 (MAX_NUM_ALL_OBS + MAX_NUM_OPP_OBS) 个邻居
        # 每个邻居有 CORE_DIM 维特征
        OBS_ALL_AGENTS = np.zeros(shape=(self.n_agents, MAX_NUM_OPP_OBS+MAX_NUM_ALL_OBS, CORE_DIM))

        # ----- 为每个 agent 构建其局部观测 -----
        for i, agent in enumerate(self.agents):
            if not agent.alive:
                # 死亡 agent：整行观测置为 NaN（表示无效观测）
                OBS_ALL_AGENTS[i, :] = np.nan
                continue

            # === 获取当前 agent 的视角数据 ===
            dis2all = dis_mat[i, :]  # 到所有其他 agent 的距离
            is_ally = (team_belonging == agent.team)  # 敌我布尔 mask

            # ========== A. 敌方 agent 排序与选取（后 MAX_NUM_OPP_OBS 个槽位） ==========
            # 筛选出所有敌方 agent 的距离、存活状态、特征
            a2h_dis = dis2all[~is_ally]       # 到敌方的距离
            h_alive = alive_all[~is_ally]      # 敌方存活状态
            h_feature = new_obs[~is_ally]      # 敌方的 core feature
            
            # 按距离升序排序，取前 MAX_NUM_OBB_OBS 个最近的敌人
            h_iden_sort = np.argsort(a2h_dis)[:MAX_NUM_OPP_OBS]
            a2h_dis_sorted = a2h_dis[h_iden_sort]
            h_alive_sorted = h_alive[h_iden_sort]
            
            # 可见性 mask：距离在范围内 且 对方存活
            h_vis_mask = (a2h_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & h_alive_sorted
            
            # 分离可见和不可见的敌方 agent 索引
            h_vis_index = h_iden_sort[h_vis_mask]    # 可见的敌人
            h_invis_index = h_iden_sort[~h_vis_mask]  # 不可见的敌人
            
            # 可见性抖动：将部分可见 agent 随机移到不可见组（模拟传感器噪声）
            # prob=0 表示当前不启用抖动
            h_vis_index, h_invis_index = self.item_random_mv(
                src=h_vis_index, dst=h_invis_index, prob=0, rand=True
            )
            
            # 合并排序后的索引（可见在前，不可见在后）
            h_ind = np.concatenate((h_vis_index, h_invis_index))
            # 构建 mask：可见位置为 False（保留），不可见位置为 True（置零）
            h_msk = np.concatenate((h_vis_index<0, h_invis_index>=0))
            
            # 获取排序后的敌方特征，并将不可见位置置零
            a2h_feature_sort = h_feature[h_ind]
            a2h_feature_sort[h_msk] = 0
            
            # Padding：如果敌方不足 MAX_NUM_OPP_OBS 个，用 NaN 填充
            if len(a2h_feature_sort) < MAX_NUM_OPP_OBS:
                a2h_feature_sort = np.concatenate((
                    a2h_feature_sort, 
                    np.ones(shape=(MAX_NUM_OPP_OBS-len(a2h_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)

            # ========== B. 己方（友军+自己）agent 排序与选取（前 MAX_NUM_ALL_OBS 个槽位） ==========
            a2f_dis = dis2all[is_ally]       # 到己方的距离（包括自己）
            f_alive = alive_all[is_ally]     # 己方存活状态
            f_feature = new_obs[is_ally]     # 己方的 core feature
            
            # 按距离升序排序，取前 MAX_NUM_ALL_OBS 个
            f_iden_sort = np.argsort(a2f_dis)[:MAX_NUM_ALL_OBS]
            a2f_dis_sorted = a2f_dis[f_iden_sort]
            f_alive_sorted = f_alive[f_iden_sort]
            f_vis_mask = (a2f_dis_sorted <= OBS_RANGE_PYTHON_SIDE) & f_alive_sorted

            # 分离可见/不可见，特别地：将自己单独放在最前面
            f_vis_index = f_iden_sort[f_vis_mask]
            self_vis_index = f_vis_index[:1]   # 第一个（通常是距离=0的自己）单独拿出来
            f_vis_index = f_vis_index[1:]      # 剩余可见友军
            f_invis_index = f_iden_sort[~f_vis_mask]  # 不可见友军
            
            # 可见性抖动
            f_vis_index, f_invis_index = self.item_random_mv(
                src=f_vis_index, dst=f_invis_index, prob=0, rand=True
            )
            
            # 合并：自己 + 可见友军 + 不可见友军
            f_ind = np.concatenate((self_vis_index, f_vis_index, f_invis_index))
            # 构建 mask
            f_msk = np.concatenate((self_vis_index<0, f_vis_index<0, f_invis_index>=0))
            
            # 获取特征并置零不可见位
            self_ally_feature_sort = f_feature[f_ind]
            self_ally_feature_sort[f_msk] = 0
            
            # Padding
            if len(self_ally_feature_sort) < MAX_NUM_ALL_OBS:
                self_ally_feature_sort = np.concatenate((
                    self_ally_feature_sort, 
                    np.ones(shape=(MAX_NUM_ALL_OBS-len(self_ally_feature_sort), CORE_DIM)) + np.nan
                ), axis=0)
            
            # ========== C. 拼接己方+敌方，填入当前 agent 的观测行 ==========
            # 前面是己方（含自己），后面是敌方
            OBS_ALL_AGENTS[i,:] = np.concatenate((self_ally_feature_sort, a2h_feature_sort), axis=0)


        # ======== Step 4: 关键物件观测（可选功能，当前禁用） ========
        MAX_OBJ_NUM_ACCEPT = 0  # 设为 0 则不包含物件观测
        self.N_Obj = len(self.key_obj)
        if MAX_OBJ_NUM_ACCEPT != 0:
            OBJ_UID_OFFSET = 32768  # 物件 UID 偏移量（与 agent UID 区分开）
            obs_arr = RawObsArray(key='GameObj')
            for i, obj in enumerate(self.key_obj):
                assert obj['uId'] - OBJ_UID_OFFSET == i
                # 物件的观测格式与 agent 相同（CORE_DIM=23 维统一结构）
                obs_arr.append(-self.uid_binary[i])  # 反转 UID 二进制（区分 agent 和 obj）
                obs_arr.append([
                    obj['uId'] - OBJ_UID_OFFSET,    # 物件索引
                    -1,                               # team=-1（非 agent）
                    True,                             # always alive
                    obj['uId'] - OBJ_UID_OFFSET,    # remote UID
                ])
                obs_arr.append([  # 3D 位置
                    obj['location']['x'], obj['location']['y'], obj['location']['z']
                ])
                obs_arr.append([  # 速度 + 其他属性
                    obj['velocity']['x'], obj['velocity']['y'], obj['velocity']['z']
                ] + [
                    -1,                         # hp（物件无 HP）
                    obj['rotation']['yaw'],     # yaw
                    0,                          # max_speed（物件不动）
                ])
            # 取前 MAX_OBJ_NUM_ACCEPT 个物件，并广播到所有 agent
            OBS_GameObj = my_view(obs_arr.get(), [len(self.key_obj), -1])[:MAX_OBJ_NUM_ACCEPT, :]
            OBS_GameObj = repeat_at(OBS_GameObj, insert_dim=0, n_times=self.n_agents)
            # 拼接到主观测右侧
            OBS_ALL_AGENTS = np.concatenate((OBS_ALL_AGENTS, OBS_GameObj), axis=1)

        return OBS_ALL_AGENTS




    def init_ship(self, agent_info, pos_ro):
        """
        初始化 Ship（舰船）类型智能体的 UE4 出生参数
        
        【Ship 兵种特性】
        - 最大速度较慢：500（相对于 Waterdrop 的 1000）
        - 出生位置：地图左侧 x=-2000
        - Y 轴间距较大：tid * 1000（舰船体积大需要更大间距）
        - 高度：z=500（空中/水面高度）
        
        【参数说明】
        ┌────────────┬────────────────────────────────────────────────┐
        │ 参数        │ 说明                                         │
        ├────────────┼────────────────────────────────────────────────┤
        │ agent_info │ dict, 来自 SubTaskConfig.agent_list 的条目     │
        │            │ 包含 type, team, tid, uid, init_fn_name 等     │
        │ pos_ro     │ float, 随机旋转角（预留参数，当前未使用）       │
        └────────────┴────────────────────────────────────────────────┘
        
        【返回值】
            dict: agent_property —— UE4 FAgentProperty 结构体的 Python 字典镜像
                  包含 UE4 生成该 agent 所需的全部参数
                  
        【agent_property 字段对照表（UE4 C++ ↔ Python）】
        ┌─────────────────┬───────────────────────────────────────────┐
        │ Python 键名      │ UE4 C++ 字段 / 含义                      │
        ├─────────────────┼───────────────────────────────────────────┤
        │ ClassName       │ UE4 蓝图类名（决定外观和行为逻辑）         │
        │ UID             │ 全局唯一标识符                           │
        │ IndexInTeam     │ 团队内序号                               │
        │ AgentTeam       │ 所属团队编号                             │
        │ InitLocation    │ 初始 3D 位置 (x,y,z)                     │
        │ InitRotator     │ 初始朝向 (pitch, roll, yaw)              │
        │ MaxMoveSpeed    │ 最大移动速度                             │
        │ AgentScale      │ 缩放比例 (x,y,z) —— 也影响质量！改时需谨慎│
        │ Color           │ 显示颜色（RGBA 字符串）                   │
        │ DebugAgent      │ 是否为调试 agent                         │
        │ RSVD1           │ 自定义保留参数（传给蓝图的自定义字符串）    │
        └─────────────────┴───────────────────────────────────────────┘
        
        【颜色约定】
        - team==0 (Ship 队): 绿色 '(R=0,G=1,B=0,A=1)'
        - team==1 (Waterdrop 队): 蓝色 '(R=0,G=0,B=1,A=1)'
        """
        agent_class = agent_info['type']  # UE4 蓝图类名（如 'Ship_BP_C'）
        team = agent_info['team']         # 所属团队编号
        tid = agent_info['tid']           # 团队内编号（tid 是智能体在队伍中的编号）
        uid = agent_info['uid']           # 全局唯一编号（uid 是智能体在仿真中的唯一编号）
        
        # --- 出生位置计算 ---
        x = -2000              # X 坐标：固定在地图左侧
        y = (tid * 1000)       # Y 坐标：按团队内编号排列，间距 1000
        z = 500                # Z 坐标：高度 500

        # 从默认配置深拷贝一份（避免修改原配置影响其他 agent）
        agent_property = copy.deepcopy(self.SubTaskConfig.AgentPropertyDefaults)
        # 覆盖 Ship 特有的属性
        agent_property.update({
                'DebugAgent': False,
                # 最大移动/飞行速度
                'MaxMoveSpeed':  500,
                # 缩放比例 —— 同时影响物体质量！请谨慎修改！
                'AgentScale'  : { 'x': 1,  'y': 1,  'z': 1, },
                # 团队归属
                'AgentTeam': team,
                # 选择要初始化的 UE4 类（蓝图类名）
                'ClassName': agent_class,
                # 自定义参数（透传给蓝图的命令行参数）
                'RSVD1': '',
                # 团队内排名
                'IndexInTeam': tid, 
                # 仿真系统中的全局唯一身份
                'UID': uid, 
                # 显示颜色（team 0 绿色，team 1 蓝色）
                'Color':'(R=0,G=1,B=0,A=1)' if team==0 else '(R=0,G=0,B=1,A=1)',
                # 初始位置
                'InitLocation': { 'x': x,  'y': y,  'z': z, },
                # 初始朝向和其他方向参数
                'InitRotator': { 'pitch': 0,  'roll': 0,  'yaw': 0, },
        }),
        return agent_property



    def init_waterdrop(self, agent_info, pos_ro):
        """
        初始化 Waterdrop（水滴/无人机）类型智能体的 UE4 出生参数
        
        【Waterdrop 兵种特性】
        - 最大速度较快：1000（相对于 Ship 的 500）—— 机动性强
        - 出生位置：地图右侧 x=+2000（与 Ship 阡陌相对）
        - Y 轴间距较小：tid * 200（无人机体积小可密集部署）
        - 高度：z=500（与 Ship 相同）
        - RSVD1 带自定义参数：'-MyCustomArg1=abc -MyCustomArg2=12345'
        
        【与 init_ship 的对比】
        ┌────────────────┬──────────────────┬────────────────────┐
        │ 属性            │ Ship             │ Waterdrop          │
        ├────────────────┼──────────────────┼────────────────────┤
        │ MaxMoveSpeed   │ 500（慢）        │ 1000（快）         │
        │ 出生 X         │ -2000（左侧）    │ +2000（右侧）       │
        │ Y 间距         │ 1000（大）       │ 200（小）           │
        │ RSVD1          │ ''（空）          │ 带自定义参数        │
        └────────────────┴──────────────────┴────────────────────┘
        
        参数与返回值参见 init_ship() 的文档（结构完全一致）。
        """
        agent_class = agent_info['type']
        team = agent_info['team']
        tid = agent_info['tid']
        uid = agent_info['uid']
        
        # --- 出生位置计算 ---
        x = +2000              # X 坐标：固定在地图右侧（与 Ship 相对）
        y = (tid * 200)        # Y 坐标：按编号排列，间距 200（密集部署）
        z = 500                # Z 坐标：高度 500

        agent_property = copy.deepcopy(self.SubTaskConfig.AgentPropertyDefaults)
        agent_property.update({
                'DebugAgent': False,
                # 最大移动速度（比 Ship 快一倍，体现机动性差异）
                'MaxMoveSpeed':  1000,
                # 缩放比例 —— 同时影响物体质量！请谨慎修改！
                'AgentScale'  : { 'x': 1,  'y': 1,  'z': 1, },
                # 团队归属
                'AgentTeam': team,
                # 选择要初始化的 UE4 类
                'ClassName': agent_class,
                # 自定义参数（透传给蓝图，Waterdrop 有额外参数）
                'RSVD1': '-MyCustomArg1=abc -MyCustomArg2=12345',
                # 团队内排名
                'IndexInTeam': tid, 
                # 仿真系统中的全局唯一身份
                'UID': uid, 
                # 显示颜色
                'Color':'(R=0,G=1,B=0,A=1)' if team==0 else '(R=0,G=0,B=1,A=1)',
                # 初始位置
                'InitLocation': { 'x': x,  'y': y,  'z': z, },
                # 初始朝向
                'InitRotator': { 'pitch': 0,  'roll': 0,  'yaw': 0, },
        }),
        return agent_property
