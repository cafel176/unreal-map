# PythonExample / hmp_minimal_modules 完整分析报告

> **项目名称**: HMP (Hybrid Multi-agent Playground)  
> **原始仓库**: https://github.com/binary-husky/hmp2g  
> **许可证**: MIT License  
> **作者**: Fu Qingxu, CASIA (中国科学院自动化研究所)  
> **生成时间**: 2026-05-27  

---

## 一、整体架构概述

HMP 是一个**混合多智能体强化学习(MARL)仿真平台**，支持在 Unreal Engine 4/5 虚拟环境中训练和测试多智能体协作/对抗算法。核心设计理念是：

- **Mission（任务）选择 Algorithm（算法）**：每个环境配置中通过 `TEAM_NAMES` 指定各队使用的算法
- **多团队异构对抗**：同一环境中不同队伍可使用完全不同的算法（如 PPO vs 脚本AI vs 随机策略）
- **并行环境加速**：通过共享内存 + 多进程实现大量并行仿真环境
- **UE 实时渲染联动**：支持 Unreal Editor 模式下实时可视化

### 系统架构图

```
┌─────────────────────────────────────────────────────────────────┐
│                        main.py (入口)                            │
│  配置解析 → 进程池初始化 → GPU选择 → 种子设置                     │
└──────────────────────┬──────────────────────────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────────────────────────┐
│                      task_runner.py                               │
│  主循环: act(决策) → step(环境推进) → update(状态更新)           │
│  支持 align_episode 同步模式 + train_time_testing 测试机制       │
└──┬─────────────────────────────┬────────────────────────────────┘
   │                             │
   ▼                             ▼
┌──────────────┐         ┌──────────────────┐
│ multi_team   │         │ MISSION/          │
│ .py /        │◄────────│ 环境路由+实例化    │
│ _parallel.py │  调用   │ (uhmap/sc2/...)   │
│ (团队调度)    │         └──────────────────┘
└──┬───────────┘
   │ 按TEAM_NAMES动态导入
   ├──────────────────────────────────────┐
   │                                      │
   ▼                                      ▼
┌──────────────┐                   ┌──────────────┐
│ ALGORITHM/   │                   │ ALGORITHM/   │
│ ppo_ma/      │                   │ random/      │
│ (PPO-MAPPO)  │                   │ (随机基线)   │
└──────────────┘                   │ script_ai/   │
                                   │ (脚本AI)     │
                                   └──────────────┘
```

---

## 二、目录结构总览

```
PythonExample/
├── README.md                          # 外层说明：连接 UE 开发/编译环境调试
└── hmp_minimal_modules/               # 核心模块（共 ~200 个文件）
    ├── README.md                      # HMP 使用说明
    │
    ├── main.py                        # ★ 程序入口：配置解析、进程池、GPU初始化
    ├── config.py                      # ★ 全局配置类 GlobalConfig（所有可调参数）
    ├── task_runner.py                 # ★ 任务运行器：主循环、episode管理、测试逻辑
    ├── cradle.py                      # 网络通信客户端存根（TCP）
    ├── multi_team.py                  # ★ 多团队串行调度器（MMPlatform）
    ├── multi_team_parallel.py         # ★ 多团队并行调度器（跨进程版 MMPlatform）
    ├── multi_server.py                # 多服务器实验分发器
    │
    ├── agent_with_sensor.jsonc        # 带传感器智能体场景配置 (4v4, PPO vs Random)
    ├── attack_post.jsonc              # 攻击据点场景 (8攻+1塔)
    ├── carrier.jsonc                  # 航母战斗场景 (20v20)
    ├── escape.jsonc                   # 突围场景 (8攻+4守)
    ├── formation.jsonc                # 编队战斗场景 (20v20)
    ├── reproduce.jsonc                # 大规模压力测试 (200智能体)
    │
    ├── LICENSE                        # MIT 许可证
    ├── cradle.ipynb                   # Jupyter Notebook 版本
    │
    ├── ALGORITHM/                     # 【算法库】59个文件
    │   ├── example_foundation.py      # 最简示例算法（返回零动作）
    │   ├── common/                    # 通用组件（16个文件）
    │   ├── hete_league_onenet_fix/    # 异构联赛 OneNet 修复版（12个文件）
    │   ├── my_ai/                     # 用户自定义算法模板（1个文件）
    │   ├── ppo_ma/                    # PPO/MAPPO 实现（10个文件）★核心RL算法
    │   ├── random/                    # 随机基线（2个文件）
    │   └── script_ai/                 # 预编程脚本AI（17个文件）
    │
    ├── MISSION/                       # 【环境/任务库】39个文件
    │   ├── env_router.py              # ★ 环境路由器：注册和创建环境实例
    │   ├── readme.md                  # Mission 编写指南
    │   ├── common/base_env.py         # 基础环境抽象接口
    │   └── uhmap/                     # UHMAP 虚幻仿真模块（37个文件）★核心
    │       ├── uhmap_env_wrapper.py   # ★ UHMAP 环境包装器（TCP通信+进程管理）
    │       ├── actionset.py           # 动作集 ASCII 编解码（旧版）
    │       ├── actionset_v3.py        # 动作集 ASCII 编解码（V3版，内容同上）
    │       ├── actset_lookup.py       # ★ 动作集查找表与编解码核心
    │       ├── agent.py               # 智能体数据结构
    │       ├── auto_download.py       # 自动下载 UE 二进制客户端
    │       ├── struct.cpp             # UE C++端数据结构定义（USTRUCT）
    │       ├── uhmap.md               # UHMAP 详细使用文档
    │       └── SubTasks/              # 13个具体子任务实现（26个文件）
    │
    ├── UTIL/                          # 【工具库】26个文件
    │   ├── config_args.py             # ★ JSONC 配置注入系统（ChainVar链式变量）
    │   ├── colorful.py                # 终端彩色输出（14种颜色print函数）
    │   ├── shm_pool.py                # 共享内存进程池（SmartPool, Cython加速）
    │   ├── auto_gpu.py                # GPU自动选择（nvidia-smi查询）
    │   ├── gpu_share.py / gpu_eater.py# GPU显存共享锁
    │   ├── batch_exp.py               # 批量实验执行（本地/远程SSH）
    │   ├── exp_helper.py              # SSH/SFTP 远程数据上传工具
    │   ├── data_struct.py             # 基础数据结构（UniqueList等）
    │   ├── file_lock.py               # 文件锁封装
    │   ├── network.py                 # Unix TCP 通信
    │   └── ...                        # 其他辅助模块
    │
    ├── VISUALIZE/                     # 【可视化模块】23个文件
    │   ├── mcom.py                    # ★ 核心可视化通信桥（Web/Native/Img/Threejs）
    │   ├── mcom_rt.py                 # 实时版mcom（UE4数据流+WebSocket）
    │   ├── mcom_rec.py                # 训练曲线记录与绘制家族
    │   ├── mcom_v2d.py                # 2D俯视图矢量绘图
    │   ├── mcom_replay.py             # 3D历史回放服务
    │   ├── seaborn_defaults.py        # 论文级Seaborn绘图样式
    │   ├── README.md                  # VHMAP 可视化完整文档
    │   ├── color.html                 # CSS颜色参考表（~150种颜色）
    │   ├── read_group_replay.ipynb    # 数据回放分析Notebook
    │   └── md_imgs/                   # 文档配图（SVG/GIF/JPG）
    │
    ├── ZDOCS/                         # 【文档与示例】29个文件
    │   ├── Dockerfile / DockerfilePython311  # Docker构建定义
    │   ├── setup_docker.md            # Docker部署指南
    │   ├── setup_no_docker.md         # 原生安装指南
    │   ├── setup_ubuntu.md            # Ubuntu环境搭建
    │   ├── use_pymarl2.md             # PyMARL2算法集成教程
    │   ├── use_unreal_hmap.md         # UHMAP二进制获取方式
    │   ├── pip_requirement.md         # Python依赖清单
    │   ├── test_examples.py           # 批量测试脚本
    │   ├── sc2checkversion            # StarCraft II SMAC环境源码
    │   ├── bashrc_suffix              # Shell便捷别名
    │   ├── ssh_pubkey.sh              # SSH公钥部署脚本
    │   └── examples/uhmap/*.jsonc     # 16个场景配置模板
    │
    └── ZHECKPOINT/                    # 实验输出目录（运行时生成）
```

---

## 三、各文件详细说明

### 3.1 根目录入口文件

#### `main.py` — 程序主入口
- **功能**: HMP 一切的起点，负责：
  1. 解析命令行参数（`--cfg xxx.jsonc`），加载JSONC配置并注入 `GlobalConfig`
  2. 初始化 Cython 扩展（pyximport）
  3. 创建 `SmartPool` 共享内存进程池（`num_threads // fold` 个进程）
  4. 初始化 PyTorch/GPU（自动选择空闲GPU、设置随机种子）
  5. 创建 `Runner` 并启动主循环
  6. 注册 atexit 清理函数防止共享内存泄漏
- **关键调用**: `prepare_args()` → `SmartPool()` → `pytorch_gpu_init()` → `Runner().run()`

#### `config.py` — 全局配置中心
- **功能**: 定义 `GlobalConfig` 类，包含所有可调参数：
  - **环境参数**: `env_name`, `env_path`（选择哪个Mission）
  - **并行参数**: `num_threads`(并行环境数), `fold`(每进程处理的环境数)
  - **训练参数**: `n_parallel_frame`(总帧数), `max_n_episode`(最大回合), `seed`, `device`(cpu/cuda)
  - **日志参数**: `note`(实验备注=日志子目录名), `logdir`, `draw_mode`(Img/Web/Native)
  - **测试参数**: `train_time_testing`, `test_interval`, `test_epoch`
  - **GPU控制**: `gpu_fraction`(最大显存占比), `gpu_party`(共享分组)
  - **高级特性**: `align_episode`(同步/异步episode), `ScenarioConfig`(自动链接到Mission配置)

#### `task_runner.py` — 核心任务运行器
- **功能**: 协调环境与算法的主循环引擎：
  - `Runner.run()`: 三步循环 → `platform_controller.act()`（算法决策）→ `envs.step()`（环境执行）→ `update_runner()`（状态更新）
  - 支持 **align_episode** 模式：已结束的线程暂停等待未结束线程
  - 内置 **train_time_testing** 测试机制：定期冻结训练策略进行评估
  - 记录 reward、win rate、team ranking 并通过 `mcv`（mcom logger）绘制曲线
  - 心跳显示（FPS计数 + Unicode动画字符）
- **关键类**: `Runner` — 包含 `init_runner()`, `run()`, `start_a_test_run()`, `_checkout_interested_agents()`

#### `multi_team.py` — 多团队串行调度器
- **功能**: `MMPlatform` 类，协调多个队伍的决策过程：
  - 根据 `TEAM_NAMES` 动态导入各队的算法Foundation类（格式: `"模块路径->类名"`）
  - `act()`: 对每个队伍拆分观测/奖励信息 → 调用该队算法的 `interact_with_env()` → 合并动作
  - 处理内部状态回传（以 `_xxx_` 为键名的特殊数据）
  - 支持回调 hook 机制（算法可通过 `_hook_` 键注册回调）
  - 支持 `RewardAsUnity/ObsAsUnity/ActAsUnity` 三种统一化模式
  - `notify_teams()`: 向所有队伍广播消息（如"test done"）

#### `multi_team_parallel.py` — 多团队并行调度器
- **功能**: `multi_team.py` 的**跨进程版本**，用于将不同队伍的算法分配到独立进程中：
  - `alg_parallel_wrapper`: 将算法包装为可在 SmartPool 中远程调用的对象
  - 通过 `exec_target()` 进行跨进程方法调用
  - 使用 deepcopy 传递 TeamInfo（避免序列化问题）
  - hook 回调也支持跨进程委托（`call_hook_deligate`）

#### `cradle.py` — 网络通信存根
- **功能**: 导入 Unix TCP 客户端/服务器类（`UnixTcpClientP2P`, `UnixTcpServerP2P`）

#### `multi_server.py` — 多服务器分发
- **功能**: 批量实验分发到多个远程服务器执行（含 n_run 参数化配置覆盖）

---

### 3.2 JSONC 配置文件（场景预设）

所有 `.jsonc` 文件遵循统一的三段式结构：

```jsonc
{
    // Part 1: HMP 核心配置 → 注入 config.py 的 GlobalConfig
    "config.py->GlobalConfig": { "note", "env_name", "device", ... },
    
    // Part 2: Mission 配置 → 注入 ScenarioConfig（队伍数/智能体数/地图等）
    "MISSION.uhmap.xxx->ScenarioConfig": { "N_AGENT_EACH_TEAM", "TEAM_NAMES", ... },
    
    // Part 3: 算法配置 → 注入各算法的 AlgorithmConfig
    "ALGORITHM.xxx->AlgorithmConfig": { "lr", "gamma", ... }
}
```

| 配置文件 | 场景 | 队伍配置 | 算法 | 特殊设置 |
|---------|------|---------|------|---------|
| `agent_with_sensor.jsonc` | 传感器智能体演示 | 4 vs 4 | Random vs Random | HeteAgents=true, 异构智能体 |
| `attack_post.jsonc` | 攻击据点 | 8攻 + 1塔 | ScriptAI(Random) vs Random | render=true, Windows路径 |
| `carrier.jsonc` | 航母战斗 | 20 vs 20 | Random vs Random | Linux路径 |
| `escape.jsonc` | 突围 | 8攻 + 4守 | EscapeGreen vs EscapeRed | 双方均脚本AI |
| `formation.jsonc` | 编队战斗 | 20 vs 20 | MomentumAgent x2 | 动量型移动 |
| `reproduce.jsonc` | 压力测试 | 200单队 | TestReproduce脚本 | TimeDilation=1 |

---

### 3.3 ALGORITHM/ — 算法库详解

#### 3.3.1 `example_foundation.py` — 最简算法示例
- **类**: `ExampleFoundation`
- **功能**: 返回全零动作的最小可用算法，仅作模板参考
- **接口要求**: `__init__(n_agent, n_thread, space, mcv, team)` + `interact_with_env(team_intel) → (actions, intel)`

#### 3.3.2 `common/` — 算法通用组件（16个文件）

| 文件名 | 功能摘要 |
|--------|---------|
| `alg_base.py` | **算法基类** `AlgorithmBase`: 定义标准接口 `interact_with_env()`, 初始化 n_agent/n_thread/space/device |
| `rl_alg_base.py` | **RL算法基类** `RLAlgorithmBase`: 继承AlgBase, 新增轨迹处理(`process_framedata`)、模型保存/加载、hook回调机制、数据完整性校验(hash check)、pause线程mask |
| `mlp.py` | 多层感知器网络层（PyTorch nn.Module） |
| `attention.py` | 注意力机制实现（用于实体间关系建模） |
| `norm.py` | 归一化层（LayerNorm/BatchNorm等） |
| `conc.py` | 拼接操作（特征拼接工具） |
| `hyper_net.py` | 超网络（HyperNetwork）实现 |
| `net_manifest.py` | 网络结构清单/注册表 |
| `logit2act.py` | Logit到动作的映射层 |
| `dl_pool.py` | 深度学习对象池 |
| `his.py` | 历史信息管理（RNN/LSTM状态缓存） |
| `pca.py` | PCA降维工具 |
| `ppo_sampler.py` | PPO采样器（通用） |
| `traj.py` | 单条轨迹数据结构 |
| `traj_gae.py` | GAE（广义优势估计）计算 |
| `traj_manager.py` | 批量轨迹管理器（收集/存储/提交训练） |

#### 3.3.3 `ppo_ma/` — PPO/MAPPO 算法实现（10个文件）★核心

| 文件名 | 功能摘要 |
|--------|---------|
| `foundation.py` | **PPO算法主控** `ReinforceAlgorithmFoundation(RLAlgorithmBase)`: 初始化ShellEnvWrapper→Policy Network→PPO Trainer→BatchTrajManager; 实现 `action_making()`(前向推理+轨迹收集钩子), `save_model/load_model`, `_config_on_fly`(运行时热修改配置) |
| `net.py` | **策略网络** `Net`: Actor-Critic网络, 含注意力编码器, 输出(action, value, log_prob); 支持StagePlanner分阶段学习 |
| `ppo.py` | **PPO训练器** `PPO(PPOTrainer)`: 实现clip-PPO损失函数(Actor loss+Critic loss+Entropy bonus), 梯度裁剪, 学习率调度; `train_on_traj()`从BatchTrajManager获取数据进行mini-batch迭代训练 |
| `shell_env.py` | **外壳环境包装器** `ShellEnvWrapper`: 在真实环境交互前后添加预处理/后处理——历史观测滚动窗口填充、死亡智能体obs替换、可用动作掩码生成、动作格式转换 |
| `trajectory.py` | **批量轨迹管理** `BatchTrajManager`: 管理n_thread条并行轨迹, 收集frame data直到满足train_traj_needed条件后触发trainer.train_on_traj(), 支持GAE优势估计 |
| `stage_planner.py` | **阶段规划器** `StagePlanner`: 控制训练阶段切换(如预训练→正式训练→精调) |
| `ppo_sampler.py` | PPO专用采样器（继承common版本） |
| `ccategorical.py` | 带约束的分类分布（处理可用动作掩码） |
| `div_tree.py` | 分割树数据结构 |
| `cython_func.pyx` | Cython加速数值运算（撕裂/合并浮点数） |

#### 3.3.4 `random/` — 随机基线算法（2个文件）

| 文件名 | 功能摘要 |
|--------|---------|
| `foundation.py` | 提供7种随机控制器类: `RandomController`(纯随机整数) → `DummyRandomControllerWithActionSetV1/V2/V4` → `RandomControllerWithActionSetV1`(Carrier版) → `RandomControllerWithMomentumAgent`; 各类差异在于使用的 ActionConvert 类不同 |
| `actionset.py` | **动作转换器集合**: 定义8种ActionConvert类, 将离散动作ID映射为UHMAP能理解的ASCII动作字符串(如 `'ActionSet1::SpecificMoving;Dir+X'`); 每个转换器包含 `dictionary_args`(动作字典), `convert_act_arr()`(编码), `get_tp_avail_act()(可用动作掩码)` |

#### 3.3.5 `script_ai/` — 预编程脚本AI（17个文件）

| 文件名 | 功能摘要 |
|--------|---------|
| `decision.py` | 决策框架基类：定义脚本AI的标准决策流程 |
| `assignment.py` | 目标分配：将攻击/防守目标分配给各智能体 |
| `stance.py` | 态势判断：分析战场形势（优劣/距离/威胁度） |
| `blue_strategy.py` | 蓝方通用战术策略 |
| `red_strategy.py` | 红方通用战术策略 |
| `a_attackpost.py` | **攻击据点专用AI** `AttackPostPreprogramBaseline`: 8个攻方智能体协同攻击1个防御塔 |
| `a_escape.py` | **突围专用AI**: `EscapeGreenPreprogramBaseline`(绿方攻方) + `EscapeRedPreprogramBaseline`(红方守方坦克防线) |
| `a_test_reproduce.py` | **复现测试AI** `TestReproduce`: 200个智能体的确定性行为验证 |
| `dummy.py` | 最简哑AI（无操作） |
| `dummy_uhmap.py` | UHMAP专用哑AI |
| `manual.py` | 人工接管模式 |
| `global_params.py` | 全局战术参数常量 |
| `module_evaluation.py` | 模块评估工具 |
| `uhmap_bb.py` | UHMAP BreakingBad(VIP护送)专用脚本 |
| `uhmap_island.py` | UHMAP JustAnIsland(岛屿展示)专用脚本 |
| `uhmap_ls.py` | UHMAP LargeScale大规模场景专用脚本 |
| `uhmap_ls_mp.py` | uhmap_ls的多进程版本 |

#### 3.3.6 `hete_league_onenet_fix/` — 异构联赛算法（12个文件）
- 基于 `ppo_ma` 的变体，支持**异构智能体**（同一队伍内智能体类型不同，如 UAV + CAR 混合）
- 新增文件: `hete_net.py`(异构网络, 不同类型智能体使用不同编码头), `hete_assignment.py`(异构目标分配)
- 其他文件结构与 `ppo_ma/` 基本对应

#### 3.3.7 `my_ai/` — 用户自定义算法模板（1个文件）
- `foundation.py`: 提供两种模板:
  - `ReinforceAlgorithmFoundation`: 随机执行 ChangeColor/FireToWaterdrop/MoveToDirection
  - `DiscreteRLFoundation`: 从预定义动作列表中随机选择

---

### 3.4 MISSION/ — 环境/任务库详解

#### 3.4.1 `env_router.py` — 环境路由器（核心枢纽）
- **功能**: 维护两个字典：
  - `import_path_ref`: 环境名 → ScenarioConfig 所在模块路径（如 `"uhmap" → "MISSION.uhmap.uhmap_env_wrapper"`）
  - `env_init_function_ref`: 环境名 → 环境工厂函数
- **API**: 
  - `load_ScenarioConfig(env_name)`: 加载指定环境的配置类（触发ChainVar链式绑定）
  - `make_parallel_envs(process_pool, marker=None)`: 创建并行环境池（支持 Docker/Cython/DLL 等特殊初始化）

#### 3.4.2 `common/base_env.py` — 基础环境接口
- `BaseEnv`: 抽象基类，声明 `step()`, `reset()`, `observation_space`, `action_space`, `rank`
- `RawObsArray`: 高效观测向量拼接工具（延迟内存分配 + 动态buffer扩展）

#### 3.4.3 `uhmap/` — UHMAP 虚幻仿真模块（37个文件）★核心

##### `uhmap_env_wrapper.py` — UHMAP 环境包装器
- **`ScenarioConfig` 类**: 定义全部UHMAP场景参数：
  - 队伍配置: `N_TEAM`, `N_AGENT_EACH_TEAM`, `AGENT_ID_EACH_TEAM`, `TEAM_NAMES`
  - 仿真参数: `MaxEpisodeStep`, `StepGameTime`, `TimeDilation`(时间膨胀倍速)
  - 渲染参数: `render`(是否渲染), `UElink2editor`(是否连接UE编辑器)
  - 连接参数: `UhmapPort`(TCP端口), `UhmapVersion`, `UnrealLevel`(关卡名)
  - 路径参数: `UhmapRenderExe`(渲染端exe), `UhmapServerExe`(服务器端exe)
  - 子任务: `SubTaskSelection`（选择具体任务类型）
  - 高级选项: `HeteAgents`(异构智能体), `StateProvided`, `EntityOriented`
- **`make_uhmap_env()` 工厂函数**: 根据 SubTaskSelection 动态实例化对应子任务类
- **`UhmapEnv(BaseEnv)` 类**:
  - `__init__()`: 启动UE进程(Server或Render模式) → 自动端口分配 → 建立TCP连接 → 平台适配(Windows/Linux路径差异) → 自动下载缺失的二进制
  - `activate_simulation()`: 完整启动流程（端口发现→进程启动→握手→确认连接）
  - `terminate_simulation()`: 发送关闭命令
  - `reset()/step()`: 抽象方法，由子任务实现

##### `actset_lookup.py` — 动作集查找与编解码核心
- **Part 1 - RL接口**: `dictionary_items`（27个离散动作: Idle/SpecificMoving/PatrolMoving/SpecificAttacking等）
- **Part 2 - 动作翻译**: 
  - `encode_action_as_digits(main_cmd, sub_cmd, x, y, z, UID, T, T_index)`: 编码为8维数字向量
  - `decode_action_as_string(digits)`: 解码为ActionSet2字符串
- **Part 3 - 默认属性**: `AgentPropertyDefaults` 字典（ClassName/Speed/Hp/WeaponCD/Range/Color等）
- **Part 4 - 兼容性检查**: `binary_friendly()` 浮点精度验证

##### `agent.py` — 智能体数据结构
- `Agent` 类: 存储 team/team_id/uid, 维护 alive/location/rotation/velocity/hp/speed 等属性
- `update_agent_attrs()`: 从UE JSON响应更新属性, 派生 pos3d/pos2d/vel3d/vel2d/scale/yaw 便捷属性

##### 其他支撑文件
| 文件名 | 功能 |
|--------|------|
| `actionset.py` / `actionset_v3.py` | ASCII动作字符串↔数字数组编解码 (`strActionToDigits` / `digitsToStrAction`) |
| `auto_download.py` | 从OneDrive自动下载UE二进制客户端（按平台/版本选择） |
| `struct.cpp` | UE C++端数据结构（FAgentProperty/FParsedDataInput/FAgentDataOutput/FGlobalDataOutput等USTRUCT） |
| `uhmap.md` | 完整使用文档（配置参数表/智能体初始化/单位转换/算法接口说明） |

##### `SubTasks/` — 13个具体子任务（26个文件 = 13个任务类 + 13个配置类）

| 任务名 | 队伍规模 | 智能体类型 | 战术特点 | 配置类 |
|--------|---------|-----------|---------|--------|
| **UhmapLargeScale** | 10 vs 10 (20) | CAR/CAR_Laser交替 | 标准规模对抗 | `UhmapLargeScaleConf` |
| **UhmapAdversial** | 10 vs 10 (20) | UAV_Support/CAR/CAR_Laser混合 | 异构对抗 | `UhmapAdversialConf` |
| **UhmapAttackPost** | 8 + 1塔 (9) | PosAttacker/Lv3_DefenceTower | 攻方摧毁固定防御塔 | `UhmapAttackPostConf` |
| **UhmapEscape** | 8攻 + 4守 (12) | PosAttacker/Lv3_DefenceTank | 攻方突破防线 | `UhmapEscapeConf` |
| **UhmapCarrier** | 19+1 vs 19+1 (40) | SmallDrone/Carrier(Hp=500) | 航母为核心目标的空战 | `UhmapCarrierConf` |
| **UhmapFormation** | 20 vs 20 (40) | Lv3_MomentumAgentWithHp | 同质化无人机编队对抗 | `UhmapFormationConf` |
| **UhmapBreakingBad** | VIP护送 vs 车队 | RLA_UAV_VIP(Hp=1)/CAR | VIP护送+地标距离奖励 | `UhmapBreakingBadConf` |
| **UhmapIntercept** | 11攻 + 3标 + 2守 (16) | Attacker/Landmark/Defender | Attacker到达/摧毁Landmark | `UhmapInterceptConf` |
| **UhmapHuge** | 10 vs 10 (20) | RLA_CAR_Laser/CAR交替(scale=0.5) | 缩小尺度的大规模测试 | `UhmapHugeConf` |
| **UhmapJustAnIsland** | 10 PlaneAgent (10) | PlaneAgent | 空中表演(AirShow/AirAttack DemoType) | `UhmapJustAnIslandConf` |
| **UhmapPreyPredator** | 10猎物 + 3捕食者 (13) | 经典非对称 | 捕食者-猎物经典场景 | `UhmapPreyPredatorConf` |
| **UhmapWaterdrop** | 10 Ship + 2 Waterdrop (12) | Ship/Waterdrop | Ship存活判定胜负 | `UhmapWaterdropConf` |
| **UhmapReproduce** | 200 DummyAgent (200) | DummyAgent | 大规模压力测试 | `UhmapReproduceConf` |

每个子任务的公共基类为 `SubtaskCommonFn`（继承 UhmapEnv）：
- `parse_response_ob_info()`: 解析UE返回的距离矩阵/事件/智能体状态
- `make_obs()`: 构建23维核心观测向量（uid二进制+index/team+pos3d+vel3d+hp+yaw），按距离排序填充友/敌槽位
- `gen_reward_and_win()`: 通用奖励逻辑（击杀奖励+存活判定）

---

### 3.5 UTIL/ — 工具库详解（26个文件）

| 文件名 | 功能摘要 |
|--------|---------|
| **`config_args.py`** | **★ 配置注入核心**: `prepare_args()` 从JSONC加载配置并注入Python类的属性；`ChainVar` 实现参数链式绑定(一个参数变化联动其他参数)；支持 TEMP 算法文件夹只读镜像、备份文件、日志路径冲突检测 |
| **`colorful.py`** | 终端彩色输出：14种 ANSI 颜色 print 函数（中文: `print紅/print綠/...`; 英文: `print_red/print_bold_red/...`）；Windows兼容(colorama)；非TTY自动降级 |
| **`shm_pool.py`** | **★ 共享内存进程池** `SmartPool`: 基于POSIX共享内存的高性能进程间通信池；支持 fold（一进程多线程）、add_target（注册可调用目标）、exec_target（跨进程调用）；Cython编译加速 |
| **`auto_gpu.py`** | GPU自动选择: 调用 `nvidia-smi` 查询显存/功耗，按空闲程度排序选最优GPU；A100优先权重 |
| **`gpu_share.py`** | GPU共享锁: `GpuShareUnit`(上下文管理器)，基于文件锁+.lock+.json注册表实现GPU排队占用 |
| **`gpu_eater.py`** | GPU显存守护进程: 用零张量占满剩余显存，通过Unix Socket接收释放/重占命令，1小时无活动自动退出 |
| **`batch_exp.py`** | 批量实验执行: 参数化配置覆盖→生成多个JSONC→本地/远程SSH(byobu)分发执行→彩色差异对比 |
| **`exp_helper.py`** | SSH/SFTP工具: `DataCentralServer`(中央存储配置), `MySFTPClient`(递归上传/下载目录), `upload_exp`(实验结果上传) |
| **`fetch_multiserver.py`** | 多服务器结果拉取: SSH连接多节点→遍历实验目录→SFTP批量下载ZHECKPOINT |
| **`data_struct.py`** | `UniqueList`(去重列表容器), `remove_prefix/suffix`字符串工具 |
| **`file_lock.py`** | `FileLock`(基于filelock的.lock文件封装) |
| **`network.py`** | `UnixTcpClientP2P`/`UnixTcpServerP2P`: Unix Domain Socket TCP通信 |
| **`tensor_ops.py`** | 张量操作工具: `my_view`(reshape), `repeat_at`(维度重复), `__hash__`(数据哈希校验) |
| *其余文件* | `hmp_daemon.py`(周期守护进程), `pip_find_missing.py`(依赖检查), `exp_profile.py`(实验批处理器) 等 |

---

### 3.6 VISUALIZE/ — 可视化模块详解（23个文件）

| 文件名 | 功能摘要 |
|--------|---------|
| **`mcom.py`** | **★ 核心可视化通信桥** `mcom` 类: 2D/3D可视化的主接口；支持 Web(Native窗口)/Native(Matplotlib图)/Img(图片文件)/Threejs(3D WebGL) 四种模式；子进程架构（DrawProcess/DrawProcessThreejs/MyHttp），通过TCP队列通信确保"绝不中断主程序" |
| **`mcom_rt.py`** | **实时版mcom**: 增强 `mcom.py`，新增 UE4 数据流发送功能（`发送虚幻4数据流`/`发送虚幻4数据流_多智能体`）；WebSocket 实时推送替代轮询；更大日志文件自动切分(5亿行上限) |
| **`mcom_rec.py`** | **训练曲线录制家族** `rec_family`: 变量注册/时间轴绑定/百分位数裁剪(3%-97%)/高级重叠曲线绘制(按组别对比)/平滑处理；输出 Web(HTML)/Native(窗口)/Img(图片) |
| **`mcom_v2d.py`** | **2D矢量绘图家族** `v2d_family`: 仅 Native 模式的2D俯视图智能体可视化；支持圆形/矩形/坦克三种形状；地形等高线渲染/扇形攻击范围/智能体连线/颜色分组管理 |
| **`mcom_replay.py`** | **3D历史回放** `RecallProcessThreejs`: 从 gzip 压缩备份文件(`backup.dp.gz`)读取3D历史数据；Flask HTTP服务提供回放；支持断点续传（客户端指针跟踪） |
| **`mcom_def.py`** | 函数名列表(`fn_names`)和中英文别名对齐表(`align_names`)定义；日志索引查找 |
| **`seaborn_defaults.py`** | 论文级 Seaborn 绘图样式：Times New Roman 字体、调色板滚动提升、字典过滤/查找/重命名、图片保存+云上传 |
| **`threejs_replay.py`** | 3D回放CLI入口：解析 `-f`(文件) `-p`(端口) 参数启动回放服务 |
| **`mcom_test.py`** | 测试脚本：演示 resume_mod（从历史日志恢复继续绘制） |
| **`color.html`** | CSS颜色参考表（~150种颜色的英文名/中文名/HEX/RGB值） |
| **`README.md`** | VHMAP 完整文档：安装/快速入门/API文档/回放/界面操作指南 |
| **`read_group_replay.ipynb`** | Jupyter数据分析Notebook：日志发现/数据读取/截断/平滑/tsplot绘图 |
| **`md_imgs/`** | 文档配图: SVG架构图(2张) + 场景截图(2张) + GIF动画演示(5张) |

---

### 3.7 ZDOCS/ — 文档与配置示例（29个文件）

| 分类 | 文件 | 功能 |
|------|------|------|
| **Docker构建** | `Dockerfile` | CUDA 11.5 + Python 3.8 完整环境（PyTorch/SMAC/Redis/Java/SSH） |
| | `DockerfilePython311` | CUDA 11.7 + Python 3.11（含代理配置） |
| **部署指南** | `setup_docker.md` | Docker详细步骤（nvidia-docker/50GB空间/SSH/RDP/Docker-in-Docker） |
| | `setup_no_docker.md` | 原生安装（Python 3.8 + pip + SC2 + UHMP二进制） |
| | `setup_ubuntu.md` | Ubuntu基础（Docker + NVIDIA Container Toolkit） |
| | `setup_ue_docker.md` | 含UE的Docker容器（500GB空间需求） |
| **使用指南** | `use_pymarl2.md` | PyMARL2集成教程（含完整private_debug.jsonc示例） |
| | `use_unreal_hmap.md` | UHMAP二进制获取（API自动下载/SharePoint/源码编译） |
| **依赖** | `pip_requirement.md` | 6组依赖：通用/UHMAP+SC2/可视化/性能/功能性/远程管理 |
| **工具** | `test_examples.py` | 批量测试（自动发现jsonc + 本地/远程执行） |
| | `sc2checkversion` | StarCraft II SMAC环境完整源码(~69KB) |
| **Shell配置** | `bashrc_suffix` | 常用别名（nv/killhmp/hmp/vscode/ftop/xrdp_reset） |
| | `ssh_pubkey.sh` | SSH公钥一键部署 |
| **示例配置** | `examples/uhmap/*.jsonc` (16个) | 场景模板：AirAttack/AirShow/hlt+50vs50/ppoma*/qmix*/qplex/qtran/random_waterdrop |

---

## 四、数据流与执行流程

### 4.1 启动流程

```
用户执行: python main.py -c xxx.jsonc
    │
    ├─① prepare_args() 解析JSONC → 注入 GlobalConfig 和 ScenarioConfig
    ├─② load_ScenarioConfig() → ChainVar 链式绑定（note → logdir → logdir_cv）
    ├─③ SmartPool(fold, proc_num) 创建共享内存进程池
    ├─④ pytorch_gpu_init() → sel_gpu() 自动选择GPU → 设置CUDA_VISIBLE_DEVICES
    ├─⑤ Runner(process_pool) 创建
    │     ├─ make_parallel_envs() → env_router → UhmapEnv × N线程
    │     ├─ MMPlatform(envs) → 按 TEAM_NAMES 导入算法Foundation
    │     └─ init_runner() → envs.reset()
    └─⑥ runner.run() 进入主循环
```

### 4.2 单步执行流程

```
for each frame:
    │
    ├─ [ALG侧] platform_controller.act(info_runner):
    │     for each team t:
    │       ├─ _split_intel(): 按t_members拆分 obs/reward/done/info
    │       ├─ algo.interact_with_env(t_intel):
    │       │     ├─ shell_env.preprocess()  (历史窗口/死智能体处理/动作掩码)
    │       │     ├─ policy.act(obs) → (action, value, log_prob)
    │       │     └─ 返回 (action, {_hook_: traj_frag_callback})
    │       └─ _append_act_to_list(): 合并所有agent的动作
    │     actions_list = swapaxes([n_agent, n_thread] → [n_thread, n_agent])
    │
    ├─ [ENV侧] envs.step(actions_list):
    │     ├─ TCP发送动作到UE Server
    │     ├─ UE仿真一步 → 返回 (obs_new, reward, done, info)
    │     └─ 解析响应 → 构建numpy数组
    │
    └─ [更新] update_runner(done, obs, reward, info):
          ├─ 更新 Latest-Obs / Latest-Reward / Current-Obs-Step
          ├─ for each done thread:
          │     ├─ 累加 Recent-Reward-Sum
          │     ├─ 记录 Win / Team-Ranking
          │     ├─ deal_with_hook() → traj_waiting_hook(new_frag) → process_framedata():
          │     │     └─ batch_traj_manager.feed_traj() → 当收集够时 trigger trainer.train_on_traj()
          │     └─ ENV-PAUSE[thread] = True (if align_episode)
          └─ 所有thread paused → 重启全部 (if align_episode)
```

### 4.3 配置注入机制（JSONC → Python类属性）

这是 HMP 最独特的设计之一。JSONC 配置文件的键格式为：

```
"Python模块路径->类名->属性名": 新值
```

例如:
```jsonc
{
    "config.py->GlobalConfig": { "note": "my_experiment", "num_threads": "64" },
    "MISSION.uhmap.uhmap_env_wrapper.py->ScenarioConfig": { "N_AGENT_EACH_TEAM": [10, 10] },
    "ALGORITHM.ppo_ma.foundation.py->AlgorithmConfig": { "lr": 0.0001, "gamma": "0.99" }
}
```

`config_args.prepare_args()` 会：
1. 解析JSONC（commentjson支持注释）
2. 按键名定位到对应的 Python 类
3. 用 `override_config_file()` 强制覆写类属性（字符串值会自动转为 int/float/list）
4. 触发 `ChainVar` 链式更新（如 `note` 改变 → `logdir_cv` 自动更新为新路径）

---

## 五、关键技术要点总结

### 5.1 设计亮点

| 特性 | 说明 |
|------|------|
| **Mission选Algorithm** | 环境配置决定算法，同环境不同队伍可用不同算法，天然支持异构对抗 |
| **JSONC声明式配置** | 无需改代码即可切换环境/算法/超参，支持注释和链式变量 |
| **共享内存并行** | SmartPool基于POSIX shm，避免pickle序列化开销 |
| **Hook回调机制** | 算法通过 `_hook_` 注册延迟回调，在reward就绪时完成轨迹组装 |
| **多模式可视化** | Web/Native/Img/Threejs四种输出，子进程架构不阻塞训练 |
| **GPU共享安全** | gpu_eater守护进程 + 文件锁排队，多训练进程安全共享GPU |
| **运行时配置修改** | `_config_on_fly()`: 通过cmd_io.txt文件实时修改超参数 |

### 5.2 支持的环境与算法矩阵

| 环境 | 说明 | 可用算法 |
|------|------|---------|
| **uhmap** (UHMAP) | Unreal Engine 4/5 3D虚拟仿真 | PPO-MAPPO / QMIX / QPLEX / QTRAN / Random / ScriptAI / PyMARL2 |
| **sc2** (StarCraft II) | 即时战略游戏2D仿真 | Conc(Concentration) / PyMARL2系列 |
| **sr_tasks** | 其他自定义任务 | （可扩展） |

### 5.3 文件统计

| 目录 | 文件数 | 主要语言 |
|------|--------|---------|
| ALGORITHM/ | 59 (.py=57, .pyx=2) | Python + Cython |
| MISSION/ | 39 (.py=35, .md=2, .cpp=1, .pyx=1) | Python + C++ + Cython |
| UTIL/ | 26 (.py=23, .pyx=2, .sh=1) | Python + Cython + Shell |
| VISUALIZE/ | 23 (.py=10, .html=1, .md=1, .gif=5, .jpg=3, .svg=2) | Python + HTML + JS |
| ZDOCS/ | 29 (.jsonc=15, .md=7, .=4, .sh=1, .py=1) | JSONC + Markdown + Shell |
| **根目录** | 15 (.py=7, .jsonc=6, .ipynb=1, .md=1) | Python + JSONC |
| **总计** | **~191 个有效文件** | |

---

*本报告由 CodeBuddy AI 自动生成，基于对 `PythonExample/hmp_minimal_modules` 目录下所有文件的完整扫描与分析。*
