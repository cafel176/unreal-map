# UHMP 模块详细分析文档

## 一、项目概述

**UHMP (Unreal HMP)** 是一个基于 **Unreal Engine** 的强化学习（Reinforcement Learning）环境模块，主要功能是作为 **Python 训练框架（如 RLlib、Stable-Baselines3 等）与 UE 游戏环境之间的通信桥梁**，支持 TCP/IP 协议进行数据交换，并集成了人群模拟、AI 控制等游戏功能。

### 核心依赖模块
从 `UHMP.Build.cs:11` 可以看到：
- **Core, CoreUObject, Engine**: UE 核心引擎模块
- **Sockets, Networking**: 网络通信支持
- **Jsonx, JsonxUtilities**: JSON 序列化/反序列化
- **XtensorAPI**: 张量计算 API（用于距离矩阵等数据结构）

---

## 二、文件功能详解

### 1. `UHMP.h` / `UHMP.cpp` — 模块入口
- **类型**: UE 模块定义文件
- **功能**: 
  - 声明主模块 `UHMP`
  - 使用 `IMPLEMENT_PRIMARY_GAME_MODULE` 宏注册为默认游戏模块
  - 这是整个插件的入口点

**源码:**
```cpp
// UHMP.h
#pragma once
#include "CoreMinimal.h"

// UHMP.cpp
#include "UHMP.h"
#include "Modules/ModuleManager.h"
IMPLEMENT_PRIMARY_GAME_MODULE( FDefaultGameModuleImpl, UHMP, "UHMP" );
```

---

### 2. `DataStruct.h` — 核心数据结构定义 ⭐⭐⭐
这是整个项目的**核心数据层**，定义了所有 Python ↔ UE 之间传输的数据格式：

| 结构体 | 用途 |
|--------|------|
| `FAgentProperty` | Agent 初始化属性（类名、队伍ID、位置、血量、武器CD、感知范围等）|
| `FParsedDataInput` | 从 TCP 接收的解析后输入数据（命令类型、Agent设置数组、动作指令、时间步）|
| `FAgentDataOutput` | 单个 Agent 的输出状态（存活状态、位置、旋转、速度、血量、可用动作、奖励值等）|
| `FKeyObjDataOutput` | 关键物体数据输出（UID、位置、血量）|
| `FGlobalDataOutput` | 全局环境数据（团队奖励、事件列表、可见性矩阵、距离矩阵、回合结束标志等）|
| `FAgentDataOutputArr` | 完整输出包（Agent 数组 + 全局数据）|

#### FAgentProperty 关键字段:
```cpp
USTRUCT(BlueprintType)
struct FAgentProperty {
    GENERATED_BODY()
    FString ClassName;        // Agent 类名（蓝图路径）
    int AgentTeam;            // 队伍编号
    int IndexInTeam;          // 队内索引
    int UID;                  // 全局唯一 ID
    bool DebugAgent;          // 调试模式标记
    float MaxMoveSpeed;       // 最大移动速度
    FVector InitLocation;     // 初始位置
    FVector InitRotation;     // 初始旋转
    FRotator InitRotator;     // 初始朝向
    FVector AgentScale;       // 缩放比例
    FVector InitVelocity;     // 初始速度
    float AgentHp;            // 血量
    float WeaponCD;           // 武器冷却时间
    bool IsTeamReward;        // 是否使用团队奖励
    FString Type;             // Agent 类型
    FString WeaponType;       // 武器类型
    FString Color;            // 颜色标识
    float DodgeProb;          // 闪避概率 (0.0)
    float ExplodeDmg;         // 爆炸伤害 (20.0)
    float FireRange;          // 射程 (1000.0)
    float GuardRange;         // 警戒范围 (1400.0)
    float PerceptionRange;    // 感知范围 (1400.0)
};
```

#### FParsedDataInput 关键字段:
```cpp
USTRUCT(BlueprintType)
struct FParsedDataInput {
    GENERATED_BODY()
    bool valid;                       // 数据有效性标志
    FString DataCmd;                  // 命令类型 (如 "reset", "step")
    int NumAgents;                    // Agent 数量
    TArray<FAgentProperty> AgentSettingArray;  // Agent 设置数组
    int TimeStep;                     // 当前时间步
    int TimeStepMax;                  // 最大时间步
    TArray<float> Actions;            // 连续动作空间
    TArray<FString> StringActions;    // 离散动作空间
};
```

#### FAgentDataOutput 关键字段:
```cpp
USTRUCT(BlueprintType)
struct FAgentDataOutput {
    GENERATED_BODY()
    bool Valid;
    bool AgentAlive;             // 存活状态
    int AgentTeam;               // 队伍编号
    int IndexInTeam;             // 队内索引
    int UID;                     // 唯一 ID
    float MaxMoveSpeed;
    FVector AgentLocation;       // 当前位置
    FRotator AgentRotation;      // 当前旋转
    FVector AgentScale;          // 缩放
    FVector AgentVelocity;       // 当前速度
    float AgentHp;               // 当前血量
    float WeaponCD;              // 当前武器冷却
    int PreviousAction;          // 上一步动作
    TArray<int> AvailActions;    // 可用动作列表
    TArray<int> AgentPerception; // 观测/感知信息
    float Reward;                // 强化学习奖励信号
    bool IsTeamReward;           // 是否团队奖励
    TArray<FString> Interaction; // 交互记录
    FString Type;                // 类型
};
```

#### FGlobalDataOutput 关键字段:
```cpp
USTRUCT(BlueprintType)
struct FGlobalDataOutput {
    GENERATED_BODY()
    bool Valid;
    float TeamReward;                   // 团队总奖励
    bool UseTeamReward;                 // 是否使用团队奖励模式
    TArray<FString> Events;             // 事件列表
    TArray<int> VisibleMatFlatten;      // 可见性矩阵（展平）
    TArray<float> DisMatFlatten;        // 距离矩阵（展平）
    float MaxEpisodeStep;               // 最大回合步数 (999)
    int TimeCnt;                        // 时间计数器
    float Time;                         // 游戏时间
    bool EpisodeDone;                   // 回合结束标志
    FString EpisodeEndReason;           // 回合结束原因
    int TeamWin;                        // 获胜队伍 (-1: 未结束)
    TArray<FKeyObjDataOutput> KeyObjArr; // 关键物体数组
    FString LevelName;                  // 关卡名称
    FXTensor DistanceMat;               // 距离矩阵（张量格式）
};
```

---

### 3. `HmpPythonIO.h` / `HmpPythonIO.cpp` — TCP 通信核心 ⭐⭐⭐⭐⭐
这是**最重要的功能模块**，负责 UE 与 Python 端的全部网络通信。

#### 类定义:
```cpp
UCLASS()
class UHMP_API AHmpPythonIO : public AActor {
    GENERATED_BODY()
public:
    AHmpPythonIO();
protected:
    void BeginDestroy() override;

private:
    FSocket* ListenSocket = NULL;      // 监听 Socket
    FSocket* TcpAccpetedSocket = NULL; // 已接受连接 Socket
    
    // 缓冲区配置 (16MB)
    int32 SendBufferSize = 1024 * 1024 * 16;
    int32 ReceiveBufferSize = 1024 * 1024 * 16;
    uint8* SendBuffer;                 // 发送缓冲区
    uint8* RecvBuffer;                 // 接收缓冲区
    uint8* RecvDecompressBuffer;       // 解压缓冲区

public:  // BlueprintCallable 函数
    // === TCP 服务端管理 ===
    void StartTcpServer(int32 InListenPort);           // 启动服务
    void TcpServerWaitClient();                         // 等待客户端连接
    bool TcpServerHasWaitingClient();                   // 检查待连接客户端
    
    // === 数据发送 ===
    void ConvertOutDataToJsonAndSendTcp(
        TArray<FAgentDataOutput> TcpOutDataArr, 
        FGlobalDataOutput GlobalData, 
        float& toJsonTime, float& encTime, float& sendTime);
    
    // === 数据接收 ===
    bool TcpServerHasRecvData();                        // 是否有待接收数据
    FString TcpServerRecvBlocked(bool checkEOF, float& tcpWaitTime, float& decodeTime); // 阻塞接收
    FParsedDataInput ParsedTcpInData(FString TcpLatestRecvString);  // 解析JSON到结构体
    
    // === 引擎控制 ===
    void ChangeEngineFixedFrameRate(float fps);          // 修改帧率 (2~5000)
    void DisableRendering();                             // 禁用渲染（不推荐使用）
    void EnableRendering();                              // 启用渲染（不推荐使用）
    
    // === 工具函数 ===
    void sleep_thread(float second);                     // 线程睡眠
    void exit_hmp(bool force);                           // 强制退出
    void tic();                                          // 计时开始
    float toc();                                         // 计时结束，返回耗时
    void dur_tic();                                      // 累积计时开始
    void dur_toc();                                      // 累积计时记录
    float dur_reset();                                   // 重置并返回累积时间
    static void RaiseErrorNative(UObject*, const FString&, bool);  // 抛出错误
};
```

#### 主要函数详解:

##### StartTcpServer — 启动 TCP 服务
```cpp
void AHmpPythonIO::StartTcpServer(int32 InListenPort) {
    FIPv4Address Address;
    FIPv4Address::Parse(TEXT("0.0.0.0"), Address);  // 监听所有网卡
    FIPv4Endpoint Endpoint(Address, InListenPort);
    
    ListenSocket = FTcpSocketBuilder(*ListenSocketName)
        .AsBlocking()           // 阻塞模式
        .AsReusable()           // 允许地址复用
        .BoundToEndpoint(Endpoint);
    
    ListenSocket->SetReceiveBufferSize(ReceiveBufferSize, setBufferSizeRes);
    ListenSocket->SetSendBufferSize(SendBufferSize, setBufferSizeRes);
    ListenSocket->Listen(8);     // 最大等待队列 8
}
```

##### TcpServerSendJson — 发送数据核心流程
1. 使用 `FJsonxSerializer::Serialize()` 将 JSON 对象序列化为字符串
2. 调用 `XLZ4_compress_fast()` 压缩数据（加速因子=1）
3. 在压缩数据末尾追加 8 字节 EOF 标记: `\xaa\x55\xaa\x48\x4d\x50\xaa\x55`
4. 通过 `TcpAccpetedSocket->Send()` 发送完整数据包
5. 返回编码耗时和发送耗时供性能监控

```cpp
// EOF 标记格式
SendBuffer[buffsize_raw]     = 0xaa;
SendBuffer[buffsize_raw + 1] = 0x55;
SendBuffer[buffsize_raw + 2] = 0xaa;
SendBuffer[buffsize_raw + 3] = 'H';   // H
SendBuffer[buffsize_raw + 4] = 'M';   // M
SendBuffer[buffsize_raw + 5] = 'P';   // P
SendBuffer[buffsize_raw + 6] = 0xaa;
SendBuffer[buffsize_raw + 7] = 0x55;
```

##### TcpServerRecvBlocked — 接收数据核心流程
1. 检查连接状态，非已连接则返回空字符串
2. 循环阻塞等待数据（最长 24 小时超时）
3. 每次读取后检查是否收到完整的 EOF 标记
4. 收到完整包后移除 EOF 标记
5. 调用 `XLZ4_decompress_safe()` 解压数据
6. 转换为 `FString` 并返回

##### ConvertOutDataToJsonAndSendTcp — 输出数据处理
1. 将 Agent 数据数组和全局数据封装为 `FAgentDataOutputArr`
2. 调用 `FJsonxObjectConverter::UStructToJsonxObject()` 序列化为 JSON
3. **优化处理**: 遍历所有 Agent，对死亡的 Agent 只保留 5 个核心字段：
   - `valid`, `agentAlive`, `agentTeam`, `indexInTeam`, `uId`
4. 调用 `TcpServerSendJson()` 发送

##### ParsedTcpInData — 输入数据解析
```cpp
FParsedDataInput AHmpPythonIO::ParsedTcpInData(FString TcpLatestRecvString) {
    static const struct FParsedDataInput EmptyStruct;
    FParsedDataInput TcpParsedTcpInData = EmptyStruct;
    try {
        TSharedRef<TJsonxReader<TCHAR>> JsonReader = 
            TJsonxReaderFactory<TCHAR>::Create(TcpLatestRecvString);
        TSharedPtr<FJsonxObject> JsonObject = MakeShareable(new FJsonxObject);
        FJsonxSerializer::Deserialize(JsonReader, JsonObject);
        FJsonxObjectConverter::JsonxObjectToUStruct<FParsedDataInput>(
            JsonObject.ToSharedRef(), &TcpParsedTcpInData, 0, 0);
        TcpParsedTcpInData.valid = true;
        return TcpParsedTcpInData;
    } catch (...) {
        TcpParsedTcpInData.valid = false;
        return TcpParsedTcpInData;
    }
}
```

##### 资源管理 — BeginDestroy
```cpp
void AHmpPythonIO::BeginDestroy() {
    Super::BeginDestroy();
    if (TcpAccpetedSocket) { TcpAccpetedSocket->Close(); }
    if (ListenSocket) { ListenSocket->Close(); }
}
```

---

### 4. `HMPLevelScriptActor.h` / `HMPLevelScriptActor.cpp` — 关卡脚本扩展 ⭐⭐⭐
继承自 `ALevelScriptActor`，用于关卡级别的逻辑控制：

```cpp
UCLASS()
class UHMP_API AHMPLevelScriptActor : public ALevelScriptActor {
    GENERATED_BODY()
};
```

#### 定义的数据结构:

**FAgentSetting:**
```cpp
USTRUCT(BlueprintType)
struct FAgentSetting {
    GENERATED_USTRUCT_BODY()
    FString ClassName;
    int AgentTeam;
    int IndexInTeam;
    int UID;
    bool AcceptRLControl;    // 是否接受 RL 控制（新增）
    float MaxMoveSpeed;
    FVector InitLocation;
    FVector InitRotation;
    FVector AgentScale;
    FVector InitVelocity;
    float AgentHp;
    float WeaponCD;
    float MaxEpisodeStep;    // 最大回合步数（新增）
    bool IsTeamReward;
    FString Type;
    FString InitBuff;        // 初始 Buff（新增）
};
```

**FParsedTcpInData / FTcpOutAgentData / FTcpOutAgentDataArr:**
- 与 `DataStruct.h` 中的结构类似，但针对 TCP 通信场景做了适配
- 增加了 `AcceptRLControl`, `CurrentBuff`, `TimeCnt`, `Time`, `EpisodeDone` 等运行时字段

**注意**: `.cpp` 文件基本为空（只有一行 include），说明实际逻辑可能在蓝图子类中实现，此类主要提供**数据结构定义**供蓝图使用。

---

### 5. `AgentBaseCpp.h` / `AgentBaseCpp.cpp` — AI Agent 基类 ⭐⭐⭐
继承自 `ACharacter` + `IGenericTeamAgentInterface`，是项目中所有 AI 角色的基类：

```cpp
UCLASS()
class UHMP_API AAgentBaseCpp : public ACharacter, public IGenericTeamAgentInterface {
    GENERATED_BODY()
public:
    AAgentBaseCpp();
    
    UPROPERTY(BlueprintReadWrite)
    FGenericTeamId GenericTeamNo;  // 队伍 ID

protected:
    virtual void BeginPlay() override;

public:
    virtual void SetupPlayerInputComponent(class UInputComponent*) override;
    
    // IGenericTeamAgentInterface 实现
    virtual FGenericTeamId GetGenericTeamId() const override { 
        return GenericTeamNo; 
    }
};
```

**核心特性**:
- **队伍系统**: 实现 `GetGenericTeamId()` 接口，支持多队伍对抗/协作场景
- **GenericTeamNo 属性**: 存储队伍 ID，可被蓝图读写
- **标准 Character 功能**: 支持 Tick（启用）、输入绑定等

**构造函数:**
```cpp
AAgentBaseCpp::AAgentBaseCpp() {
    PrimaryActorTick.bCanEverTick = true;  // 启用每帧更新
}
```

这是多智能体强化学习环境中每个 Agent 的基础角色类。

---

### 6. `HMPAIController.h` / `HMPAIController.cpp` — AI 控制器 ⭐
继承自 `AAIController`：

```cpp
UCLASS()
class UHMP_API AHMPAIController : public AAIController {
    GENERATED_BODY()
};
```

目前是一个**空壳类**（`.cpp` 文件为空），预留给未来的 AI 行为逻辑扩展，例如：
- 行为树 (Behavior Tree) 控制
- EQS (Environment Query System) 感知
- 自定义 AI 决策逻辑

---

### 7. `HmpCrowdFollowingComponent.h` / `HmpCrowdFollowingComponent.cpp` — 人群跟随组件 ⭐⭐⭐
继承自 `UCrowdFollowingComponent`，重写了路径跟随逻辑以解决 UE 人群模拟中的问题：

```cpp
UCLASS(ClassGroup = AI, HideCategories = (Activation, Collision), 
       meta = (BlueprintSpawnableComponent), config = Game)
class UHMP_API UHmpCrowdFollowingComponent : public UCrowdFollowingComponent {
    GENERATED_BODY()
protected:
    void UpdatePathSegment() override;  // 重写路径段更新
};
```

**UpdatePathSegment() 核心改动:**
- **原始问题**: UE 原版 `UCrowdFollowingComponent` 中使用 `CrowdAgentMoveDirection` 做 `bMovedTooFar` 检测，当 Agent 被人群推挤时可能误判导致卡死
- **解决方案**: 注释掉基于移动方向的检测逻辑（第55行），直接使用距离判断到达
- **调试信息**: 开头输出 `"Hack is Done"` 屏幕消息（第9行）

**保留的检测逻辑:**
1. 路径有效性检查 (`Path->IsValid()`)
2. 目标碰撞检测 (`bCollidedWithGoal`)
3. 最终路径段到达判断 (`bFinalPathPart`)
4. 路径段切换 (`SwitchToNextPathPart()`)
5. MetaPath 导航 (`FMetaNavMeshPath`)
6. 阻塞检测 (`UpdateBlockDetection()` / `IsBlocked()`)

**用途**: 用于大规模 Agent 场景的人群避让和路径跟随。

---

### 8. `UHMPBlueprintFunctionLibrary.h` / `UHMPBlueprintFunctionLibrary.cpp` — 蓝图工具库 ⭐⭐⭐⭐
提供大量静态方法供蓝图调用：

```cpp
UCLASS()
class UHMP_API UUHMPBlueprintFunctionLibrary : public UBlueprintFunctionLibrary {
    GENERATED_BODY()
public:
    // ======== 调试/错误处理 ========
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static void PrintStringSpecial(FString string);
    
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static void AssertFalse(FString string);
    
    UFUNCTION(...)
    static void RaiseError(UObject*, const FString&, bool);
    
    UFUNCTION(...)
    static void RaiseFatalError(UObject*, const FString&);
    
    // ======== 向量/数学工具 ========
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static FVector VectorClearZ(FVector Vector);  // Z分量清零（2D投影）
    
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static bool IsAllZeroVector(FVector Vector);  // 判断零向量
    
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static bool IsZero(int x);
    
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static bool IsZeroFloat(float x);
    
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static FVector FlyingTracking(FVector self_pos, FVector dst_pos, 
                                  bool maintain_z, float dis_aim);
    
    // ======== 时间/帧率控制 ========
    UFUNCTION(BlueprintPure, Category = "SpecialFn")
    static float GetFrameRatePerGameSecond();  // 获取固定帧率
    
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static float GetSimDeltaTime(const UObject* WorldContextObject);
    // 返回: TimeDilation / FixedFrameRate
    
    // ======== AI 团队系统 ========
    UFUNCTION(BlueprintCallable, Category = "AI")
    static void SetAITeamForPerceptionFilter(AAIController*, const FGenericTeamId&);
    
    UFUNCTION(BlueprintCallable, Category = "AI")
    static FGenericTeamId GetAITeamForPerceptionFilter(AAIController*);
    
    UFUNCTION(BlueprintCallable, Category = "AI")
    static TArray<int> GetAffilationArray(const TArray<AAgentBaseCpp*>& agents);
    
    // ======== Actor 查询（带坐标排序）=====
    UFUNCTION(BlueprintCallable, Category = "Utilities")
    static void GetAllActorsOfClassWithOrder(const UObject*, TSubclassOf<AActor>, 
                                             TArray<AActor*>&);
    // 按 X > Y > Z 降序排序
    
    UFUNCTION(BlueprintCallable, Category = "Utilities")
    static void GetAllActorsWithTagWithOrder(const UObject*, FName, TArray<AActor*>&);
    
    UFUNCTION(BlueprintCallable, Category = "Utilities")
    static void GetAllActorsOfClassWithTagWithOrder(const UObject*, TSubclassOf<AActor>, 
                                                    FName, TArray<AActor*>&);
    
    // ======== 其他工具 ========
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static void SortActorListBy(TArray<AActor*> InActors, TArray<float> ScoreList, 
                                TArray<AActor*>& OutActors);  // 冒泡排序
    
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static void TarrayChangeClass(TArray<AActor*> InActors, TSubclassOf<AActor>, 
                                  TArray<AActor*>& OutActors);  // 类型转换
    
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static void MannualGc();  // 手动触发垃圾回收
    
    UFUNCTION(BlueprintCallable, Category = "SpecialFn")
    static bool IsEditor();   // 判断是否在编辑器中
};
```

#### FlyingTracking 函数详解:
计算飞行单位跟踪目标时的目标位置，保持指定距离且可选维持高度：
```cpp
FVector UUHMPBlueprintFunctionLibrary::FlyingTracking(
    FVector self_pos, FVector dst_pos, bool maintain_z, float dis_aim) 
{
    FVector delta_vec = self_pos - dst_pos;
    float z_delta = FMath::Abs(delta_vec.Z);
    
    // 根据目标距离和高度差计算水平偏移
    float horizontal_dis_aim = 0;
    if (dis_aim > z_delta) {
        horizontal_dis_aim = FMath::Sqrt(dis_aim * dis_aim - z_delta * z_delta);
    }
    
    // 清零Z轴并归一化方向向量
    delta_vec.Z = 0;
    delta_vec.Normalize();
    
    FVector dst_posx = dst_pos;
    if (maintain_z) {
        dst_posx.Z = self_pos.Z;  // 维持自身高度
    }
    dst_posx = dst_posx + delta_vec * horizontal_dis_aim;
    return dst_posx;
}
```

#### RaiseError / RaiseFatalError 跨平台实现:
```cpp
void UUHMPBlueprintFunctionLibrary::RaiseError(...) {
#if WITH_EDITOR
    // 编辑器模式：使用 MessageLog 显示错误弹窗
    TSharedRef<FTokenizedMessage> TokenizedMessage = ...;
    FMessageLog("BlueprintLog").AddMessage(TokenizedMessage).Notify();
#else
    // 运行时模式：使用 UE_LOG 输出
    UE_LOG(LogTemp, Error, TEXT("%s"), *MessageToLog);
#endif
}

void UUHMPBlueprintFunctionLibrary::RaiseFatalError(...) {
#if WITH_EDITOR
    // 编辑器模式：显示错误弹窗
#else
    // 运行时模式：调用 checkf 终止程序
    checkf(false, TEXT("%s"), *MessageToLog);
#endif
}
```

---

### 9. `IOCompress/lz4.h` / `IOCompress/lz4.c` — LZ4 压缩库 ⭐⭐

- **来源**: [LZ4 官方库](https://github.com/lz4/lz4) v1.9.4（Yann Collet 开发）
- **许可证**: BSD 2-Clause License
- **修改**: 函数名前缀改为 `XLZ4_`（避免与 UE 内置 LZ4 符号冲突）

#### 提供的 API:

| 函数 | 说明 |
|------|------|
| `XLZ4_compress_default(src, dst, srcSize, dstCapacity)` | 默认压缩 |
| `XLZ4_compress_fast(src, dst, srcSize, dstCapacity, acceleration)` | 快速压缩（acceleration越大越快但压缩率低）|
| `XLZ4_decompress_safe(src, dst, compressedSize, dstCapacity)` | 安全解压（带边界检查）|
| `XLZ4_compressBound(inputSize)` | 计算最大压缩输出大小 |
| `XLZ4_compress_fast_extState(state, ...)` | 使用外部状态压缩（复用内存）|
| 流式压缩/解压接口 | `XLZ4_createStream`, `XLZ4_compress_fast_continue` 等 |

#### 版本信息:
```cpp
#define XLZ4_VERSION_MAJOR 1
#define XLZ4_VERSION_MINOR 9
#define XLZ4_VERSION_RELEASE 4
```

#### 被 HmpPythonIO 调用的位置:
- 发送时: `XLZ4_compress_fast(sendbuf, SendBuffer, buffsize_raw, SendBufferSize, 1)` 
- 接收时: `XLZ4_decompress_safe(RecvBuffer, RecvDecompressBuffer, currenthead-8, ReceiveBufferSize)`

---

## 三、架构图总结

```
┌─────────────────────────────────────────────────────┐
│                  Python 训练端                       │
│         (RLlib/Stable-Baselines3/自定义)             │
└──────────────────┬──────────────────────────────────┘
                   │ TCP/IP (JSON + LZ4压缩)
                   │ 协议标记: 0xaa55aaHMP0xaa55
                   ▼
┌─────────────────────────────────────────────────────┐
│              HmpPythonIO (Actor)                     │
│  ┌─────────────┐ ┌─────────────┐ ┌──────────────┐   │
│  │ Tcp Server  ││ JSON Parser ││ LZ4 Compress  │   │
│  │ Send/Recv   ││ Struct Conv ││ Encode/Decode │   │
│  └─────────────┘ └─────────────┘ └──────────────┘   │
└──────────────────┬──────────────────────────────────┘
                   ▼
┌─────────────────────────────────────────────────────┐
│           HMPLevelScriptActor (Level)                │
│         关卡逻辑 / Agent 管理 / 环境控制              │
├─────────────────────────────────────────────────────┤
│    AAgentBaseCpp x N     HMPAIController x N         │
│    (Character基类)         (AI控制器)                │
│    ┌──────────┐          ┌──────────┐               │
│    │ Team ID  │          │ BT/EQS   │               │
│    │ 感知/动作 │          │ (预留)   │               │
│    └────┬─────┘          └──────────┘               │
│         │                                           │
│    ┌────▼──────────────────────────┐                │
│    │  HmpCrowdFollowingComponent   │                │
│    │  人群避让 / 路径跟随 (Hack版)  │                │
│    └───────────────────────────────┘                │
├─────────────────────────────────────────────────────┤
│         UHMPBlueprintFunctionLibrary                 │
│    调试工具 / 数学函数 / Actor查询 / 帧率控制         │
├─────────────────────────────────────────────────────┤
│              DataStruct.h                            │
│    FAgentProperty / FParsedDataInput                 │
│    FAgentDataOutput / FGlobalDataOutput              │
└─────────────────────────────────────────────────────┘
```

---

## 四、典型工作流程

### 4.1 环境初始化流程
```
Python                          Unreal Engine
  │                                  │
  ├── 1. TCP Connect ──────────────> │  TcpServerWaitClient()
  │                                  │
  ├── 2. 发送 Reset 命令 ──────────> │  TcpServerRecvBlocked()
  │   {                              │  ParsedTcpInData()
  │     "dataCmd": "reset",         │
  │     "numAgents": 16,            │  解析 FAgentProperty 数组
  │     "agentSettingArray": [...]  │  创建 AAgentBaseCpp 实例
  │   }                              │  初始化位置/血量/武器等
  │                                  │
  ├── 3. ◄── 发送初始状态 ──────── │  ConvertOutDataToJsonAndSendTcp()
  │   {                              │  序列化 + LZ4压缩 + 发送
  │     "dataArr": [...],           │
  │     "dataGlobal": {...}         │
  │   }                              │
```

### 4.2 训练循环 (Step)
```
Python                          Unreal Engine
  │                                  │
  ├── 1. 发送 Actions ────────────> │  TcpServerRecvBlocked()
  │   {                              │  ParsedTcpInData()
  │     "dataCmd": "step",          │
  │     "timeStep": N,              │  解析动作指令
  │     "actions": [0.5, -0.3, ...] │  应用到各 Agent
  │   }                              │  执行物理模拟
  │                                  │  计算奖励/Reward
  │                                  │  更新感知信息
  │                                  │
  ├── 2. ◄── 发送观测 ─────────── │  ConvertOutDataToJsonAndSendTcp()
  │   {                              │  收集 FAgentDataOutput[]
  │     "dataArr": [                 │  死亡 Agent 精简优化
  │       {                         │  收集 FGlobalDataOutput
  │         "agentAlive": true/false,│  序列化为 JSON
  │         "location": [...],       │  LZ4 压缩
  │         "reward": 1.5,          │  TCP 发送
  │         "perception": [...],
  │         ...
  │       },
  │       ...
  │     ],
  │     "dataGlobal": {
  │       "episodeDone": false,
  │       "teamReward": 10.0,
  │       ...
  │     }
  │   }                              │
```

### 4.3 回合重置 (Episode Done)
```
当 episodeDone == true 或 timeStep >= maxEpisodeStep:
  1. UE 发送最终状态（含 episodeDone=true, episodeEndReason, teamWin）
  2. Python 收到后可选择发送 reset 命令开始新回合
  3. 或者通过 exit_hmp(true) 结束整个程序
```

---

## 五、关键设计决策与技术要点

### 5.1 通信协议
- **传输层**: TCP（面向连接、可靠传输）
- **序列化**: JSON（可读性强、易于调试）
- **压缩**: LZ4 Fast（压缩速度快、降低网络延迟）
- **消息边界**: 8字节自定义标记 `0xaa55aaHMP0xaa55`
- **缓冲区**: 16MB（适应大规模场景数据量）

### 5.2 性能优化策略
1. **死亡 Agent 数据精简**: 只传 5 个必要字段（alive/team/index/uid），大幅减少无效数据
2. **LZ4 压缩**: 压缩率通常可达 30-60%，减少网络 IO
3. **固定帧率 + 时间膨胀**: 保证跨机器一致性
4. **手动 GC**: 可在适当时机主动回收内存

### 5.3 多智能体支持
- **队伍系统**: `IGenericTeamAgentInterface` 支持多队伍
- **感知过滤**: `SetAITeamForPerceptionFilter` 控制可见性
- **团队奖励**: `IsTeamReward` / `TeamReward` 支持协作/竞争场景
- **全局观测**: `VisibleMatFlatten` / `DisMatFlatten` / `DistanceMat`

### 5.4 人群模拟 Hack
`HmpCrowdFollowingComponent` 重写了 `UpdatePathSegment()` 解决以下问题:
- 原 UCrowdFollowingComponent 使用方向向量做"远离目标"检测
- 当 Agent 被其他 Agent 挤压时会误判为"走远了"
- 导致 Agent 卡住无法到达目标
- 解决方案: 移除该检测项，仅保留距离判断

---

## 六、文件索引速查表

| 文件名 | 行数(约) | 重要度 | 类型 | 核心职责 |
|--------|---------|--------|------|----------|
| `UHMP.h/cpp` | ~7 | ★☆ | 模块入口 | 注册 UHMP 主模块 |
| `UHMP.Build.cs` | ~26 | ★★ | 构建脚本 | 依赖模块声明 |
| `DataStruct.h` | ~315 | ★★★★ | 数据定义 | 所有通信数据结构 |
| `HmpPythonIO.h/cpp` | ~343 | ★★★★★ | 通信模块 | TCP 服务端全流程 |
| `HMPLevelScriptActor.h/cpp` | ~210+ | ★★★ | 关卡脚本 | 关卡级数据结构 |
| `AgentBaseCpp.h/cpp` | ~29 | ★★★ | 角色基类 | AI Agent 基础类 |
| `HMPAIController.h/cpp` | ~6 | ★☆ | AI控制器 | 预留空壳 |
| `HmpCrowdFollowingComponent.h/cpp` | ~111 | ★★★ | 导航组件 | 人群跟随(Hack) |
| `UHMPBlueprintFunctionLibrary.h/cpp` | ~323 | ★★★★ | 工具库 | 蓝图静态函数集 |
| `IOCompress/lz4.h/c` | ~2700+ | ★★ | 第三方库 | LZ4 压缩(v1.9.4) |

---

## 七、扩展建议

1. **HMPAIController**: 可集成行为树或自定义决策逻辑
2. **异步通信**: 当前为阻塞式，可考虑非阻塞 Socket + 回调机制
3. **协议升级**: 可考虑 Protocol Buffers 替代 JSON 以获得更好的性能
4. **安全增强**: TCP 连接可添加简单的认证/校验机制
5. **日志完善**: 可添加详细的训练过程日志记录功能
