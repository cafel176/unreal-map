"""
动作查找表与智能体属性映射模块
===============================
本模块提供三个部分的功能：

Part 1 — 强化学习动作空间定义
    定义了离散动作索引到动作字符串的查找表（digit2act_dictionary），
    包括空闲、移动、攻击等行为，以及 8 方向巡逻移动。

Part 2 — 动作编解码
    将高层语义动作（主命令+子命令+参数）编码为固定长度的数字向量，
    或将数字向量解码为动作字符串。

Part 3 — 智能体默认属性
    定义智能体的默认初始化参数（位置、速度、血量、武器等），
    以及 JSON 字段名到本地属性名的映射表。

动作编码格式：
    np.array([main_cmd, sub_cmd, x, y, z, UID, T, T_index])
    其中 main_cmd 和 sub_cmd 为离散编码，其余参数为连续值。
"""
import numpy as np


# # # # # # # # # # # # # # # # # # # # # # #
# # # # # Part 1, interface for RL # # # # # 
# # # # # # # # # # # # # # # # # # # # # # #

# 动作字典条目列表，索引即动作 ID
dictionary_items = [
    'ActionSet2::N/A;N/A',                              # 0  — 无操作
    'ActionSet2::Idle;DynamicGuard',                    # 1  — 动态警戒守卫
    'ActionSet2::Idle;StaticAlert',                     # 2  — 静态警戒
    'ActionSet2::Idle;AggressivePersue',                # 3  — 主动追击
    'ActionSet2::SpecificMoving;Dir+X',                 # 4  — 向+X方向移动
    'ActionSet2::SpecificMoving;Dir+Y',                 # 5  — 向+Y方向移动
    'ActionSet2::SpecificMoving;Dir-X',                 # 6  — 向-X方向移动
    'ActionSet2::SpecificMoving;Dir-Y',                 # 7  — 向-Y方向移动
    'ActionSet2::SpecificAttacking;T1-0',               # 8  — 攻击队伍1-0号
    'ActionSet2::SpecificAttacking;T1-1',               # 9  — 攻击队伍1-1号
    'ActionSet2::SpecificAttacking;T1-2',               # 10 — 攻击队伍1-2号
    'ActionSet2::SpecificAttacking;T1-3',               # 11 — 攻击队伍1-3号
    'ActionSet2::SpecificAttacking;T1-4',               # 12 — 攻击队伍1-4号
    'ActionSet2::SpecificAttacking;T0-0',               # 13 — 攻击队伍0-0号
    'ActionSet2::SpecificAttacking;T0-1',               # 14 — 攻击队伍0-1号
    'ActionSet2::SpecificAttacking;T0-2',               # 15 — 攻击队伍0-2号
    'ActionSet2::SpecificAttacking;T0-3',               # 16 — 攻击队伍0-3号
    'ActionSet2::SpecificAttacking;T0-4',               # 17 — 攻击队伍0-4号
    'ActionSet2::PatrolMoving;Dir+X',                   # 18 — 向+X巡逻
    'ActionSet2::PatrolMoving;Dir+Y',                   # 19 — 向+Y巡逻
    'ActionSet2::PatrolMoving;Dir-X',                   # 20 — 向-X巡逻
    'ActionSet2::PatrolMoving;Dir-Y',                   # 21 — 向-Y巡逻
    'ActionSet2::Idle;AsFarAsPossible',                  # 22 — 尽可能远离敌人
    'ActionSet2::Idle;StayWhenTargetInRange',            # 23 — 目标进入范围后保持不动
    'ActionSet2::Idle;StayWhenTargetInHalfRange',        # 24 — 目标进入半范围后保持不动
]

dictionary_n_actions = len(dictionary_items)

# 数字 ID → 动作字符串 查找表
digit2act_dictionary = {
    i: dictionary_items[i] for i, item in enumerate(dictionary_items)
}

# 动作字符串 → 数字 ID 查找表
act2digit_dictionary = {
    dictionary_items[i]: i for i, item in enumerate(dictionary_items)
}


# # # # # # # # # # # # # # # # # # # # # # #
# # # # # Part 2, translate actions # # # # # 
# # # # # # # # # # # # # # # # # # # # # # #

# JSON 字段名到本地 Agent 属性的映射表
# 左侧为游戏引擎返回的 JSON 键名，右侧为 Agent 对象的属性名
agent_json2local_attrs = [
    # json key               ----->    agent key
    ('agentAlive',              'alive'),          # 是否存活
    ('agentTeam',               'team'),           # 所属队伍
    ('indexInTeam',             'index'),          # 在队伍中的索引
    ('uId',                     'uid_remote'),     # 远程 UID
    ('maxMoveSpeed',            'max_speed'),      # 最大移动速度
    ('agentLocationArr',        'location'),       # 3D 位置
    ('agentRotationArr',        'rotation'),       # 旋转角度
    ('agentScaleArr',           'scale3'),         # 缩放因子
    ('agentVelocityArr',        'velocity'),       # 速度向量
    ('agentHp',                 'hp'),             # 血量
    ('weaponCD',                'weapon_cd'),      # 武器冷却时间
    ('type',                    'type'),           # 智能体类型
]


def encode_action_as_digits(main_cmd, sub_cmd, x=None, y=None, z=None,
                            UID=None, T=None, T_index=None):
    '''
    将高层动作参数编码为固定长度数字向量

    将语义化的动作（主命令、子命令、参数）编码为一个 8 维数字向量，
    适用于神经网络输入。

    编码格式: [main_cmd_code, sub_cmd_code, x, y, z, UID, T, T_index]

    Args:
        main_cmd (str): 主命令，如 "Idle", "SpecificMoving", "PatrolMoving", "SpecificAttacking", "N/A"
        sub_cmd (str): 子命令，如 "DynamicGuard", "Dir+X", "N/A" 等
        x (float, optional): X 坐标（用于移动指令）
        y (float, optional): Y 坐标
        z (float, optional): Z 坐标
        UID (int, optional): 目标 UID（用于攻击指令）
        T (int, optional): 目标队伍编号（用于攻击指令）
        T_index (int, optional): 目标在队伍中的索引（用于攻击指令）

    Returns:
        np.ndarray: 形状为 (8,) 的 float64 数组，缺失参数以 np.inf 填充
    '''
    main_cmd_encoder = {
        "Idle": 0,
        "SpecificMoving": 1,
        "PatrolMoving": 2,
        "SpecificAttacking": 3,
        "N/A": 4,
    }
    sub_cmd_encoder = {
        "DynamicGuard": 0,
        "StaticAlert": 1,
        "AggressivePersue": 2,
        "SpecificAttacking": 3,
        "AsFarAsPossible": 4,
        "StayWhenTargetInRange": 5,
        "StayWhenTargetInHalfRange": 6,
        "N/A": 7,
        'Dir+X': 8,
        'Dir+X+Y': 9,
        'Dir+Y': 10,
        'Dir-X+Y': 11,
        'Dir-X': 12,
        'Dir-X-Y': 13,
        'Dir-Y': 14,
        'Dir+X-Y': 15,
    }

    def _to_scalar(v):
        '''确保值为标量，处理 numpy 数组/list 等情况'''
        if v is None:
            return np.inf
        try:
            return float(v)
        except (TypeError, ValueError):
            return np.inf

    return np.array([
        main_cmd_encoder[main_cmd],
        sub_cmd_encoder[sub_cmd],
        _to_scalar(x),
        _to_scalar(y),
        _to_scalar(z),
        _to_scalar(UID),
        _to_scalar(T),
        _to_scalar(T_index)
    ], dtype=np.float64)


def decode_action_as_string(digits):
    '''
    将数字向量解码为动作字符串

    将编码后的 8 维数字向量还原为可执行的动作字符串，
    格式如 'ActionSet2::SpecificAttacking;T1-3'。

    Args:
        digits (np.ndarray): 形状为 (8,) 的数字向量

    Returns:
        str: 解码后的动作字符串

    Raises:
        AssertionError: 如果指令无法解析
    '''
    main_cmd_decoder = {
        0: "Idle",
        1: "SpecificMoving",
        2: "PatrolMoving",
        3: "SpecificAttacking",
        4: "N/A",
    }
    sub_cmd_decoder = {
        0: "DynamicGuard",
        1: "StaticAlert",
        2: "AggressivePersue",
        3: "SpecificAttacking",
        4: "AsFarAsPossible",
        5: "StayWhenTargetInRange",
        6: "StayWhenTargetInHalfRange",
        7: "N/A",
        8: 'Dir+X',
        9: 'Dir+X+Y',
        10: 'Dir+Y',
        11: 'Dir-X+Y',
        12: 'Dir-X',
        13: 'Dir-X-Y',
        14: 'Dir-Y',
        15: 'Dir+X-Y',
    }
    main_cmd = main_cmd_decoder[digits[0]]
    sub_cmd = sub_cmd_decoder[digits[1]]
    x = digits[2] if np.isfinite(digits[2]) else None
    y = digits[3] if np.isfinite(digits[3]) else None
    z = digits[4] if np.isfinite(digits[4]) else None
    UID = digits[5] if np.isfinite(digits[5]) else None
    T = digits[6] if np.isfinite(digits[6]) else None
    T_index = digits[7] if np.isfinite(digits[7]) else None

    if main_cmd == "Idle":
        res = 'ActionSet2::Idle;%s' % sub_cmd
        assert res in dictionary_items, '指令错误无法解析'
    elif main_cmd == "SpecificMoving":
        if sub_cmd == 'N/A':
            res = 'ActionSet2::SpecificMoving;X=%f Y=%f Z=%f' % (
                x if x is not None else 0.0,
                y if y is not None else 0.0,
                z if z is not None else 0.0
            )
        else:
            res = 'ActionSet2::SpecificMoving;%s' % sub_cmd
    elif main_cmd == "PatrolMoving":
        if sub_cmd == 'N/A':
            res = 'ActionSet2::PatrolMoving;X=%f Y=%f Z=%f' % (
                x if x is not None else 0.0,
                y if y is not None else 0.0,
                z if z is not None else 0.0
            )
        else:
            res = 'ActionSet2::PatrolMoving;%s' % sub_cmd
    elif main_cmd == "SpecificAttacking":
        assert sub_cmd == 'N/A', '指令错误无法解析'
        if UID is not None:
            res = 'ActionSet2::SpecificAttacking;UID-%d' % UID
        else:
            res = 'ActionSet2::SpecificAttacking;T%d-%d' % (T, T_index)
    elif main_cmd == "N/A":
        res = 'ActionSet2::N/A;N/A'
    else:
        print('指令错误无法解析')
        assert False
    return res


# # # # # # # # # # # # # # # # # # # # # # #
# # # # # Part 3, agent init defaults # # # #
# # # # # # # # # # # # # # # # # # # # # # #

# 智能体默认属性配置，用于在游戏引擎中创建初始智能体
AgentPropertyDefaults = {
    'ClassName': 'RLA_CAR',         # UE 中使用的类名
    'DebugAgent': False,
    'AgentTeam': 0,                 # 所属队伍编号
    'IndexInTeam': 0,               # 在队伍中的索引
    'UID': 0,                       # 唯一标识符
    'MaxMoveSpeed': 600,            # 最大移动速度
    'InitLocation': {'x': 0, 'y': 0, 'z': 0},          # 初始位置
    'InitRotation': {'x': 0, 'y': 0, 'z': 0},          # 初始旋转
    'AgentScale': {'x': 1, 'y': 1, 'z': 1},            # 缩放尺寸
    'InitVelocity': {'x': 0, 'y': 0, 'z': 0},          # 初始速度
    'AgentHp': 100,                 # 初始血量
    "WeaponCD": 1,                  # 武器冷却时间（秒）
    "IsTeamReward": True,           # 是否使用团队奖励
    "Type": "",                     # 智能体子类型
    "DodgeProb": 0.8,               # 闪避概率
    "ExplodeDmg": 25,               # 爆炸伤害值
    "FireRange": 1000.0,            # 开火范围
    "GuardRange": 1400.0,           # 警戒范围
    "PerceptionRange": 1500.0,      # 感知范围
    'Color': '(R=0,G=1,B=0,A=1)',  # 颜色（RGBA）
    'RSVD1': '',                    # 保留字段1
    'RSVD2': '',                    # 保留字段2
}


# # # # # # # # # # # # # # # # # # # # # # #
# # # # # Part 4, framerate selection # # # #
# # # # # # # # # # # # # # # # # # # # # # #

def binary_friendly(x):
    '''
    检查一个数能否被 float16 精确表示

    用于确定帧率选择。由于 float16 精度有限，
    某些数值在转换为 float16 时会有精度损失。

    Args:
        x: 待检查的数值

    Returns:
        bool: 能否被 float16 精确表示
    '''
    y_f16 = np.array(x, dtype=np.float16)
    y_f64 = np.array(x, dtype=np.float64)
    t = y_f64 - y_f16
    assert t.dtype == np.float64
    return (t == 0)


# 以下为历史遗留的单数字编码方案，已弃用
# 之前使用 1000~12800 范围内的一个数字编码移动指令的坐标和命令类型
# 采用基变换编码：offset + x_logit*1 + y_logit*40 + z_logit*1600 + cmd_logit*6400
