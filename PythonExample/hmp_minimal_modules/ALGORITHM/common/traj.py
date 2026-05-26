# cython: language_level=3
"""
轨迹基础类 (Trajectory Base Class)

定义了单条轨迹的核心数据结构和基本操作。

这是轨迹系统的最底层组件，负责:
1. 动态字段注册: 首次出现的新字段自动创建存储数组
2. 时间步管理: 通过 time_pointer 追踪当前写入位置
3. 内存预分配: 按照 traj_limit 预分配空间避免频繁扩容
4. 类型追踪: 记录每个字段的数据类型和形状以确保一致性
5. 尾部截断: episode 结束时移除未使用的预分配空间

继承关系:
    TRAJ_BASE (本文件) → trajectory (traj_gae.py) [添加 GAE、死亡掩码等高级功能]

使用方式:
    ```python
    traj = TRAJ_BASE(traj_limit=1000, env_id=0)

    # 每个时间步循环调用:
    for step in range(actual_length):
        traj.remember('obs', observation_array)
        traj.remember('action', action_array)
        traj.remember('reward', reward_float)
        traj.time_shift()  # 推进到下一个时间步

    # episode 结束时:
    traj.cut_tail()  # 截断尾部
    # 现在 traj.obs, traj.action, traj.reward 都是精确长度的数组了
    ```
"""

import numpy as np
from UTIL.colorful import *           # 彩色终端输出
from UTIL.tensor_ops import __hash__  # 数据哈希工具（用于完整性校验）


class TRAJ_BASE():
    """
    轨迹基础类 (Trajectory Base)

    实现了一个通用的、字段可动态扩展的时间序列容器。

    设计特点:
    - 类级别共享类型信息 (key_data_type/key_data_shape): 所有轨迹实例共享类型定义
    - 懒初始化: 字段存储数组在首次 remember() 时才创建
    - NaN 填充: 浮点型字段默认填充 NaN，整型字段填充 0
    - 只读锁定: cut_tail() 后设为只读，防止意外修改

    Class Attributes:
        key_data_type (dict): 记录各字段的数据类型 {field_name: dtype}
        key_data_shape (dict): 记录各字段的数据形状 {field_name: shape}
        max_mem_length (int): 记录历史最大轨迹长度（用于内存监控）

    Instance Attributes:
        traj_limit (int): 预分配的最大长度
        env_id (int): 所属环境 ID
        readonly_lock (bool): 只读锁标志
        key_dict (list): 已注册字段名的有序列表
        time_pointer (int): 当前时间指针（下一个写入位置）
        need_reward_bootstrap (bool): 是否需要 bootstrap value
        deprecated_flag (bool): 废弃标志（轨迹无效时应设为 True）
    """
    # ====== 类级别属性（所有实例共享）======
    key_data_type = {}   # 字段名 → 数据类型的映射
    key_data_shape = {}  # 字段名 → 数据形状的映射
    max_mem_length = -1  # 历史最大内存使用量（跨所有实例跟踪）

    def __init__(self, traj_limit, env_id):
        """
        初始化轨迹

        Args:
            traj_limit (int): 轨迹的最大时间步长度（预分配空间的大小）
            env_id (int): 此轨迹所属的环境 ID
        """
        self.traj_limit = traj_limit      # 最大容量（预分配数组的第一维大小）
        self.env_id = env_id              # 所属环境编号
        self.readonly_lock = False        # 只读锁（cut_tail 后设为 True）
        self.key_dict = []               # 已注册字段名的有序列表
        self.time_pointer = 0            # 当前时间指针（下一个 write 位置）
        self.need_reward_bootstrap = False  # 是否需要 bootstrap value
        self.deprecated_flag = False     # 废弃标志（无效轨迹标记）


    def remember(self, key, content):
        """
        记录一个时间步的数据

        将 content 写入当前 time_pointer 位置的字段 key 中。
        支持自动创建新字段和处理 None 值。

        行为矩阵:
        ┌─────────────────┬────────────┬──────────────────────────────┐
        │                  │ 内容非None │ 内容为None                  │
        ├─────────────────┼────────────┼──────────────────────────────┤
        │ 字段不存在       │ 创建并写入 │ 创建空数组（从历史推断类型）  │
        │ 字段已存在       │ 直接写入   │ 忽略（保持原值不变）          │
        └─────────────────┴────────────┴──────────────────────────────┘

        Args:
            key (str): 字段名称（如 'obs', 'action', 'reward'）
            content: 要记录的内容（numpy 数组、浮点数或 None）

        Raises:
            AssertionError: 如果轨迹已被锁定为只读
        """
        assert not self.readonly_lock, "轨迹已锁定，不可写入"

        if not (key in self.key_dict) and (content is not None):
            # 情况 1: 新字段 + 有内容 → 创建存储并写入
            self.init_track(key=key, first_content=content)
            getattr(self, key)[self.time_pointer] = content

        elif not (key in self.key_dict) and (content is None):
            # 情况 2: 新字段 + None → 创建空存储（根据历史类型信息推断）
            self.init_track_none(key=key)

        elif (key in self.key_dict) and (content is not None):
            # 情况 3: 已有字段 + 有内容 → 直接写入当前位置
            getattr(self, key)[self.time_pointer] = content

        else:
            # 情况 4: 已有字段 + None → 忽略（保持原有值不变）
            pass


    def copy_track(self, origin_key, new_key):
        """
        复制/重命名字段

        创建 origin_key 字段的完整副本，并以 new_key 名称存储。
        支持嵌套字典字段（以 '>' 分隔的复合键名）。

        用途:
        - 数据备份（在修改前保留原始副本）
        - 字段重命名（适应不同下游模块的命名约定）

        Args:
            origin_key (str): 源字段名
            new_key (str): 目标字段名

        Example:
            >>> traj.copy_track('value', 'old_value')  # 备份 value 到 old_value
            >>> # 或复制嵌套字段
            >>> traj.copy_track('info', 'backup_info')  # 会复制 info>a, info>b 等
        """
        if hasattr(self, origin_key):
            # 普通字段: 直接复制
            origin_handle = getattr(self, origin_key)
            setattr(self, new_key, origin_handle.copy())  # 深拷贝数据
            new_handle = getattr(self, new_key)
            self.key_dict.append(new_key)
        else:
            # 嵌套字段: 查找所有匹配的子字段（如 origin_key='info' → 'info>health', 'info>pos'）
            real_key_list = [
                real_key for real_key in self.__dict__
                if (origin_key + '>') in real_key
            ]
            assert len(real_key_list) > 0, ('该字段不存在（尚未）:', origin_key)
            # 递归复制每个子字段
            for real_key in real_key_list:
                mainkey, subkey = real_key.split('>')
                self.copy_track(real_key, (new_key + '>' + subkey))


    def check_type_shape(self, key, first_content=None):
        """
        检查/记录字段的数据类型和形状

        维护全局的类型一致性约束: 同一字段的所有轨迹必须具有相同的数据类型和形状。

        Args:
            key (str): 字段名
            first_content (numpy.ndarray, optional): 如果提供，则基于它设置类型和形状

        Returns:
            tuple: (dtype, shape) 该字段的数据类型和形状元组

        Raises:
            AssertionError: 如果类型不一致（当 first_content 为 None 但 key 未注册时）
        """
        if first_content is not None:
            # 有内容: 设置或校验类型
            content_type = first_content.dtype
            content_shape = first_content.shape
            if key in TRAJ_BASE.key_data_type:
                # 已存在: 校验一致性
                assert TRAJ_BASE.key_data_type[key] == content_type, (
                    f"字段 '{key}' 的数据类型不一致!"
                )
            else:
                # 首次出现: 记录类型和形状
                TRAJ_BASE.key_data_type[key] = content_type
                TRAJ_BASE.key_data_shape[key] = content_shape
            return content_type, content_shape
        else:
            # 无内容: 返回已有记录
            assert key in TRAJ_BASE.key_data_type, f"字段 '{key}' 未注册类型信息"
            return TRAJ_BASE.key_data_type[key], TRAJ_BASE.key_data_shape[key]


    def init_track(self, key, first_content):
        """
        初始化一个新的字段轨道（首次有内容时调用）

        根据 first_content 的类型和形状预分配一个固定大小的数组:
        - 形状: (traj_limit, *content_shape)
        - 浮点类型: 填充 NaN（表示"尚未写入"）
        - 整型/其他: 填充 0

        Args:
            key (str): 字段名
            first_content: 首次写入的内容（用于推断类型和形状）

        Raises:
            AssertionError: 如果内容不是 ndarray 或 float
        """
        content = first_content

        # 先检查并记录类型信息
        self.check_type_shape(key, first_content)

        # 仅支持 numpy 数组和浮点数作为字段内容
        assert isinstance(content, np.ndarray) or isinstance(content, float), (
            key, type(content)
        )

        # 预分配存储空间: (最大长度, *内容形状)
        tensor_size = ((self.traj_limit,) + tuple(content.shape))

        # 创建零数组并根据数据类型填充默认值
        set_item = np.zeros(shape=tensor_size, dtype=content.dtype)
        set_item[:] = np.nan if np.issubdtype(content.dtype, np.floating) else 0

        # 将数组绑定为对象的属性
        setattr(self, key, set_item)

        # 注册字段名
        self.key_dict.append(key)


    def init_track_none(self, key):
        """
        初始化一个空内容的字段轨道（字段首次出现但值为 None 时调用）

        从历史类型记录中推断该字段的 dtype 和 shape，然后创建空的预分配数组。
        这种情况发生在: 某些时间步该字段暂时没有数据，但我们仍需要为其预留空间。

        Args:
            key (str): 字段名
        """
        # 从全局注册表中获取类型信息
        content_dtype, content_shape = self.check_type_shape(key)

        # 预分配空间
        tensor_size = ((self.traj_limit,) + tuple(content_shape))
        set_item = np.zeros(shape=tensor_size, dtype=content_dtype)

        # 浮点型填充 NaN，整型填充 0
        set_item[:] = np.nan if np.issubdtype(content_dtype, np.floating) else 0

        setattr(self, key, set_item)
        self.key_dict.append(key)


    def time_shift(self):
        """
        推进时间指针

        在每次 remember() 循环结束前调用，将 time_pointer 加 1，
        使得下一次 remember() 写入到下一个时间步的位置。

        Raises:
            AssertionError: 如果已经达到 traj_limit 上限
        """
        assert self.time_pointer < self.traj_limit, (
            f"轨迹长度超限! time_pointer={self.time_pointer}, limit={self.traj_limit}"
        )
        self.time_pointer += 1


    def cut_tail(self):
        """
        截断轨迹尾部

        当 episode 结束但实际长度小于预分配的 traj_limit 时，
        调用此方法移除未使用的尾部空间。

        操作:
        1. 设为只读锁定（防止后续误写）
        2. 记录最大内存使用量（用于监控）
        3. 将所有字段截断到实际的 time_pointer 长度

        截断后:
        - 各字段形状从 (traj_limit, ...) 变为 (actual_length, ...)
        - 内存占用减少
        - 轨迹变为只读
        """
        # 辅助函数: 快速获取属性值
        TJ = lambda key: getattr(self, key)

        # 锁定为只读
        self.readonly_lock = True

        # 实际使用的帧数
        n_frame = self.time_pointer

        # 内存监控: 记录历史峰值
        if n_frame > TRAJ_BASE.max_mem_length:
            TRAJ_BASE.max_mem_length = n_frame
            print('max_mem_length：%d, traj_limit:%d' % (TRAJ_BASE.max_mem_length, self.traj_limit))

        # 截断所有字段到实际长度
        for key in self.key_dict:
            setattr(self, key, TJ(key)[:n_frame])
