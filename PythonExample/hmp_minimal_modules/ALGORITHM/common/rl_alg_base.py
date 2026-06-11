"""
强化学习算法基类 (RL Algorithm Base)

定义了强化学习算法的核心抽象接口和数据流转协议。

继承关系:
    AlgorithmBase (最底层)
        └── RLAlgorithmBase (本文件)
            └── PPO_MA (具体算法实现，在 ppo_ma/ 目录下)

职责:
1. 定义 RL 算法的标准接口（interact_with_env, save_model, process_framedata 等）
2. 管理 Rollout 数据收集的完整生命周期
3. 实现数据完整性保护机制（hash 校验防篡改）
4. 协调环境交互与轨迹管理的协作流程

关键概念解释:
- traj_frag (trajectory fragment): 单步的环境交互数据片段
- unfi_frag (unfinished fragment): 尚未完成的轨迹片段（等待 reward 回填）
- hook: 回调机制，用于异步数据流的协调
"""

import time
from UTIL.tensor_ops import __hash__, repeat_at  # __hash__ 用于数据校验, repeat_at 用于维度扩展
from UTIL.colorful import *                       # 彩色终端输出工具
from .alg_base import AlgorithmBase               # 导入更底层的算法基类


class RLAlgorithmBase(AlgorithmBase):
    """
    强化学习算法基类 (Reinforcement Learning Algorithm Base Class)

    在 AlgorithmBase 的基础上增加了:
    - Rollout 数据收集与管理框架
    - 数据完整性保护（hash 校验）
    - 异步 hook 机制支持
    - 模型保存回调

    Args:
        n_agent (int): 智能体数量
        n_thread (int): 并行环境线程/实例数量
        space (dict): 动作空间和观测空间配置 {'act_space': ..., 'obs_space': ...}
        mcv (object, optional): 监控可视化对象，用于记录训练指标
        team (object, optional): 队伍配置信息
    """

    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        super().__init__(n_agent, n_thread, space, mcv, team)

        # ====== 数据完整性保护相关 ======
        # 存储尚未完成的轨迹片段（等待 reward 回填）
        self._unfi_frag_ = None

        # patience: 数据完整性检查的有效步数
        # 超过此步数后将停止检查以节省开销（默认 1000 步）
        self.patience = 1000

    def interact_with_env(self, team_intel):
        """
        与环境交互的核心接口（抽象方法）

        由子类实现具体的决策逻辑，例如:
        - 从环境获取观测
        - 通过神经网络推理生成动作
        - 返回动作给环境执行

        Args:
            team_intel: 队伍情报/状态信息

        Raises:
            NotImplementedError: 子类必须实现此方法
        """
        raise NotImplementedError

    def save_model(self, update_cnt, info=None):
        """
        保存模型检查点的接口（抽象方法）

        Args:
            update_cnt (int): 当前更新轮次编号
            info (str, optional): 额外的保存信息（如测试结果描述）

        Raises:
            NotImplementedError: 子类必须实现此方法
        """
        raise NotImplementedError

    def process_framedata(self, traj_framedata):
        """
        处理单帧 Rollout 数据 - Rollout Processor 主入口

        当环境的 reward 和下一时刻观测就绪时调用此函数。
        负责将原始环境数据转换为轨迹管理器可用的格式并送入存储。

        处理流程:
        1. 移除非数组类型的数据（info, Latest-Obs）
        2. 处理团队统一奖励（RewardAsUnity 场景）
        3. 重命名关键字段以符合轨迹管理器的命名规范
        4. 屏蔽已暂停的环境线程
        5. 将数据喂入轨迹管理器

        关于下划线命名约定:
        - 键名以下划线开头和结尾的（如 '_DONE_', '_SKIP_'）需要对齐 (n_thread, ...) 维度
        - 这些特殊键用于标记环境状态，详见 mask_paused_env() 函数

        Args:
            traj_framedata (dict): 单帧数据字典，包含:
                - obs/reward/done: 标准环境反馈数据
                - action/actionLogProb/value: 算法产生的数据
                - info/Latest-Obs/Terminal-Obs-Echo: 辅助数据
        """
        # Step 1: 弹出不需要存入轨迹的非数组数据
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in traj_framedata:
                traj_framedata.pop(k)

        # Step 2: 处理团队奖励模式
        # 当场景配置 RewardAsUnity=True 时，reward 是团队级别的单一值
        # 需要将同一 reward 复制给每个智能体
        if self.ScenarioConfig.RewardAsUnity:
            traj_framedata['reward'] = repeat_at(
                traj_framedata['reward'],
                insert_dim=-1,      # 在倒数第二维插入
                n_times=self.n_agent  # 复制 n_agent 次
            )

        # Step 3: 重命名字段为轨迹管理器约定的名称
        # done → _DONE_: episode 结束标志
        traj_framedata['_DONE_'] = traj_framedata.pop('done')

        # Terminal-Obs-Echo → _TOBS_: 终端观测（episode 结束时的最终状态）
        # 用于 Bootstrap value estimation
        traj_framedata['_TOBS_'] = traj_framedata.pop(
            'Terminal-Obs-Echo'
        ) if 'Terminal-Obs-Echo' in traj_framedata else None

        # Step 4: 屏蔽已暂停/冻结的环境线程
        # 某些环境可能因 episode 结束而暂时暂停
        traj_framedata = self.mask_paused_env(traj_framedata)

        # Step 5: 将处理好的数据送入轨迹管理器存储
        self.batch_traj_manager.feed_traj(traj_framedata)

    def check_reward_type(self, AlgorithmConfig):
        """
        检查奖励类型配置的一致性

        验证场景配置 (ScenarioConfig.RewardAsUnity) 与算法配置
        (AlgorithmConfig.TakeRewardAsUnity) 是否一致。

        当不一致时会发出警告并暂停 3 秒让开发者确认。

        Args:
            AlgorithmConfig: 算法配置对象
        """
        if self.ScenarioConfig.RewardAsUnity != AlgorithmConfig.TakeRewardAsUnity:
            # 场景提供团队奖励，但算法期望个体奖励的情况
            assert self.ScenarioConfig.RewardAsUnity
            assert not AlgorithmConfig.TakeRewardAsUnity
            print亮紫(
                'Warning, the scenario (MISSION) provide `RewardAsUnity`, '
                'but AlgorithmConfig does not `TakeRewardAsUnity` !'
            )
            print亮紫(
                'If you continue, team reward will be duplicated to serve as individual rewards, '
                'wait 3s to proceed...'
            )
            time.sleep(3)

    def mask_paused_env(self, frag):
        """
        屏蔽已暂停/冻结的环境线程数据

        当某些环境的 episode 已结束但其他环境仍在运行时，
        需要从数据中移除已暂停环境对应的条目，以保证后续处理的 batch 维度一致性。

        判断依据: frag['_SKIP_'] 字段，True 表示该环境线程已暂停

        Args:
            frag (dict): 帧数据字典

        Returns:
            dict: 处理后的帧数据（已移除暂停环境的数据条目）
               如果没有暂停的环境则原样返回
        """
        running = ~frag['_SKIP_']  # 取反: True 表示正在运行的环境

        # 所有环境都在运行，无需处理
        if running.all():
            return frag

        # 只保留正在运行的环境的数据
        for key in frag:
            # 条件:
            # 1. 不是特殊的下划线键（这些键本身就需要对齐 n_thread 维度）
            # 2. 有 __len__ 方法（是可索引的序列类型）
            # 3. 长度等于 n_thread（确实是按环境线程组织的数组）
            if not key.startswith('_') and hasattr(frag[key], '__len__') and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]  # 布尔索引筛选
        return frag

    '''
        事件通知回调

        当 HMP 任务运行器完成一轮测试循环时触发此方法。
        通常在此处保存模型检查点。
    '''
    def on_notify(self, message, **kargs):
        """
        接收来自任务运行器的事件通知

        Args:
            message (str): 事件消息内容
            **kargs: 附加的关键字参数（如测试结果等）
        """
        self.save_model(
            update_cnt=self.traj_manager.update_cnt,  # 使用当前更新次数作为检查点标识
            info=str(kargs)                            # 保存附加信息
        )


    '''
        提交未完成的轨迹片段（开启 Hook 回调机制）

        调用时机: 在动作执行之前调用，此时还没有收到 reward 和 next_obs
        因此这是一个"未完成"的片段，需要等待后续回填

        工作原理:
        1. 保存当前时刻的数据（obs, action, value, log_prob 等）
        2. 返回一个 hook 函数引用
        3. 当 reward 到达时，hook 会被调用完成数据合并
    '''
    def commit_traj_frag(self, unfi_frag, req_hook=True):
        """
        提交未完成的轨迹片段

        启动一次数据收集的"事务"，保存当前步骤的部分数据，
        并返回一个 hook 函数用于后续接收剩余数据（reward, next_obs）。

        数据流示意:
        ```
        t时刻: commit_traj_frag({obs, action, value}) → 保存 → 返回 hook
        t+1时刻: hook arrives ({reward, done, next_obs}) → 合并 → process_framedata()
        ```

        Args:
            unfi_frag (dict): 未完成的轨迹片段，包含当前时刻已知的数据
            req_hook (bool): 是否请求 hook 回调。若为 False 则返回 None（同步模式）

        Returns:
            function or None: hook 回调函数，用于接收后续数据；或 None（当 req_hook=False）
        """
        assert self._unfi_frag_ is None  # 确保上一次的事务已经完成
        self._unfi_frag_ = unfi_frag    # 暂存未完成的片段

        # 数据完整性检查: 记录当前数据的 hash 值，防止在等待期间被意外修改
        self._check_data_hash()

        if req_hook:
            # 返回 hook 函数，等待后续数据到达时被调用
            return self.traj_waiting_hook
        else:
            return None


    def traj_waiting_hook(self, new_frag):
        """
        轨迹等待钩子 - 当 reward 和 next_obs 到达时被调用

        此函数由 multi_team.py::deal_with_hook() 在合适的时候触发。
        负责:
        1. 数据篡改检测（对比 hash 值）
        2. 合并新旧数据片段
        3. 调用 process_framedata() 进行完整的数据处理
        4. 清理临时数据引用

        Args:
            new_frag (dict): 新到达的数据片段（包含 reward, done, next_obs 等）
        """
        # 首先检查数据是否被篡改（在等待 hook 期间不应有修改）
        self._check_data_curruption()

        # 获取之前暂存的未完成片段
        fi_frag = self._unfi_frag_

        # 合并新数据到已有片段中
        fi_frag.update(new_frag)

        # 调用上层函数处理完整的帧数据
        self.process_framedata(traj_framedata=fi_frag)

        # 清理引用，释放内存
        self._unfi_frag_ = None

    def _no_hook(self, new_frag):
        """空 hook（占位符），用于 req_hook=False 时不做任何事"""
        return



    # ============================================================
    #  数据完整性保护机制
    # ============================================================

    def _check_data_hash(self):
        """
        记录数据快照的 hash 值（写入保护检查的前半部分）

        对 unfi_frag 中的每一项计算 hash 值并存入 hash_db。
        后续 _check_data_curruption() 会重新计算并比对，检测是否有非法修改。

        注意: 此检查仅在 patience > 0 时执行（初始阶段用于调试）
        """
        if self.patience > 0:
            self.patience -= 1
            self.hash_db = {}

            # 遍历片段中的所有键，记录 hash 值
            for key in self._unfi_frag_:
                item = self._unfi_frag_[key]
                if isinstance(item, dict):
                    # 嵌套字典: 递归记录每个子键的 hash
                    self.hash_db[key] = {}
                    for subkey in item:
                        subitem = item[subkey]
                        self.hash_db[key][subkey] = __hash__(subitem)
                else:
                    # 普通值: 直接记录 hash
                    self.hash_db[key] = __hash__(item)

    def _check_data_curruption(self):
        """
        验证数据未被篡改（写入保护检查的后半部分）

        重新计算当前数据的 hash 值并与之前记录的值比对。
        如果不一致，说明数据在 hook 等待期间被意外修改，抛出断言错误。

        这是调试阶段的防御性编程手段，用于捕获潜在的并发 Bug。
        """
        if self.patience > 0:
            self.patience -= 1
            assert self._unfi_frag_ is not None
            assert self.hash_db is not None

            # 逐一比对 hash 值
            for key in self._unfi_frag_:
                item = self._unfi_frag_[key]
                if isinstance(item, dict):
                    for subkey in item:
                        subitem = item[subkey]
                        assert self.hash_db[key][subkey] == __hash__(subitem), ('数据被篡改!')
                else:
                    assert self.hash_db[key] == __hash__(item), ('数据被篡改!')
