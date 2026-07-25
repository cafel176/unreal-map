"""
异构网络主体模块（HeteNet）
===============================
HeteNet 是异构联盟算法的核心策略网络，管理多个策略网络的 placeholders。

核心架构：
    1. 一组策略网络 placeholders（_nets_flat_placeholder_）
       - 索引0：前沿网络（Frontier Net），实时训练更新
       - 索引1+：静态网络（Static Nets），从历史 checkpoint 加载
    2. 一个中央评论家网络（_critic_central），评估全局状态价值
    3. 异构特征（hete_feature）编码，用于在观测中表达当前使用的策略

工作流程：
    1. exe() 根据 hete_pick 确定每个智能体使用哪个 placeholder
    2. distribute_compute() 将所有智能体按使用的 placeholder 分组计算
    3. 前沿网络输出动作（参与训练），静态网络输出动作（仅推理）
    4. 中央评论家网络输出全局价值估计

Checkpoint 管理：
    - register_ckp(): 当出现新的突破性胜率时，保存当前前沿网络为 checkpoint
    - trim_ckp(): 如果 checkpoint 数量超出上限，移除最接近的两个之一
    - checkpoint 被加载到静态网络中，用于后续的异构策略评估
"""
import torch, math, copy, pickle
import numpy as np
import torch.nn as nn
from config import GlobalConfig as cfg
from torch.distributions.categorical import Categorical
from UTIL.colorful import print亮绿
from UTIL.tensor_ops import (
    Args2tensor_Return2numpy, Args2tensor, __hashn__, cat_last_dim,
    __hash__, one_hot_with_nan, repeat_at, scatter_righthand,
    gather_righthand, _2cpu2numpy, my_view
)
from .foundation import AlgorithmConfig
from ALGORITHM.common.net_manifest import weights_init
from .net import Net, NetCentralCritic


def popgetter(*items):
    '''从字典中弹出指定键并返回对应的值'''
    def g(obj):
        return tuple(obj.pop(item) if item in obj else None for item in items)
    return g


class no_context():
    '''空上下文管理器，用于无梯度条件下的推理'''
    def __enter__(self):
        return None
    def __exit__(self, exc_type, exc_value, traceback):
        return False


def _count_list_type(x):
    '''统计列表中的元素类型种数'''
    type_cnt = {}
    for xx in x:
        if xx not in type_cnt:
            type_cnt[xx] = 0
        type_cnt[xx] += 1
    return len(type_cnt)


def _create_tensor_ph_or_fill_(ref, pt, offset, *args):
    '''在目标位置创建或填充张量（用于 distribute_compute 的结果聚合）'''
    n_threads, n_agents, mask = args
    if pt[offset] is None:
        pt[offset] = torch.zeros(
            size=(n_threads * n_agents, *ref.shape[2:]),
            device=ref.device, dtype=ref.dtype
        )
    pt[offset][mask] = ref.squeeze(0)


def _tensor_expand_thread_dim_v2_(ref, pt, offset, *args):
    '''将扁平化的张量恢复为 (n_threads, n_agents, ...) 形状'''
    n_threads, n_agents = args
    v = pt[offset]
    pt[offset] = v.view(n_threads, n_agents, *v.shape[1:])


def dfs_create_and_fn(ref, pt, offset, fn, *args):
    '''
    深度优先遍历数据结构，在叶节点上执行指定函数

    用于递归创建或填充与 ref 结构相同的嵌套数据结构。

    Args:
        ref: 参考结构（tuple/list/dict/Tensor/'vph'）
        pt: 可变列表，用于存储结果
        offset: 列表偏移量
        fn: 在叶节点执行的函数
        args: 传递给 fn 的额外参数
    '''
    if ref is None:
        ref = pt[offset]
    if ref == 'vph':
        pt[offset] = 'vph'
        return
    elif isinstance(ref, (tuple, list)):
        if pt[offset] is None:
            pt[offset] = [None for _ in ref]
        for i, item in enumerate(ref):
            dfs_create_and_fn(item, pt[offset], i, fn, *args)
    elif isinstance(ref, dict):
        if pt[offset] is None:
            pt[offset] = {key: None for key in ref}
        for key in ref:
            dfs_create_and_fn(ref[key], pt[offset], key, fn, *args)
    elif isinstance(ref, torch.Tensor):
        fn(ref, pt, offset, *args)
    else:
        assert False


def _deal_single_in(x, mask_flatten):
    '''将批量输入中指定掩码位置的元素提取出来'''
    if isinstance(x, torch.Tensor):
        return x.view(-1, *x.shape[2:])[mask_flatten].unsqueeze(0)
    else:
        return x


def distribute_compute(fn_arr, mask_arr, **kwargs):
    '''
    分布式计算：将智能体按使用的网络分组，每组独立计算

    Args:
        fn_arr: 前向网络列表
        mask_arr: 每个网络的掩码（哪些智能体使用此网络）
        kwargs: 模型输入参数（如 obs, avail_act 等）

    Returns:
        tuple: 聚合后的网络输出，形状与单个网络输出一致但包含所有智能体
    '''
    g_out = [None]
    n_threads = mask_arr[0].shape[0]
    n_agents = mask_arr[0].shape[1]
    ret_tuple_gather = []

    # 逐网络计算
    for fn, mask in zip(fn_arr, mask_arr):
        assert mask.dim() == 2
        mask_flatten = mask.flatten()
        agent_ids = torch.where(mask)[1]
        agent_ids = agent_ids.unsqueeze(0)
        _kwargs = {key: _deal_single_in(kwargs[key], mask_flatten)
                   for key in kwargs}

        with torch.no_grad() if fn.static else no_context():
            ret_tuple = fn._act(agent_ids=agent_ids, **_kwargs)
            ret_tuple_gather.append(ret_tuple)

    # 聚合所有网络的结果
    for ret_tuple, fn, mask in zip(ret_tuple_gather, fn_arr, mask_arr):
        mask_flatten = mask.flatten()
        dfs_create_and_fn(ret_tuple, g_out, 0, _create_tensor_ph_or_fill_,
                          n_threads, n_agents, mask_flatten)

    dfs_create_and_fn(None, g_out, 0, _tensor_expand_thread_dim_v2_,
                      n_threads, n_agents)
    return tuple(g_out[0])


class HeteNet(nn.Module):
    '''
    异构网络主体

    管理一组策略网络 placeholders 和一个中央评论家网络。

    Attributes:
        _nets_flat_placeholder_: 所有策略网络的扁平列表
        _critic_central: 中央评论家网络
        nets: 按 group 组织的网络列表
        frontend_nets: 前沿网络（索引0）
        static_nets: 静态网络列表（索引1+）
        ckpg_info: checkpoint 信息列表
        ph_to_feature: 每个 placeholder 的特征向量
    '''
    def __init__(self, rawob_dim, n_action, hete_type, **kwargs):
        super().__init__()
        self.rawob_dim = rawob_dim
        self.n_action = n_action
        self.hete_type = hete_type
        self.n_hete_types = _count_list_type(self.hete_type)
        self.hete_n_net_placeholder = AlgorithmConfig.hete_n_net_placeholder
        self.use_normalization = AlgorithmConfig.use_normalization

        self.n_tp = self.n_hete_types
        self.n_gp = self.hete_n_net_placeholder
        self.n_agent_each_tp = [
            sum(self.hete_type == i) for i in range(self.n_hete_types)
        ]
        self.n_agents = len(self.hete_type)

        # 占位符索引与 (类型, 组) 的转换
        self.tpgp_2_ph = lambda type_, group: group * self.n_tp + type_
        self.ph_2_tpgp = lambda ph: (ph % self.n_hete_types, ph // self.n_hete_types)
        self.ph_2_gp = lambda ph: ph // self.n_hete_types

        # 初始化策略网络 placeholders
        self._nets_flat_placeholder_ = torch.nn.ModuleList(modules=[
            Net(rawob_dim, n_action, **kwargs)
            for _ in range(self.n_gp)
        ])
        # 初始化中央评论家
        self._critic_central = NetCentralCritic(rawob_dim, n_action, **kwargs)

        # 组织网络组
        self.nets = [[self._nets_flat_placeholder_[gp]]
                     for gp in range(self.n_gp)]
        self.frontend_nets = self.nets[0]      # 前沿网络组
        self.static_nets = self.nets[1:]       # 静态网络组

        self.hete_feature_dim = 1

        # 为每个网络设置标志
        for gp, n_arr in enumerate(self.nets):
            for _, n in enumerate(n_arr):
                n.gp = gp
                if gp != 0:
                    # 静态网络：锁定，暂未加载参数
                    n.feature = np.zeros(self.hete_feature_dim)
                    n.ready_to_go = False
                    self.lock_net(gp)
                else:
                    # 前沿网络：解锁，准备训练
                    n.feature = np.ones(self.hete_feature_dim)
                    n.ready_to_go = True
                    self.unlock_net(gp)

        self.ckpg_info = []                     # checkpoint 信息
        self.ckpg_input_cnt = 0                 # checkpoint 计数器
        self.ph_to_feature = torch.tensor(
            np.array([n.feature for n in self._nets_flat_placeholder_]),
            dtype=torch.float, device=cfg.device
        )

    def lock_net(self, i):
        '''锁定网络：设置为 eval 模式，不参与训练'''
        n = self._nets_flat_placeholder_[i]
        n.static = True
        n.eval()

    def unlock_net(self, i):
        '''解锁网络：设置为 train 模式'''
        n = self._nets_flat_placeholder_[i]
        n.static = False
        n.train()

    def register_ckp(self, win_rate, cpk_path, mean_reward):
        '''
        注册新的 checkpoint

        当出现新的突破性胜率时，保存当前前沿网络的参数，
        并更新所有静态网络。

        Args:
            win_rate: 胜率
            cpk_path: checkpoint 文件路径
            mean_reward: 平均奖励
        '''
        self.ckpg_input_cnt += 1
        prev_win_rate = [self.ckpg_info[i]['win_rate']
                         for i in range(len(self.ckpg_info))]
        # 只有胜率超过历史最高才保存
        if len(prev_win_rate) > 0 and win_rate <= max(prev_win_rate):
            return
        if AlgorithmConfig.hete_exclude_zero_wr and win_rate == 0:
            return

        self.ckpg_info.append({
            'win_rate': win_rate,
            'mean_reward': mean_reward,
            'ckpg_cnt': self.ckpg_input_cnt,
            'cpk_path': cpk_path,
            'model': copy.deepcopy(self.frontend_nets[0].state_dict()),
            'feature': [win_rate],
        })

        # 按胜率排序
        self.ckpg_info.sort(key=lambda x: x['win_rate'])
        self.trim_ckp()

        print('ckp register change!')
        print([self.ckpg_info[i]['win_rate'] for i in range(len(self.ckpg_info))])
        print([self.ckpg_info[i]['ckpg_cnt'] for i in range(len(self.ckpg_info))])

        # 重新加载静态网络参数
        for i, static_nets in enumerate(self.static_nets):
            if i >= len(self.ckpg_info):
                continue
            for _, net in enumerate(static_nets):
                net.load_state_dict(self.ckpg_info[i]['model'], strict=True)
                assert net.static
                net.ready_to_go = True
                net.feature = self.ckpg_info[i]['feature']

        self.ph_to_feature = torch.tensor(
            np.array([n.feature for n in self._nets_flat_placeholder_]),
            dtype=torch.float, device=cfg.device
        )
        print('parameters reloaded')

    def random_select(self, testing, *args, **kwargs):
        '''随机选择一个网络组（用于训练时的异构策略选择）'''
        assert not testing
        if np.random.rand() < AlgorithmConfig.hete_same_prob:
            return 0  # 使用前沿网络
        n_option = len(self.ckpg_info)
        if n_option > 0:
            if n_option > AlgorithmConfig.hete_lasted_n:
                rand_sel = np.random.randint(
                    low=n_option + 1 - AlgorithmConfig.hete_lasted_n,
                    high=n_option + 1
                )
            else:
                rand_sel = np.random.randint(low=1, high=n_option + 1)
            return rand_sel
        else:
            return 0

    if AlgorithmConfig.policy_matrix_testing:
        def random_select_matrix_test(self, testing, *args, **kwargs):
            '''矩阵测试模式下的随机选择'''
            if testing:
                n_option = len(self.ckpg_info)
                LAST = AlgorithmConfig.test_which_cpk
                return (n_option + 1) - LAST
            else:
                hete_frontier_prob = AlgorithmConfig.hete_same_prob
            if np.random.rand() < hete_frontier_prob:
                return 0
            n_option = len(self.ckpg_info)
            if n_option > 0:
                if AlgorithmConfig.hete_lasted_n == 0:
                    return 0
                if n_option > AlgorithmConfig.hete_lasted_n:
                    rand_sel = np.random.randint(
                        low=n_option + 1 - AlgorithmConfig.hete_lasted_n,
                        high=n_option + 1
                    )
                else:
                    rand_sel = np.random.randint(low=1, high=n_option + 1)
                return rand_sel
            else:
                return 0

    def on_update(self, update_cnt):
        '''训练更新后的回调'''
        pass

    def redirect_to_frontend(self, i):
        return i % self.n_tp

    def acquire_net(self, i):
        tp, gp = self.ph_2_tpgp(i)
        return self._nets_flat_placeholder_[gp]

    def exe(self, hete_pick=None, **kargs):
        '''
        执行异构网络推理

        1. 构建异构特征（obs_hfeature），编码每个智能体当前使用的策略信息
        2. 确定需要运行的网络列表
        3. 调用 distribute_compute 在所有需要的网络上并行计算
        4. 调用中央评论家网络计算全局价值

        Args:
            hete_pick: 每个智能体使用的 placeholder 索引
            **kargs: 包含 obs, avail_act, gp_sel_summary, thread_index, hete_type 等

        Returns:
            tuple: 策略网络和评论家网络的计算结果
        '''
        n_thread = hete_pick.shape[0]
        n_agents = hete_pick.shape[1]

        gp_sel_summary, thread_indices, hete_type = popgetter(
            'gp_sel_summary', 'thread_index', 'hete_type'
        )(kargs)

        ph_sel = gp_sel_summary
        ph_feature = self.ph_to_feature[ph_sel]
        ph_feature_cp_raw = repeat_at(ph_feature, 1, n_agents)

        agent2tp_onehot = torch.nn.functional.one_hot(
            hete_type.long(), num_classes=self.n_tp
        ).unsqueeze(-1)

        type_gp_mat = repeat_at(gp_sel_summary, -1, self.n_tp)
        same_gp = (type_gp_mat == type_gp_mat.transpose(-1, -2)).long()
        agent_self_type_mask2 = gather_righthand(
            same_gp, index=hete_type, check=False
        ).unsqueeze(-1)

        assert ph_feature_cp_raw.dim() == 4

        # 构建 Actor 和 Critic 的异构特征
        ph_feature_cp2 = (ph_feature_cp_raw * (1 - agent_self_type_mask2)
                          + agent_self_type_mask2)
        ph_feature_cp_obs_ = torch.cat((ph_feature_cp2, agent2tp_onehot), 2)
        ph_feature_cp_critic_ = torch.cat((ph_feature_cp_raw, agent2tp_onehot), 2)
        ph_feature_cp_obs = my_view(ph_feature_cp_obs_, [0, 0, -1])
        ph_feature_cp_critic = my_view(ph_feature_cp_critic_, [0, 0, -1])

        kargs['obs_hfeature'] = ph_feature_cp_obs

        # 确定需要运行的网络
        invo_gps = [i for i in range(self.n_gp) if (i in gp_sel_summary)]
        running_nets = [self.nets[gp][0] for gp in invo_gps]

        if 'test_mode' in kargs and kargs['test_mode']:
            for net in running_nets:
                if not AlgorithmConfig.policy_matrix_testing:
                    assert not net.static

        # Actor 网络分布式计算
        actor_result = distribute_compute(
            fn_arr=running_nets,
            mask_arr=[(self.ph_2_gp(hete_pick) == gp) for gp in invo_gps],
            **kargs
        )

        # Critic 网络计算
        kargs.pop('obs_hfeature')
        kargs['obs_hfeature_critic'] = ph_feature_cp_critic
        critic_result = self._critic_central.estimate_state(**kargs)

        # 用 Critic 输出替换 Actor 中的 'vph' 占位符
        actor_result = list(actor_result)
        for i, item in enumerate(actor_result):
            if item == 'vph':
                actor_result[i] = critic_result

        return tuple(actor_result)

    @Args2tensor_Return2numpy
    def act(self, **kargs):
        '''运行时动作采样（numpy 接口）'''
        return self.exe(**kargs)

    @Args2tensor
    def evaluate_actions(self, **kargs):
        '''评估模式（Tensor 接口，保留梯度）'''
        return self.exe(**kargs, eval_mode=True)

    def trim_ckp(self):
        '''裁剪 checkpoint 数量，确保不超过 max_static_gp 的上限'''
        RemoveNew = True
        max_static_gp = self.n_gp - 1
        if len(self.ckpg_info) <= max_static_gp:
            return
        else:
            assert len(self.ckpg_info) == max_static_gp + 1
            winrate_list = np.array([
                self.ckpg_info[i]['win_rate'] for i in range(len(self.ckpg_info))
            ])
            winrate_list = np.abs(winrate_list[1:] - winrate_list[:-1])
            index = np.argmin(winrate_list)
            old_index = index
            new_index = index + 1
            if self.ckpg_info[new_index]['ckpg_cnt'] < self.ckpg_info[old_index]['ckpg_cnt']:
                new_index, old_index = old_index, new_index
            if RemoveNew:
                self.ckpg_info.pop(new_index)
            else:
                self.ckpg_info.pop(old_index)
            assert len(self.ckpg_info) == max_static_gp
