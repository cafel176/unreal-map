"""
异构网络分配模块（Hete Assignment）
===============================
为每个智能体选择在前沿策略网络（Frontier Net）和静态策略网络（Static Nets）之间进行选择。

核心概念：
    - 前沿网络（Frontier Net）：索引为0，代表最新的策略，一直在训练更新
    - 静态网络（Static Nets）：索引为1+，代表过去保存的 checkpoint，不参与训练
    - 每个训练线程随机选择使用前沿网络或某个静态网络

选择策略：
    1. 对于每种智能体类型，独立决定使用哪个网络组（group）
    2. 同一类型的所有智能体使用相同的网络组（有利于形成类型特化的策略）
    3. 以 hete_same_prob 的概率选择前沿网络，否则从历史 checkpoint 中随机选择
"""
import copy
import numpy as np
from UTIL.tensor_ops import my_view, __hash__, repeat_at, gather_righthand
from .foundation import AlgorithmConfig


def random_group(random_select_fn, n_thread, hete_type, n_hete_types,
                 n_group, selected_tps, testing):
    '''
    为每种智能体类型随机分配网络组

    对于每个线程和每种类型的智能体，如果该类型被选中使用前沿网络，
    则分配组0；否则从历史 checkpoint 中随机分配一个组。

    Args:
        random_select_fn: 随机选择函数
        n_thread: 线程数
        hete_type: 智能体类型数组
        n_hete_types: 异构类型总数
        n_group: 网络组总数
        selected_tps: 被选中使用前沿网络的类型（每个线程）
        testing: 是否为测试模式

    Returns:
        tuple: (group_sel_arr, gp_sel_summary)
            - group_sel_arr: 每个智能体的组分配，形状 (n_thread, n_agent)
            - gp_sel_summary: 每种类型的组选择摘要，形状 (n_thread, n_hete_types)
    '''
    n_agent = hete_type.shape[-1]
    group_sel_arr = np.zeros(shape=(n_thread, n_agent), dtype=int)
    gp_sel_summary = []
    for i in range(n_thread):
        # 对每种类型独立分配组
        group_assignment = np.array([
            random_select_fn(testing)
            if tp not in selected_tps[i] else 0
            for tp in range(n_hete_types)
        ])
        assert (group_assignment[selected_tps[i]] == 0).all()
        gp_sel_summary.append(copy.deepcopy(group_assignment))
        # 将类型级别的分配映射到智能体级别
        for ht, group in enumerate(group_assignment):
            mask = (hete_type == ht)
            group_sel_arr[i, mask] = group
    return group_sel_arr, np.stack(gp_sel_summary).astype(np.int64)


def select_nets_for_shellenv(n_types, policy, hete_type_list,
                             n_thread, n_gp, testing):
    '''
    为环境封装器选择每个智能体使用的网络

    决定哪些智能体类型使用前沿网络，哪些使用历史 checkpoint 网络。

    Args:
        n_types: 智能体类型数
        policy: HeteNet 策略网络
        hete_type_list: 智能体类型列表
        n_thread: 线程数
        n_gp: 网络组数
        testing: 是否为测试模式

    Returns:
        tuple: (selected_nets, gp_sel_summary)
            - selected_nets: 每个智能体选用的网络索引
            - gp_sel_summary: 组选择摘要
    '''
    # 选择哪些类型使用前沿网络
    if (not testing) or (AlgorithmConfig.policy_matrix_testing):
        n_alive_frontend = AlgorithmConfig.hete_n_alive_frontend
        tmp = np.arange(n_types)
        if not AlgorithmConfig.type_sel_override:
            selected_types = np.stack([
                np.random.choice(a=tmp, size=n_alive_frontend, replace=False, p=None)
                for _ in range(n_thread)
            ])
        else:
            selected_types = np.stack([
                AlgorithmConfig.type_sel_override_list
                for _ in range(n_thread)
            ])
    else:
        # 测试模式（非矩阵测试）：所有类型使用前沿网络
        selected_types = np.stack([np.arange(n_types) for _ in range(n_thread)])

    # 生成随机组选择
    if not AlgorithmConfig.policy_matrix_testing:
        random_select_fn = policy.random_select
    else:
        random_select_fn = policy.random_select_matrix_test

    group_sel_arr, gp_sel_summary = random_group(
        random_select_fn=random_select_fn, n_thread=n_thread,
        hete_type=hete_type_list, n_hete_types=n_types,
        n_group=n_gp, selected_tps=selected_types, testing=testing
    )

    # 将 (类型, 组) 映射为网络占位符索引
    get_placeholder = lambda type_, group: group * n_types + type_
    hete_type_arr = repeat_at(hete_type_list, 0, n_thread)
    selected_nets = get_placeholder(type=hete_type_arr, group=group_sel_arr)

    return selected_nets, gp_sel_summary
