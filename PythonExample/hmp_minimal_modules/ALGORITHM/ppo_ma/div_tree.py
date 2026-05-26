"""
    DivTree — 分裂树（Division Tree）网络模块
    
    ══════════════════════════════════════════════════════════════════════
    核心概念：什么是分裂树？
    ══════════════════════════════════════════════════════════════════════
    
    DivTree 实现了一种"渐进式参数共享"策略，用于多智能体强化学习。
    
    传统方案（两个极端）:
    
      方案A — 完全共享 (level 0):
        所有 N 个智能体共用同一个策略网络
        → 参数少，训练快，但无法学习个体差异
        
        Agent_0 ──┐
        Agent_1 ──┤
        Agent_2 ──┼──▶ [Net_0] ──▶ 动作
        ...       ┃
        Agent_N-1┘
      
      方案B — 完全独立 (max_level):
        每个智能体有自己的独立网络
        → 能学习个体差异，参数量大，训练慢
        
        Agent_0 ──▶ [Net_0] ──▶ 动作_0
        Agent_1 ──▶ [Net_1] ──▶ 动作_1
        Agent_2 ──▶ [Net_2] ──▶ 动作_2
        ...
        
    DivTree — 折中方案（多级分裂）:
        从完全共享开始，逐步"分裂"为多个网络组。
        每一级分裂将某些智能体从当前组中分离到新组。
        
        Level 0:  [所有智能体] ──────▶ Net_0          （完全共享）
        Level 1:  [Agent 0~4] ────────▶ Net_0          （分两组）
                  [Agent 5~9] ────────▶ Net_1
        Level 2:  [Agent 0,1] ─────────▶ Net_0          （分四组）
                  [Agent 2,3,4] ───────▶ Net_1
                  [Agent 5,6] ─────────▶ Net_2
                  [Agent 7,8,9] ───────▶ Net_3
        ...
    
    ══════════════════════════════════════════════════════════════════════
    分裂树的生成算法
    ══════════════════════════════════════════════════════════════════════
    
    使用二分法递归分裂:
    
    初始:   [0, 1, 2, 3, 4, 5, 6, 7]     (全部在组0)
    
    Level1: [0, 1, 2, 3] [4, 5, 6, 7]     (前半=组0, 后半=组1)
    
    Level2: [0, 1] [2, 3] [4, 5] [6, 7]   (每组再对半分)
    
    最终得到一个 (max_level+1) × n_agents 的查找表 div_tree[level, agent_i]
    表示 agent_i 在 level 级时使用哪个网络。
    
    ══════════════════════════════════════════════════════════════════════
    训练中的动态层级切换
    ══════════════════════════════════════════════════════════════════════
    
    训练初期用低 level（高共享），后期切换到高 level（低共享）。
    切换时自动进行参数迁移：
        被分裂出的新网络复制父网络的权重（热启动）
    
    这实现了课程学习(Curriculum Learning)的效果：
        先学会通用策略 → 再分化学习特化策略
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    class DivTree         ← 主类，nn.Module 子类，可放入计算图
        - __init__()        构建分裂表 + N 个独立网络
        - forward()         前向传播（按 current_level 选择网络）
        - change_div_tree_level()  层级切换 + 参数迁移
        - set_to_init_level()      重置到初始层级
    
    辅助函数:
        _2div()             单级分裂操作
        get_division_tree() 生成分裂表的完整算法
"""

import torch
import torch.nn as nn
import numpy as np
from ALGORITHM.common.mlp import LinearFinal
from UTIL.tensor_ops import add_onehot_id_at_last_dim, add_onehot_id_at_last_dim_fixlen, repeat_at, _2tensor, gather_righthand, scatter_righthand


class DivTree(nn.Module): 
    """
    分裂树网络模块 — 通过 MLP 合并版本的实现
    
    每个"叶子网络"(net) 是一个独立的 MLP：
        input: h_dim + n_agent (特征 + agent one-hot)
        → Linear(h_dim+h_dim, h_dim) + ReLU
        → LinearFinal(h_dim, n_action)
        → output: n_action 维动作 logits
    """

    def __init__(self, input_dim, h_dim, n_action):
        """
        参数:
            input_dim  → 原始输入维度（未在本实现中直接使用，实际用 h_dim+n_agent）
            h_dim     → 隐藏层维度
            n_action  → 动作空间大小
        """
        super().__init__()

        # --- 分裂表构建 ---
        from .foundation import AlgorithmConfig
        self.n_agent = AlgorithmConfig.n_agent                    # 智能体数量
        self.div_tree = get_division_tree(self.n_agent)           # (max_level+1, n_agent) 查找表
        self.n_level = len(self.div_tree)                         # 总层数 = floor(log2(n_agent)) + 1
        self.max_level = len(self.div_tree) - 1                   # 最大层级索引
        self.current_level = 0                                    # 当前活跃层级（从0开始）
        self.init_level = AlgorithmConfig.div_tree_init_level     # 初始层级配置
        if self.init_level < 0:
            self.init_level = self.max_level                     # 负数表示使用最大层级
        self.current_level_floating = 0.0                        # 浮动层级（用于平滑过渡）

        # --- 网络定义 ---
        # 注意: 这里创建的是 n_agent 个网络（而非 n_level 个！）
        # 因为在最细粒度(max_level)下，每个 agent 可能需要自己的网络
        # 在粗粒度(level 0)时，所有 agent 都只用 nets[0]
        get_net = lambda: nn.Sequential(
            nn.Linear(h_dim+self.n_agent, h_dim),   # 输入=特征+agent one-hot
            nn.ReLU(inplace=True),
            LinearFinal(h_dim, n_action)              # 输出=动作 logits
        )
        self.nets = torch.nn.ModuleList(modules=[
            get_net() for i in range(self.n_agent)  
        ])

    def set_to_init_level(self, auto_transfer=True):
        """
        将分裂树重置/设置到初始层级。
        
        如果当前层级 != 初始层级，则逐级切换并执行参数迁移。
        
        参数:
            auto_transfer → 是否在切换时自动复制参数（默认 True）
        """
        if self.init_level!=self.current_level:
            for i in range(self.current_level, self.init_level):
                self.change_div_tree_level(i+1, auto_transfer)

    def change_div_tree_level(self, level, auto_transfer=True):
        """
        切换分裂树的当前层级。
        
        这是 DivTree 最关键的方法——实现层级间的平滑过渡：
        
        1. 更新 current_level
        2. 扫描所有 agent，找出哪些 agent 的所属网络发生了变化
        3. 对发生变化的 agent 对: (旧网络 → 新网络)，执行参数复制
        
        参数迁移的意义：
            假设 Level 1 时 Agent 0~4 都用 Net_0
            切换到 Level 2 后 Agent 0,1 继续用 Net_0，但 Agent 2~4 改用 Net_1
            此时把 Net_0 的参数复制给 Net_1，
            这样 Agent 2~4 的行为不会突变，而是从"共享策略"开始逐渐特化
        
        参数:
            level          → 目标层级
            auto_transfer  → 是否自动执行参数迁移
        """
        print('performing div tree level change (%d -> %d/%d) \n'%(self.current_level, level, self.max_level))
        self.current_level = level
        self.current_level_floating = level
        assert len(self.div_tree) > self.current_level, ('Reach max level already!')
        if not auto_transfer: return
        
        # ---- 收集需要迁移的 (源网络, 目标网络) 对 ----
        transfer_list = []
        for i in range(self.n_agent):
            previous_net_index = self.div_tree[self.current_level-1, i]  # 切换前用的网路
            post_net_index = self.div_tree[self.current_level, i]         # 切换后用的网络
            if post_net_index!=previous_net_index:
                transfer = (previous_net_index, post_net_index)
                if transfer not in transfer_list:   # 去重（多agent可能同一对）
                    transfer_list.append(transfer)
        
        # ---- 执行参数迁移 ----
        for transfer in transfer_list:
            from_which_net = transfer[0]   # 源网络索引
            to_which_net = transfer[1]     # 目标网络索引
            # ★ 核心：将源网络的完整状态字典复制到目标网络
            self.nets[to_which_net].load_state_dict(self.nets[from_which_net].state_dict())
            print('transfering model parameters from %d-th net to %d-th net'%(from_which_net, to_which_net))
        return 

    def forward(self, x_in, agent_ids):
        """
        前向传播 —— 根据 current_level 选择路由策略
        
        两种模式:
        
        Level 0 (完全共享):
            所有 agent 的输入拼接到一起 → 过 nets[0] 一次 → 拆分输出
            
        Level > 0 (分组共享):
            每个 agent 单独过自己对应的 net → stack 回合并输出
            
        参数:
            x_in      → 输入特征张量，形状 (..., n_agent, core_dim)
            agent_ids → agent ID 标识（用于构造 one-hot）
            
        返回:
            x2 → 输出 logits，形状 (..., n_agent, n_action)
            None（保留接口一致性）
        """
        if self.current_level == 0:
            # ===== Level 0: 完全共享模式 =====
            # 在最后一维追加 agent one-hot，使网络能区分不同 agent
            x0 = add_onehot_id_at_last_dim_fixlen(x_in, fixlen=self.n_agent, agent_ids=agent_ids)
            # 所有 agent 共用一个网络
            x2 = self.nets[0](x0)
            return x2, None
        else:
            # ===== Level > 0: 分组共享模式 =====
            x0 = add_onehot_id_at_last_dim_fixlen(x_in, fixlen=self.n_agent, agent_ids=agent_ids)
            res = []
            for i in range(self.n_agent):
                # 查找表: 该 agent 当前应该使用哪个网络
                use_which_net = self.div_tree[self.current_level, i]
                # 取出第 i 个 agent 的特征，过对应网络
                res.append(self.nets[use_which_net](x0[..., i, :]))
            # 把所有 agent 的输出沿 agent 维度 stack 起来
            x2 = torch.stack(res, -2)
            return x2, None


# =====================================================================
#  辅助函数: 分裂表生成算法
# =====================================================================

def _2div(arr):
    """
    执行单级二分分裂操作。
    
    将输入数组中连续相同值的段进行对半分裂:
        如果一段长度 > 1，后半部分分配一个新的组ID
    
    示例:
        输入:  [0, 0, 0, 0, 1, 1, 1, 1]   (两组，每组4个)
        输出:  [0, 0, 0, 2, 1, 1, 3, 1]   (四组，每组2个)
               └─前半─┘ └──后半──┘  └─前半─┘ └──后半──┘
               (保持0)  (新ID=2)    (保持1)  (新ID=3)
    
    参数:
        arr → 一维 numpy 数组，表示每个 agent 当前的组归属
        
    返回:
        arr_res → 分裂后的组归属数组
    """
    arr_res = arr.copy()
    arr_pieces = []    # 存储每段连续相同值的位置范围 [start, end)
    pa = 0             # 上一个值
    st = 0             # 当前段的起始位置
    needdivcnt = 0     # 需要分裂的段数
    
    # ---- Step 1: 识别所有连续段 ----
    for i, a in enumerate(arr):
        if a!=pa:                          # 值变化了 → 段结束
            arr_pieces.append([st, i])     # 记录上一段 [start, end)
            if (i-st)!=1: needdivcnt+=1    # 长度>1 的段才需要分裂
            pa = a
            st = i
    arr_pieces.append([st, len(arr)])     # 最后一段
    if (len(arr)-st)!=1: needdivcnt+=1

    # ---- Step 2: 对长段进行对半分裂 ----
    # 新组ID 从当前最大ID之后开始编号
    offset = range(len(arr_pieces), len(arr_pieces)+needdivcnt)
    p=0
    for arr_p in arr_pieces:
        length = arr_p[1] - arr_p[0]
        if length == 1: continue           # 长度为1不需要分裂
        half_len = int(np.ceil(length / 2)) # 对半分（向上取整）
        # 后半部分的 agent 分配新的组ID
        for j in range(arr_p[0]+half_len, arr_p[1]):
            try:
                arr_res[j] = offset[p]
            except:
                print('wtf')
        p+=1
    return arr_res


def get_division_tree(n_agents):
    """
    生成分裂树的完整查找表。
    
    算法流程:
        1. 创建初始数组: [0, 1, 2, ..., n_agents-1]（每个agent唯一ID）
        2. 随机打乱（决定分裂的"物理顺序"，避免总是前半/后半分裂）
        3. 计算最大层数: ceil(log2(n_agents))
        4. 逐层调用 _2div() 进行二分分裂
        5. 将打乱的顺序还原（按原始 agent ID 排列）
    
    返回:
        res_levels → 形状为 (max_level+1, n_agents) 的 int 数组
                     res_levels[level, i] = agent_i 在 level 层时应使用的网络索引
    
    示例 (n_agents=4, 假设不打乱):
        Level 0: [0, 0, 0, 0]     全部共享 Net_0
        Level 1: [0, 0, 1, 1]     分两组
        Level 2: [0, 2, 1, 3]     四个独立网络
    """
    # 随机打乱 agent 顺序（增加分裂模式的多样性）
    agent2divitreeindex = np.arange(n_agents)
    np.random.shuffle(agent2divitreeindex)
    
    max_div = np.ceil(np.log2(n_agents)).astype(int)
    levels = np.zeros(shape=(max_div+1, n_agents), dtype=int)
    
    # Level 0: 所有 agent 属于组 0
    # 逐层分裂: Level i 由 Level i-1 经 _2div() 得到
    for ith, level in enumerate(levels):
        if ith == 0: continue           # Level 0 保持全零
        res = _2div(levels[ith-1,:])    # 对上一层结果做一次二分
        levels[ith,:] = res
    
    # 还原原始 agent 顺序（打乱只是为了分裂时的多样性）
    res_levels = levels.copy()
    for i, div_tree_index in enumerate(agent2divitreeindex):
        res_levels[:, i] = levels[:, div_tree_index]
    return res_levels
