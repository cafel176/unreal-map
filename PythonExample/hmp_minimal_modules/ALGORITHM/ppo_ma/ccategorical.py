"""
    CCategorical — 带策略共振（Policy Resonance）的自定义 Categorical 采样器
    
    ══════════════════════════════════════════════════════════════════════
    核心概念
    ══════════════════════════════════════════════════════════════════════
    
    标准 Categorical 分布:   action ~ Categorical(softmax(logits))
                              → 总是从概率分布中采样，概率最高的动作最常被选中
    
    CCategorical (本文件):     引入 ε-greedy 风格的"策略共振"机制
                              
        以概率 yita (ε):       直接选择 argmax 动作（贪婪/确定性）
        以概率 (1-yita):        从"修改后的分布"中随机采样
                              （修改后最大概率动作被压制，增加探索性）
    
    ══════════════════════════════════════════════════════════════════════
    为什么需要这个？
    ══════════════════════════════════════════════════════════════════════
    
    这是 HMP 框架的"策略共振"(Policy Resonance) 训练方案的核心组件。
    
    传统 PPO 训练中，策略从纯探索逐渐收敛到确定性策略。但收敛过程中：
      - 策略可能陷入局部最优
      - 探索不足导致对某些状态空间了解不够
    
    策略共振的思路：
      - 训练初期：yita=0, 行为与普通 PPO 完全相同（充分探索）
      - 训练中期：yita 逐渐增大（由 StagePlanner 控制），以一定概率强制选 argmax
      - 效果：argmax 动作被当作"教师信号"，引导策略更快聚焦到高价值动作
      - 同时：采样时压制 argmax 的概率，防止其他动作完全不被选中（保持探索）
    
    类比：
      标准 Categorical = 学生根据自己的理解随机猜答案
      CCategorical     = 老师以 yita 概率直接告诉你正确答案，
                         但考试时(yita=0)你还是要自己选
    
    ══════════════════════════════════════════════════════════════════════
    文件结构
    ══════════════════════════════════════════════════════════════════════
    
    1. random_process()              ← 基础版本（yita < pmax 时可用）
    2. random_process_allow_big_yita ← 改进版（允许 yita > pmax）
    3. random_process_with_clamp3()  ← 最终版本（加 min_prob 下界保护）★ 主力使用
    4. class CCategorical            ← 封装类，供 Net._logit2act_rsn() 调用
"""

from torch.distributions.categorical import Categorical
import torch
from .foundation import AlgorithmConfig
from UTIL.tensor_ops import repeat_at, _2tensor
from torch.distributions import kl_divergence

EPS = 1e-9


def random_process(probs, rsn_flag):
    """
    策略共振采样的基础版本。
    
    原理:
        设原始概率分布中最大概率为 p_max。
        我们希望以概率 yita 选 argmax，以概率 (1-yita) 从修改后的分布采样。
        
        修改后的分布要求:
          - argmax 动作的新概率 = p_hat（一个较小的值）
          - 其余动作的概率等比例放大，保持归一化
        
        数学推导:
          设原始: [p_max, p_2, p_3, ..., p_n]，sum = 1
          修改后: [p_hat, k*p_2, k*p_3, ..., k*k*p_n]
          
          归一化条件: p_hat + k*(1-p_max) = 1
          => k = 1/(1-yita)  （其中 yita 是"偷走"的概率质量）
          
          且 p_hat = p_max + (p_max-1)/(1/yita-1)
                 （这个公式保证从非 argmax 区域偷走的概率质量恰好等于 yita）
    
    参数:
        probs     → 形状为 (..., n_actions) 的概率张量
        rsn_flag  → 共振标志 (bool tensor)，True=强制取 argmax, False=正常采样
    
    返回:
        采样的动作索引
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        # 找出概率最大的动作位置
        max_place = probs.argmax(-1, keepdims=True)
        # 构造 one-hot 掩码，标记最大概率位置
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        # 提取最大概率值
        pmax = probs[mask_max]
        
        if rsn_flag:
            # 共振激活标志为 True 时，直接返回 argmax（确定性动作）
            assert max_place.shape[-1] == 1
            return max_place.squeeze(-1)
        else:
            # ===== 核心：重新分配概率 =====
            # 计算 argmax 动作的新概率 p_hat
            # 公式来源：需要从 p_max 中"偷走"恰好 yita 的概率质量给其他动作
            p_hat = pmax + (pmax-1)/(1/yita-1)
            # 其余动作的缩放因子（因为偷走了 yita，剩余总质量为 1-yita）
            k = 1/(1-yita)
            
            # 缩放所有动作概率
            probs *= k  
            # 将 argmax 位置替换为计算好的 p_hat
            probs[mask_max] = p_hat 
            
            # 从修改后的分布中采样
            dist = Categorical(probs=probs)
            samp = dist.sample()
            assert samp.shape[-1] != 1
            return samp


def random_process_allow_big_yita(perbs, rsn_flag):
    """
    random_process 的改进版，解决 yita > pmax 时 p_hat 变成负数的问题。
    
    问题场景:
        当网络已经比较确定时，p_max 可能达到 0.9+
        如果此时 yita 也设得比较大（如 0.5），基础公式的 p_hat 会 < 0（无意义）
        
    解决方案:
        使用逐样本的动态裁剪：yita_effective = min(p_max, yita)
        这样永远不会从单个动作那里偷走超过它拥有的概率质量
    """
    yita = AlgorithmConfig.yita
    with torch.no_grad():
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(-1, max_place, 1).bool()
        pmax = probs[mask_max].reshape(max_place.shape)
        
        if rsn_flag:
            assert max_place.shape[-1] == 1
            return max_place.squeeze(-1)
        else:
            # 对每个样本单独限制有效 yita（不超过其 pmax）
            yita_arr = torch.ones_like(pmax)*yita
            yita_arr_clip = torch.minimum(pmax, yita_arr)
            
            # 用裁剪后的 yita 计算 p_hat
            p_hat = (pmax-yita_arr_clip)/(1-yita_arr_clip)
            k = 1/(1-yita_arr_clip)
            
            probs *= k
            probs[mask_max] = p_hat.reshape(-1)

            dist = Categorical(probs=probs)
            samp = dist.sample()
            assert samp.shape[-1] != 1
            return samp



def random_process_with_clamp3(probs, yita, yita_min_prob, rsn_flag):
    """
    ★ 最终版本 — 带 min_prob 下界保护的策略共振采样
    
    在 random_process_allow_big_yita 基础上再增加一层保护：
        p_hat = clamp(p_hat, min=yita_min_prob)
    
    为什么需要 min_prob 下界?
        即使 yita <= pmax，当 p_max 很大时，p_hat 可能非常小（接近0）
        这意味着 argmax 动作在"探索模式"下几乎不会被选中
        加上 min_prob 保证 argmax 动作仍有最低限度的被选中机会
        
    典型配置:
        yita         = 0.14  (14% 概率触发共振/贪婪选择)
        yita_min_prob = 0.15  (探索时 argmax 至少保留 15% 概率)
        
    注意：这里同时返回 act_max 和 act_samp，由外部 torch.where 决定最终用哪个
    """
    with torch.no_grad():
        # --- Step 1: 定位 argmax ---
        max_place = probs.argmax(-1, keepdims=True)
        mask_max = torch.zeros_like(probs).scatter_(dim=-1, index=max_place, value=1).bool()
        pmax = probs[mask_max].reshape(max_place.shape)
        
        # --- Step 2: 准备两个候选动作 ---
        # 候选A: 确定性 argmax（贪婪选择）
        assert max_place.shape[-1] == 1
        act_max = max_place.squeeze(-1)
        
        # --- Step 3: 计算修改后分布并采样（候选B）---
        yita_arr = torch.ones_like(pmax)*yita
        # 计算 p_hat（带 min_prob 下界保护）
        p_hat = (pmax-yita_arr)/((1-yita_arr)+EPS)
        p_hat = p_hat.clamp(min=yita_min_prob)  # ★ 下界保护
        
        # 反推其余动作的缩放因子（因为 p_hat 被 clamp 修正过，需重新算 k）
        k = (1-p_hat)/((1-pmax)+EPS)
        probs *= k
        probs[mask_max] = p_hat.reshape(-1)
        
        # 从修改后的分布采样
        dist = Categorical(probs=probs)
        act_samp = dist.sample()
        
        # --- Step 4: 根据 rsn_flag 选择返回哪个候选 ---
        hit_e = _2tensor(rsn_flag)
        return torch.where(hit_e, act_max, act_samp)


class CCategorical():
    """
    自定义 Categorical 分布封装类 —— 策略共振采样器的前端接口
    
    职责:
        1. 持有 StagePlanner 引用，获取当前 yita 和 yita_min_prob 参数
        2. 提供 sample() 方法，内部调用 random_process_with_clamp3()
        3. 提供 feed_logits() 方法，将 logits 包装为 Categorical 分布
    
    调用链:
        Net._act() 
          → _logit2act_rsn()   （检测到策略共振激活时走这条路）
            → self.ccategorical.feed_logits(logits)  → 创建分布
            → self.ccategorical.sample(dist, eprsn)  → 共振采样
    """

    def __init__(self, planner):
        """
        参数:
            planner → StagePlanner 实例，提供 yita 和 yita_min_prob 属性
                     这些值随训练进程动态变化（由 _update_yita() 驱动）
        """
        self.planner = planner

    def sample(self, dist, eprsn):
        """
        执行策略共振采样。
        
        参数:
            dist   → Categorical 分布实例（已包含 logits/probs）
            eprsn → Episode Resonance 标志，形状 (n_thread,)
                   True 表示该线程本轮使用贪婪选择（argmax）
                   False 表示该线程本轮使用探索采样
        
        返回:
            采样的动作索引张量
        """
        probs = dist.probs.clone()
        return random_process_with_clamp3(
            probs, 
            self.planner.yita,           # 当前共振强度（0~0.75）
            self.planner.yita_min_prob,  # 最小概率下界（0.15）
            eprsn
        )

    def register_rsn(self, rsn_flag):
        """注册本轮的共振标志（当前未使用）"""
        self.rsn_flag = rsn_flag

    def feed_logits(self, logits):
        """
        将 logits 转换为 Categorical 分布。
        
        异常处理: 如果 logits 包含 inf/-inf（可能来自 avail_act masking），
                  捕获异常并打印错误信息（不中断训练）
        """
        try:
            return Categorical(logits=logits)
        except:
            print('error')
