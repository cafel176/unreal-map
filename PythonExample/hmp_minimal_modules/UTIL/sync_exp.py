"""
实验同步工具（sync_exp.py）
=====================================
核心作用：在多进程训练中，通过文件持久化的哈希比对，验证各进程产生的实验数据是否一致。

典型应用场景：
  多线程/多进程训练时，某些数据（如奖励、损失）本应相同，
  本模块用于**跨进程校验**这些数据是否发生了不一致（可能源于随机种子问题或竞态条件）。

双角色模式（lead / follow）：
  - lead 进程：记录每次数据 (key, data) 的哈希到内存，并 dump 到磁盘文件
  - follow 进程：启动时加载 lead 记录的哈希表，逐条比对本地数据是否一致

工作机制：
  1. lead 将 {key: [ {hash_code, data}, ... ]} 序列化到 TEMP/sychronize_hashdict
  2. follow 加载该文件，按 key 顺序比对 hash_code，不一致时报错
  3. 若数据是 torch.Tensor 且与期望值非常接近（<1e-5），可选择性放行

注意：
  - 本模块依赖 singleton 装饰器保证全局唯一
  - 文件持久化使 lead 和 follow 之间可以跨进程共享哈希记录
"""
import torch, time
import pickle, os

from UTIL.colorful import print亮红
from .tensor_ops import __hash__
from UTIL.exp_helper import singleton

@singleton
class SynWorker:
    """
    同步校验工作器（单例）。

    负责跨进程比对实验数据是否一致。通过 lead/follow 双角色实现。

    Args:
        mod: 角色模式，'lead'（记录数据）或 'follow'（校验数据）
    """
    def __init__(self, mod) -> None:
        # ---- 文件路径（lead 写、follow 读）----
        self.sychronize_FILE_hashdict = 'TEMP/sychronize_hashdict'   # 哈希表文件
        self.sychronize_FILE_cnt = 'TEMP/sychronize_cnt'             # 计数文件
        self.mod = mod
        # ---- 内存数据 ----
        self.sychronize_internal_hashdict = {}   # {key: [{hash_code, data}, ...]}
        self.sychronize_internal_cnt = {}        # {key: 记录次数}
        self.follow_cnt = {}                     # follow 端已比对的次数
        print亮红('warning, SynWorker init, mod is', mod)
        time.sleep(5)
        if mod == 'follow':
            # follow 模式：加载 lead 写入的哈希表
            with open(self.sychronize_FILE_hashdict, 'rb') as f:
                self.sychronize_internal_hashdict = pickle.load(f)
            with open(self.sychronize_FILE_cnt, 'rb') as f:
                self.sychronize_internal_cnt = pickle.load(f)
        else:
            # lead 模式：删除旧的同步文件，从零开始记录
            try:
                os.remove(self.sychronize_FILE_hashdict)
                os.remove(self.sychronize_FILE_cnt)
            except: pass

    def dump_sychronize_data(self):
        """
        将内存中的同步数据持久化到磁盘（仅 lead 模式）。
        follow 模式不做任何操作。
        """
        if self.mod == 'follow':
            return
        with open(self.sychronize_FILE_hashdict, 'wb+') as f:
            pickle.dump(self.sychronize_internal_hashdict, f)   # 写哈希表
        with open(self.sychronize_FILE_cnt, 'wb+') as f:
            pickle.dump(self.sychronize_internal_cnt, f)        # 写计数表

    def sychronize_experiment(self, key, data, reset_when_close=False):
        """
        同步校验实验数据。

        lead 模式：记录 (key, data) 的哈希到内存
        follow 模式：比对当前 data 的哈希与 lead 记录的期望哈希

        Args:
            key: 数据标识
            data: 待同步/校验的数据
            reset_when_close: 若数据非常接近（<1e-5），是否放行返回（不报错）

        Returns:
            (可选) 当数据接近且 reset_when_close=True 时返回 data
        """
        # ---- lead 模式：记录哈希 ----
        if self.mod == 'lead':
            hash_code = __hash__(data)   # 计算数据哈希
            if key not in self.sychronize_internal_hashdict:
                # 首次记录该 key
                self.sychronize_internal_cnt[key] = 0
                self.sychronize_internal_hashdict[key] = [
                    {'hash_code':hash_code, 'data': data,}
                ]
            else:
                # 追加记录
                self.sychronize_internal_hashdict[key].append({
                        'hash_code':hash_code,
                        'data': data,
                })
            self.sychronize_internal_cnt[key] += 1   # 计数+1

        # ---- follow 模式：校验哈希 ----
        if self.mod == 'follow':
            hash_code = __hash__(data)
            if key not in self.follow_cnt:
                self.follow_cnt[key] = 0
            # 与 lead 记录的第 follow_cnt 条比对
            if hash_code != self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['hash_code']:
                # 哈希不一致：进一步判断是否"非常接近"（浮点误差范围内）
                if not (torch.isclose(self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['data'],data).all()) or (not isinstance(data, torch.Tensor)):
                    # 真正的不一致：打印错误信息
                    print('%s: error expected hash: %s, get hash %s, data %s'%(key,
                        self.sychronize_internal_hashdict[key][self.follow_cnt[key]]['hash_code'],
                        hash_code,
                        str(data)
                    ))
                else:
                    # 哈希不同但数值非常接近（<1e-5），可能是浮点误差
                    print('%s: error expected hash, but very very close (<1e-5)'%key)
                    if reset_when_close:
                        return data   # 放行，返回原始数据
            self.follow_cnt[key] += 1   # 比对计数+1
