"""
Created on Tue Aug 22 19:41:55 2017
@author: Quantum Liu

GPU自动选择工具模块
===============================
本模块提供自动检测和管理NVIDIA GPU设备的工具类 `sel_gpu`，
能够查询所有可用GPU的显存、功耗等信息，并按不同策略自动选择最空闲的GPU设备。

Example:
    gm = sel_gpu()
    with torch.cuda.device(gm.auto_choice()):
        # 在此设备上运行模型
        pass
    # 或
    gm = sel_gpu()
    torch.cuda.set_device(gm.auto_choice())
"""

import os, time
from UTIL.colorful import print黄


class sel_gpu():
    '''
    GPU设备管理器

    功能:
        1. 通过 nvidia-smi 查询所有可用GPU设备信息（显存、功耗、名称等）
        2. 按不同排序策略（空闲显存大小/空闲显存比例/功耗）排列GPU
        3. 自动选出最空闲的GPU设备，优先选择尚未被指定的设备

    Attributes:
        qargs (list): 额外的nvidia-smi查询参数
        gpus (list): 存储所有GPU信息的字典列表
        gpu_num (int): GPU设备数量
    '''
    def __init__(self, qargs=[]):
        '''
        初始化GPU管理器

        Args:
            qargs: 额外的nvidia-smi查询参数列表，例如 ['temperature.gpu', 'utilization.gpu']
        '''
        self.qargs = qargs

    def _sort_by_memory(self, gpus, by_size=False):
        '''
        按显存信息对GPU列表排序

        策略:
            - 优先对A100显卡的显存加权（乘以1.25），使其更易被选中
            - 若 by_size=True，按空闲显存大小降序排列
            - 若 by_size=False，按空闲显存比例（free/total）降序排列

        Args:
            gpus: GPU信息字典列表
            by_size: 是否按绝对空闲大小排序（True）或按空闲比例排序（False）

        Returns:
            排序后的GPU列表
        '''
        for gpu in gpus:
            # A100显卡拥有更大的显存带宽和容量，给予权重加成使其优先被选中
            if 'A100' in gpu['gpu_name']:
                gpu['memory.free'] *= 1.25
                gpu['memory.total'] *= 1.25

        if by_size:
            print黄('Sorted by free memory size')
            res = sorted(gpus, key=lambda d: d['memory.free'], reverse=True)
            return res
        else:
            print黄('Sorted by free memory rate')
            return sorted(gpus, key=lambda d: float(d['memory.free']) / d['memory.total'], reverse=True)

    def _sort_by_power(self, gpus):
        '''
        按功耗信息对GPU列表排序（占位方法，当前实现不完整）

        Args:
            gpus: GPU信息字典列表

        Returns:
            按功耗排序后的GPU列表
        '''
        return sorted(gpus, key='by_power')

    def _sort_by_custom(self, gpus, key, reverse=False, qargs=[]):
        '''
        按自定义键或自定义函数对GPU列表排序

        Args:
            gpus: GPU信息字典列表
            key: 排序依据，可以是nvidia-smi返回的字段名（须在qargs中），也可以是自定义排序函数
            reverse: 是否降序排列
            qargs: 允许的排序键列表

        Returns:
            排序后的GPU列表

        Raises:
            ValueError: 如果key既不是有效字段名也不是可调用函数
        '''
        if isinstance(key, str) and (key in qargs):
            return sorted(gpus, key=lambda d: d[key], reverse=reverse)
        if isinstance(key, type(lambda a: a)):
            return sorted(gpus, key=key, reverse=reverse)
        raise ValueError("The argument 'key' must be a function or a key in query args, "
                         "please read the documention of nvidia-smi")

    def auto_choice(self, mode=0):
        '''
        自动选择最空闲的GPU设备

        流程:
            1. 查询所有GPU设备信息
            2. 初始化所有GPU为"未指定"状态
            3. 筛选出未被当前实例指定的GPU（优先使用未被分配过的GPU）
            4. 按指定模式排序并选出最优GPU
            5. 标记该GPU为"已指定"
            6. 打印选中GPU的详细信息

        Args:
            mode: 选择模式
                0 - (默认) 按空闲显存大小降序选择
                1 - 按空闲显存比例降序选择
                2 - 按功耗排序选择
                其他 - 回退到按显存比例排序

        Returns:
            int: 所选GPU的索引号（device id）
        '''
        from UTIL.colorful import print黄
        self.gpus = self.query_gpu(self.qargs)
        for gpu in self.gpus:
            gpu['specified'] = False
        self.gpu_num = len(self.gpus)

        # 刷新GPU信息，确保使用最新的状态
        for old_infos, new_infos in zip(self.gpus, self.query_gpu(self.qargs)):
            old_infos.update(new_infos)
        # 优先选择未被当前会话指定的GPU；如果都已指定，则回退到所有GPU
        unspecified_gpus = [gpu for gpu in self.gpus if not gpu['specified']] or self.gpus

        if mode == 0:
            chosen_gpu = self._sort_by_memory(unspecified_gpus, True)[0]
            print黄('Choosing the GPU device has largest free memory...\n')
        elif mode == 1:
            chosen_gpu = self._sort_by_power(unspecified_gpus)[0]
            print黄('Choosing the GPU device has highest free memory rate...\n')
        elif mode == 2:
            chosen_gpu = self._sort_by_power(unspecified_gpus)[0]
            print黄('Choosing the GPU device by power...\n')
        else:
            chosen_gpu = self._sort_by_memory(unspecified_gpus)[0]
            print黄('Given an unaviliable mode, will be chosen by memory\n')

        chosen_gpu['specified'] = True
        index = chosen_gpu['index']
        print黄('Using GPU {i}:\n{info}'.format(
            i=index,
            info='\n'.join([str(k) + ':' + str(v) for k, v in chosen_gpu.items()])
        ))
        return int(index)

    @staticmethod
    def check_gpus():
        '''
        检查GPU设备是否可用

        检查内容:
            1. PyTorch是否检测到CUDA设备
            2. nvidia-smi工具是否可用

        Returns:
            bool: GPU可用返回True，否则返回False
        '''
        import torch
        if not torch.cuda.is_available():
            print黄('This script could only be used to manage NVIDIA GPUs,'
                    ' but no GPU found in your device')
            return False

        with os.popen('nvidia-smi -h') as f:
            if 'NVIDIA System Management' not in f.read():
                print黄("'nvidia-smi' tool not found.")
                f.close()
                return False
            f.close()
        return True

    @staticmethod
    def parse(line, qargs):
        '''
        解析nvidia-smi返回的一行CSV格式文本

        参数说明:
            - 数值型参数（显存大小、功耗等）会去掉单位（MiB、W）并转为浮点数
            - 不支持功耗管理的GPU（笔记本可能不支持），其功耗值设为1
            - 字符串参数保留原始文本

        Args:
            line: nvidia-smi输出的一行CSV文本
            qargs: 查询参数列表，用于与CSV字段对应

        Returns:
            dict: 解析后的GPU信息字典，键为qargs中的参数名
        '''
        # 数值型参数列表，这些字段的值需要去掉单位并转为数字
        numberic_args = ['memory.free', 'memory.total', 'power.draw', 'power.limit']
        # 检查是否支持功耗管理（笔记本等设备可能不支持）
        power_manage_enable = lambda v: (('Not Support' not in v) and ('[N/A]' not in v))
        # 去掉数值字符串中的单位（MiB或W）
        to_numberic = lambda v: float(v.upper().strip().replace('MIB', '').replace('W', ''))
        # 处理函数：数值型参数去掉单位并转浮点，不支持功耗管理的设为1，字符串参数去空格
        process = lambda k, v: ((int(to_numberic(v)) if power_manage_enable(v) else 1)
                                if k in numberic_args else v.strip())
        return {k: process(k, v) for k, v in zip(qargs, line.strip().split(','))}

    def query_gpu(self, qargs=[]):
        '''
        查询所有GPU设备信息

        通过执行 `nvidia-smi --query-gpu=... --format=csv,noheader` 获取GPU信息，
        默认查询字段包括：索引、名称、空闲显存、总显存、当前功耗、功耗上限。
        额外的查询参数可通过 qargs 传入。

        Args:
            qargs: 额外的nvidia-smi查询参数列表（如temperature.gpu等）

        Returns:
            list[dict]: 每个GPU的信息字典列表
        '''
        qargs = ['index', 'gpu_name', 'memory.free', 'memory.total',
                 'power.draw', 'power.limit'] + qargs
        cmd = 'nvidia-smi --query-gpu={} --format=csv,noheader'.format(','.join(qargs))
        results = os.popen(cmd).readlines()
        return [self.parse(line, qargs) for line in results]

    @staticmethod
    def by_power(d):
        '''
        计算GPU的功耗使用率（当前功耗/功耗上限），用于按功耗排序

        Args:
            d: GPU信息字典，需包含 'power.draw' 和 'power.limit' 字段

        Returns:
            float: 功耗使用率，若不支持功耗管理则返回1
        '''
        power_infos = (d['power.draw'], d['power.limit'])
        if any(v == 1 for v in power_infos):
            print黄('Power management unable for GPU {}'.format(d['index']))
            return 1
        return float(d['power.draw']) / d['power.limit']
