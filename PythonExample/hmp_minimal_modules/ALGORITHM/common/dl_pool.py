"""
深度学习样本池管理模块
===============================
作者: Fu Qingxu, CASIA

提供一个固定大小的循环缓冲区（DeepLearningPool），用于管理深度学习训练样本。
支持添加新样本并从中随机采样 batch，适用于在线学习（Online Learning）场景。

核心功能:
    1. 固定容量循环队列，新数据覆盖旧数据
    2. 添加样本后自动返回一个随机 batch
    3. 自动追踪当前有效数据量，采样范围不超过有效数据
"""
import torch
import numpy as np


class DeepLearningPool(object):
    '''
    深度学习样本池（循环缓冲区）

    一个固定大小的循环缓冲区，支持添加 (x, y) 样本对并从中随机采样 batch。
    当缓冲区满时，新数据会从头开始覆盖旧数据（FIFO 风格）。

    Attributes:
        x_batch (np.ndarray): 输入特征缓冲区
        y_batch (np.ndarray): 标签/目标缓冲区
        size (int): 缓冲区总容量
        batch_size (int): 每次采样的 batch 大小
        current_idx (int): 当前写入位置（循环指针）
        current_size (int): 当前有效数据量（<= size）
    '''
    def __init__(self, pool_size, batch_size) -> None:
        '''
        初始化样本池

        Args:
            pool_size (int): 缓冲区总容量（最多存储的样本数）
            batch_size (int): 每次采样返回的 batch 大小
        '''
        super().__init__()
        self.x_batch = None          # 输入缓冲区，延迟初始化
        self.y_batch = None          # 标签缓冲区，延迟初始化
        self.size = pool_size
        self.batch_size = batch_size

    def add_and_sample(self, x, y):
        '''
        添加新样本并返回一个随机 batch

        将新样本写入缓冲区，然后立即返回从当前有效数据中随机采样的一个 batch。
        这个"添加即采样"的设计适用于每一步都进行训练的在线学习流程。

        Args:
            x: 输入特征，形状 (n_sample, *feature_dims)
            y: 标签/目标值，形状 (n_sample, *label_dims)

        Returns:
            tuple: (x_batch, y_batch) 随机采样后的 batch
                - x_batch 形状 (batch_size, *feature_dims)
                - y_batch 形状 (batch_size, *label_dims)
        '''
        n_sample = x.shape[0]
        assert n_sample > 0

        # 延迟初始化：首次调用时根据数据形状创建缓冲区
        if self.x_batch is None:
            self.x_batch = np.zeros(shape=(self.size, *x.shape[1:]), dtype=x.dtype)
            self.y_batch = np.zeros(shape=(self.size, *y.shape[1:]), dtype=y.dtype)
            self.current_idx = 0
            self.current_size = 0

        # 获取循环存储索引并写入数据
        idx = self._get_storage_idx(n_sample)
        self.x_batch[idx] = x
        self.y_batch[idx] = y

        # 返回随机采样的 batch
        return self._sample()

    def _get_storage_idx(self, inc=None):
        '''
        获取循环缓冲区中用于存储数据的索引

        使用循环覆盖策略：
            - 如果当前指针 + 增量 <= 容量：直接使用连续索引
            - 如果当前指针 < 容量但溢出：使用尾部 + 头部的分段索引
            - 如果当前指针 >= 容量：从头开始使用

        单样本时返回标量索引，多样本时返回数组索引。

        Args:
            inc (int): 需要存储的样本数量，默认为1

        Returns:
            int 或 np.ndarray: 存储位置索引（标量 inc=1，否则为数组）
        '''
        inc = inc or 1
        if self.current_idx + inc <= self.size:
            # 空间充足，连续存放
            idx = np.arange(self.current_idx, self.current_idx + inc)
            self.current_idx += inc
        elif self.current_idx < self.size:
            # 尾部空间不足，需要折返到头部
            overflow = inc - (self.size - self.current_idx)
            idx_a = np.arange(self.current_idx, self.size)     # 尾部
            idx_b = np.arange(0, overflow)                      # 头部
            idx = np.concatenate([idx_a, idx_b])
            self.current_idx = overflow
        else:
            # 指针已经在头部或之后，从头开始
            idx = np.arange(0, inc)
            self.current_idx = inc

        # 更新有效数据量（不超过容量上限）
        self.current_size = min(self.size, self.current_size + inc)

        # 单样本时返回标量索引（方便直接用于索引操作）
        if inc == 1:
            idx = idx[0]
        return idx

    def _sample(self):
        '''
        从当前有效数据中随机采样一个 batch

        Returns:
            tuple: (x_batch, y_batch)
                - x_batch 形状 (batch_size, *feature_dims)
                - y_batch 形状 (batch_size, *label_dims)
        '''
        idx = np.random.randint(0, self.current_size, self.batch_size)
        return self.x_batch[idx], self.y_batch[idx]


if __name__ == '__main__':
    # 简单使用示例
    dlp = DeepLearningPool(10, 7)
    res = dlp.add_and_sample(x=np.random.rand(2, 2, 3), y=np.array([1, 2]))
    print(dlp.y_batch, 'res', res[1])
    res = dlp.add_and_sample(x=np.random.rand(4, 2, 3), y=np.array([3, 4, 5, 6]))
    print(dlp.y_batch, 'res', res[1])
    res = dlp.add_and_sample(x=np.random.rand(3, 2, 3), y=np.array([7, 8, 9]))
    print(dlp.y_batch, 'res', res[1])
    res = dlp.add_and_sample(x=np.random.rand(3, 2, 3), y=np.array([10, 11, 12]))
    print(dlp.y_batch, 'res', res[1])
    res = dlp.add_and_sample(x=np.random.rand(3, 2, 3), y=np.array([13, 14, 15]))
    print(dlp.y_batch, 'res', res[1])
    res = dlp.add_and_sample(x=np.random.rand(3, 2, 3), y=np.array([16, 17, 18]))
    print(dlp.y_batch, 'res', res[1])
    print('end of test')
