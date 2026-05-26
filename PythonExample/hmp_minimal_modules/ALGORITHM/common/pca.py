"""
PCA 主成分分析降维模块 (Principal Component Analysis)

提供简洁的 PCA 实现，用于高维特征数据的降维。

用途:
- 观测空间压缩（减少输入维度，加速神经网络训练）
- 特征可视化（降至 2D/3D 用于绘图）
- 噪声过滤（丢弃方差较小的主成分）
- 数据预处理管道中的一个环节

依赖: 仅依赖 NumPy，无外部 ML 库

数学原理:
    PCA 通过线性变换将数据投影到方差最大的方向上：
    
    1. 中心化: X_centered = X - mean(X)
    2. 协方差矩阵: Cov = X_centered.T @ X_centered / (n-1)
    3. 特征分解: Cov @ v = λ * v
    4. 选择 top-k 特征向量: 取最大的 k 个特征值对应的特征向量
    5. 投影: X_reduced = X_centered @ W_topk

Example:
    >>> from ALGORITHM.common.pca import pca
    >>> import numpy as np
    >>> 
    >>> # 生成测试数据: 100 个样本，每个 50 维
    >>> data = np.random.randn(100, 50)
    >>> 
    >>> # 降到 10 维
    >>> reduced = pca(data, target_dim=10)
    >>> print(reduced.shape)  # (100, 10)
"""

import numpy as np


def pca(samples, target_dim):
    """
    执行 PCA 降维

    Args:
        samples (np.ndarray): 输入数据矩阵，形状 (n_samples, n_features)
            - n_samples: 样本数量
            - n_features: 原始特征维度
        target_dim (int): 目标降维后的维度（要保留的主成分数量）
            必须 target_dim <= min(n_samples, n_features)

    Returns:
        np.ndarray: 降维后的数据矩阵，形状 (n_samples, target_dim)
            每一行是一个样本在低维空间的表示

    Algorithm Steps:
        1. **中心化**: 减去每个特征的均值，使数据中心位于原点
        2. **协方差矩阵**: 计算特征间的协方差矩阵（rowvar=False 表示每行是一个样本）
        3. **特征分解**: 求解协方差矩阵的特征值和特征向量
        4. **排序**: 按特征值从大到小排序（特征值越大，对应方向的信息量越多）
        5. **选择**: 取前 target_dim 个特征向量组成投影矩阵
        6. **投影**: 将中心化数据与投影矩阵相乘得到降维结果

    Mathematical Details:
        - mean: μ = (1/N) * Σ x_i
        - covariance: Σ = (X - μ)^T (X - μ) / (N-1)
        - eigendecomposition: Σ = V Λ V^T
        - projection: Z = (X - μ) V[:,:k]
    """
    # 输入必须是二维矩阵 (n_samples × n_features)
    assert len(samples.shape) == 2, (
        f"PCA 输入必须是 2D 矩阵，当前维度: {samples.shape}"
    )

    # Step 1: 中心化（减去均值）
    # 使数据的均值为 0，这样协方差矩阵的计算更简单
    data = samples - np.mean(samples, axis=0)  # 沿样本轴（第 0 轴）求均值

    # Step 2: 计算协方差矩阵
    # rowvar=False 表示每一行代表一个样本，每一列代表一个特征
    covMat = np.cov(data, rowvar=0)
    # covMat 形状: (n_features, n_features)

    # Step 3: 特征分解
    # 返回特征值 (fValue) 和特征向量 (fVector)
    # fValue[i] 对应的特征向量是 fVector[:, i]
    fValue, fVector = np.linalg.eig(covMat)

    # Step 4: 按特征值降序排列
    # 特征值越大，对应的主成分解释的方差越多，越重要
    fValueSort = np.argsort(-fValue)  # 降序排列的索引
    fValueTopN = fValueSort[:target_dim]  # 取前 target_dim 个最大特征值的索引

    # Step 5: 构建投影矩阵
    # 选择 top-k 特征向量作为投影方向
    fvectormat = fVector[:, fValueTopN]  # 形状: (n_features, target_dim)

    # Step 6: 投影到低维空间
    down_dim_data = np.dot(data, fvectormat)  # 形状: (n_samples, target_dim)

    return down_dim_data
