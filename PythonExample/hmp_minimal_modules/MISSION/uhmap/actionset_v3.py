"""
动作字符串与数字数组的编解码模块（v3 版本）
===============================
提供字符串动作与定长数字数组之间的转换功能。

核心功能：
    1. strActionToDigits — 将动作字符串（如 'ActionSet3::ChangeHeight;100'）转为 ASCII 码数组
    2. digitsToStrAction — 将数字数组还原为动作字符串

设计思路：
    强化学习动作空间常需固定维度，但动作字符串长度不固定。
    通过截断/填充到固定长度 ActDigitLen=100，实现变长字符串到定长数组的映射。
    使用 -1 作为填充符，0 作为"无动作"标记。
"""
import numpy as np

# 动作字符串编码后的固定长度（ASCII 字符数）
ActDigitLen = 100


def strActionToDigits(act_string):
    '''
    将动作字符串转换为定长 ASCII 码数字数组

    将字符串中的每个字符转换为其 ASCII 码值，不足部分用 -1 填充到固定长度。
    例如: "ABC" → [65, 66, 67, -1, -1, ..., -1]（共 ActDigitLen 个元素）

    Args:
        act_string (str): 动作字符串，长度不得超过 ActDigitLen

    Returns:
        list[int]: 长度为 ActDigitLen 的整数列表

    Raises:
        AssertionError: 如果动作字符串过长
    '''
    t = [ord(c) for c in act_string]
    d_len = len(t)
    assert d_len <= ActDigitLen, (
        "Action string is tooo long! Don't be wordy. Or you can increase ActDigitLen above."
    )
    pad = [-1 for _ in range(ActDigitLen - d_len)]
    return (t + pad)


def digitsToStrAction(digits):
    '''
    将数字数组还原为动作字符串

    将 ASCII 码数字数组转换回字符串，跳过负值（填充符）。
    全零数组视为"无动作"，返回默认字符串。

    Args:
        digits (np.ndarray): ASCII 码数字数组

    Returns:
        str: 解码后的动作字符串
    '''
    if all([a == 0 for a in digits]):
        return 'ActionSet3::N/A;N/A'
    arr = [chr(d) for d in digits.astype(int) if d >= 0]
    return ''.join(arr)

'''
动作示例: 'ActionSet3::ChangeHeight;100'
'''
