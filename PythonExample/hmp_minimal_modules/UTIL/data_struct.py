"""
基础数据结构工具模块
===============================
提供去重列表（UniqueList）和字符串前后缀移除等基础工具函数。
"""
import copy, json


class UniqueList():
    '''
    去重列表

    继承列表的基本行为（长度、迭代），但添加元素时自动去重。
    适用于需要保证元素唯一性的有序集合场景。

    Attributes:
        _list (list): 内部存储列表
    '''
    def __init__(self, list_input=None):
        '''
        初始化去重列表

        Args:
            list_input: 初始元素列表（可选），自动去重
        '''
        self._list = []
        if list_input is not None:
            self.extend_unique(list_input)

    def append_unique(self, item):
        '''
        添加元素（仅在元素不存在时添加）

        Args:
            item: 待添加的元素

        Returns:
            bool: 添加成功返回 True，元素已存在返回 False
        '''
        if item in self._list:
            return False
        else:
            self._list.append(item)

    def extend_unique(self, list_input):
        '''
        批量添加元素（自动去重）

        Args:
            list_input: 元素列表
        '''
        for item in list_input:
            self.append_unique(item)

    def has(self, item):
        '''
        检查元素是否已存在

        Args:
            item: 待检查的元素

        Returns:
            bool: 存在返回 True
        '''
        return (item in self._list)

    def len(self):
        '''
        返回列表长度

        Returns:
            int: 元素个数
        '''
        return len(self._list)

    def __len__(self):
        '''支持 len() 函数'''
        return len(self._list)

    def get(self):
        '''
        返回内部列表

        Returns:
            list: 内部存储的列表
        '''
        return self._list

    def __iter__(self):
        '''支持迭代操作（for item in list）'''
        return self._list.__iter__()


def remove_suffix(s, sub):
    '''
    移除字符串末尾的指定子串

    参考: https://stackoverflow.com/questions/3663450/remove-substring-only-at-the-end-of-string

    Args:
        s (str): 原始字符串
        sub (str): 待移除的后缀

    Returns:
        str: 移除后缀后的字符串（如果字符串不以 sub 结尾，则返回原字符串）
    '''
    return s[:-len(sub)] if s.endswith(sub) else s


def remove_prefix(s, sub):
    '''
    移除字符串开头的指定子串

    参考: https://stackoverflow.com/questions/16891340/remove-a-prefix-from-a-string

    Args:
        s (str): 原始字符串
        sub (str): 待移除的前缀

    Returns:
        str: 移除前缀后的字符串（如果字符串不以 sub 开头，则返回原字符串）
    '''
    return s[len(sub):] if s.startswith(sub) else s
