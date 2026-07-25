"""
文件锁工具模块
===============================
基于 filelock 库提供文件锁功能，用于进程间同步。
文件锁通常用于 GPU 共享、配置访问等需要互斥访问共享资源的场景。
"""
# pip install filelock
from filelock import FileLock as FileLockBase


class FileLock(FileLockBase):
    '''
    文件锁封装类

    继承自 filelock 库的 FileLockBase，增强了锁定后缀检查。
    所有锁文件的扩展名必须为 '.lock'。

    Attributes:
        lock_file (str): 锁文件路径
        timeout (float): 获取锁的超时时间（负值表示一直等待）
    '''
    def __init__(self, lock_file: str, timeout: float = -1) -> None:
        '''
        初始化文件锁

        Args:
            lock_file: 锁文件路径，必须以 '.lock' 结尾
            timeout: 获取锁的超时秒数，-1 表示无限等待

        Raises:
            AssertionError: 如果 lock_file 不以 '.lock' 结尾
        '''
        assert lock_file.endswith('.lock')
        super().__init__(lock_file, timeout)


def is_file_empty(file_path):
    '''
    检查文件是否为空

    读取文件内容，如果文件为空或只包含换行符则返回 True。

    Args:
        file_path (str): 文件路径

    Returns:
        bool: 文件为空返回 True，否则返回 False
    '''
    with open(file_path, 'r') as f:
        file_content = f.read()
    if file_content == '' or file_content == '\n':
        return True
    else:
        return False
