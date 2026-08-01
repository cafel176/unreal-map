"""
实验辅助工具（exp_helper.py）
=====================================
核心作用：提供实验运行过程中的基础设施辅助：
  1. 单例装饰器、变更检测（数据是否变化）
  2. SFTP 目录传输客户端（递归上传/下载目录，带忽略列表）
  3. SSH/SFTP 连接建立
  4. 实验日志上传到中央服务器

典型使用场景：
  - batch_exp.py 中通过 get_ssh_sftp 连接远程服务器，用 MySFTPClient.put_dir 上传代码
  - 训练结束后通过 upload_exp 将本地日志目录上传到 DataCentralServer 指定的中央服务器
"""
import paramiko, os, time
from UTIL.colorful import print亮紫, print亮靛
from UTIL.tensor_ops import __hash__

def singleton(cls):
    """
    单例装饰器：确保某个类全局只有一个实例。

    Args:
        cls: 被装饰的类

    Returns:
        inner: 包装函数，首次调用时创建实例，之后直接返回缓存实例
    """
    _instance = {}

    def inner(*args, **kwargs):
        if cls not in _instance:
            _instance[cls] = cls(*args, **kwargs)   # 首次调用创建实例
        return _instance[cls]                        # 之后返回缓存的实例
    
    return inner

class ChainVar(object):
    """链式变量（预留的数据容器类，存储链式函数及其关联对象）"""
    def __init__(self, chain_func, chained_with):
        self.chain_func = chain_func      # 链式调用的函数
        self.chained_with = chained_with  # 链式调用关联的对象

class DataCentralServer(object): # ADD_TO_CONF_SYSTEM //DO NOT remove this comment//
    """
    中央日志服务器配置（静态类属性）。
    由配置文件注入（通过注释标记被配置系统识别）。
    存储中央服务器的 SSH 登录信息：
        addr: 服务器地址（IP 或主机名）
        usr:  SSH 用户名
        pwd:  SSH 密码
    """
    addr = 'None'
    usr = 'None'
    pwd = 'None'


@singleton
class changed():
    """
    变更检测器（单例）。
    用于检测某个 key 对应的值是否发生了变化。

    Attributes:
        _storage (dict): 存储 {key: value_hash}

    Methods:
        check(value, key): 若 key 首次出现或值哈希变化，返回 True；否则返回 False
    """
    def __init__(self):
        self._storage = {}

    def check(self, value, key):
        """
        检查 value 自上次检查以来是否发生变化。

        Args:
            value: 要检测的值
            key:   存储键

        Returns:
            bool: True=值发生变化（或首次检测），False=值与上次相同
        """
        if key in self._storage:
            new_hash = __hash__(value)
            if self._storage[key] == new_hash:
                return False                  # 值未变化
            else:
                self._storage[key] = new_hash # 更新哈希
                return True                   # 值已变化
        else:
            self._storage[key] = __hash__(value)  # 首次记录
            return True


from stat import S_ISDIR

# great thank to skoll for sharing this at stackoverflow:
# https://stackoverflow.com/questions/4409502/directory-transfers-with-paramiko
class MySFTPClient(paramiko.SFTPClient):
    """
    扩展 paramiko.SFTPClient，增加目录级递归传输能力。
    参考自 stackoverflow 的 SFTPClient 目录传输实现。

    新增方法：
        put_dir:  递归上传目录
        get_dir:  递归下载目录
        mkdir:    增强版创建目录（支持忽略已存在）
        isfile:   判断远程路径是否为文件
    """

    def put_dir(self, source, target, ignore_list=[]):
        """
        递归上传整个目录到远程。

        Args:
            source: 本地源目录路径
            target: 远程目标目录路径（必须已存在）
            ignore_list: 需要忽略的目录/文件名列表（如缓存目录）

        递归逻辑：
            1. 遍历源目录所有项
            2. 命中 ignore_list 则跳过
            3. 文件 → put 上传；子目录 → 远程建目录后递归 put_dir
        """
        for item in os.listdir(source):
            if item in ignore_list: continue
            if os.path.isfile(os.path.join(source, item)):
                # 上传单个文件
                self.put(os.path.join(source, item), '%s/%s' % (target, item))
            else:
                # 递归上传子目录（先创建远程子目录）
                self.mkdir('%s/%s' % (target, item), ignore_existing=True)
                self.put_dir(os.path.join(source, item), '%s/%s' % (target, item), ignore_list)
    
    def isfile(self, path):
        """
        判断远程路径是否为文件（非目录）。

        Args:
            path: 远程路径

        Returns:
            bool: True=是文件或不存在，False=是目录
        """
        try:
            return not S_ISDIR(self.stat(path).st_mode)
        except IOError:
            # 路径不存在，按"是文件"处理（便于跳过下载）
            return True

    def get_dir(self, source, target, ignore_list=[]):
        """
        递归下载远程目录到本地。

        Args:
            source: 远程源目录路径
            target: 本地目标目录路径（必须已存在）
            ignore_list: 需要忽略的项列表

        递归逻辑：
            1. 遍历远程目录所有项
            2. 命中 ignore_list 则跳过
            3. 文件 → get 下载；子目录 → 本地建目录后递归 get_dir
        """
        for item in self.listdir(source):
            if item in ignore_list: continue
            if self.isfile(os.path.join(source, item).replace('\\','/')):
                # 下载单个文件（兼容 Windows 反斜杠路径）
                self.get(os.path.join(source, item).replace('\\','/'), '%s/%s' % (target, item))
            else:
                # 递归下载子目录（先创建本地子目录）
                if os.path.exists('%s/%s' % (target, item)):
                    print('local dir already exists:', '%s/%s' % (target, item))
                    continue
                os.mkdir('%s/%s' % (target, item))
                self.get_dir(os.path.join(source, item).replace('\\','/'), '%s/%s' % (target, item), ignore_list)

    def mkdir(self, path, mode=511, ignore_existing=False):
        """
        增强版创建目录：可忽略"已存在"错误。

        Args:
            path: 远程目录路径
            mode: 权限模式（默认 511）
            ignore_existing: True 时若目录已存在则静默忽略，否则抛出异常
        """
        try:
            super(MySFTPClient, self).mkdir(path, mode)
        except IOError as e:
            if e.__class__ == FileNotFoundError:
                raise                              # 真正的路径错误则重新抛出
            if ignore_existing:
                pass                                # 已存在则忽略
            else:
                raise                              # 否则重新抛出


def get_ssh_sftp(addr, usr, pwd):
    """
    建立 SSH + SFTP 双连接。

    Args:
        addr: 服务器地址，支持 'IP' 或 'IP:port' 格式
        usr:  SSH 用户名
        pwd:  SSH 密码

    Returns:
        ssh: paramiko.SSHClient，用于执行命令
        sftp: MySFTPClient，用于文件传输

    步骤：
        1. 创建 SSHClient，设置自动接受新主机密钥
        2. 加载本机 known_hosts
        3. 解析端口（默认 22）
        4. connect 建立连接
        5. 从传输层派生 SFTP 客户端
    """
    ssh = paramiko.SSHClient() 
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())                       # 自动接受新主机密钥
    ssh.load_host_keys(os.path.expanduser(os.path.join("~", ".ssh", "known_hosts"))) # 加载已知主机密钥
    port = 22
    if ':' in addr: addr, port = addr.split(':')                                    # 解析端口
    ssh.connect(addr, username=usr, password=pwd, port=port)
    sftp = MySFTPClient.from_transport(ssh.get_transport())                          # 派生 SFTP
    return ssh, sftp


def upload_exp(cfg): # shell it to catch error
    """
    上传实验日志到中央服务器（容错版）。
    捕获所有异常，静默失败（避免因上传失败中断训练）。

    Args:
        cfg: 全局配置对象，含 logdir/note/machine_info 等属性
    """
    try: upload_exp_(cfg)
    except: pass

def upload_exp_(cfg):
    """
    上传实验日志目录到中央服务器（实际实现）。

    Args:
        cfg: 全局配置对象（含 logdir/note/machine_info）

    步骤：
        1. 读取 DataCentralServer 的 SSH 配置（地址/用户名/密码）
        2. 校验配置是否已设置（若为 'None' 则返回）
        3. 连接中央服务器
        4. 在远程 active.log 追加一条实验记录（note + 时间 + 机器信息）
        5. 递归上传本地日志目录到远程 /home/<usr>/CenterHmp/<note>/
    """
    path = cfg.logdir                 # 本地日志目录
    name = cfg.note                   # 实验备注名
    try:
        addr = DataCentralServer.addr     # ssh ubuntu address
        usr = DataCentralServer.usr      # ubuntu user
        pwd = DataCentralServer.pwd      # ubuntu password
        assert addr != 'None' and (addr is not None)
        assert usr != 'None' and (usr is not None)
        assert pwd != 'None' and (pwd is not None)
    except:
        print('No experiment data central server is configured, 没有配置中央日志服务器')
        return
    remote_path = '/home/%s/CenterHmp/'%usr
    ssh = paramiko.SSHClient() 
    ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    ssh.load_host_keys(os.path.expanduser(os.path.join("~", ".ssh", "known_hosts")))
    ssh.connect(addr, username=usr, password=pwd)

    # Step 1: 向远程 active.log 追加实验记录
    put_str = '[%s] [%s] %s'%(cfg.note, time.strftime("%Y-%m-%d-%H:%M:%S", time.localtime()), str(cfg.machine_info).replace('\'',''))
    ssh.exec_command(command='echo -e "%s" >> %s/active.log'%(put_str, remote_path), timeout=1)

    # Step 2: 递归上传本地日志目录
    sftp = MySFTPClient.from_transport(ssh.get_transport())
    print亮紫('uploading results: %s --> %s'%(path, '%s/%s'%(remote_path, name)))
    sftp.mkdir(remote_path, ignore_existing=True)                              # 确保远程根目录存在
    sftp.mkdir('%s/%s'%(remote_path, name), ignore_existing=True)              # 确保实验目录存在
    sftp.put_dir(path, '%s/%s'%(remote_path, name))                            # 递归上传
    sftp.close()
    print亮紫('upload complete')
