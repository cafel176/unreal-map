"""
张量操作工具模块
===============================
提供丰富的张量/数组操作工具函数和装饰器，涵盖以下功能：

1. 类型转换装饰器（Args2tensor, Return2numpy 等）
2. 哈希计算函数（支持 numpy 和 torch 混合类型）
3. 张量变形工具（my_view, repeat_at, gather_righthand 等）
4. 距离矩阵计算
5. 独热编码生成
6. 统计和平衡采样
7. 角度计算与规约

本模块同时支持 numpy 和 torch，函数内部根据类型自动分派到对应的实现。
"""
import copy, json
import numpy as np
from functools import lru_cache

try:
    import torch
    import torch.nn.functional as F
except:
    print('warning, pytorch not installed!')
    print('警告, 没有安装pytorch, 所有pytorch相关函数不可用!')

    class torch():
        Tensor = Exception
from functools import wraps


class ConfigCache(object):
    '''
    全局配置缓存

    延迟读取 GlobalConfig 中的 CUDA 和设备配置（device, use_float64），
    只有在首次使用时才进行初始化，避免在导入阶段就产生循环依赖。

    Attributes:
        init (bool): 是否已初始化
        device_ (str): 设备标识（如 'cuda:0' 或 'cpu'）
        use_float64_ (bool): 是否使用 float64 精度
    '''
    def __init__(self) -> None:
        super().__init__()
        self.init = False

    def read_cfg(self):
        '''从 GlobalConfig 读取设备配置'''
        from config import GlobalConfig
        if GlobalConfig.cfg_ready:
            self.device_ = GlobalConfig.device
            self.use_float64_ = GlobalConfig.use_float64
            self.init = True

    @property
    def device(self):
        '''获取设备标识'''
        if not self.init:
            self.read_cfg()
        assert self.init, ('cuda_cfg not ready!')
        return self.device_

    @property
    def use_float64(self):
        '''获取浮点精度设置'''
        if not self.init:
            self.read_cfg()
        assert self.init, ('cuda_cfg not ready!')
        return self.use_float64_


cuda_cfg = ConfigCache()


def pt_inf():
    '''
    生成指定设备和精度下的无穷大张量

    根据配置的 float64/float32 精度和设备生成 torch.tensor(np.inf)。

    Returns:
        torch.Tensor: 标量无穷大张量
    '''
    pt_dtype = torch.float64 if cuda_cfg.use_float64 else torch.float32
    return torch.tensor(np.inf, dtype=pt_dtype, device=cuda_cfg.device)


def pt_nan():
    '''
    生成指定设备和精度下的 NaN 张量

    根据配置的 float64/float32 精度和设备生成 torch.tensor(np.nan)。

    Returns:
        torch.Tensor: 标量 NaN 张量
    '''
    pt_dtype = torch.float64 if cuda_cfg.use_float64 else torch.float32
    return torch.tensor(np.nan, dtype=pt_dtype, device=cuda_cfg.device)


def vis_mat(mat):
    '''
    可视化矩阵（归一化后显示为图像）

    将矩阵线性归一化到 [0, 1] 区间，然后使用 matplotlib 显示。

    Args:
        mat: 输入矩阵（numpy array）
    '''
    mat = mat.astype(np.float)
    mat = mat - mat.min()
    mat = mat / mat.max()
    import matplotlib.pyplot as plt

    imgplot = plt.imshow(mat)
    plt.xlabel("cols, 2rd dim")
    plt.ylabel("lines, 1st dim")
    plt.show()


def repeat_at(tensor, insert_dim, n_times, copy_mem=False):
    '''
    在指定维度位置重复张量（改进版的 torch.repeat / torch.expand）

    示例:
        x.shape = (4, 5, 6, 7); insert_dim = -1; n_times=666
        y = repeat_at(x, insert_dim, n_times)
        y.shape = (4, 5, 6, 7, 666)

        x.shape = (4, 5, 6, 7); insert_dim = +1; n_times=666
        y = repeat_at(x, insert_dim, n_times)
        y.shape = (4, 666, 5, 6, 7)

    Args:
        tensor: 输入张量（支持 torch.Tensor 和 numpy.ndarray）
        insert_dim: 插入并重复的维度位置（支持正负索引）
        n_times: 重复次数
        copy_mem: 是否复制内存（True 使用 repeat，False 使用 expand 视图）

    Returns:
        重复后的张量
    '''
    if not isinstance(tensor, torch.Tensor):
        return np_repeat_at(tensor, insert_dim, n_times)
    tensor = tensor.unsqueeze(insert_dim)
    shape = list(tensor.shape)
    assert shape[insert_dim] == 1
    shape[insert_dim] = n_times
    if copy_mem:
        tensor.repeat(*shape)
    return tensor.expand(*shape)


def np_repeat_at(array, insert_dim, n_times):
    '''
    repeat_at 的 numpy 版本

    Args:
        array: numpy 输入数组
        insert_dim: 插入并重复的维度位置
        n_times: 重复次数

    Returns:
        重复后的 numpy 数组
    '''
    array = np.expand_dims(array, insert_dim)
    return array.repeat(axis=insert_dim, repeats=n_times)


def copy_clone(x):
    '''
    智能克隆函数

    对具有 clone 方法的对象调用 clone()，具有 copy 方法的调用 copy()，
    否则使用深拷贝。

    Args:
        x: 任意对象

    Returns:
        克隆后的对象（None 输入返回 None）
    '''
    if x is None:
        return None
    return (
        x.clone()
        if hasattr(x, "clone")
        else x.copy()
        if hasattr(x, "copy")
        else copy.deepcopy(x)
    )


def my_view(x, shape):
    '''
    增强版的 view/reshape，支持用 0 表示"保持原始维度"

    在指定新形状时，如果某个维度设为 0，则该维度保持原始形状不变。
    如果在遇到 -1 之前遇到与原始形状不同的非零维度，则停止从前向后填充。

    详细示例见函数文档字符串。

    Args:
        x: 输入张量/数组
        shape: 目标形状列表（0 表示保持原维度，-1 表示自动推断）

    Returns:
        变形后的张量/数组
    '''
    # 从前向后填充，遇到 -1 或维度不匹配时停止
    for i, dim in enumerate(shape):
        if dim == 0:
            shape[i] = x.shape[i]
        elif dim == -1:
            break
        elif i >= len(x.shape):
            break
        elif dim != x.shape[i]:
            break
    # 从后向前填充
    for i in range(len(shape)):
        if i >= len(x.shape):
            break
        ni = -(i + 1)
        dim = shape[ni]
        if dim == 0:
            shape[ni] = x.shape[ni]
        elif dim == -1:
            break

    if isinstance(x, np.ndarray):
        return x.reshape(*shape)
    return x.view(*shape)


def add_onehot_id_at_last_dim(x):
    '''
    在最后维度拼接单位矩阵的独热编码

    增强原始特征，在最后两个维度上拼接单位矩阵，
    相当于为每个位置添加身份标识信息。

    Args:
        x: 输入张量/数组，形状 (..., n, d)，其中 n 是最后一维的"候选数"

    Returns:
        拼接后的张量/数组，形状 (..., n, d+n)
    '''
    if isinstance(x, np.ndarray):
        return np_add_onehot_id_at_last_dim(x)
    _hot_dim = x.shape[-2]
    _identity = torch.tile(torch.eye(_hot_dim, device=x.device), (*x.shape[:-2], 1, 1))
    return torch.cat((x, _identity), -1)


def np_add_onehot_id_at_last_dim(x):
    '''
    add_onehot_id_at_last_dim 的 numpy 版本
    '''
    _hot_dim = x.shape[-2]
    _identity = np.tile(np.eye(_hot_dim), (*x.shape[:-2], 1, 1))
    return np.concatenate((x, _identity), -1)


def add_onehot_id_at_last_dim_fixlen(x, fixlen, agent_ids):
    '''
    在最后维度拼接固定长度的独热编码

    与 add_onehot_id_at_last_dim 不同，这里可以手动控制输出的独热编码长度。

    Args:
        x: 输入张量，形状 (..., core_dim)
        fixlen: 固定的独热编码长度
        agent_ids: 智能体索引，用于选择独热编码的行

    Returns:
        拼接后的张量，形状 (..., core_dim + fixlen)
    '''
    if agent_ids is None:
        return add_onehot_id_at_last_dim(x)
    _identity = torch.eye(fixlen, device=x.device)[agent_ids]
    return torch.cat((x, _identity), -1)


def np_one_hot(x, n):
    '''
    numpy 版本的 one_hot 编码

    torch.nn.functional.one_hot 对应的 numpy 实现。

    示例:
        np_one_hot(np.array([4,2,3,1]), n=5) =>
        array([[0,0,0,0,1],
               [0,0,1,0,0],
               [0,0,0,1,0],
               [0,1,0,0,0]])

    Args:
        x: 整数索引数组
        n: 类别总数

    Returns:
        numpy 独热编码数组
    '''
    return np.eye(n)[x]


def add_obs_container_subject(container_emb, subject_emb, div):
    '''
    为主体和容器观测添加隶属关系编码

    对于主体（subject）：添加所属容器的独热编码
    对于容器（container）：添加其包含的所有主体的多热编码

    用于分层（Hierarchical）多智能体系统中的观测编码。

    Args:
        container_emb: 容器嵌入，形状 (n_container, emb_dim)
        subject_emb: 主体嵌入，形状 (n_subject, emb_dim)
        div: 分组信息，长度为 n_subject 的数组，表示每个主体所属的容器索引

    Returns:
        tuple: (container_out_emb, subject_out_emb) 编码后的容器和主体嵌入
    '''
    n_container = container_emb.shape[1]
    # 为主体添加所属容器信息的独热编码
    subject_belonging_info = np_one_hot(div, n_container)
    subject_out_emb = np.concatenate((subject_emb, subject_belonging_info), -1)
    # 为容器添加其包含的主体的多热编码
    container_multihot = np.concatenate(
        [np.expand_dims((div == nth_container).astype(np.long), 1)
         for nth_container in range(n_container)],
        1,
    )
    container_out_emb = np.concatenate((container_emb, container_multihot), -1)
    return container_out_emb, subject_out_emb


def MayGoWrong(f):
    '''
    装饰器：执行可能出错的函数，出错后重试一次

    用于那些偶尔会因不确定因素（如 CUDA 不确定性）而失败的代码。

    Args:
        f: 被装饰的函数

    Returns:
        wrapper 函数
    '''
    @wraps(f)
    def decorated(*args, **kwargs):
        try:
            return f(*args, **kwargs)
        except:
            print('going wrong!')
            return f(*args, **kwargs)
    return decorated


def dummy_decorator(f=None):
    '''
    空装饰器（无操作装饰器）

    可以带参数使用 @dummy_decorator() 也可以不带参数使用 @dummy_decorator。

    Args:
        f: 被装饰的函数（可选）

    Returns:
        wrapper 函数或装饰器本身
    '''
    if callable(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            return f(*args, **kwargs)
        return decorated
    else:
        def actual_decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                return func(*args, **kwargs)
            return wrapper
        return actual_decorator


def Args2tensor(f):
    '''
    装饰器：将所有参数中的 numpy 数组转为 torch.Tensor 并移到指定设备

    转换规则：
        - torch.Tensor: 移到配置设备
        - numpy.ndarray: 转换为 torch.Tensor 并移到配置设备
        - dict: 递归转换字典中的所有值
        - 其他类型: 保持不变

    Returns:
        装饰后的函数
    '''
    def _2tensor(x):
        if isinstance(x, torch.Tensor):
            return x.to(cuda_cfg.device)
        elif isinstance(x, np.ndarray):
            if (not cuda_cfg.use_float64) and x.dtype == np.float64:
                x = x.astype(np.float32)
            if cuda_cfg.use_float64 and x.dtype == np.float32:
                x = x.astype(np.float64)
            return torch.from_numpy(x).to(cuda_cfg.device)
        elif isinstance(x, dict):
            y = {}
            for key in x:
                y[key] = _2tensor(x[key])
            return y
        else:
            return x

    @wraps(f)
    def decorated(*args, **kwargs):
        for key in kwargs:
            kwargs[key] = _2tensor(kwargs[key])
        return f(*(_2tensor(arg) for arg in args), **kwargs)
    return decorated


def Return2numpy(f):
    '''
    装饰器：将函数的所有 torch.Tensor 返回值转为 numpy 数组

    转换规则：
        - None: 返回 None
        - 非 torch.Tensor: 保持不变
        - 需要梯度的 Tensor: 执行 detach().cpu().numpy()
        - 不需要梯度的 Tensor: 直接 cpu().numpy()

    Returns:
        装饰后的函数
    '''
    def _2cpu2numpy(x):
        return (
            None
            if x is None
            else x
            if not isinstance(x, torch.Tensor)
            else x.detach().cpu().numpy()
            if x.requires_grad
            else x.cpu().numpy()
        )

    @wraps(f)
    def decorated(*args, **kwargs):
        ret_tuple = f(*args, **kwargs)
        if isinstance(ret_tuple, tuple):
            return (_2cpu2numpy(ret) for ret in ret_tuple)
        else:
            return _2cpu2numpy(ret_tuple)
    return decorated


def Args2tensor_Return2numpy(f):
    '''
    组合装饰器：输入转为 Tensor，输出转为 numpy

    将 Args2tensor 和 Return2numpy 的功能合并为一个装饰器，
    方便需要 GPU 计算但希望保持 numpy 接口的函数使用。

    Returns:
        装饰后的函数
    '''
    def _2tensor(x):
        if isinstance(x, torch.Tensor):
            return x.to(cuda_cfg.device)
        elif isinstance(x, np.ndarray) and x.dtype != 'object':
            if (not cuda_cfg.use_float64) and x.dtype == np.float64:
                x = x.astype(np.float32)
            if cuda_cfg.use_float64 and x.dtype == np.float32:
                x = x.astype(np.float64)
            return torch.from_numpy(x).to(cuda_cfg.device)
        elif isinstance(x, dict):
            y = {}
            for key in x:
                y[key] = _2tensor(x[key])
            return y
        else:
            return x

    def _2cpu2numpy(x):
        return (
            None
            if x is None
            else x
            if not isinstance(x, torch.Tensor)
            else x.detach().cpu().numpy()
            if x.requires_grad
            else x.cpu().numpy()
        )

    @wraps(f)
    def decorated(*args, **kwargs):
        for key in kwargs:
            kwargs[key] = _2tensor(kwargs[key])
        ret_tuple = f(*(_2tensor(arg) for arg in args), **kwargs)
        if not isinstance(ret_tuple, tuple):
            return _2cpu2numpy(ret_tuple)
        return (_2cpu2numpy(ret) for ret in ret_tuple)
    return decorated


def _2cpu2numpy(x):
    '''
    将 torch.Tensor 转为 CPU 上的 numpy 数组

    Args:
        x: 任意输入

    Returns:
        numpy 数组或原始输入
    '''
    return (
        None
        if x is None
        else x
        if not isinstance(x, torch.Tensor)
        else x.detach().cpu().numpy()
        if x.requires_grad
        else x.cpu().numpy()
    )


def _2tensor(x):
    '''
    将 numpy 数组转为 torch.Tensor 并移到指定设备

    Args:
        x: 任意输入

    Returns:
        torch.Tensor 或原始输入
    '''
    if isinstance(x, torch.Tensor):
        return x.to(cuda_cfg.device)
    elif isinstance(x, np.ndarray):
        if (not cuda_cfg.use_float64) and x.dtype == np.float64:
            x = x.astype(np.float32)
        if cuda_cfg.use_float64 and x.dtype == np.float32:
            x = x.astype(np.float64)
        return torch.from_numpy(x).to(cuda_cfg.device)
    elif isinstance(x, dict):
        y = {}
        for key in x:
            y[key] = _2tensor(x[key])
        return y
    elif isinstance(x, torch.nn.Module):
        x.to(cuda_cfg.device)
        return x
    else:
        return x


def pad_vec_array(arr_list, max_len):
    '''
    堆叠长度不等的数组，空缺处用 NaN 填充

    Args:
        arr_list (list[np.ndarray]): 长度不等的数组列表
        max_len (int): 填充后的最大长度

    Returns:
        np.ndarray: 形状为 (len(arr_list), max_len) 的数组
    '''
    res = np.zeros(shape=(len(arr_list), max_len), dtype=np.double) + np.nan
    for i in range(len(arr_list)):
        if arr_list[i] is None:
            continue
        res[i, : len(arr_list[i])] = arr_list[i]
    return res


def one_hot_with_nan_np(tensr, num_classes):
    '''
    numpy 版本：处理包含 NaN 的独热编码

    NaN 值的行会被编码为全零向量。

    Args:
        tensr: 包含 NaN 的输入数组
        num_classes: 类别总数

    Returns:
        独热编码数组，形状 (..., num_classes)
    '''
    tensr = tensr.copy()
    tensr[np.isnan(tensr)] = num_classes
    Res_1MoreCol = np_one_hot(tensr.astype(np.long), num_classes + 1)
    return Res_1MoreCol[..., :-1]


def one_hot_with_nan(tensr, num_classes):
    '''
    处理包含 NaN 值的独热编码（支持 torch 和 numpy）

    NaN 值会被特殊处理为额外的类别，然后移除该类别列，从而 NaN 对应全零向量。

    Args:
        tensr: 包含 NaN 的输入张量/数组
        num_classes: 类别总数

    Returns:
        独热编码张量/数组，NaN 位置为全零
    '''
    if isinstance(tensr, np.ndarray):
        return one_hot_with_nan_np(tensr, num_classes)
    tensr = tensr.clone()
    tensr[torch.isnan(tensr)] = num_classes
    Res_1MoreCol = F.one_hot(tensr.long(), num_classes + 1)
    return Res_1MoreCol[..., :-1]


def scatter_with_nan(tensr, num_classes, out_type="binary"):
    '''
    沿倒数第二维对含 NaN 的独热编码进行累加

    将独热编码在倒数第二维上求和，NaN 对应全零向量。

    Args:
        tensr: 输入张量，形状 (..., n, 1)
        num_classes: 类别总数
        out_type: 输出类型，"binary" 返回整数计数，"bool" 返回布尔值

    Returns:
        累加后的张量
    '''
    res = one_hot_with_nan(tensr, num_classes)
    res = res.sum(-2)
    if out_type == "bool":
        res = res != 0
    return res


def process_space(space):
    '''
    [已弃用] 处理环境空间定义

    将 StarCraft 等环境的空间定义从字符串格式转换为统一字典格式。
    当前已不再使用。

    Args:
        space (dict): 原始空间定义

    Returns:
        dict: 处理后的空间定义
    '''
    if not ("Box" in space["obs_space"] or "Discrete" in space["act_space"]):
        return space
    import re
    obs_dim = int(
        re.findall(
            re.compile(r"Box[(]-inf, inf, [(](.*?)[,)]", re.S), space["obs_space"]
        )[0]
    )
    space_ = {}
    space_["obs_space"] = {}
    space_["act_space"] = {}
    space_["obs_space"]["state_shape"] = 8
    space_["obs_space"]["obs_shape"] = obs_dim
    space_["act_space"]["n_actions"] = 8
    space_["obs_space"] = str(space_["obs_space"])
    space_["act_space"] = str(space_["act_space"])
    return space_


class Policy_shift_observer(object):
    '''
    [已弃用] 策略偏移观察器

    用于观察多智能体系统中动作分布的变化趋势。
    记录每个动作的计数和频率，并计算指数移动平均。
    当前已不再使用。
    '''
    def __init__(self, act_range, act_num):
        self.act_range = act_range        # 动作取值个数
        self.act_num = act_num             # 动作维度数
        self.act_cnt_array = np.zeros(shape=(act_num, act_range))
        self.rate = None
        self.rate_history = None

    def new_sample(self, act):
        '''记录新的动作样本并更新统计'''
        act_rec = act.shape[0]
        for act_index in range(self.act_num):
            for act_nth in range(self.act_range):
                self.act_cnt_array[act_index, act_nth] = torch.sum(
                    (act[:, act_index] == act_nth).long()
                )
        self.rate = self.act_cnt_array / act_rec
        if self.rate_history is None:
            self.rate_history = self.rate
        else:
            self.rate_history = self.rate_history * 0.9 + self.rate * 0.1
        print("rate", self.rate)


def __hash__(x):
    '''
    获取任意数组/对象的哈希值（MD5）

    兼容 numpy.array 和 torch.Tensor，对数据内容进行 MD5 哈希。

    Args:
        x: 输入对象（支持 Tensor、ndarray、字符串等）

    Returns:
        str: MD5 哈希字符串
    '''
    import hashlib
    md5 = hashlib.md5()
    if hasattr(x, "cpu"):
        md5.update(x.detach().cpu().numpy().data.tobytes())
        return md5.hexdigest()
    elif hasattr(x, "numpy"):
        md5.update(x.numpy().data.tobytes())
        return md5.hexdigest()
    elif hasattr(x, "data"):
        md5.update(x.data.tobytes())
        return md5.hexdigest()
    else:
        try:
            md5.update(x.encode("utf-8"))
            return md5.hexdigest()
        except:
            return str(x)


def __hashm__(*args):
    '''
    对多个参数的联合哈希

    将所有参数的二进制数据依次输入 MD5 并计算最终哈希值。

    Args:
        *args: 任意数量的可哈希对象

    Returns:
        str: MD5 哈希字符串
    '''
    import hashlib
    md5 = hashlib.md5()
    for arg in args:
        x = arg
        if hasattr(x, "cpu"):
            md5.update(x.detach().cpu().numpy().data.tobytes())
        elif hasattr(x, "numpy"):
            md5.update(x.numpy().data.tobytes())
        elif hasattr(x, "data"):
            md5.update(x.data.tobytes())
        else:
            try:
                md5.update(x.encode("utf-8"))
            except:
                md5.update(str(x).encode("utf-8"))
    return md5.hexdigest()


def __hashn__(generator):
    '''
    对 PyTorch 模型的参数进行哈希

    遍历模型的所有参数，将其二进制数据输入 MD5，得到模型参数的唯一标识。

    示例:
        __hashn__(mlp_module.parameters())

    Args:
        generator: PyTorch 模型的 parameters() 生成器

    Returns:
        str: MD5 哈希字符串
    '''
    import hashlib
    md5 = hashlib.md5()
    for arg in generator:
        x = arg.data
        if hasattr(x, "cpu"):
            md5.update(x.detach().cpu().numpy().data.tobytes())
        elif hasattr(x, "numpy"):
            md5.update(x.numpy().data.tobytes())
        elif hasattr(x, "data"):
            md5.update(x.data.tobytes())
        else:
            try:
                md5.update(x.encode("utf-8"))
            except:
                md5.update(str(x).encode("utf-8"))
    return md5.hexdigest()


def np_softmax(x, axis=None):
    '''
    numpy 版本的 softmax

    在对数空间中进行计算以保证数值稳定性。

    Args:
        x: 输入数组
        axis: 计算 softmax 的轴

    Returns:
        softmax 后的数组
    '''
    return np.exp(x - logsumexp(x, axis=axis, keepdims=True))


def logsumexp(a, axis=None, keepdims=False, return_sign=False):
    '''
    numpy 版本的 logsumexp

    数值稳定的 log(sum(exp)) 计算。

    Args:
        a: 输入数组
        axis: 计算的轴
        keepdims: 是否保持维度
        return_sign: 是否同时返回符号

    Returns:
        log-sum-exp 的结果，如果 return_sign=True 则返回 (结果, 符号) 元组
    '''
    a_max = np.amax(a, axis=axis, keepdims=True)
    if a_max.ndim > 0:
        a_max[~np.isfinite(a_max)] = 0
    elif not np.isfinite(a_max):
        a_max = 0
    tmp = np.exp(a - a_max)
    with np.errstate(divide="ignore"):
        s = np.sum(tmp, axis=axis, keepdims=keepdims)
        if return_sign:
            sgn = np.sign(s)
            s *= sgn
        out = np.log(s)
    if not keepdims:
        a_max = np.squeeze(a_max, axis=axis)
    out += a_max
    if return_sign:
        return out, sgn
    else:
        return out


def sample_balance(x, y, n_class, weight=None):
    '''
    在有限的不均衡多标签数据集中按预设比例采样

    根据各类别的权重比例，从每个类别中取出尽可能多的样本，
    使得采样后的类别分布与权重比例一致。

    Args:
        x: 输入特征张量
        y: 标签张量
        n_class: 类别总数
        weight: 各类别的预设权重（默认均匀权重）

    Returns:
        tuple: (采样后的特征, 采样后的标签)
    '''
    if weight is None:
        weight = torch.ones(n_class, device=x.device)
    else:
        weight = torch.Tensor(weight).to(x.device)
    n_instance = torch.zeros(n_class, device=x.device)
    indices = [None] * n_class
    for i in range(n_class):
        indices[i] = torch.where(y == i)[0]
        n_instance[i] = len(indices[i])
    ratio = n_instance / weight
    bottle_neck = torch.argmin(n_instance / weight)
    r = ratio[bottle_neck]
    n_sample = (r * weight).long()
    new_indices = [indices[i][torch.randperm(n_sample[i])] for i in range(n_class)]
    new_indices_ = torch.cat(new_indices)
    assert len(new_indices_) == sum(n_sample)
    return x[new_indices_], y[new_indices_]


def gather_righthand(src, index, check=True):
    '''
    沿右手边维度进行 gather 操作

    将 index 视为在 src 的倒数第 index.dim() 维上的索引，
    该维度及左侧维度需要与 src 匹配，右侧所有维度被完整保留。

    示例:
        src.shape   = (64, 16, 8, 88, 888)
        index.shape = (64, 5)
        >> res = gather_righthand(src, index)
        res.shape   = (64, 5, 8, 88, 888)

    Args:
        src: 源张量
        index: 索引张量
        check: 是否进行维度检查

    Returns:
        按索引 gather 后的张量
    '''
    if not isinstance(src, torch.Tensor):
        return np_gather_righthand(src, index, check)
    index = index.long()
    i_dim = index.dim()
    s_dim = src.dim()
    t_dim = i_dim - 1
    if check:
        assert s_dim >= i_dim
        assert index.max() <= src.shape[t_dim] - 1
        if index.max() != src.shape[t_dim] - 1:
            print("[gather_righthand] warning, index max value does not match src target dim")
        assert (
            src.shape[t_dim] != index.shape[t_dim]
        ), "Do you really want to select %d item out of %d?? If so, please set check=False." % (
            index.shape[t_dim], src.shape[t_dim]
        )
        for d in range(0, t_dim):
            assert src.shape[d] == index.shape[d]
    index_new_shape = list(src.shape)
    index_new_shape[t_dim] = index.shape[t_dim]
    for _ in range(i_dim, s_dim):
        index = index.unsqueeze(-1)
    index_expand = index.expand(index_new_shape)
    return torch.gather(src, dim=t_dim, index=index_expand)


def np_gather_righthand(src, index, check=True):
    '''
    gather_righthand 的 numpy 版本
    '''
    index = index.astype(np.int64)
    dim = lambda x: len(x.shape)
    i_dim = dim(index)
    s_dim = dim(src)
    t_dim = i_dim - 1
    if check:
        assert s_dim >= i_dim
        assert index.max() <= src.shape[t_dim] - 1, (
            "\tindex.max()=", index.max(), "\tsrc.shape[t_dim]-1=", src.shape[t_dim] - 1
        )
        if index.max() != src.shape[t_dim] - 1:
            print("[gather_righthand] warning, index max value does not match src target dim")
        assert (
            src.shape[t_dim] != index.shape[t_dim]
        ), "you really want to select %d item out of %d?" % (
            index.shape[t_dim], src.shape[t_dim]
        )
        for d in range(0, t_dim):
            assert src.shape[d] == index.shape[d]
    tile_shape = np.array(src.shape)
    tile_shape[: (t_dim + 1)] = 1
    for _ in range(i_dim, s_dim):
        index = np.expand_dims(index, -1)
    index_expand = np.tile(index, tile_shape)
    return np.take_along_axis(arr=src, indices=index_expand, axis=t_dim)


def scatter_righthand(scatter_into, src, index, check=True):
    '''
    gather_righthand 的逆操作

    将 src 的值按 index 散回到 scatter_into 张量中。

    Args:
        scatter_into: 目标张量（被散入）
        src: 源张量
        index: 索引张量
        check: 是否检查

    Returns:
        散回后的张量
    '''
    index = index.long()
    i_dim = index.dim()
    s_dim = src.dim()
    t_dim = i_dim - 1
    index_new_shape = list(src.shape)
    index_new_shape[t_dim] = index.shape[t_dim]
    for _ in range(i_dim, s_dim):
        index = index.unsqueeze(-1)
    index_expand = index.expand(index_new_shape)
    return scatter_into.scatter(t_dim, index_expand, src)


def distance_mat_between(A, B):
    '''
    计算两组位置向量之间的距离矩阵

    示例:
        A = np.array([[0,0], [1,1]])
        B = np.array([[0,-1], [1,0], [0,1]])
        distance_mat_between(A, B) =>
        [[1, 1, 1], [sqrt(5), 1, 1]]    形状 (2, 3)

    Args:
        A: 第一组位置向量，形状 (..., n_a, d)
        B: 第二组位置向量，形状 (..., n_b, d)

    Returns:
        距离矩阵，形状 (..., n_a, n_b)
    '''
    n_subject_a = A.shape[-2]
    n_subject_b = B.shape[-2]
    A = np.repeat(np.expand_dims(A, -2), n_subject_b, axis=-2)
    B = np.repeat(np.expand_dims(B, -2), n_subject_a, axis=-2)
    B = np.swapaxes(B, -2, -3)
    dis = A - B
    dis = np.linalg.norm(dis, axis=-1)
    return dis


def distance_matrix(A):
    '''
    计算一组位置向量内的两两距离矩阵

    Args:
        A: 位置向量数组，形状 (..., n, d)

    Returns:
        距离矩阵，形状 (..., n, n)
    '''
    n_subject = A.shape[-2]
    A = np.repeat(np.expand_dims(A, -2), n_subject, axis=-2)
    At = np.swapaxes(A, -2, -3)
    dis = At - A
    dis = np.linalg.norm(dis, axis=-1)
    return dis


def delta_matrix(A):
    '''
    计算一组位置向量内的两两差值矩阵

    与 distance_matrix 不同，返回的是向量差（带方向），而非标量距离。

    Args:
        A: 位置向量数组，形状 (..., n, d)

    Returns:
        差值矩阵，形状 (..., n, n, d)
    '''
    n_subject = A.shape[-2]
    A = np.repeat(np.expand_dims(A, -2), n_subject, axis=-2)
    At = np.swapaxes(A, -2, -3)
    delta = At - A
    return delta


def np_normalize_last_dim(mat):
    '''
    对最后一维进行 L2 归一化

    Args:
        mat: 输入数组

    Returns:
        归一化后的数组
    '''
    return mat / np.expand_dims(np.linalg.norm(mat, axis=-1) + 1e-16, axis=-1)


def dir2rad_old(delta_pos):
    '''
    [旧版] 将位移向量转换为弧度角（使用复数方法）

    Args:
        delta_pos: 位移向量，形状 (..., 2)

    Returns:
        弧度角数组
    '''
    result = np.empty(delta_pos.shape[:-1], dtype=complex)
    result.real = delta_pos[..., 0]
    result.imag = delta_pos[..., 1]
    rad_angle = np.angle(result)
    return rad_angle


def dir2rad(delta_pos):
    '''
    将位移向量转换为弧度角（使用 arctan2）

    支持任意维度的批量输入。

    Args:
        delta_pos: 位移向量，形状 (..., 2)

    Returns:
        弧度角数组，范围 (-π, π]
    '''
    return np.arctan2(delta_pos[..., 1], delta_pos[..., 0])


def dir3d_rad(delta_pos):
    '''
    将 3D 位移向量转换为球坐标系下的两个弧度角

    Args:
        delta_pos: 3D 位移向量，形状 (..., 3)

    Returns:
        两个弧度角，形状 (..., 2)，分别为方位角和俯仰角
    '''
    assert delta_pos.shape[-1] == 3
    xy = delta_pos[..., :2]
    r1 = dir2rad(xy)                    # 方位角（xy 平面）
    xy_norm = np.linalg.norm(xy, axis=-1)
    r2 = dir2rad(np.stack((xy_norm, delta_pos[..., 2]), -1))  # 俯仰角
    return np.stack((r1, r2), axis=-1)


def reg_deg(deg):
    '''
    将角度规约到 (-180, 180] 范围

    Args:
        deg: 角度值（度）

    Returns:
        规约后的角度（度）
    '''
    return (deg + 180) % 360 - 180


def reg_deg_at(rad, ref):
    '''
    将角度规约到以 ref 为参考的 (-180, 180] 范围

    用于使角度值在比较时保持一致。

    Args:
        rad: 待规约的角度
        ref: 参考角度

    Returns:
        规约后的角度
    '''
    return reg_deg(rad - ref) + ref


def reg_rad(rad):
    '''
    将弧度规约到 (-π, π] 范围

    Args:
        rad: 弧度值

    Returns:
        规约后的弧度值
    '''
    return (rad + np.pi) % (2 * np.pi) - np.pi


def reg_rad_at(rad, ref):
    '''
    将弧度规约到以 ref 为参考的范围

    Args:
        rad: 待规约的弧度
        ref: 参考弧度

    Returns:
        规约后的弧度
    '''
    return reg_rad(rad - ref) + ref


def avg_rad(rad1, rad2):
    '''
    计算两个弧度的平均值（正确处理角度环绕）

    Args:
        rad1: 第一个弧度
        rad2: 第二个弧度

    Returns:
        平均弧度
    '''
    return reg_rad_at(rad1, rad2) / 2 + rad2 / 2


def zeros_like_except_dim(array, except_dim, n):
    '''
    创建形状与输入相同但指定维度大小不同的零张量

    Args:
        array: 参考张量
        except_dim: 需要改变大小的维度
        n: 该维度的新大小

    Returns:
        指定形状的零张量
    '''
    shape_ = list(array.shape)
    shape_[except_dim] = n
    return torch.zeros(size=shape_, device=array.device, dtype=array.dtype)


def pad_at_dim(array, dim, n):
    '''
    在指定维度上填充张量到指定大小

    Args:
        array: 输入张量
        dim: 需要填充的维度
        n: 目标大小

    Returns:
        填充后的张量
    '''
    extra_n = n - array.shape[dim]
    padding = zeros_like_except_dim(array, except_dim=dim, n=extra_n)
    return torch.cat((array, padding), axis=dim)


def stack_vec_with_padding(arr_list):
    '''
    堆叠长度不等的列表数组，较短的以 0 填充

    Args:
        arr_list: 列表数组

    Returns:
        填充后的二维数组
    '''
    _len = [arr.len() for arr in arr_list]
    max_len = max(_len)
    n_subject = arr_list.len()
    dtype = arr_list[0].dtype
    arr_np = np.zeros(shape=(n_subject, max_len), dtype=dtype)
    for i, arr in enumerate(arr_list):
        arr_np[i, :_len[i]] = arr
    return arr_np


def objdump(obj):
    '''
    将对象序列化到临时文件

    Args:
        obj: 任意可序列化的 Python 对象
    '''
    import pickle
    with open('objdump.tmp', 'wb+') as f:
        pickle.dump(obj, f)


def objload():
    '''
    从临时文件反序列化对象

    Returns:
        反序列化后的对象，文件不存在则返回 None
    '''
    import pickle, os
    if not os.path.exists('objdump.tmp'):
        return
    with open('objdump.tmp', 'rb') as f:
        return pickle.load(f)


def stack_padding(l, padding=np.nan):
    '''
    堆叠形状不同的数组，空缺处以指定值填充

    Args:
        l: 数组列表
        padding: 填充值，默认 NaN

    Returns:
        填充对齐后的数组
    '''
    max_len = max([t.shape[0] for t in l])
    shape_desired = (len(l), max_len, *(l[0].shape[1:]))
    target = np.zeros(shape=shape_desired, dtype=float) + padding
    for i in range(len(l)):
        target[i, :len(l[i])] = l[i]
    return target


def n_item(tensor):
    '''
    计算张量的元素总数（各维度乘积）

    Args:
        tensor: 输入张量

    Returns:
        int: 元素总数
    '''
    n = 1
    for d in tensor.shape:
        n = n * d
    return n


def cat_last_dim(tensor, cat):
    '''
    在最后一个维度上拼接，自动广播

    Args:
        tensor: 主张量
        cat: 待拼接的张量（自动广播到主张量其他维度）

    Returns:
        拼接后的张量
    '''
    assert tensor.shape[-1] >= cat.shape[-1]
    for i, s in enumerate(tensor.shape[:-1]):
        if s != cat.shape[i]:
            cat = repeat_at(cat, i, s)
    cat = tensor[..., :cat.shape[-1]] * 0 + cat
    return torch.cat((tensor, cat), -1)


def arrange_id(N_AGENT_EACH_TEAM):
    '''
    根据每队智能体数量分配全局 ID 范围

    示例:
        N_AGENT_EACH_TEAM = [25, 25]
        >> arrange_id([25, 25])
        [range(0, 25), range(25, 50)]

    Args:
        N_AGENT_EACH_TEAM: 每队的智能体数量列表

    Returns:
        list[range]: 每队智能体的全局 ID 范围
    '''
    AGENT_ID_EACH_TEAM_cv = []
    begin = 0
    for _, n in enumerate(N_AGENT_EACH_TEAM):
        b = begin
        s = begin + n
        AGENT_ID_EACH_TEAM_cv.append(range(b, s))
        begin = s
    return AGENT_ID_EACH_TEAM_cv


def get_binary(n: int, n_bits: int, dtype=np.float32):
    '''
    将整数转换为二进制数组

    示例:
        >> get_binary(3, 8)
        np.array([1, 1, 0, 0, 0, 0, 0, 0])

    Args:
        n: 待转换的整数
        n_bits: 输出位数
        dtype: 输出数组的类型

    Returns:
        二进制数组
    '''
    arr = np.zeros(n_bits, dtype=dtype)
    pointer = 0
    while True:
        arr[pointer] = int(n % 2 == 1)
        n = n >> 1
        pointer += 1
        if n == 0:
            break
    return arr


def get_binary_n_rows(n_row, n_bit=8, dtype=np.float32):
    '''
    生成多行的二进制编码矩阵

    示例:
        >> get_binary_n_rows(3, 8)
        array([[0., 0., 0., 0., 0., 0., 0., 0.],
               [1., 0., 0., 0., 0., 0., 0., 0.],
               [0., 1., 0., 0., 0., 0., 0., 0.]])

    Args:
        n_row: 行数
        n_bit: 二进制位数
        dtype: 输出类型

    Returns:
        二进制编码矩阵，形状 (n_row, n_bit)
    '''
    n_int = np.arange(n_row)
    arr = np.zeros((n_row, n_bit), dtype=dtype)
    for i in range(n_bit):
        arr[:, i] = (n_int % 2 == 1).astype(int)
        n_int = n_int / 2
        n_int = n_int.astype(np.int8)
    return arr
