"""
配置文件加载与参数管理模块
===============================
本模块负责从JSON配置文件加载实验参数，并将其注入到代码中的配置类（Config Class）。
支持链式变量（ChainVar）、参数备份、实验日志路径检查、以及机器信息注册等功能。

核心流程:
    1. prepare_args() - 主入口，解析命令行参数，读取JSON配置文件
    2. load_config_via_json() - 遍历JSON配置的各个分组，逐一注入
    3. override_config_file() - 将配置项注入到指定的配置类中
    4. secure_chained_vars() - 处理链式依赖变量（如线程数联动影响测试间隔）
"""
import argparse, os, time, func_timeout
from ast import Global
from shutil import copyfile, copytree, ignore_patterns, rmtree
from .colorful import *
from .data_struct import remove_prefix, remove_suffix


class ChainVar(object):
    '''
    链式变量类

    用于描述配置项之间的链式依赖关系。
    例如：当环境中的智能体数量（n_agents）改变时，测试回合间隔（test_episode_interval）
    可能需要按比例调整，这种联动关系通过 ChainVar 表达。

    Attributes:
        chain_func (callable): 链式关系计算函数，接收 chained_with 中指定的变量值作为参数
        chained_with (list): 依赖的配置项名称列表
    '''
    def __init__(self, chain_func, chained_with):
        self.chain_func = chain_func      # e.g. lambda n_agents: n_agents * 100
        self.chained_with = chained_with  # e.g. ['n_agents']


# ChainVar 关系的键名必须以 '_cv' 或 '_CV' 结尾
def is_chained_key(key):
    '''
    判断一个配置键名是否为链式变量键

    ChainVar 在配置类中以特殊键名存储，必须以后缀 '_cv' 或 '_CV' 结尾。
    例如: test_interval_cv 表示 test_interval 是链式变量。

    Args:
        key: 配置键名

    Returns:
        tuple: (is_chain, original_key)
            - is_chain (bool): 是否为链式变量键
            - original_key (str): 去掉后缀后的原始键名
    '''
    if key.endswith('_cv'):
        return True, remove_suffix(key, '_cv')
    elif key.endswith('_CV'):
        return True, remove_suffix(key, '_CV')
    else:
        return False, key


def prepare_args(vb=True):
    '''
    配置加载主函数

    整个实验配置加载的入口，执行流程：
        1. 解析命令行参数（主要是 -c 指定配置文件路径）
        2. 读取JSON配置文件
        3. 准备算法临时文件夹（如果存在TEMP算法）
        4. 将JSON中的配置注入到各配置类
        5. 检查实验日志路径是否已存在，防止覆盖
        6. 创建日志目录，备份关键文件
        7. 注册机器信息（IP、UUID等）

    Args:
        vb (bool): 是否打印详细信息（verbose）

    Returns:
        config.GlobalConfig: 加载完成后的全局配置对象
    '''
    if vb:
        prepare_tmp_folder()
    parser = argparse.ArgumentParser(description='HMP')
    parser.add_argument('-c', '--cfg', help='Path of the configuration file')
    parser.add_argument('-s', '--skip', action='store_true', help='skip logdir check')
    args, unknown = parser.parse_known_args()
    load_via_json = (hasattr(args, 'cfg') and args.cfg is not None)
    assert load_via_json
    skip_logdir_check = (hasattr(args, 'skip') and (args.skip is not None) and args.skip) or (not vb)

    if len(unknown) > 0 and vb:
        print亮红('Warning! In json setting mode, %s is ignored' % str(unknown))

    import commentjson as json
    if vb:
        print亮绿('reading configuration at', args.cfg)
    with open(args.cfg, encoding='utf8') as f:
        json_data = json.load(f)

    if vb:
        prepare_alg_tmp_folder(json_data)
    load_config_via_json(json_data, vb)

    from config import GlobalConfig as cfg

    # 检查日志路径冲突，必要时修改实验备注名（note）
    note_name_overide = None
    if not skip_logdir_check:
        note_name_overide = check_experiment_log_path(cfg.logdir)
        if note_name_overide is not None:
            override_config_file('config.py->GlobalConfig', {'note': note_name_overide}, vb)

    # 创建日志目录
    if not os.path.exists(cfg.logdir):
        os.makedirs(cfg.logdir)

    # 备份关键实验文件
    if (not cfg.recall_previous_session) and vb:
        copyfile(args.cfg, '%s/experiment.jsonc' % cfg.logdir)
        if not os.path.exists('%s/raw_exp.jsonc' % cfg.logdir):
            copyfile(args.cfg, '%s/raw_exp.jsonc' % cfg.logdir)
        backup_files(cfg.backup_files, cfg.logdir, args.cfg)
        cfg.machine_info = register_machine_info(cfg.logdir)

    # 标记配置已就绪
    cfg.cfg_ready = True
    return cfg


def load_config_via_json(json_data, vb):
    '''
    解析JSON配置数据并注入到对应配置类

    JSON配置文件的顶层键为配置组标识，格式为 "文件名->类名"，
    例如: "config.py->GlobalConfig" 表示注入到 config.py 中的 GlobalConfig 类。

    Args:
        json_data (dict): 从JSON文件加载的完整配置数据
        vb (bool): 是否打印详细信息
    '''
    for cfg_group in json_data:
        if cfg_group == 'config.py->GlobalConfig':
            random_seed_warning(json_data[cfg_group])
        dependency = override_config_file(cfg_group, json_data[cfg_group], vb)
        if dependency is not None:
            for dep in dependency:
                assert any([dep in k for k in json_data.keys()]), \
                    'Arg check failure, There is something missing!'
    check_config_relevence(json_data)


def override_config_file(cfg_group, new_cfg, vb):
    '''
    将JSON中的配置项注入到指定的配置类

    解析 "文件名->类名" 格式的配置组标识，导入对应的Python模块，
    获取配置类，然后逐个设置属性值。

    Args:
        cfg_group (str): 配置组标识，格式 "file.py->ClassName"
        new_cfg (dict): 新的配置值字典
        vb (bool): 是否打印详细信息

    Returns:
        list or None: 如果配置中包含 TEAM_NAMES，返回其引用的配置组列表
    '''
    import importlib
    assert '->' in cfg_group
    str_pro = '------------- %s -------------' % cfg_group
    if vb:
        print绿(str_pro)
    file_, class_ = cfg_group.split('->')
    if '.py' in file_:
        # Python 3.9+ 可使用 removesuffix，此处手动处理
        if file_.endswith('.py'):
            file_ = file_[:-3]
    default_configs = getattr(importlib.import_module(file_), class_)
    for key in new_cfg:
        if new_cfg[key] is None:
            continue
        my_setattr(conf_class=default_configs, key=key, new_value=new_cfg[key], vb=vb)
    altered_cv = secure_chained_vars(default_configs, new_cfg, vb)
    if vb:
        print绿(''.join(['-'] * len(str_pro)))
        arg_summary(default_configs, new_cfg, altered_cv)
        print绿(''.join(['-'] * len(str_pro)), '\n\n\n')
    if 'TEAM_NAMES' in new_cfg:
        return [item.split('->')[0] for item in new_cfg['TEAM_NAMES']
                if not item.startswith('TEMP')]
    return None


def secure_chained_vars(default_cfg, new_cfg, vb):
    '''
    安全处理链式变量

    当用户修改了链式变量的依赖项时，自动重新计算并更新链式变量的值。
    例如，用户修改了 n_agents，则自动重新计算与该参数链式关联的 test_interval。

    Args:
        default_cfg: 配置类对象
        new_cfg (dict): 用户新传入的配置项
        vb (bool): 是否打印详细信息

    Returns:
        list: 被自动修改的链式变量名称列表
    '''
    default_cfg_dict = default_cfg.__dict__
    altered_cv = []
    for key in default_cfg_dict:
        is_chain, o_key = is_chained_key(key)
        if not is_chain:
            continue
        if o_key in new_cfg:
            continue  # 用户已显式指定，无需自动计算
        assert hasattr(default_cfg, o_key), ('twin var does not have original')
        chain_var = getattr(default_cfg, key)
        need_reflesh = False
        for chain_by_var in chain_var.chained_with:
            if chain_by_var in new_cfg:
                need_reflesh = True
        if not need_reflesh:
            continue
        # 使用链式函数重新计算
        replace_item = chain_var.chain_func(
            *[getattr(default_cfg, v) for v in chain_var.chained_with]
        )
        original_item = getattr(default_cfg, o_key)
        if vb:
            print靛('[config] warning, %s is chained by %s, automatic modifying:' % (
                o_key, str(chain_var.chained_with)), original_item, '-->', replace_item)
        setattr(default_cfg, o_key, replace_item)
        altered_cv.append(o_key)
    return altered_cv


def check_config_relevence(json_data):
    '''
    检查环境选择与环境配置的一致性

    确保 MISSION 配置中的环境路径（env_path）与 GlobalConfig 中指定的环境名称（env_name）匹配。

    Args:
        json_data (dict): 完整的JSON配置数据
    '''
    env_name = json_data['config.py->GlobalConfig']['env_name']
    env_path = json_data['config.py->GlobalConfig']['env_path']
    for key in json_data.keys():
        if 'MISSION' in key:
            assert env_path in key, ('configering wrong env!')


def random_seed_warning(json_data):
    '''
    随机种子缺失警告

    如果配置中未指定随机种子，打印警告并显示当前使用的默认种子。

    Args:
        json_data (dict): GlobalConfig 组的配置数据
    '''
    if 'seed' not in json_data:
        from config import GlobalConfig as cfg
        print亮红('Random seed not given, using %d' % cfg.seed)
        time.sleep(5)


def prepare_tmp_folder():
    '''
    创建临时文件夹

    创建实验所需的本地和全局临时目录：
        - ./TEMP: 本地临时算法文件夹
        - ~/HmapTemp/GpuLock: GPU锁文件目录
        - ~/HmapTemp/PortFinder: 端口查找目录
    '''
    def init_dir(dir):
        if not os.path.exists(dir):
            os.makedirs(dir)
    local_temp_folder = './TEMP'
    global_temp_folder = os.path.expanduser('~/HmapTemp')
    init_dir(local_temp_folder)
    init_dir(global_temp_folder + '/GpuLock')
    init_dir(global_temp_folder + '/PortFinder')


def prepare_alg_tmp_folder(json_data):
    '''
    准备算法临时文件夹

    处理 TEMP 前缀的算法。如果某个 TEAM 使用的是临时算法（以 TEMP 开头），
    则从源路径复制算法代码到 TEMP 目录，并设置为只读，防止实验过程中被修改。

    Args:
        json_data (dict): 完整的JSON配置数据
    '''
    try:
        mission_key = [k for k in json_data.keys() if k.startswith('MISSION')][0]
        TEAM_NAMES = json_data[mission_key]['TEAM_NAMES']
        for tname in TEAM_NAMES:
            if not tname.startswith('TEMP'):
                continue
            path = tname.split('->')[0].replace('.', '/')
            # 向上追溯路径，找到 ALGORITHM 目录
            trace_success = False
            max_depth = 5
            for _ in range(max_depth):
                parent = os.path.relpath(path + '/..')
                if os.path.basename(parent) == 'ALGORITHM':
                    src_path = os.path.relpath(path, start=os.path.relpath(parent + '/..'))
                    trace_success = True
                    break
                path = parent
            if trace_success:
                import glob
                from stat import S_IREAD, S_IRGRP, S_IROTH, S_IWRITE

                def readonly_handler(func, path, execinfo):
                    '''处理只读文件删除时的权限错误'''
                    try:
                        os.chmod(path, S_IWRITE)
                        func(path)
                    except:
                        pass
                    return
                rmtree(path, onerror=readonly_handler)
                print亮绿(f'[config] Copying mirror algorithm from {src_path} to {path}')
                copytree(src_path, path)
                # 将临时文件设置为只读，防止实验中被修改
                for f in glob.glob(path + '/**/*.py', recursive=True):
                    os.chmod(f, S_IREAD | S_IRGRP | S_IROTH)
    except:
        print亮红('[config] Errors occurs when executing prepare_alg_tmp_folder')
        time.sleep(5)


def register_machine_info(logdir):
    '''
    注册机器信息

    收集当前实验所在机器的信息并保存到日志目录下的 info.json 文件。

    Args:
        logdir (str): 日志目录路径

    Returns:
        dict: 包含主机IP、实验UUID、运行路径和开始时间等信息的字典
    '''
    import socket, json, subprocess, uuid
    from .network import get_host_ip
    info = {
        'HostIP': get_host_ip(),
        'ExpUUID': uuid.uuid1().hex,
        'RunPath': os.getcwd(),
        'StartDateTime': time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    }
    try:
        info['DockerContainerHash'] = subprocess.getoutput(
            r'cat /proc/self/cgroup | grep -o -e "docker/.*"| head -n 1 '
            r'|sed "s/docker\/\(.*\)/\1/" |cut -c1-12'
        )
    except:
        info['DockerContainerHash'] = 'None'
    with open('%s/info.json' % logdir, 'w+') as f:
        json.dump(info, f, indent=4)
    return info


def backup_files(files, logdir, jsonfile):
    '''
    备份实验文件

    将重要文件（配置文件、代码等）备份到实验日志目录下的 backup_files 子目录中。
    支持远程备份（通过 remote_server_ops 配置）。

    Args:
        files (list): 需要备份的文件或文件夹路径列表
        logdir (str): 日志目录路径
        jsonfile (str): 配置文件路径（用于远程备份）
    '''
    from config import GlobalConfig as cfg
    if cfg.remote_server_ops != "":
        remote_server_ops = cfg.remote_server_ops.replace("LOCALFILE", jsonfile).replace(
            "REMOTEFILE",
            time.strftime("%Y_%m_%d_%H_%M_%S__", time.localtime()) +
            cfg.note + '__' + os.path.basename(jsonfile)
        )
        os.popen(remote_server_ops)

    for file in files:
        if os.path.isfile(file):
            print绿('[config] Backup File:', file)
            bkdir = '%s/backup_files/' % logdir
            if not os.path.exists(bkdir):
                os.makedirs(bkdir)
            copyfile(file, '%s/%s' % (bkdir, os.path.basename(file)))
        else:
            print亮绿('[config] Backup Folder:', file)
            assert os.path.isdir(file), ('cannot find', file)
            copytree(file, '%s/backup_files/%s' % (logdir, os.path.basename(file)),
                     dirs_exist_ok=True, ignore=ignore_patterns("__pycache__"))


def check_experiment_log_path(logdir):
    '''
    检查实验日志路径是否已存在

    如果日志路径已经存在，提示用户是否覆盖。如果60秒内无响应，则自动使用新备注名。

    Args:
        logdir (str): 日志目录路径

    Returns:
        str or None: 如果用户输入了新备注名则返回，否则返回None
    '''
    res = None
    if os.path.exists(logdir):
        if os.path.exists(logdir + 'test_stage'):
            return None
        print亮红('Current log path:', logdir)
        print亮红('Warning! you will overwrite old logs if continue!')
        print亮红("Pause for 60 seconds before continue (or press Enter to confirm!)")
        try:
            res = askChoice()
            if res == '':
                res = None
        except func_timeout.exceptions.FunctionTimedOut as e:
            res = None
    return res


@func_timeout.func_set_timeout(60)
def askChoice():
    '''
    等待用户输入，最多60秒超时

    Returns:
        str: 用户输入的内容
    '''
    return input('>>')


def arg_summary(config_class, modify_dict={}, altered_cv=[]):
    '''
    打印配置参数摘要

    用不同颜色标记参数状态：
        - 绿色：未被修改的参数
        - 蓝色：被链式变量自动修改的参数
        - 红色：被用户显式修改的参数

    Args:
        config_class: 配置类对象
        modify_dict (dict): 用户修改的配置项字典
        altered_cv (list): 被链式变量自动修改的参数列表
    '''
    for key in config_class.__dict__:
        if '__' in key:
            continue
        is_chain, _ = is_chained_key(key)
        if is_chain:
            continue
        if (key not in modify_dict) or (modify_dict[key] is None):
            if key not in altered_cv:
                print绿(key.center(25), '-->', str(getattr(config_class, key)))
            else:
                print靛(key.center(25), '-->', str(getattr(config_class, key)))
        else:
            print红(key.center(25), '-->', str(getattr(config_class, key)))


def my_setattr(conf_class, key, new_value, vb):
    '''
    安全地设置配置类的属性值

    根据原始值的类型进行类型转换，确保新值的类型与原始值一致。
    支持的原始类型：float, bool, int, str, list, dict。

    Args:
        conf_class: 配置类对象
        key (str): 属性名
        new_value: 新属性值
        vb (bool): 是否打印详细信息

    Raises:
        AssertionError: 类型不匹配或类型不支持时抛出
    '''
    assert hasattr(conf_class, key), (conf_class, 'has no such config item: **%s**' % key)
    setting_name = key
    replace_item = new_value
    original_item = getattr(conf_class, setting_name)
    if vb:
        print绿('[config] override %s:' % setting_name, original_item, '-->', replace_item)
    if isinstance(original_item, float):
        replace_item = float(replace_item)
    elif isinstance(original_item, bool):
        if replace_item == 'True':
            replace_item = True
        elif replace_item == 'False':
            replace_item = False
        elif isinstance(replace_item, bool):
            replace_item = replace_item
        else:
            assert False, ('enter True or False, but have:', replace_item)
    elif isinstance(original_item, int):
        assert int(replace_item) == float(replace_item), \
            ("warning, this var **%s** has an int default, but given a float override!" % key)
        replace_item = int(replace_item)
    elif isinstance(original_item, str):
        replace_item = replace_item
    elif isinstance(original_item, list):
        assert isinstance(replace_item, list)
    elif isinstance(original_item, dict):
        assert isinstance(replace_item, dict)
    else:
        assert False, ('not support this type')
    setattr(conf_class, setting_name, replace_item)


def find_all_conf():
    '''
    扫描项目中的所有配置类

    搜索项目中所有包含 "ADD_TO_CONF_SYSTEM" 标记的类定义，
    将其识别为配置类并收集起来。

    Returns:
        list[dict]: 每个配置类的相关信息，包括文件名、类名和类对象
    '''
    import glob
    py_script_list = glob.glob('./**/*.py', recursive=True)
    conf_class_gather = []
    for python_file in py_script_list:
        with open(python_file, encoding='UTF-8') as f:
            lines = f.readlines()
        for line in lines:
            if 'ADD_TO_CONF_SYSTEM' not in line:
                continue
            if 'class ' not in line:
                continue
            conf_class_gather.append({'line': line, 'file': python_file})

    def getBetween(str_, str1, str2):
        '''提取两个子字符串之间的内容'''
        strOutput = str_[str_.find(str1) + len(str1):str_.find(str2)]
        return strOutput

    for target in conf_class_gather:
        class_name = getBetween(target['line'], 'class ', '(')
        target['class_name'] = class_name
        target['file'] = target['file'].replace('/', '.').replace('..', '')
        import importlib
        target['class'] = getattr(
            importlib.import_module(target['file'].replace('.py', '')), class_name
        )
    return conf_class_gather


def make_json(conf_list):
    '''
    将所有配置类的当前值序列化为JSON文件

    生成一个 all_conf.json 文件，包含所有配置类的当前参数值，
    方便实验参数记录和复现。

    Args:
        conf_list (list[dict]): find_all_conf() 返回的配置类信息列表
    '''
    import json
    out = {}
    for conf in conf_list:
        local_conf = {}
        config_class = conf['class']
        for key in config_class.__dict__:
            if '__' in key:
                continue
            is_chain, _ = is_chained_key(key)
            if is_chain:
                continue
            item_to_be_serialize = getattr(config_class, key)
            try:
                json.dumps(item_to_be_serialize)
            except:
                item_to_be_serialize = '[cannot be json]' + str(item_to_be_serialize)
            local_conf[key] = item_to_be_serialize
        out[conf['file']] = local_conf
    with open('all_conf.json', 'w') as f:
        json.dump(out, f, indent=4)
        print亮紫('the conf summary is successfully saved to all_conf.json')


if __name__ == '__main__':
    conf_list = find_all_conf()
    res_json = make_json(conf_list)
