# This Python file uses the following encoding: utf-8
"""
    描述：HMP 的统一入口
    在本文件中你可以找到：
        1.配置解析； 2.多进程初始化
        3.GPU选择；  4.随机种子设置
    如果你对某些内容感兴趣，可以继续阅读：
        处理并行环境             -->   task_runner.py & shm_env.py
        队伍与多样化算法之间的链接 -->   multi_team.py
        添加新环境                -->   MISSION.env_router.py
        添加算法                  -->   ALGORITHM.example_foundation.py
        通过编写 py 文件进行配置  -->   config.py
        通过 json 进行配置        -->   xx.jsonc
        彩色打印                  -->   colorful.py
        自动 pip 部署器           -->   pip_find_missing.py
        高效并行执行              -->   shm_pool.pyx
        自动 GPU 选择             -->   auto_gpu.py
        hmap 日志/绘图桥接       -->   mcom.py & mcom_rec.py
        实验批量执行器            -->   mprofile.py
"""
import os, atexit, platform

def SET_NUM_THREADS(internal_threads):
    os.environ['NUM_THREADS'] = str(internal_threads)
    os.environ['OPENBLAS_NUM_THREADS'] = str(internal_threads)
    os.environ['MKL_NUM_THREADS'] = str(internal_threads)
    os.environ['OMP_NUM_THREADS'] = str(internal_threads)
SET_NUM_THREADS(1)

# 请勿编辑此函数
def pytorch_gpu_init(cfg):
    import torch
    from UTIL.auto_gpu import sel_gpu
    torch.set_num_threads(int(os.environ['NUM_THREADS']))
    seed = cfg.seed; device = cfg.device
    torch.manual_seed(seed)
    torch.set_printoptions(precision=4, sci_mode=False)
    # 例如 device='cpu'
    os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
    if not 'cuda' in device: return
    if device == 'cuda': gpu_index = sel_gpu().auto_choice()
    else: # 例如 device='cuda:0'
        gpu_index = int(device.split(':')[-1])
        cfg.manual_gpu_ctl = True
        if cfg.gpu_fraction!=1: torch.cuda.set_per_process_memory_fraction(cfg.gpu_fraction, gpu_index)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
    cfg.device = 'cuda' # 移除 ':x'，从现在起选中的 GPU 就是 cuda:0
    torch.cuda.manual_seed(seed)
    if cfg.use_float64:
        torch.set_default_dtype(torch.float64)


def register_daemon(cfg):
    from UTIL.hmp_daemon import start_periodic_daemon
    start_periodic_daemon(cfg)


if __name__ == '__main__':
    import numpy
    import pyximport; pyximport.install(build_dir='./TEMP/build/', inplace=True, language_level=3, setup_args={'include_dirs': numpy.get_include()})
    from UTIL.colorful import *
    from UTIL.config_args import prepare_args
    from UTIL.shm_pool import SmartPool
    cfg = prepare_args()
    # 调用 hmp_daemon.py 中的 start_periodic_daemon
    # 用于在训练期间与远程服务器保持心跳通信。
    # 实际上这个函数当前什么都不做——第66行直接 return 了，守护线程、心跳上传、远程控制等逻辑都被跳过。这是作者为了方便调试而暂时关闭的
    register_daemon(cfg)

    # 设置 numpy 随机种子
    numpy.random.seed(cfg.seed)
    numpy.set_printoptions(3, suppress=True)

    # 获取共享内存进程池
    assert cfg.num_threads % cfg.fold == 0, ('Use n process to run n*m parallel threads!')
    smart_pool = SmartPool(fold=cfg.fold, proc_num=cfg.num_threads // cfg.fold, base_seed=cfg.seed)
    atexit.register(smart_pool.party_over)  # 安全保障，处理共享内存泄漏

    # Pytorch 必须在进程池启动之后初始化，设置 pytorch 随机种子
    pytorch_gpu_init(cfg=cfg)

    # 准备其他一切
    from task_runner import Runner
    runner = Runner(process_pool=smart_pool)
    # 开始！开始！开始！
    runner.run() 

    # 完成！
    print绿('--- All jobs finished ---')
    smart_pool.party_over()

elif platform.system()!="Linux":
    # Linux 使用 fork 进行多进程处理，但 Windows 不支持，因此为 Windows 重新加载配置
    from UTIL.config_args import prepare_args
    cfg = prepare_args(vb=False)
