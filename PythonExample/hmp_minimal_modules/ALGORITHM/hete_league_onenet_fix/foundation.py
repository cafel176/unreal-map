"""
强化学习算法基类（Foundation）
===============================
本模块是异构联盟（HeteLeague）算法的核心基础设施，提供：

    1. AlgorithmConfig — 算法配置类，支持从 JSON 动态注入参数
    2. ReinforceAlgorithmFoundation — 算法主循环基类，整合：
       - 环境交互（通过 ShellEnvWrapper）
       - 动作决策（通过 HeteNet 策略网络）
       - 轨迹管理（通过 BatchTrajManager）
       - PPO 训练（通过 PPO 训练器）
       - 模型保存与加载
       - 策略共振调度（通过 StagePlanner）
    3. 辅助功能：
       - str_array_to_num — 字符串数组到数字编码的转换
       - CPU_Unpickler — 支持跨设备（CPU/GPU）的模型加载
       - ConfigOnTheFly — 运行时动态修改配置
"""
import os, time, torch, traceback, shutil, pickle, io
import numpy as np
from UTIL.colorful import *
from config import GlobalConfig
from UTIL.tensor_ops import repeat_at, _2tensor
from ALGORITHM.common.rl_alg_base import RLAlgorithmBase


class AlgorithmConfig:
    '''
    AlgorithmConfig: 算法配置类

    此配置类会从 JSON 配置文件中动态注入新的值。
    启动方式: python main.py --cfg example.jsonc
    注入机制详见 UTIL.config_args.override_config_file()

    所有可被 JSON 覆盖的参数都在此类中定义默认值。
    '''
    # ====== 强化学习基础参数 ======
    gamma = 0.99                       # 折扣因子
    tau = 0.95                         # GAE 参数
    train_traj_needed = 512            # 触发训练所需的轨迹数
    hete_n_alive_frontend = 1          # 使用前沿网络的类型数
    TakeRewardAsUnity = False          # 是否将奖励视为统一的团队奖励
    use_normalization = True           # 是否使用观测归一化
    wait_norm_stable = True            # 是否等待归一化稳定后再开始训练
    add_prob_loss = False              # 是否添加概率惩罚损失
    n_focus_on = 2                     # 关注的实体数量
    n_entity_placeholder = 11          # 实体占位符数量

    # ====== 模型加载 ======
    load_checkpoint = False            # 是否加载 checkpoint
    load_specific_checkpoint = ''      # 指定加载的 checkpoint 路径

    # ====== PPO 参数 ======
    clip_param = 0.2                   # PPO 裁剪参数
    ppo_epoch = 16                     # PPO 更新轮数
    n_pieces_batch_division = 1        # batch 划分数量
    value_loss_coef = 0.1              # 值函数损失系数
    entropy_coef = 0.05               # 熵正则化系数
    max_grad_norm = 0.5                # 梯度裁剪阈值
    lr = 1e-4                          # 学习率

    # ====== GPU 内存 ======
    prevent_batchsize_oom = False      # 防止 GPU OOM
    gamma_in_reward_forwarding = False # 奖励前向传播中是否使用折扣
    gamma_in_reward_forwarding_value = 0.99

    # ====== 网络结构 ======
    net_hdim = 24                      # 网络隐藏层维度
    dual_conc = True                   # 双 Concentration 头
    n_agent = 'auto load, do not change'  # 智能体数量（自动加载）

    # ====== 运行时配置 ======
    ConfigOnTheFly = True              # 启用运行时动态配置

    # ====== 异构网络 ======
    hete_n_net_placeholder = 5         # 异构网络占位符数量
    hete_thread_align = False          # 线程对齐
    hete_same_prob = 0.25              # 选择前沿网络的概率
    hete_lasted_n = 100                # 保留的最近 checkpoint 数

    # ====== 策略共振 ======
    policy_resonance = False           # 是否启用策略共振

    # ====== 其他 ======
    use_avail_act = True               # 使用动作可用性掩码
    debug = False
    ignore_test = False
    type_agent_diff_lr = False         # 不同类型使用不同学习率
    hete_exclude_zero_wr = False       # 排除胜率为0的 checkpoint
    policy_matrix_testing = False      # 策略矩阵测试模式
    test_which_cpk = 1                 # 测试时使用的 checkpoint
    type_sel_override = False          # 类型选择覆写
    type_sel_override_list = []        # 类型选择覆写列表
    allow_fast_test = True             # 允许快速测试


def str_array_to_num(str_arr):
    '''
    将字符串数组转换为整数编码数组

    为每个不同的字符串分配一个唯一的整数 ID。
    用于将智能体类型名称（如 'RLA_CAR', 'RLA_UAV'）转为数值。

    Args:
        str_arr: 字符串数组

    Returns:
        list[int]: 整数编码数组
    '''
    out_arr = []
    buffer = {}
    for s in str_arr:
        if s not in buffer:
            buffer[s] = len(buffer)
        out_arr.append(buffer[s])
    return out_arr


def itemgetter(*items):
    '''
    从字典中提取指定键的值

    类似 operator.itemgetter，但缺失的键返回 None。

    Args:
        *items: 要提取的键名

    Returns:
        callable: 提取函数
    '''
    def g(obj):
        return tuple(obj[item] if item in obj else None for item in items)
    return g


class CPU_Unpickler(pickle.Unpickler):
    '''
    支持将 GPU 模型加载到 CPU 的自定义 Unpickler

    解决跨设备加载时 torch.storage._load_from_bytes 的 map_location 问题。
    '''
    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
        else:
            return super().find_class(module, name)


class ReinforceAlgorithmFoundation(RLAlgorithmBase):
    '''
    强化学习算法基类

    整合了环境交互、动作决策、轨迹管理和模型训练的全流程。

    Attributes:
        action_converter: 动作转换器（将智能体动作转为游戏引擎可理解的格式）
        shell_env: 环境封装器
        stage_planner: 阶段规划器（策略共振调度）
        policy: 异构策略网络（HeteNet）
        trainer: PPO 训练器
        traj_manager: 轨迹管理器
    '''
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        from .shell_env import ShellEnvWrapper, ActionConvertLegacy
        from .hete_net import HeteNet
        super().__init__(n_agent, n_thread, space, mcv, team)

        # 设置智能体数量
        AlgorithmConfig.n_agent = n_agent

        # 初始化动作转换器
        self.action_converter = ActionConvertLegacy(
            SELF_TEAM_ASSUME=team,
            OPP_TEAM_ASSUME=(1 - team),
            OPP_NUM_ASSUME=GlobalConfig.ScenarioConfig.N_AGENT_EACH_TEAM[1 - team]
        )
        n_actions = len(self.action_converter.dictionary_args)

        # 初始化环境封装器
        self.shell_env = ShellEnvWrapper(
            n_agent, n_thread, space, mcv, self,
            AlgorithmConfig, GlobalConfig.ScenarioConfig, self.team
        )

        # 确定观测维度
        if self.ScenarioConfig.EntityOriented:
            rawob_dim = self.ScenarioConfig.obs_vec_length
        else:
            rawob_dim = space['obs_space']['obs_shape']

        # 初始化阶段规划器（用于策略共振）
        from .stage_planner import StagePlanner
        self.stage_planner = StagePlanner(mcv=mcv)

        # 获取智能体类型信息
        agent_type_list = [
            a['type'] for a in GlobalConfig.ScenarioConfig.SubTaskConfig.agent_list
        ]
        self.HeteAgentType = str_array_to_num(agent_type_list)
        hete_type = np.array(self.HeteAgentType)[
            self.ScenarioConfig.AGENT_ID_EACH_TEAM[team]
        ]

        # 初始化异构策略网络
        self.policy = HeteNet(
            rawob_dim=rawob_dim, n_action=n_actions,
            hete_type=hete_type, stage_planner=self.stage_planner
        )
        self.policy = self.policy.to(self.device)

        # 初始化 PPO 训练器和轨迹管理器
        from .ppo import PPO
        from .trajectory import BatchTrajManager
        self.trainer = PPO(self.policy, ppo_config=AlgorithmConfig, mcv=mcv)
        self.traj_manager = BatchTrajManager(
            n_env=n_thread,
            traj_limit=int(GlobalConfig.ScenarioConfig.MaxEpisodeStep),
            trainer_hook=self.trainer.train_on_traj
        )
        self.stage_planner.trainer = self.trainer

        # 验证奖励方法配置
        self.check_reward_type(AlgorithmConfig)

        # 加载 checkpoint
        self.load_model(AlgorithmConfig)

        # 启用运行时配置
        if AlgorithmConfig.ConfigOnTheFly:
            self._create_config_fly()

        # 策略矩阵测试模式初始化
        if AlgorithmConfig.policy_matrix_testing:
            self.threads_test_reward_sum = np.zeros(shape=(n_thread,), dtype=float)
            self.recent_test_rewards = []
            self.recent_test_wins = []
            self._unfi_frag_matrix_ = None
            self.recent_test_hete_gp_summary = []
            self.current_hete_gp_summary = None
            from VISUALIZE.mcom import mcom
            self.mcv_matrix = mcom(
                path='%s/logger/matrix/' % GlobalConfig.logdir,
                image_path='%s/matrix.jpg' % GlobalConfig.logdir,
                draw_mode='Img',
                tag='[ppo.py]'
            )
            self.mcv_matrix.rec_init(color='r')

    def action_making(self, StateRecall, test_mode):
        '''
        根据当前观测生成动作决策

        流程:
            1. 从 StateRecall 中提取 obs、avail_act 等信息
            2. 调用策略网络生成动作、价值和 log_prob
            3. 构建轨迹帧数据并提交到轨迹管理器
            4. 返回动作

        Args:
            StateRecall: 环境状态回调字典
            test_mode: 是否为测试模式

        Returns:
            tuple: (action, StateRecall)
        '''
        assert ('_hook_' not in StateRecall)

        # 从 StateRecall 中提取所需数据
        obs, threads_active_flag, avail_act, hete_pick, hete_type, gp_sel_summary, eprsn = \
            itemgetter('obs', 'threads_active_flag', 'avail_act',
                       '_hete_pick_', '_hete_type_', '_gp_pick_', '_EpRsn_')(StateRecall)

        assert obs is not None
        assert len(obs) == sum(threads_active_flag)

        if AlgorithmConfig.use_avail_act:
            assert avail_act is not None

        # 策略共振标志扩展到所有智能体
        eprsn = repeat_at(eprsn, -1, self.n_agent)
        thread_index = np.arange(self.n_thread)[threads_active_flag]

        # 策略网络推理
        with torch.no_grad():
            action, value, action_log_prob = self.policy.act(
                obs=obs, test_mode=test_mode, avail_act=avail_act,
                hete_pick=hete_pick, hete_type=hete_type,
                gp_sel_summary=gp_sel_summary,
                thread_index=thread_index, eprsn=eprsn,
            )

        # 构建轨迹帧数据
        traj_framefrag = {
            "_SKIP_": ~threads_active_flag,
            "value": value,
            "hete_pick": hete_pick,
            "hete_type": hete_type,
            "gp_sel_summary": gp_sel_summary,
            "avail_act": avail_act,
            "actionLogProb": action_log_prob,
            "obs": obs,
            "action": action,
        }
        if avail_act is not None:
            traj_framefrag.update({'avail_act': avail_act})

        # 非测试模式：提交轨迹帧到管理器
        if not test_mode:
            StateRecall['_hook_'] = self.commit_traj_frag(
                traj_framefrag, req_hook=True
            )
        else:
            if test_mode and AlgorithmConfig.policy_matrix_testing:
                StateRecall['_hook_'] = self.matrix_callback_special(traj_framefrag)

        return action.copy(), StateRecall

    def matrix_callback_special(self, framefrag):
        '''策略矩阵测试的回调包装'''
        assert self._unfi_frag_matrix_ is None
        self._unfi_frag_matrix_ = framefrag
        return self.matrix_callback_special_callback

    def matrix_callback_special_callback(self, new_frag):
        '''策略矩阵测试的回调执行'''
        fi_frag = self._unfi_frag_matrix_
        self._unfi_frag_matrix_ = None
        reward = new_frag['reward'].copy()
        done = new_frag['done'].copy()
        self.threads_test_reward_sum += reward * ~fi_frag['_SKIP_']

        if not any(fi_frag['_SKIP_']):
            self.current_hete_gp_summary = fi_frag["gp_sel_summary"]

        if done.all():
            self.recent_test_rewards.extend(self.threads_test_reward_sum)
            self.recent_test_wins.extend([
                q['team_ranking'][self.team] == 0 for q in new_frag['info']
            ])
            self.recent_test_hete_gp_summary.extend(self.current_hete_gp_summary)
            self.threads_test_reward_sum *= 0
            self.current_hete_gp_summary = None
        return None

    def interact_with_env(self, StateRecall):
        '''与环境交互的入口（重定向到 shell_env）'''
        return self.shell_env.interact_with_env(StateRecall)

    def interact_with_env_genuine(self, StateRecall):
        '''真正的环境交互决策（调用 action_making）'''
        return self.action_making(StateRecall, StateRecall['Test-Flag'])

    def train(self):
        '''训练入口：收集足够的轨迹后执行训练'''
        if self.traj_manager.can_exec_training():
            if self.stage_planner.can_exec_trainning():
                self.traj_manager.train_and_clear_traj_pool()
            else:
                self.traj_manager.clear_traj_pool()
            # 读取运行时配置
            if AlgorithmConfig.ConfigOnTheFly:
                self._config_on_fly()
            # 更新阶段计划
            self.stage_planner.update_plan()

    def on_notify(self, message, **kargs):
        '''收到 HMP 通知时的回调（保存模型、注册 checkpoint）'''
        win_rate = kargs['win_rate']
        mean_reward = kargs['mean_reward']
        path = self.save_model(update_cnt=self.traj_manager.update_cnt, info=str(kargs))
        self.policy.register_ckp(win_rate, path, mean_reward)

        if AlgorithmConfig.policy_matrix_testing:
            from UTIL.data_struct import UniqueList
            recent_test_hete_gp_summary_ls = [
                q.tolist() for q in self.recent_test_hete_gp_summary
            ]
            ulist = UniqueList(recent_test_hete_gp_summary_ls)
            for u in ulist:
                feature = self.policy.ph_to_feature[u].squeeze().cpu().numpy().tolist()
                feature = "[%.2f,%.2f,%.2f]" % tuple(feature)
                mask = [u == uu for uu in recent_test_hete_gp_summary_ls]
                r = np.array(self.recent_test_rewards)[mask].mean()
                wr = np.array(self.recent_test_wins)[mask].mean()
                self.mcv_matrix.rec(self.policy.ckpg_input_cnt, 'time')
                self.mcv_matrix.rec(r, 'r of=%s' % feature)
                self.mcv_matrix.rec(wr, 'w of=%s' % feature)
                self.mcv_matrix.rec(sum(mask), 'n of=%s' % feature)
            self.mcv_matrix.rec_show()
            self.recent_test_rewards = []
            self.recent_test_wins = []
            self.recent_test_hete_gp_summary = []

    def save_model(self, update_cnt, info=None):
        '''保存模型 checkpoint'''
        if not os.path.exists('%s/history_cpt/' % GlobalConfig.logdir):
            os.makedirs('%s/history_cpt/' % GlobalConfig.logdir)
        pt_path = '%s/model.pt' % GlobalConfig.logdir
        print绿('saving model to %s' % pt_path)
        torch.save({
            'policy': self.policy.state_dict(),
            'optimizer': self.trainer.optimizer.state_dict(),
        }, pt_path)
        info = str(update_cnt) if info is None else \
            ''.join([str(update_cnt), '_', info])
        pt_path2 = '%s/history_cpt/model_%s.pt' % (GlobalConfig.logdir, info)
        shutil.copyfile(pt_path, pt_path2)
        # 保存 checkpoint 信息
        with open('%s/history_cpt/ckpg_info.pkl' % GlobalConfig.logdir, 'wb') as f:
            pickle.dump(
                (self.policy.ckpg_info, self.policy.ckpg_input_cnt,
                 [(n.feature, n.static, n.ready_to_go)
                  for n in self.policy._nets_flat_placeholder_]), f
            )
        print绿('save_model fin')
        return pt_path2

    def find_ckp(self, feature):
        '''根据特征查找对应的 checkpoint 文件'''
        import glob
        list_ckp = glob.glob('%s/history_cpt/*.pt' % GlobalConfig.logdir)
        ckp_dir = [ckp for ckp in list_ckp if str(feature[0]) in ckp][0]
        cuda_n = 'cpu' if 'cpu' in self.device else self.device
        cpt = torch.load(ckp_dir, map_location=cuda_n)
        return {
            k.replace('_nets_flat_placeholder_.0.', ''): v
            for k, v in cpt['policy'].items()
            if '_nets_flat_placeholder_.0.' in k
        }

    def load_model(self, AlgorithmConfig):
        '''加载模型 checkpoint'''
        if AlgorithmConfig.load_checkpoint:
            manual_dir = AlgorithmConfig.load_specific_checkpoint
            ckpt_dir = '%s/model.pt' % GlobalConfig.logdir if manual_dir == '' \
                else '%s/%s' % (GlobalConfig.logdir, manual_dir)
            cuda_n = 'cpu' if 'cpu' in self.device else self.device
            strict = True
            if not platform.system() == "Linux":
                assert ':' not in ckpt_dir
            cpt = torch.load(ckpt_dir, map_location=cuda_n)
            self.policy.load_state_dict(cpt['policy'], strict=strict)
            self.trainer.optimizer.load_state_dict(cpt['optimizer'])
            print黄('loaded checkpoint:', ckpt_dir)
            if os.path.exists('%s/history_cpt/ckpg_info.pkl' % GlobalConfig.logdir):
                with open('%s/history_cpt/ckpg_info.pkl' % GlobalConfig.logdir, 'rb') as f:
                    self.policy.ckpg_info, self.policy.ckpg_input_cnt, n_flags = \
                        CPU_Unpickler(f).load()
                for (n, flags) in zip(self.policy._nets_flat_placeholder_, n_flags):
                    n.feature = flags[0]
                    n.static = flags[1]
                    n.ready_to_go = flags[2]
                    if n.feature != 1:
                        n.load_state_dict(self.find_ckp(n.feature), strict=True)
                self.policy.ph_to_feature = _2tensor(
                    np.array([n.feature for n in self.policy._nets_flat_placeholder_])
                )
                print黄('loaded ckpg_info')
            else:
                print('Warning, past policy missing !!')

    def process_framedata(self, traj_framedata):
        '''处理轨迹帧数据（回调函数）'''
        items_to_pop = ['info', 'Latest-Obs']
        for k in items_to_pop:
            if k in traj_framedata:
                traj_framedata.pop(k)
        # 团队奖励：扩展为每个智能体相同的奖励
        if self.ScenarioConfig.RewardAsUnity:
            traj_framedata['reward'] = repeat_at(
                traj_framedata['reward'], insert_dim=-1, n_times=self.n_agent
            )
        traj_framedata['_DONE_'] = traj_framedata.pop('done')
        traj_framedata['_TOBS_'] = traj_framedata.pop('Terminal-Obs-Echo') \
            if 'Terminal-Obs-Echo' in traj_framedata else None
        traj_framedata = self.mask_paused_env(traj_framedata)
        self.traj_manager.feed_traj_framedata(traj_framedata)

    def mask_paused_env(self, frag):
        '''屏蔽已暂停的环境线程'''
        running = ~frag['_SKIP_']
        if running.all():
            return frag
        for key in frag:
            if not key.startswith('_') and hasattr(frag[key], '__len__') \
                    and len(frag[key]) == self.n_thread:
                frag[key] = frag[key][running]
        return frag

    def _create_config_fly(self):
        '''创建运行时配置文件'''
        logdir = GlobalConfig.logdir
        self.input_file_dir = '%s/cmd_io.txt' % logdir
        if not os.path.exists(self.input_file_dir):
            with open(self.input_file_dir, 'w+', encoding='utf8') as f:
                f.writelines(["# Write cmd at next line: ", ""])

    def _config_on_fly(self):
        '''读取并执行运行时配置命令'''
        if not os.path.exists(self.input_file_dir):
            return
        with open(self.input_file_dir, 'r', encoding='utf8') as f:
            cmdlines = f.readlines()
        cmdlines_writeback = []
        any_change = False
        for cmdline in cmdlines:
            if cmdline.startswith('#') or cmdline == "\n" or cmdline == " \n":
                cmdlines_writeback.append(cmdline)
            else:
                any_change = True
                try:
                    print亮绿('[foundation.py] ------- executing: %s ------' % cmdline)
                    exec(cmdline)
                    cmdlines_writeback.append('# [execute successfully]\t' + cmdline)
                except:
                    print红(traceback.format_exc())
                    cmdlines_writeback.append('# [execute failed]\t' + cmdline)
        if any_change:
            with open(self.input_file_dir, 'w+', encoding='utf8') as f:
                f.writelines(cmdlines_writeback)
