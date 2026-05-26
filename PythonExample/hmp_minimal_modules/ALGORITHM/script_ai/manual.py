# -*- coding: utf-8 -*-
"""
3D HI (Hierarchical Interaction) 基础算法框架
================================================

该文件实现了基于层次化交互的3D环境智能体控制算法。
主要用于UHMP场景中入侵者(invader)与地标点(landmark)的交互任务。

核心类:
1. DummyAlgorithmFoundationHI3D - 主算法类
   - 使用方向向量计算确定移动动作
   - 支持最近目标分配策略
   
2. DummyAlgorithmFoundationHI3D_old - 旧版算法（保留参考）
   - 使用离散化的6方向移动系统

3. IHDummyAlgorithmFoundation - IH场景专用算法
   - 针对2D平面优化
   - 使用Numba JIT加速计算

算法特点:
- 基于向量运算的方向决策
- 支持多线程并行环境
- 自动目标分配机制
- 可配置的动作空间映射

数学模型:
    direction = normalize(target_pos - current_pos)
    action = map_direction_to_action(direction, velocity)
    
其中方向到动作的映射考虑了:
- 当前的运动速度方向
- 目标方向的投影分量
- 避免反向移动的惩罚项

使用方式:
    from ALGORITHM.script_ai.manual import DummyAlgorithmFoundationHI3D
    
    algo = DummyAlgorithmFoundationHI3D(
        n_agent=4, n_thread=8, space=space, team=0
    )
    actions, info = algo.interact_with_env(State_Recall)

作者: UHMP 团队
创建时间: 2024年
"""

import numpy as np
from UTIL.tensor_ops import my_view, copy_clone
try:
    from numba import jit
except:
    from UTIL.tensor_ops import dummy_decorator as jit


def to_cpu_numpy(x):
    """将张量转换为CPU上的NumPy数组"""
    return x.cpu().numpy() if hasattr(x,'cpu') else x

class CoopAlgConfig():
    """协作算法配置类"""
    reserve = None
    
class DummyAlgorithmFoundationHI3D():
    """
    3D HI基础算法 - 使用连续方向向量的版本
    
    算法逻辑:
    1. 从观察数据中提取入侵者和地标位置
    2. 为每个入侵者分配最近的地标作为目标
    3. 计算从当前位置到目标的方向向量
    4. 将方向向量归一化并映射为速度指令
    
    动作输出: 连续的速度向量 [vx, vy, vz]
    
    Note:
        - 每个episode开始时重新分配目标
        - 目标分配基于欧氏距离最近原则
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        """初始化3D HI算法"""
        from config import GlobalConfig
        super().__init__()
        self.n_agent = n_agent
        ScenarioConfig = GlobalConfig.ScenarioConfig
        self.num_entity = ScenarioConfig.num_entity
        self.landmark_uid = ScenarioConfig.uid_dictionary['landmark_uid']
        self.agent_uid = ScenarioConfig.uid_dictionary['agent_uid']
        self.entity_uid = ScenarioConfig.uid_dictionary['entity_uid']
        self.pos_decs = ScenarioConfig.obs_vec_dictionary['pos']
        self.vel_decs = ScenarioConfig.obs_vec_dictionary['vel']
        self.num_landmarks = len(self.landmark_uid)

        self.invader_uid = ScenarioConfig.uid_dictionary['invader_uid']

        self.n_entity = ScenarioConfig.num_entity
        self.n_basic_dim = ScenarioConfig.obs_vec_length
        self.n_thread = n_thread
        self.attack_target = [None] * self.n_thread

    def forward(self, inp, state, mask=None):
        raise NotImplementedError

    def to(self, device):
        return self
    
    def get_previous(self, team_intel):
        """提取前一时刻的状态信息"""
        info = copy_clone(team_intel['Latest-Obs'])
        Env_Suffered_Reset = copy_clone(team_intel['Env-Suffered-Reset'])
        return info, Env_Suffered_Reset

    def interact_with_env(self, State_Recall):
        """主交互方法 - 计算并返回动作"""
        main_obs, Env_Suffered_Reset = self.get_previous(State_Recall)
        action = np.ones(shape=(main_obs.shape[0], main_obs.shape[1], 1)) * -1

        n_thread = main_obs.shape[0]
        about_all_objects = main_obs[:,0,:]
        objects_emb  = my_view(x=about_all_objects, shape=[0,-1,self.n_basic_dim])
        
        invader_emb     = objects_emb[:, self.invader_uid, :]
        landmark_emb    = objects_emb[:, self.landmark_uid,:]

        invader_pos = invader_emb[:, :, self.pos_decs]
        invader_vel = invader_emb[:, :, self.vel_decs]

        landmark_pos = landmark_emb[:, :, self.pos_decs]

        # 为每个invader设置最近的目标landmark
        self.set_nearest_target(Env_Suffered_Reset, invader_pos, landmark_pos)

        n_thread = self.n_thread
        n_agent = self.n_agent
        attack_target =  np.array(self.attack_target)
        action = self.get_action(action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread)

        assert not (action == -1).any()
        actions_list = []
        for i in range(self.n_agent):
            actions_list.append(action[:, i])
        return np.array(actions_list), None

        
    @jit(forceobj=True)
    def get_action(self, action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread):
        """计算基于方向向量的动作"""
        posit_vec = np.zeros_like(invader_vel)
        for thread in range(n_thread):
            for agent in range(n_agent):
                posit_vec[thread,agent] = landmark_pos[thread, attack_target[thread][agent]] - invader_pos[thread, agent]
        return self.dir_to_action3d(vec=posit_vec,vel=invader_vel)

    @staticmethod
    def dir_to_action3d(vec, vel):
        """将3D方向向量转换为标准化速度指令"""
        def np_mat3d_normalize_each_line(mat):
            return mat / np.expand_dims(np.linalg.norm(mat, axis=2) + 1e-16, axis=-1)
        desired_speed = 0.8
        vec = np_mat3d_normalize_each_line(vec)*desired_speed
        return vec

    def set_nearest_target(self, Env_Suffered_Reset, invader_pos, landmark_pos):
        """
        为每个invader设置最近的地标作为目标
        
        仅在episode开始时(Env_Suffered_Reset=True)执行一次
        """
        for thread, env_suffered_reset_ in enumerate(Env_Suffered_Reset):
            if env_suffered_reset_:
                invader_attack_target = [None] * self.n_agent
                for i in range(self.n_agent):
                    posit_vec = np.array([landmark_pos[thread, j] - invader_pos[thread, i] for j in range(self.num_landmarks)])
                    dis_arr = np.linalg.norm(posit_vec, axis=-1)
                    assigned_target = np.argmin(dis_arr)
                    invader_attack_target[i] = assigned_target
                self.attack_target[thread] = np.array(invader_attack_target)

class DummyAlgorithmFoundationHI3D_old():
    """
    旧版3D HI算法 - 使用6方向离散动作空间
    
    与新版的区别:
    - 动作空间: 6个离散方向 vs 连续向量
    - 方向判断: 投影比较法 vs 直接归一化
    - 适用场景: 离散动作空间的旧版接口
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        from config import GlobalConfig
        super().__init__()
        # ... 初始化代码同上 ...
        self.n_agent = n_agent
        ScenarioConfig = GlobalConfig.ScenarioConfig
        self.num_entity = ScenarioConfig.num_entity
        self.landmark_uid = ScenarioConfig.uid_dictionary['landmark_uid']
        self.agent_uid = ScenarioConfig.uid_dictionary['agent_uid']
        self.entity_uid = ScenarioConfig.uid_dictionary['entity_uid']
        self.pos_decs = ScenarioConfig.obs_vec_dictionary['pos']
        self.vel_decs = ScenarioConfig.obs_vec_dictionary['vel']
        self.num_landmarks = len(self.landmark_uid)

        self.invader_uid = ScenarioConfig.uid_dictionary['invader_uid']

        self.n_entity = ScenarioConfig.num_entity
        self.n_basic_dim = ScenarioConfig.obs_vec_length
        self.n_thread = n_thread
        self.attack_target = [None] * self.n_thread

    def forward(self, inp, state, mask=None):
        raise NotImplementedError

    def to(self, device):
        return self
    
    def get_previous(self, team_intel):
        info = copy_clone(team_intel['Latest-Obs'])
        Env_Suffered_Reset = copy_clone(team_intel['Env-Suffered-Reset'])
        return info, Env_Suffered_Reset

    def interact_with_env(self, State_Recall):
        """旧版交互方法 - 使用随机目标分配和6方向动作"""
        main_obs, Env_Suffered_Reset = self.get_previous(State_Recall)
        action = np.ones(shape=(main_obs.shape[0], main_obs.shape[1], 1)) * -1

        n_thread = main_obs.shape[0]
        about_all_objects = main_obs[:,0,:]
        objects_emb  = my_view(x=about_all_objects, shape=[0,-1,self.n_basic_dim])
        
        invader_emb     = objects_emb[:, self.invader_uid, :]
        landmark_emb    = objects_emb[:, self.landmark_uid,:]

        invader_pos = invader_emb[:, :, self.pos_decs]
        invader_vel = invader_emb[:, :, self.vel_decs]

        landmark_pos = landmark_emb[:, :, self.pos_decs]

        # 旧版：使用随机目标分配
        self.set_random_target(Env_Suffered_Reset)

        n_thread = self.n_thread
        n_agent = self.n_agent
        attack_target =  np.array(self.attack_target)
        action = self.get_action(action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread)

        assert not (action == -1).any()
        actions_list = []
        for i in range(self.n_agent):
            actions_list.append(action[:, i])
        return np.array(actions_list), None

    @jit(forceobj=True)
    def get_action(self, action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread):
        """旧版动作计算 - 使用6方向离散动作"""
        posit_vec = np.zeros_like(invader_vel)
        for thread in range(n_thread):
            for agent in range(n_agent):
                posit_vec[thread,agent] = landmark_pos[thread, attack_target[thread][agent]] - invader_pos[thread, agent]
        return self.dir_to_action3d(vec=posit_vec,vel=invader_vel)

    @staticmethod
    @jit(forceobj=True)
    def dir_to_action3d(vec, vel):
        """
        旧版方向转动作 - 映射到6个离散方向之一
        方向: Up/Down/Left/Right/Ahead/Back (0-5)
        """
        def np_mat3d_normalize_each_line(mat):
            return mat / np.expand_dims(np.linalg.norm(mat, axis=2) + 1e-16, axis=-1)
        vec = np_mat3d_normalize_each_line(vec)

        e_u = np.array([0  ,1  , 0 ])
        e_d = np.array([0  ,-1 , 0 ])
        e_r = np.array([1  ,0  , 0 ])
        e_l = np.array([-1 ,0  , 0 ])
        e_a = np.array([0  ,0  , 1 ])
        e_b = np.array([0  ,0  ,-1 ])

        vel_u = np_mat3d_normalize_each_line(vel + e_u * 0.1)
        vel_d = np_mat3d_normalize_each_line(vel + e_d * 0.1)
        vel_r = np_mat3d_normalize_each_line(vel + e_r * 0.1)
        vel_l = np_mat3d_normalize_each_line(vel + e_l * 0.1)
        vel_a = np_mat3d_normalize_each_line(vel + e_a * 0.1)
        vel_b = np_mat3d_normalize_each_line(vel + e_b * 0.1)

        proj_u = (vel_u * vec).sum(-1)
        proj_d = (vel_d * vec).sum(-1)
        proj_r = (vel_r * vec).sum(-1)
        proj_l = (vel_l * vec).sum(-1)
        proj_a = (vel_a * vec).sum(-1)
        proj_b = (vel_b * vec).sum(-1)

        _u = ((vec * e_u).sum(-1)>0).astype(np.int)
        _d = ((vec * e_d).sum(-1)>0).astype(np.int)
        _r = ((vec * e_r).sum(-1)>0).astype(np.int)
        _l = ((vec * e_l).sum(-1)>0).astype(np.int)
        _a = ((vec * e_a).sum(-1)>0).astype(np.int)
        _b = ((vec * e_b).sum(-1)>0).astype(np.int)

        proj_u = proj_u + _u*2
        proj_d = proj_d + _d*2
        proj_r = proj_r + _r*2
        proj_l = proj_l + _l*2
        proj_a = proj_a + _a*2
        proj_b = proj_b + _b*2

        dot_stack = np.stack([proj_u, proj_d, proj_r, proj_l, proj_a, proj_b])
        direct = np.argmax(dot_stack, 0)

        action = np.where(direct == 0, 2, 0)
        action += np.where(direct == 1, 4, 0)
        action += np.where(direct == 2, 1, 0)
        action += np.where(direct == 3, 3, 0)
        action += np.where(direct == 4, 5, 0)
        action += np.where(direct == 5, 6, 0)

        return np.expand_dims(action, axis=-1)

    def set_random_target(self, Env_Suffered_Reset):
        """随机目标分配 - 旧版方法"""
        for thread, env_suffered_reset_ in enumerate(Env_Suffered_Reset):
            if env_suffered_reset_:
                invader_attack_target = [None] * self.n_agent
                for i in range(self.n_agent):
                    assigned_target = np.random.randint(low=0, high=self.num_landmarks)
                    invader_attack_target[i] = assigned_target
                self.attack_target[thread] = np.array(invader_attack_target)


class IHDummyAlgorithmFoundation():
    """
    IH场景专用算法 - 针对2D平面优化
    
    特点:
    - 2D坐标简化
    - Numba JIT加速的方向计算
    - 4方向离散动作 (Up/Down/Left/Right)
    - 优化的速度方向判断逻辑
    
    适用场景:
    - 2D平面的入侵者防御任务
    - 需要高性能计算的实时系统
    """
    
    def __init__(self, n_agent, n_thread, space, mcv=None, team=None):
        from config import GlobalConfig
        super().__init__()
        self.n_agent = n_agent
        ScenarioConfig = GlobalConfig.ScenarioConfig
        # ... 初始化代码 ...

    def forward(self, inp, state, mask=None):
        raise NotImplementedError

    def to(self, device):
        return self
    
    def get_previous(self, team_intel):
        info = copy_clone(team_intel['Latest-Obs'])
        done = copy_clone(team_intel['Env-Suffered-Reset'])
        return info, done
        
    def interact_with_env(self, State_Recall):
        """IH算法主交互 - 2D版本，使用JIT加速"""
        info, done = self.get_previous(State_Recall)
        current_step = info[:,0,-1]
        entity_pure_emb = my_view(info[:,0,:-1],shape=[0,-1,5])

        action = np.ones(shape=(info.shape[0], info.shape[1], 1)) * -1

        entity_pos = entity_pure_emb[:, :, (0,1)]
        entity_vel = entity_pure_emb[:, :, (2,3)]

        invader_vel = entity_vel[:, self.invader_uid]
        invader_pos = entity_pos[:, self.invader_uid]
        landmark_pos = entity_pos[:, self.landmark_uid]

        self.set_random_target(current_step)

        n_thread = self.n_thread
        n_agent = self.n_agent
        attack_target =  np.array(self.attack_target)
        self.get_action(action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread)

        assert not (action == -1).any()
        actions_list = []
        for i in range(self.n_agent):
            actions_list.append(action[:, i])
        return np.array(actions_list), None

    @staticmethod
    @jit(nopython=True)
    def get_action(action, attack_target, invader_pos, invader_vel, landmark_pos, n_agent, n_thread):
        """JIT加速的2D动作计算"""
        def Norm(x):
            return np.linalg.norm(x)
        for thread in range(n_thread):
            for agent in range(n_agent):
                speed_vec = invader_vel[thread, agent]
                posit_vec = landmark_pos[thread, attack_target[thread][agent]] - invader_pos[thread, agent]

                posit_norm = Norm(posit_vec)
                if posit_norm != 0:
                    posit_vec = posit_vec / posit_norm

                speed_norm = Norm(speed_vec)
                if speed_norm != 0:
                    speed_vec = speed_vec / speed_norm

                up = np.sum(posit_vec * np.array([0, 1]))
                dn = np.sum(posit_vec * np.array([0, -1]))
                ri = np.sum(posit_vec * np.array([1, 0]))
                le = np.sum(posit_vec * np.array([-1, 0]))

                up_v = np.sum(speed_vec * np.array([0, 1]))
                dn_v = np.sum(speed_vec * np.array([0, -1]))
                ri_v = np.sum(speed_vec * np.array([1, 0]))
                le_v = np.sum(speed_vec * np.array([-1, 0]))

                dot_product = np.array([up, dn, ri, le])
                dot_product_v = np.array([up_v, dn_v, ri_v, le_v])

                bool_ = (dot_product > dot_product_v) & (dot_product > 0)
                direct = bool_.astype(np.int64)

                if np.sum(direct) != 1:
                    direct = np.argmax(dot_product)
                else:
                    direct = np.argmax(direct)

                # 4方向映射: stay[0], left[1], right[2], DOWN[3], Up[4]
                if direct == 0:  # Up
                    action[thread, agent, 0] = 2
                elif direct == 1:  # DOWN
                    action[thread, agent, 0] = 4
                elif direct == 2:  # right
                    action[thread, agent, 0] = 1
                elif direct == 3:  # left
                    action[thread, agent, 0] = 3

    def set_random_target(self, step_env_cnt_cnt):
        """IH版本的随机目标分配"""
        for thread, step_env_cnt in enumerate(step_env_cnt_cnt):
            if step_env_cnt == 0:
                invader_attack_target = [None] * self.n_agent
                for i in range(self.n_agent):
                    assigned_target = np.random.randint(low=0, high=self.num_landmarks)
                    invader_attack_target[i] = assigned_target
                self.attack_target[thread] = np.array(invader_attack_target)
