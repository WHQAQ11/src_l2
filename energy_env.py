# energy_env.py
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from device_models import FleetManager
from config import get_device_config, get_load_profiles, ENV_CONFIG, TOTAL_MAX_P, TOTAL_MAX_Q

class EnergyEnv(gym.Env):
    """
    【V2 - 复合奖励版】
    用于IES调度的Gymnasium环境。
    
    状态 (Observation): 31维
    [
        p_demand_norm, q_demand_norm,           # 当前负荷 (2)
        p_demand_next_norm, q_demand_next_norm, # 下一时刻负荷 (2)
        
        chp1_on, chp2_on, chp3_on,               # CHP 开关状态 (3)
        gb1_on, gb2_on, gb3_on,                 # GB 开关状态 (3)
        
        chp1_p_norm, chp2_p_norm, chp3_p_norm,   # CHP 电功率 (3)
        chp1_q_norm, chp2_q_norm, chp3_q_norm,   # CHP 热功率 (3)
        gb1_q_norm, gb2_q_norm, gb3_q_norm,     # GB 热功率 (3)
        
        chp1_uptime, chp2_uptime, chp3_uptime,  # CHP 运行时间 (3)
        chp1_downtime, chp2_downtime, chp3_downtime, # CHP 停机时间 (3)
        gb1_uptime, gb2_uptime, gb3_uptime,     # GB 运行时间 (3)
        gb1_downtime, gb2_downtime, gb3_downtime  # GB 停机时间 (3)
    ]
    
    动作 (Action): 15维 (不变)
    """
    metadata = {'render_modes': []}

    def __init__(self):
        super().__init__()

        self.device_config = get_device_config()
        self.fleet_manager = FleetManager(self.device_config)

        # 【新增】用于回调访问的 episode info 缓冲区
        self._episode_info_buffer = []

        self.chps = self.fleet_manager.chp_fleet.devices
        self.gbs = self.fleet_manager.gb_fleet.devices
        
        self.chp_p_min = np.array([d.p_min for d in self.chps])
        self.chp_p_max = np.array([d.p_max for d in self.chps])
        self.chp_q_min = np.array([d.q_min for d in self.chps])
        self.chp_q_max = np.array([d.q_max for d in self.chps])
        self.gb_q_min = np.array([d.q_min for d in self.gbs])
        self.gb_q_max = np.array([d.q_max for d in self.gbs])

        self.p_loads, self.q_loads = get_load_profiles(ENV_CONFIG['episode_length'])
        self.episode_length = ENV_CONFIG['episode_length']
        self.max_p_demand = TOTAL_MAX_P
        self.max_q_demand = TOTAL_MAX_Q
        self.gas_price = ENV_CONFIG['gas_price']
        
        # --- 奖励权重 (重要超参数!) ---
        self.W_TRACK = 1.0  # 跟踪误差的权重
        self.W_COST = 0.0001 # 运营成本的权重 (需要仔细调参)

        self.current_step = 0
        
        # --- 内部状态: 跟踪启停时间 ---
        self.device_uptime = np.zeros(len(self.chps) + len(self.gbs), dtype=int)
        self.device_downtime = np.zeros(len(self.chps) + len(self.gbs), dtype=int)
        
        # --- 状态空间 (Observation Space) - 31维 ---
        # (4 负荷 + 6 开关 + 9 功率 + 12 启停时间)
        self.observation_space = spaces.Box(
            low=0.0, high=1.5, shape=(31,), dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(15,), dtype=np.float32
        )

    def _get_state(self):
        """
        获取并归一化当前的环境状态。
        """
        current_idx = min(self.current_step, self.episode_length - 1)
        next_idx = min(self.current_step + 1, self.episode_length - 1)
        
        p_demand = self.p_loads[current_idx]
        q_demand = self.q_loads[current_idx]
        p_demand_next = self.p_loads[next_idx]
        q_demand_next = self.q_loads[next_idx]

        state = [
            p_demand / self.max_p_demand,
            q_demand / self.max_q_demand,
            p_demand_next / self.max_p_demand,
            q_demand_next / self.max_q_demand
        ]

        device_states = self.fleet_manager.get_device_states()
        
        chp_on = [1.0 if s else 0.0 for s in device_states['chp']['is_on']]
        gb_on = [1.0 if s else 0.0 for s in device_states['gb']['is_on']]
        chp_p = device_states['chp']['current_power'] / (self.chp_p_max + 1e-6)
        chp_q = device_states['chp']['current_heat'] / (self.chp_q_max + 1e-6)
        gb_q = device_states['gb']['current_heat'] / (self.gb_q_max + 1e-6)

        state.extend(chp_on)
        state.extend(gb_on)
        state.extend(chp_p)
        state.extend(chp_q)
        state.extend(gb_q)
        
        # --- 新增: 启停时间状态 ---
        # (归一化, 假设24小时是最大值)
        state.extend(self.device_uptime / 24.0)
        state.extend(self.device_downtime / 24.0)

        return np.array(state, dtype=np.float32)

    def _scale_action(self, action_norm, min_val, max_val):
        action_0_to_1 = (action_norm + 1) / 2
        return action_0_to_1 * (max_val - min_val) + min_val

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.fleet_manager.reset_all_devices()
        
        # 重置启停时间
        self.device_uptime = np.zeros(len(self.chps) + len(self.gbs), dtype=int)
        # 假设启动时已停机足够长
        self.device_downtime = np.full(len(self.chps) + len(self.gbs), 99, dtype=int) 
        
        info = {}
        return self._get_state(), info

    def step(self, action):
        prev_device_states = self.fleet_manager.get_device_states()

        # 1. 解码 PPO 的 "意图" (Intent)
        chp_on_intent = [action[0] > 0, action[3] > 0, action[6] > 0]
        gb_on_intent = [action[9] > 0, action[11] > 0, action[13] > 0]

        # 2. 【核心】应用物理约束 (启停时间)
        chp_on_final = []
        all_devices = self.chps + self.gbs
        
        for i in range(len(self.chps)):
            idx = i
            model = self.chps[i]
            is_on = prev_device_states['chp']['is_on'][i]
            intent_on = chp_on_intent[i]
            uptime = self.device_uptime[idx]
            downtime = self.device_downtime[idx]
            
            if intent_on and not is_on: # 意图启动
                if model.can_start(is_on, downtime, model.min_down_time):
                    chp_on_final.append(True)
                else:
                    chp_on_final.append(False) # 启动失败
            elif not intent_on and is_on: # 意图关闭
                if model.can_shutdown(is_on, uptime, model.min_up_time):
                    chp_on_final.append(False)
                else:
                    chp_on_final.append(True) # 关闭失败
            else:
                chp_on_final.append(is_on) # 保持原状
        
        gb_on_final = []
        for i in range(len(self.gbs)):
            idx = i + len(self.chps)
            model = self.gbs[i]
            is_on = prev_device_states['gb']['is_on'][i]
            intent_on = gb_on_intent[i]
            uptime = self.device_uptime[idx]
            downtime = self.device_downtime[idx]

            if intent_on and not is_on: # 意图启动
                if model.can_start(is_on, downtime, model.min_down_time):
                    gb_on_final.append(True)
                else:
                    gb_on_final.append(False) # 启动失败
            elif not intent_on and is_on: # 意图关闭
                if model.can_shutdown(is_on, uptime, model.min_up_time):
                    gb_on_final.append(False)
                else:
                    gb_on_final.append(True) # 关闭失败
            else:
                gb_on_final.append(is_on) # 保持原状

        # 3. 解码功率设定点
        chp_p_actions = self._scale_action(
            np.array([action[1], action[4], action[7]]), self.chp_p_min, self.chp_p_max
        )
        chp_q_actions = self._scale_action(
            np.array([action[2], action[5], action[8]]), self.chp_q_min, self.chp_q_max
        )
        gb_q_actions = self._scale_action(
            np.array([action[10], action[12], action[14]]), self.gb_q_min, self.gb_q_max
        )
        
        # 4. 准备输入给 FleetManager
        actions_dict = {
            'chp_p': chp_p_actions, 'chp_q': chp_q_actions, 'gb': gb_q_actions
        }
        
        states_dict = {
            'chp': {
                'is_on': chp_on_final, # <-- 使用约束后的最终状态
                'current_power': prev_device_states['chp']['current_power'],
                'current_heat': prev_device_states['chp']['current_heat']
            },
            'gb': {
                'is_on': gb_on_final, # <-- 使用约束后的最终状态
                'current_heat': prev_device_states['gb']['current_heat']
            }
        }

        # 5. 执行模拟 (您的 V2 模型)
        results = self.fleet_manager.calculate_all_devices(
            actions_dict, states_dict, gas_price=self.gas_price
        )

        # 6. 聚合总输出
        p_gen = self.fleet_manager.chp_fleet.aggregate_power(results['chp'])
        q_gen_chp = self.fleet_manager.chp_fleet.aggregate_heat(results['chp'])
        q_gen_gb = self.fleet_manager.gb_fleet.aggregate_heat(results['gb'])
        q_gen = q_gen_chp + q_gen_gb

        # 7. 聚合总成本
        chp_fuel_cost = self.fleet_manager.chp_fleet.aggregate_fuel_cost(results['chp'])
        chp_op_cost = self.fleet_manager.chp_fleet.aggregate_op_cost(results['chp'])
        gb_op_cost = self.fleet_manager.gb_fleet.aggregate_op_cost(results['gb'])
        
        # (检查启停成本, 因为您的模型在 'execute' 内部不计算)
        startup_shutdown_cost = 0
        all_final_on_states = chp_on_final + gb_on_final
        all_prev_on_states = prev_device_states['chp']['is_on'] + prev_device_states['gb']['is_on']
        
        for i, model in enumerate(all_devices):
            if all_final_on_states[i] and not all_prev_on_states[i]:
                startup_shutdown_cost += model.startup_cost # 发生了启动
            elif not all_final_on_states[i] and all_prev_on_states[i]:
                startup_shutdown_cost += model.shutdown_cost # 发生了关闭

        total_l2_cost = chp_fuel_cost + chp_op_cost + gb_op_cost + startup_shutdown_cost
        
        # 8. 获取当前指令
        p_demand = self.p_loads[self.current_step]
        q_demand = self.q_loads[self.current_step]

        # 9. 计算【复合奖励】
        # reward = self._calculate_reward(...) # <-- 旧行
        reward, r_track, r_cost = self._calculate_reward(p_gen, q_gen, p_demand, q_demand, total_l2_cost) # <-- 新行

        # ... (第10步 '更新内部状态' 不变) ...
        self.current_step += 1

        # 11. 获取下一时刻状态
        next_state = self._get_state()

        terminated = (self.current_step >= self.episode_length)
        truncated = False 

        # 【修改】将奖励组件和成本添加到 info
        info = {
            'p_gen': p_gen, 'p_demand': p_demand,
            'q_gen': q_gen, 'q_demand': q_demand,
            'p_error': p_gen - p_demand,
            'q_error': q_gen - q_demand,
            # 【关键修复】将 numpy 类型转换为 Python float
            'total_cost': float(total_l2_cost), # <-- 监控总成本
            'reward_track': float(r_track), # <-- 监控跟踪奖励
            'reward_cost': float(r_cost)     # <-- 监控成本奖励
        }

        # 【新增】当 episode 结束时，将 info 保存到缓冲区供回调使用
        if terminated:
            self._episode_info_buffer.append({
                'total_cost': info['total_cost'],
                'reward_track': info['reward_track'],
                'reward_cost': info['reward_cost']
            })

        return next_state, reward, terminated, truncated, info

    def _calculate_reward(self, p_gen, q_gen, p_demand, q_demand, total_l2_cost):
        """
        【V2.3 - 复合奖励函数 (带日志)】
        修复 PPO“为了省钱而放弃跟踪”的问题。
        返回: (总奖励, 跟踪部分, 成本部分)
        """
        
        # --- 1. 计算跟踪误差 ---
        p_error_norm = (p_gen - p_demand) / self.max_p_demand
        q_error_norm = (q_gen - q_demand) / self.max_q_demand
        
        # --- 2. 定义不可容忍的误差阈值 ---
        ERROR_THRESHOLD = 0.15 
        
        # 初始化奖励组件
        reward = 0.0
        reward_track = 0.0
        reward_cost = 0.0
        
        if abs(p_error_norm) > ERROR_THRESHOLD or abs(q_error_norm) > ERROR_THRESHOLD:
            # --- 3. 惩罚区：跟踪失败 ---
            # 此时, 总惩罚都归为“跟踪失败”
            reward_track = -10.0 * (p_error_norm**2 + 1.5 * q_error_norm**2) - 5.0
            reward_cost = 0.0 # 跟踪失败时, 不再考虑成本
            reward = reward_track
        
        else:
            # --- 4. 奖励区：跟踪成功 ---
            
            # 奖励1: 跟踪成功的固定奖励
            reward_track = 1.0
            
            # 奖励2: 成本惩罚 (一个负值)
            reward_cost = - (total_l2_cost * self.W_COST)
            
            # 奖励3: (可选) 额外跟踪奖励
            if abs(p_error_norm) < 0.05 and abs(q_error_norm) < 0.05:
                reward_track += 1.0 # 跟踪得非常好

            # 总奖励 = 跟踪分 + 成本分
            reward = reward_track + reward_cost

        # 返回三个值
        return reward, reward_track, reward_cost