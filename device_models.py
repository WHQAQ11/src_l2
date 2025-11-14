# device_models.py

"""
============================================================================
【热力子系统设备模型 - 仅包含CHP和GB】
============================================================================
专注于热力子系统优化的核心设备：
- CHP: 热电联产机组
- GasBoiler: 燃气锅炉
============================================================================"""
import numpy as np

class CHP:
    """
    【V2 - 热电解耦 CHP 模型】 - 基于文献的深度调峰热电联产机组

    该模型实现了文献[8]中的几个关键特性：
    1. 分段燃料成本: NOS, DPS1, DPS2 区间的成本系数不同 [cite: 204, 206, 207]
    2. 深度调峰成本: 磨损成本 + 燃油成本 [cite: 171, 168]
    3. 启停成本和最小运行时间约束
    4. 热电解耦特性 (独立的P/Q控制和成本) [cite: 85, 221]
    """
    def __init__(self,
                 p_min, # 最小电出力 [MW]
                 p_max, # 最大电出力 [MW]
                 q_min, # 【V2新增】最小热出力 [MW_th]
                 q_max, # 【V2新增】最大热出力 [MW_th]
                 ramp_rate_p, # 电爬坡率 [MW/h]
                 ramp_rate_q, # 【V2新增】热爬坡率 [MW_th/h]
                 # heat_to_power_ratio=0.8, # 【V2移除】
                 startup_cost=100,
                 shutdown_cost=100,
                 min_up_time=2,
                 min_down_time=2,

                 # --- 深度调峰的负荷因子 (百分比)
                 delta_nos: float = 0.5,
                 delta_dps1: float = 0.4,
                 delta_dps2: float = 0.3,

                 # --- 成本系数 (a*P^2 + b*P + c)
                 cost_coeffs_power: dict = {
                     'nos': {'a': 0.0008, 'b': 280, 'c': 50},
                     'dps1': {'a': 0.0015, 'b': 300, 'c': 80},
                     'dps2': {'a': 0.003, 'b': 320, 'c': 120}
                 },

                 # 【V2新增】热力生产的额外成本系数 (d*Q^2 + e*Q + f)
                 # 模拟文献[8]中的 "additional fuel cost" [cite: 220, 221]
                 cost_coeffs_heat: dict = {
                     'd': 0.001, 'e': 20, 'f': 5
                 },

                 # --- 深度调峰额外成本
                 wear_cost_dps1: float = 500,
                 wear_cost_dps2: float = 500,
                 oil_cost_dps2: float = 2000,

                 # --- 供暖季相关
                 is_heating_season: bool = False,
                 # heating_season_cost_multiplier: float = 1.2, # V2移除,被cost_coeffs_heat替代
    ):
        # 1. 基本参数
        self.p_min = p_min
        self.p_max = p_max
        self.q_min = q_min # V2
        self.q_max = q_max # V2
        self.ramp_rate_p = ramp_rate_p
        self.ramp_rate_q = ramp_rate_q # V2

        self.startup_cost = startup_cost
        self.shutdown_cost = shutdown_cost
        self.min_up_time = min_up_time
        self.min_down_time = min_down_time

        # 2. 深度调峰参数
        self.delta_nos = delta_nos
        self.delta_dps1 = delta_dps1
        self.delta_dps2 = delta_dps2

        # 3. 成本系数
        self.cost_coeffs_power = cost_coeffs_power
        self.cost_coeffs_heat = cost_coeffs_heat # V2
        self.wear_cost_dps1 = wear_cost_dps1
        self.wear_cost_dps2 = wear_cost_dps2
        self.oil_cost_dps2 = oil_cost_dps2

        # 4. 供暖季参数
        self.is_heating_season = is_heating_season
        # self.heating_season_cost_multiplier = heating_season_cost_multiplier

        # 5. 内部状态
        self.p_actual = 0.0
        self.q_actual = 0.0 # V2
        self.is_on = False

    @staticmethod
    def can_start(is_on, downtime, min_down_time):
        # 【V13.0 修改】禁用min_down_time约束，允许随时启动
        return (not is_on) and (downtime >= min_down_time)
        # return (not is_on)  # 只要设备未运行，就可以启动

    @staticmethod
    def can_shutdown(is_on, uptime, min_up_time):
        # 【V13.0 修改】禁用min_up_time约束，允许随时关闭
        return is_on and (uptime >= min_up_time)
        # return is_on  # 只要设备运行中，就可以关闭

    def execute(self, p_setpoint, q_setpoint, is_on, previous_power=None, previous_heat=None):
        """
        【V2 修改 + V8 启动约束修复】执行一个时间步的机组调度 (P/Q解耦)

        Args:
            p_setpoint: 目标电出力 [MW]
            q_setpoint: 【V2新增】目标热出力 [MW_th]
            is_on: 当前开关状态
            previous_power: 上一时刻电功率 [MW]
            previous_heat: 【V2新增】上一时刻热功率 [MW_th]

        Returns:
            dict: 包含电出力、热出力、成本等的详细结果
        """
        # 1. 更新开关状态
        self.is_on = is_on
        if not is_on:
            self.p_actual = 0.0
            self.q_actual = 0.0 # V2
            return {
                'p_actual': 0.0,
                'q_prod': 0.0,
                'fuel_cost': 0.0,
                'op_cost': 0.0,
                'startup_occurred': False,
                # V2 修正: 关停检测应基于 previous_power 或 previous_heat
                'shutdown_occurred': (previous_power is not None and previous_power > 0)
            }

        # --- 2. 电力功率限制和爬坡约束 【V8 修复：处理启动时的ramp_rate < p_min矛盾】---
        if previous_power is not None and previous_power > 0:
            # 运行中的机组：应用正常的爬坡约束
            max_increase_p = min(previous_power + self.ramp_rate_p, self.p_max)
            max_decrease_p = max(previous_power - self.ramp_rate_p, self.p_min)
            p_max_ramp = max_increase_p
            p_min_ramp = max_decrease_p
        elif previous_power is not None and previous_power == 0:
            # 启动情况：从0开始
            # 如果 ramp_rate_p < p_min，启动约束应该使用 max(ramp_rate_p, p_min)
            # 这意味着启动时可以超过标准爬坡率来满足最小功率要求
            p_min_ramp = max(self.ramp_rate_p, self.p_min)  # 【关键修复】
            p_max_ramp = self.p_max
        else:
            # 冷启动（无previous_power信息）：允许任意范围内启动
            p_min_ramp = self.p_min
            p_max_ramp = self.p_max

        p_setpoint = np.clip(p_setpoint, p_min_ramp, p_max_ramp)
        self.p_actual = p_setpoint

        # --- 3. 【V-Review 修复】热力功率限制和爬坡约束 (逻辑与电力P保持一致) ---
        if previous_heat is not None and previous_heat > 0:
            # 运行中的机组：应用正常的爬坡约束
            max_increase_q = min(previous_heat + self.ramp_rate_q, self.q_max)
            max_decrease_q = max(previous_heat - self.ramp_rate_q, self.q_min)
            q_max_ramp = max_increase_q
            q_min_ramp = max_decrease_q
        elif previous_heat is not None and previous_heat == 0:
            # 启动情况：从0开始
            # 复制 V8 对电力的关键修复：
            # 启动时可以超过标准爬坡率来满足最小热力要求
            q_min_ramp = max(self.ramp_rate_q, self.q_min) # 【关键修复】
            q_max_ramp = self.q_max
        else:
            # 冷启动（无previous_heat信息）：允许任意范围内启动
            q_max_ramp = self.q_max
            q_min_ramp = self.q_min
        # --- 修复结束 ---

        q_setpoint = np.clip(q_setpoint, q_min_ramp, q_max_ramp)
        self.q_actual = q_setpoint

        # --- 4. 计算分段电力燃料成本 ---
        load_factor = self.p_actual / self.p_max
        cost_coeff_p = self._get_cost_coeff_by_load(load_factor)
        fuel_cost_p = cost_coeff_p['a'] * (self.p_actual ** 2) + cost_coeff_p['b'] * self.p_actual + cost_coeff_p['c']

        # --- 5. 【V2 修改】计算热力额外燃料成本 ---
        # 遵循文献[8]，热力成本仅在供暖季计算为额外成本 [cite: 217, 221]
        fuel_cost_q = 0.0
        if self.is_heating_season and self.q_actual > 0:
            cost_coeff_q = self.cost_coeffs_heat
            fuel_cost_q = cost_coeff_q['d'] * (self.q_actual ** 2) + cost_coeff_q['e'] * self.q_actual + cost_coeff_q['f']

        # --- 6. 深度调峰额外成本 (仅与电力负荷因子相关) ---
        dps_cost = 0.0
        if load_factor < self.delta_nos:    # DPS2 区间
            dps_cost += self.wear_cost_dps2 + self.oil_cost_dps2
        elif load_factor < self.delta_dps1: # DPS1 区间
            dps_cost += self.wear_cost_dps1

        # --- 7. 总成本 ---
        # 总燃料成本 = 电力成本 + 额外热力成本
        total_fuel_cost = fuel_cost_p + fuel_cost_q
        # 总运行成本 = 深度调峰磨损/燃油成本
        total_op_cost = dps_cost

        # V2 修正: 启动检测
        startup_occurred = (previous_power is None or previous_power == 0) and self.p_actual > 0

        return {
            'p_actual': self.p_actual,
            'q_prod': self.q_actual,        # V2: q_prod 现在是 q_actual
            'fuel_cost': total_fuel_cost,   # V2: 这是 P+Q 的总燃料成本
            'op_cost': total_op_cost,       # V2: 这是DPS的额外成本
            'startup_occurred': startup_occurred,
            'shutdown_occurred': False
        }

    def _get_cost_coeff_by_load(self, load_factor):
        """
        根据负荷因子获取电力成本系数 [cite: 204, 206, 207]
        """
        if load_factor >= self.delta_nos:
            return self.cost_coeffs_power['nos']
        elif load_factor >= self.delta_dps1:
            return self.cost_coeffs_power['dps1']
        else:
            return self.cost_coeffs_power['dps2']

class GasBoiler:
    """
    【燃气锅炉模型】

    简化但实用的燃气锅炉模型：
    - 线性效率模型
    - 启停成本和最小运行时间
    - 快速响应特性
    """
    def __init__(self,
                 q_min, # 最小热出力 [MW_th]
                 q_max, # 最大热出力 [MW_th]
                 efficiency=9.5, # 热效率 [kWh_th / m³_gas]
                 startup_cost=50, # 启动成本 [元]
                 shutdown_cost=25, # 关停成本 [元]
                 min_up_time=1, # 最小运行时间 [h]
                 min_down_time=1, # 最小停机时间 [h]
                 ramp_rate=None): # 爬坡率 [MW_th/h]，None表示无限制

        self.q_min = q_min
        self.q_max = q_max
        self.efficiency = efficiency
        self.startup_cost = startup_cost
        self.shutdown_cost = shutdown_cost
        self.min_up_time = min_up_time
        self.min_down_time = min_down_time
        self.ramp_rate = ramp_rate

        # 内部状态
        self.q_actual = 0.0
        self.is_on = False

    @staticmethod
    def can_start(is_on, downtime, min_down_time):
        # 【V13.0 修改】禁用min_down_time约束，允许随时启动
        return (not is_on) and (downtime >= min_down_time)
        # return (not is_on)  # 只要设备未运行，就可以启动

    @staticmethod
    def can_shutdown(is_on, uptime, min_up_time):
        # 【V13.0 修改】禁用min_up_time约束，允许随时关闭
        return is_on and (uptime >= min_up_time)
        # return is_on  # 只要设备运行中，就可以关闭

    def execute(self, q_setpoint, is_on, previous_heat=None, gas_price=4.0):
        """
        【V8 修复】执行一个时间步的锅炉调度

        Args:
            q_setpoint: 目标热出力 [MW_th]
            is_on: 当前开关状态
            previous_heat: 上一时刻热出力 [MW_th]
            gas_price: 天然气价格 [元/m³]

        Returns:
            dict: 包含热出力、成本等的详细结果
        """
        # 1. 更新开关状态
        self.is_on = is_on
        if not is_on:
            self.q_actual = 0.0
            return {
                'q_prod': 0.0,
                'op_cost': 0.0,
                'startup_occurred': False,
                'shutdown_occurred': previous_heat > 0 and q_setpoint == 0
            }

        # 2. 热出力限制和爬坡约束 【V8 修复：处理启动时的ramp_rate < q_min矛盾】
        if previous_heat is not None and previous_heat > 0 and self.ramp_rate is not None:
            # 运行中的锅炉：应用正常的爬坡约束
            max_increase = min(previous_heat + self.ramp_rate, self.q_max)
            max_decrease = max(previous_heat - self.ramp_rate, self.q_min)
            q_max_ramp = max_increase
            q_min_ramp = max_decrease
        elif previous_heat is not None and previous_heat == 0 and self.ramp_rate is not None:
            # 启动情况：从0开始
            # 如果 ramp_rate < q_min，启动约束应该使用 max(ramp_rate, q_min)
            q_min_ramp = max(self.ramp_rate, self.q_min)  # 【关键修复】
            q_max_ramp = self.q_max
        else:
            # 冷启动或无ramp_rate限制：允许任意范围内启动
            q_max_ramp = self.q_max
            q_min_ramp = self.q_min

        q_setpoint = np.clip(q_setpoint, q_min_ramp, q_max_ramp)
        self.q_actual = q_setpoint

        # 3. 计算运行成本 (基于燃气消耗)
        # gas_consumption [m³/h] = q_prod [MW_th] / efficiency [kWh_th/m³] * 1000 [kWh/MW]
        gas_consumption = self.q_actual / self.efficiency * 1000
        op_cost = gas_consumption * gas_price

        return {
            'q_prod': self.q_actual,
            'op_cost': op_cost,
            'startup_occurred': previous_heat == 0 and q_setpoint > 0,
            'shutdown_occurred': False,
            'gas_consumption': gas_consumption  # [m³/h]
        }

class DeviceFleet:
    """
    设备舰队基类

    为同类型设备提供统一的管理接口
    """
    def __init__(self, devices_config):
        """
        初始化设备舰队

        Args:
            devices_config: 设备配置列表
        """
        self.devices = []
        self.n_units = len(devices_config)

        # 从配置创建设备实例
        for config in devices_config:
            device = self._create_device(config)
            self.devices.append(device)

    def _create_device(self, config):
        """
        子类需要实现此方法，根据配置创建具体设备
        """
        raise NotImplementedError

    def aggregate_power(self, results):
        """
        聚合所有设备的电出力

        Args:
            results: 设备执行结果列表

        Returns:
            float: 总电出力 [MW]
        """
        total = 0.0
        for result in results:
            total += result.get('p_actual', 0.0)
        return total

    def aggregate_heat(self, results):
        """
        聚合所有设备的热出力

        Args:
            results: 设备执行结果列表

        Returns:
            float: 总热出力 [MW_th]
        """
        total = 0.0
        for result in results:
            total += result.get('q_prod', 0.0)
        return total

    def aggregate_fuel_cost(self, results):
        """
        聚合所有设备的燃料成本

        Args:
            results: 设备执行结果列表

        Returns:
            float: 总燃料成本 [元]
        """
        total = 0.0
        for result in results:
            total += result.get('fuel_cost', 0.0)
        return total

    def aggregate_op_cost(self, results):
        """
        聚合所有设备的运行成本

        Args:
            results: 设备执行结果列表

        Returns:
            float: 总运行成本 [元]
        """
        total = 0.0
        for result in results:
            total += result.get('op_cost', 0.0)
        return total

class CHPFleet(DeviceFleet):
    """
    CHP设备舰队管理器 (V2 - 支持热电解耦)
    """
    def _create_device(self, config):
        # 处理p_min_ratio的情况
        p_min = config.get('p_min') if 'p_min' in config else config['p_max'] * config['p_min_ratio']
        # 【V2新增】处理q_min_ratio
        q_min = config.get('q_min') if 'q_min' in config else config['q_max'] * config.get('q_min_ratio', 0.0)

        return CHP(
            p_min=p_min,
            p_max=config['p_max'],
            q_min=q_min, # V2
            q_max=config['q_max'], # V2
            ramp_rate_p=config['ramp_rate_p'], # V2: 重命名
            ramp_rate_q=config['ramp_rate_q'], # V2
            # heat_to_power_ratio=... # V2: 移除
            startup_cost=config['startup_cost'],
            shutdown_cost=config['shutdown_cost'],
            min_up_time=config['min_up_time'],
            min_down_time=config['min_down_time'],
            delta_nos=config['delta_nos'],
            delta_dps1=config['delta_dps1'],
            delta_dps2=config['delta_dps2'],
            cost_coeffs_power=config['cost_coeffs_power'], # V2: 重命名
            cost_coeffs_heat=config['cost_coeffs_heat'], # V2
            wear_cost_dps1=config['wear_cost_dps1'],
            wear_cost_dps2=config['wear_cost_dps2'],
            oil_cost_dps2=config['oil_cost_dps2'],
            is_heating_season=config['is_heating_season']
        )

    def calculate_fleet(self, p_actions, q_actions, states, gas_price=None):
        """
        【V2 修改】计算整个CHP舰队的输出
        现在接受 p_actions 和 q_actions

        Args:
            p_actions: 电力动作列表 (功率设定值)
            q_actions: 【V2新增】热力动作列表 (热出力设定值)
            states: 状态列表 (开关状态、运行时间等)
            gas_price: 天然气价格 [元/m³]

        Returns:
            list: 每台设备的执行结果
        """
        results = []

        for i, device in enumerate(self.devices):
            p_action = p_actions[i] if i < len(p_actions) else 0.0
            q_action = q_actions[i] if i < len(q_actions) else 0.0 # V2

            is_on = states['is_on'][i] if 'is_on' in states and i < len(states['is_on']) else False
            prev_power = states['current_power'][i] if 'current_power' in states and i < len(states['current_power']) else None
            prev_heat = states['current_heat'][i] if 'current_heat' in states and i < len(states['current_heat']) else None # V2

            result = device.execute(p_action, q_action, is_on, prev_power, prev_heat)
            results.append(result)

        return results

class GasBoilerFleet(DeviceFleet):
    """
    燃气锅炉设备舰队管理器
    """
    def _create_device(self, config):
        # 处理q_min_ratio的情况
        q_min = config.get('q_min') if 'q_min' in config else config['q_max'] * config['q_min_ratio']

        return GasBoiler(
            q_min=q_min,
            q_max=config['q_max'],
            efficiency=config['efficiency'],
            startup_cost=config['startup_cost'],
            shutdown_cost=config['shutdown_cost'],
            min_up_time=config['min_up_time'],
            min_down_time=config['min_down_time'],
            ramp_rate=config.get('ramp_rate')
        )

    def calculate_fleet(self, actions, states, gas_price=4.0):
        """
        计算整个GB舰队的输出

        Args:
            actions: 动作列表 (热出力设定值)
            states: 状态列表 (开关状态、运行时间等)
            gas_price: 天然气价格 [元/m³]

        Returns:
            list: 每台设备的执行结果
        """
        results = []

        for i, device in enumerate(self.devices):
            action = actions[i] if i < len(actions) else 0.0
            is_on = states['is_on'][i] if 'is_on' in states and i < len(states['is_on']) else False
            prev_heat = states['current_heat'][i] if 'current_heat' in states and i < len(states['current_heat']) else None

            result = device.execute(action, is_on, prev_heat, gas_price or 4.0)
            results.append(result)

        return results

class FleetManager:
    """
    热力子系统舰队管理器 (V2 - 支持热电解耦)
    """
    def __init__(self, config):
        """
        初始化热力舰队管理器

        Args:
            config: 设备配置字典，包含CHP和GB的Fleet配置
        """
        # 只初始化热力相关设备
        self.chp_fleet = CHPFleet(config.get('chp_fleet', [])) if config.get('chp_fleet') else None
        self.gb_fleet = GasBoilerFleet(config.get('gas_boiler_fleet', [])) if config.get('gas_boiler_fleet') else None

        # 移除电解槽和燃料电池相关设备
        self.el_fleet = None
        self.fc_fleet = None

    def get_total_units(self):
        """获取热力设备总数量"""
        total = 0
        if self.chp_fleet:
            total += self.chp_fleet.n_units
        if self.gb_fleet:
            total += self.gb_fleet.n_units
        return total

    def calculate_all_devices(self, actions_dict, states_dict, gas_price=None, h2_available=None):
        """
        【V2 修改】计算所有热力设备的输出
        """
        results = {}

        # 计算CHP舰队
        if self.chp_fleet and 'chp_p' in actions_dict and 'chp_q' in actions_dict and 'chp' in states_dict:
            chp_p_actions = actions_dict['chp_p'] # V2: 需要电动作
            chp_q_actions = actions_dict['chp_q'] # V2: 需要热动作
            chp_states = states_dict['chp']

            # V2: 同时传递 P 和 Q 动作
            results['chp'] = self.chp_fleet.calculate_fleet(chp_p_actions, chp_q_actions, chp_states, gas_price)

        # 计算GB舰队
        if self.gb_fleet and 'gb' in actions_dict and 'gb' in states_dict:
            gb_actions = actions_dict['gb']
            gb_states = states_dict['gb']
            results['gb'] = self.gb_fleet.calculate_fleet(gb_actions, gb_states, gas_price)

        return results

    def get_device_states(self):
        """【V2 修改】获取所有设备的当前状态"""
        states = {}

        # CHP状态
        if self.chp_fleet:
            chp_states = {
                'current_power': [device.p_actual for device in self.chp_fleet.devices],
                'current_heat': [device.q_actual for device in self.chp_fleet.devices], # V2: 新增
                'is_on': [device.is_on for device in self.chp_fleet.devices]
            }
            states['chp'] = chp_states

        # GB状态
        if self.gb_fleet:
            gb_states = {
                'current_heat': [device.q_actual for device in self.gb_fleet.devices],
                'is_on': [device.is_on for device in self.gb_fleet.devices]
            }
            states['gb'] = gb_states

        return states

    def reset_all_devices(self):
        """【V2 修改】重置所有设备状态"""
        if self.chp_fleet:
            for device in self.chp_fleet.devices:
                device.p_actual = 0.0
                device.q_actual = 0.0 # V2: 新增
                device.is_on = False

        if self.gb_fleet:
            for device in self.gb_fleet.devices:
                device.q_actual = 0.0
                device.is_on = False