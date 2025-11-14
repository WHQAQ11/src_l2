# config.py
import numpy as np

def get_device_config():
    """
    定义3台CHP和3台GB的配置。
    【已更新】使用真实的成本参数。
    """
    
    # --- 真实成本参数 ---
    REAL_COST_POWER = {
        'nos': {'a': 0.0008, 'b': 280, 'c': 50},
        'dps1': {'a': 0.0015, 'b': 300, 'c': 80},
        'dps2': {'a': 0.003, 'b': 320, 'c': 120}
    }
    REAL_COST_HEAT = {'d': 0.001, 'e': 20, 'f': 5}
    WEAR_COST_DPS1 = 500
    WEAR_COST_DPS2 = 500
    OIL_COST_DPS2 = 2000

    # (L2设备配置保持不变，使用您之前设定的真实成本)
    chp_fleet_config = [
        # CHP 1: 大型机组
        {
            'p_min': 50, 'p_max': 200, 'q_min': 40, 'q_max': 160,
            'ramp_rate_p': 100, 'ramp_rate_q': 80,
            'startup_cost': 2000, 'shutdown_cost': 1000, 
            'min_up_time': 2, 'min_down_time': 2,
            'delta_nos': 0.5, 'delta_dps1': 0.4, 'delta_dps2': 0.3,
            'cost_coeffs_power': REAL_COST_POWER,
            'cost_coeffs_heat': REAL_COST_HEAT,
            'wear_cost_dps1': WEAR_COST_DPS1, 
            'wear_cost_dps2': WEAR_COST_DPS2, 
            'oil_cost_dps2': OIL_COST_DPS2,
            'is_heating_season': True
        },
        # CHP 2: 中型机组
        {
            'p_min': 30, 'p_max': 120, 'q_min': 20, 'q_max': 100,
            'ramp_rate_p': 60, 'ramp_rate_q': 50,
            'startup_cost': 1500, 'shutdown_cost': 700,
            'min_up_time': 2, 'min_down_time': 2,
            'delta_nos': 0.5, 'delta_dps1': 0.4, 'delta_dps2': 0.3,
            'cost_coeffs_power': REAL_COST_POWER,
            'cost_coeffs_heat': REAL_COST_HEAT,
            'wear_cost_dps1': WEAR_COST_DPS1, 
            'wear_cost_dps2': WEAR_COST_DPS2, 
            'oil_cost_dps2': OIL_COST_DPS2,
            'is_heating_season': True
        },
        # CHP 3: 小型机组
        {
            'p_min': 20, 'p_max': 80, 'q_min': 10, 'q_max': 70,
            'ramp_rate_p': 40, 'ramp_rate_q': 35,
            'startup_cost': 1000, 'shutdown_cost': 500,
            'min_up_time': 2, 'min_down_time': 2,
            'delta_nos': 0.5, 'delta_dps1': 0.4, 'delta_dps2': 0.3,
            'cost_coeffs_power': REAL_COST_POWER,
            'cost_coeffs_heat': REAL_COST_HEAT,
            'wear_cost_dps1': WEAR_COST_DPS1, 
            'wear_cost_dps2': WEAR_COST_DPS2, 
            'oil_cost_dps2': OIL_COST_DPS2,
            'is_heating_season': True
        }
    ]

    gas_boiler_fleet_config = [
        # GB 1
        {
            'q_min': 10, 'q_max': 100, 'efficiency': 9.5,
            'startup_cost': 100, 'shutdown_cost': 50,
            'min_up_time': 1, 'min_down_time': 1, 'ramp_rate': 100
        },
        # GB 2
        {
            'q_min': 10, 'q_max': 100, 'efficiency': 9.5,
            'startup_cost': 100, 'shutdown_cost': 50,
            'min_up_time': 1, 'min_down_time': 1, 'ramp_rate': 100
        },
        # GB 3
        {
            'q_min': 5, 'q_max': 50, 'efficiency': 9.5,
            'startup_cost': 50, 'shutdown_cost': 25,
            'min_up_time': 1, 'min_down_time': 1, 'ramp_rate': 50
        }
    ]

    return {
        'chp_fleet': chp_fleet_config,
        'gas_boiler_fleet': gas_boiler_fleet_config
    }

def get_load_profiles(episode_length=24):
    """
    【V2 升级 - 解决 P5 和 P10】
    创建动态的、更真实的24小时负荷曲线。
    每次调用都会生成一组新的、带噪声的曲线。
    """
    t = np.arange(episode_length)
    
    # --- 1. 电负荷 (P) ---
    # 模拟早晚双高峰
    base_p = 100
    peak1_p = 100 * np.exp(-((t - 10)**2) / (2 * 2**2)) # 上午10点高峰
    peak2_p = 120 * np.exp(-((t - 19)**2) / (2 * 2**2)) # 晚上19点高峰
    noise_p = np.random.normal(0, 10, episode_length)  # 随机噪声
    p_demand = base_p + peak1_p + peak2_p + noise_p
    # 确保负荷在合理范围内 (总装机 400 MW)
    p_demand = np.clip(p_demand, 50, 350) 
    
    # --- 2. 热负荷 (Q) ---
    # 模拟早晚双高峰
    base_q = 120
    peak1_q = 150 * np.exp(-((t - 8)**2) / (2 * 2**2))  # 早晨8点高峰 (供暖/热水)
    peak2_q = 130 * np.exp(-((t - 20)**2) / (2 * 2**2)) # 晚上20点高峰
    noise_q = np.random.normal(0, 8, episode_length)   # 随机噪声
    q_demand = base_q + peak1_q + peak2_q + noise_q
    # 确保负荷在合理范围内 (总装机 580 MW_th)
    q_demand = np.clip(q_demand, 80, 450)

    return p_demand.astype(np.float32), q_demand.astype(np.float32)

# --- 环境全局配置 ---
# 【修复 P4】注释更新, 这里的 MAX 值用于归一化, 应该略大于可能的峰值
TOTAL_MAX_P = 400  # (3台CHP总装机容量)
TOTAL_MAX_Q = 580  # (3CHP+3GB总装机容量)

ENV_CONFIG = {
    'episode_length': 24, # 模拟24小时
    'max_p_demand': TOTAL_MAX_P, # 用于归一化
    'max_q_demand': TOTAL_MAX_Q,  # 用于归一化
    'gas_price': 4.0 # (元/m³)
}