# evaluate.py
import gymnasium as gym
from stable_baselines3 import PPO
import matplotlib.pyplot as plt
import numpy as np

# 导入我们自定义的环境
from energy_env import EnergyEnv

# --- 1. 加载环境 ---
# (我们只需要它来提供环境结构，模型会覆盖它的行为)
env = EnergyEnv()

# --- 2. 加载训练好的模型 ---
# (确保这个路径与 train.py 中保存的最终模型路径一致)
MODEL_PATH = "ppo_energy_model_final.zip"

try:
    model = PPO.load(MODEL_PATH, env=env)
    print(f"成功加载模型: {MODEL_PATH}")
except Exception as e:
    print(f"加载模型失败: {e}")
    print("请确保您已经运行了 train.py 并且模型已成功保存。")
    exit()

print("\n--- 开始评估 ---")

# --- 3. 准备存储评估数据 ---
obs, _ = env.reset()

# 存储负荷
p_demands = []
q_demands = []
# 存储总产量
p_generations = []
q_generations = []
# 存储误差
p_errors = []
q_errors = []

# 存储6台设备的开关状态 (0或1)
# (3xCHP, 3xGB)
on_off_status = {
    'chp1': [], 'chp2': [], 'chp3': [],
    'gb1': [], 'gb2': [], 'gb3': []
}

# 存储6台设备的功率输出
# (3xCHP-P, 3xCHP-Q, 3xGB-Q)
power_outputs = {
    'chp1_p': [], 'chp2_p': [], 'chp3_p': [],
    'chp1_q': [], 'chp2_q': [], 'chp3_q': [],
    'gb1_q': [], 'gb2_q': [], 'gb3_q': []
}


# --- 4. 运行一个完整的24小时模拟 ---
# (注意：使用 deterministic=True 来获取模型“最有信心”的动作)
for step in range(env.episode_length):
    
    # 核心：模型根据当前状态 obs 预测动作
    action, _states = model.predict(obs, deterministic=True)
    
    # 环境根据动作执行一步
    obs, reward, terminated, truncated, info = env.step(action)
    
    # --- 记录数据 ---
    p_demands.append(info['p_demand'])
    q_demands.append(info['q_demand'])
    p_generations.append(info['p_gen'])
    q_generations.append(info['q_gen'])
    p_errors.append(info['p_error'])
    q_errors.append(info['q_error'])

    # 从 'obs' 中解析设备状态
    # obs[4:10] 是6台设备的开关状态
    chp_on_status = obs[4:7]
    gb_on_status = obs[7:10]
    on_off_status['chp1'].append(chp_on_status[0])
    on_off_status['chp2'].append(chp_on_status[1])
    on_off_status['chp3'].append(chp_on_status[2])
    on_off_status['gb1'].append(gb_on_status[0])
    on_off_status['gb2'].append(gb_on_status[1])
    on_off_status['gb3'].append(gb_on_status[2])

    # 从 'obs' 中解析设备功率 (obs[10:19])
    # 注意：obs中的功率是归一化的(0-1)，我们需要反推回实际值
    # (这部分在 obs 中获取，与 info['p_gen'] 是等价的，我们用 info 里的聚合值来绘图)
    # (我们主要关心上面记录的 on_off_status)
    
    # 打印每一步的详细信息
    print(f"--- Step {step+1} / {env.episode_length} ---")
    print(f"  指令: P={info['p_demand']:.1f}, Q={info['q_demand']:.1f}")
    print(f"  生产: P={info['p_gen']:.1f}, Q={info['q_gen']:.1f}")
    print(f"  误差: P={info['p_error']:.1f}, Q={info['q_error']:.1f}")
    print(f"  开关状态 (CHP 1-3, GB 1-3): {np.round(chp_on_status).astype(int)}, {np.round(gb_on_status).astype(int)}")


    if terminated or truncated:
        break

env.close()

# --- 5. 打印最终总结 ---
avg_p_error = np.mean(np.abs(p_errors))
avg_q_error = np.mean(np.abs(q_errors))
print("\n--- 评估总结 ---")
print(f"平均绝对电误差 (MAE): {avg_p_error:.2f} MW")
print(f"平均绝对热误差 (MAE): {avg_q_error:.2f} MW_th")


# --- 6. 绘制结果图表 ---
print("\n正在生成结果图表...")
t = np.arange(env.episode_length)

# 6.1 主图：负荷跟踪
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), sharex=True)

# 图1: 电负荷跟踪
ax1.plot(t, p_demands, 'r--', label='P Demand (指令)', linewidth=2)
ax1.plot(t, p_generations, 'b-', label='P Generation (PPO生产)', linewidth=2)
ax1.fill_between(t, p_demands, p_generations, color='blue', alpha=0.1, label='P Error')
ax1.set_ylabel('Power (MW)')
ax1.set_title('PPO Agent Load Tracking Performance (24 Hours)')
ax1.legend()
ax1.grid(True)

# 图2: 热负荷跟踪
ax2.plot(t, q_demands, 'r--', label='Q Demand (指令)', linewidth=2)
ax2.plot(t, q_generations, 'g-', label='Q Generation (PPO生产)', linewidth=2)
ax2.fill_between(t, q_demands, q_generations, color='green', alpha=0.1, label='Q Error')
ax2.set_xlabel('Time (Hour)')
ax2.set_ylabel('Heat (MW_th)')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.savefig("ppo_tracking_performance.png")
print(f"跟踪曲线图已保存为 'ppo_tracking_performance.png'")


# 6.2 副图：设备启停决策
fig, ax = plt.subplots(figsize=(12, 5))
device_names = list(on_off_status.keys())
device_status_matrix = np.array([on_off_status[name] for name in device_names])

cax = ax.matshow(device_status_matrix, aspect='auto', cmap='Greens')
fig.colorbar(cax)

ax.set_yticks(np.arange(len(device_names)))
ax.set_yticklabels(device_names)
ax.set_xlabel('Time (Hour)')
ax.set_ylabel('Devices')
ax.set_title('PPO Agent Device On/Off Decisions')
ax.xaxis.set_ticks_position('bottom')

plt.tight_layout()
plt.savefig("ppo_on_off_decisions.png")
print(f"设备决策图已保存为 'ppo_on_off_decisions.png'")

print("\n评估完成。请查看生成的 .png 图表。")
# plt.show() # 如果您在本地运行，可以取消注释这行来直接显示图表