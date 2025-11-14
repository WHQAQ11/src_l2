# train.py
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
import time
import os
from stable_baselines3.common.monitor import Monitor

# 导入我们自定义的环境
from energy_env import EnergyEnv


# ===============================
# 1. 自定义回调：记录环境的自定义指标
# ===============================
class CustomMetricsCallback(BaseCallback):
    """记录环境 info 中的自定义指标到 TensorBoard"""

    def __init__(self):
        super().__init__()
        self.ep_total_costs = []
        self.ep_reward_tracks = []
        self.ep_reward_costs = []
        self.prev_num_episodes = 0

    def _on_step(self) -> bool:
        # 获取 Monitor 环境
        env = self.model.env

        # 检查 episode 是否完成
        if hasattr(env, 'episode_returns') and len(env.episode_returns) > self.prev_num_episodes:
            # 有新的 episode 完成了
            num_new_episodes = len(env.episode_returns) - self.prev_num_episodes

            # 获取原始环境
            if hasattr(env, 'env'):
                raw_env = env.env

                # 从最后一步的 info 中获取指标
                # 检查是否有缓存的 info 值
                if hasattr(raw_env, '_episode_info_buffer'):
                    # 获取最新的 episode 信息
                    for info_dict in raw_env._episode_info_buffer[-num_new_episodes:]:
                        if 'total_cost' in info_dict:
                            self.logger.record('rollout/total_cost', info_dict['total_cost'])
                        if 'reward_track' in info_dict:
                            self.logger.record('rollout/reward_track', info_dict['reward_track'])
                        if 'reward_cost' in info_dict:
                            self.logger.record('rollout/reward_cost', info_dict['reward_cost'])

            self.prev_num_episodes = len(env.episode_returns)

        return True


# ===============================
# 1. 环境准备
# ===============================
print("Initializing Environment...")
env = EnergyEnv()

# 用 Monitor 包裹环境，记录自定义 info
LOG_DIR = "./ppo_tensorboard_logs/"
os.makedirs(LOG_DIR, exist_ok=True)
env = Monitor(
    env,
    filename=None,
    info_keywords=('total_cost', 'reward_track', 'reward_cost')
)

print("Environment check passed.")


# ===============================
# 2. PPO 模型配置
# ===============================
MODEL_SAVE_PATH = "./models/"
os.makedirs(MODEL_SAVE_PATH, exist_ok=True)

model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    tensorboard_log=LOG_DIR,
    n_steps=2048,
    batch_size=64,
    gamma=0.99,
    gae_lambda=0.95,
    ent_coef=0.01,
    vf_coef=0.5,
    max_grad_norm=0.5,
    learning_rate=3e-4,
    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
    device='cpu'
)

# ===============================
# 3. 训练
# ===============================
TOTAL_TIMESTEPS = 1_000_000

checkpoint_callback = CheckpointCallback(
    save_freq=1_000_000,
    save_path=MODEL_SAVE_PATH,
    name_prefix="ppo_energy_model"
)

# 创建自定义回调实例
metrics_callback = CustomMetricsCallback()

print(f"Starting PPO training for {TOTAL_TIMESTEPS} timesteps...")
start_time = time.time()

model.learn(
    total_timesteps=TOTAL_TIMESTEPS,
    callback=[checkpoint_callback, metrics_callback],
    progress_bar=True
)

end_time = time.time()
print(f"Training finished in {(end_time - start_time)/60:.2f} minutes.")

# 保存最终模型
FINAL_MODEL_PATH = "ppo_energy_model_final"
model.save(FINAL_MODEL_PATH)
print(f"Final model saved to {FINAL_MODEL_PATH}")

# ===============================
# 4. 训练后的评估
# ===============================
print("\n--- Evaluating Trained Model ---")
obs, _ = env.reset()
total_reward = 0
total_p_error = 0
total_q_error = 0
total_cost_eval = 0

# 获取原始环境
raw_env = env.env

for step in range(raw_env.episode_length):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    total_reward += reward
    total_p_error += abs(info['p_error'])
    total_q_error += abs(info['q_error'])
    total_cost_eval += info['total_cost']

    print(f"Step {step+1}:")
    print(f"  Demand: P={info['p_demand']:.1f}, Q={info['q_demand']:.1f}")
    print(f"  Gen   : P={info['p_gen']:.1f}, Q={info['q_gen']:.1f}")
    print(f"  Error : P={info['p_error']:.1f}, Q={info['q_error']:.1f} | Cost: {info['total_cost']:.0f} | Reward: {reward:.2f}")

    if terminated or truncated:
        break

print("\n--- Evaluation Summary ---")
print(f"Total Reward: {total_reward:.2f}")
print(f"Total Cost: {total_cost_eval:.2f}")
print(f"Average P Error: {total_p_error / raw_env.episode_length:.2f} MW")
print(f"Average Q Error: {total_q_error / raw_env.episode_length:.2f} MW_th")

env.close()
