"""PPO 策略（stable-baselines3），gate 消融用。

仅在 **mamba 环境**可导入（stable_baselines3 + torch）。
`act(obs, info)` 与 code/policies 其它策略接口一致（info 忽略）。

用法：
    from policies.ppo_policy import PPOPolicy
    p = PPOPolicy(multi_env, seed=0)
    p.train(total_timesteps=20_000)
    a = p.act(obs)
"""
import torch
from stable_baselines3 import PPO

# 64×64 MLP 上 intra-op 多线程只有抖动没有收益（14 线程 2.3× 慢）。
torch.set_num_threads(1)


class PPOPolicy:
    def __init__(self, env, seed: int = 0, n_steps: int = 512, batch_size: int = 128,
                 gamma: float = 0.99, lr: float = 1e-4, ent_coef: float = 0.02,
                 net_arch=(128, 128)):
        # Try-1 稳定性：lr 3e-4→1e-4、ent_coef 0.01→0.02、n_steps 256→512、
        # batch 64→128、target_kl 早停——缓解高维 static 通道上的策略崩溃。
        self.env = env
        self.model = PPO(
            "MlpPolicy", env, seed=seed, n_steps=n_steps, batch_size=batch_size,
            gamma=gamma, learning_rate=lr, ent_coef=ent_coef, target_kl=0.03,
            policy_kwargs={"net_arch": list(net_arch)}, verbose=0,
        )

    def train(self, total_timesteps: int):
        self.model.learn(total_timesteps=total_timesteps)
        return self

    def act(self, obs, info=None) -> int:
        a, _ = self.model.predict(obs, deterministic=True)
        return int(a)
