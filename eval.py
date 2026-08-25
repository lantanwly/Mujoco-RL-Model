"""加载训练好的模型并评估平均 reward。

用法:
    python3 eval.py --model models/cheetah_sac --env HalfCheetah-v4 --episodes 5
"""
import argparse

import gymnasium as gym
from stable_baselines3 import A2C, PPO, SAC, TD3

ALGOS = {"sac": SAC, "ppo": PPO, "td3": TD3, "a2c": A2C}


def infer_algo(model_name):
    for name, cls in ALGOS.items():
        if name in model_name.lower():
            return cls
    return SAC


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="模型路径,如 models/cheetah_sac")
    ap.add_argument("--env", default="HalfCheetah-v4")
    ap.add_argument("--episodes", type=int, default=5)
    args = ap.parse_args()

    algo = infer_algo(args.model)
    env = gym.make(args.env)
    model = algo.load(args.model, env=env)

    rets = []
    for ep in range(args.episodes):
        obs, _ = env.reset()
        ret = 0
        for _ in range(1000):
            a, _ = model.predict(obs, deterministic=True)
            obs, r, term, trunc, _ = env.step(a)
            ret += r
            if term or trunc:
                break
        rets.append(ret)
    avg = sum(rets) / len(rets)
    print(f"[eval] {args.env} | {args.episodes} 回合平均 reward = {avg:.1f} | 逐回合 {[int(r) for r in rets]}")


if __name__ == "__main__":
    main()
