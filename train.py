"""通用 RL 训练脚本。

用法(容器内执行,工作目录 /work):
    python3 train.py --env HalfCheetah-v4 --algo sac --timesteps 100000 --n-envs 8 \
                     --save models/cheetah_sac

说明:
    --gradient-steps 不传时,自动取 n_envs(向量化环境必须同步放大更新密度,否则欠拟合)
    模型保存到挂载卷里 → 落在宿主机,容器删了也不丢
"""
import argparse
import os
import time

import torch
from stable_baselines3 import A2C, PPO, SAC, TD3
from stable_baselines3.common.env_util import make_vec_env

ALGOS = {"sac": SAC, "ppo": PPO, "td3": TD3, "a2c": A2C}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="HalfCheetah-v4")
    ap.add_argument("--algo", default="sac", choices=list(ALGOS))
    ap.add_argument("--timesteps", type=int, default=100_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--gradient-steps", type=int, default=None,
                    help="默认自动取 n_envs,保证向量化后更新密度 1:1")
    ap.add_argument("--save", default="models/exp1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    print(f"GPU 可用: {torch.cuda.is_available()} | {torch.cuda.get_device_name(0)}")
    print(f"[start] {args.algo} @ {args.env}, {args.timesteps} 步, {args.n_envs} 并行环境")

    env = make_vec_env(args.env, n_envs=args.n_envs, seed=args.seed)
    gs = args.gradient_steps or args.n_envs
    # 参数按算法类型区分:off-policy 用 gradient_steps,on-policy 用 n_epochs
    common = dict(seed=args.seed, verbose=0)
    if args.algo in ("sac", "td3"):          # off-policy
        common.update(batch_size=args.batch_size, gradient_steps=gs)
    elif args.algo == "ppo":                 # on-policy
        common.update(batch_size=args.batch_size, n_epochs=10)
    model = ALGOS[args.algo]("MlpPolicy", env, device="cuda", **common)

    t0 = time.time()
    model.learn(total_timesteps=args.timesteps)
    dt = time.time() - t0

    os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
    model.save(args.save)
    print(f"[done] {args.timesteps} 步耗时 {dt:.0f}s ({args.timesteps/dt:.0f} 步/秒)")
    print(f"[saved] {args.save}.zip")


if __name__ == "__main__":
    main()
