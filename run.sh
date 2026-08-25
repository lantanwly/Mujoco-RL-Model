#!/usr/bin/env bash
# 统一启动入口:用 rl-mujoco 镜像在 GPU 容器里跑项目里的 Python 脚本。
#
# 用法(在 rl-project 目录下):
#   ./run.sh train.py --env HalfCheetah-v4 --algo sac --timesteps 100000 --save models/cheetah
#   ./run.sh eval.py  --model models/cheetah --env HalfCheetah-v4
#   ./run.sh python3 -c "..."           # 任意命令
#
# 原理:
#   --gpus all        把 GPU 给容器(不加看不到 GPU)
#   -v $PWD:/work     把当前目录共享进容器 → 脚本和模型都持久在宿主机
#   -w /work          容器工作目录设为 /work → 脚本里相对路径直接有效
#   --user            以宿主机用户身份运行 → 挂载目录里新文件不归 root
#   --rm              容器用完即删
set -e
cd "$(dirname "$0")"
IMG="rl-mujoco"

if [ $# -eq 0 ]; then
    echo "用法: ./run.sh <python脚本或命令> [参数...]"
    exit 1
fi

echo ">>> docker run --rm --gpus all --user $(id -u):$(id -g) -v $PWD:/work -w /work $IMG python3 $*"
docker run --rm --gpus all --user "$(id -u):$(id -g)" -v "$PWD:/work" -w /work "$IMG" python3 "$@"
