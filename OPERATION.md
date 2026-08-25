# RL 项目操作指南(每步附「为什么」)

> 配套项目:`/home/test/rl-project/`(train.py / eval.py / run.sh)
> 配套环境:`rl-mujoco` 镜像。所有操作都在项目目录下执行:
> `cd /home/test/rl-project`

**这份指南的原则**:每个操作都问自己三件事——
1. 我要做什么?
2. 命令是什么?
3. **为什么这么做?**(答不上来,说明没真懂)

---

## 1. 启动训练

```bash
./run.sh train.py --env HalfCheetah-v4 --algo sac --timesteps 100000 \
                  --n-envs 8 --save models/cheetah_sac
```

**发生了什么**(`run.sh` 实际执行):

```bash
docker run --rm --gpus all --user 1001:1001 \
       -v /home/test/rl-project:/work -w /work \
       rl-mujoco python3 train.py --env ... --save models/cheetah_sac
```

| 参数 | 为什么要有它 |
|---|---|
| `--gpus all` | 没有它,容器里 `torch.cuda.is_available()` 就是 False,训练全跑 CPU |
| `-v $PWD:/work` | 挂载卷。容器里写的文件(模型 .zip)落在这里=宿主机,`--rm` 删容器也不丢 |
| `-w /work` | 把容器工作目录设为 /work,这样脚本里的相对路径 `models/...` 才指对地方 |
| `--user 1001:1001` | 以你的身份运行,新建的模型文件属主是你,不是 root(否则你删起来要 sudo) |
| `--rm` | 跑完自动删容器,不留垃圾(一次性任务标配) |
| 镜像名 `rl-mujoco` | 用哪个环境模板。换环境=换镜像,脚本逻辑不用动 |

**为什么先跑小步数冒烟**:新配置第一次跑,先用 `--timesteps 2000` 确认整条链路(起容器→训练→存模型)没报错,再放全量。省得跑 13 分钟发现参数写错了。

**训练前检查清单**:
```bash
docker images | grep rl-mujoco   # 环境在不在
df -h /                          # 磁盘够不够(一个模型 ~140KB,训练过程 ~1GB 不到,够)
nvidia-smi --query-gpu=name --format=csv,noheader   # GPU 能不能看见
```

---

## 2. 监控训练(进行中)

```bash
docker ps              # 容器还在 = 训练没结束
docker ps -a           # 看所有容器(含已退出)
watch -n 2 nvidia-smi  # 实时看 GPU(Util 升高 / 显存 ~500MB = 在算)
```

**为什么看不到训练进度条?**
我们的 `train.py` 只在 `learn()` 结束后才 print。SB3 内部有进度条,但被我们 grep 掉了,且非交互环境不显示。所以「没输出」是正常的,不代表卡住。

**怎么判断它活着还是卡了?**

| 观察 | 含义 |
|---|---|
| `docker ps` 显示 `Up X minutes` | 正常,在跑 |
| `nvidia-smi` 里 GPU Util > 0 | 在更新网络 |
| 宿主 8 核 CPU 有占用(容器内 MuJoCo) | 在采样 |
| 以上全零、且容器状态是 `Exited` | 已经结束 |

**估算剩余时间**:`--timesteps 100000` / (上次同配置的步/秒)。同机上次是 ~123 步/秒 → 约 13 分钟。机器越忙越慢。

**什么时候算完成**:
```bash
ls -l models/                      # 出现 cheetah_sac.zip = 训练完成并保存
docker ps                          # 容器自动消失(--rm)
```

---

## 3. 停止 / 中断训练

```bash
docker ps                          # 记下 CONTAINER ID
docker stop <ID>                   # 优雅停止(SIGTERM),脚本能收尾
docker kill <ID>                   # 强制停止(SIGKILL),立即死
```

**为什么优先用 `stop` 而不是 `kill`?**
`stop` 发 SIGTERM,程序有机会自己收尾;`kill` 发 SIGKILL,进程直接被砍。对训练来说**两者都不会保存模型**(模型只在 `learn()` 正常跑完才 save),但强停可能留下写了一半的文件。

**重要**:模型只在训练**正常结束**时保存。中途停 = 这次白跑,`models/` 里不会出现 `.zip`。这是设计使然——下次加个「每 N 步自动存 checkpoint」就能抗中断(进阶玩法)。

**为什么刚才那个容器我不让你管**:它带 `--rm`,训练结束自动删;你不手动停它就自己清理。

---

## 4. 评估模型

```bash
./run.sh eval.py --model models/cheetah_sac --env HalfCheetah-v4 --episodes 5
```

**为什么 `--model` 不带 `.zip` 后缀?**
SB3 的 `load()` 会自动补 `.zip`,所以传 `models/cheetah_sac` 即可。多传个 `.zip` 也行。

**为什么评估的 env 必须和训练一致?**
模型学的是「HalfCheetah 的观测→动作映射」,喂给它别的环境状态,输出没意义。换环境评估 = 测模型泛化能力,那是另一个目的。

**为什么用 `deterministic=True` 预测?**
训练时有探索噪声(动作随机),评估时关掉噪声,才能反映策略真实水平(稳定、可复现)。否则同样的模型每次评估分数乱跳。

**怎么读结果**:`3 回合平均 reward = 4271` → 每回合 1000 步,reward 主要奖励前向速度,4000+ 代表已学会奔跑;负数 = 没学会(等于随机)。

---

## 5. 管理模型文件

```bash
ls -l models/                      # 模型归你所有(--user 的功劳)
cp models/cheetah_sac.zip ~/backup/   # 备份到项目外,防手滑
```

**为什么 `--user` 很重要?** 不加它,容器以 root 跑,新建文件属主是 root,你(普通用户)想删/改就得 sudo。加了 `--user $(id -u):$(id -g)` 就全是你的。

**为什么 `--rm` 容器里直接存的模型会丢?** 容器的可写层是临时的,容器一删全没。只有**挂载卷**里的文件会留下来。这就是为什么所有 `--save` 都写到 `/work/models/`(= 宿主机 `models/`)。

**磁盘占用**:`docker system df` 看 Docker 吃了多少盘(镜像占大头);`docker rmi <镜像>` 删镜像、`docker image prune -a` 批量清。模型文件本身只有几百 KB。

---

## 6. 换环境 / 算法 / 参数

```bash
./run.sh train.py --env Ant-v4 --algo ppo --timesteps 50000 --save models/ant_ppo
```

**CLI 参数总表**:

| 参数 | 含义 | 建议 |
|---|---|---|
| `--env` | 训练环境(gymnasium 名称) | 先查这个名字存在:`python3 -c "import gymnasium as g; g.make('Ant-v4')"` |
| `--algo` | sac / ppo / td3 / a2c | 连续控制用 sac;想快速看效果用 ppo |
| `--timesteps` | 总训练步数 | 越大越强;HalfCheetah 要 30 万+ 才到最佳 |
| `--n-envs` | 并行环境数 | 最多别超 CPU 核数(8);越多采样越快 |
| `--batch-size` | 梯度更新批次 | 小 MLP 下大批次(1024)摊销启动开销更快 |
| `--gradient-steps` | 每轮采样的更新次数 | 不传=自动取 n_envs,保证向量化后更新密度 1:1 |
| `--seed` | 随机种子 | 固定后结果可复现,对比实验用 |
| `--save` | 模型保存路径 | 必须写在挂载卷里(默认 models/) |

**为什么算法和环境要配对?**
- 动作空间**离散**(CartPole):PPO / DQN
- 动作空间**连续**(HalfCheetah 的关节力矩):SAC / TD3 / PPO
- 传错会报错或效果很差,别硬试。

**为什么向量化要 `--n-envs` 和 `gradient_steps` 一起调?**
数据多 8 倍,更新密度不变就欠拟合(之前 reward 掉到 20 的教训)。`train.py` 默认 `gradient_steps=n_envs`,让「采 8 步 = 更新 8 次」保持 1:1。

---

## 7. 常见故障速查(含原因)

| 现象 | 原因 | 处理 |
|---|---|---|
| `cuda_available=False` | 容器没 `--gpus all` | 用 run.sh,别手写 docker run 漏参数 |
| `ModuleNotFoundError` | 镜像里没这个库 | 在 Dockerfile 加 `RUN pip3 install ...` 重新 build;或先 `docker run rl-mujoco pip3 install ...` 试 |
| 模型文件是 root 所有 | 手写的 docker run 没加 `--user` | 用 run.sh |
| 训练 reward 不涨 | 算法/环境不匹配、学习率不对 | 换算法;调 `--learning-rate`(脚本里可加) |
| `docker: Error ... cannot allocate memory` | 一次开太多容器 | `docker ps -a` 清掉旧的 |
| 磁盘快满 | 镜像+旧容器堆积 | `docker system df`;`docker rmi` 无用的镜像 |

---

## 8. 一页速查

```bash
cd /home/test/rl-project

# 冒烟测试(几十秒验证链路)
./run.sh train.py --env CartPole-v1 --algo ppo --timesteps 2000 --n-envs 4 --save models/smoke

# 正式训练
./run.sh train.py --env HalfCheetah-v4 --algo sac --timesteps 100000 --n-envs 8 --save models/cheetah

# 监控
docker ps && watch -n 2 nvidia-smi

# 评估
./run.sh eval.py --model models/cheetah --env HalfCheetah-v4 --episodes 5

# 停止(ID 从 docker ps 拿)
docker stop <CONTAINER_ID>
```
