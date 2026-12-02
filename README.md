# WET-OP 快速上手

WET-OP 在 Isaac Sim 里运行 20 项双臂机器人实验。场景已放在 `wetop_suite/`，从仓库根目录运行即可。正式评估使用倒液复现包的 Astra、PyRUA、SAM3 和 Lift2 π₀.₅。服务器上的解释器和权重路径集中配置在 `Agent/env.local.sh`。[Agent 配置和安装](Agent/README.md)

## 配置后运行一次自检

```bash
cd /home/gaowenbin/workspace/simulators/WET-OP
cp -n Agent/env.example.sh Agent/env.local.sh
# 在 Agent/env.local.sh 中填写服务器路径
Agent/start.sh smoke runs/smoke_01 --task 1
```

`smoke` 读取四路相机、进行真实 SAM3 分割、产生 50 步 π₀.₅ 候选，再保持姿态一个 120 Hz 控制步，无需 API Key。每次使用新的输出目录。只检查仿真安装可以用 `python wetop_suite/tools/benchmark.py --reset-check --task 1 --output runs/reset_01`。

## 在新机器上安装

在已安装 Conda 的机器上运行 `nvidia-smi`，确认列表中有 NVIDIA RTX 显卡。本机使用 Ubuntu 22.04 x86_64、Python 3.10、Isaac Sim 4.1 和 PyTorch 2.4（CUDA 12.1）。其他 x86_64 Linux 发行版需要 glibc 2.34 或更高版本才能安装这套 Isaac Sim 软件包。进入仓库根目录后执行以下命令。[NVIDIA 安装包](https://pypi.nvidia.com/isaacsim/) · [Isaac Sim 的 Python 版本](https://pypi.org/project/isaacsim/4.1.0.0/) · [PyTorch 2.4 安装说明](https://pytorch.org/get-started/previous-versions/#v240)

```bash
conda create -n wetop-sim python=3.10 pip -y
conda activate wetop-sim
python -m pip install --upgrade pip
python -m pip install -r requirement.txt
python -m pip check
```

安装仿真依赖后，按 [Agent 配置文档](Agent/README.md) 准备 OpenPI 和 SAM3，再运行上面的 `smoke` 命令。要一次检查全部场景，把参数改成 `--task all` 并换一个输出目录。已有环境若在 `pip check` 时提示 `python-fcl` 缺少 `Cython`，同一条 `python -m pip install -r requirement.txt` 会自动补齐。

## 用 Astra 跑完整任务

准备一个能调用 `gpt-6-astra` 的 BuyCode Key。交互运行时会弹出密码框或在终端提示输入，批处理可通过环境变量 `BUYCODE_API_KEY` 传入。正式运行会把相机画面、任务目标和机器人状态发给 BuyCode，按账号用量计费。

程序默认走本机代理 `http://127.0.0.1:7897`。如果机器能直接访问 BuyCode，先执行 `export WETOP_BUYCODE_PROXY=direct`。使用其他 HTTP 代理时，将这个变量设为对应的 `http://主机:端口`。

```bash
Agent/start.sh run runs/astra_01 --task 1 --checkpoint /home/gaowenbin/workspace/base_models/wetop-pi05/wetop-pi05-55k-inference
```

换任务只需改 `--task`，例如 `--task 14` 是定量称量，`--task all` 会逐项运行全部 20 个任务。可在命令末尾加 `--gpu 1` 选择第二张显卡，默认使用 `--gpu 0`。

| 想做什么 | 在仓库根目录执行 |
| --- | --- |
| 用本地专家策略免费跑完 Task 01 | `python wetop_suite/tools/benchmark.py --policy expert --task 1 --output runs/expert_01` |
| 用 Astra 重复评测指定任务 | 把 `{"tasks":{"1":1,"14":2}}` 保存为 `evaluation.json`，再运行 `Agent/start.sh run runs/astra_batch --config evaluation.json`。这会跑 Task 01 一次、Task 14 两次。 |

## 查看结果

12 项含液任务会在 GPU 上运行 PhysX 粒子，回合报告的 `liquid.final_ml` 给出每个容器的实际液量，`outside` 记录容器外的液体。打开 `wetop_suite/tasks/task_01/reference.usda` 可以逐帧查看烧瓶倒入量筒的液面。[倒液录像](wetop_suite/verification/physx_liquid/task01_pour.mp4) · [液体模型和重算命令](wetop_suite/README.md#液体回放与计量) · [验证结果](wetop_suite/verification/physx_liquid/summary.json)

先看输出目录中的 `summary.json`。每个回合的 `passed` 表示是否通过，`report` 指向该回合的详细报告。以 `runs/astra_01/task_01/episode_0000/` 为例，`probe.json` 包含各项物理评分，`decisions.jsonl` 记录 Astra 的动作和工具反馈，`api-events.jsonl` 记录请求状态和用量。自检回合的报告名为 `smoke.json`。

全部任务的编号、场景重建和视频采集命令见[任务手册](wetop_suite/README.md)。
