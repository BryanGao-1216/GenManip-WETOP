# WET-OP Agent 服务端配置

在 WET-OP 仓库或独立的 `wetop_suite` 包根目录执行下面的命令。`Agent/start.sh` 读取同目录的 `env.local.sh`，命令行传入的模型路径优先。每次使用新的输出目录。

## 1. 准备模型和解释器

| 组件 | 需要准备什么 |
| --- | --- |
| 仿真 | WET-OP 的 Python 3.10、Isaac Sim 4.1 环境，安装仓库根目录的 `requirement.txt`。 |
| Lift2 π₀.₅ | 55k 发布包整目录，包含 `infer.py`、`adapter.py`、`openpi/`、`checkpoint/params/`、`checkpoint/assets/lift2/norm_stats.json` 和 `cache/big_vision/paligemma_tokenizer.model`。 |
| SAM3 和控制器 | Python 3.11、CUDA 12.8 版 PyTorch 2.7.0、SAM3 权重 `sam3.pt` 和 BPE 词表。Python 依赖见 [requirements-sam3.txt](requirements-sam3.txt)。 |
| 系统 | FFmpeg、ffprobe、Bubblewrap（允许用户命名空间），系统 `/usr/bin/python3` 能导入 NumPy、Pillow。控制器需可加载 libjpeg-turbo 3 和 ViSP 的系统依赖。具体版本见 [原版环境说明](reference/README.md#在另一台机器准备环境)。 |
| 正式评估 | 可调用 `gpt-6-astra` 的 BuyCode Key。命令行会提示输入，批处理可预设 `BUYCODE_API_KEY`。 |

OpenPI 和 SAM3 的安装清单会自动读取同目录的 [requirements-common.txt](requirements-common.txt)。单独复制安装清单时，请带上这个文件。

使用独立 Conda 环境运行 55k 模型时，按模型包的锁定版本安装。将 `WETOP_CHECKPOINT` 设为实际发布包的绝对路径。[OpenPI 依赖清单](requirements-openpi.txt)

```bash
conda create -n wetop-openpi python=3.11 pip -y
conda activate wetop-openpi
export WETOP_CHECKPOINT=/srv/public/models/wetop-pi05-55k-inference
python -m pip install -r Agent/requirements-openpi.txt
python -m pip check
export WETOP_OPENPI_PYTHON="$CONDA_PREFIX/bin/python"
```

使用服务器的只读共享模型目录时，将分词器复制到自己的缓存。OpenPI 首次加载会设置缓存目录的权限。`run.sh` 支持上面的解释器设置和下面的缓存设置。

```bash
export OPENPI_DATA_HOME="$HOME/.cache/wetop-pi05-55k"
install -Dm644 "$WETOP_CHECKPOINT/cache/big_vision/paligemma_tokenizer.model" \
    "$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model"
```

也可以用 `uv` 将环境装在模型包内的 `openpi/.venv`。首次安装依赖需要联网。

```bash
model=/home/gaowenbin/workspace/base_models/wetop-pi05/wetop-pi05-55k-inference
uv sync --project "$model/openpi" --python 3.11 --frozen --no-dev
```

从 WET-OP 或独立套件根目录安装 SAM3 和控制器。

```bash
conda create -n wetop-sam3 python=3.11 pip -y
conda activate wetop-sam3
python -m pip install -r Agent/requirements-sam3.txt
```

SAM3 0.1.4 从 Python 环境的 `site-packages/assets/` 读取 BPE 词表。首次安装后，在已激活的 `wetop-sam3` 环境里下载一次。

```bash
curl -fL --create-dirs \
    -o "$CONDA_PREFIX/lib/python3.11/site-packages/assets/bpe_simple_vocab_16e6.txt.gz" \
    https://raw.githubusercontent.com/facebookresearch/sam3/757bbb0206a0b68bee81b17d7eb4877177025b2f/assets/bpe_simple_vocab_16e6.txt.gz
```

## 2. 只在服务器上填一次路径

```bash
cp -n Agent/env.example.sh Agent/env.local.sh
```

编辑 `Agent/env.local.sh`，填写 `WETOP_ISAAC_PYTHON`、`WETOP_SAM3_PYTHON`、`WETOP_SAM3_CHECKPOINT`、`WETOP_CHECKPOINT`。55k 的最后一个变量指向整个模型目录。程序自动使用其中的 `checkpoint/`、`cache/` 和 `openpi/.venv/bin/python`。也可以用 `--openpi-python`、`--openpi-data-home` 覆盖解释器和缓存。控制器默认复用 SAM3 解释器，可用 `--agent-python` 指向另一个装齐控制器依赖的 Python 3.11 环境。

原版 step-16000 使用裸 Orbax 目录。这种布局需要显式设置 `WETOP_OPENPI_PYTHON` 和 `OPENPI_DATA_HOME`，依赖用 [复现包的 OpenPI 安装命令](reference/README.md#在另一台机器准备环境)。运行时记录实际加载的检查点、权重指纹和策略相机映射。

## 3. 启动评估

```bash
# 用服务器配置运行一次本地自检，调用真实 SAM3 和 π₀.₅，无需 BuyCode Key
Agent/start.sh smoke runs/pi05_smoke --task 1

# 命令行可以覆盖配置中的模型目录
Agent/start.sh run runs/pour_55k --task 1 --checkpoint "$model"

# 对每个任务运行一次完整 Agent
Agent/start.sh run runs/all_55k --task all --checkpoint "$model"
```

默认按批次启动 SAM3，用 `--gpu N` 选择仿真和 SAM3 的 GPU，π₀.₅ 沿用复现流程的本地 JAX CPU 推理。若服务器已经运行同版 SAM3，给评估命令追加 `--sam3-url http://127.0.0.1:18762`。也可用 `Agent/start.sh sam3 --sam3-checkpoint /实际路径/sam3.pt` 在单独终端启动该服务。BuyCode 默认使用 `127.0.0.1:7897` 的 HTTP CONNECT 代理，直连服务器设置 `WETOP_BUYCODE_PROXY=direct`。

## 4. 查看 Agent 实际做了什么

每轮 Astra 收到当前任务指令、双臂实测状态和四路 RGB。它可读取任务或身体 skill，经 `run_program` 调用 SAM3 分割定位、π₀.₅ 候选动作或双臂运动工具。55k 的模型适配器将头部、左腕、右腕三路图像送给 π₀.₅，每次给出 50×16 个目标。Astra 可通过 `execute_prefix` 选择实际执行的步数。原版 step-16000 使用底座总览和两腕。两种策略的指令均按 120 Hz 推进，本项目的 240 Hz 物理仿真对每个目标执行两个时钟步。

WET-OP 依据所选场景的实际结果评分，Task 01 使用 3,500 个 Agent 步，其他任务沿用各自场景时长。公开评分卡 01–14 对应同号任务，z1–z6 对应本项目 15–20。原版固定倒液场景、Isaac Sim 5.1 的复现入口、原始源码和许可均保存在 [reference](reference/README.md)。

打开输出中的 `summary.json` 看各任务结果。每个回合的 `receipt.json` 记录阶段、工具集和调用次数，`pi05_identity.json` 记录所用模型，`decisions.jsonl` 记录 Astra 实际调用，`proposals.jsonl` 记录生成的动作候选，`probe.json` 保存实际评分，四个 MP4 对应四路相机。`smoke.json` 中的 `agent.pi05_horizon` 应为 50，`agent.buycode_requests` 应为 0。启动失败时可查看批次的 `sam3.log` 和回合中的 `agent.log`、`pi05.log`。
