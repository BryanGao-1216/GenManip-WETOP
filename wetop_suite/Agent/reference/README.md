# WET-OP 双臂倒液 · pour-2463-v2

这个包可从原桌面、原摆位和 seed `000` 启动一次新的本地自主测评。一个 Lift2/R5a worker 以 120 Hz 运行，上限为 3,500 个物理步。Astra 读取底座、头部和左右腕部四路实时 RGB，按需调用身体 skill、任务评分 skill、SAM3 和 step-16000 的 π₀.₅。

封版时的自主回合在第 2,463 步得到 1.00 分，终局量筒内有 271 个液体粒子，两个容器外有 39 个，瓶筒接触为 0 步。重新测评会产生新的模型决策和物理结果。封版时逐步重放相同动作也曾得到 0.90 分，差异出现在最后放置量筒时。

## 本机快速开始

将压缩包与 `.sha256` 文件放在同一目录。以下命令使用原工作站上已有的依赖和权重。

```bash
sha256sum -c pour-2463-v2-repro.tar.gz.sha256
tar -xzf pour-2463-v2-repro.tar.gz
cd pour-2463-v2-repro
source ./env.this-host.sh
python3 reproduce.py verify
```

`verify` 校验包内文件、外部模型、三个 Python 环境，以及模型实际读到的公共提示、两份 skill 和工具说明。首次启动 Isaac Sim 前需要接受 NVIDIA 的许可协议。已接受协议的无界面运行环境可设置 `export OMNI_KIT_ACCEPT_EULA=Y`。[NVIDIA 安装与许可说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)

SAM3 在本机 `127.0.0.1:18762` 提供分割。如果该端口已有本版 SAM3 服务，直接使用即可。新启动时，在一个终端中加载同一份环境变量，然后启动服务。

```bash
python3 reproduce.py sam3
```

在另一个已进入包目录并加载环境变量的终端运行下面两条命令。每次指定新的输出目录。

```bash
python3 reproduce.py smoke ../runs/seed000-smoke
python3 reproduce.py run   ../runs/seed000-pour
```

- `smoke` 从同一开局读取四路图像，调用本机 SAM3、生成一个 50 步 π₀.₅ 动作候选，查询倒液工具，再保持实测姿态一个物理步。这个检查无需 Key。为检验分割链路，单步检查读取原始掩膜并记录置信度。正式回合由模型按工具规则选用分割结果。
- `run` 使用 BuyCode 的 `gpt-6-astra` 和 `high`，在桌面密码框中输入 Key。完整测评会把本轮图像、机器人状态和所用工具的反馈发到 `api.buycode.tech`，消耗该账号额度。
- 新回合的四路录像、动作和工具日志写入指定的输出目录。`receipt.json` 记录完成状态和物理步数，`local-result.json` 记录原生评分，`final-liquid.json` 记录终局液量。`smoke.json` 仅在单步检查中产生。

## 外部模型

在其他机器上把 `env.example.sh` 复制为 `env.local.sh`，填入本机绝对路径，运行 `source ./env.local.sh`。从命令行调用时不用把 Key 写入此文件。完整文件指纹见 `config/model-hashes.json`。

| 组件 | 准备内容 | 环境变量 |
|---|---|---|
| Lift2 π₀.₅ | 与封版匹配的 **step-16000** 完整 Orbax 检查点，保留 `params/` 分片和 `assets/lift2/norm_stats.json`。原工作站位于 `/media/user/disk1/agent/step-16000`。 | `WETOP_CHECKPOINT` 指向该目录 |
| PaliGemma 分词器 | 缓存目录中需有 `big_vision/paligemma_tokenizer.model`。 | `OPENPI_DATA_HOME` 指向包含 `big_vision/` 的目录 |
| SAM3 | 原版 SAM 3.0 的 `sam3.pt`，配套包 `sam3==0.1.4` 及其 BPE 词表。 | `WETOP_SAM3_CHECKPOINT` 指向该文件 |
| Astra | 可调用 `gpt-6-astra` 的 BuyCode Key，使用 Responses 接口。 | 运行完整回合时在密码框输入 |

SAM3 权重可从模型发布页按其访问要求获取。分词器可从发布文件获取。π₀.₅ 使用本项目适配 Lift2 的那一份权重，包内提供其逐文件校验值。[SAM3 权重](https://huggingface.co/facebook/sam3) · [PaliGemma 分词器](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model)

## 在另一台机器准备环境

封版使用 Ubuntu 22.04.5 x86-64、支持 Isaac Sim 5.1 的 NVIDIA 显卡与驱动、Vulkan 和桌面会话。安装 `ffmpeg`（含 `ffprobe`）、`zenity`、`bubblewrap`，让系统 `/usr/bin/python3` 能导入 NumPy 和 Pillow，并允许 bubblewrap 创建用户命名空间。Isaac 环境需能加载 libjpeg-turbo 3.1.2，可通过 `WETOP_JPEG_LIB` 指向其动态库目录。

包内 ViSP 程序使用 Ubuntu 22.04 的 OpenCV 4.5、ICU 70 和 TBB 12 动态库。对应系统包包括 `libopencv-calib3d4.5d`、`libicu70`、`libtbb12` 和 `libxml2`。`verify` 会实际启动该程序检查依赖。

下表中的解释器各用一个独立环境。包内 `config/environment.json` 记录严格校验的 Python 与库版本。原工作站的三个环境已分别给出路径。下面是迁移到新机时的安装顺序，编译 cuRobo 还需与 PyTorch 匹配的 CUDA 工具链。

| 环境变量 | Python | 需要安装的组件 |
|---|---|---|
| `WETOP_ISAAC_PYTHON` | 3.11.16 | Isaac Sim 5.1.0、PyTorch 2.7.0 + CUDA 12.8、cuRobo 0.7.8、`requirements/isaac-extra.txt` |
| `WETOP_OPENPI_PYTHON` | 3.11.0 | 按包内 `source/openpi/uv.lock` 安装。此版本使用 JAX 的 CPU 后端运行 π₀.₅。 |
| `WETOP_SAM3_PYTHON` | 3.11.16 | PyTorch 2.7.0 + CUDA 12.8、`requirements/sam3.txt` |

已有这三个 Python 虚拟环境时，可按以下顺序安装。命令从解压目录运行，使用 `uv`，环境变量指向各自虚拟环境中的 Python 可执行文件。

```bash
uv pip install --python "$WETOP_ISAAC_PYTHON" 'isaacsim[all,extscache]==5.1.0.0' --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv pip install --python "$WETOP_ISAAC_PYTHON" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$WETOP_ISAAC_PYTHON" -r requirements/isaac-extra.txt
uv pip install --python "$WETOP_ISAAC_PYTHON" setuptools wheel ninja
uv pip install --python "$WETOP_ISAAC_PYTHON" --no-build-isolation 'git+https://github.com/NVlabs/curobo.git@d64c4b005459db10c5dd867d8b30a87d5bda9bdb'

UV_PROJECT_ENVIRONMENT="$(dirname "$(dirname "$WETOP_OPENPI_PYTHON")")" GIT_LFS_SKIP_SMUDGE=1 \
  uv sync --project source/openpi --python "$WETOP_OPENPI_PYTHON" --frozen --no-dev

uv pip install --python "$WETOP_SAM3_PYTHON" torch==2.7.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python "$WETOP_SAM3_PYTHON" -r requirements/sam3.txt
python3 reproduce.py verify
```

若在 Ubuntu 上使用系统 Python，NumPy 与 Pillow 对应 `python3-numpy`、`python3-pil`。部署后用上面的 `smoke` 检查实际渲染、模型加载与本地工具连接。[Isaac Sim 安装说明](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html) · [cuRobo 0.7.8](https://github.com/NVlabs/curobo/tree/v0.7.8) · [OpenPI](https://github.com/Physical-Intelligence/openpi) · [SAM3](https://github.com/facebookresearch/sam3)

## 随包保留的倒液参数

`source/wetop-agent-smoke/pour-profile.npz` 保存 1,265 个时刻、锥形瓶口相对量筒口的刚体变换、单个参考起始姿态和收腕起点。工具在实测抓姿上重新标定，并在起倒前检查双臂工作区和调腕余量。保留的曲线参数约 117 KiB。

场景、材质、机器人几何、校准、评分器和开局配置随包提供。包中图片均为渲染场景所需的静态纹理。模型权重、Key、原始示范、历史回合动作、评分记录和录像均已排除。
