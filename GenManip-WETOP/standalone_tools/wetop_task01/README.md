# WET-OP Task 01 仿真采集

原型使用公开验证包的 `000` 初始布局、Lift2 双臂和 PhysX 液体粒子。右臂夹持并倾斜量筒，左臂从锥形瓶倒液，然后把容器放回桌面。采集使用仿真真值来控制动作和判断何时停止倒液。原始录制包含容器和液体真值，LeRobot 训练导出使用公开 Task 01 的字段。

## 在服务器运行

将 `GenManip-WETOP` 和 `WETOP-Bench-Validation` 放在同一父目录。也可通过 `--validation` 指定验证包的位置。以下命令从 `GenManip-WETOP` 执行。

仿真环境使用 Linux、NVIDIA RTX 和 Isaac Sim **4.1.0**，在 Isaac 的 Python 环境中安装本仓库的 `requirements.txt` 及兼容 CUDA 的 PyTorch 和 cuRobo。首次加载需要能访问验证包 `runtime_dependencies.json` 中的 NVIDIA 材质地址。cuRobo 可从 `v0.7.8` 开始尝试，该版本源码包含这里使用的接口。建议记录服务器上实际通过启动的版本。 [官方环境指南](https://github.com/Sage-PhysicalAI/Wet-OP-Bench-doc/blob/main/get-started/index.html) · [cuRobo v0.7.8](https://github.com/NVlabs/curobo/releases/tag/v0.7.8)

```bash
cd GenManip-WETOP
python3 standalone_tools/wetop_task01/collect.py --preflight

ISAAC_PY=/isaac-sim/python.sh
"$ISAAC_PY" standalone_tools/wetop_task01/collect.py --smoke --output "$PWD/saved/wetop_smoke"
"$ISAAC_PY" standalone_tools/wetop_task01/collect.py --output "$PWD/saved/wetop_pour_000"
```

每次传入一个新目录。`--smoke` 执行 2 秒静止采集，正常会生成 240 个动作时钟步和 30 帧四路画面，报告状态为 `smoke_ok`。正式采集的 `--target-fill` 默认是 0.30，可在 0.10–0.60 之间调整。`--gui` 可打开窗口观察抓取和对准。

默认四路为 Lift2 头部 `top_camera`、左右腕部 `left_camera` 和 `right_camera`、以及底座上方的 `overlook_camera`。默认参数根据官方 Train 的 Task 01 和 Task 07 画面及 Lift2 模型估算。公开 val 引用了 `fixed_camera_lift2_scientific_experiments.yml`，文件本身未随包发布。获得原始标定后，可放在验证包或 GenManip 的 `configs/cameras/` 下自动加载，或用 `--camera-config /path/to/cameras.yaml` 明确指定四路 640×480 条目。运行时使用的机位会写入 `cameras.yaml`。 [官方验证包](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation) · [官方训练集](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train)

## 查看结果与回放

| 文件 | 内容 |
|---|---|
| `report.json` | 运行状态、失败阶段及末端目标、官方分项评分、容量估计、洒漏估计、容器姿态和采集验收项 |
| `recording/` | GenManip LMDB，包含 15 FPS 四路 RGB、状态、动作、相机内外参、容器位姿和粒子坐标 |
| `replay.npz` | 以 120 Hz 保存的实际发送目标、动作阶段、种子与初态哈希 |
| `cameras.yaml` | 本次使用的相机配置，可传给回放 |

正式采集通过时，报告状态为 `passed`。动作失败或未通过质量检查时，脚本返回退出码 2，并保留已有录制供排查。`report.json` 的 `checks` 给出各验收项。容量依据模型刻度及静置粒子高度估算，报告独立保留 GenManip 的官方评分。GPU 粒子回放允许数值差异。

```bash
"$ISAAC_PY" standalone_tools/wetop_task01/collect.py \
  --replay "$PWD/saved/wetop_pour_000/replay.npz" \
  --camera-config "$PWD/saved/wetop_pour_000/cameras.yaml" \
  --output "$PWD/saved/wetop_replay_000"
```

回放使用与录制相同的 `--seed`，默认是 `0`。

## 导出 LeRobot v2.1

使用独立 Python 3.10 或 3.11 环境，并确保 FFmpeg 带 `libsvtav1` 编码器。下面锁定了本地导出验证使用的 PyTorch、TorchVision 和数据读取库版本，以保留该 LeRobot 提交使用的视频接口。

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install 'lerobot @ git+https://github.com/huggingface/lerobot.git@2b71789e15c35418b1ccecbceb81f4a598bfd883' \
  datasets==3.6.0 huggingface-hub==0.34.4 lmdb

HF_HUB_OFFLINE=1 python standalone_tools/wetop_task01/export.py \
  --run "$PWD/saved/wetop_pour_000" \
  --output "$PWD/saved/wetop_task01_lerobot"
```

导出程序在本地重新打开数据集，检查 episode 数、帧数、时间戳间隔和首、中、尾帧的四路视频。用于检查录制管线时，可将 `--run` 指向 `wetop_smoke` 并加 `--diagnostic`，同时使用独立输出目录。导出目录中的 `wetop_collection_report.json` 保留来源状态。
