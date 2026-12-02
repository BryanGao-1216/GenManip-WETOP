# WET-OP 20 项场景重建

这套场景按官方展示媒体和训练文件的顺序编号。每项包含可编辑设备场景、按帧回放的 Lift2 双臂参考、四个相机和带时间戳的状态。Task 01 的官方场景和 PhysX 粒子采集入口在同仓库的 `standalone_tools/wetop_task01`。 [官方任务海报](https://github.com/Sage-PhysicalAI/Wet-OP-Bench-doc/tree/main/assets/media)

## 用 Astra 控制 20 项任务

在仓库根目录或独立生成包的根目录运行。与 `pour-2463-v2-repro` 一样，`smoke` 从真实场景读取四路 RGB、组装模型输入，在本地生成保持当前姿态的工具调用并执行一个物理步，无需 Key。`run` 把实时图像、任务目标和实测状态发给 BuyCode，按账号计费。两种模式都默认选 Task 01，`--task` 接受 1 到 20 或 `all`。每次指定新的输出目录。

```bash
conda activate wetop-sim
python reproduce.py smoke runs/check_all --task all
python reproduce.py run runs/weighing --task 14
python reproduce.py run runs/full_suite --task all
```

正式运行优先读取环境变量 `BUYCODE_API_KEY`，否则在桌面密码框或交互终端输入。传输层使用 `POST https://api.buycode.tech/v1/responses`、Bearer 认证、`gpt-6-astra`、`reasoning.effort=high`、`stream=true` 和 `store=false`。默认沿用复现包的 HTTP CONNECT 代理 `http://127.0.0.1:7897`。直连可设置 `WETOP_BUYCODE_PROXY=direct`，也可填其他 HTTP 代理地址。

每次决策附上底座、头部、左腕和右腕的当前 JPEG。模型用 `set_joint_targets` 下发 16 个双臂和夹爪目标，也可以追加两个底座目标。`hold_frames` 指定保持多少个观测帧。下一次决策能看到工具反馈和新的观测。`finish` 让机器人保持当时的姿态到回合结束，最终成绩由本地物理评分器计算。

批量重复评估沿用下方的 JSON 配置，例如 `python reproduce.py run runs/batch --config evaluation.json`。已有 benchmark 命令加 `--policy astra` 也进入同一控制器。各回合的 `api-events.jsonl` 记录正式请求、请求 ID 和用量，`decisions.jsonl` 记录工具参数与反馈。`probe.json` 保存实测评分，单步检查写入 `smoke.json`。

## 运行本地 benchmark

在 `GenManip-WETOP` 根目录运行。用配置中的一个 `tasks` 字段选择任务和每项的独立评估次数。例如，下面的配置运行 Task 07 两次、Task 14 五次。

```json
{"tasks": {"7": 2, "14": 5}}
```

将配置保存为 `evaluation.json`。只测一个任务可写 `{"tasks":{"14":5}}`，全部各跑一次可写 `{"tasks":{"all":1}}`。编号范围为 1 到 20，次数取正整数。省略 `--config` 时使用随工具提供的 `benchmark.json`。

```bash
conda activate wetop-sim
python standalone_tools/wetop_suite/benchmark.py --suite saved/wetop_suite \
  --config evaluation.json --output saved/evaluation_01 --gpu 0
```

在独立生成包的根目录，可直接运行 `python tools/benchmark.py --config evaluation.json --output run_01`。

每次试验重新加载 USD 并复位 PhysX，保留标定好的摆放。默认策略控制 Lift2 的双臂、两侧夹爪和移动底座。它使用根据器材位姿规划的动作、经碰撞检查的烘箱进出路径，以及经实际物理试验标定的关节驱动示范。开闭爪、抓取和放下器材均在实时运行的 PhysX 场景中执行。每次试验的 `probe.json` 记录所用控制方式。可加 `--reference-drives` 单独运行原来的开环关节回放。旧版本基线的 21 次试验均符合穿透阈值，任务成功数为 0。

自定义控制器可用 `--policy my_controller:make_policy` 接入。将模块安装到环境或加入 `PYTHONPATH`。工厂 `make_policy(task_id, seed)` 返回一个可调用对象。每个控制时刻，策略收到帧号、仿真时间、实测物体位姿（米、WXYZ）、16 个关节位置、器械关节读数以及底座位置 `base_xy_m`。返回值前 16 项依次为左臂六关节、左夹爪两指、右臂六关节、右夹爪两指，转动用弧度，指间行程用米。可在末尾增加沿桌面世界 X、Y 方向的两个底座目标（米）。`--seed` 派生独立的策略种子。默认策略在固定初始摆放下是确定性的。双卡并行可分别使用 `--gpu 0` 和 `--gpu 1`，写入不同的输出目录。

`summary.json` 汇总逐项成功率和试验种子。每次试验另存 `observed.jsonl` 和 `probe.json`。前者含关节指令、实测位姿和夹爪接触，后者记录每项判据、最深接触和终止原因。控制时钟为 240 Hz。细棒接近托盘、器皿经过烘箱网架、搅拌子落杯或离心管进出槽位时，求解器根据实测速度细分积分步长。每个物理子步都检查接触深度，超过 1 mm 立即终止并计为失败。机器人通过关节驱动操作器材。薄壁器材和烘箱把手的有限摩擦力来自两侧指垫的实测接触，作用力与反作用力同时施加。离心机的开盖助力由按钮的实际行程触发。含液任务另有 GPU PhysX PBD 粒子场景，接液量和洒落量由粒子位置计算。称量和反应沿用仪器读数与停留时间模型。

包内的 `verification/physx_expert/` 存档使用上一版按倾角估计液量的评分器，记录了 20 项任务共 21 次运行，Task 14 重复一次。相同的任务排程可用 `--config verification/physx_expert/benchmark.json` 重新运行。新版含液任务的粒子重算、现场回合与对照实验见下节。[逐项诊断](verification/physx_expert/diagnostics.md) · [21 次试验明细](verification/physx_expert/summary.json) · [参考轨迹穿模复查](verification/reference_recheck.json)

在同一命令中加 `--reset-check` 可单独检查自由沉降。每次运行 240 个物理步，要求有接触报告、最大穿透不超过 1 mm，且各物体位移不超过 15 mm。输出目录使用新名称。完成后全部通过返回 0，有失败试验返回 2。

## 液体、回放与计量

Task 01 公开验证场景的 `/World/ParticleSet` 存有 1,531 个初始粒子，`/World/ParticleSystem` 配置了 PhysX 等值面，`/World/LiquidMaterial` 给出水的着色参数（折射率 1.333）。`pour-2463-v2-repro` 和 `WETOP-Bench-Validation` 内的这份场景 SHA-256 相同（`f4957fd963781936035b94c81539b61cb6ea95b9c21d8d8e916f71cfadf01f7b`）。这里移植了水材质和粒子／等值面方法，按各任务自己的内腔、液量、颜色和姿态初始化。水材质的许可随资产分发。[公开验证集](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation)

01、02、03、04、10、12、13、15、16、17、18、20 共 12 项含液。常规器皿用 4 mm 粒子间距和 240 Hz，漏斗和试管用 2.4 mm，滴定管用 1.9 mm，细口场景用 480 Hz。玻璃棒、搅拌子、瓶壁、漏斗通道、滴定阀和台面参与粒子碰撞。水浴按既有玻璃浴槽的显示水量初始化约 309 mL，随包的局部坐标保存了静置后的粒子。试管进入浴槽时两种液体仍逐源计量。化学显色沿用配方，液体对器皿和机械臂的反作用力尚未建模。

发行包中直接打开含液任务的 `tasks/task_XX/reference.usda` 即可播放连续液面。`capture.py` 四机位录像使用同一液面。参考动作或粒子配置改变后，采集时会按输入重新计算。`frames.jsonl` 原始轨迹中的 `ml` 是配方标注。录像输出和实时评估的 `liquid.ml` 是测量值，`outside` 表示当帧位于全部容器以外的量，包括空中的水。每个粒子只归入一个位置，`particles_by_source` 可区分原有液体与新接入的液体。每回合的 `probe.json` 和 `liquid_final.npz` 保存最终计量与世界坐标。

从独立包根目录运行以下命令。第一条会生成并安装指定任务的液面回放，第二条按一次实际机器人的位姿重算粒子，第三条执行静置及阀门接液对照。

```bash
python tools/liquid_replay.py --suite . --task 1 --surface --install --output runs/bake01
python tools/liquid_replay.py --suite . --task 1 --observed verification/physx_expert/task_01/episode_0000/observed.jsonl.gz --output runs/measured01
python tools/check_liquid.py --suite . --output runs/liquid_controls.json
```

按存档专家位姿重算后，12 项含液任务中 03、12、18、20 通过。另行在线运行的 Task 01 接到 50.17 mL、杯外 46.07 mL，保留率未达标。Task 10 接到 30.00 mL，超过配方要求的 7.20 mL。轨迹重算在相邻姿态之间插值，在线执行在每次刚体积分之后读取器皿位姿，两者的接液量可能不同。[液体验证汇总](verification/physx_liquid/summary.json) · [Task 01 双机位录像](verification/physx_liquid/task01_pour.mp4)

## 摆放和穿模验证

Task 01–13 使用公开视频的首帧，Task 14 使用官方训练轨迹首帧，Task 15–20 使用官方公开静帧。对齐依据、标注点、取景时刻和遮挡处的摆放推断随各任务的 `task.json` 提供。Task 15 的公开图中烘箱门已经打开，Task 19 的公开图中称量舟已在秤盘上，对照图分别取本地开门和放舟后的画面。尺度和遮挡物的深度由单目画面估计。随包的 `layout_comparison.jpg` 包含 20 组官方图和本地俯视渲染。 [固定版本的官方媒体](https://github.com/Sage-PhysicalAI/Wet-OP-Bench-doc/tree/76ef1c9237cc954e8548f32ac63a706a4c4a4380/assets/media)

常规构建在每个 15 FPS 参考帧间检查四个采样点，并检查最后一帧。可见三角网格和器材碰撞体分别做相交检查，覆盖机器人、器材和支撑面。同一器械内部的装配件、相邻连接的机械臂连杆、液面和作为显示状态的颗粒不计入交叉检测。结果写入每个任务的 `contact_report.json`，失败的构建返回非零。随附已验证场景的汇总结果见 `verification.json`，逐次物理报告保存在 `verification/`。在 Isaac 里用自由控制器运行时，接触阈值和实际任务结果由上面的 benchmark 单独记录。

```bash
python standalone_tools/wetop_suite/contacts.py saved/wetop_suite/tasks/task_07
```

## 资产外观与来源

锥形瓶、量筒、玻璃棒、枪头盒、琥珀瓶、浅蓝盖试剂瓶、洗瓶、移液枪转盘、亚克力架和实验台复用 Task 01 公开验证场景的原始网格。玻璃棒按任务需要横置。材质保留原始贴图和本地 MDL 文件，缺少通用材质输出的资产提供 USD Preview Surface。台面的其他配色依任务参考图调整。 [Task 01 公开验证资产](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation)

离心机、天平、烘箱、搅拌器、试管架及其余器材按海报和公开训练视频重建。离心机使用蓝色方盖、观察窗、白色边框和带双读数窗的面板。烘箱使用独立推车、金属内腔和钢丝网架。天平使用多边形秤盘、倾斜面板和黄色去皮键。仪器比例由画面估计。未公开原始模型的器材，其背面、内部结构、材质参数和尺寸仍有误差。 [官方训练视频](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train)

生成包中的 `assets/labware/sources.json` 记录来源 prim、复用网格、重建资产和尺寸系数。同步场景时请一并复制贴图和授权文件。

| 编号 | 任务 | 主要场景和操作 |
|---|---|---|
| 01 | 锥形瓶倒入量筒 | 倾斜接收、倒液、两容器直立归位 |
| 02 | 倒液与玻璃棒搅拌 | 量筒、烧杯、玻璃棒、洁净托盘 |
| 03 | 磁力搅拌器布置 | 放入磁子，将烧杯放到搅拌盘中心 |
| 04 | 经漏斗倒液 | 从架上取漏斗、插入试剂瓶、倒液 |
| 05 | 双臂取瓶塞 | 一臂扶瓶，一臂拔塞后放到托盘 |
| 06 | 离心机卸管 | 按键、开盖、取两管并插入试管架 |
| 07 | 离心机装管 | 从架上取两管，插入对置倾斜转子槽 |
| 08 | 烘箱装载与调温 | 开门、放入烧杯与锥形瓶、关门、转旋钮 |
| 09 | 全量固体称量 | 称量瓶去皮，转移五颗固体并回称 |
| 10 | 颜色终点滴定 | 滴定管开关、定量流入、淡粉终点 |
| 11 | 烘箱卸载 | 取两只容器放到托盘并关门 |
| 12 | 斐林水浴 | 试管入水浴、出现砖红视觉状态、回架 |
| 13 | 蓝瓶变色循环 | 两次倒液、玻璃棒蘸取、褪色和摇晃复色 |
| 14 | 目标质量称量 | 称量舟去皮、用药勺加到 0.20 g |
| 15 | 取烘箱烧杯、倒液和摇匀 | 只取烧杯、两次倒液、摇匀归位 |
| 16 | MOF 漏斗转移与搅拌器布置 | 经漏斗倒液、漏斗回架、烧瓶置于搅拌盘 |
| 17 | 硫酸铜溶解 | 转移固体、加液、搅拌和颜色变化 |
| 18 | 银镜水浴 | 试管入水浴、形成银镜视觉状态、回架 |
| 19 | 留出目标质量称量 | 去皮后加到 0.12 g、余粉回瓶 |
| 20 | 蒸发结晶布置 | 灯与支架对齐、皿上环、倒液归位 |

## Task 14 定量称量的外观依据

Task 14 对照官方训练集 `task_14_fixed_weight_weighing` 中的 `episode_000000`，固定版本为 `043dbdb6a26134876bebf82b4468d922f614d0d9`。俯视首帧用于定位天平、称量舟和勺架，左腕 15 秒画面可看到称量舟的直边和圆角，右腕首帧可看到敞口粉末罐和颗粒，右腕 75 秒可看到药勺的扁平端。头部首帧用于核对显示窗、按键和面板。 [俯视原片](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train/resolve/043dbdb6a26134876bebf82b4468d922f614d0d9/task_14_fixed_weight_weighing/videos/chunk-000/video.overlook_camera_view/episode_000000.mp4) · [左腕原片](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train/resolve/043dbdb6a26134876bebf82b4468d922f614d0d9/task_14_fixed_weight_weighing/videos/chunk-000/video.left_camera_view/episode_000000.mp4) · [右腕原片](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train/resolve/043dbdb6a26134876bebf82b4468d922f614d0d9/task_14_fixed_weight_weighing/videos/chunk-000/video.right_camera_view/episode_000000.mp4) · [头部原片](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train/resolve/043dbdb6a26134876bebf82b4468d922f614d0d9/task_14_fixed_weight_weighing/videos/chunk-000/video.top_camera_view/episode_000000.mp4)

双臂和夹爪的初始姿态取自同一条示范的第 0 帧。按公开 R5a 机器人模型将其换算到本地场景后，腕部相机随腕关节运动。后续动作由本地脚本生成。 [官方逐帧状态](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train/blob/043dbdb6a26134876bebf82b4468d922f614d0d9/task_14_fixed_weight_weighing/data/chunk-000/episode_000000.parquet)

| 器材 | 外观来源 |
|---|---|
| 实验台、量筒、玻璃棒及亚克力架、两只背景试剂瓶、洗瓶、枪头盒、移液枪转盘、后方柜体 | 取自 Task 01 公开验证场景的网格，按 Task 14 画面摆放，并调整台面、瓶盖和瓶内物的颜色。 |
| 天平、称量舟、粉末罐及浅黄色颗粒、药勺、透明勺架、后侧小样品杯 | 按四视角 RGB 画面建模。勺架的玻璃材质复用公开验证包中透明瓶的 MDL。 |

构建参数记录在 `standalone_tools/wetop_suite/task14_reference.json`。器材尺寸和相机安装位姿由画面估算，遮挡面、光照与玻璃反射仍有不确定性。生成目录中的 `tasks/task_14/training_views.jpg` 汇集训练录像截图，`tasks/task_14/appearance_comparison.jpg` 用于对照官方画面和当前渲染。 [官方验证资产](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation)

## 使用生成包

将目录整体复制。每个任务下的 `scene.usdc` 可以在 Isaac Sim 中编辑，`reference.usda` 可以播放 15 FPS 的运动学参考。场景通过相对路径引用同包中的 `assets/labware/` 和 `assets/lift2/`。操作资产提供杯壁、空腔、器械门盖、阀门和按钮的模型。可动部件的 USD 关节与碰撞体在 `scene.usdc` 中定义。

| 数据 | 内容 |
|---|---|
| `index.json`、`tasks/task_XX/task.json` | 任务、官方图片来源、帧区间、脚本复现的验收值和 Lift2 离线跟踪误差 |
| `tasks/task_XX/frames.jsonl` | 逐帧阶段、物体位姿、双臂目标、夹爪、液量、固体、天平读数及器械关节 |
| `tasks/task_XX/actions.json` | 有序任务动作，可用于调整场景或编写物理控制 |
| `tasks/task_XX/joint_reference.json` | 两臂六关节的参考目标，角度单位 rad |
| `layout_comparison.jpg` | 20 个场景的官方画面与本地渲染对照 |

参考轨迹的位置单位是米，四元数顺序为 XYZW。嵌入的 Lift2 参考来自 CPU 逆运动学，`task.json` 单独记录其误差，`reference_pass` 表示该参考轨迹通过脚本检查。评估器另行运行 PhysX，从实际物体运动、夹爪接触和器械关节读数计算任务得分。评估日志中的实测位姿使用 WXYZ。

### 在服务器采集参考数据

从同步后的 `GenManip-WETOP` 仓库根目录运行。下例使用安装了 Isaac Sim 的 `wetop-sim` Conda 环境和同步好的 `saved/wetop_suite` 目录。服务器需要 FFmpeg 的 `libx264` 编码器。

```bash
conda activate wetop-sim
python standalone_tools/wetop_suite/capture.py \
  --suite saved/wetop_suite --task 14 --output saved/wetop_capture_task14_run01
```

这条命令采集一次完整的本地称量参考轨迹。输出目录须使用新名称。结果在 `saved/wetop_capture_task14_run01/task_14/`，其中包含四路 MP4、`frames.jsonl` 和 `capture.json`。回放依次执行放置称量舟、去皮、加粉到 0.20 g 和药勺归位。帧数和帧率可在 `capture.json` 核对。官方视频用于对齐外观，本地动作和称量读数由脚本生成。

### 复查 Task 14 的穿模

左手从称量舟前方夹住两侧舟沿，抬升后放到秤盘。右手用指尖沿斜面按去皮键，从勺架竖直提勺，在罐口上方升降取粉，送到舟上方倾倒，最后保持夹持直至药勺落回杯底。`frames.jsonl` 的 `grasped_by` 记录当前夹持物体的机械臂。

随包的 `tasks/task_14/contact_report.json` 对应新版场景。检查器读取 `reference.usda` 中实际回放的双臂和器材，分别计算可见网格的相交，以及机械臂与器材碰撞体、桌面碰撞体的相交。默认每个 15 FPS 帧间隔采样四次，另核对夹指间隙、取粉位置、去皮键行程和最终读数。实际夹持、去皮和称量的独立 PhysX 测量见运行报告。[Task 14 实测](verification/physx_expert/task_14/episode_0000/probe.json)

修改轨迹或资产后，可在装有 `usd-core`、`numpy`、`scipy` 和 `python-fcl` 的独立 Python 环境中复查。采集视频使用上面的 `wetop-sim` 环境。

```bash
python standalone_tools/wetop_suite/check_task14_contacts.py saved/wetop_suite/tasks/task_14
```

### 通过 VS Code Remote-SSH 查看已有视频

在 VS Code 资源管理器里，右键包含出错视频的任务目录，选择“在集成终端中打开”。以下命令检查俯视相机，其他机位可替换文件名。

```bash
ls -lh overlook_camera.mp4 capture.json
ffprobe -v error -select_streams v:0 -count_frames \
  -show_entries stream=codec_name,pix_fmt,width,height,nb_read_frames:format=duration \
  -of default=noprint_wrappers=1 overlook_camera.mp4
```

完整的本地 Task 14 轨迹为 468 帧，时长 31.20 秒。读到正确帧数且没有解码错误时，可以复制原视频流，将播放索引移到文件开头。用 VS Code 打开新生成的 `overlook_preview.mp4`。

```bash
ffmpeg -v error -n -i overlook_camera.mp4 -map 0:v:0 -c:v copy \
  -movflags +faststart overlook_preview.mp4
```

如果预览仍报错，可在资源管理器中右键 MP4，选择“下载”，用本机播放器打开。也可在服务器生成 VP8 预览副本，需要 FFmpeg 的 `libvpx` 编码器。

```bash
ffmpeg -v error -xerror -n -i overlook_camera.mp4 -map 0:v:0 \
  -c:v libvpx -b:v 1500k -crf 10 -pix_fmt yuv420p overlook_preview.webm
```

旧版脚本在采集开始时就创建 MP4。若出现 `moov atom not found`，先确认采集进程已经退出。若已退出且仍报错，查看终端中最早的 FFmpeg 或采集异常，并重新采集该任务到新目录。当前版本在四路 MP4 写完、逐帧解码并核对帧数后，才把任务目录移至最终路径。 [FFmpeg 的 MP4 索引说明](https://ffmpeg.org/ffmpeg-formats.html#Fragmentation) · [VS Code 支持的媒体格式](https://code.visualstudio.com/api/extension-guides/webview#supported-media-formats)

如果 `ffprobe` 只显示 `duration=0.000000`，同时 FFmpeg 报 `matches no streams`，该文件没有可播放的视频轨。新版在固定的第 0 帧等待四台相机同时返回 RGB，再启动 FFmpeg。排查时从仓库根目录运行 15 帧短测，日志会记录首帧是否就绪，并在关闭 Isaac Sim 之前输出 Python 异常。

```bash
conda activate wetop-sim
run="saved/wetop_task14_check_$(date +%Y%m%d_%H%M%S)"
set -o pipefail
python -u standalone_tools/wetop_suite/capture.py --suite saved/wetop_suite \
  --task 14 --limit 15 --output "$run" 2>&1 | tee "$run.log"
```

成功标志是 `Captured 15 frames per camera for task_14` 和 `$run/task_14/capture.json`。可先打开随工程提供的 `tasks/task_14/trajectory_preview.mp4` 查看完整动作。该预览汇集 OpenUSD 的四路渲染，共 468 帧。

### 采集其他任务

下面两条命令分别采集 Task 07 的前 15 帧和整套任务。

```bash
python standalone_tools/wetop_suite/capture.py \
  --suite saved/wetop_suite --task 7 --limit 15 --output saved/wetop_capture_appearance_smoke
python standalone_tools/wetop_suite/capture.py \
  --suite saved/wetop_suite --output saved/wetop_capture_all
```

每项输出四个 640×480 的 MP4、逐帧状态和采集清单。可重复 `--task` 选择若干任务。接触探测脚本按关节速度放慢参考动作，在 PhysX 中发送位置目标，记录实际机器人和物体位姿。含液任务会在视频的逐帧文件里同时保存配方量和粒子实测量。

四路机位使用 Lift2 的头部 `top_camera`、左右腕部 `left_camera` 和 `right_camera`、以及底座上方的 `overlook_camera`。内外参是按公开 Train 的 Task 01、Task 07 画面与 Lift2 几何估算的，原始科学实验标定未包含在公开 val 中。Task 14 另用本任务训练画面拟合头部机位，配置随场景和 `task.json` 同步。输出 `capture.json` 会记录相机版本和 USD 路径。 [官方验证包](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation) · [官方训练集](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Train)

如果 Isaac Sim 是装在 `wetop-sim` Conda 环境里的 pip 版本，激活该环境后可直接用 `python` 运行采集脚本。Isaac Sim 4.1 加载 Replicator 时会导入 AWS SDK。采集脚本会预先加载当前 Python 环境安装的 SDK，避免与 Kit 自带的 `botocore` 混用。可以用 `python -c 'import boto3.s3.transfer'` 检查当前环境的 SDK。 [Isaac Lab 同类报错](https://github.com/isaac-sim/IsaacLab/discussions/4248)

```bash
python standalone_tools/wetop_suite/physics_probe.py \
  --suite saved/wetop_suite --task 7 --output saved/wetop_probe_07
```

Task 07 的物理探测还会检查关节跟踪、按钮行程、开盖角度、两支管离架、最终对置落槽及松爪后的稳定性。`probe.json` 中的 `execution_passed` 和 `checks` 来自 PhysX 读取结果，失败时退出码为 2。检查阈值针对重建场景。若要从视频查看完整装管动作，采集命令需覆盖首支管开始移动的第 56 帧及后续阶段。

### 从源码重建

从仓库的 `GenManip-WETOP` 目录运行。离线构建和几何检查需要 NumPy、SciPy、OpenUSD 和 python-fcl。

```bash
python -m pip install numpy scipy usd-core python-fcl
python standalone_tools/wetop_suite/build.py --output saved/wetop_suite_new
```

`--task 6 --task 7` 只生成选中的任务。`--validation` 可指向另一处官方验证包，默认读取仓库旁边的 `WETOP-Bench-Validation`。构建需要该包里的原始场景、材质依赖、机器人 USD 和 R5a URDF。 [GenManip 发布说明](https://github.com/InternRobotics/GenManip/releases/tag/v1.1.0)
