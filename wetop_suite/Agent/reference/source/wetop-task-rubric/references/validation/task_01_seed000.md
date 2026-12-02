# 公开倒液样例的采样条件

适用范围为本地 `task_01_pour_flask_to_cylinder/validation_mixed_1/000`。下表的「步」指仿真物理步。每项从所属阶段启用时开始计数，检查失败会清零该项的连续计数。

| 检查项 | 物理步采样间隔 | 连续达标次数 |
|---|---:|---:|
| S1 量筒偏离竖直 5°–45° | 20 | 6 |
| S2 至少 1% 的原液进入量筒 | 100 | 2 |
| S3 两容器合计保留至少 95% 的原液 | 100 | 2 |
| S3 量筒偏离竖直不超过 10° | 50 | 3 |
| S3 锥形瓶偏离竖直不超过 10° | 50 | 3 |

先稳定量筒的实际倾角，再保持接收姿态。左手可在这段时间靠近和对口。一次腕部旋转命令仅表示已要求改变姿态，后续从可见筒身确认是否保持。完成 S1 后，裁判才开始采样 S2。

样例在 `meta_info.pkl` 的 `goal` 中定义采样间隔和成功计数阈值。每次达标增加一个采样间隔，累计值严格超过阈值时通过。因此 S1 每次加 20，连续第 6 次达到 120，通过阈值 100。[公开样例配置](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation/blob/f7d34bc5380b2e48271a92bc9f69d8f1beab4b2d/saved/tasks/scientific_experiments/task_01_pour_flask_to_cylinder/validation_mixed_1/000/meta_info.pkl) · [计数实现](https://github.com/Sage-PhysicalAI/GenManip/blob/v1.1.0/genmanip/core/metrics/base.py#L49-L62) · [阶段推进实现](https://github.com/Sage-PhysicalAI/GenManip/blob/v1.1.0/genmanip/core/metrics/metrics_manager.py)
