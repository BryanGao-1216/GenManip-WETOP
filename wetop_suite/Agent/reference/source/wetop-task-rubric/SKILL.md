---
name: wetop-task-rubric
description: 用于 WET-OP 仿真测评的任务选择、阶段规划和完成判定。按场景运行标识或官方展示编号，读取当前任务的目标、分阶段操作说明、公开达标条件及权重。覆盖 14 个有示范任务和 6 个零样本任务。
---

# WET-OP 任务标准

从回合的 `episode_id`、任务名或语言指令确定目标，打开下表中对应的一张任务卡。路径如 `scientific_experiments/task_01_pour_flask_to_cylinder/validation_mixed_1`，使用其中的 `task_01_pour_flask_to_cylinder` 一段查表。官网展示 04 对应该任务。遇到裸数字且编号体系不明时，用回合指令核对器具和目标，或请用户提供任务名。

给外部策略模型组装上下文时，随当前指令附上选中的任务卡正文。若运行的恰好是公开的本地倒液开局 `validation_mixed_1/000`，同时附上卡末链接的采样要求。

**执行阶段。** 卡片给出公开评分阶段 S1、S2 等，以及各阶段的操作说明和计分条件。结合当前画面、腕姿或仪器读数判断当前阶段的进展，再安排下一步。同阶段按对象和条件分别检查，动作顺序结合回合指令与现场状态确定。即使已达到部分得分门槛，也应继续完成回合指令指定的液量、质量或器具归位要求。

**核对分值。** 每行的最高分为「每项分值 × 计分项数」，同一任务的分值合计为 1。计分项数表示有几个独立评分项，例如两支离心管分别得分。估计液量或反应进度时，依据可见的液面、颜色或读数描述进展。用公开阈值规划下一步，报告得分时以裁判结果为准。

## 任务索引

| 官网展示 | 平台或数据集运行标识 | 任务卡 | 类型 |
|---:|---|---|---|
| 01 | `task_03_magnetic_beaker_stirrer` | [磁力搅拌装置就位](references/task_03_magnetic_beaker_stirrer.md) | 有示范 |
| 02 | `task_05_remove_container_lid` | [双臂拔取瓶塞](references/task_05_remove_container_lid.md) | 有示范 |
| 03 | `task_12_fehling_test` | [斐林试剂水浴实验](references/task_12_fehling_test.md) | 有示范 |
| 04 | `task_01_pour_flask_to_cylinder` | [锥形瓶向量筒倒液](references/task_01_pour_flask_to_cylinder.md) | 有示范 |
| 05 | `task_02_pour_liquid_and_stir` | [倒液与搅拌](references/task_02_pour_liquid_and_stir.md) | 有示范 |
| 06 | `task_04_pour_liquid_with_funnel` | [借助漏斗转移液体](references/task_04_pour_liquid_with_funnel.md) | 有示范 |
| 07 | `task_13_blue_bottle_reaction` | [蓝瓶变色循环](references/task_13_blue_bottle_reaction.md) | 有示范 |
| 08 | `task_06_remove_centrifuge_tubes` | [离心机卸管](references/task_06_remove_centrifuge_tubes.md) | 有示范 |
| 09 | `task_07_insert_centrifuge_tubes` | [离心机装管](references/task_07_insert_centrifuge_tubes.md) | 有示范 |
| 10 | `task_08_place_container_in_oven` | [干燥箱装载与温度设置](references/task_08_place_container_in_oven.md) | 有示范 |
| 11 | `task_11_remove_container_from_oven` | [从烘箱取出两件器皿](references/task_11_remove_container_from_oven.md) | 有示范 |
| 12 | `task_09_solid_weighing` | [整份固体样品称量](references/task_09_solid_weighing.md) | 有示范 |
| 13 | `task_10_titration_experiment` | [以颜色终点判定的滴定](references/task_10_titration_experiment.md) | 有示范 |
| 14 | `task_14_fixed_weight_weighing` | [按指定质量称取粉末](references/task_14_fixed_weight_weighing.md) | 有示范 |
| 15 | `task_z1_remove_beaker_pour_shake` | [从烘箱取杯、转液并摇匀](references/task_z1_remove_beaker_pour_shake.md) | 零样本 |
| 16 | `task_z2_key_steps_in_mof` | [经漏斗向锥形瓶转液并放上搅拌器](references/task_z2_key_steps_in_mof.md) | 零样本 |
| 17 | `task_z6_evaporative_crystallization_prep` | [布置蒸发结晶装置](references/task_z6_evaporative_crystallization_prep.md) | 零样本 |
| 18 | `task_z3_boat_pour_stir` | [转移并溶解硫酸铜晶体](references/task_z3_boat_pour_stir.md) | 零样本 |
| 19 | `task_z4_silver_mirror_reaction` | [观察水浴中的银镜反应](references/task_z4_silver_mirror_reaction.md) | 零样本 |
| 20 | `task_z5_fixed_weight_weighing` | [按新目标质量称取粉末](references/task_z5_fixed_weight_weighing.md) | 零样本 |

任务卡的阈值、阶段、权重及计分项数取自同一版官方文档。仅当有对应的公开回合配置时，才采用其中的采样间隔和连续次数。[官方 20 项任务评分表](https://github.com/Sage-PhysicalAI/Wet-OP-Bench-doc/blob/76ef1c9237cc954e8548f32ac63a706a4c4a4380/assets/tasks.js) · [公开验证集](https://huggingface.co/datasets/InternRobotics/WETOP-Bench-Validation)
