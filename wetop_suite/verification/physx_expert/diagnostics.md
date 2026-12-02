# 20 项 PhysX 逐项排查

固定官方布局，每项跑一次，Task 14 再跑一次。原开环参考驱动通过 0/21。本轮默认策略通过 21/21。每行给出原先的失败动作，以及本轮通过或未通过的实测判据。逐帧位姿和驱动目标在同目录各试验的 `observed.jsonl.gz` 中。

| 任务 | 原开环试验的失败动作 | 本轮的操作 | 通过次数 | 最大穿透（mm） |
|---|---|---|---:|---:|
| 01 控量倾倒 | [倾倒量、持留及烧瓶回正失败](../reference_drives/task_01/episode_0000.json) | 持住接收量筒，控制烧瓶倾角和收腕。转移比例 54.6% | [1/1](task_01/episode_0000/probe.json) | 0.00002 |
| 02 倒液和搅拌 | [量筒未完成转移，搅拌和棒归位失败](../reference_drives/task_02/episode_0000.json) | 执行标定的关节指令，将液体倒入杯中，搅拌后把棒放回托盘。转移比例 100.0% | [1/1](task_02/episode_0000/probe.json) | 0.00310 |
| 03 磁力搅拌准备 | [搅拌子未入杯，烧杯未上搅拌台](../reference_drives/task_03/episode_0000.json) | 夹取搅拌子，从杯口释放，再持杯放到搅拌台。杯中 58.0 mL | [1/1](task_03/episode_0000/probe.json) | 0.00002 |
| 04 漏斗转移 | [漏斗未在瓶颈就位，转移失败](../reference_drives/task_04/episode_0000.json) | 夹住漏斗边缘，坐入瓶颈后将量筒口移到漏斗上方。转移比例 100.0% | [1/1](task_04/episode_0000/probe.json) | 0.00003 |
| 05 双臂拔塞 | [塞子未与瓶身分离并进入托盘](../reference_drives/task_05/episode_0000.json) | 底座先就位，左臂持瓶，右臂拔塞后放入托盘。瓶塞和瓶身间距 0.489 m | [1/1](task_05/episode_0000/probe.json) | 0.00003 |
| 06 离心机卸管 | [盖未抬到位，两管未回架](../reference_drives/task_06/episode_0000.json) | 按键解锁并开盖，沿两个斜槽轴向拔管，在架孔上方回正和松爪。两管末位距各自参考点 0.8 和 13.7 mm | [1/1](task_06/episode_0000/probe.json) | 0.61283 |
| 07 离心机装管 | [盖未抬到位，两管未进入对置槽](../reference_drives/task_07/episode_0000.json) | 按键开盖，以对置槽为目标依次插入两支管，松爪后核验。两管对置角 179.96° | [1/1](task_07/episode_0000/probe.json) | 0.00000 |
| 08 烘箱装载和调温 | [门、两件器皿及温控旋钮均未到位](../reference_drives/task_08/episode_0000.json) | 沿门框外的路径依次装入烧杯和烧瓶，关门后分两次夹转旋钮。旋钮终止角 91.19° | [1/1](task_08/episode_0000/probe.json) | 0.00002 |
| 09 整份固体称量 | [去皮和固体转移失败](../reference_drives/task_09/episode_0000.json) | 按下去皮键，根据药勺实测的取粉和倾倒动作结算转移量。天平读数 0.25 g | [1/1](task_09/episode_0000/probe.json) | 0.00002 |
| 10 终点滴定 | [阀门终止角超差](../reference_drives/task_10/episode_0000.json) | 指尖夹住阀柄端部，转腕打开并回转关闭。阀门闭合误差 0.54° | [1/1](task_10/episode_0000/probe.json) | 0.00000 |
| 11 烘箱卸载 | [门未充分打开，两件器皿未进入托盘](../reference_drives/task_11/episode_0000.json) | 保持右手夹持，将器皿直接从网架运至各自托盘位置，再关门。门闭合误差 0.04° | [1/1](task_11/episode_0000/probe.json) | 0.00000 |
| 12 斐林水浴试验 | [水浴反应和试管回架失败](../reference_drives/task_12/episode_0000.json) | 夹持试管入浴并在反应窗口内保持，提出并回架。水浴模型进度 100% | [1/1](task_12/episode_0000/probe.json) | 0.00000 |
| 13 蓝瓶反应 | [两次倒液及搅动、颜色循环失败](../reference_drives/task_13/episode_0000.json) | 把两根量筒依次对准瓶口，完成浸棒、摇匀和放棒。第二次转移比例 100.0% | [1/1](task_13/episode_0000/probe.json) | 0.00310 |
| 14 定量称粉 | [去皮、加粉和药勺回架失败](../reference_drives/task_14/episode_0000.json) | 将称量舟放上秤盘，压下去皮键，三次取粉、倾倒后归勺。天平读数 0.20 g | [2/2](task_14/episode_0000/probe.json) | 0.00002 |
| 15 烘箱取杯和混液 | [开门取杯、两次倒液和摇匀失败](../reference_drives/task_15/episode_0000.json) | 从钢丝架取出烧杯，两次倒液后摇匀，烧瓶留在烘箱。实测开门角 54.97° | [1/1](task_15/episode_0000/probe.json) | 0.12236 |
| 16 漏斗转移和上搅拌台 | [经漏斗转移和接收瓶上台失败](../reference_drives/task_16/episode_0000.json) | 依次完成漏斗就位、经漏斗转移、漏斗回架和接收瓶上台。转移比例 100.0% | [1/1](task_16/episode_0000/probe.json) | 0.00002 |
| 17 硫酸铜溶解 | [加液、固体转移、搅拌及棒归位失败](../reference_drives/task_17/episode_0000.json) | 先称取固体，再控制倒液和搅拌，最后松开玻璃棒入托盘。转移比例 100.0% | [1/1](task_17/episode_0000/probe.json) | 0.00310 |
| 18 银镜水浴试验 | [水浴反应和试管回架失败](../reference_drives/task_18/episode_0000.json) | 在水浴中夹稳试管直到模型反应完成，随后回架。水浴模型进度 100% | [1/1](task_18/episode_0000/probe.json) | 0.00000 |
| 19 留出样本定量称粉 | [去皮和终点质量失败](../reference_drives/task_19/episode_0000.json) | 实际按键去皮，完成称粉和归勺。天平读数 0.12 g | [1/1](task_19/episode_0000/probe.json) | 0.00002 |
| 20 蒸发结晶准备 | [灯芯和承皿错位，转移失败](../reference_drives/task_20/episode_0000.json) | 夹取并对准酒精灯和蒸发皿，将烧杯口移动到皿内上方倾倒。转移比例 95.6% | [1/1](task_20/episode_0000/probe.json) | 0.01963 |

对照策略固定双臂和夹爪的起始关节目标。Task 07 的按钮和装管判据、Task 14 的去皮和质量判据均失败。两次都运行到终点并通过 1 mm 接触检查。[Task 07 对照](../idle_control/task_07.json) · [Task 14 对照](../idle_control/task_14.json)

烘箱门绕负方向打开，闭合误差取实测角度的绝对值，容差为 5°。倒液量、称量读数和反应状态由实测器材运动、按键行程和停留时间驱动的简化模型计算。

20 个场景的可见网格与碰撞体按 60 Hz 复查，Task 14 另做称量专项检查。运行时在每个 PhysX 物理子步检查接触深度。[穿模复查](../reference_recheck.json) · [逐次结果和轨迹索引](summary.json)
