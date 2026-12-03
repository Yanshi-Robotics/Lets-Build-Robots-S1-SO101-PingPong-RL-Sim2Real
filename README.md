# SO-101 · 乒乓球拾取与平衡 Sim2Real & RL（EP29–36）

> **2026-12-03 主线收敛与 Real2Sim V2 验收更新**：基于真实 5 V 原装 SO-101 上两批共 **5 组 30 Hz 遥操标定数据（8,406 帧，零丢帧）** 与 7 张静态实拍测绘，Season 1 Module 5（`EP29–36`）正式收敛为 **VLA 零道具平桌面直抓球拍 → 平稳抬起至内收准备姿 → 人工轻放白球（腕摄连续 5 帧自动触发）→ 5 V 抗抓握偏差 RL 实时视觉平衡 → 水平放回桌面**。全套 Real2Sim 建模与验证流水线（`real2sim/`，`M0–M5`）已跑通并编译生成 `real2sim/assets/scene_cn2_direct_grasp.xml`；**乒乓球主动击球已正式迁入 Season 3 · XLeRobot 双臂 12 V 模块**，下方 `paddle/` 与 `design/` 保留为历史纯 CPU 对照档案不删除。

本仓库为《一起手搓机器人》Season 1 **Module 5（`Sim2Real & RL`，`EP29–36`）** 的统一代码、实物标定数据与实验证据仓，坚持 **5 V 原装 SO-101 夹爪不拆、零 3D 打印任务道具主线**：以市售实购 **`118.0 g` 银河 `YINHE CN-2` 儿童单面胶直拍短柄（`CN-2 CS`）** 为主线末端（保留 R2 `46.92 g` 实心 3D 打印拍作为选修轻量化拓展对照）。

> **证据分层说明**：
> - **已完成真机静态测绘 + 5 组 30 Hz 遥操辨识（`real2sim/` + `reports/real2sim_v2/`）**：`118.0 g` 实测质量、`L_com = 138.0 mm` 刀口法质心、正交轮廓与分层厚度（`148.4 × 154.9 × 9.6 mm`）、5 V STS3215 动力学留出集验证（`0.517°` RMSE vs. 上游 `1.789°`；`0.445°` 静态重力下垂误差）、端到端延迟拆解（`100 ms` `action→state` + `33–67 ms` 视觉）、5 次重抓离散度与抗高光白球检测（`100.0%` 红胶皮召回、`0.00%` 空拍高光误报）。
> - **待真机验证项**：基于新场景重训的抗抓握偏差 RL 平衡策略真机 20 轮验收、VLA 抓拍交接 10 轮验收，以及端到端 10 局一镜到底验收。

## 目录结构

| 目录 | 定位与入口 | 核心交付物 |
|---|---|---|
| [`real2sim/`](real2sim/README.md) | **Real2Sim V2 全链路建模、四层电机保护与采集审计（M0–M5）** | `gripper_guard.py`、`record_calibration_teleop.py`、`audit_teleop_data.py`、`build_paddle_asset.py`、`fit_actuator_sysid.py`、`calibrate_latency_and_grasp.py`、`vision_white_ball.py`、`assets/scene_cn2_direct_grasp.xml` |
| [`configs/`](configs/cn2_paddle_default.json) | 球拍与双摄统一配置文件 | `cn2_paddle_default.json`（schema v2，实测标定回填）、`cameras.example.json` |
| [`data/`](data/) | 实物测绘原图、派生轮廓与两批 5 组 30 Hz 遥操标定数据 | `paddle_measurements/{raw,derived}/`、`teleop_calibration/audit_summary_20261203.json` |
| [`reports/real2sim_v2/`](reports/real2sim_v2/report.md) | **Real2Sim V2 定量报告与视觉审计图集** | `report.md`、`summary.json`、`cn2_paddle_6view_audit.png`、`m2_sysid_validation.png`、`m3_wrist_grasp_alignment.jpg`、`m4_vision_validation.jpg`、`m5_sim_vs_real_wrist_comparison.jpg` |
| [`balance/`](balance/README.md) | 上游 `zecice/so101-pingpong-balance` 全树锁定 vendor（`MANIFEST.json` 50 文件只读完整）+ `CN-2 CS (118 g)` 纯 CPU 评测 | `scripts/{pose_guide_5v,eval_cn2_paddle,plot_r2_comparison}.py`、`evidence/{eval_cn2_5v,eval_cn2_cam,p2_r2_vs_90g_vs_200g.png}` |
| [`posture/`](posture/README.md) | 独立纯 CPU 姿态优化与四拍（`CN-2 CS 118 g` / `90 g` / `200 g` / `R2 46.9 g`）5 V 力矩包络研究 | `sim/r2_compare.py`、`evidence/r2_vs_90g_vs_200g.json`、`figures/r2_vs_90g_vs_200g_torque.png` |
| [`paddle/`](paddle/README.md) | 历史纯 CPU 垂直落球击球对照基准 + 选修 R2 轻量化打印件 | [5 V 垂直击球基准](paddle/tools/eval_vertical_drop_5v.py)、`evidence/vertical_drop_hit_5v.json`、`deliverables/*.3mf` |
| [`design/`](design/EP34-active-hitting-design.md) | 历史主动击球与切换设计归档 | [EP34-active-hitting-design.md](design/EP34-active-hitting-design.md)、[EP35-capstone-switching-design.md](design/EP35-capstone-switching-design.md) |

## Real2Sim V2 实测验收摘要（2026-12-03）

| 阶段 | 核心指标 | 实测结果 | 目标门禁 | 结论 |
|---|---|---|---|---|
| **Audit** | 两批 5 组 30 Hz 遥操数据完整性 | `8,406` 帧、严格 `30.00 Hz` 零丢帧、4 个静停平台 | `≥ 3` 组零丢帧 | PASS |
| **Guard** | 四层电机保护单元测试 (`gripper_guard.py`) | `5/5 pytest` 通过（`F6 P=16/Torque=300` + 咬合锁 + `wrist_flex ≤ 85°`） | 全部通过 | PASS |
| **M1** | `CN-2 CS` 实体资产与 3 s 静球漂移 | `118.0 g` / `L_com 138.0 mm` / **`0.0000 mm`** 漂移 | `< 0.5 mm` | PASS |
| **M2** | 5 V 动力学留出轨迹 RMSE（`1203 Ep0` 盲测） | **`0.517°`**（上游 `kp=998` 为 `1.789°`，提升 `3.46×`） | `< 1.5°` | PASS |
| **M2** | 4 平台平均静态重力下垂误差 | **`0.445°`**（内收 `1.38°` vs `1.38°`，外伸 `3.05°` vs `2.47°`） | `< 0.8°` | PASS |
| **M3** | 5 次重抓范围与腕摄针孔轮廓 IoU | 深度 `35.5 mm` / 横向 `37.2 mm`；斜夹 `+31.28°`；IoU `0.8342`（凸包 `0.8686`，广角畸变残差） | 实报保留 | 实报 |
| **M4** | 腕摄红胶皮召回 / 空拍高光误报率 | **`100.0%` (`882/882`)** / **`0.00%` (`0/474`)** | `> 95%` / `< 1.0%` | PASS |
| **M5** | V2 场景编译 & `balance/` 冻结核验 | `scene_cn2_direct_grasp.xml` 零警告编译；`balance/MANIFEST.json` 50/50 完整 | 零警告 / 50/50 | PASS |

## 历史纯 CPU 基线摘要（2026-11-27，保留不变）

1. **安全内收姿 `Q_SAFE_RET (r=0.24 m, z=0.32 m)` 力矩与限位救场**：静态力矩从外伸 `HOME_Q` 的 `0.856 N·m` 压降至 **`0.508 N·m`（削减 `40.7%`）**，保留 `≥ 26.8°` 腕部限位余量；纯 CPU 状态空间平衡达 **`195/200 (97.5%)`**，120 回合腕摄闭环达 **`117/120 (97.5%)`**。
2. **真机散热红线**：因 `0.508 N·m` 高于 STS3215 连续热载 `0.350 N·m`，真机试验严守每运行 `3–5 分钟` 回休息位卸力冷却（外壳 `< 55 °C`）。
