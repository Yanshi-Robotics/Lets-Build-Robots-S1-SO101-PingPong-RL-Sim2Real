# SO-101 · 5 V 乒乓球拾取与平衡 Sim2Real & RL（EP29–36）

> **2026-12-04 全链路进展更新**：基于真实 5 V 原装 SO-101 上两批共 **5 组 30 Hz 标定遥操（8,406 帧，零丢帧）** 与 7 张 `YINHE CN-2 CS (118.0 g)` 测绘图，本仓库现已打通 **Real2Sim 物理建模（`real2sim/`）→ Colab L4 双种子 30.72M 步抗抓握偏差 PPO 训练（`rl_v2/`，公开权重已托管 HF Hub）→ 物理夹紧 20 万帧视觉映射器重拟合与 2,600 回合配对盲测（写实闭环 `92.0%`）→ 零依赖本地交互测试台（`rl_v2/harness/`，`http://127.0.0.1:8180`）**。**乒乓球主动击球已迁至 Season 3 · XLeRobot 双臂 12 V 模块**，`paddle/` 与 `design/` 保留只读归档。

本仓库坚持 **5 V 原装 SO-101 夹爪不拆、零 3D 打印任务道具**主线：以市售现货 **`118.0 g` 银河 `YINHE CN-2` 儿童单面胶直拍短柄（`CN-2 CS`）** 为唯一主线末端，优先攻克 **5 V 真机 RL 稳球主线**，待 20 轮真机稳球达标后再推进 EP35–36 自主拿放。

> **证据分层说明（严守真实性边界）**：
> - **已完成真机实测采集与建模（`real2sim/` + `reports/real2sim_v2/`）**：`118.0 g` / `L_com = 138.0 mm` 实体资产、5 V STS3215 动力学留出集验证（`0.517°` RMSE vs. 上游 `1.789°`；`0.445°` 重力下垂误差）、`IoU = 0.8965` 腕摄几何对齐、882 帧实拍视频滚动白球跟踪（`87` 有效球帧、`0.21%` 空拍反光误报）。
> - **已完成仿真训练与离线闭环盲测（`rl_v2/` + `reports/rl_v2/`）**：Colab L4 双种子 `30.72M` 步 PPO（公开权重 [`yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203`](https://huggingface.co/yanshi-robotics/so101-ppo-cn2-direct-grasp-v2-20261203)）；物理夹紧 `ClampedEnv` 2,600 回合盲测中，状态空间 `DR=0.5` **`100.0%`**、`DR=1.0` **`93.0%`**，单目视觉闭环 `DR=0.0` **`100.0%`**（`Poly2` 定位误差 `1.75 mm`）、写实 `DR=0.5` **`92.0%` (`184/200`)** 且腕部触限 **`0.00%`**。
> - **已就绪交互测试台（`rl_v2/harness/`）**：`16/16 pytest` 与 `:8180` 仿真沙盒实跑全通过（含「遥操 → 原地定住 + 笛卡尔调平 → 点击 `RUN RL` 放球 5 帧触发 → 落球 10 帧即刻定住 + MP4/NPZ/CSV 自动记账 → 手托安全卸力」）。
> - **待真机实测项**：使用 `rl_v2/harness/` 在真实 5 V SO-101 上完成 20 轮独立放球平衡验收与 5 V 压降/温升台账（全部真机上电操作须由操作者亲手执行）。

---

## 快速上手：启动交互式测试台（`http://127.0.0.1:8180`）

```bash
# 1. 零硬件仿真沙盒（直接体验双路实时视图、笛卡尔调平、虚拟放球平衡、落球自动定住与 Run 台账）
bash scripts/launch_balance_harness.sh --mode sim

# 2. 真机只读体检（不动任何电机力矩，核对双摄视角、白球检测、3D 镜像与 5 V 电压/温度）
bash scripts/launch_balance_harness.sh --mode real --dry-run \
  --cameras configs/cameras.json \
  --follower-port /dev/ttyACM0 --leader-port /dev/ttyACM1

# 3. 真机正式实测（按网页 4 步流：1.遥操夹紧到 Ready -> 2.原地定住/调平 -> 3.点 RUN RL 放球 -> 落球自动定住 -> 4.手托卸力）
bash scripts/launch_balance_harness.sh --mode real \
  --cameras configs/cameras.json \
  --follower-port /dev/ttyACM0 --leader-port /dev/ttyACM1 \
  --follower-calibration-dir <follower_calib_dir> \
  --leader-calibration-dir <leader_calib_dir>
```

> **开发测试命令**：运行全套四层护机、环境物理夹紧不变量与测试台状态机/HTTP 集成单测（16 项）：
> ```bash
> PYTHONPATH=".:/usr/lib/python3/dist-packages" balance/.venv/bin/python -m pytest -v \
>   real2sim/tests/test_gripper_guard.py \
>   rl_v2/tests/test_env_invariants.py \
>   rl_v2/tests/test_harness.py
> ```

---

## 目录结构

| 目录 / 入口 | 职责与定位 | 核心产物 |
|---|---|---|
| [`rl_v2/`](rl_v2/README.md) | **V2 5 V 物理夹紧 RL 训练、视觉映射器与交互测试台** | `env_cn2.py`、`train_ppo_v2.py`、`estimator_v2.py`、`eval_closed_loop_v2.py`、`colab_cli_runner.py`、**`harness/`（Web 测试台）**、`tests/` |
| [`real2sim/`](real2sim/README.md) | **Real2Sim V2 实物标定建模（M0–M5）与四层电机保护** | `gripper_guard.py`、`record_calibration_teleop.py`、`build_paddle_asset.py`、`fit_actuator_sysid.py`、`calibrate_latency_and_grasp.py`、`vision_white_ball.py`、`assets/scene_cn2_direct_grasp.xml` |
| [`scripts/`](scripts/launch_balance_harness.sh) | 一键启动脚本与网站资源核验工具 | `launch_balance_harness.sh`、`sync_site_assets_and_verify.py` |
| [`notebooks/`](notebooks/rl_v2_cn2_ppo_and_estimator_colab.ipynb) | Google Colab L4 单 Cell 全量复现 Notebook | `rl_v2_cn2_ppo_and_estimator_colab.ipynb`（含 NVIDIA EGL 317× 加速、HF 自动断点续训与停计 CU） |
| [`configs/`](configs/cn2_paddle_default.json) | 球拍物理参数与双摄模板配置 | `cn2_paddle_default.json`（schema v2）、`cameras.example.json` |
| [`reports/`](reports/) | 分阶段定量报告与视觉审片图集（严格分目录） | `reports/real2sim_v2/`（M0–M5 报告与 5 图）、`reports/rl_v2/`（PPO 曲线、物理夹紧视觉闭环图、四帧定格图与盲测 JSON） |
| [`data/`](data/) | 实物测绘原图、派生轮廓与遥操审计汇总 | `paddle_measurements/{raw,derived}/`、`teleop_calibration/audit_summary_20261203.json` |
| [`balance/`](balance/README.md) | 上游 `zecice/so101-pingpong-balance` 锁定基线（`MANIFEST.json` **50/50 只读完整**） | `scripts/{pose_guide_5v,eval_cn2_paddle,plot_r2_comparison}.py`、`evidence/` |
| [`posture/`](posture/README.md) | 纯 CPU 姿态优化与四拍 5 V 力矩包络对照 | `sim/r2_compare.py`、`evidence/r2_vs_90g_vs_200g.json` |
| [`paddle/`](paddle/README.md) & [`design/`](design/EP34-active-hitting-design.md) | 历史垂直落球击球基准、选修 R2 轻拍与旧设计归档（只读） | `eval_vertical_drop_5v.py`、`deliverables/*.3mf` |

---

## 核心定量验收汇总

### 1. Real2Sim V2 实物标定与 5 V 动力学辨识（2026-12-03）

| 阶段 | 核心指标 | 实测结果 | 门禁 | 结论 |
|---|---|---|---:|---|
| **Audit + Guard** | 5 组 30 Hz 遥操完整性 & 四层保护单测 | `8,406` 帧零丢帧；`5/5 pytest` 通过 | `≥ 3` 组 / 全过 | PASS |
| **M1 + M2** | `CN-2 CS` 实体资产 & 5 V 动力学留出集盲测 | `118.0 g` / `0.0000 mm` 静球漂移；**`0.517°` RMSE**（`3.46×` 优于上游）；`0.445°` 重力下垂误差 | `< 1.5°` / `< 0.8°` | PASS |
| **M3 + M4** | 腕摄几何对齐 & 882 帧实拍视频抗高光检测 | 针孔轮廓 **`IoU = 0.8965`**；红胶皮召回 `100.0%`；滚动白球 `87` 帧；空拍误报 **`0.21%` (`1/474`)** | `< 1.0%` 误报 | PASS |

### 2. Colab L4 PPO 主训 & 物理夹紧视觉闭环 2,600 回合盲测（2026-12-04，离线仿真基准）

| 评测项（冻结 `cn2_v2_seed1`，30.72M 步 Colab L4，各 200 回合） | 标称 `DR=0.0` | 写实夹紧 `DR=0.5` | 极限夹紧 `DR=1.0` | `DR=0.5` 误差 / 腕触限 |
|---|---:|---:|---:|---:|
| **纯状态空间（Oracle）** | `200/200 (100.0%)` | **`200/200 (100.0%)`** | **`186/200 (93.0%)`** | `—` / `0.00%` |
| **单目视觉 `Poly2Mapper`（14p 零延迟，默认主选）** | `200/200 (100.0%)` (`1.75 mm`) | **`184/200 (92.0%)`** (`L3=94%`) | `131/200 (65.5%)` | `5.11 mm` / **`0.00%`** |
| **单目视觉 `EstimatorV2`（40k 3 帧 MLP，备选）** | `200/200 (100.0%)` (`3.61 mm`) | **`184/200 (92.0%)`** (`L3=92%`) | `130/200 (65.0%)` | `4.31 mm` / **`0.00%`** |

---

## 5 V 真机运行安全红线

1. **四层电机保护全程启用**：臂部 `F1–F5` 设 `P=32, D=32` 抑制重力下垂；夹爪 `F6` 硬件降额至 `P=16, Torque_Limit=300` + 位置滞后咬合锁（`bite_state - 1.5%`）；`wrist_flex` 软件限位 `[-90°, +85°]`，单步限幅 `10°`。
2. **手托卸力与异常保锁**：`rl_v2/harness/` 关闭力矩前必须通过“单手已托住球拍”二次确认；若悬空状态遇异常退出，默认保留 `HOLD` 锁定力矩而不空中砸拍。
3. **间歇散热纪律**：5 V 持 `118 g` 球拍静载高于 `0.350 N·m` 连续热载，每连续通电 **`3–5 分钟`** 须手托球拍安全卸力冷却，严守 **`52 °C` 预警 / `58 °C` 自动停机 / `< 4.5 V` 欠压预警**。
