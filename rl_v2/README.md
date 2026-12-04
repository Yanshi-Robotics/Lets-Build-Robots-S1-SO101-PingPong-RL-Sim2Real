# `rl_v2/` — SO-101 5 V CN-2 CS 直抓 RL 平衡与交互测试台

`rl_v2/` 是独立于冻结上游 `balance/`（50/50 只读锁）的 **V2 5 V 实测校准强化学习与部署套件**，覆盖：
1. **物理夹紧 5 V 仿真环境**（`env_cn2.py`、`vec_env_v2.py`）
2. **双种子 PPO 训练与消融**（`ppo_v2.py`、`train_ppo_v2.py`、Colab L4 无头编排 `colab_cli_runner.py`、`build_colab_notebook.py`）
3. **双路线红胶皮归一化视觉映射器**（`estimator_v2.py`：`Poly2Mapper` 14 参数零延迟 + `EstimatorV2` 40k 3 帧 MLP）
4. **独立跨难度闭环评测与非遮挡四帧审片**（`eval_closed_loop_v2.py`）
5. **交互式 Sim & Real 平衡测试台**（`harness/`：零依赖本地 Web 工作台 `http://127.0.0.1:8180`）

---

## 一、核心工程设计

- **34 维观测契约（训练 / 离线视觉评测 / 真机完全一致）**：
  - `[u/R, w/R, vu/0.5, vw/0.5]`（统一走 `FdVelV2` 有限差分速度滤波，丢帧保持位置、速度 `0.8×` 衰减）
  - `(q - q_home) / 0.2`（5 臂关节相对当前 Ready 姿偏移）
  - `qd * 0.1`（5 臂关节角速度）
  - 最近 `act_hist = 4` 步动作历史（20 维）
- **物理夹紧 6-DoF Grasp DR（绕夹持中心 `CLAMP_PIVOT_M = [5.5, -5.0, -78.0] mm`）**：
  - `dx ±2.5 mm`（夹爪微弹）、`dy ±4.0 mm`（坐深）、`dz ±15.0 mm`（沿柄抓深）、`pitch/yaw ±6°`（在 200 mm 拍心产生真实 `±21 mm` 横摆，而木柄始终稳居左右双爪之内）、`roll ±5°`。
  - 叠加 M2 实测 5 V 舵机增益与 `[0.876, 1.348] N·m` 压降力矩包络、`[0, 3]` 步链路传输延迟（叠加 M2 伺服固有 `100–133 ms` 滞后共 `100–233 ms`）及 `Q_READY_V2 ± 6°` 遥操交接姿态随机化。
  - `±10°` 死区姿态正则（`home_penalty = 0.04`）+ `wrist_flex ∈ [-90°, +85°]` 软件限位。

---

## 二、交互测试台 `rl_v2/harness/` 使用手册

### 1. 启动命令

```bash
# 1. 纯仿真沙盒（零硬件依赖，在浏览器体验全部按钮、笛卡尔调平与自动落球定住）
bash scripts/launch_balance_harness.sh --mode sim

# 2. 真机只读体检（接好串口和双摄，不动电机力矩，核对白球检测、3D 镜像与 5V 电压/温度）
bash scripts/launch_balance_harness.sh --mode real --dry-run \
  --cameras configs/cameras.json \
  --follower-port /dev/ttyACM0 --leader-port /dev/ttyACM1

# 3. 真机正式测试（按网页四步流：遥操 -> 定住 -> 开启 RL 等放球 -> 落球即定住 -> 手托卸力）
bash scripts/launch_balance_harness.sh --mode real \
  --cameras configs/cameras.json \
  --follower-port /dev/ttyACM0 --leader-port /dev/ttyACM1 \
  --follower-calibration-dir <path/to/follower_calib> \
  --leader-calibration-dir <path/to/leader_calib>
```

启动后在浏览器打开 **`http://127.0.0.1:8180/`**（仅监听本机回环，按 `Ctrl+C` 安全退出）。

### 2. 状态机与硬件防呆纪律

| 状态 | 机械臂行为 | 允许迁移 |
|---|---|---|
| `IDLE` | 力矩关闭，只读遥测与视觉预览 | 点击「1. 开启遥操」（先校验 Leader-Follower 偏差 `≤ 15°`） |
| `TELEOP` | 30 Hz 主从遥操 + `gripper_guard.py` 四层电机保护（`F6 P=16/Torque=300` 咬合锁） | 夹紧拍柄并停在舒适水平姿 → 点击「2. 原地定住 `HOLD`」（锁定当前 `Goal_Position`，零重力下垂跳变） |
| `HOLD` | 锁定当前安全位置；可用 **笛卡尔微调（`±5 mm` / `±1°`）与一键调平**（余弦插值 `≤ 0.35 rad/s`） | 点击「3. 开启 RL 模式」进入 `RL_ARMED`；或手托稳球拍后二次确认「4. 安全卸力」回 `IDLE` |
| `RL_ARMED` | 原地稳持 `1.5 s` 自动标定重力下垂前馈，随后等待放球 | 人工轻放白球，红胶皮内连续 **5 帧（0.17 s）** 检出自动切入 `RL_ACTIVE` |
| `RL_ACTIVE` | 30 Hz `Poly2Mapper/EstimatorV2 → FdVelV2 → controller_v2.pt` 实时稳球并异步录像记账 | 丢球 **10 帧（0.33 s）** / 偏心 `> 68 mm` / 偏角 `> 25°` / 按 `Space` / 温升 `≥ 58°C` → **立刻定住回 `HOLD`**（绝不自动重启，需重新点击 `RUN RL`） |

### 3. 每轮 Run 自动落盘字段（`runs_summary.csv` / `runs_index.jsonl` / `run_NNN.npz` / `run_NNN_wrist.mp4`）

每次 `RL_ARMED → RL_ACTIVE → HOLD` 完整记录：`run_id`、`timestamp`、`mode`、`mapper_type`、`armed_wait_s`、`balance_s`、`passed_10s`、`outcome`（`PASS_10S` / `DROP` / `DEV_LIMIT` / `MANUAL_STOP` / `SAFETY_STOP`）、`final_dist_mm`、`min_voltage_v`、`peak_current_ma`、`peak_elbow_load_pct`、`max_temp_c`、`frames`、`note`。

---

## 三、开发测试与离线评测命令

```bash
# 运行全部 16 项不变量、四层护机与测试台集成单测
PYTHONPATH=".:/usr/lib/python3/dist-packages" balance/.venv/bin/python -m pytest -v \
  real2sim/tests/test_gripper_guard.py \
  rl_v2/tests/test_env_invariants.py \
  rl_v2/tests/test_harness.py

# 本地 200 回合写实物理夹紧视觉盲测 + 非遮挡四帧审片
MUJOCO_GL=egl balance/.venv/bin/python -m rl_v2.eval_closed_loop_v2 \
  --controller <path/to/controller_v2.pt> \
  --mode vision --mapper-type poly2 --mapper-path <path/to/poly2_mapper.json> \
  --dr-scale 0.5 --episodes 50 \
  --render-audit-img reports/rl_v2/audit_4panel_poly2_v2.jpg
```
