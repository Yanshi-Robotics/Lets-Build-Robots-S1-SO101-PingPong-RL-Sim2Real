# `rl_v2/` — SO-101 5V CN-2 CS 直抓 RL 平衡与交互测试台

`rl_v2/` 是独立于冻结上游 `balance/`（50/50 只读锁）的 **V2 5V 实测校准强化学习与部署套件**，覆盖：
1. **物理夹紧 5V 仿真环境**（`env_cn2.py`、`vec_env_v2.py`）
2. **双种子 PPO 训练与消融**（`ppo_v2.py`、`train_ppo_v2.py`、Colab L4 无头编排 `colab_cli_runner.py`、`build_colab_notebook.py`）
3. **双路线红胶皮归一化视觉映射器**（`estimator_v2.py`：`Poly2Mapper` 14 参数零延迟 + `EstimatorV2` 40k 3 帧 MLP）
4. **内置冻结权重与 HF 同步工具**（`weights/` + `weights_cli.py`）
5. **交互式 Sim & Real 平衡测试台（Workbench UI v3）**（`harness/`：`100vh` 零滚动单屏工作台、`Select → Prepare → RL` 自动状态机、MuJoCo 3D 直接拖球与 Alice 防刮桌回 REST，`http://127.0.0.1:8180`）

---

## 一、核心工程设计

- **34 维观测契约（训练 / 离线视觉评测 / 真机完全一致）**：
  - `[u/R, w/R, vu/0.5, vw/0.5]`（统一走 `FdVelV2` 有限差分速度滤波，丢帧保持位置、速度 `0.8×` 衰减）
  - `(q - q_home) / 0.2`（5 臂关节相对当前 Ready 姿偏移）
  - `qd * 0.1`（5 臂关节角速度）
  - 最近 `act_hist = 4` 步动作历史（20 维）
- **物理夹紧 6-DoF Grasp DR（绕夹持中心 `CLAMP_PIVOT_M = [5.5, -5.0, -78.0] mm`）**：
  - `dx ±2.5 mm`、`dy ±4.0 mm`、`dz ±15.0 mm`、`pitch/yaw ±6°`、`roll ±5°`，叠加 M2 实测 5V 舵机增益与 `[0.876, 1.348] N·m` 力矩包络、`[0, 3]` 步传输延迟及 `±10°` 死区姿态正则 + `wrist_flex ∈ [-90°, +85°]` 软件限位。

---

## 二、交互测试台 `rl_v2/harness/` 使用手册

### 1. 启动命令（默认 `STANDBY` 待机启动页）

```bash
# 推荐：安装后直接启动（无参数默认进入 STANDBY，零串口/零相机/零 MuJoCo 占用）
so101-balance-harness

# 或使用跨平台脚本（自动查找 venv / conda 与 MUJOCO_GL）
./scripts/launch_balance_harness.sh            # Linux / macOS
python scripts/launch_balance_harness.py       # Linux / macOS / Windows

# 也可通过命令行参数直连指定模式：
so101-balance-harness --mode sim --leader-port ""
so101-balance-harness --mode real --dry-run --cameras configs/cameras.json
```

启动后在浏览器打开 **`http://127.0.0.1:8180/`**（仅监听本机回环，按 `Ctrl+C` 安全退出）。

### 2. 模式锁与单源真值状态机（`capabilities.py` 前后端双重拦截）

| 状态 | 机械臂与系统行为 | 允许迁移 |
| --- | --- | --- |
| `STANDBY` | 默认待机态：零串口、零相机、零仿真；右侧下游全部灰锁，`/api/cmd` 强制 HTTP 400 | 在右侧 Step 0 选择 `SIM` 或 `REAL` → 通过只读系统检测 → 点击连接 |
| `IDLE` | 力矩关闭，只读遥测与视觉预览 | 点击「1 原地定住 HOLD」或满足偏差 `≤ 15°` 进入 `TELEOP` |
| `TELEOP` | 30 Hz 主从遥操 + `gripper_guard.py` 四层护机（`F6 P=16/Torque=300` 咬合锁）；Sim 抓拍带朝向防瞬移门禁 | 夹紧拍柄抬平 → 点击「1 原地定住 HOLD」 |
| `HOLD` | 锁定当前位置；未持拍时显示夹爪末端 `gripper_fk` 且仅解锁 `XYZ`；持拍后显示拍面 `blade_fk` 并解锁 `Pitch/Roll` 与 `⚖️ 一键调平` | 满足 **5 项 RL 准入**（`HOLD+力矩+非dry_run`、`已持拍`、`红胶皮≥5帧`、`倾角≤15° & z≥120mm & wrist_flex≤85°`、`5V >4.4V & <55°C`）→ 进入 `RL_ARMED`；或手托球拍二次确认卸力回 `IDLE`；或点击 `⏏ 断开连接` 回 `STANDBY` |
| `RL_ARMED` | 原地稳持 `1.5 s` 重力下垂自校准后等待放球 | 红胶皮内连续 **5 帧（0.17 s）** 检出白球自动切入 `RL_ACTIVE` |
| `RL_ACTIVE` | 30 Hz `Poly2Mapper/EstimatorV2 → FdVelV2 → controller_v2.pt` 稳球并异步录像记账 | 丢球 **10 帧** / 偏心 `> 68 mm` / 偏角 `> 25°` / 按 `Space` / 超温 `≥ 58 °C` / 断流 → **立刻定住回 `HOLD`** |

> **跨模式排他锁**：一旦连入 `SIM` 或 `REAL`，`POST /api/connect` 强制拒绝直接切换至另一模式（HTTP 400）；必须点击 **`⏏ 断开连接`**（`POST /api/disconnect`）安全释放资源返回 `STANDBY` 后再选新模式。

### 3. 每轮 Run 归档与网页同步回放

每次 `RL_ARMED → RL_ACTIVE → HOLD` 自动归档：`runs_summary.csv`、`runs_index.jsonl`、`run_NNN.npz`、`run_NNN_wrist.mp4`（系统存在 `ffmpeg` 时自动转码为浏览器兼容 H.264 + `faststart`）。点击网页台账任意行即可在回放弹窗同步查看视频（支持 `0.25× / 0.5× / 1×` 倍速与 HTTP `206` 分段拖动）及 4 联 SVG 曲线（`dist_mm`、`5V 最低电压`、`肘部负载`、`最高温度`）。

---

## 三、开发测试与离线评测命令

```bash
# 1. 权重完整性与开源卫生门禁
so101-download-weights --verify
python3 scripts/check_oss_hygiene.py

# 2. 全套四层护机、环境物理夹紧不变量与测试台集成单测（零物理硬件）
pytest -v real2sim/tests/test_gripper_guard.py rl_v2/tests/test_env_invariants.py rl_v2/tests/test_harness.py

# 3. 本地离线写实物理夹紧视觉盲测
python -m rl_v2.eval_closed_loop_v2 \
  --controller rl_v2/weights/controller_v2.pt \
  --mode vision --mapper-type poly2 --mapper-path rl_v2/weights/poly2_mapper.json \
  --dr-scale 0.5 --episodes 50 \
  --render-audit-img reports/rl_v2/audit_4panel_poly2_v2.jpg
```
