# Research Methodology · SO-101 Level-Paddle Posture & 200 g Torque Envelope

## 1. Six Core Research Questions

1. **Q1 · Static Minimum-Torque Posture & Geometric Lower Bound**: Across the reachable horizontal-blade workspace `(r, z)` of SO-101 (`grip_rot = -90°`), which joint configuration `q*_static` minimizes worst-case joint torque, and why does `wrist_flex` exhibit a posture-independent static torque floor?
2. **Q2 · Dynamic Wobble Torque Envelope (`200 g` under `5V / 7.4V / 12V`)**: Under small vertical oscillations (`2 / 5 / 10 mm` at `0.5 / 1 / 2 Hz`), blade tilts (`1° / 3°` at `1 Hz`), and combined motions (`10 mm @ 2 Hz + 3° @ 1 Hz`), what are each joint's peak torque, RMS torque, and estimated current? What exact `(amplitude, frequency)` envelope is feasible under 5V continuous (`0.35 N·m`), 5V 65% peak (`0.876 N·m`), 5V stall (`1.348 N·m`), and 4.7V brownout (`1.267 / 0.331 N·m`)?
3. **Q3 · Hardware Upgrade Threshold (`5V vs. 7.4V vs. 12V`)**: For the identical optimal posture and wobble trajectory, what is the minimum supply/servo configuration that satisfies continuous, 65% peak, and stall criteria for 90 g, 150 g, and 200 g paddles?
4. **Q4 · Kinematic Structure & Robustness (`5-DoF` Constraints, Nullspace, Sensitivity)**: With 5 arm joints (`shoulder_pan`, `shoulder_lift`, `elbow_flex`, `wrist_flex`, `wrist_roll`) and 5 blade constraints (`x, y, z` blade center + 2-DoF blade normal `[0,0,1]`), is there any roll nullspace? How sensitive is the nominal optimum to joint margins (`>= 0.1 rad`), Jacobian conditioning (`cond < 100`), collisions, and `±5 mm` clamp-offset perturbations?
5. **Q5 · Control-Rate Saturation (`30 Hz × 0.04 rad`)**: Even if actuator torque were sufficient, does the upstream 30 Hz / `0.04 rad/step` (`1.2 rad/s`) delta-position controller possess enough velocity bandwidth to track 1 Hz and 2 Hz wobble trajectories?
6. **Q6 · Forward Servo Verification (5V Model Only)**: When replacing the upstream `±3.35 N·m` actuator ceiling with the actual `±1.348 N·m` 5V model in forward MuJoCo simulation (`mj_step`), does torque saturation cause visible tracking lag or sag on the optimal posture vs. `HOME_Q`?

---

## 2. Modeling & Computational Pipeline

### 2.1 Model Variants (`sim/model.py`)
All variants are deterministically derived via XML transformation from `../balance/assets/so101/so101_new_calib_paddle.xml` (SHA-256 recorded in `evidence/model_variants.json`), with:
- Ground plane at `z = 0` (matching `scene_balance.xml`); ball excluded from static/wobble inverse dynamics and included only when checking contact/hitting geometry.
- Real clamping rotation `grip_rot_deg = -90°` applied to `<body name="paddle">` (`quat = [cos(-45°), 0, 0, sin(-45°)]`) so the paddle sits edge-on to the wrist camera, matching `sim/env.py:142-144`.
- **3 Voltage Tiers**:
  - `5V` (Season 1 standard 7.4V C001 on 5V 4A PSU): `forcerange = ±1.348 N·m`, 65% peak = `0.876 N·m`, continuous = `0.350 N·m` (range `0.33–0.41`), 4.7V brownout = `1.267 / 0.331 N·m`.
  - `7.4V` (C001 rated): `forcerange = ±1.910 N·m`, 65% peak = `1.243 N·m`, continuous = `0.490 N·m`.
  - `12V` (Pro STS3215-12V): `forcerange = ±2.940 N·m`, 65% peak = `1.910 N·m`, continuous = `0.980 N·m`.
- **3 Paddle Masses** (marked as **unmeasured model assumptions** until physically weighed):
  - `90 g` (upstream XML baseline: `mass=0.09`, `pos=(0, 0.005, -0.185)`, `diaginertia=(2.5e-4, 4.0e-4, 2.5e-4)`).
  - `150 g` & `200 g` (same geometry/CoM assumption, inertia linearly scaled by `m / 0.09`; sensitivity check adds `±5 mm` CoM/clamp shift along tool axis `-z`).

### 2.2 Coordinates & 5-DoF Inverse Kinematics (`sim/ik.py`)
- **Radial origin**: `r` is measured in the horizontal `x-z` plane from the `shoulder_pan` joint axis at `x_pan = 0.0388353 m` (`y = 0`), matching `so101_new_calib_paddle.xml:59`.
- **End-effector frame**:
  - Blade center `c = d.geom_xpos[paddle_blade]` (offset `5 mm` from the `wrist_roll` axis via `pos="0 0.005 -0.215"`).
  - Blade face normal `n = d.geom_xmat[paddle_blade][:, 2]` (aligned with rotated gripper `+y`), constrained to point upward (`n · [0,0,1] > 0`) with tilt error `<= 0.5°`.
- **Square 5×5 system**: 5 active arm joints vs. 5 scalar constraints (`c_x - (x_pan + r) = 0`, `c_y = 0`, `c_z - z = 0`, `n_x = n_x*`, `n_y = n_y*`). Because the system is square (no redundant DoF), there is **no roll nullspace** for a fixed `(r, 0, z)` horizontal blade target.
- **Solver**: Multi-start Levenberg–Marquardt (damped least-squares) with warm-start continuation across adjacent grid/trajectory points; rejects candidates violating:
  - level/tilt tolerance `> 0.5°` (or position error `> 0.5 mm`);
  - joint limit margin `< 0.10 rad`;
  - Jacobian condition number `cond(J) >= 100`;
  - floor clearance (`min geom z <= 0.01 m` for non-base links) or self-collision (`d.ncon > 0`).

### 2.3 Static & Dynamic Torque Computation (`sim/torque.py`)
- **Static torque**: `mujoco.mj_forward(m, d)` at `qd = 0, qdd = 0`, reading `d.qfrc_bias[dof_ids]` (pure gravity torque, independent of viscous damping).
- **Dynamic torque**: Generate dense smooth IK trajectory `q(t)` at `dt = 1/480 s` (matching MuJoCo physics step), verify branch continuity, compute central-difference `qd(t)` and `qdd(t)`, evaluate `mujoco.mj_inverse(m, d)` (which includes inertia/Coriolis/gravity + passive joint damping `0.60 N·m·s/rad`, armature `0.028 kg·m²`, and dry `frictionloss = 0.052 N·m` via `qfrc_inverse`).
- **Metrics reported per joint**:
  - `|τ_static|`, `|τ_peak|`, `τ_rms`, peak/RMS motor current estimate (`I ≈ I_nl + (|τ| / τ_stall) · (I_stall - I_nl)`), and utilization ratios against Continuous, 65% Peak, and Stall limits across 5V / 7.4V / 12V / 4.7V.
  - Peak joint velocity `max |qd|` compared directly against the `1.20 rad/s` (`30 Hz × 0.04 rad`) controller cap.

### 2.4 Optimization & Robustness Selection (`sim/optimize.py`)
- Primary objective: minimize worst-case dynamic peak utilization `J_peak = max_j |τ_peak,j| / 0.876` under the reference wobble (`200 g`, `1 Hz / 10 mm` and `2 Hz / 10 mm + 3°/1 Hz`).
- Secondary metrics: static max utilization `max_j |τ_static,j| / 0.35`, continuous RMS utilization, and sum-of-squares `Σ τ_j²` (reported strictly as a Pareto trade-off, never hiding a single overloaded joint).
- **Plateau robustness**: Because a `2%` static plateau can collapse to a single grid cell near the workspace boundary, candidate selection checks joint limit margin, collision clearance, Jacobian condition number, and `±5 mm` clamp perturbation stability.

### 2.5 Forward Servo Validation (`sim/validate.py`)
- Uses the compiled **`1.348 N·m` 5V model** (never the upstream `3.35 N·m` model) to simulate closed-loop PD position tracking (`mj_step` at 480 Hz, control updates at 30 Hz both with and without the `0.04 rad/step` action clamp), measuring actual actuator saturation (`|qfrc_actuator| >= 1.348`), blade height/tilt tracking error, and comparison against `HOME_Q`.
