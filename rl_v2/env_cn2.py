"""V2 MuJoCo Gymnasium environment for 5 V SO-101 + YINHE CN-2 CS (118.0 g) direct-grasp balancing.

Key differences from frozen upstream `balance/sim/env.py`:
  - Uses Real2Sim-calibrated `real2sim/assets/scene_cn2_direct_grasp.xml` (5 V STS3215 SysID gains,
    physical mid-handle oblique seating IoU=0.8965, low-torque `Q_READY_V2` = 0.750 Nm).
  - Online zero-recompile physically clamped 6-DoF Grasp-Pose DR pivoted at the jaw clamp center
    `CLAMP_PIVOT_M = [5.5, -5.0, -78.0] mm` (dx +-2.5 mm jaw flex, dy +-4.0 mm seating, dz +-15 mm depth,
    pitch/yaw +-6 deg swinging blade center +-21 mm, roll +-5 deg) plus Ready-Pose variation DR.
  - Real measured transport dead-time DR [0, 3] steps (0-100 ms ON TOP of M2 5 V servo lag ~100-133 ms)
    with `act_hist = 4` (34-D obs).
  - 5 V actuator gain & torque-ceiling DR [0.876, 1.348] N*m (covers both 65% safety limit & voltage sag)
    and software wrist_flex soft stop [-90, +85] deg matching `real2sim/gripper_guard.py`.
  - Deadzone posture regularization (+-10 deg free zone) so posture penalty never suppresses +-8 deg grasp-tilt leveling.

Blade frame convention (shared identically across env, Poly2Mapper, EstimatorV2, and run_real_v2.py):
  - Origin: `blade_center` site on top of the red rubber.
  - `u` (+Y_paddle): lateral across blade width (+left in wrist image -> -u_img).
  - `w` (+X_paddle): handle-to-tip depth (+far tip -> -v_img).
  - `n` (+Z_paddle): red-rubber outward normal (resting 40 mm ball center sits at h = +0.020 m).
"""
from __future__ import annotations

import colorsys
import json
import math
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parent.parent
SCENE_V2 = REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml"
CN2_CONFIG = REPO_ROOT / "configs" / "cn2_paddle_default.json"
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]

# Blade effective radius for normalization (CN-2 CS width = 148.4 mm -> R = 74.2 mm)
BLADE_RADIUS_M = 0.074
BALL_RADIUS_M = 0.020
# Physical jaw-clamp pivot in gripper frame (where SO-101 jaws grip the CN-2 CS mid-handle)
CLAMP_PIVOT_M = np.array([0.0055, -0.005, -0.078], dtype=np.float64)
GRIPPER_CLAMPED_RAD = 0.18  # ~10.3 deg: snug visual contact on 26 mm wooden handle

# Overhead red-rubber vision error model (calibrated against measured 0.78 x 0.84 mm Poly2 MAE + glare margins)
# Expressed in normalized blade units (/ R): [u_lateral, w_depth]
BN_BIAS_V2 = np.array([0.003, 0.0045], dtype=np.float64) / BLADE_RADIUS_M   # ~3-4.5 mm per-episode calibration bias
BN_OU_V2 = np.array([0.0015, 0.0025], dtype=np.float64) / BLADE_RADIUS_M    # ~1.5-2.5 mm slow drift
BN_WHITE_V2 = np.array([0.0006, 0.0009], dtype=np.float64) / BLADE_RADIUS_M # ~0.6-0.9 mm per-frame jitter (matches Poly2 MAE)
BN_A = float(np.exp(-1.0 / 60.0))
FD_ALPHA = 0.5


def _rot_xyz_quat(rx_deg: float, ry_deg: float, rz_deg: float) -> np.ndarray:
    """Intrinsic XYZ Euler (deg) -> MuJoCo quaternion [w, x, y, z]."""
    rx, ry, rz = np.deg2rad([rx_deg, ry_deg, rz_deg]) * 0.5
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array(
        [
            cx * cy * cz - sx * sy * sz,
            sx * cy * cz + cx * sy * sz,
            cx * sy * cz - sx * cy * sz,
            cx * cy * sz + sx * sy * cz,
        ],
        dtype=np.float64,
    )


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


class FdVelV2:
    """Bounce-parallax-safe smoothed finite-difference ball velocity shared by training, eval, and hardware.

    Key physical principle:
      - Rolling ball motion on a 75 mm blade stays within <= ~12 mm/frame (~0.36 m/s).
      - Monocular wrist-cam bounce parallax spikes +w by +15..+50 mm on upward lift and drops
        sharply on landing, which otherwise injects huge fake vertical-bounce velocity impulses.
      - Rejecting upward +w parallax spikes, zeroing fake landing -vw crashes, and dividing across
        missed occlusion frames keeps settled rolling identical while damping bounces cleanly.
    """

    def __init__(
        self,
        blade_radius: float = BLADE_RADIUS_M,
        dt: float = 1.0 / 30.0,
        alpha: float = FD_ALPHA,
        max_dw_up: float = 0.12,
        max_dw_dn: float = 0.22,
        max_v: float = 0.95,
    ):
        self.k = blade_radius / dt / 0.5  # maps delta(pos/R) -> vel / (0.5 m/s)
        self.alpha = float(alpha)
        self.max_dw_up = float(max_dw_up)
        self.max_dw_dn = float(max_dw_dn)
        self.max_v = float(max_v)
        self.reset()

    def reset(self) -> None:
        self.p: np.ndarray | None = None
        self.v = np.zeros(2, dtype=np.float64)
        self._missed = 0
        self._bounce_cool = 0

    def update(self, p_norm: np.ndarray, visible: bool = True) -> np.ndarray:
        """Update with normalized [u/R, w/R]."""
        if not visible:
            self._missed += 1
            if self.p is None:
                return np.zeros(4, dtype=np.float64)
            self.v = 0.70 * self.v
            return np.r_[self.p, self.v]
        p = np.asarray(p_norm, dtype=np.float64).copy()
        if self.p is not None:
            gap = self._missed + 1
            dp = p - self.p
            dw_rate = float(dp[1]) / gap
            if dw_rate > self.max_dw_up:
                # Rising vertical bounce parallax spike: tightly clamp +w jump and damp fake +vw
                p[1] = self.p[1] + self.max_dw_up * gap * 0.45
                self._bounce_cool = 3
                raw_v = np.array([np.clip(dp[0] * (self.k / gap), -self.max_v, self.max_v), 0.0], dtype=np.float64)
                self.v = 0.55 * self.v + 0.45 * raw_v
            elif dw_rate < -self.max_dw_dn:
                # Falling back onto rubber from parallax apex: accept true lower w without fake -vw crash
                self._bounce_cool = 2
                raw_v = np.array([np.clip(dp[0] * (self.k / gap), -self.max_v, self.max_v), 0.0], dtype=np.float64)
                self.v = 0.50 * self.v + 0.50 * raw_v
            else:
                raw_v = np.clip(dp * (self.k / gap), -self.max_v, self.max_v)
                if self._bounce_cool > 0:
                    raw_v[1] *= 0.35
                    self._bounce_cool -= 1
                self.v = (1.0 - self.alpha) * self.v + self.alpha * raw_v
        self.p = p.copy()
        self._missed = 0
        return np.r_[self.p, self.v]


def load_nominal_ready_q_rad(config_path: Path = CN2_CONFIG) -> np.ndarray:
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if "q_ready_v2" in cfg and "q_ready_v2_deg" in cfg["q_ready_v2"]:
        return np.deg2rad(np.asarray(cfg["q_ready_v2"]["q_ready_v2_deg"], dtype=np.float64))
    return np.deg2rad(np.array([0.0, -64.47, 16.0, 72.63, -85.89], dtype=np.float64))


class CN2DirectGraspEnv(gym.Env):
    """5 V SO-101 + YINHE CN-2 CS direct-grasp balancing environment."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 30}

    def __init__(
        self,
        obs_mode: str = "controller",
        image_hw: tuple[int, int] = (240, 320),
        max_steps: int = 300,  # 10 s @ 30 Hz
        action_scale: float = 0.04,  # rad/step at |a|=1
        domain_rand: bool = True,
        dr_scale: float = 1.0,  # curriculum scalar in [0, 1]
        min_latency: int = 0,  # pure transport dead-time ON TOP of M2 5V servo lag (~100-133 ms)
        max_latency: int = 3,  # 0..3 steps (0-100 ms transport -> 100-233 ms total camera-to-blade lag)
        act_hist: int = 4,  # covers 3-step transport + servo phase lag -> 14 + 5*4 = 34-D obs
        home_penalty: float = 0.04,
        home_deadzone_deg: float = 10.0,  # free zone for +-8 deg grasp-tilt leveling!
        ball_noise: float = 1.0,
        ball_drop_prob: float = 0.03,
        ball_start_radius: float = 0.025,
        ball_start_speed: float = 0.04,
        ready_pose_rand_deg: float = 6.0,  # simulates teleop-to-ready variation
        success_radius: float = 0.06,
        drop_prob: float = 0.60,  # fraction of DR episodes starting as a vertical drop above rubber
        drop_min_height_m: float = 0.012,  # 12 mm low drop lower bound
        drop_max_height_m: float = 0.120,  # 120 mm low-to-medium vertical drop upper bound
        bounce_dr: bool = True,  # randomize physically passive contact restitution e in [0.0, 0.78]
        parallax_noise: bool = True,  # simulate measured monocular wrist-cam height parallax & occlusion
        fixed_drop_height_m: float | None = None,  # deterministic override for evaluation
        fixed_bounce_solref: tuple[float, float] | None = None,  # deterministic (tc, dr) override
        light_model: bool | None = None,
        scene_xml: Path = SCENE_V2,
        config_json: Path = CN2_CONFIG,
        seed: int | None = None,
    ):
        assert obs_mode in ("controller", "image")
        self.obs_mode = obs_mode
        self.image_hw = image_hw
        self.max_steps = int(max_steps)
        self.action_scale = float(action_scale)
        self.domain_rand = bool(domain_rand)
        self.dr_scale = float(np.clip(dr_scale, 0.0, 1.0))
        self.min_latency = int(min_latency)
        self.max_latency = int(max_latency)
        self.act_hist = int(act_hist)
        self.home_penalty = float(home_penalty)
        self.home_deadzone_rad = float(np.deg2rad(home_deadzone_deg))
        self.ball_noise = float(ball_noise)
        self.ball_drop_prob = float(ball_drop_prob)
        self.ball_start_radius = float(ball_start_radius)
        self.ball_start_speed = float(ball_start_speed)
        self.ready_pose_rand_deg = float(ready_pose_rand_deg)
        self.success_radius = float(success_radius)
        self.drop_prob = float(np.clip(drop_prob, 0.0, 1.0))
        self.drop_min_height_m = float(max(0.002, drop_min_height_m))
        self.drop_max_height_m = float(max(0.003, drop_max_height_m))
        self.bounce_dr = bool(bounce_dr)
        self.parallax_noise = bool(parallax_noise)
        self.fixed_drop_height_m = None if fixed_drop_height_m is None else float(fixed_drop_height_m)
        self.fixed_bounce_solref = None if fixed_bounce_solref is None else (float(fixed_bounce_solref[0]), float(fixed_bounce_solref[1]))
        self.rng = np.random.default_rng(seed)

        self.nominal_home_q = load_nominal_ready_q_rad(config_json)
        self.ep_home_q = self.nominal_home_q.copy()

        use_light = (obs_mode == "controller") if light_model is None else bool(light_model)
        self.m = self._load_model(scene_xml, light=use_light)
        self.m.opt.timestep = 1.0 / 480.0
        self.n_substeps = 16  # 480 / 16 = 30 Hz control
        self.d = mujoco.MjData(self.m)

        m = self.m
        self.q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.act_ids = np.array([m.actuator(j).id for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(m.joint("gripper").qposadr[0])
        self.grip_act = int(m.actuator("gripper").id)
        self.ball_qadr = int(m.joint("ball_joint").qposadr[0])
        self.ball_vadr = int(m.joint("ball_joint").dofadr[0])
        self.ball_body = int(m.body("ball").id)
        self.ball_geom = int(m.geom("ball_geom").id)
        self.paddle_body = int(m.body("paddle").id)
        self.blade_geom = int(m.geom("paddle_blade").id)
        self.blade_site = int(m.site("blade_center").id)
        self.desk_geom = int(m.geom("desk").id)
        self.cam_id = int(m.camera("wrist").id)
        self.blade_radius = BLADE_RADIUS_M
        self.ball_radius = BALL_RADIUS_M

        jids = [m.joint(j).id for j in ARM_JOINTS]
        self.q_lo = m.jnt_range[jids, 0].copy()
        self.q_hi = m.jnt_range[jids, 1].copy()
        # Enforce software wrist_flex soft stop [-90, +85] deg matching real2sim/gripper_guard.py
        self.q_lo[3] = max(self.q_lo[3], math.radians(-90.0))
        self.q_hi[3] = min(self.q_hi[3], math.radians(85.0))

        self._nominal = {
            "paddle_pos": m.body_pos[self.paddle_body].copy(),
            "paddle_quat": m.body_quat[self.paddle_body].copy(),
            "paddle_mass": float(m.body_mass[self.paddle_body]),
            "paddle_inertia": m.body_inertia[self.paddle_body].copy(),
            "cam_pos": m.cam_pos[self.cam_id].copy(),
            "cam_quat": m.cam_quat[self.cam_id].copy(),
            "cam_fovy": float(m.cam_fovy[self.cam_id]),
            "ball_rgba": m.geom_rgba[self.ball_geom].copy(),
            "ball_mass": float(m.body_mass[self.ball_body]),
            "ball_inertia": m.body_inertia[self.ball_body].copy(),
            "ball_fric": m.geom_friction[self.ball_geom].copy(),
            "blade_fric": m.geom_friction[self.blade_geom].copy(),
            "ball_solref": m.geom_solref[self.ball_geom].copy(),
            "blade_solref": m.geom_solref[self.blade_geom].copy(),
            "ball_solimp": m.geom_solimp[self.ball_geom].copy(),
            "blade_solimp": m.geom_solimp[self.blade_geom].copy(),
            "gain": m.actuator_gainprm[self.act_ids, 0].copy(),
            "bias": m.actuator_biasprm[self.act_ids, :3].copy(),
            "frc": m.actuator_forcerange[self.act_ids].copy(),
            "damping": m.dof_damping[self.v_adr].copy(),
            "frictionloss": m.dof_frictionloss[self.v_adr].copy(),
            "headlight_diff": m.vis.headlight.diffuse.copy(),
            "headlight_amb": m.vis.headlight.ambient.copy(),
        }
        self._rubber_mat_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MATERIAL, "cn2_rubber_mat")
        self._rubber_rgba_nom = m.mat_rgba[self._rubber_mat_id].copy() if self._rubber_mat_id >= 0 else None

        self._renderer: mujoco.Renderer | None = None
        h, w = image_hw
        self.obs_dim = 14 + 5 * self.act_hist
        if obs_mode == "controller":
            self.observation_space = spaces.Box(-np.inf, np.inf, (self.obs_dim,), np.float32)
        else:
            self.observation_space = spaces.Dict({"image": spaces.Box(0, 255, (h, w, 3), np.uint8)})
        self.action_space = spaces.Box(-1.0, 1.0, (5,), np.float32)

        self._fd = FdVelV2(blade_radius=self.blade_radius)
        self._ball_obs = np.zeros(4, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._q_target = self.nominal_home_q.copy()
        self._prev_action = np.zeros(5, dtype=np.float64)
        self._delay_buf: list[np.ndarray] = []
        self._action_delay = min_latency
        self._img_aug = (1.0, 0.0, 0.0)
        self._glare_blob: tuple[float, float, float, float] | None = None
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348
        self._bn: dict = {}
        self.t = 0
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0
        self._settled_last_90 = 0
        self._last_90_ticks = 0
        self._init_drop_height_m = 0.003
        self._peak_bounce_gap_m = 0.0
        self._first_contact_seen = False

    @staticmethod
    def _load_model(scene_xml: Path, light: bool) -> mujoco.MjModel:
        if not light:
            return mujoco.MjModel.from_xml_path(str(scene_xml))
        spec = mujoco.MjSpec.from_file(str(scene_xml))
        # Drop pure visual geoms & unused meshes/materials for fast CPU stepping (>10k RL-steps/s/core)
        for g in [g for g in spec.geoms if g.contype == 0 and g.conaffinity == 0 and g.group != 3]:
            spec.delete(g)
        used_meshes = {g.meshname for g in spec.geoms if g.meshname}
        for mesh in [x for x in spec.meshes if (x.name or Path(x.file).stem) not in used_meshes]:
            spec.delete(mesh)
        for g in spec.geoms:
            g.material = ""
        for mat in list(spec.materials):
            spec.delete(mat)
        for tex in list(spec.textures):
            spec.delete(tex)
        return spec.compile()

    def set_dr_scale(self, scale: float) -> None:
        self.dr_scale = float(np.clip(scale, 0.0, 1.0))

    def blade_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return (center, normal_n, lateral_u, depth_w) in world frame.
        Site `blade_center` axes: +X = butt->tip (depth w), +Y = left (lateral u), +Z = rubber normal (n)."""
        c = self.d.site_xpos[self.blade_site].copy()
        R = self.d.site_xmat[self.blade_site].reshape(3, 3)
        w_axis = R[:, 0].copy()  # butt -> tip
        u_axis = R[:, 1].copy()  # lateral left
        n_axis = R[:, 2].copy()  # outward rubber normal
        return c, n_axis, u_axis, w_axis

    def ball_in_blade(self) -> tuple[float, float, float, float]:
        """Return (u_lateral_m, w_depth_m, h_above_rubber_m, world_speed_mps)."""
        c, n, u, w = self.blade_frame()
        rel = self.d.xpos[self.ball_body] - c
        vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3]
        return float(rel @ u), float(rel @ w), float(rel @ n), float(np.linalg.norm(vel))

    def _restore_nominal(self) -> None:
        m, n = self.m, self._nominal
        m.body_pos[self.paddle_body] = n["paddle_pos"]
        m.body_quat[self.paddle_body] = n["paddle_quat"]
        m.body_mass[self.paddle_body] = n["paddle_mass"]
        m.body_inertia[self.paddle_body] = n["paddle_inertia"]
        m.cam_pos[self.cam_id] = n["cam_pos"]
        m.cam_quat[self.cam_id] = n["cam_quat"]
        m.cam_fovy[self.cam_id] = n["cam_fovy"]
        m.geom_rgba[self.ball_geom] = n["ball_rgba"]
        m.body_mass[self.ball_body] = n["ball_mass"]
        m.body_inertia[self.ball_body] = n["ball_inertia"]
        m.geom_friction[self.ball_geom] = n["ball_fric"]
        m.geom_friction[self.blade_geom] = n["blade_fric"]
        m.geom_solref[self.ball_geom] = n["ball_solref"]
        m.geom_solref[self.blade_geom] = n["blade_solref"]
        m.geom_solimp[self.ball_geom] = n["ball_solimp"]
        m.geom_solimp[self.blade_geom] = n["blade_solimp"]
        m.actuator_gainprm[self.act_ids, 0] = n["gain"]
        m.actuator_biasprm[self.act_ids, :3] = n["bias"]
        m.actuator_forcerange[self.act_ids] = n["frc"]
        m.dof_damping[self.v_adr] = n["damping"]
        m.dof_frictionloss[self.v_adr] = n["frictionloss"]
        self._grasp_tilt_deg = 0.0
        self._torque_cap_nm = 1.348

    def _randomize(self) -> None:
        m, n, r, s = self.m, self._nominal, self.rng, self.dr_scale
        self._restore_nominal()
        if s <= 0.0:
            self._action_delay = self.min_latency
            return

        # 1. Physically Clamped 6-DoF Grasp-Pose DR (pivoted at actual jaw clamp CLAMP_PIVOT_M!)
        # Physical SO-101 jaw constraints: handle stays clamped between fixed & moving jaws:
        #   dx +-2.5 mm (jaw taper/flex), dy +-4.0 mm (seating height), dz +-15 mm (grasp depth),
        #   pitch/yaw +-6 deg (swings blade center ~+-21 mm laterally!), roll +-5 deg.
        dx = r.uniform(-0.0025, 0.0025) * s
        dy = r.uniform(-0.004, 0.004) * s
        dz = r.uniform(-0.015, 0.015) * s
        pitch_d = r.uniform(-6.0, 6.0) * s
        yaw_d = r.uniform(-6.0, 6.0) * s
        roll_d = r.uniform(-5.0, 5.0) * s
        q_delta = _rot_xyz_quat(pitch_d, yaw_d, roll_d)
        R_delta = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_delta, q_delta)
        R_delta = R_delta.reshape(3, 3)
        m.body_pos[self.paddle_body] = CLAMP_PIVOT_M + R_delta @ (n["paddle_pos"] - CLAMP_PIVOT_M) + np.array([dx, dy, dz])
        m.body_quat[self.paddle_body] = _quat_mul(q_delta, n["paddle_quat"])
        self._grasp_tilt_deg = float(math.hypot(pitch_d, roll_d))

        # Paddle mass/inertia +-5%
        pm_scale = 1.0 + r.uniform(-0.05, 0.05) * s
        m.body_mass[self.paddle_body] = n["paddle_mass"] * pm_scale
        m.body_inertia[self.paddle_body] = n["paddle_inertia"] * pm_scale

        # 2. 5 V STS3215 Actuator DR (gain, damping, friction, torque ceiling [0.876, 1.348] N*m)
        kp = n["gain"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s, 5)
        kv = -n["bias"][:, 2] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s, 5)
        m.actuator_gainprm[self.act_ids, 0] = kp
        m.actuator_biasprm[self.act_ids, 1] = -kp
        m.actuator_biasprm[self.act_ids, 2] = -kv
        m.dof_damping[self.v_adr] = n["damping"] * r.uniform(1.0 - 0.30 * s, 1.0 + 0.30 * s, 5)
        m.dof_frictionloss[self.v_adr] = n["frictionloss"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s, 5)
        # Torque ceiling interpolates down to 0.876 Nm (65% safety limit + 5V brownout margin)
        tau_lo = 1.348 - (1.348 - 0.876) * s
        tau_cap = float(r.uniform(tau_lo, 1.348))
        m.actuator_forcerange[self.act_ids, 0] = -tau_cap
        m.actuator_forcerange[self.act_ids, 1] = tau_cap
        self._torque_cap_nm = tau_cap

        # 3. Latency DR (interpolates smoothly with curriculum dr_scale)
        eff_min = int(round(self.min_latency * s))
        eff_max = max(eff_min, int(round(self.min_latency + (self.max_latency - self.min_latency) * s)))
        self._action_delay = int(r.integers(eff_min, eff_max + 1))

        # 4. Ball mass, surface friction & physically passive contact restitution DR (e in [0.00, 0.78])
        bm = 1.0 + r.uniform(-0.15, 0.15) * s
        m.body_mass[self.ball_body] = n["ball_mass"] * bm
        m.body_inertia[self.ball_body] = n["ball_inertia"] * bm
        m.geom_friction[self.ball_geom] = n["ball_fric"] * np.array([1.0 + r.uniform(-0.4, 0.4) * s, 1.0, 1.0])
        m.geom_friction[self.blade_geom] = n["blade_fric"] * np.array([1.0 + r.uniform(-0.4, 0.4) * s, 1.0, 1.0])
        if self.bounce_dr:
            if r.uniform() < 0.20:
                tc_b, dr_b = 0.006, float(r.uniform(0.65, 1.0))
            else:
                tc_b = float(r.uniform(0.009, 0.012))
                dr_lo = 0.24 - 0.09 * s  # covers real bounce right from warm-start (0.17 @ s=0.8 -> 0.15 @ s=1.0)
                dr_b = float(r.uniform(max(0.15, dr_lo), 0.36))
            solimp_b = np.array([0.95, 0.99, 0.0005, 0.5, 2.0], dtype=np.float64)
            m.geom_solref[self.ball_geom] = [tc_b, dr_b]
            m.geom_solref[self.blade_geom] = [tc_b, dr_b]
            m.geom_solimp[self.ball_geom] = solimp_b
            m.geom_solimp[self.blade_geom] = solimp_b

        # 5. Visual DR (camera mount, FOV, lighting, rubber shade, background)
        m.cam_pos[self.cam_id] = n["cam_pos"] + r.uniform(-0.004, 0.004, 3) * s
        dq = np.zeros(4, dtype=np.float64)
        axis = r.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-6)
        mujoco.mju_axisAngle2Quat(dq, axis, math.radians(float(r.uniform(0.0, 2.5) * s)))
        mujoco.mju_mulQuat(m.cam_quat[self.cam_id], n["cam_quat"], dq)
        m.cam_fovy[self.cam_id] = n["cam_fovy"] + float(r.uniform(-4.0, 4.0) * s)
        m.vis.headlight.diffuse[:] = n["headlight_diff"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.25 * s)
        m.vis.headlight.ambient[:] = n["headlight_amb"] * r.uniform(1.0 - 0.35 * s, 1.0 + 0.35 * s)
        rgba_b = n["ball_rgba"].copy()
        rgba_b[:3] = np.clip(rgba_b[:3] * r.uniform(0.88, 1.05, 3), 0.0, 1.0)
        m.geom_rgba[self.ball_geom] = rgba_b
        if self._rubber_mat_id >= 0 and self._rubber_rgba_nom is not None:
            rr = self._rubber_rgba_nom.copy()
            rr[0] = float(np.clip(rr[0] * r.uniform(0.82, 1.08), 0.65, 1.0))
            rr[1] = float(np.clip(rr[1] * r.uniform(0.70, 1.35), 0.04, 0.24))
            rr[2] = float(np.clip(rr[2] * r.uniform(0.70, 1.35), 0.04, 0.22))
            m.mat_rgba[self._rubber_mat_id] = rr
        self._img_aug = (
            float(r.uniform(1.0 - 0.18 * s, 1.0 + 0.18 * s)),
            float(r.uniform(-16.0 * s, 16.0 * s)),
            float(r.uniform(0.0, 4.5 * s)),
        )
        # Optional simulated mild specular glare patch on upper image (30% of visual episodes)
        if self.obs_mode == "image" and r.uniform() < 0.30 * s:
            self._glare_blob = (float(r.uniform(0.25, 0.75)), float(r.uniform(0.08, 0.32)), float(r.uniform(0.04, 0.10)), float(r.uniform(15.0, 38.0) * s))
        else:
            self._glare_blob = None
        if self.obs_mode == "image" and m.ntex > 0:
            self._randomize_desk_texture()

    def _randomize_desk_texture(self) -> None:
        m, r = self.m, self.rng
        tid = 0
        h, w = int(m.tex_height[tid]), int(m.tex_width[tid])
        if h <= 0 or w <= 0:
            return
        c1 = np.array(colorsys.hsv_to_rgb(r.uniform(), r.uniform(0.05, 0.65), r.uniform(0.18, 0.80)))
        c2 = np.clip(c1 + r.uniform(-0.14, 0.14, 3), 0.05, 0.90)
        yy, xx = np.mgrid[0:h, 0:w]
        n_cells = int(r.integers(2, 14))
        mix = (((yy * n_cells // h) + (xx * n_cells // w)) % 2).astype(np.float32)[..., None]
        img = c1 * (1.0 - mix) + c2 * mix
        adr = int(m.tex_adr[tid])
        m.tex_data[adr : adr + h * w * 3] = (np.clip(img, 0.0, 1.0) * 255).astype(np.uint8).reshape(-1)
        if self._renderer is not None:
            mujoco.mjr_uploadTexture(m, self._renderer._mjr_context, tid)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.domain_rand:
            self._randomize()
        else:
            self._restore_nominal()
            self._action_delay = self.min_latency

        if self.fixed_bounce_solref is not None:
            solimp_b = np.array([0.95, 0.99, 0.0005, 0.5, 2.0], dtype=np.float64)
            self.m.geom_solref[self.ball_geom] = list(self.fixed_bounce_solref)
            self.m.geom_solref[self.blade_geom] = list(self.fixed_bounce_solref)
            self.m.geom_solimp[self.ball_geom] = solimp_b
            self.m.geom_solimp[self.blade_geom] = solimp_b

        m, d, r = self.m, self.d, self.rng
        mujoco.mj_resetData(m, d)

        # Sample slight Ready-Pose variation around nominal Q_READY_V2 (matches teleop-to-ready workflow!)
        # Keep wrist_flex headroom >= 7 deg below +85 deg soft stop AND include realistic +-3 deg Prepare tilt.
        if self.domain_rand and self.ready_pose_rand_deg > 0.0 and self.dr_scale > 0.0:
            rp = math.radians(self.ready_pose_rand_deg * self.dr_scale)
            d_sl = r.uniform(-rp, rp)
            wf_hi_room = float((self.q_hi[3] - math.radians(7.0)) - self.nominal_home_q[3])
            wf_lo_room = float((self.q_lo[3] + math.radians(10.0)) - self.nominal_home_q[3])
            d_ef = r.uniform(-rp, rp)
            d_wf_raw = -(d_sl + d_ef)
            d_wf = float(np.clip(d_wf_raw, wf_lo_room, wf_hi_room))
            # Adjust d_ef so shoulder_lift + elbow_flex + wrist_flex stays near-level even when d_wf is clamped
            d_ef = -(d_sl + d_wf)
            d_wf = float(np.clip(d_wf + r.uniform(-0.055, 0.055) * self.dr_scale, wf_lo_room, wf_hi_room))
            q_ready = self.nominal_home_q + np.array([r.uniform(-rp, rp), d_sl, d_ef, d_wf, r.uniform(-0.06, 0.06) * self.dr_scale])
            self.ep_home_q = np.clip(q_ready, self.q_lo + 0.08, self.q_hi - 0.08)
        else:
            self.ep_home_q = self.nominal_home_q.copy()

        q0 = np.clip(self.ep_home_q + r.uniform(-0.025, 0.025, 5), self.q_lo, self.q_hi)
        d.qpos[self.q_adr] = q0
        d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(m, d)

        # Add static gravity-sag feed-forward bias to initial target (mirrors 2 s real-arm sag calibration!)
        tau_bias = d.qfrc_bias[self.v_adr]
        kp_cur = np.maximum(m.actuator_gainprm[self.act_ids, 0], 1.0)
        q_sag_bias = np.clip(tau_bias / kp_cur, -0.18, 0.18)
        self._q_target = np.clip(q0 + q_sag_bias, self.q_lo, self.q_hi)
        d.ctrl[self.act_ids] = self._q_target
        mujoco.mj_forward(m, d)

        # Spawn white ball: mix of gentle put-down (2-8 mm) AND low-distance vertical drops (12-120 mm)
        c, n, u, w = self.blade_frame()
        ang = r.uniform(0.0, 2.0 * math.pi)
        max_rad = max(self.ball_start_radius, 0.038 * self.dr_scale) if self.domain_rand else self.ball_start_radius
        rad = max_rad * math.sqrt(r.uniform())
        if self.fixed_drop_height_m is not None:
            h_above_m = float(self.fixed_drop_height_m)
            is_drop_ep = h_above_m >= 0.012
        elif self.domain_rand and self.drop_max_height_m > 0.005 and r.uniform() < self.drop_prob:
            h_hi = max(self.drop_min_height_m, self.drop_max_height_m * max(0.35, self.dr_scale))
            h_above_m = float(r.uniform(self.drop_min_height_m, h_hi))
            is_drop_ep = True
        else:
            h_above_m = float(r.uniform(0.002, 0.008)) if self.domain_rand else 0.003
            is_drop_ep = False
        self._init_drop_height_m = h_above_m

        ball_pos = c + n * (self.ball_radius + h_above_m) + u * (rad * math.cos(ang)) + w * (rad * math.sin(ang))
        d.qpos[self.ball_qadr : self.ball_qadr + 3] = ball_pos
        d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        v_lim = 0.05 if is_drop_ep else self.ball_start_speed
        v_xy = r.uniform(-v_lim, v_lim, 2)
        d.qvel[self.ball_vadr : self.ball_vadr + 3] = u * v_xy[0] + w * v_xy[1]
        mujoco.mj_forward(m, d)

        self.t = 0
        self._elbow_sat_steps = 0
        self._wrist_clip_steps = 0
        self._settled_last_90 = 0
        self._last_90_ticks = 0
        self._peak_bounce_gap_m = 0.0
        self._first_contact_seen = h_above_m <= 0.006
        self._prev_action = np.zeros(5, dtype=np.float64)
        self._hist = np.zeros((self.act_hist, 5), dtype=np.float64)
        self._delay_buf = [np.zeros(5, dtype=np.float64) for _ in range(self._action_delay)]
        self._fd.reset()

        if self.ball_noise > 0.0:
            k = float(r.uniform(0.5, 1.5) * self.ball_noise * max(0.3, self.dr_scale))
            self._bn = {
                "k": k,
                "bias": r.normal(0.0, 1.0, 2) * BN_BIAS_V2 * k,
                "ou": r.normal(0.0, 1.0, 2) * BN_OU_V2 * k,
                "gain": 1.0 + r.uniform(-0.08, 0.08, 2) * k,
                "par_w": float(r.uniform(1.80, 2.90)),
                "par_u": float(r.uniform(-0.18, 0.18)),
                "h_occl": float(r.uniform(0.020, 0.028)),
            }
            # Allow height-based occlusion even on t=0 (matches real wrist cam: ball >28mm above rubber is unseen until landing!)
            self._update_noisy_ball(allow_drop=False, allow_height_occl=True)
        else:
            u0, w0, _, _ = self.ball_in_blade()
            self._ball_obs = self._fd.update(np.array([u0 / self.blade_radius, w0 / self.blade_radius]), visible=True)

        # For vertical drops in training, optionally advance 0..3 pre-control free-fall ticks (matches RL_ARMED->RL_ACTIVE arrival)
        if is_drop_ep and self.domain_rand and self.fixed_drop_height_m is None:
            pre_ticks = int(r.integers(0, 4))
            for _ in range(pre_ticks):
                d.ctrl[self.act_ids] = self._q_target
                d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
                for _ in range(self.n_substeps):
                    mujoco.mj_step(m, d)
                if self.ball_noise > 0.0:
                    self._update_noisy_ball(allow_drop=True, allow_height_occl=True)
                else:
                    u_p, w_p, _, _ = self.ball_in_blade()
                    self._ball_obs = self._fd.update(np.array([u_p / self.blade_radius, w_p / self.blade_radius]), visible=True)

        return self._obs(), self._info()

    def _update_noisy_ball(self, allow_drop: bool = True, allow_height_occl: bool = True) -> None:
        if allow_drop and self.ball_drop_prob > 0.0 and self.rng.uniform() < self.ball_drop_prob * self.dr_scale:
            self._ball_obs = self._fd.update(np.zeros(2), visible=False)
            return
        u, w, h, _ = self.ball_in_blade()
        h_gap = max(0.0, h - self.ball_radius)
        b = self._bn
        if self.parallax_noise and self.drop_max_height_m > 0.005:
            if allow_height_occl and h_gap > b.get("h_occl", 0.028):
                self._ball_obs = self._fd.update(np.zeros(2), visible=False)
                return
            w = float(np.clip(w + b.get("par_w", 1.75) * h_gap, -1.20 * self.blade_radius, 1.20 * self.blade_radius))
            u = float(np.clip(u + b.get("par_u", 0.0) * h_gap, -1.20 * self.blade_radius, 1.20 * self.blade_radius))
        p = (
            np.array([u, w], dtype=np.float64) / self.blade_radius * b["gain"]
            + b["bias"]
            + b["ou"]
            + self.rng.normal(0.0, 1.0, 2) * BN_WHITE_V2 * b["k"]
        )
        self._ball_obs = self._fd.update(p, visible=True)

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._delay_buf.append(a)
        a_applied = self._delay_buf.pop(0)
        q_unclipped = self._q_target + a_applied * self.action_scale
        self._q_target = np.clip(q_unclipped, self.q_lo, self.q_hi)
        if q_unclipped[3] >= self.q_hi[3] - 1e-3 or q_unclipped[3] <= self.q_lo[3] + 1e-3:
            self._wrist_clip_steps += 1
        self.d.ctrl[self.act_ids] = self._q_target
        self.d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD

        sat_hit = False
        for _ in range(self.n_substeps):
            mujoco.mj_step(self.m, self.d)
            if abs(float(self.d.actuator_force[self.act_ids[2]])) >= 0.98 * self._torque_cap_nm:
                sat_hit = True
        if sat_hit:
            self._elbow_sat_steps += 1
        self.t += 1

        u, w, h, speed = self.ball_in_blade()
        dist = float(math.hypot(u, w))
        h_gap = max(0.0, h - self.ball_radius)
        if h_gap < 0.0025:
            self._first_contact_seen = True
        elif self._first_contact_seen and h_gap > self._peak_bounce_gap_m:
            self._peak_bounce_gap_m = h_gap

        # True relative ball velocity in blade frame (separating horizontal roll vs vertical bounce speed!)
        _, n_ax, u_ax, w_ax = self.blade_frame()
        site_v6 = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(self.m, self.d, mujoco.mjtObj.mjOBJ_SITE, self.blade_site, site_v6, 0)
        rel_vel = self.d.qvel[self.ball_vadr : self.ball_vadr + 3] - site_v6[3:6]
        v_n = float(rel_vel @ n_ax)
        v_horiz = float(math.hypot(float(rel_vel @ u_ax), float(rel_vel @ w_ax)))
        is_settled_tick = (h_gap < 0.006) and (abs(v_n) < 0.08)
        if self.t > max(0, self.max_steps - 90):
            self._last_90_ticks += 1
            if is_settled_tick:
                self._settled_last_90 += 1

        # Dense anti-juggling reward (return-scale matched to V2 so warm-start critic stays rock-steady!):
        # center ball, damp BOTH horizontal roll & vertical bounce energy, and settle quietly on rubber.
        reward = (
            (1.0 - min(dist / self.blade_radius, 1.0))
            - 0.05 * v_horiz
            - 0.16 * min(abs(v_n), 2.0)
            - 0.01 * float(np.sum((a - self._prev_action) ** 2))
        )
        if self.t >= 10:
            reward -= 0.30 * min(max(0.0, h_gap - 0.004) / 0.04, 1.5)
        if is_settled_tick and dist < 0.035:
            reward += 0.08
        if self.home_penalty > 0.0:
            dq = np.abs(self.d.qpos[self.q_adr] - self.ep_home_q)
            excess = np.maximum(0.0, dq - self.home_deadzone_rad)
            reward -= self.home_penalty * float(np.sum((excess / math.radians(20.0)) ** 2))

        if self.ball_noise > 0.0:
            self._bn["ou"] = BN_A * self._bn["ou"] + math.sqrt(1.0 - BN_A * BN_A) * self.rng.normal(0.0, 1.0, 2) * BN_OU_V2 * self._bn["k"]
            self._update_noisy_ball(allow_drop=True)
        else:
            self._ball_obs = self._fd.update(np.array([u / self.blade_radius, w / self.blade_radius]), visible=True)

        self._prev_action = a
        self._hist = np.roll(self._hist, 1, axis=0)
        self._hist[0] = a

        # Strict physical termination vs external time truncation (allow initial vertical drop height <= 0.22 m)
        h_hi_limit = 0.22 if self.t < 20 else 0.145
        fell = dist > (self.blade_radius - 0.35 * self.ball_radius) or h < -0.010 or h > h_hi_limit
        bad = bool(self.d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)
        terminated = bool(fell or bad)
        if terminated:
            reward -= 5.0
        truncated = bool(self.t >= self.max_steps)
        settled_ratio = self._settled_last_90 / max(1, self._last_90_ticks)
        success = bool(
            truncated
            and (not terminated)
            and (dist < self.success_radius)
            and (h_gap < 0.012)
            and (abs(v_n) < 0.14)
            and (settled_ratio >= 0.80)
        )

        return self._obs(), float(reward), terminated, truncated, self._info(
            dist=dist,
            h_gap_m=h_gap,
            v_normal_mps=v_n,
            settled_ratio=settled_ratio,
            init_drop_height_m=self._init_drop_height_m,
            peak_bounce_gap_m=self._peak_bounce_gap_m,
            fell=bool(fell),
            bad_qacc=bad,
            is_success=success,
            latency=self._action_delay,
            grasp_tilt_deg=self._grasp_tilt_deg,
            torque_cap_nm=self._torque_cap_nm,
            elbow_sat_ratio=self._elbow_sat_steps / max(1, self.t),
            wrist_clip_ratio=self._wrist_clip_steps / max(1, self.t),
        )

    def render_wrist_rgb(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.m, height=self.image_hw[0], width=self.image_hw[1])
        self._renderer.update_scene(self.d, camera=self.cam_id)
        img = self._renderer.render().astype(np.float32)
        if self.domain_rand and self.dr_scale > 0.0:
            c, b, sig = self._img_aug
            img = img * c + b
            if self._glare_blob is not None:
                h, w = img.shape[:2]
                gx, gy, gr, gamp = self._glare_blob
                yy, xx = np.mgrid[0:h, 0:w]
                g = np.exp(-(((xx / w - gx) ** 2 + (yy / h - gy) ** 2) / max(1e-4, 2.0 * gr * gr)))[..., None]
                img = img + g * gamp
            if sig > 0.0:
                img = img + self.rng.normal(0.0, sig, img.shape)
        return np.clip(img, 0.0, 255.0).astype(np.uint8)

    def controller_obs(self, ball_obs_override: np.ndarray | None = None) -> np.ndarray:
        """Build 34-D controller observation (same layout in sim training, visual eval, and hardware)."""
        q_off = (self.d.qpos[self.q_adr] - self.ep_home_q) / 0.2
        qd = self.d.qvel[self.v_adr] * 0.1
        if ball_obs_override is not None:
            ball = np.asarray(ball_obs_override, dtype=np.float64)
        else:
            # Always use FdVelV2 relative blade-frame velocity (identical contract across ball_noise=0, >0, vision, hardware!)
            ball = self._ball_obs
        return np.concatenate([ball, q_off, qd, self._hist.ravel()]).astype(np.float32)

    def _obs(self):
        if self.obs_mode == "controller":
            return self.controller_obs()
        return {"image": self.render_wrist_rgb()}

    def _info(self, **extra) -> dict:
        u, w, h, speed = self.ball_in_blade()
        return {"ball_u": u, "ball_w": w, "ball_h": h, "ball_speed": speed, **extra}

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
