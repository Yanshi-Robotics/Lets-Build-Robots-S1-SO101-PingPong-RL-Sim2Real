"""Pre-training invariant audit suite for rl_v2 (guards against silent DR collapse, NaN, and physics bugs)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO / "real2sim"))

from rl_v2.env_cn2 import CN2DirectGraspEnv, FdVelV2
from vision_white_ball import detect_white_ball_on_blade


def test_obs_shape_finiteness_and_fdvel_sign():
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=True, dr_scale=1.0, act_hist=4, seed=42)
    obs, _ = env.reset(seed=42)
    assert obs.shape == (34,)
    assert np.all(np.isfinite(obs))
    fd = FdVelV2()
    v0 = fd.update(np.array([0.0, 0.0]))
    v1 = fd.update(np.array([0.1, -0.2]))
    assert v1[2] > 0.0 and v1[3] < 0.0
    v_hold = fd.update(np.zeros(2), visible=False)
    assert np.allclose(v_hold[:2], [0.1, -0.2]) and abs(v_hold[2]) < abs(v1[2])
    # Multi-frame bounce occlusion gap must divide delta_p by (missed + 1) and clip spikes
    fd.update(np.zeros(2), visible=False)
    fd.update(np.zeros(2), visible=False)
    v_reacq = fd.update(np.array([0.4, -0.2]))
    assert abs(v_reacq[2]) < 1.6 and abs(v_reacq[3]) < 1.6
    env.close()


def test_domain_randomization_non_collapse():
    """Verify 12 resets under dr_scale=1.0 vary grasp pos/quat, blade center, torque cap, and latency."""
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=True, dr_scale=1.0, seed=123)
    p_pos, p_quat, bc_loc, caps, lats, homes = [], [], [], [], [], []
    g_id = env.m.body("gripper").id
    for k in range(12):
        env.reset(seed=100 + k)
        p_pos.append(env.m.body_pos[env.paddle_body].copy())
        p_quat.append(env.m.body_quat[env.paddle_body].copy())
        g_pos = env.d.xpos[g_id]
        g_R = env.d.xmat[g_id].reshape(3, 3)
        bc_loc.append((env.d.site_xpos[env.blade_site] - g_pos) @ g_R)
        caps.append(env._torque_cap_nm)
        lats.append(env._action_delay)
        homes.append(env.ep_home_q.copy())
    env.close()
    assert np.std(p_pos, axis=0).min() > 0.001, "Grasp position DR collapsed!"
    assert np.std(bc_loc, axis=0)[[0, 2]].min() > 0.005, "Blade-center DR spread collapsed!"
    assert np.std(p_quat, axis=0).max() > 0.01, "Grasp orientation DR collapsed!"
    assert max(caps) - min(caps) > 0.10, "5 V torque-cap DR collapsed!"
    assert len(set(lats)) >= 2, "Latency DR collapsed!"
    assert np.std(homes, axis=0).max() > 0.02, "Ready-pose DR collapsed!"


def test_clamped_handle_never_leaves_jaws():
    """Verify 50 randomized DR=1.0 grasps keep the wooden handle physically seated inside SO-101 jaws."""
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=True, dr_scale=1.0, seed=777)
    g_id = env.m.body("gripper").id
    for k in range(50):
        env.reset(seed=5000 + k)
        g_pos = env.d.xpos[g_id]
        g_R = env.d.xmat[g_id].reshape(3, 3)
        p_pos = env.d.xpos[env.paddle_body]
        p_R = env.d.xmat[env.paddle_body].reshape(3, 3)
        # Handle midpoint (30 mm from handle butt along +X_paddle) in gripper frame
        h_mid_g = ((p_pos + p_R @ np.array([0.030, 0.0, 0.0])) - g_pos) @ g_R * 1000.0
        assert abs(h_mid_g[0] - 5.5) <= 6.5, f"Handle drifted laterally out of jaws: x={h_mid_g[0]:.1f} mm"
        assert -103.0 <= h_mid_g[2] <= -52.0, f"Handle slid out of jaw depth span: z={h_mid_g[2]:.1f} mm"
    env.close()


def test_deadzone_home_penalty_and_wrist_soft_stop():
    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=False,
        dr_scale=0.0,
        home_penalty=0.5,
        home_deadzone_deg=10.0,
        seed=7,
    )
    env.reset(seed=7)
    # Push wrist_flex aggressively upward for 60 steps: target must never exceed +85 deg
    for _ in range(60):
        _, _, te, tr, _ = env.step(np.array([0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32))
        assert env._q_target[3] <= math.radians(85.0) + 1e-6
        if te or tr:
            break
    env.close()


def test_10000_step_random_stress_zero_badqacc():
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=True, dr_scale=1.0, seed=999)
    rng = np.random.default_rng(999)
    obs, _ = env.reset(seed=999)
    steps = 0
    while steps < 10_000:
        a = rng.uniform(-1.0, 1.0, size=5).astype(np.float32)
        obs, rew, te, tr, info = env.step(a)
        assert np.all(np.isfinite(obs)) and math.isfinite(rew)
        assert not info["bad_qacc"], f"MuJoCo BADQACC at step {steps}!"
        if te or tr:
            # Verify independent scorer boundary
            if te:
                assert not info["is_success"]
            obs, _ = env.reset()
        steps += 1
    env.close()


def test_visual_obs_and_detector_pipeline():
    env = CN2DirectGraspEnv(obs_mode="image", image_hw=(240, 320), domain_rand=False, dr_scale=0.0, light_model=False, seed=5)
    obs, _ = env.reset(seed=5)
    rgb = obs["image"]
    assert rgb.shape == (240, 320, 3) and rgb.dtype == np.uint8
    det = detect_white_ball_on_blade(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    assert det.blade_found and det.ball_found, f"Detector failed on nominal V2 wrist render: {det}"
    env.close()


def test_ball_noise_zero_uses_fdvel_parity():
    """Verify ball_noise=0.0 uses identical FdVelV2 relative velocity (never raw world-frame velocity)."""
    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=False, dr_scale=0.0, ball_noise=0.0, seed=11)
    obs0, _ = env.reset(seed=11)
    assert np.allclose(obs0[:4], env._ball_obs), "Reset obs[:4] diverged from _ball_obs!"
    for _ in range(5):
        obs, _, te, tr, _ = env.step(np.array([0.0, 0.3, -0.3, 0.2, 0.0], dtype=np.float32))
        assert np.allclose(obs[:4], env._ball_obs), "Step obs[:4] diverged from FdVelV2 _ball_obs!"
        if te or tr:
            break
    env.close()


def test_bounce_contact_passivity_and_parallax_invariants():
    """Verify randomized bounce solref NEVER injects numerical energy and parallax shifts w monotonically."""
    import mujoco

    env = CN2DirectGraspEnv(
        obs_mode="controller",
        domain_rand=True,
        dr_scale=1.0,
        drop_prob=1.0,
        bounce_dr=True,
        fixed_drop_height_m=0.080,
        seed=321,
    )
    bounces_mm = []
    for k in range(16):
        env.reset(seed=321 + k)
        # Drop straight onto blade center and hold arm steady to test strict contact passivity
        c, n, _, _ = env.blade_frame()
        env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.080)
        env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
        mujoco.mj_forward(env.m, env.d)
        peak_gap_mm = 0.0
        touched = False
        for _ in range(36):
            env.d.ctrl[env.act_ids] = env._q_target
            for _ in range(env.n_substeps):
                mujoco.mj_step(env.m, env.d)
                _, _, h, _ = env.ball_in_blade()
                gap_mm = (h - env.ball_radius) * 1000.0
                if gap_mm < 2.0:
                    touched = True
                elif touched and gap_mm > peak_gap_mm:
                    peak_gap_mm = gap_mm
        assert touched, f"Ball never contacted blade at seed {321 + k}"
        assert 0.0 <= peak_gap_mm < 74.0, f"Energy injection detected! 80mm drop bounced {peak_gap_mm:.1f}mm"
        bounces_mm.append(peak_gap_mm)
    assert max(bounces_mm) > 25.0, f"Bounce DR collapsed to dead clay (max={max(bounces_mm):.1f}mm)"

    # Verify monocular parallax shifts w positively with h_gap and occludes above h_occl
    env.reset(seed=500)
    c, n, _, _ = env.blade_frame()
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.000)
    mujoco.mj_forward(env.m, env.d)
    env._fd.reset()
    env._update_noisy_ball(allow_drop=False)
    w_low = float(env._ball_obs[1])

    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.018)
    mujoco.mj_forward(env.m, env.d)
    env._fd.reset()
    env._update_noisy_ball(allow_drop=False)
    w_high = float(env._ball_obs[1])
    assert w_high > w_low + 0.25, f"Expected strong positive w parallax (+1.7*h), got {w_low:.3f} -> {w_high:.3f}"
    env.close()


def test_anti_juggling_reward_prefers_settled_over_airborne():
    """Verify settling quietly on rubber strictly beats bouncing in mid-air."""
    import mujoco

    env = CN2DirectGraspEnv(obs_mode="controller", domain_rand=False, dr_scale=0.0, ball_noise=0.0, seed=77)
    env.reset(seed=77)
    env.t = 15
    c, n, _, _ = env.blade_frame()

    # Case 1: Settled quietly at blade center
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.001)
    env.d.qvel[env.ball_vadr : env.ball_vadr + 6] = 0.0
    mujoco.mj_forward(env.m, env.d)
    _, rew_settled, _, _, _ = env.step(np.zeros(5, dtype=np.float32))

    # Case 2: Bouncing 35 mm above center with 0.6 m/s upward velocity
    env.reset(seed=77)
    env.t = 15
    c, n, _, _ = env.blade_frame()
    env.d.qpos[env.ball_qadr : env.ball_qadr + 3] = c + n * (env.ball_radius + 0.035)
    env.d.qvel[env.ball_vadr : env.ball_vadr + 3] = n * 0.6
    mujoco.mj_forward(env.m, env.d)
    _, rew_air, _, _, _ = env.step(np.zeros(5, dtype=np.float32))

    assert rew_settled > rew_air + 0.4, f"Anti-juggling reward too weak: settled={rew_settled:.3f} vs air={rew_air:.3f}"
    env.close()
