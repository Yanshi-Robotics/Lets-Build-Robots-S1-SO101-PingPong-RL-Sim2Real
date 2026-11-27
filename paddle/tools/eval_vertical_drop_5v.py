"""P3.3: 50-sample 5V vertical drop-and-hit benchmark for SO101-R2-Align136-Solid (46.92 g, stock gripper + wrist cam).

Evaluates a transparent physics-based feedback controller (ported in spirit from the R1 reference study,
adapted to stock gripper + R2-Align136-Solid on 5V STS3215 torque-speed envelope) vs an exact matched
fixed-paddle control across 50 randomized vertical drop perturbations.

Evidence boundary: Pure CPU MuJoCo 3.17.0 simulation using simulator ball state (with 20 ms observation delay
and 0.3 mm position noise); NOT RL training, NOT camera tracking, and NOT physical hardware qualification.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

RL_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RL_ROOT / "posture"))
from sim.ik import blade_pose, solve_ik_single
from sim.model import ARM_JOINTS, PAN_AXIS_X, load_model

CAD_AUDIT = RL_ROOT / "paddle" / "deliverables" / "cad_audit.json"
OUT_JSON = RL_ROOT / "paddle" / "evidence" / "vertical_drop_hit_5v.json"


def build_r2_bounce_model(
    cap_nm: float = 1.348,
    damping_nm_s: float = 0.25,
    paddle_mode: str = "r2_47g",
) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    """Load scene with either R2-Align136-Solid (46.92 g) or YINHE CN-2 CS (118.0 g wood/rubber) and 5V envelope."""
    audit = json.loads(CAD_AUDIT.read_text(encoding="utf-8"))
    pr = audit["presets"]["R2-Align136-Solid"]

    scene_xml = RL_ROOT / "balance" / "assets" / "so101" / "scene_balance.xml"
    spec = mujoco.MjSpec.from_file(str(scene_xml))
    is_cn2 = paddle_mode.startswith("cn2_")
    for body in spec.bodies:
        if body.name == "paddle":
            th = math.radians(-90.0)
            body.quat = [math.cos(th / 2.0), 0.0, 0.0, math.sin(th / 2.0)]
            if is_cn2:
                # YINHE CN-2 CS (118.0 g measured, short CS handle seats blade center at z_c = -198 mm, CoM at -155 mm)
                body.ipos = [0.0, 0.0095, -0.155]
                body.mass = 0.1180
                body.inertia = [3.8e-4, 2.3e-4, 5.6e-4]
            else:
                com_g = np.array(pr["com_gripper_mm"]) / 1000.0
                body.ipos = [-com_g[1], com_g[0], com_g[2]]
                body.mass = float(pr["solid_mass_kg"])
                ig = np.array(pr["inertia_com_kg_m2"])
                body.inertia = [max(float(ig[1, 1]), 1e-6), max(float(ig[0, 0]), 1e-6), max(float(ig[2, 2]), 1e-6)]
            break
    for g in spec.geoms:
        if g.name == "paddle_blade":
            if is_cn2:
                g.size = [0.073, 0.003, 0.0]  # Ø146 mm children's head, 6 mm total thickness
                g.pos = [0.0, 0.010, -0.198]  # top face at +13.0 mm, z_c = -198 mm
            else:
                g.size = [0.068, 0.002, 0.0]  # Ø136 mm, 4 mm thick
                g.pos = [0.0, 0.011, -0.215]  # top face at +13.0 mm
            g.solref = [-900000.0, -110.0]
            g.solimp = [0.99, 0.999, 0.0005, 0.5, 2.0]
        elif g.name == "ball_geom":
            g.solref = [-900000.0, -110.0]
            g.solimp = [0.99, 0.999, 0.0005, 0.5, 2.0]
    m = spec.compile()
    m.opt.timestep = 0.0005  # 2 kHz physics for crisp ball-paddle bounce integration
    d = mujoco.MjData(m)

    q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS])
    v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS])
    act_ids = np.array([m.actuator(j).id for j in ARM_JOINTS])
    grip_qadr = m.joint("gripper").qposadr[0]
    grip_act = m.actuator("gripper").id

    # Configure realistic 5V servo gains + damping for vertical drop-hit
    m.dof_damping[v_adr] = damping_nm_s
    m.actuator_gainprm[act_ids, 0] = 120.0
    m.actuator_biasprm[act_ids, 1] = -120.0
    m.actuator_biasprm[act_ids, 2] = -3.5
    m.actuator_forcerange[act_ids] = np.array([-cap_nm, cap_nm])

    meta = dict(
        q_adr=q_adr,
        v_adr=v_adr,
        act_ids=act_ids,
        grip_qadr=grip_qadr,
        grip_act=grip_act,
        blade_geom=m.geom("paddle_blade").id,
        ball_body=m.body("ball").id,
        ball_geom=m.geom("ball_geom").id,
        ball_qadr=m.joint("ball_joint").qposadr[0],
        ball_vadr=m.joint("ball_joint").dofadr[0],
        floor_geom=m.geom("floor").id,
        base_body=m.body("base").id,
        shoulder_body=m.body("shoulder").id,
        q_lo=m.jnt_range[[m.joint(j).id for j in ARM_JOINTS], 0].copy(),
        q_hi=m.jnt_range[[m.joint(j).id for j in ARM_JOINTS], 1].copy(),
        cap_nm=cap_nm,
    )
    return m, d, meta


def solve_ready_pose(m: mujoco.MjModel, d_ik: mujoco.MjData, meta: dict, reach_m: float = 0.22) -> tuple[np.ndarray, np.ndarray]:
    """Solve centered 5V low-torque ready pose at r=reach_m (0.19 m for CN-2 118 g, 0.22 m for R2 47 g), z=0.29 m."""
    q_seed = np.array([-0.001, -1.52, -0.05, 1.57, 0.049])
    sol = solve_ik_single(
        m, d_ik, meta,
        np.array([PAN_AXIS_X + reach_m, 0.0, 0.29]),
        np.array([0.0, 0.0, 1.0]),
        q_seed,
        pos_tol_m=1e-9,
        tilt_tol_deg=1e-6,
        enforce_constraints=False,
    )
    assert sol.pos_err_mm < 0.05 and sol.tilt_err_deg < 0.05 and sol.min_margin_rad >= 0.10, f"Ready pose IK failed: {sol}"
    c0, _ = blade_pose(m, d_ik, meta, sol.q)
    return sol.q, c0


def run_single_trial(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    d_ik: mujoco.MjData,
    meta: dict,
    q_ready: np.ndarray,
    c_ready: np.ndarray,
    seed: int,
    active: bool = True,
    cap_nm: float = 1.348,
    no_load_rad_s: float = 3.67,
    damp_range: tuple[float, float] = (90.0, 140.0),
) -> dict:
    """Run one 5-second vertical drop-and-hit trial with independent bounce counter and 5V torque-speed curve."""
    rng = np.random.default_rng(seed)
    # Perturbations matching R1 protocol: ±6 mm XY, ±0.025 m/s lateral, 70-100 mm drop height, contact damping ±20%
    dx0, dy0 = rng.uniform(-0.006, 0.006, 2)
    vx0, vy0 = rng.uniform(-0.025, 0.025, 2)
    drop_h = float(rng.uniform(0.070, 0.100))
    damp_c = float(rng.uniform(damp_range[0], damp_range[1]))
    m.geom_solref[meta["blade_geom"], 1] = -damp_c
    m.geom_solref[meta["ball_geom"], 1] = -damp_c

    mujoco.mj_resetData(m, d)
    d.qpos[meta["q_adr"]] = q_ready
    d.qpos[meta["grip_qadr"]] = 0.0
    d.ctrl[meta["act_ids"]] = q_ready
    d.ctrl[meta["grip_act"]] = 0.0
    mujoco.mj_forward(m, d)

    # Place ball above blade center at height drop_h (clear of blade top)
    b_top_z = c_ready[2] + 0.002 + 0.020
    d.qpos[meta["ball_qadr"] : meta["ball_qadr"] + 3] = [c_ready[0] + dx0, c_ready[1] + dy0, b_top_z + drop_h]
    d.qpos[meta["ball_qadr"] + 3 : meta["ball_qadr"] + 7] = [1.0, 0.0, 0.0, 0.0]
    d.qvel[meta["ball_vadr"] : meta["ball_vadr"] + 3] = [vx0, vy0, 0.0]
    mujoco.mj_forward(m, d)

    # Observation delay buffer (20 ms = 40 physics steps at 0.5 ms) + 0.3 mm pos noise
    obs_buf: list[tuple[np.ndarray, np.ndarray]] = []
    delay_steps = 40
    ctrl_period = 20  # 100 Hz control loop (10 ms)
    q_cmd = q_ready.copy()

    # Independent valid-bounce counter (contact -> clear rise >= 20 mm & <= 180 mm -> apex -> descent)
    bounces = 0
    bounce_heights_mm: list[float] = []
    in_contact = False
    awaiting_apex = False
    contact_z = 0.0
    peak_z = 0.0
    prev_vz = -1.0
    max_tau = 0.0
    max_qd = 0.0
    tau_sq_sum = 0.0
    n_steps_run = 0
    end_reason = "timeout"

    # Active vertical pop state
    pop_active = False
    pop_t0 = -1.0
    target_h = 0.075  # 75 mm target bounce height

    max_steps = 10_000  # 5.0 s at 0.5 ms
    for step in range(max_steps):
        t_now = step * 0.0005
        bp = d.xpos[meta["ball_body"]].copy()
        bv = d.qvel[meta["ball_vadr"] : meta["ball_vadr"] + 3].copy()
        obs_buf.append((bp + rng.normal(0.0, 0.0003, 3), bv + rng.normal(0.0, 0.008, 3)))
        if len(obs_buf) > delay_steps + 1:
            obs_buf.pop(0)

        # Check ball-blade contact & valid bounce state machine
        hit_blade = False
        hit_floor = False
        for ci in range(d.ncon):
            con = d.contact[ci]
            pair = {con.geom1, con.geom2}
            if meta["ball_geom"] in pair and meta["blade_geom"] in pair:
                hit_blade = True
            if meta["ball_geom"] in pair and meta["floor_geom"] in pair:
                hit_floor = True

        bc_now = d.geom_xpos[meta["blade_geom"]].copy()
        r_lat = float(np.linalg.norm((bp - bc_now)[:2]))

        if hit_floor or bp[2] < 0.05 or r_lat > 0.12:
            end_reason = "ball_missed"
            break

        if hit_blade and not in_contact:
            in_contact = True
            if r_lat <= 0.060:  # within 60 mm valid radius on 68 mm R2 blade (8 mm edge margin)
                awaiting_apex = True
                contact_z = bp[2]
                peak_z = bp[2]
            else:
                awaiting_apex = False
        elif not hit_blade and in_contact:
            in_contact = False

        if awaiting_apex:
            if bp[2] > peak_z:
                peak_z = bp[2]
            if prev_vz > 0.0 and bv[2] <= 0.0:
                rise = peak_z - contact_z
                if 0.020 <= rise <= 0.180:
                    bounces += 1
                    bounce_heights_mm.append(round(rise * 1000.0, 1))
                    if bounces >= 5:
                        end_reason = "five_valid_bounces"
                        break
                awaiting_apex = False
        prev_vz = bv[2]

        # 100 Hz controller update (position + tilt tracking + gentle upward energy tap)
        if active and step % ctrl_period == 0:
            bp_obs, bv_obs = obs_buf[0]
            # Predict landing ~20 ms ahead + time to reach blade plane
            z_rel = max(bp_obs[2] - (c_ready[2] + 0.022), 0.0)
            vz_obs = bv_obs[2]
            # Estimate time to impact if descending
            if vz_obs < -0.05 and z_rel < 0.18:
                disc = vz_obs * vz_obs + 2.0 * 9.81 * z_rel
                t_imp = (-vz_obs + math.sqrt(max(disc, 0.0))) / 9.81 if vz_obs > 0 else (-vz_obs - math.sqrt(max(vz_obs * vz_obs + 2 * 9.81 * z_rel, 0.0))) / (-9.81)
                # Solve 0.5*g*t^2 - vz_obs*t - z_rel = 0 (since vz_obs < 0, speed down is -vz_obs > 0)
                vd = -vz_obs
                t_imp = (-vd + math.sqrt(vd * vd + 2.0 * 9.81 * z_rel)) / 9.81
                t_pred = min(t_imp + 0.020, 0.16)
            else:
                t_imp = 0.5
                t_pred = 0.06

            # Predict XY landing relative to c_ready and gently tilt normal to steer ball back toward center!
            px_pred = (bp_obs[0] + bv_obs[0] * t_pred) - c_ready[0]
            py_pred = (bp_obs[1] + bv_obs[1] * t_pred) - c_ready[1]
            # Move paddle slightly under predicted landing (clamped to ±22 mm)
            tx = float(np.clip(px_pred * 0.75, -0.022, 0.022))
            ty = float(np.clip(py_pred * 0.75, -0.022, 0.022))
            # Small normal tilt toward center based on lateral offset + velocity (max ±4.5 deg)
            nx = float(np.clip(-1.2 * px_pred - 0.35 * bv_obs[0], -0.075, 0.075))
            ny = float(np.clip(-1.2 * py_pred - 0.35 * bv_obs[1], -0.075, 0.075))
            n_des = np.array([nx, ny, 1.0])
            n_des /= np.linalg.norm(n_des)

            # Trigger gentle upward pop right before impact (t_imp <= 0.055 s, smooth 10 mm pulse!)
            if not pop_active and vz_obs < -0.15 and 0.005 <= t_imp <= 0.055:
                pop_active = True
                pop_t0 = t_now
            tz = 0.0
            if pop_active:
                dt_p = t_now - pop_t0
                if dt_p <= 0.075:
                    # Smooth 11 mm upward strike (peak vz ≈ 0.22 m/s, easily restores 75 mm bounce at e ≈ 0.80!)
                    tz = 0.011 * 0.5 * (1.0 - math.cos(math.pi * dt_p / 0.075))
                elif dt_p <= 0.195:
                    # Smooth retract back to ready height
                    tz = 0.011 * 0.5 * (1.0 + math.cos(math.pi * (dt_p - 0.075) / 0.120))
                else:
                    pop_active = False
                    tz = 0.0

            tgt_pos = c_ready + np.array([tx, ty, tz])
            sol = solve_ik_single(m, d_ik, meta, tgt_pos, n_des, q_cmd, max_iter=15, pos_tol_m=5e-4, tilt_tol_deg=0.15, enforce_constraints=False)
            if sol.pos_err_mm < 2.0:
                dq = np.clip(sol.q - q_cmd, -2.5 * 0.01, 2.5 * 0.01)
                q_cmd = q_cmd + dq

        # Apply 5V linear torque-speed envelope on every step: tau_lim = cap_nm * max(0, 1 - |qd|/no_load)
        qd_now = np.abs(d.qvel[meta["v_adr"]])
        dyn_cap = cap_nm * np.maximum(0.05, 1.0 - qd_now / no_load_rad_s)
        for idx_j, aid in enumerate(meta["act_ids"]):
            m.actuator_forcerange[aid] = [-dyn_cap[idx_j], dyn_cap[idx_j]]

        d.ctrl[meta["act_ids"]] = q_cmd if active else q_ready
        d.ctrl[meta["grip_act"]] = 0.0
        mujoco.mj_step(m, d)

        f_now = np.abs(d.actuator_force[meta["act_ids"]])
        max_tau = max(max_tau, float(np.max(f_now)))
        max_qd = max(max_qd, float(np.max(qd_now)))
        tau_sq_sum += float(np.max(f_now) ** 2)
        n_steps_run += 1

    return dict(
        seed=seed,
        active=active,
        bounces=bounces,
        ge3=bounces >= 3,
        ge5=bounces >= 5,
        heights_mm=bounce_heights_mm,
        end_reason=end_reason,
        max_tau_nm=round(max_tau, 3),
        rms_maxj_nm=round(math.sqrt(tau_sq_sum / max(n_steps_run, 1)), 3),
        max_qd_rad_s=round(max_qd, 3),
        duration_s=round(n_steps_run * 0.0005, 3),
    )


def main() -> None:
    t0 = time.time()
    seeds = list(range(6000, 6050))  # 50 independent randomized vertical drop trials
    summary = {
        "note": "50-sample pure-CPU MuJoCo 3.17.0 vertical drop-and-hit benchmark for SO101-R2-Align136-Solid (46.92 g) keeping stock gripper + wrist camera on 5V STS3215 torque-speed envelope (no 12V upgrade). Simulator ball state with 20 ms delay & 0.3 mm noise; NOT RL training or physical qualification.",
        "paddle_preset": "R2-Align136-Solid",
        "seeds": [seeds[0], seeds[-1]],
        "n_samples": len(seeds),
        "conditions": {},
    }

    for cname, cap_nm, active, pmode, reach_m, drange in [
        ("cn2_wood_5v_stall_1348_active", 1.348, True, "cn2_wood", 0.19, (95.0, 145.0)),
        ("cn2_wood_5v_peak65_0876_active", 0.876, True, "cn2_wood", 0.19, (95.0, 145.0)),
        ("cn2_rubber_5v_peak65_0876_active", 0.876, True, "cn2_rubber", 0.19, (250.0, 320.0)),
        ("cn2_wood_5v_fixed_paddle_control", 1.348, False, "cn2_wood", 0.19, (95.0, 145.0)),
        ("r2_5v_stall_1348_active", 1.348, True, "r2_47g", 0.22, (90.0, 140.0)),
        ("r2_5v_peak65_0876_active", 0.876, True, "r2_47g", 0.22, (90.0, 140.0)),
        ("r2_5v_fixed_paddle_control", 1.348, False, "r2_47g", 0.22, (90.0, 140.0)),
    ]:
        m, d, meta = build_r2_bounce_model(cap_nm=cap_nm, damping_nm_s=0.25, paddle_mode=pmode)
        d_ik = mujoco.MjData(m)
        q_ready, c_ready = solve_ready_pose(m, d_ik, meta, reach_m=reach_m)
        trials = [
            run_single_trial(m, d, d_ik, meta, q_ready, c_ready, s, active=active, cap_nm=cap_nm, damp_range=drange)
            for s in seeds
        ]
        n3 = sum(t["ge3"] for t in trials)
        n5 = sum(t["ge5"] for t in trials)
        summary["conditions"][cname] = {
            "cap_nm": cap_nm,
            "active_control": active,
            "ge3_count": n3,
            "ge3_rate": round(n3 / len(trials), 4),
            "ge5_count": n5,
            "ge5_rate": round(n5 / len(trials), 4),
            "mean_bounces": round(float(np.mean([t["bounces"] for t in trials])), 2),
            "mean_max_tau_nm": round(float(np.mean([t["max_tau_nm"] for t in trials])), 3),
            "max_tau_overall_nm": round(float(np.max([t["max_tau_nm"] for t in trials])), 3),
            "mean_max_qd_rad_s": round(float(np.mean([t["max_qd_rad_s"] for t in trials])), 3),
            "max_qd_overall_rad_s": round(float(np.max([t["max_qd_rad_s"] for t in trials])), 3),
            "trials": trials,
        }
        print(
            f"[DROP50] {cname:28s}: >=3={n3:2d}/50 ({n3*2:3d}%) | >=5={n5:2d}/50 ({n5*2:3d}%) | "
            f"mean_tau={summary['conditions'][cname]['mean_max_tau_nm']:.3f} N·m | "
            f"mean_qd={summary['conditions'][cname]['mean_max_qd_rad_s']:.2f} rad/s",
            flush=True,
        )

    summary["elapsed_s"] = round(time.time() - t0, 2)
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {OUT_JSON} in {summary['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
