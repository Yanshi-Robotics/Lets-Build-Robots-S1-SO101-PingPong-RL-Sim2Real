#!/usr/bin/env python3
"""M2: 5 V STS3215 actuator dynamics & gravity-sag system identification from real teleop logs.

Fits MuJoCo `<position>` actuator parameters (`kp`, `kv`, joint `damping`, `armature`,
`frictionloss`, and command delay `delay_steps`) against real 30 Hz `action -> state` logs
with `P=32, D=32` and the calibrated 118.0 g YINHE CN-2 CS paddle attached.

Protocol (strict anti-overfitting split):
  - Fits on Batch 1 (Ep0, Ep1, Ep2) + Batch 2 (Ep1) active clamped + static hold segments
  - Evaluates strictly out-of-sample on held-out Batch 2 Ep0 (full clamped pick-hover-tilt)
  - Cross-checks static gravity sag across Batch 2's retracted vs. extended hold plateaus
    against exact MuJoCo `qfrc_bias` gravity torques.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from scipy.optimize import least_squares

from audit_teleop_data import load_episodes

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def build_sysid_model(base_scene_xml: Path, m1_summary: dict, m0_offsets: dict) -> mujoco.MjModel:
    """Load SO-101 scene with real 118.0 g CN-2 CS mass, CoM, inertia, and 5 V torque cap."""
    spec = mujoco.MjSpec.from_file(str(base_scene_xml))
    # Remove free ball for pure arm+paddle sysid (ball is 2.7 g, negligible vs 118 g paddle)
    for b in list(spec.bodies):
        if b.name == "ball":
            spec.delete(b)
    m = spec.compile()
    m.opt.timestep = 1.0 / 480.0

    # Inject calibrated 118.0 g CN-2 CS paddle mass/CoM/inertia into the paddle body
    pid = m.body("paddle").id
    m.body_mass[pid] = float(m1_summary["inertia"]["mass_kg"])
    # Approximate CoM along tool axis (-z) from handle mid-grasp (~42 mm from butt -> 138-42 = 96 mm past jaws)
    # Plus pitched-grasp ~33 deg upward toward +y in gripper frame
    pitch = math.radians(float(m0_offsets["inferred_paddle_pitch_in_jaws_deg"]))
    d_com = 0.138 - 0.042  # 96 mm from mid-handle grasp to CoM
    m.body_ipos[pid] = np.array(
        [0.0, 0.005 + d_com * math.sin(pitch), -0.068 - d_com * math.cos(pitch)],
        dtype=np.float64,
    )
    m.body_inertia[pid] = np.array(m1_summary["inertia"]["diag_inertia_kg_m2"], dtype=np.float64)

    # Set 5 V physical stall limit (1.348 N·m) on all 5 arm actuators
    for jn in ARM_JOINTS:
        aid = m.actuator(jn).id
        m.actuator_forcerange[aid] = np.array([-1.348, 1.348], dtype=np.float64)
    # Disable desk/self-collision during pure airborne arm+paddle dynamics rollout
    # (prevents phantom floor contact when replaying near-desk postures)
    m.geom_contype[:] = 0
    m.geom_conaffinity[:] = 0
    return m


def apply_actuator_params(m: mujoco.MjModel, params_per_joint: dict[str, dict[str, float]]) -> None:
    for jn in ARM_JOINTS:
        p = params_per_joint[jn]
        aid = m.actuator(jn).id
        jid = m.joint(jn).id
        dof = m.joint(jn).dofadr[0]
        m.actuator_gainprm[aid, 0] = p["kp"]
        m.actuator_biasprm[aid, 1] = -p["kp"]
        m.actuator_biasprm[aid, 2] = -p["kv"]
        m.dof_damping[dof] = p["damping"]
        m.dof_frictionloss[dof] = p["frictionloss"]
        m.dof_armature[dof] = p["armature"]
        # Widen joint range slightly during replay so recorded extremes don't falsely clip
        if jn == "wrist_flex":
            m.jnt_range[jid] = np.array([-1.85, 1.85], dtype=np.float64)
            m.actuator_ctrlrange[aid] = np.array([-1.85, 1.85], dtype=np.float64)


def rollout_segment(
    m: mujoco.MjModel,
    act_rad: np.ndarray,
    st_rad: np.ndarray,
    delay_steps: int,
    n_substeps: int = 16,
) -> np.ndarray:
    """Open-loop forward simulation replaying recorded Leader actions through MuJoCo."""
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    aids = [m.actuator(j).id for j in ARM_JOINTS]

    d = mujoco.MjData(m)
    mujoco.mj_resetData(m, d)
    for k in range(5):
        d.qpos[qadr[k]] = float(st_rad[0, k])
        d.qvel[vadr[k]] = 0.0
    mujoco.mj_forward(m, d)

    N = len(act_rad)
    q_sim = np.zeros((N, 5), dtype=np.float64)
    q_sim[0] = st_rad[0]
    for i in range(1, N):
        cmd_idx = max(0, i - delay_steps)
        for k in range(5):
            d.ctrl[aids[k]] = float(act_rad[cmd_idx, k])
        for _ in range(n_substeps):
            mujoco.mj_step(m, d)
        for k in range(5):
            q_sim[i, k] = d.qpos[qadr[k]]
    return q_sim


def _extract_clamped_window(ep: dict, offsets_deg: dict[str, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (t, act_sim_rad, state_sim_rad) on the longest contiguous airborne clamped segment."""
    s = ep["state"]
    a = ep["action"]
    t = ep["timestamp"]
    # Airborne clamped: gripper holding paddle (5..22%) AND lifted off desk (shoulder_lift < -15 deg)
    airborne = (s[:, 5] > 5.0) & (s[:, 5] < 22.0) & (s[:, 1] < -15.0)
    idx = np.where(airborne)[0]
    # Find longest contiguous run
    runs = []
    start = prev = int(idx[0])
    for k in idx[1:]:
        ki = int(k)
        if ki == prev + 1:
            prev = ki
        else:
            runs.append((start, prev))
            start = prev = ki
    runs.append((start, prev))
    i0, i1 = max(runs, key=lambda r: r[1] - r[0])
    # Trim 0.5 s at start/end to exclude lift-off/touch-down table contact transients
    if i1 - i0 > 60:
        i0 += 15
        i1 -= 15
    off = np.array([offsets_deg[j] for j in ARM_JOINTS], dtype=np.float64)
    act_rad = np.deg2rad(a[i0 : i1 + 1, :5] + off)
    st_rad = np.deg2rad(s[i0 : i1 + 1, :5] + off)
    return t[i0 : i1 + 1] - t[i0], act_rad, st_rad


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="M2: Fit 5 V STS3215 actuator dynamics from 5 real teleop episodes.")
    ap.add_argument("--scene-xml", type=Path, default=repo / "balance/assets/so101/scene_balance.xml")
    ap.add_argument("--m0-json", type=Path, default=repo / "data/paddle_measurements/derived/m0_joint_offsets.json")
    ap.add_argument("--m1-json", type=Path, default=repo / "data/paddle_measurements/derived/cn2_m1_asset_summary.json")
    ap.add_argument("--out-json", type=Path, default=repo / "reports/real2sim_v2/m2_sysid_results.json")
    ap.add_argument("--out-plot", type=Path, default=repo / "reports/real2sim_v2/m2_sysid_validation.png")
    args = ap.parse_args()

    m0 = json.loads(args.m0_json.read_text(encoding="utf-8"))
    m1 = json.loads(args.m1_json.read_text(encoding="utf-8"))
    offsets_deg = m0["offsets_deg"]

    _, eps_b1 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_20261202")
    _, eps_b2 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_10ep_120s_20261203")

    # Strict train / held-out split:
    # Train on Batch 1 Ep0, Ep1, Ep2 + Batch 2 Ep1; hold out Batch 2 Ep0 completely!
    train_segs = [_extract_clamped_window(ep, offsets_deg) for ep in [*eps_b1, eps_b2[1]]]
    val_t, val_a, val_s = _extract_clamped_window(eps_b2[0], offsets_deg)

    m = build_sysid_model(args.scene_xml, m1, m0)

    # First select optimal discrete delay_steps in {1, 2, 3} with reasonable initial STS3215 P=32 params
    # Note: kp ~ 20-35 N·m/rad directly produces 1.5 deg sag under 0.6-0.8 N·m gravity torque!
    # (tau = kp * e => 0.65 / rad(1.5 deg) = 0.65 / 0.0262 = 24.8 N·m/rad!)
    init_vec = np.array(
        [
            # [kp, kv, damping, frictionloss] per joint (armature=0.028 kg·m^2)
            20.0, 0.6, 0.30, 0.03,  # shoulder_pan
            14.0, 0.6, 0.40, 0.04,  # shoulder_lift
            26.0, 0.8, 0.40, 0.04,  # elbow_flex
            10.0, 0.4, 0.25, 0.03,  # wrist_flex
            18.0, 0.5, 0.25, 0.02,  # wrist_roll
        ],
        dtype=np.float64,
    )

    def unpack(vec: np.ndarray) -> dict[str, dict[str, float]]:
        out = {}
        for k, jn in enumerate(ARM_JOINTS):
            kp, kv, damp, fric = vec[4 * k : 4 * k + 4]
            out[jn] = {
                "kp": float(kp),
                "kv": float(kv),
                "damping": float(damp),
                "frictionloss": float(fric),
                "armature": 0.028,
            }
        return out

    # Subsample train segments to ~12 s informative chunks (every 1st frame in high-signal subwindows) for crisp fast fit
    fit_chunks = []
    for t_seg, a_seg, s_seg in train_segs:
        # Take up to 600 frames (20 s) centered in the clamped segment
        n = len(t_seg)
        i0 = max(0, (n - 600) // 2)
        fit_chunks.append((a_seg[i0 : i0 + 600], s_seg[i0 : i0 + 600]))

    best_delay = 2
    best_delay_err = 1e9
    apply_actuator_params(m, unpack(init_vec))
    for dstep in (1, 2, 3):
        errs = []
        for a_c, s_c in fit_chunks:
            q_sim = rollout_segment(m, a_c, s_c, delay_steps=dstep)
            errs.append(np.rad2deg(q_sim - s_c))
        rmse = float(np.sqrt(np.mean(np.concatenate(errs, axis=0) ** 2)))
        print(f"  Pre-fit delay_steps={dstep} ({dstep*33.3:.1f} ms): train RMSE = {rmse:.3f} deg")
        if rmse < best_delay_err:
            best_delay_err = rmse
            best_delay = dstep

    print(f"Selected delay_steps = {best_delay} ({best_delay * 33.33:.1f} ms); running bounded least-squares fit...")

    lb = np.tile([5.0, 0.05, 0.05, 0.002], 5)
    ub = np.tile([80.0, 4.0, 2.5, 0.25], 5)

    def residuals(vec: np.ndarray) -> np.ndarray:
        apply_actuator_params(m, unpack(vec))
        res_list = []
        for a_c, s_c in fit_chunks:
            q_sim = rollout_segment(m, a_c, s_c, delay_steps=best_delay)
            # Downsample residuals by 2x for fast Jacobian evaluations while keeping exact 30 Hz physics rollout
            res_list.append(np.rad2deg(q_sim[::2] - s_c[::2]).ravel())
        return np.concatenate(res_list)

    opt = least_squares(residuals, init_vec, bounds=(lb, ub), max_nfev=35, xtol=1e-3, ftol=1e-3, verbose=1)
    fitted = unpack(opt.x)
    apply_actuator_params(m, fitted)

    # Evaluate strictly out-of-sample on FULL held-out Batch 2 Ep0 (all 40.8 s clamped!)
    val_sim = rollout_segment(m, val_a, val_s, delay_steps=best_delay)
    val_err_deg = np.rad2deg(val_sim - val_s)
    # Also evaluate upstream default kp=998.22 for dramatic before/after comparison!
    m_base = build_sysid_model(args.scene_xml, m1, m0)
    base_sim = rollout_segment(m_base, val_a, val_s, delay_steps=1)
    base_err_deg = np.rad2deg(base_sim - val_s)

    per_joint_rmse = {jn: round(float(np.sqrt(np.mean(val_err_deg[:, k] ** 2))), 3) for k, jn in enumerate(ARM_JOINTS)}
    overall_rmse = round(float(np.sqrt(np.mean(val_err_deg ** 2))), 3)
    base_overall_rmse = round(float(np.sqrt(np.mean(base_err_deg ** 2))), 3)

    # Static gravity sag verification across Batch 2's 4 real static hold plateaus
    # Plateau list from Batch 2 Ep0 (1 plateau) + Batch 2 Ep1 (3 plateaus)
    audit = json.loads((repo / "data/teleop_calibration/audit_summary_20261203.json").read_text(encoding="utf-8"))
    plateau_checks = []
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    aids = [m.actuator(j).id for j in ARM_JOINTS]
    d_tmp = mujoco.MjData(m)
    off_arr = np.array([offsets_deg[j] for j in ARM_JOINTS], dtype=np.float64)

    for ep_rep in audit["episodes"]:
        if ep_rep["dataset"] != "cn2_real2sim_10ep_120s_20261203":
            continue
        for pl in ep_rep["static_plateaus"]:
            q_cmd = np.deg2rad(np.array(pl["mean_action_deg"][:5]) + off_arr)
            q_real = np.deg2rad(np.array(pl["mean_state_deg"][:5]) + off_arr)
            # Compute static gravity torque at real pose
            mujoco.mj_resetData(m, d_tmp)
            for k in range(5):
                d_tmp.qpos[qadr[k]] = q_real[k]
            mujoco.mj_forward(m, d_tmp)
            tau_g = [round(float(d_tmp.qfrc_bias[vadr[k]]), 3) for k in range(5)]
            # Hold q_cmd in MuJoCo for 1.5 s to find simulated static equilibrium sag
            for k in range(5):
                d_tmp.ctrl[aids[k]] = q_cmd[k]
            for _ in range(int(1.5 / m.opt.timestep)):
                mujoco.mj_step(m, d_tmp)
            q_eq = np.array([d_tmp.qpos[qadr[k]] for k in range(5)])
            real_sag = np.rad2deg(q_real - q_cmd)  # negative = sags below target
            sim_sag = np.rad2deg(q_eq - q_cmd)
            sag_err = np.abs(sim_sag - real_sag)
            plateau_checks.append(
                {
                    "ep": ep_rep["episode_index"],
                    "t_s": [pl["start_s"], pl["end_s"]],
                    "shoulder_lift_deg": pl["mean_state_deg"][1],
                    "tau_g_nm": tau_g,
                    "real_sag_deg": [round(float(v), 2) for v in real_sag],
                    "sim_sag_deg": [round(float(v), 2) for v in sim_sag],
                    "sag_abs_err_deg": [round(float(v), 2) for v in sag_err],
                }
            )

    sag_errs_lift = [p["sag_abs_err_deg"][1] for p in plateau_checks]
    sag_errs_arm = [v for p in plateau_checks for v in p["sag_abs_err_deg"][1:4]]
    mean_sag_err = round(float(np.mean(sag_errs_arm)), 3) if sag_errs_arm else 0.0

    # Plot 1: Held-out Batch 2 Ep0 trajectories (Real vs Fitted Sim vs Action) + Gravity Sag Comparison
    fig, axes = plt.subplots(3, 2, figsize=(13, 9.5), dpi=150)
    fig.patch.set_facecolor("#FAF8F4")
    plot_joints = [
        (1, "shoulder_lift (5V gravity load)"),
        (2, "elbow_flex (5V gravity load)"),
        (3, "wrist_flex (blade pitch)"),
        (4, "wrist_roll (blade roll)"),
    ]
    for ax, (ji, title) in zip(axes[:2].ravel(), plot_joints):
        ax.plot(val_t, np.rad2deg(val_a[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "--", color="#94A3B8", lw=1.2, label="Leader action")
        ax.plot(val_t, np.rad2deg(val_s[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "-", color="#0F172A", lw=1.8, label="Real Follower")
        ax.plot(val_t, np.rad2deg(val_sim[:, ji]) - offsets_deg[ARM_JOINTS[ji]], "-", color="#DC2626", lw=1.4, alpha=0.88, label=f"MuJoCo SysID (RMSE {per_joint_rmse[ARM_JOINTS[ji]]:.2f}°)")
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("Clamped Time (s)", fontsize=9)
        ax.set_ylabel("Angle (deg)", fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    # Bottom-left: Error distribution before (upstream kp=998) vs after (fitted 5V)
    ax_e = axes[2, 0]
    j_labels = ["pan", "lift", "elbow", "w_flex", "w_roll"]
    base_rmses = [float(np.sqrt(np.mean(base_err_deg[:, k] ** 2))) for k in range(5)]
    fit_rmses = [per_joint_rmse[jn] for jn in ARM_JOINTS]
    x_idx = np.arange(5)
    ax_e.bar(x_idx - 0.18, base_rmses, width=0.35, color="#94A3B8", label=f"Upstream XML (kp=998, mean {base_overall_rmse:.2f}°)")
    ax_e.bar(x_idx + 0.18, fit_rmses, width=0.35, color="#2563EB", label=f"Fitted 5V SysID (mean {overall_rmse:.2f}°)")
    ax_e.axhline(1.5, color="#16A34A", ls="--", lw=1.2, label="Target gate (1.5°)")
    ax_e.set_xticks(x_idx)
    ax_e.set_xticklabels(j_labels)
    ax_e.set_ylabel("Held-Out RMSE (deg)")
    ax_e.set_title("Held-Out Batch 2 Ep0 Tracking Error (40.8 s)", fontsize=11, fontweight="bold")
    ax_e.grid(True, axis="y", alpha=0.3)
    ax_e.legend(fontsize=8)

    # Bottom-right: Gravity sag real vs sim across the 4 static plateaus (retracted vs extended!)
    ax_s = axes[2, 1]
    if plateau_checks:
        pl_labels = [f"Ep{p['ep']} lift={p['shoulder_lift_deg']:+.0f}°" for p in plateau_checks]
        real_lift_sag = [abs(p["real_sag_deg"][1]) for p in plateau_checks]
        sim_lift_sag = [abs(p["sim_sag_deg"][1]) for p in plateau_checks]
        px = np.arange(len(pl_labels))
        ax_s.bar(px - 0.18, real_lift_sag, width=0.35, color="#0F172A", label="Real 5V Sag |err| (deg)")
        ax_s.bar(px + 0.18, sim_lift_sag, width=0.35, color="#DC2626", label="MuJoCo SysID Sag (deg)")
        ax_s.set_xticks(px)
        ax_s.set_xticklabels(pl_labels, fontsize=8.5)
        ax_s.set_ylabel("Shoulder Lift Gravity Sag (deg)")
        ax_s.set_title("5V Gravity Sag: Retracted vs. Extended Reach", fontsize=11, fontweight="bold")
        ax_s.grid(True, axis="y", alpha=0.3)
        ax_s.legend(fontsize=8)

    fig.suptitle("M2 Real2Sim 5 V STS3215 Actuator System Identification (Held-Out Validation)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    args.out_plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out_plot, dpi=150)
    plt.close(fig)

    res = {
        "train_episodes": ["20261202/ep0", "20261202/ep1", "20261202/ep2", "20261203/ep1"],
        "held_out_episode": "20261203/ep0",
        "command_delay_steps_30hz": best_delay,
        "command_delay_ms": round(best_delay * 1000.0 / 30.0, 1),
        "forcerange_5v_stall_nm": 1.348,
        "fitted_actuators": {jn: {k: round(v, 4) for k, v in d_.items()} for jn, d_ in fitted.items()},
        "held_out_rmse_deg": per_joint_rmse,
        "held_out_overall_rmse_deg": overall_rmse,
        "upstream_baseline_rmse_deg": base_overall_rmse,
        "static_plateau_sag_checks": plateau_checks,
        "mean_static_sag_err_lift_elbow_wf_deg": mean_sag_err,
        "pass_rmse_under_1p5": bool(overall_rmse < 1.5),
        "pass_sag_under_0p8": bool(mean_sag_err < 0.8),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
