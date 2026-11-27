"""Forward closed-loop MuJoCo validation using the explicit 5V (1.348 N·m) model and 30Hz/0.04 rad clamp."""
from __future__ import annotations

import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sim.ik import blade_pose
from sim.model import (
    ACTION_SCALE_RAD,
    ARM_JOINTS,
    GRIP_ROT_DEG,
    HOME_Q,
    N_SUBSTEPS,
    PHYSICS_DT,
    POSTURE_ROOT,
    VOLTAGE_SPECS,
    load_model,
)
from sim.wobble import build_wobble_trajectory


def simulate_tracking(
    voltage: str,
    paddle_mass_g: int,
    q_center: np.ndarray,
    amp_z_mm: float,
    freq_z_hz: float,
    tilt_deg: float = 0.0,
    freq_tilt_hz: float = 1.0,
    apply_rate_clamp: bool = False,
    n_cycles: int = 3,
) -> dict:
    """Run forward MuJoCo simulation (`mj_step`, 480 Hz, 30 Hz control) on the specified voltage variant."""
    m, d, meta = load_model(voltage=voltage, paddle_mass_g=paddle_mass_g, grip_rot_deg=GRIP_ROT_DEG)
    spec = VOLTAGE_SPECS[voltage]
    # Hard safety assertion: 5V validation must NEVER silently fall back to upstream 3.35 N·m model
    frc_arm = np.asarray(meta["forcerange_arm"], dtype=np.float64)
    assert np.allclose(frc_arm[:, 0], -spec.stall_nm, atol=1e-5), f"forcerange mismatch: {frc_arm}"
    assert np.allclose(frc_arm[:, 1], spec.stall_nm, atol=1e-5), f"forcerange mismatch: {frc_arm}"

    ok, q_ref_1p, traj_info = build_wobble_trajectory(
        m, d, meta, q_center,
        amp_z_mm=amp_z_mm, freq_z_hz=freq_z_hz,
        tilt_deg=tilt_deg, freq_tilt_hz=freq_tilt_hz,
        tilt_axis="x", dt=PHYSICS_DT,
    )
    assert ok, f"IK failed for validation case: {traj_info}"

    c0, _ = blade_pose(m, d, meta, q_center)
    period_steps = q_ref_1p.shape[0]
    total_steps = period_steps * n_cycles

    # Initialize at center pose
    mujoco.mj_resetData(m, d)
    d.qpos[meta["q_adr"]] = q_center
    d.qpos[meta["grip_qadr"]] = 0.0
    d.ctrl[meta["act_ids"]] = q_center
    d.ctrl[meta["grip_act"]] = 0.0
    mujoco.mj_forward(m, d)

    # Settle for 0.5 s static hold first so transient from reset settles
    for _ in range(int(round(0.5 / PHYSICS_DT))):
        mujoco.mj_step(m, d)

    q_cmd = q_center.copy()
    z_ref_log = []
    z_act_log = []
    tilt_ref_log = []
    tilt_act_log = []
    act_force_log = []
    clip_count_per_joint = np.zeros(5, dtype=int)
    rate_clamp_hits = 0
    control_updates = 0

    for step in range(total_steps):
        idx = step % period_steps
        q_des = q_ref_1p[idx]
        if step % N_SUBSTEPS == 0:
            control_updates += 1
            if apply_rate_clamp:
                delta = q_des - q_cmd
                if np.any(np.abs(delta) > ACTION_SCALE_RAD):
                    rate_clamp_hits += 1
                q_cmd = np.clip(q_cmd + np.clip(delta, -ACTION_SCALE_RAD, ACTION_SCALE_RAD), meta["q_lo"], meta["q_hi"])
            else:
                q_cmd = q_des.copy()
            d.ctrl[meta["act_ids"]] = q_cmd

        mujoco.mj_step(m, d)

        # Record steady-state final cycle only
        if step >= period_steps * (n_cycles - 1):
            t_s = idx * traj_info["dt_exact"]
            z_ref = c0[2] + (amp_z_mm * 1e-3) * math.sin(2.0 * math.pi * freq_z_hz * t_s)
            th_ref = tilt_deg * math.sin(2.0 * math.pi * freq_tilt_hz * t_s)
            c_now = d.geom_xpos[meta["blade_geom"]]
            n_now = d.geom_xmat[meta["blade_geom"]].reshape(3, 3)[:, 2]
            tilt_now = math.degrees(math.atan2(n_now[1], max(n_now[2], 1e-9)))
            f_now = d.actuator_force[meta["act_ids"]].copy()

            z_ref_log.append(z_ref)
            z_act_log.append(float(c_now[2]))
            tilt_ref_log.append(th_ref)
            tilt_act_log.append(tilt_now)
            act_force_log.append(f_now)
            clip_count_per_joint += (np.abs(f_now) >= 0.99 * spec.stall_nm).astype(int)

    z_ref_arr = np.array(z_ref_log)
    z_act_arr = np.array(z_act_log)
    tilt_ref_arr = np.array(tilt_ref_log)
    tilt_act_arr = np.array(tilt_act_log)
    f_arr = np.array(act_force_log)

    z_sag_mm = float(np.mean(z_act_arr - z_ref_arr) * 1000.0)
    z_amp_act_mm = float((np.max(z_act_arr) - np.min(z_act_arr)) * 500.0)
    z_amp_ratio = float(z_amp_act_mm / amp_z_mm) if amp_z_mm > 0 else 1.0
    z_rmse_mm = float(np.sqrt(np.mean((z_act_arr - z_ref_arr) ** 2)) * 1000.0)
    tilt_err_max_deg = float(np.max(np.abs(tilt_act_arr - tilt_ref_arr)))
    peak_force = np.max(np.abs(f_arr), axis=0)
    rms_force = np.sqrt(np.mean(f_arr ** 2, axis=0))
    sat_pct = clip_count_per_joint / max(len(f_arr), 1) * 100.0

    return {
        "voltage": voltage,
        "xml_sha256": meta["xml_sha256"],
        "forcerange_nm": spec.stall_nm,
        "paddle_mass_g": paddle_mass_g,
        "amp_z_mm": amp_z_mm,
        "freq_z_hz": freq_z_hz,
        "tilt_deg": tilt_deg,
        "apply_rate_clamp_30hz_004": apply_rate_clamp,
        "z_mean_sag_mm": round(z_sag_mm, 3),
        "z_achieved_amp_mm": round(z_amp_act_mm, 3),
        "z_amp_tracking_ratio": round(z_amp_ratio, 3),
        "z_rmse_mm": round(z_rmse_mm, 3),
        "tilt_max_err_deg": round(tilt_err_max_deg, 3),
        "rate_clamp_hit_pct": round(100.0 * rate_clamp_hits / max(control_updates, 1), 1),
        "per_joint_force": {
            j: {
                "peak_nm": round(float(peak_force[i]), 4),
                "rms_nm": round(float(rms_force[i]), 4),
                "saturated_pct": round(float(sat_pct[i]), 2),
            }
            for i, j in enumerate(ARM_JOINTS)
        },
        "any_joint_saturated": bool(np.any(clip_count_per_joint > 0)),
        "max_actuator_force_nm": round(float(np.max(peak_force)), 4),
        "limiting_joint": ARM_JOINTS[int(np.argmax(peak_force))],
    }


def run_validation(best_pose: dict | None = None) -> dict:
    """Validate 5V (1.348 N·m), 7.4V (1.91 N·m), and 12V (2.94 N·m) forward tracking & 30Hz/0.04 clamp."""
    ev_dir = POSTURE_ROOT / "evidence"
    if best_pose is None:
        best_pose = json.loads((ev_dir / "best_pose.json").read_text(encoding="utf-8"))
    q_dyn = np.array(best_pose["q_dynamic_opt"]["q_rad"], dtype=np.float64)

    cases = []
    for voltage in ("5V", "7.4V", "12V"):
        for label, q_c in (("q_dynamic_opt", q_dyn), ("HOME_Q", HOME_Q)):
            for case_name, amp, fz, tilt, clamp in [
                ("static_hold", 0.0, 1.0, 0.0, False),
                ("vert_10mm_0.5Hz_unclamped", 10.0, 0.5, 0.0, False),
                ("vert_10mm_1.0Hz_unclamped", 10.0, 1.0, 0.0, False),
                ("vert_10mm_2.0Hz_unclamped", 10.0, 2.0, 0.0, False),
                ("combo_2Hz_3deg_unclamped", 10.0, 2.0, 3.0, False),
                ("combo_2Hz_3deg_30hz_004_clamped", 10.0, 2.0, 3.0, True),
            ]:
                if label == "HOME_Q" and case_name not in ("static_hold", "combo_2Hz_3deg_unclamped"):
                    continue
                res = simulate_tracking(
                    voltage=voltage,
                    paddle_mass_g=200,
                    q_center=q_c,
                    amp_z_mm=amp,
                    freq_z_hz=fz,
                    tilt_deg=tilt,
                    apply_rate_clamp=clamp,
                )
                res["pose"] = label
                res["case"] = case_name
                cases.append(res)

    out = {
        "note": "Forward MuJoCo validation strictly uses compiled 1.348 N·m (5V), 1.910 N·m (7.4V), and 2.940 N·m (12V) models; never upstream 3.35 N·m.",
        "cases": cases,
    }
    (ev_dir / "validation_5v.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for c in cases:
        if c["pose"] == "q_dynamic_opt" and c["case"] in ("vert_10mm_1.0Hz_unclamped", "combo_2Hz_3deg_unclamped", "combo_2Hz_3deg_30hz_004_clamped"):
            print(
                f"[validate] {c['voltage']:>4s} {c['case']:32s} | "
                f"amp={c['z_achieved_amp_mm']:5.2f}mm ({c['z_amp_tracking_ratio']*100:5.1f}%) | "
                f"tilt_err={c['tilt_max_err_deg']:4.2f}deg | "
                f"maxF={c['max_actuator_force_nm']:.3f} ({c['limiting_joint']}) | "
                f"sat={c['any_joint_saturated']} | rate_clamp={c['rate_clamp_hit_pct']:.1f}%"
            )
    return out


if __name__ == "__main__":
    run_validation()
