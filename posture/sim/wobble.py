"""Dynamic wobble trajectory generation, condition matrix, and feasible (amplitude, frequency) envelope."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import mujoco
import numpy as np

from sim.ik import blade_pose, solve_ik, solve_ik_single
from sim.model import (
    ARM_JOINTS,
    CONTROLLER_MAX_QD_RAD_S,
    GRIP_ROT_DEG,
    HOME_Q,
    PAN_AXIS_X,
    PHYSICS_DT,
    POSTURE_ROOT,
    VOLTAGE_SPECS,
    load_model,
)
from sim.torque import compute_dynamic_torque


def build_wobble_trajectory(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict,
    q_center: np.ndarray,
    amp_z_mm: float = 0.0,
    freq_z_hz: float = 1.0,
    tilt_deg: float = 0.0,
    freq_tilt_hz: float = 1.0,
    tilt_axis: str = "y",  # "y" tilts blade normal along world x (pitch/wrist_flex); "x" tilts along world y (roll/wrist_roll)
    dt: float = PHYSICS_DT,
) -> tuple[bool, np.ndarray, dict]:
    """Generate a smooth 1-period periodic IK trajectory around q_center."""
    c0, n0 = blade_pose(m, d, meta, q_center)
    freqs = []
    if amp_z_mm > 0:
        freqs.append(freq_z_hz)
    if tilt_deg > 0:
        freqs.append(freq_tilt_hz)
    if not freqs:
        return True, np.repeat(q_center[None, :], 60, axis=0), {
            "period_s": 60 * dt,
            "n_steps": 60,
            "dt_exact": dt,
            "max_pos_err_mm": 0.0,
            "max_tilt_err_deg": 0.0,
            "max_dq_step_rad": 0.0,
        }

    # Choose common period covering integer cycles of both frequencies
    f_min = min(freqs)
    period_s = 1.0 / f_min
    # Ensure integer cycles for all active freqs
    for f in freqs:
        cycles = period_s * f
        if abs(cycles - round(cycles)) > 1e-6:
            period_s *= 2.0
    n_steps = max(48, int(round(period_s / dt)))
    dt_exact = period_s / n_steps
    t = np.arange(n_steps, dtype=np.float64) * dt_exact

    amp_z_m = amp_z_mm * 1e-3
    tilt_rad = math.radians(tilt_deg)

    q_traj = np.zeros((n_steps, 5), dtype=np.float64)
    q_prev = q_center.copy()
    max_pos_err = 0.0
    max_tilt_err = 0.0
    max_dq = 0.0
    min_margin = float("inf")

    for k in range(n_steps):
        dz = amp_z_m * math.sin(2.0 * math.pi * freq_z_hz * t[k]) if amp_z_mm > 0 else 0.0
        th = tilt_rad * math.sin(2.0 * math.pi * freq_tilt_hz * t[k]) if tilt_deg > 0 else 0.0
        tgt_pos = c0 + np.array([0.0, 0.0, dz])
        if tilt_axis == "y":
            tgt_n = np.array([math.sin(th), 0.0, math.cos(th)], dtype=np.float64)
        elif tilt_axis == "x":
            tgt_n = np.array([0.0, math.sin(th), math.cos(th)], dtype=np.float64)
        else:  # combined 45 deg diagonal tilt
            s = math.sin(th) / math.sqrt(2.0)
            tgt_n = np.array([s, s, math.cos(th)], dtype=np.float64)

        sol = solve_ik_single(
            m, d, meta, tgt_pos, tgt_n, q_prev,
            max_iter=80, pos_tol_m=1e-11, tilt_tol_deg=1e-8, enforce_constraints=False,
        )
        if sol.pos_err_mm > 0.5 or sol.tilt_err_deg > 0.5 or sol.blade_normal[2] <= 0.0:
            return False, q_traj, {"reason": f"ik_fail_step_{k}: {sol.reason}", "dt_exact": dt_exact}
        if k > 0:
            dq_step = float(np.max(np.abs(sol.q - q_prev)))
            if dq_step > 0.15:
                return False, q_traj, {"reason": f"branch_jump_step_{k}: {dq_step:.3f}rad", "dt_exact": dt_exact}
            max_dq = max(max_dq, dq_step)
        q_traj[k] = sol.q
        q_prev = sol.q
        max_pos_err = max(max_pos_err, sol.pos_err_mm)
        max_tilt_err = max(max_tilt_err, sol.tilt_err_deg)
        min_margin = min(min_margin, sol.min_margin_rad)

    # Check periodic wrap continuity between last step and first step
    wrap_dq = float(np.max(np.abs(q_traj[0] - q_traj[-1])))
    if wrap_dq > 0.15:
        return False, q_traj, {"reason": f"periodic_wrap_jump: {wrap_dq:.3f}rad", "dt_exact": dt_exact}

    return True, q_traj, {
        "period_s": round(period_s, 6),
        "n_steps": n_steps,
        "dt_exact": dt_exact,
        "max_pos_err_mm": round(max_pos_err, 5),
        "max_tilt_err_deg": round(max_tilt_err, 5),
        "max_dq_step_rad": round(max(max_dq, wrap_dq), 5),
        "min_margin_rad": round(min_margin, 4),
    }


def evaluate_wobble_case(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict,
    q_center: np.ndarray,
    amp_z_mm: float = 0.0,
    freq_z_hz: float = 1.0,
    tilt_deg: float = 0.0,
    freq_tilt_hz: float = 1.0,
    tilt_axis: str = "x",
    dt: float = 1.0 / 240.0,
) -> dict:
    """Solve periodic wobble IK + inverse dynamics and return structured torque/rate metrics."""
    ok, q_traj, traj_info = build_wobble_trajectory(
        m, d, meta, q_center,
        amp_z_mm=amp_z_mm, freq_z_hz=freq_z_hz,
        tilt_deg=tilt_deg, freq_tilt_hz=freq_tilt_hz,
        tilt_axis=tilt_axis,
        dt=dt,
    )
    if not ok:
        return {"feasible_ik": False, "traj_info": traj_info}
    dyn = compute_dynamic_torque(m, d, meta, q_traj, traj_info["dt_exact"], periodic=True)
    # Strip large arrays for JSON/CSV summary
    dyn_clean = {k: v for k, v in dyn.items() if k not in ("tau_hist_nm", "qd_hist_rad_s")}
    return {"feasible_ik": True, "traj_info": traj_info, **dyn_clean}


def run_wobble_and_envelope(best_pose: dict | None = None) -> dict:
    """Run full §3.2 wobble condition matrix + dense (amplitude, frequency) feasibility envelope."""
    ev_dir = POSTURE_ROOT / "evidence"
    if best_pose is None:
        best_pose = json.loads((ev_dir / "best_pose.json").read_text(encoding="utf-8"))

    models = {mass: load_model("5V", mass, GRIP_ROT_DEG) for mass in (90, 150, 200)}

    poses = {
        "q_static_opt": np.array(best_pose["q_static_opt"]["q_rad"], dtype=np.float64),
        "q_dynamic_opt": np.array(best_pose["q_dynamic_opt"]["q_rad"], dtype=np.float64),
        "HOME_Q": HOME_Q.copy(),
    }

    # §3.2 condition matrix
    conditions = [
        ("vert_2mm_0.5Hz", 2.0, 0.5, 0.0, 1.0, "y"),
        ("vert_2mm_1.0Hz", 2.0, 1.0, 0.0, 1.0, "y"),
        ("vert_2mm_2.0Hz", 2.0, 2.0, 0.0, 1.0, "y"),
        ("vert_5mm_0.5Hz", 5.0, 0.5, 0.0, 1.0, "y"),
        ("vert_5mm_1.0Hz", 5.0, 1.0, 0.0, 1.0, "y"),
        ("vert_5mm_2.0Hz", 5.0, 2.0, 0.0, 1.0, "y"),
        ("vert_10mm_0.5Hz", 10.0, 0.5, 0.0, 1.0, "y"),
        ("vert_10mm_1.0Hz", 10.0, 1.0, 0.0, 1.0, "y"),
        ("vert_10mm_2.0Hz", 10.0, 2.0, 0.0, 1.0, "y"),
        ("tilt_pitch_1deg_1Hz", 0.0, 1.0, 1.0, 1.0, "y"),
        ("tilt_pitch_3deg_1Hz", 0.0, 1.0, 3.0, 1.0, "y"),
        ("tilt_roll_1deg_1Hz", 0.0, 1.0, 1.0, 1.0, "x"),
        ("tilt_roll_3deg_1Hz", 0.0, 1.0, 3.0, 1.0, "x"),
        ("combo_10mm_1Hz_3deg_roll_1Hz", 10.0, 1.0, 3.0, 1.0, "x"),
        ("combo_10mm_2Hz_3deg_roll_1Hz", 10.0, 2.0, 3.0, 1.0, "x"),
        ("combo_10mm_2Hz_3deg_pitch_1Hz", 10.0, 2.0, 3.0, 1.0, "y"),
        ("combo_10mm_2Hz_3deg_1Hz", 10.0, 2.0, 3.0, 1.0, "x"),
    ]

    matrix_rows = []
    matrix_results = {}
    for pose_name, q_c in poses.items():
        matrix_results[pose_name] = {}
        for mass in (90, 150, 200):
            m, d, meta = models[mass]
            matrix_results[pose_name][str(mass)] = {}
            for cond_name, amp, fz, tilt, ft, axis in conditions:
                res = evaluate_wobble_case(m, d, meta, q_c, amp, fz, tilt, ft, axis)
                matrix_results[pose_name][str(mass)][cond_name] = res
                if res["feasible_ik"]:
                    pj = res["per_joint"]
                    matrix_rows.append(
                        {
                            "pose": pose_name,
                            "mass_g": mass,
                            "condition": cond_name,
                            "amp_z_mm": amp,
                            "freq_z_hz": fz,
                            "tilt_deg": tilt,
                            "freq_tilt_hz": ft,
                            "tilt_axis": axis,
                            "max_peak_nm": round(res["max_peak_tau_nm"], 5),
                            "lim_peak_joint": res["limiting_peak_joint"],
                            "max_rms_nm": round(res["max_rms_tau_nm"], 5),
                            "lim_rms_joint": res["limiting_rms_joint"],
                            "shoulder_lift_peak_nm": round(pj["shoulder_lift"]["tau_peak_nm"], 5),
                            "elbow_flex_peak_nm": round(pj["elbow_flex"]["tau_peak_nm"], 5),
                            "wrist_flex_peak_nm": round(pj["wrist_flex"]["tau_peak_nm"], 5),
                            "wrist_roll_peak_nm": round(pj["wrist_roll"]["tau_peak_nm"], 5),
                            "max_qd_rad_s": round(res["max_qd_rad_s"], 4),
                            "lim_qd_joint": res["limiting_qd_joint"],
                            "max_qdd_rad_s2": round(res["max_qdd_rad_s2"], 3),
                            "exceeds_30hz_004": res["exceeds_controller_rate"],
                            "util_5v_cont_pct": res["peak_utilization"]["5V"]["continuous_pct"],
                            "util_5v_p65_pct": res["peak_utilization"]["5V"]["peak65_pct"],
                            "util_5v_stall_pct": res["peak_utilization"]["5V"]["stall_pct"],
                            "util_47v_stall_pct": res["peak_utilization"]["4.7V"]["stall_pct"],
                            "util_74v_p65_pct": res["peak_utilization"]["7.4V"]["peak65_pct"],
                            "util_12v_p65_pct": res["peak_utilization"]["12V"]["peak65_pct"],
                            "pass_5v_p65": res["feasibility"]["5V_peak65"],
                            "pass_5v_stall": res["feasibility"]["5V_stall"],
                            "pass_47v_stall": res["feasibility"]["4.7V_stall"],
                            "pass_74v_p65": res["feasibility"]["7.4V_peak65"],
                            "pass_12v_p65": res["feasibility"]["12V_peak65"],
                        }
                    )

    # Write CSV `evidence/pose_dynamic.csv`
    csv_path = ev_dir / "pose_dynamic.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(matrix_rows[0].keys()))
        w.writeheader()
        w.writerows(matrix_rows)

    # Dense (amplitude, frequency) feasible envelope at q_dynamic_opt across 90/150/200g
    amps_mm = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0]
    freqs_hz = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5]
    q_dyn = poses["q_dynamic_opt"]
    envelopes = {}
    for mass in (90, 150, 200):
        m, d, meta = models[mass]
        grid = []
        for a in amps_mm:
            for fz in freqs_hz:
                res = evaluate_wobble_case(m, d, meta, q_dyn, amp_z_mm=a, freq_z_hz=fz, tilt_deg=0.0)
                if not res["feasible_ik"]:
                    grid.append({"amp_mm": a, "freq_hz": fz, "feasible_ik": False})
                else:
                    grid.append(
                        {
                            "amp_mm": a,
                            "freq_hz": fz,
                            "feasible_ik": True,
                            "max_peak_nm": round(res["max_peak_tau_nm"], 5),
                            "max_rms_nm": round(res["max_rms_tau_nm"], 5),
                            "limiting_peak_joint": res["limiting_peak_joint"],
                            "elbow_peak_nm": round(res["per_joint"]["elbow_flex"]["tau_peak_nm"], 5),
                            "wrist_peak_nm": round(res["per_joint"]["wrist_flex"]["tau_peak_nm"], 5),
                            "shoulder_lift_peak_nm": round(res["per_joint"]["shoulder_lift"]["tau_peak_nm"], 5),
                            "max_qd_rad_s": round(res["max_qd_rad_s"], 4),
                            "max_qdd_rad_s2": round(res["max_qdd_rad_s2"], 3),
                            "feasibility": res["feasibility"],
                        }
                    )
        # Summarize max feasible frequency at each amplitude under key criteria
        max_freq_by_amp = {}
        for a in amps_mm:
            sub = [g for g in grid if g["amp_mm"] == a and g.get("feasible_ik")]
            def _max_f(key: str) -> float | None:
                ok_f = [g["freq_hz"] for g in sub if g["feasibility"][key]]
                return max(ok_f) if ok_f else None
            max_freq_by_amp[f"{int(a)}mm"] = {
                "5V_continuous": _max_f("5V_continuous"),
                "5V_peak65": _max_f("5V_peak65"),
                "5V_stall": _max_f("5V_stall"),
                "4.7V_stall": _max_f("4.7V_stall"),
                "7.4V_peak65": _max_f("7.4V_peak65"),
                "12V_peak65": _max_f("12V_peak65"),
                "controller_30hz_004": _max_f("controller_30hz_004"),
            }
        envelopes[str(mass)] = {
            "amplitudes_mm": amps_mm,
            "frequencies_hz": freqs_hz,
            "max_freq_by_amp": max_freq_by_amp,
            "grid": grid,
        }

    # Minimum hardware configuration summary for 200g at q_dynamic_opt
    def min_config_for(res: dict) -> dict:
        if not res.get("feasible_ik"):
            return {"feasible_ik": False, "reason": res.get("traj_info", {}).get("reason", "ik_failed")}
        def first_pass(tier: str) -> str:
            for v in ("5V", "7.4V", "12V"):
                if res["feasibility"][f"{v}_{tier}"]:
                    return v
            return "exceeds_12V"
        return {
            "feasible_ik": True,
            "min_voltage_continuous": first_pass("continuous"),
            "min_voltage_peak65": first_pass("peak65"),
            "min_voltage_stall": first_pass("stall"),
            "controller_30hz_004_ok": res["feasibility"]["controller_30hz_004"],
        }

    min_configs_200g = {
        cond: min_config_for(matrix_results["q_dynamic_opt"]["200"][cond])
        for cond in (
            "vert_10mm_0.5Hz",
            "vert_10mm_1.0Hz",
            "vert_10mm_2.0Hz",
            "tilt_roll_3deg_1Hz",
            "tilt_pitch_3deg_1Hz",
            "combo_10mm_2Hz_3deg_1Hz",
            "combo_10mm_2Hz_3deg_pitch_1Hz",
        )
    }

    envelope_doc = {
        "pose_used": best_pose["q_dynamic_opt"],
        "controller_rate_limit_rad_s": CONTROLLER_MAX_QD_RAD_S,
        "voltage_specs": {k: vars(v) for k, v in VOLTAGE_SPECS.items()},
        "assumptions": "90/150/200g paddle mass, CoM, and clamp geometry are model assumptions until physically measured.",
        "minimum_voltage_config_200g": min_configs_200g,
        "envelopes_by_mass_g": envelopes,
        "condition_matrix": matrix_results,
    }
    (ev_dir / "envelope.json").write_text(json.dumps(envelope_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Print headline numbers for audit verification
    c2 = matrix_results["q_dynamic_opt"]["200"]["combo_10mm_2Hz_3deg_1Hz"]
    v1 = matrix_results["q_dynamic_opt"]["200"]["vert_10mm_1.0Hz"]
    h2 = matrix_results["HOME_Q"]["200"]["combo_10mm_2Hz_3deg_1Hz"]
    print(
        f"[wobble] q_dynamic_opt 200g:\n"
        f"  1Hz/10mm: peak={v1['max_peak_tau_nm']:.3f} N·m ({v1['limiting_peak_joint']}), "
        f"elbow={v1['per_joint']['elbow_flex']['tau_peak_nm']:.3f}, wrist={v1['per_joint']['wrist_flex']['tau_peak_nm']:.3f}, "
        f"max_qd={v1['max_qd_rad_s']:.2f} rad/s\n"
        f"  2Hz/10mm+3deg/1Hz: peak={c2['max_peak_tau_nm']:.3f} N·m ({c2['limiting_peak_joint']}), "
        f"elbow={c2['per_joint']['elbow_flex']['tau_peak_nm']:.3f}, wrist={c2['per_joint']['wrist_flex']['tau_peak_nm']:.3f}, "
        f"max_qd={c2['max_qd_rad_s']:.2f} rad/s, max_qdd={c2['max_qdd_rad_s2']:.1f} rad/s^2\n"
        f"  HOME_Q 2Hz/10mm+3deg/1Hz: elbow={h2['per_joint']['elbow_flex']['tau_peak_nm']:.3f}, "
        f"wrist={h2['per_joint']['wrist_flex']['tau_peak_nm']:.3f}, peak={h2['max_peak_tau_nm']:.3f} ({h2['limiting_peak_joint']})"
    )
    return envelope_doc


if __name__ == "__main__":
    run_wobble_and_envelope()
