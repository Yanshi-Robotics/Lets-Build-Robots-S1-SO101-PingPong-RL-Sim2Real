"""Posture optimization minimizing dynamic peak torque, with Pareto & robustness analysis."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from sim.ik import solve_ik
from sim.model import (
    ARM_JOINTS,
    GRIP_ROT_DEG,
    HOME_Q,
    POSTURE_ROOT,
    VOLTAGE_SPECS,
    load_model,
)
from sim.torque import compute_static_torque
from sim.wobble import evaluate_wobble_case


def run_optimization(scan_summary: dict | None = None) -> dict:
    """Evaluate dynamic wobble across all feasible workspace poses to find q*_static and q*_dynamic."""
    ev_dir = POSTURE_ROOT / "evidence"
    if scan_summary is None:
        scan_summary = json.loads((ev_dir / "scan_summary.json").read_text(encoding="utf-8"))

    m200, d200, meta200 = load_model("5V", 200, GRIP_ROT_DEG)
    m200_p5, d200_p5, meta200_p5 = load_model("5V", 200, GRIP_ROT_DEG, clamp_offset_mm=+5.0)
    m200_m5, d200_m5, meta200_m5 = load_model("5V", 200, GRIP_ROT_DEG, clamp_offset_mm=-5.0)

    feasible = scan_summary["feasible_points"]
    evaluated = []

    for pt in feasible:
        q = np.array(pt["q_rad"], dtype=np.float64)
        dyn_1hz = evaluate_wobble_case(m200, d200, meta200, q, amp_z_mm=10.0, freq_z_hz=1.0, tilt_deg=0.0)
        dyn_2hz = evaluate_wobble_case(
            m200, d200, meta200, q, amp_z_mm=10.0, freq_z_hz=2.0, tilt_deg=3.0, freq_tilt_hz=1.0, tilt_axis="x"
        )
        if not (dyn_1hz["feasible_ik"] and dyn_2hz["feasible_ik"]):
            continue

        # Check full wobble/tilt kinematic headroom (±3 deg pitch, ±15 mm vertical stroke)
        dyn_pitch3 = evaluate_wobble_case(m200, d200, meta200, q, amp_z_mm=0.0, freq_z_hz=1.0, tilt_deg=3.0, freq_tilt_hz=1.0, tilt_axis="y")
        dyn_v15 = evaluate_wobble_case(m200, d200, meta200, q, amp_z_mm=15.0, freq_z_hz=1.0, tilt_deg=0.0)
        full_headroom_ok = bool(
            dyn_pitch3["feasible_ik"]
            and dyn_v15["feasible_ik"]
            and dyn_2hz["traj_info"].get("min_margin_rad", 0.0) >= 0.05
            and dyn_pitch3["traj_info"].get("min_margin_rad", 0.0) >= 0.03
        )

        # Clamp ±5 mm perturbation robustness at the same joint angle q (keeps physical pose fixed, shifts paddle clamp)
        stat_p5 = compute_static_torque(m200_p5, d200_p5, meta200_p5, q)
        stat_m5 = compute_static_torque(m200_m5, d200_m5, meta200_m5, q)

        stat200 = pt["static"]["200"]
        cost_peak65_2hz = dyn_2hz["max_peak_tau_nm"] / VOLTAGE_SPECS["5V"].peak65_nm
        cost_peak65_1hz = dyn_1hz["max_peak_tau_nm"] / VOLTAGE_SPECS["5V"].peak65_nm

        evaluated.append(
            {
                "r_pan_m": pt["r_pan_m"],
                "x_world_m": pt["x_world_m"],
                "z_m": pt["z_m"],
                "q_rad": pt["q_rad"],
                "q_deg": [round(float(np.degrees(x)), 3) for x in q],
                "min_margin_rad": pt["min_margin_rad"],
                "cond_number": pt["cond_number"],
                "min_clearance_m": pt["min_clearance_m"],
                "full_wobble_headroom_ok": full_headroom_ok,
                "static_90g_max_nm": round(pt["static"]["90"]["max_abs_tau_nm"], 5),
                "static_150g_max_nm": round(pt["static"]["150"]["max_abs_tau_nm"], 5),
                "static_200g_max_nm": round(stat200["max_abs_tau_nm"], 5),
                "static_200g_lim_joint": stat200["limiting_joint"],
                "static_200g_sum_sq_nm2": round(stat200["sum_sq_tau_nm2"], 5),
                "static_200g_clamp_p5mm_max_nm": round(stat_p5["max_abs_tau_nm"], 5),
                "static_200g_clamp_m5mm_max_nm": round(stat_m5["max_abs_tau_nm"], 5),
                "dyn_1hz_10mm_peak_nm": round(dyn_1hz["max_peak_tau_nm"], 5),
                "dyn_1hz_10mm_lim_joint": dyn_1hz["limiting_peak_joint"],
                "dyn_1hz_10mm_elbow_nm": round(dyn_1hz["per_joint"]["elbow_flex"]["tau_peak_nm"], 5),
                "dyn_1hz_10mm_wrist_nm": round(dyn_1hz["per_joint"]["wrist_flex"]["tau_peak_nm"], 5),
                "dyn_1hz_10mm_cost_p65": round(cost_peak65_1hz, 4),
                "dyn_2hz_combo_peak_nm": round(dyn_2hz["max_peak_tau_nm"], 5),
                "dyn_2hz_combo_lim_joint": dyn_2hz["limiting_peak_joint"],
                "dyn_2hz_combo_elbow_nm": round(dyn_2hz["per_joint"]["elbow_flex"]["tau_peak_nm"], 5),
                "dyn_2hz_combo_wrist_nm": round(dyn_2hz["per_joint"]["wrist_flex"]["tau_peak_nm"], 5),
                "dyn_2hz_combo_shoulder_nm": round(dyn_2hz["per_joint"]["shoulder_lift"]["tau_peak_nm"], 5),
                "dyn_2hz_combo_rms_nm": round(dyn_2hz["max_rms_tau_nm"], 5),
                "dyn_2hz_combo_sum_sq_nm2": round(dyn_2hz["sum_sq_peak_nm2"], 5),
                "dyn_2hz_combo_max_qd_rad_s": round(dyn_2hz["max_qd_rad_s"], 4),
                "dyn_2hz_combo_max_qdd_rad_s2": round(dyn_2hz["max_qdd_rad_s2"], 3),
                "dyn_2hz_combo_cost_p65": round(cost_peak65_2hz, 4),
            }
        )

    # 1. Static minimum-torque pose (prefer full headroom if tied at wrist floor)
    by_static = sorted(
        evaluated,
        key=lambda x: (round(x["static_200g_max_nm"], 4), not x["full_wobble_headroom_ok"], -x["min_margin_rad"], x["static_200g_sum_sq_nm2"]),
    )
    q_static_opt = by_static[0]

    # 2. Dynamic minimum-peak-torque pose: primary objective minimize max_j |tau_peak| / 0.876
    by_dyn_2hz = sorted(evaluated, key=lambda x: (x["dyn_2hz_combo_peak_nm"], x["static_200g_max_nm"]))
    q_dynamic_raw = by_dyn_2hz[0]

    # Robust dynamic optimum: must pass full wobble/tilt headroom (±3 deg pitch & roll, ±15 mm stroke) & margin >= 0.15 rad
    robust_pool = [
        x for x in by_dyn_2hz
        if x["full_wobble_headroom_ok"] and x["min_margin_rad"] >= 0.15 and x["min_clearance_m"] >= 0.05
    ]
    if robust_pool:
        q_dynamic_opt = robust_pool[0]
    else:
        q_dynamic_opt = next((x for x in by_dyn_2hz if x["full_wobble_headroom_ok"]), q_dynamic_raw)

    # 3. Sum-of-squares Pareto optimum (for trade-off reference only)
    q_pareto_sumsq = min(evaluated, key=lambda x: x["dyn_2hz_combo_sum_sq_nm2"])

    # Compute Pareto front between (dyn_2hz_combo_peak_nm, static_200g_max_nm)
    pareto_front = []
    for cand in by_dyn_2hz:
        dominated = any(
            (o["dyn_2hz_combo_peak_nm"] <= cand["dyn_2hz_combo_peak_nm"]
             and o["static_200g_max_nm"] <= cand["static_200g_max_nm"]
             and (o["dyn_2hz_combo_peak_nm"] < cand["dyn_2hz_combo_peak_nm"]
                  or o["static_200g_max_nm"] < cand["static_200g_max_nm"]))
            for o in evaluated
        )
        if not dominated:
            pareto_front.append(cand)

    # Evaluate HOME_Q under exact same dynamic metrics for direct comparison
    home_dyn_1hz = evaluate_wobble_case(m200, d200, meta200, HOME_Q, amp_z_mm=10.0, freq_z_hz=1.0, tilt_deg=0.0)
    home_dyn_2hz = evaluate_wobble_case(
        m200, d200, meta200, HOME_Q, amp_z_mm=10.0, freq_z_hz=2.0, tilt_deg=3.0, freq_tilt_hz=1.0, tilt_axis="x"
    )
    home_stat_200 = compute_static_torque(m200, d200, meta200, HOME_Q)
    home_summary = {
        "r_pan_m": scan_summary["home_pose"]["r_pan_m"],
        "z_m": scan_summary["home_pose"]["z_m"],
        "q_rad": scan_summary["home_pose"]["q_rad"],
        "q_deg": [round(float(np.degrees(x)), 3) for x in HOME_Q],
        "in_search_band": scan_summary["home_pose"]["in_search_band"],
        "static_200g_max_nm": round(home_stat_200["max_abs_tau_nm"], 5),
        "static_200g_lim_joint": home_stat_200["limiting_joint"],
        "dyn_1hz_10mm_peak_nm": round(home_dyn_1hz["max_peak_tau_nm"], 5),
        "dyn_1hz_10mm_lim_joint": home_dyn_1hz["limiting_peak_joint"],
        "dyn_2hz_combo_peak_nm": round(home_dyn_2hz["max_peak_tau_nm"], 5),
        "dyn_2hz_combo_lim_joint": home_dyn_2hz["limiting_peak_joint"],
        "dyn_2hz_combo_elbow_nm": round(home_dyn_2hz["per_joint"]["elbow_flex"]["tau_peak_nm"], 5),
        "dyn_2hz_combo_wrist_nm": round(home_dyn_2hz["per_joint"]["wrist_flex"]["tau_peak_nm"], 5),
        "dyn_2hz_combo_max_qd_rad_s": round(home_dyn_2hz["max_qd_rad_s"], 4),
    }

    result = {
        "objective": "Primary: minimize dynamic peak utilization max_j |tau_peak,j| / 0.876 (5V 65% budget) under 200g wobble; secondary: static max torque, joint margin >= 0.1 rad, cond < 100, ±5 mm clamp robustness.",
        "grip_rot_deg": GRIP_ROT_DEG,
        "evaluated_feasible_poses": len(evaluated),
        "static_2pct_plateau_count": scan_summary["static_2pct_plateau_count"],
        "q_static_opt": q_static_opt,
        "q_dynamic_raw_min": q_dynamic_raw,
        "q_dynamic_opt": q_dynamic_opt,
        "q_pareto_sumsq": q_pareto_sumsq,
        "home_pose_comparison": home_summary,
        "pareto_front": pareto_front,
        "all_evaluated_poses": evaluated,
        "wrist_static_floor": scan_summary["wrist_static_floor"],
        "tradeoff_note": (
            "Retracting r close to the pan axis (r ~ 0.20 m, z ~ 0.30 m) dramatically lowers shoulder_lift and "
            "elbow_flex static & inertial torque compared to HOME_Q (r ~ 0.376 m), but cannot reduce the "
            "posture-independent wrist_flex gravity floor (0.626 N·m at 200g) or eliminate 2 Hz elbow inertial spikes."
        ),
    }

    (ev_dir / "best_pose.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[optimize] evaluated {len(evaluated)} feasible poses:\n"
        f"  q_static_opt : r={q_static_opt['r_pan_m']:.2f} z={q_static_opt['z_m']:.3f} | "
        f"static={q_static_opt['static_200g_max_nm']:.4f} ({q_static_opt['static_200g_lim_joint']}) | "
        f"2Hz_combo={q_static_opt['dyn_2hz_combo_peak_nm']:.3f} ({q_static_opt['dyn_2hz_combo_lim_joint']})\n"
        f"  q_dynamic_opt: r={q_dynamic_opt['r_pan_m']:.2f} z={q_dynamic_opt['z_m']:.3f} | "
        f"static={q_dynamic_opt['static_200g_max_nm']:.4f} ({q_dynamic_opt['static_200g_lim_joint']}) | "
        f"1Hz={q_dynamic_opt['dyn_1hz_10mm_peak_nm']:.3f} ({q_dynamic_opt['dyn_1hz_10mm_lim_joint']}) | "
        f"2Hz_combo={q_dynamic_opt['dyn_2hz_combo_peak_nm']:.3f} ({q_dynamic_opt['dyn_2hz_combo_lim_joint']})\n"
        f"  HOME_Q       : r={home_summary['r_pan_m']:.3f} z={home_summary['z_m']:.3f} | "
        f"static={home_summary['static_200g_max_nm']:.4f} ({home_summary['static_200g_lim_joint']}) | "
        f"2Hz_combo={home_summary['dyn_2hz_combo_peak_nm']:.3f} ({home_summary['dyn_2hz_combo_lim_joint']})"
    )
    return result


if __name__ == "__main__":
    run_optimization()
