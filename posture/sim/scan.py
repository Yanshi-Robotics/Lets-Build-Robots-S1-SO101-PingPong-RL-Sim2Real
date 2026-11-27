"""Static workspace scan, wrist torque floor derivation, and maximum paddle mass analysis."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

from sim.ik import blade_pose, solve_ik, solve_ik_single
from sim.model import (
    ARM_JOINTS,
    BASE_PADDLE_COM,
    GRIP_ROT_DEG,
    HOME_Q,
    PAN_AXIS_X,
    POSTURE_ROOT,
    VOLTAGE_SPECS,
    WRIST_TO_GRIPPER_Y,
    generate_standard_variant_manifest,
    load_model,
)
from sim.torque import compute_static_torque

G_ACCEL = 9.81


def run_static_scan() -> dict:
    """Scan reachable horizontal-paddle workspace across 90g / 150g / 200g and record static torques."""
    ev_dir = POSTURE_ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    generate_standard_variant_manifest()

    # Load 5V models for 90g, 150g, 200g (static qfrc_bias depends only on mass/geometry, independent of forcerange)
    models = {mass: load_model("5V", mass, GRIP_ROT_DEG) for mass in (90, 150, 200)}
    m200, d200, meta200 = models[200]

    # Primary dense grid: r in [0.18, 0.32] step 0.01 (15) x z in [0.20, 0.35] step 0.015 (11) = 165 points
    r_vals = np.round(np.arange(0.18, 0.3201, 0.01), 4)
    z_vals = np.round(np.arange(0.20, 0.3501, 0.015), 4)

    rows = []
    feasible_points = []
    warm_by_z: dict[float, np.ndarray] = {}

    for z in z_vals:
        warm = warm_by_z.get(float(z))
        for r in r_vals:
            sol = solve_ik(m200, d200, meta200, float(r), float(z), warm_start=warm, enforce_constraints=True)
            if sol.success:
                warm = sol.q.copy()
                warm_by_z[float(z)] = warm
                stat = {mass: compute_static_torque(*models[mass], sol.q) for mass in (90, 150, 200)}
                entry = {
                    "kind": "grid",
                    "r_pan_m": float(r),
                    "x_world_m": float(PAN_AXIS_X + r),
                    "z_m": float(z),
                    "feasible": True,
                    "reason": "ok",
                    "pos_err_mm": round(sol.pos_err_mm, 4),
                    "tilt_err_deg": round(sol.tilt_err_deg, 4),
                    "min_margin_rad": round(sol.min_margin_rad, 4),
                    "cond_number": round(sol.cond_number, 2),
                    "min_clearance_m": round(sol.min_clearance_m, 4),
                    "q_rad": [round(float(x), 6) for x in sol.q],
                    "static": {str(mass): stat[mass] for mass in (90, 150, 200)},
                }
                feasible_points.append(entry)
            else:
                entry = {
                    "kind": "grid",
                    "r_pan_m": float(r),
                    "x_world_m": float(PAN_AXIS_X + r),
                    "z_m": float(z),
                    "feasible": False,
                    "reason": sol.reason,
                    "pos_err_mm": round(sol.pos_err_mm, 4),
                    "tilt_err_deg": round(sol.tilt_err_deg, 4),
                    "min_margin_rad": round(sol.min_margin_rad, 4),
                    "cond_number": round(sol.cond_number, 2),
                    "min_clearance_m": round(sol.min_clearance_m, 4),
                    "q_rad": [round(float(x), 6) for x in sol.q],
                    "static": None,
                }
            rows.append(entry)

    # Also evaluate HOME_Q and explicit hitting candidate poses
    c_home, n_home = blade_pose(m200, d200, meta200, HOME_Q)
    home_tilt_deg = float(np.degrees(np.arccos(np.clip(n_home[2], -1.0, 1.0))))
    home_sol = solve_ik_single(
        m200, d200, meta200, c_home, np.array([0.0, 0.0, 1.0]), HOME_Q, max_iter=0, enforce_constraints=False
    )
    home_record = {
        "kind": "HOME_Q",
        "r_pan_m": round(float(c_home[0] - PAN_AXIS_X), 5),
        "x_world_m": round(float(c_home[0]), 5),
        "z_m": round(float(c_home[2]), 5),
        "in_search_band": bool(0.18 <= (c_home[0] - PAN_AXIS_X) <= 0.32 and 0.20 <= c_home[2] <= 0.35),
        "tilt_err_deg": round(home_tilt_deg, 4),
        "min_margin_rad": round(home_sol.min_margin_rad, 4),
        "cond_number": round(home_sol.cond_number, 2),
        "min_clearance_m": round(home_sol.min_clearance_m, 4),
        "q_rad": [round(float(x), 6) for x in HOME_Q],
        "static": {str(mass): compute_static_torque(*models[mass], HOME_Q) for mass in (90, 150, 200)},
    }

    # Audit reference grid (9 r x 12 z = 108 pts: r in [0.18, 0.34] step 0.02, z in [0.16, 0.38] step 0.02)
    r_audit = np.round(np.arange(0.18, 0.3401, 0.02), 4)
    z_audit = np.round(np.arange(0.16, 0.3801, 0.02), 4)
    audit_feasible = 0
    for za in z_audit:
        w = None
        for ra in r_audit:
            s = solve_ik(m200, d200, meta200, float(ra), float(za), warm_start=w, enforce_constraints=True)
            if s.success:
                audit_feasible += 1
                w = s.q.copy()

    # Wrist static lower bound analysis across all feasible poses
    wrist_stats = {}
    for mass in (90, 150, 200):
        vals = [p["static"][str(mass)]["per_joint"]["wrist_flex"]["abs_tau_nm"] for p in feasible_points]
        wrist_stats[str(mass)] = {
            "min_nm": round(float(np.min(vals)), 5),
            "median_nm": round(float(np.median(vals)), 5),
            "max_nm": round(float(np.max(vals)), 5),
            "spread_nm": round(float(np.max(vals) - np.min(vals)), 5),
        }

    # Linear fit tau_wrist = tau_distal + m * g * L_com
    masses_kg = np.array([0.090, 0.150, 0.200])
    w_meds = np.array([wrist_stats[str(m)]["median_nm"] for m in (90, 150, 200)])
    slope_nm_per_kg, tau_distal_nm = np.polyfit(masses_kg, w_meds, 1)
    effective_lever_m = float(slope_nm_per_kg / G_ACCEL)
    nominal_lever_m = float(WRIST_TO_GRIPPER_Y + abs(BASE_PADDLE_COM[2]))

    # Max paddle mass permitted by wrist static lower bound at each torque budget
    max_paddle_mass_g = {}
    for label, tau_lim in [
        ("5V_continuous_0.350Nm", VOLTAGE_SPECS["5V"].continuous_nm),
        ("4.7V_continuous_0.331Nm", VOLTAGE_SPECS["4.7V"].continuous_nm),
        ("7.4V_continuous_0.490Nm", VOLTAGE_SPECS["7.4V"].continuous_nm),
        ("5V_peak65_0.876Nm", VOLTAGE_SPECS["5V"].peak65_nm),
        ("12V_continuous_0.980Nm", VOLTAGE_SPECS["12V"].continuous_nm),
        ("5V_stall_1.348Nm", VOLTAGE_SPECS["5V"].stall_nm),
    ]:
        m_g = max(0.0, (tau_lim - float(tau_distal_nm)) / float(slope_nm_per_kg) * 1000.0)
        max_paddle_mass_g[label] = round(m_g, 1)

    # Check static optimum & 2% plateau count for 200g
    feasible_sorted_200 = sorted(feasible_points, key=lambda p: p["static"]["200"]["max_abs_tau_nm"])
    best_static_200 = feasible_sorted_200[0]
    best_tau_200 = best_static_200["static"]["200"]["max_abs_tau_nm"]
    plateau_2pct = [
        {"r_pan_m": p["r_pan_m"], "z_m": p["z_m"], "max_tau_200g_nm": round(p["static"]["200"]["max_abs_tau_nm"], 5)}
        for p in feasible_sorted_200
        if p["static"]["200"]["max_abs_tau_nm"] <= best_tau_200 * 1.02
    ]

    # Write flat CSV `evidence/pose_static.csv`
    csv_path = ev_dir / "pose_static.csv"
    fieldnames = [
        "kind", "r_pan_m", "x_world_m", "z_m", "feasible", "reason",
        "pos_err_mm", "tilt_err_deg", "min_margin_rad", "cond_number", "min_clearance_m",
        *[f"q_{j}" for j in ARM_JOINTS],
        "max_tau_90g_nm", "lim_joint_90g", "wrist_tau_90g_nm",
        "max_tau_150g_nm", "lim_joint_150g", "wrist_tau_150g_nm",
        "max_tau_200g_nm", "lim_joint_200g",
        *[f"tau200_{j}_nm" for j in ARM_JOINTS],
        "sum_sq_200g_nm2",
        "util_200g_5v_cont_pct", "util_200g_5v_p65_pct", "util_200g_5v_stall_pct",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for entry in rows + [home_record]:
            row = {
                "kind": entry["kind"],
                "r_pan_m": entry["r_pan_m"],
                "x_world_m": entry["x_world_m"],
                "z_m": entry["z_m"],
                "feasible": entry.get("feasible", True),
                "reason": entry.get("reason", "ok"),
                "pos_err_mm": entry.get("pos_err_mm", 0.0),
                "tilt_err_deg": entry["tilt_err_deg"],
                "min_margin_rad": entry["min_margin_rad"],
                "cond_number": entry["cond_number"],
                "min_clearance_m": entry["min_clearance_m"],
            }
            for i, j in enumerate(ARM_JOINTS):
                row[f"q_{j}"] = entry["q_rad"][i]
            if entry["static"] is not None:
                s90, s150, s200 = entry["static"]["90"], entry["static"]["150"], entry["static"]["200"]
                row["max_tau_90g_nm"] = round(s90["max_abs_tau_nm"], 5)
                row["lim_joint_90g"] = s90["limiting_joint"]
                row["wrist_tau_90g_nm"] = round(s90["per_joint"]["wrist_flex"]["abs_tau_nm"], 5)
                row["max_tau_150g_nm"] = round(s150["max_abs_tau_nm"], 5)
                row["lim_joint_150g"] = s150["limiting_joint"]
                row["wrist_tau_150g_nm"] = round(s150["per_joint"]["wrist_flex"]["abs_tau_nm"], 5)
                row["max_tau_200g_nm"] = round(s200["max_abs_tau_nm"], 5)
                row["lim_joint_200g"] = s200["limiting_joint"]
                for j in ARM_JOINTS:
                    row[f"tau200_{j}_nm"] = round(s200["per_joint"][j]["abs_tau_nm"], 5)
                row["sum_sq_200g_nm2"] = round(s200["sum_sq_tau_nm2"], 5)
                row["util_200g_5v_cont_pct"] = s200["max_utilization"]["5V"]["continuous_pct"]
                row["util_200g_5v_p65_pct"] = s200["max_utilization"]["5V"]["peak65_pct"]
                row["util_200g_5v_stall_pct"] = s200["max_utilization"]["5V"]["stall_pct"]
            w.writerow(row)

    summary = {
        "r_origin_note": f"Radial distance r measured from shoulder_pan axis at x = {PAN_AXIS_X:.7f} m (y = 0).",
        "grip_rot_deg": GRIP_ROT_DEG,
        "dense_grid": {
            "r_range_m": [float(r_vals[0]), float(r_vals[-1])],
            "z_range_m": [float(z_vals[0]), float(z_vals[-1])],
            "total_points": len(rows),
            "feasible_points": len(feasible_points),
            "feasible_ratio": round(len(feasible_points) / len(rows), 4),
            "feasible_r_span_m": [min(p["r_pan_m"] for p in feasible_points), max(p["r_pan_m"] for p in feasible_points)],
            "feasible_z_span_m": [min(p["z_m"] for p in feasible_points), max(p["z_m"] for p in feasible_points)],
            "cond_range": [
                round(min(p["cond_number"] for p in feasible_points), 2),
                round(max(p["cond_number"] for p in feasible_points), 2),
            ],
        },
        "audit_108_grid_check": {
            "total_points": int(len(r_audit) * len(z_audit)),
            "feasible_points": audit_feasible,
        },
        "wrist_static_floor": {
            "by_mass_g": wrist_stats,
            "distal_fixed_torque_nm": round(float(tau_distal_nm), 5),
            "effective_paddle_lever_m": round(effective_lever_m, 5),
            "nominal_xml_lever_m": round(nominal_lever_m, 5),
            "max_paddle_mass_g_by_limit": max_paddle_mass_g,
            "assumption_note": "90/150/200g paddle mass, CoM (-0.185 m in gripper frame), and clamp point are model assumptions until physically measured.",
        },
        "best_static_200g": best_static_200,
        "static_2pct_plateau_count": len(plateau_2pct),
        "static_2pct_plateau_points": plateau_2pct,
        "home_pose": home_record,
        "feasible_points": feasible_points,
    }
    (ev_dir / "scan_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[scan] dense grid feasible: {len(feasible_points)}/{len(rows)} "
        f"(108-pt audit grid: {audit_feasible}/108); "
        f"wrist floor @90/150/200g = {wrist_stats['90']['median_nm']:.4f} / "
        f"{wrist_stats['150']['median_nm']:.4f} / {wrist_stats['200']['median_nm']:.4f} N·m; "
        f"best static 200g: r={best_static_200['r_pan_m']} z={best_static_200['z_m']} "
        f"max={best_tau_200:.4f} N·m ({best_static_200['static']['200']['limiting_joint']}), "
        f"2% plateau={len(plateau_2pct)} pts"
    )
    return summary


if __name__ == "__main__":
    run_static_scan()
