"""P3.3: Exact MuJoCo static & dynamic 5V/7.4V/12V comparison of R2-Align136-Solid (46.92 g) vs 90 g vs 200 g."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

POSTURE_ROOT = Path(__file__).resolve().parent.parent
RL_ROOT = POSTURE_ROOT.parent
sys.path.insert(0, str(POSTURE_ROOT))

from sim.model import HOME_Q, PAN_AXIS_X, VOLTAGE_SPECS, load_model
from sim.ik import blade_pose, solve_ik_single
from sim.torque import compute_dynamic_torque, compute_static_torque
from sim.wobble import build_wobble_trajectory


def apply_r2_cad(m, pr: dict) -> None:
    """Apply real R2 CAD mass, CoM (mapped from gripper frame to XML paddle frame), and inertia."""
    pid = m.body("paddle").id
    gid = m.geom("paddle_blade").id
    com_g = np.array(pr["com_gripper_mm"], dtype=np.float64) / 1000.0
    # In posture/models XML (grip_rot=-90 baked into paddle body quat): x_xml=-y_g, y_xml=x_g, z_xml=z_g
    m.body_mass[pid] = float(pr["solid_mass_kg"])
    m.body_ipos[pid] = np.array([-com_g[1], com_g[0], com_g[2]], dtype=np.float64)
    ig = np.array(pr["inertia_com_kg_m2"], dtype=np.float64)
    m.body_inertia[pid] = np.maximum(np.array([ig[1, 1], ig[0, 0], ig[2, 2]]), 1e-6)
    r_m = float(pr["print_bbox_mm"][1]) / 2000.0
    m.geom_size[gid][0] = r_m
    m.geom_size[gid][1] = 0.0020
    m.geom_pos[gid] = np.array([0.0, 0.0110, -0.2150], dtype=np.float64)


def apply_cn2_cs(m, cfg_path: Path | None = None) -> float:
    """Apply YINHE CN-2 CS parameters from configs/cn2_paddle_default.json."""
    p = cfg_path or (RL_ROOT / "configs" / "cn2_paddle_default.json")
    cfg = json.loads(p.read_text(encoding="utf-8"))
    mass_g = float(cfg["mass_g"])
    com_g = np.array(cfg["com_gripper_mm"], dtype=np.float64) / 1000.0
    half_thick_m = float(cfg["blade_total_thickness_mm"]) / 2000.0
    radius_m = float(cfg["blade_width_mm"]) / 2000.0
    blade_z_m = float(cfg["clamped_blade_center_z_mm"]) / 1000.0

    pid = m.body("paddle").id
    gid = m.geom("paddle_blade").id
    m.body_mass[pid] = mass_g / 1000.0
    m.body_ipos[pid] = np.array([-com_g[1], com_g[0], com_g[2]], dtype=np.float64)
    m.body_inertia[pid] = np.array(cfg["inertia_diag_kg_m2"], dtype=np.float64)
    m.geom_size[gid][0] = radius_m
    m.geom_size[gid][1] = half_thick_m
    m.geom_pos[gid] = np.array([0.0, 0.0130 - half_thick_m, blade_z_m], dtype=np.float64)
    return mass_g


def main() -> None:
    audit = json.loads((RL_ROOT / "paddle" / "deliverables" / "cad_audit.json").read_text(encoding="utf-8"))
    best_pose = json.loads((POSTURE_ROOT / "evidence" / "best_pose.json").read_text(encoding="utf-8"))
    q_opt = np.array(best_pose["q_dynamic_opt"]["q_rad"], dtype=np.float64)

    # Solve Q_SAFE_RET (r=0.24 m, z=0.32 m, >= 26.8 deg URDF wrist margin) and Q_HIT_READY (r=0.19 m, z=0.29 m)
    m0, d0, meta0 = load_model("5V", 90)
    sol_safe = solve_ik_single(m0, d0, meta0, np.array([PAN_AXIS_X + 0.24, 0.0, 0.32]), np.array([0.0, 0.0, 1.0]), q_opt, pos_tol_m=1e-10, tilt_tol_deg=1e-7)
    assert sol_safe.success
    q_safe_ret = sol_safe.q
    sol_hit = solve_ik_single(m0, d0, meta0, np.array([PAN_AXIS_X + 0.19, 0.0, 0.29]), np.array([0.0, 0.0, 1.0]), q_opt, pos_tol_m=1e-10, tilt_tol_deg=1e-7)
    assert sol_hit.success
    q_hit = sol_hit.q

    paddles = [
        ("YINHE CN-2 CS (118.0 g)", "cn2", 118.0),
        ("R2-Align120-A1mini (44.4 g)", "cad", audit["presets"]["R2-Align120-A1mini"]),
        ("R2-Align136-Solid (46.9 g)", "cad", audit["presets"]["R2-Align136-Solid"]),
        ("Upstream Baseline (90 g)", "stock", 90),
        ("Commercial Adult (200 g)", "stock", 200),
    ]

    summary = {"q_safe_ret_rad": q_safe_ret.tolist(), "q_opt_rad": q_opt.tolist(), "q_hit_ready_rad": q_hit.tolist(), "paddles": {}}

    for label, kind, val in paddles:
        if kind == "cn2":
            m, d, meta = load_model("5V", 90)
            mass_g = apply_cn2_cs(m)
        elif kind == "cad":
            m, d, meta = load_model("5V", 90)
            apply_r2_cad(m, val)
            mass_g = val["solid_mass_g"]
        else:
            m, d, meta = load_model("5V", int(val))
            mass_g = float(val)

        st_safe = compute_static_torque(m, d, meta, q_safe_ret)
        st_opt = compute_static_torque(m, d, meta, q_opt)
        st_home = compute_static_torque(m, d, meta, HOME_Q)
        st_hit = compute_static_torque(m, d, meta, q_hit)

        # Wobbles at Q_SAFE_RET (primary 5V safe operating pose)
        wobs = {}
        for wname, kw in [
            ("5mm_0.5Hz", dict(amp_z_mm=5.0, freq_z_hz=0.5)),
            ("10mm_0.5Hz", dict(amp_z_mm=10.0, freq_z_hz=0.5)),
            ("10mm_1.0Hz", dict(amp_z_mm=10.0, freq_z_hz=1.0)),
            ("10mm_2Hz_3R", dict(amp_z_mm=10.0, freq_z_hz=2.0, tilt_deg=3.0, freq_tilt_hz=1.0, tilt_axis="x")),
        ]:
            ok, qtr, info = build_wobble_trajectory(m, d, meta, q_safe_ret, **kw)
            assert ok
            res = compute_dynamic_torque(m, d, meta, qtr, dt=info["dt_exact"], periodic=True)
            wobs[wname] = {
                "peak_nm": round(res["max_peak_tau_nm"], 4),
                "rms_nm": round(res["max_rms_tau_nm"], 4),
                "limiting_joint": res["limiting_peak_joint"],
                "pct_5v_cont": round(res["max_rms_tau_nm"] / 0.350 * 100.0, 1),
                "pct_5v_65": round(res["max_peak_tau_nm"] / 0.876 * 100.0, 1),
                "pct_5v_stall": round(res["max_peak_tau_nm"] / 1.348 * 100.0, 1),
            }

        summary["paddles"][label] = {
            "mass_g": round(mass_g, 2),
            "static_q_safe_ret_max_nm": round(st_safe["max_abs_tau_nm"], 4),
            "static_q_safe_ret_joint": st_safe["limiting_joint"],
            "static_q_opt_max_nm": round(st_opt["max_abs_tau_nm"], 4),
            "static_q_opt_joint": st_opt["limiting_joint"],
            "static_q_opt_pct_5v_cont": round(st_opt["max_abs_tau_nm"] / 0.350 * 100.0, 1),
            "static_q_hit_max_nm": round(st_hit["max_abs_tau_nm"], 4),
            "static_home_max_nm": round(st_home["max_abs_tau_nm"], 4),
            "static_home_joint": st_home["limiting_joint"],
            "wobbles": wobs,
        }
        print(
            f"{label:30s} | SAFE_RET={st_safe['max_abs_tau_nm']:.3f} | HOME={st_home['max_abs_tau_nm']:.3f} | "
            f"1Hz/10mm={wobs['10mm_1.0Hz']['peak_nm']:.3f} ({wobs['10mm_1.0Hz']['pct_5v_65']:5.1f}% 5V-65%) | "
            f"2Hz+3R={wobs['10mm_2Hz_3R']['peak_nm']:.3f}"
        )

    out_json = POSTURE_ROOT / "evidence" / "r2_vs_90g_vs_200g.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Plot 4-way 5V comparison chart centering YINHE CN-2 CS (118.0 g) vs 90 g / 200 g / Optional R2 46.9 g
    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 11.0, "figure.dpi": 180})
    fig, ax = plt.subplots(figsize=(11.2, 5.1))
    groups = [
        ("Static Hold\n(Q_SAFE_RET)", lambda p: p["static_q_safe_ret_max_nm"]),
        ("Static Hold\n(Extended HOME)", lambda p: p["static_home_max_nm"]),
        ("5 mm @ 0.5 Hz\n(RMS Thermal)", lambda p: p["wobbles"]["5mm_0.5Hz"]["rms_nm"]),
        ("10 mm @ 0.5 Hz\n(Peak)", lambda p: p["wobbles"]["10mm_0.5Hz"]["peak_nm"]),
        ("10 mm @ 1.0 Hz\n(Peak)", lambda p: p["wobbles"]["10mm_1.0Hz"]["peak_nm"]),
        ("10 mm @ 2 Hz\n+ 3° Roll (Peak)", lambda p: p["wobbles"]["10mm_2Hz_3R"]["peak_nm"]),
    ]
    keys = [
        ("YINHE CN-2 CS (118.0 g)", "#d97706"),
        ("Upstream Bare Wood (90 g)" if "Upstream Bare Wood (90 g)" in summary["paddles"] else "Upstream Baseline (90 g)", "#2563eb"),
        ("Commercial Adult (200 g)", "#dc2626"),
        ("R2-Align136-Solid (46.9 g)", "#059669"),
    ]
    x = np.arange(len(groups))
    w = 0.19
    bbox = dict(facecolor="white", alpha=0.88, edgecolor="none", pad=0.6)
    for idx_k, (kname, col) in enumerate(keys):
        vals = [fn(summary["paddles"][kname]) for _, fn in groups]
        bars = ax.bar(x + (idx_k - 1.5) * w, vals, w, label=kname, color=col)
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, bbox=bbox, zorder=5)

    ax.axhline(0.350, color="#198754", ls="--", lw=1.4, label="5V Continuous Thermal (0.350 N·m)", zorder=2)
    ax.axhline(0.876, color="#fd7e14", ls="-.", lw=1.5, label="5V 65% Dynamic Safe (0.876 N·m)", zorder=2)
    ax.axhline(1.348, color="#6f42c1", ls=":", lw=1.6, label="5V Physical Stall (1.348 N·m)", zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([g[0] for g in groups])
    ax.set_ylim(0, 2.20)
    ax.set_ylabel("Worst-Joint Torque Demand (N·m)")
    ax.set_title("5V Torque Envelope: YINHE CN-2 CS (118 g @ Q_SAFE_RET) vs 90 g / 200 g / Optional R2")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper left", ncol=2, fontsize=7.9, framealpha=0.95)
    fig.tight_layout()
    out_png = POSTURE_ROOT / "figures" / "r2_vs_90g_vs_200g_torque.png"
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_json} and {out_png}")


if __name__ == "__main__":
    main()
