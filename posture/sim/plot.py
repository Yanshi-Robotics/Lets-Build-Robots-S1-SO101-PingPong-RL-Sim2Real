"""Generate publication-quality figures for EP61 posture and 200 g torque envelope study."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sim.model import ARM_JOINTS, GRIP_ROT_DEG, HOME_Q, PAN_AXIS_X, POSTURE_ROOT, VOLTAGE_SPECS, load_model
import mujoco

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.8,
    "figure.dpi": 180,
    "savefig.bbox": "tight",
    "axes.grid": True,
    "grid.alpha": 0.28,
})

JOINT_LABELS = ["Shoulder\nPan", "Shoulder\nLift", "Elbow\nFlex", "Wrist\nFlex", "Wrist\nRoll"]


def _link_chain_xz(m, d, meta, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d.qpos[:] = 0.0
    d.qpos[meta["q_adr"]] = q
    d.qpos[meta["grip_qadr"]] = 0.0
    mujoco.mj_forward(m, d)
    body_names = ["base", "shoulder", "upper_arm", "lower_arm", "wrist", "gripper"]
    pts = [d.xpos[m.body(bn).id] for bn in body_names]
    pts.append(d.geom_xpos[meta["blade_geom"]])
    arr = np.array(pts)
    return arr[:, 0] - PAN_AXIS_X, arr[:, 2]


def plot_workspace_and_postures(scan: dict, best: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), gridspec_kw={"width_ratios": [1.25, 1.0]})

    # Left: Workspace heatmap of 2Hz combo peak torque across feasible (r, z)
    ax = axes[0]
    ev = best["all_evaluated_poses"]
    r_u = sorted({p["r_pan_m"] for p in ev})
    z_u = sorted({p["z_m"] for p in ev})
    r_all = np.round(np.arange(0.18, 0.3201, 0.01), 4)
    z_all = np.round(np.arange(0.20, 0.3501, 0.015), 4)
    grid = np.full((len(z_all), len(r_all)), np.nan)
    idx_r = {float(v): i for i, v in enumerate(r_all)}
    idx_z = {float(v): i for i, v in enumerate(z_all)}
    for p in ev:
        if p["r_pan_m"] in idx_r and p["z_m"] in idx_z:
            grid[idx_z[p["z_m"]], idx_r[p["r_pan_m"]]] = p["dyn_2hz_combo_peak_nm"]

    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=[r_all[0] - 0.005, r_all[-1] + 0.005, z_all[0] - 0.0075, z_all[-1] + 0.0075],
        cmap="viridis_r",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("200 g Peak Torque @ 2Hz/10mm + 3°/1Hz (N·m)")

    qs = best["q_static_opt"]
    qd = best["q_dynamic_opt"]
    ax.scatter([qs["r_pan_m"]], [qs["z_m"]], marker="*", s=190, color="#FF4136", edgecolor="white", linewidth=0.9, zorder=5,
               label=f"Static Opt (r={qs['r_pan_m']:.2f}, z={qs['z_m']:.3f})")
    ax.scatter([qd["r_pan_m"]], [qd["z_m"]], marker="D", s=85, color="#FFDC00", edgecolor="black", linewidth=0.9, zorder=6,
               label=f"Dynamic Opt (r={qd['r_pan_m']:.2f}, z={qd['z_m']:.3f})")

    ax.set_xlabel("Horizontal reach r from shoulder_pan axis (m)")
    ax.set_ylabel("Blade center height z above floor (m)")
    ax.set_title("Reachable Level-Blade Workspace (200 g Dynamic Peak)")
    ax.legend(loc="lower right", framealpha=0.92)

    # Right: Side-view arm stick-figure comparison (q_dynamic_opt vs HOME_Q)
    ax2 = axes[1]
    m, d, meta = load_model("5V", 200, GRIP_ROT_DEG)
    x_opt, z_opt = _link_chain_xz(m, d, meta, np.array(qd["q_rad"]))
    x_hom, z_hom = _link_chain_xz(m, d, meta, HOME_Q)

    ax2.plot(x_hom, z_hom, "-o", color="#888888", linewidth=2.4, markersize=5.5, label=f"HOME_Q (r={best['home_pose_comparison']['r_pan_m']:.2f}m, 2Hz={best['home_pose_comparison']['dyn_2hz_combo_peak_nm']:.2f} N·m)")
    ax2.plot(x_opt, z_opt, "-o", color="#0074D9", linewidth=2.8, markersize=6.0, label=f"q*_dynamic (r={qd['r_pan_m']:.2f}m, 2Hz={qd['dyn_2hz_combo_peak_nm']:.2f} N·m)")
    # Draw blade horizontal segments (+/- 8 cm around blade center)
    ax2.plot([x_hom[-1] - 0.08, x_hom[-1] + 0.08], [z_hom[-1], z_hom[-1]], color="#666666", linewidth=4.5, alpha=0.8)
    ax2.plot([x_opt[-1] - 0.08, x_opt[-1] + 0.08], [z_opt[-1], z_opt[-1]], color="#FF4136", linewidth=4.5, alpha=0.95)
    ax2.axhline(0.0, color="black", linewidth=1.2)
    ax2.axvline(0.0, color="#BBBBBB", linestyle="--", linewidth=1.0)
    ax2.set_xlim(-0.10, 0.50)
    ax2.set_ylim(-0.02, 0.42)
    ax2.set_aspect("equal", adjustable="box")
    ax2.set_xlabel("x - x_pan (m)")
    ax2.set_ylabel("Height z (m)")
    ax2.set_title("Side-View Posture: Retracted q* vs. Upstream HOME_Q")
    ax2.legend(loc="upper right", framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(fig_dir / "workspace_and_postures.png")
    plt.close(fig)


def plot_joint_torque_breakdown(scan: dict, best: dict, env: dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    x = np.arange(len(ARM_JOINTS))
    width = 0.19

    # Pull static 90g & 200g at q_dynamic_opt
    m90, d90, meta90 = load_model("5V", 90, GRIP_ROT_DEG)
    m200, d200, meta200 = load_model("5V", 200, GRIP_ROT_DEG)
    from sim.torque import compute_static_torque
    q_dyn = np.array(best["q_dynamic_opt"]["q_rad"])
    s90 = compute_static_torque(m90, d90, meta90, q_dyn)["per_joint"]
    s200 = compute_static_torque(m200, d200, meta200, q_dyn)["per_joint"]

    d1 = env["condition_matrix"]["q_dynamic_opt"]["200"]["vert_10mm_1.0Hz"]["per_joint"]
    d2 = env["condition_matrix"]["q_dynamic_opt"]["200"]["combo_10mm_2Hz_3deg_1Hz"]["per_joint"]
    dh = env["condition_matrix"]["HOME_Q"]["200"]["combo_10mm_2Hz_3deg_1Hz"]["per_joint"]

    vals_s90 = [s90[j]["abs_tau_nm"] for j in ARM_JOINTS]
    vals_s200 = [s200[j]["abs_tau_nm"] for j in ARM_JOINTS]
    vals_d1 = [d1[j]["tau_peak_nm"] for j in ARM_JOINTS]
    vals_d2 = [d2[j]["tau_peak_nm"] for j in ARM_JOINTS]
    vals_dh = [dh[j]["tau_peak_nm"] for j in ARM_JOINTS]

    w = 0.16
    ax.bar(x - 2 * w, vals_s90, w, label="q* Static (90 g)", color="#7FDBFF")
    ax.bar(x - w, vals_s200, w, label="q* Static (200 g)", color="#0074D9")
    ax.bar(x, vals_d1, w, label="q* 1Hz / 10mm (200 g)", color="#FF851B")
    ax.bar(x + w, vals_d2, w, label="q* 2Hz / 10mm + 3° (200 g)", color="#FF4136")
    ax.bar(x + 2 * w, vals_dh, w, label="HOME_Q 2Hz / 10mm + 3° (200 g)", color="#85144B", alpha=0.85)

    # 5V thresholds
    ax.axhline(VOLTAGE_SPECS["5V"].continuous_nm, color="#2ECC40", linestyle="--", linewidth=1.6, label="5V Continuous (0.350 N·m)")
    ax.axhline(VOLTAGE_SPECS["5V"].peak65_nm, color="#FF851B", linestyle="--", linewidth=1.6, label="5V 65% Peak (0.876 N·m)")
    ax.axhline(VOLTAGE_SPECS["5V"].stall_nm, color="#B10DC9", linestyle="-.", linewidth=1.8, label="5V Stall (1.348 N·m)")
    ax.axhline(VOLTAGE_SPECS["12V"].peak65_nm, color="#111111", linestyle=":", linewidth=1.5, label="12V 65% Peak (1.910 N·m)")

    # Annotate key numbers on elbow & wrist
    for offset, vals in [(w, vals_d2), (2 * w, vals_dh)]:
        for i in (2, 3):
            ax.text(x[i] + offset, vals[i] + 0.03, f"{vals[i]:.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.text(x[3] - w, vals_s200[3] + 0.03, f"{vals_s200[3]:.2f}", ha="center", va="bottom", fontsize=7.8, color="#004488")

    ax.set_xticks(x)
    ax.set_xticklabels(JOINT_LABELS)
    ax.set_ylabel("Joint Torque Magnitude (N·m)")
    ax.set_title("Per-Joint Torque Breakdown: Posture Lowers Shoulder/Elbow, Not Wrist Floor or 2 Hz Inertia")
    ax.set_ylim(0, max(max(vals_dh), 2.15) * 1.08)
    ax.legend(ncol=2, loc="upper left", framealpha=0.92, fontsize=8.2)
    fig.tight_layout()
    fig.savefig(fig_dir / "joint_torque_breakdown.png")
    plt.close(fig)


def plot_wobble_envelope(env: dict, fig_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9))
    for ax, mass_str, title_tag in [
        (axes[0], "200", "200 g Real-Paddle Assumption @ q*_dynamic"),
        (axes[1], "90", "90 g Upstream-Sim Baseline @ q*_dynamic"),
    ]:
        data = env["envelopes_by_mass_g"][mass_str]
        amps = np.array(data["amplitudes_mm"])
        freqs = np.array(data["frequencies_hz"])
        Z_tau = np.full((len(amps), len(freqs)), np.nan)
        Z_qd = np.full((len(amps), len(freqs)), np.nan)
        idx_a = {float(v): i for i, v in enumerate(amps)}
        idx_f = {float(v): i for i, v in enumerate(freqs)}
        for g in data["grid"]:
            if g.get("feasible_ik"):
                Z_tau[idx_a[g["amp_mm"]], idx_f[g["freq_hz"]]] = g["max_peak_nm"]
                Z_qd[idx_a[g["amp_mm"]], idx_f[g["freq_hz"]]] = g["max_qd_rad_s"]

        F, A = np.meshgrid(freqs, amps)
        cf = ax.contourf(F, A, Z_tau, levels=np.linspace(0.3, 2.5, 23), cmap="RdYlGn_r", extend="both")
        fig.colorbar(cf, ax=ax, pad=0.02, label="Max Joint Peak Torque (N·m)")

        # Key threshold contours
        cs1 = ax.contour(F, A, Z_tau, levels=[0.876], colors=["#FF851B"], linewidths=2.2, linestyles=["--"])
        ax.clabel(cs1, fmt={0.876: "5V 65% (0.876)"}, fontsize=8.2, inline=True)
        cs2 = ax.contour(F, A, Z_tau, levels=[1.348], colors=["#B10DC9"], linewidths=2.4, linestyles=["-"])
        ax.clabel(cs2, fmt={1.348: "5V Stall (1.348)"}, fontsize=8.2, inline=True)
        cs3 = ax.contour(F, A, Z_tau, levels=[1.910], colors=["#111111"], linewidths=2.0, linestyles=[":"])
        ax.clabel(cs3, fmt={1.910: "12V 65% (1.91)"}, fontsize=8.2, inline=True)

        # Controller action rate contour (1.2 rad/s)
        cs_qd = ax.contour(F, A, Z_qd, levels=[1.20], colors=["#001f3f"], linewidths=2.2, linestyles=["-."])
        ax.clabel(cs_qd, fmt={1.20: "30Hz×0.04 (1.2 rad/s)"}, fontsize=8.0, inline=True)

        # Mark 10mm @ 0.5/1/2 Hz reference points
        for f_pt, lbl in [(0.5, "0.5Hz"), (1.0, "1Hz"), (2.0, "2Hz")]:
            ax.scatter([f_pt], [10.0], color="white", edgecolor="black", s=55, zorder=6)
            ax.annotate(lbl, (f_pt, 10.0), xytext=(4, 5), textcoords="offset points", fontsize=8.0, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, ec="none"))

        ax.set_xlabel("Vertical Wobble Frequency (Hz)")
        ax.set_ylabel("Vertical Amplitude (mm)")
        ax.set_title(title_tag)

    fig.tight_layout()
    fig.savefig(fig_dir / "wobble_envelope_200g.png")
    plt.close(fig)


def plot_voltage_comparison(env: dict, best: dict, fig_dir: Path) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 4.8))
    conds = [
        ("static", "200g\nStatic Hold"),
        ("vert_10mm_0.5Hz", "200g\n10mm @ 0.5Hz"),
        ("vert_10mm_1.0Hz", "200g\n10mm @ 1.0Hz"),
        ("tilt_pitch_3deg_1Hz", "200g\n3° Pitch @ 1Hz"),
        ("combo_10mm_2Hz_3deg_1Hz", "200g\n2Hz/10mm + 3° Roll"),
    ]
    x = np.arange(len(conds))
    w = 0.20

    static_tau = best["q_dynamic_opt"]["static_200g_max_nm"]
    voltages = [("4.7V", "#B10DC9"), ("5V", "#FF4136"), ("7.4V", "#FF851B"), ("12V", "#2ECC40")]
    for idx, (v_name, color) in enumerate(voltages):
        pcts = []
        for cname, _ in conds:
            if cname == "static":
                pcts.append(100.0 * static_tau / VOLTAGE_SPECS[v_name].peak65_nm)
            else:
                pcts.append(env["condition_matrix"]["q_dynamic_opt"]["200"][cname]["peak_utilization"][v_name]["peak65_pct"])
        bars = ax.bar(x + (idx - 1.5) * w, pcts, w, label=f"{v_name} (65% limit = {VOLTAGE_SPECS[v_name].peak65_nm:.3f} N·m)", color=color)
        for b, val in zip(bars, pcts):
            ax.text(b.get_x() + b.get_width() / 2, val + 2.5, f"{val:.0f}%", ha="center", va="bottom", fontsize=7.6)

    ax.axhline(100.0, color="#111111", linestyle="--", linewidth=1.6, label="100% of 65% Peak Budget (Safe Dynamic Ceiling)")
    ax.axhline(100.0 / 0.65, color="#B10DC9", linestyle="-.", linewidth=1.5, label="154% = Physical Stall Torque Limit")

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in conds])
    ax.set_ylabel("Peak Torque Utilization (% of 65% Dynamic Budget)")
    ax.set_title("5V / 4.7V / 7.4V / 12V Comparison @ Same Optimal Posture q*_dynamic (200 g Paddle)")
    ax.set_ylim(0, 225)
    ax.legend(loc="upper left", framealpha=0.92, fontsize=8.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "voltage_comparison.png")
    plt.close(fig)


def run_all_plots() -> None:
    ev_dir = POSTURE_ROOT / "evidence"
    fig_dir = POSTURE_ROOT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    scan = json.loads((ev_dir / "scan_summary.json").read_text(encoding="utf-8"))
    best = json.loads((ev_dir / "best_pose.json").read_text(encoding="utf-8"))
    env = json.loads((ev_dir / "envelope.json").read_text(encoding="utf-8"))

    plot_workspace_and_postures(scan, best, fig_dir)
    plot_joint_torque_breakdown(scan, best, env, fig_dir)
    plot_wobble_envelope(env, fig_dir)
    plot_voltage_comparison(env, best, fig_dir)
    print(f"[plot] wrote 4 figures to {fig_dir}")


if __name__ == "__main__":
    run_all_plots()
