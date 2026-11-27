"""Static gravity torque (`qfrc_bias`) and dynamic inverse dynamics (`mj_inverse`) analysis."""
from __future__ import annotations

import mujoco
import numpy as np

from sim.model import (
    ARM_JOINTS,
    CONTROLLER_MAX_QD_RAD_S,
    VOLTAGE_SPECS,
    estimate_current_a,
)


def utilization_summary(tau_nm: float, metric_kind: str = "peak") -> dict[str, dict[str, float]]:
    """Compute torque utilization ratios across 5V, 4.7V, 7.4V, and 12V limits."""
    val = abs(float(tau_nm))
    out = {}
    for v_name, spec in VOLTAGE_SPECS.items():
        out[v_name] = {
            "continuous_pct": round(100.0 * val / spec.continuous_nm, 2),
            "peak65_pct": round(100.0 * val / spec.peak65_nm, 2),
            "stall_pct": round(100.0 * val / spec.stall_nm, 2),
            "est_current_a": round(estimate_current_a(val, spec), 3),
        }
    return out


def compute_static_torque(m: mujoco.MjModel, d: mujoco.MjData, meta: dict, q: np.ndarray) -> dict:
    """Compute static gravity torques via MuJoCo `qfrc_bias` at zero velocity/acceleration."""
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    d.qacc[:] = 0.0
    d.qpos[meta["q_adr"]] = q
    d.qpos[meta["grip_qadr"]] = 0.0
    mujoco.mj_forward(m, d)

    tau = d.qfrc_bias[meta["v_adr"]].copy()
    abs_tau = np.abs(tau)
    max_idx = int(np.argmax(abs_tau))
    max_tau = float(abs_tau[max_idx])
    per_joint = {}
    for i, name in enumerate(ARM_JOINTS):
        per_joint[name] = {
            "q_rad": float(q[i]),
            "q_deg": float(np.degrees(q[i])),
            "tau_nm": float(tau[i]),
            "abs_tau_nm": float(abs_tau[i]),
            "utilization": utilization_summary(abs_tau[i]),
        }
    return {
        "per_joint": per_joint,
        "tau_vec_nm": [float(x) for x in tau],
        "max_abs_tau_nm": max_tau,
        "limiting_joint": ARM_JOINTS[max_idx],
        "sum_sq_tau_nm2": float(np.sum(tau ** 2)),
        "max_utilization": utilization_summary(max_tau),
        "pass_5v_continuous": bool(max_tau <= VOLTAGE_SPECS["5V"].continuous_nm),
        "pass_5v_peak65": bool(max_tau <= VOLTAGE_SPECS["5V"].peak65_nm),
        "pass_5v_stall": bool(max_tau <= VOLTAGE_SPECS["5V"].stall_nm),
    }


def periodic_derivatives(q_traj: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact periodic central-difference qd and qdd (no boundary transients for periodic motion)."""
    q_next = np.roll(q_traj, -1, axis=0)
    q_prev = np.roll(q_traj, 1, axis=0)
    qd = (q_next - q_prev) / (2.0 * dt)
    qdd = (q_next - 2.0 * q_traj + q_prev) / (dt * dt)
    return qd, qdd


def compute_dynamic_torque(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict,
    q_traj: np.ndarray,
    dt: float,
    periodic: bool = True,
) -> dict:
    """Evaluate `mj_inverse` along a joint trajectory including gravity, inertia, damping, and frictionloss.

    Note: `mj_inverse` solves `M*qdd + C + g - qfrc_passive = qfrc_inverse`, where `qfrc_passive`
    already carries joint damping (`0.60 N·m·s/rad`), and we explicitly add `frictionloss` (`0.052 N·m`)
    opposing velocity (since MuJoCo treats `frictionloss` as a constraint force during forward step and
    puts it in `qfrc_constraint` during `mj_inverse`).
    """
    n_steps = q_traj.shape[0]
    if periodic:
        qd_traj, qdd_traj = periodic_derivatives(q_traj, dt)
    else:
        qd_traj = np.gradient(q_traj, dt, axis=0)
        qdd_traj = np.gradient(qd_traj, dt, axis=0)

    v_adr = meta["v_adr"]
    q_adr = meta["q_adr"]
    tau_hist = np.zeros((n_steps, 5), dtype=np.float64)
    bias_hist = np.zeros((n_steps, 5), dtype=np.float64)
    nodamp_hist = np.zeros((n_steps, 5), dtype=np.float64)

    for k in range(n_steps):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        d.qpos[q_adr] = q_traj[k]
        d.qpos[meta["grip_qadr"]] = 0.0
        d.qvel[v_adr] = qd_traj[k]
        d.qacc[v_adr] = qdd_traj[k]
        mujoco.mj_inverse(m, d)
        # In MuJoCo 3.17, qfrc_inverse = M*qdd + qfrc_bias - qfrc_passive - qfrc_constraint,
        # which already includes viscous damping (0.60 N·m·s/rad) and dry frictionloss (0.052 N·m).
        tau_hist[k] = d.qfrc_inverse[v_adr]
        bias_hist[k] = d.qfrc_bias[v_adr]
        nodamp_hist[k] = d.qfrc_inverse[v_adr] + d.qfrc_passive[v_adr]

    abs_tau = np.abs(tau_hist)
    peak_per_joint = np.max(abs_tau, axis=0)
    rms_per_joint = np.sqrt(np.mean(tau_hist ** 2, axis=0))
    static_per_joint = np.max(np.abs(bias_hist), axis=0)
    qd_peak_per_joint = np.max(np.abs(qd_traj), axis=0)
    qdd_peak_per_joint = np.max(np.abs(qdd_traj), axis=0)

    lim_peak_idx = int(np.argmax(peak_per_joint))
    lim_rms_idx = int(np.argmax(rms_per_joint))
    lim_qd_idx = int(np.argmax(qd_peak_per_joint))

    max_peak = float(peak_per_joint[lim_peak_idx])
    max_rms = float(rms_per_joint[lim_rms_idx])
    max_qd = float(qd_peak_per_joint[lim_qd_idx])
    max_qdd = float(np.max(qdd_peak_per_joint))

    per_joint = {}
    for i, name in enumerate(ARM_JOINTS):
        per_joint[name] = {
            "tau_peak_nm": float(peak_per_joint[i]),
            "tau_rms_nm": float(rms_per_joint[i]),
            "tau_gravity_max_nm": float(static_per_joint[i]),
            "qd_peak_rad_s": float(qd_peak_per_joint[i]),
            "qdd_peak_rad_s2": float(qdd_peak_per_joint[i]),
            "peak_utilization": utilization_summary(peak_per_joint[i]),
            "rms_utilization": utilization_summary(rms_per_joint[i]),
        }

    return {
        "per_joint": per_joint,
        "max_peak_tau_nm": max_peak,
        "limiting_peak_joint": ARM_JOINTS[lim_peak_idx],
        "max_rms_tau_nm": max_rms,
        "limiting_rms_joint": ARM_JOINTS[lim_rms_idx],
        "sum_sq_peak_nm2": float(np.sum(peak_per_joint ** 2)),
        "max_qd_rad_s": max_qd,
        "limiting_qd_joint": ARM_JOINTS[lim_qd_idx],
        "max_qdd_rad_s2": max_qdd,
        "controller_qd_limit_rad_s": CONTROLLER_MAX_QD_RAD_S,
        "exceeds_controller_rate": bool(max_qd > CONTROLLER_MAX_QD_RAD_S),
        "peak_utilization": utilization_summary(max_peak),
        "rms_utilization": utilization_summary(max_rms),
        "feasibility": {
            "5V_continuous": bool(max_rms <= VOLTAGE_SPECS["5V"].continuous_nm and max_peak <= VOLTAGE_SPECS["5V"].continuous_nm),
            "5V_peak65": bool(max_peak <= VOLTAGE_SPECS["5V"].peak65_nm),
            "5V_stall": bool(max_peak <= VOLTAGE_SPECS["5V"].stall_nm),
            "4.7V_continuous": bool(max_rms <= VOLTAGE_SPECS["4.7V"].continuous_nm and max_peak <= VOLTAGE_SPECS["4.7V"].continuous_nm),
            "4.7V_stall": bool(max_peak <= VOLTAGE_SPECS["4.7V"].stall_nm),
            "7.4V_continuous": bool(max_rms <= VOLTAGE_SPECS["7.4V"].continuous_nm and max_peak <= VOLTAGE_SPECS["7.4V"].continuous_nm),
            "7.4V_peak65": bool(max_peak <= VOLTAGE_SPECS["7.4V"].peak65_nm),
            "7.4V_stall": bool(max_peak <= VOLTAGE_SPECS["7.4V"].stall_nm),
            "12V_continuous": bool(max_rms <= VOLTAGE_SPECS["12V"].continuous_nm and max_peak <= VOLTAGE_SPECS["12V"].continuous_nm),
            "12V_peak65": bool(max_peak <= VOLTAGE_SPECS["12V"].peak65_nm),
            "12V_stall": bool(max_peak <= VOLTAGE_SPECS["12V"].stall_nm),
            "controller_30hz_004": bool(max_qd <= CONTROLLER_MAX_QD_RAD_S),
        },
        "tau_hist_nm": tau_hist,
        "qd_hist_rad_s": qd_traj,
    }
