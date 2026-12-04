"""MuJoCo-backed Forward Kinematics & Damped Least-Squares Cartesian Micro-Control for HOLD leveling.

Computes:
  - Live `blade_center` world position (mm) and paddle pitch/roll/tilt relative to world horizontal.
  - Smooth cosine-ramped Cartesian nudges (dx, dy, dz in meters; dpitch, droll in degrees)
    strictly capped at <= 0.35 rad/s and enforcing wrist_flex in [-90, +85] deg.
"""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from rl_v2.env_cn2 import ARM_JOINTS, CN2DirectGraspEnv, GRIPPER_CLAMPED_RAD, SCENE_V2


class CartesianLeveler:
    """Analytical MuJoCo Jacobian IK + FK readout for the 5-DoF SO-101 arm holding CN-2 CS."""

    def __init__(self, scene_xml: Path = SCENE_V2) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.d = mujoco.MjData(self.m)
        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.blade_site = int(self.m.site("blade_center").id)
        self.gripper_site = int(self.m.site("gripperframe").id)
        jids = [self.m.joint(j).id for j in ARM_JOINTS]
        self.q_lo = self.m.jnt_range[jids, 0].copy()
        self.q_hi = self.m.jnt_range[jids, 1].copy()
        self.q_lo[3] = max(self.q_lo[3], math.radians(-90.0))
        self.q_hi[3] = min(self.q_hi[3], math.radians(85.0))

    def gripper_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return world `gripperframe` xyz (mm) and gripper approach pitch/roll (deg) when not holding a paddle."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_deg)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        pos = self.d.site_xpos[self.gripper_site]
        R = self.d.site_xmat[self.gripper_site].reshape(3, 3)
        # gripperframe: x = approach, y = jaw opening normal, z = lateral
        fwd_ax = R[:, 0]
        lat_ax = R[:, 1]
        pitch_deg = math.degrees(math.asin(float(np.clip(fwd_ax[2], -1.0, 1.0))))
        roll_deg = math.degrees(math.asin(float(np.clip(lat_ax[2], -1.0, 1.0))))
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
        }

    def solve_gripper_nudge(
        self,
        q_cur_deg: np.ndarray,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        damping: float = 0.03,
        iters: int = 8,
    ) -> tuple[bool, np.ndarray, str]:
        """Solve a small bounded 3-DoF Cartesian XYZ step on `gripperframe` when ungrasped in HOLD."""
        q_rad = np.deg2rad(np.asarray(q_cur_deg, dtype=np.float64)).copy()
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)

        p_tgt = self.d.site_xpos[self.gripper_site].copy() + np.array([dx_m, dy_m, dz_m], dtype=np.float64)
        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(iters):
            self.d.qpos[self.q_adr] = q_rad
            mujoco.mj_forward(self.m, self.d)
            e_p = p_tgt - self.d.site_xpos[self.gripper_site]
            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.gripper_site)
            Jp = jacp[:, self.v_adr]  # (3, 5)
            A = Jp @ Jp.T + (damping ** 2) * np.eye(3)
            dq = Jp.T @ np.linalg.solve(A, e_p)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - q_cur_deg)))
        if max_delta > 15.0:
            return False, np.asarray(q_cur_deg, dtype=np.float64), f"已拒绝微调：关节跳变 {max_delta:.1f}° > 15°。"
        return True, q_out_deg, f"夹爪末端 XYZ 逆解完成（最大关节步长 {max_delta:.2f}°）。"

    def blade_fk(self, q_deg: np.ndarray) -> dict[str, float]:
        """Return world blade_center xyz (mm) and surface pitch/roll/total tilt (deg)."""
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = np.deg2rad(q_deg)
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)
        pos = self.d.site_xpos[self.blade_site]
        R = self.d.site_xmat[self.blade_site].reshape(3, 3)
        w_ax = R[:, 0]  # butt -> tip
        u_ax = R[:, 1]  # left
        n_ax = R[:, 2]  # outward rubber normal
        # Pitch: how much tip tilts UP (+) or DOWN (-) from horizontal
        pitch_deg = math.degrees(math.asin(float(np.clip(w_ax[2], -1.0, 1.0))))
        # Roll: how much left side tilts UP (+) or DOWN (-) from horizontal
        roll_deg = math.degrees(math.asin(float(np.clip(u_ax[2], -1.0, 1.0))))
        total_tilt_deg = math.degrees(math.acos(float(np.clip(n_ax[2], -1.0, 1.0))))
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "total_tilt_deg": round(total_tilt_deg, 2),
        }

    def solve_nudge(
        self,
        q_cur_deg: np.ndarray,
        dx_m: float = 0.0,
        dy_m: float = 0.0,
        dz_m: float = 0.0,
        dpitch_deg: float = 0.0,
        droll_deg: float = 0.0,
        damping: float = 0.025,
        iters: int = 8,
    ) -> tuple[bool, np.ndarray, str]:
        """Solve a small bounded Cartesian/tilt step around `q_cur_deg` using DLS Jacobian IK."""
        q_rad = np.deg2rad(np.asarray(q_cur_deg, dtype=np.float64)).copy()
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        mujoco.mj_forward(self.m, self.d)

        p0 = self.d.site_xpos[self.blade_site].copy()
        R0 = self.d.site_xmat[self.blade_site].reshape(3, 3).copy()
        p_tgt = p0 + np.array([dx_m, dy_m, dz_m], dtype=np.float64)

        # Target blade normal rotated by small pitch (about blade +Y left) and roll (about blade -X tip)
        w0, u0, n0 = R0[:, 0], R0[:, 1], R0[:, 2]
        dp = math.radians(dpitch_deg)
        dr = math.radians(droll_deg)
        # Small rotation vector in world frame: pitch up rotates about -u0; roll left-up rotates about +w0
        rot_vec = -dp * u0 + dr * w0
        n_tgt = n0 + np.cross(rot_vec, n0)
        n_tgt /= max(np.linalg.norm(n_tgt), 1e-8)

        jacp = np.zeros((3, self.m.nv), dtype=np.float64)
        jacr = np.zeros((3, self.m.nv), dtype=np.float64)
        for _ in range(iters):
            self.d.qpos[self.q_adr] = q_rad
            mujoco.mj_forward(self.m, self.d)
            p_cur = self.d.site_xpos[self.blade_site]
            n_cur = self.d.site_xmat[self.blade_site].reshape(3, 3)[:, 2]
            e_p = p_tgt - p_cur
            # Angular error aligning n_cur -> n_tgt (2-DoF surface tilt expressed via cross product)
            e_r = np.cross(n_cur, n_tgt)

            mujoco.mj_jacSite(self.m, self.d, jacp, jacr, self.blade_site)
            Jp = jacp[:, self.v_adr]  # (3, 5)
            Jr = jacr[:, self.v_adr]  # (3, 5)
            # Project rotational error onto blade tangent plane (u0, w0) -> 5x5 well-conditioned system!
            J_tilt = np.vstack([u0 @ Jr, w0 @ Jr])  # (2, 5)
            e_tilt = np.array([float(u0 @ e_r), float(w0 @ e_r)], dtype=np.float64)

            J = np.vstack([Jp * 4.0, J_tilt])  # Weight 10 mm ~ 0.04 rad (~2.3 deg)
            e = np.concatenate([e_p * 4.0, e_tilt])
            A = J @ J.T + (damping ** 2) * np.eye(5)
            dq = J.T @ np.linalg.solve(A, e)
            q_rad = np.clip(q_rad + dq, self.q_lo, self.q_hi)

        q_out_deg = np.rad2deg(q_rad)
        max_delta = float(np.max(np.abs(q_out_deg - q_cur_deg)))
        if max_delta > 15.0:
            return False, np.asarray(q_cur_deg, dtype=np.float64), f"Rejected nudge: joint jump {max_delta:.1f} deg > 15 deg."
        return True, q_out_deg, f"IK solved (max joint delta {max_delta:.2f} deg)."

    @staticmethod
    def cosine_ramp(
        q_start_deg: np.ndarray,
        q_end_deg: np.ndarray,
        fps: float = 30.0,
        max_speed_rad_s: float = 0.35,
    ) -> list[np.ndarray]:
        """Generate zero-endpoint-velocity cosine ramp capped at <= max_speed_rad_s."""
        q0 = np.asarray(q_start_deg, dtype=np.float64)
        q1 = np.asarray(q_end_deg, dtype=np.float64)
        max_rad = float(np.max(np.abs(np.deg2rad(q1 - q0))))
        if max_rad < 1e-4:
            return [q1.copy()]
        # Peak speed of cosine ramp is (pi/2) * max_rad / T <= max_speed_rad_s
        min_t = (math.pi * 0.5 * max_rad) / max(0.05, max_speed_rad_s)
        n_steps = max(4, int(math.ceil(min_t * fps)))
        pts = []
        for i in range(1, n_steps + 1):
            alpha = 0.5 * (1.0 - math.cos(math.pi * i / n_steps))
            pts.append(q0 + alpha * (q1 - q0))
        return pts
