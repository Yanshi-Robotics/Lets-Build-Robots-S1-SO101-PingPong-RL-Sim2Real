"""5-DoF level/tilted-paddle inverse kinematics and collision/conditioning checks for SO-101."""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

from sim.model import HOME_Q, PAN_AXIS_X


@dataclass
class IKSolution:
    success: bool
    q: np.ndarray
    pos_err_mm: float
    tilt_err_deg: float
    min_margin_rad: float
    cond_number: float
    n_contacts: int
    min_clearance_m: float
    blade_pos: np.ndarray
    blade_normal: np.ndarray
    reason: str = "ok"


def blade_pose(m: mujoco.MjModel, d: mujoco.MjData, meta: dict, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Forward kinematics returning (blade_center_xyz, blade_normal_unit)."""
    d.qpos[:] = 0.0
    d.qvel[:] = 0.0
    d.qpos[meta["q_adr"]] = q
    d.qpos[meta["grip_qadr"]] = 0.0
    mujoco.mj_forward(m, d)
    c = d.geom_xpos[meta["blade_geom"]].copy()
    n = d.geom_xmat[meta["blade_geom"]].reshape(3, 3)[:, 2].copy()
    return c, n


def blade_jacobian_5x5(m: mujoco.MjModel, d: mujoco.MjData, meta: dict) -> np.ndarray:
    """Exact 5x5 Jacobian mapping arm joint velocities to [dc_x, dc_y, dc_z, dn_x, dn_y]."""
    jacp = np.zeros((3, m.nv), dtype=np.float64)
    jacr = np.zeros((3, m.nv), dtype=np.float64)
    mujoco.mj_jacGeom(m, d, jacp, jacr, meta["blade_geom"])
    v_adr = meta["v_adr"]
    jp = jacp[:, v_adr]  # (3, 5)
    jr = jacr[:, v_adr]  # (3, 5)
    n = d.geom_xmat[meta["blade_geom"]].reshape(3, 3)[:, 2]
    # dn/dq_k = jr[:, k] x n
    jn = np.cross(jr.T, n).T  # (3, 5)
    return np.vstack([jp, jn[:2, :]])


def check_clearance_and_collision(m: mujoco.MjModel, d: mujoco.MjData, meta: dict) -> tuple[int, float]:
    """Check MuJoCo contacts and minimum vertical clearance above floor (excluding base & shoulder)."""
    ncon = int(d.ncon)
    skip_bodies = {0, meta["base_body"], meta["shoulder_body"]}
    min_z = float("inf")
    for gid in range(m.ngeom):
        if gid == meta["floor_geom"]:
            continue
        bid = int(m.geom_bodyid[gid])
        if bid in skip_bodies:
            continue
        if m.geom_group[gid] == 2:
            # Visual meshes have non-bounding geom_xpos; check collision geoms + blade
            continue
        # Conservative lower bound using geom center z minus bounding radius for blade/links
        z = float(d.geom_xpos[gid][2])
        if gid == meta["blade_geom"]:
            # Flat cylinder lying horizontally: half-thickness is size[1] = 0.008 m
            z -= float(m.geom_size[gid][1])
        min_z = min(min_z, z)
    return ncon, min_z


def solve_ik_single(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict,
    target_pos: np.ndarray,
    target_normal: np.ndarray,
    q_init: np.ndarray,
    max_iter: int = 80,
    pos_tol_m: float = 1e-4,
    tilt_tol_deg: float = 0.05,
    enforce_constraints: bool = True,
    min_margin_req: float = 0.10,
    max_cond_req: float = 100.0,
    min_clearance_req: float = 0.015,
) -> IKSolution:
    """Solve 5-DoF IK from a single initial guess using damped least squares (LM)."""
    q_lo, q_hi = meta["q_lo"], meta["q_hi"]
    q = np.clip(np.asarray(q_init, dtype=np.float64).copy(), q_lo + 1e-4, q_hi - 1e-4)
    n_tgt = np.asarray(target_normal, dtype=np.float64)
    n_tgt = n_tgt / np.linalg.norm(n_tgt)
    lam = 1e-4
    w_ori = 0.25  # weight 1 rad orientation ~ 0.25 m position for well-balanced LM step

    for _ in range(max_iter):
        c, n = blade_pose(m, d, meta, q)
        ep = target_pos - c
        # Tangent orientation residual: cross(n, n_tgt) projected onto x, y (for upward-facing normal)
        en_xy = n_tgt[:2] - n[:2]
        pos_err = float(np.linalg.norm(ep))
        dot = float(np.clip(np.dot(n, n_tgt), -1.0, 1.0))
        tilt_deg = float(np.degrees(np.arccos(dot)))

        if pos_err <= pos_tol_m and tilt_deg <= tilt_tol_deg and n[2] > 0.0:
            break

        # If normal is flipped downward, bias wrist_roll by pi to escape inverted basin
        if n[2] < 0.0:
            q[4] = np.clip(q[4] + np.pi if q[4] < 0 else q[4] - np.pi, q_lo[4] + 1e-4, q_hi[4] - 1e-4)
            continue

        J = blade_jacobian_5x5(m, d, meta)
        W = np.diag([1.0, 1.0, 1.0, w_ori, w_ori])
        Jw = W @ J
        ew = W @ np.concatenate([ep, en_xy])

        # Damped least-squares step with backtracking line search
        A = Jw.T @ Jw + lam * np.eye(5)
        try:
            dq = np.linalg.solve(A, Jw.T @ ew)
        except np.linalg.LinAlgError:
            lam *= 10.0
            continue

        step_norm = float(np.linalg.norm(dq))
        if step_norm > 0.35:
            dq *= 0.35 / step_norm

        cost0 = float(np.dot(ew, ew))
        accepted = False
        for alpha in (1.0, 0.5, 0.25, 0.1):
            q_try = np.clip(q + alpha * dq, q_lo + 1e-4, q_hi - 1e-4)
            c_try, n_try = blade_pose(m, d, meta, q_try)
            ew_try = W @ np.concatenate([target_pos - c_try, n_tgt[:2] - n_try[:2]])
            if n_try[2] > 0.0 and float(np.dot(ew_try, ew_try)) < cost0:
                q = q_try
                lam = max(lam * 0.5, 1e-7)
                accepted = True
                break
        if not accepted:
            lam = min(lam * 5.0, 1.0)
            if lam >= 1.0:
                break

    c, n = blade_pose(m, d, meta, q)
    pos_err_mm = float(np.linalg.norm(target_pos - c) * 1000.0)
    dot = float(np.clip(np.dot(n, n_tgt), -1.0, 1.0))
    tilt_err_deg = float(np.degrees(np.arccos(dot)))
    J = blade_jacobian_5x5(m, d, meta)
    sv = np.linalg.svd(J, compute_uv=False)
    cond = float(sv[0] / max(sv[-1], 1e-12))
    min_margin = float(min(np.min(q - q_lo), np.min(q_hi - q)))
    ncon, min_clr = check_clearance_and_collision(m, d, meta)

    reasons = []
    if n[2] <= 0.0:
        reasons.append("inverted_normal")
    if pos_err_mm > 0.5:
        reasons.append(f"pos_err={pos_err_mm:.2f}mm")
    if tilt_err_deg > 0.5:
        reasons.append(f"tilt_err={tilt_err_deg:.2f}deg")
    if enforce_constraints:
        if min_margin < min_margin_req:
            reasons.append(f"margin={min_margin:.3f}rad")
        if cond >= max_cond_req:
            reasons.append(f"cond={cond:.1f}")
        if ncon > 0:
            reasons.append(f"collision={ncon}")
        if min_clr < min_clearance_req:
            reasons.append(f"clearance={min_clr:.3f}m")

    return IKSolution(
        success=(len(reasons) == 0),
        q=q,
        pos_err_mm=pos_err_mm,
        tilt_err_deg=tilt_err_deg,
        min_margin_rad=min_margin,
        cond_number=cond,
        n_contacts=ncon,
        min_clearance_m=min_clr,
        blade_pos=c,
        blade_normal=n,
        reason="ok" if not reasons else "; ".join(reasons),
    )


def default_multistart_seeds(grip_rot_deg: float = -90.0) -> list[np.ndarray]:
    """Diverse initial seeds covering elbow-up, retracted, mid-reach, and high-z branches."""
    wr = -1.52212 - np.deg2rad(grip_rot_deg)
    return [
        np.array([0.0, -0.65, 0.15, 0.50, wr]),
        np.array([0.0, -1.25, -0.10, 1.35, wr]),
        np.array([0.0, -1.45, -0.05, 1.50, wr]),
        np.array([0.0, -1.00, 0.40, 0.60, wr]),
        np.array([0.0, -0.30, 0.80, -0.50, wr]),
        np.array([0.0, -1.10, 0.90, 0.20, wr]),
        np.array([0.0, -0.85, -0.50, 1.35, wr]),
        np.array([0.0, -1.50, 0.50, 1.00, wr]),
    ]


def solve_ik(
    m: mujoco.MjModel,
    d: mujoco.MjData,
    meta: dict,
    r_from_pan: float,
    z: float,
    y: float = 0.0,
    target_normal: np.ndarray | None = None,
    warm_start: np.ndarray | None = None,
    enforce_constraints: bool = True,
) -> IKSolution:
    """Multi-start 5-DoF IK at target (x_pan + r, y, z) and upward blade normal."""
    target_pos = np.array([PAN_AXIS_X + r_from_pan, y, z], dtype=np.float64)
    n_tgt = np.array([0.0, 0.0, 1.0], dtype=np.float64) if target_normal is None else np.asarray(target_normal, dtype=np.float64)

    seeds: list[np.ndarray] = []
    if warm_start is not None:
        seeds.append(np.asarray(warm_start, dtype=np.float64))
    seeds.extend(default_multistart_seeds(meta["grip_rot_deg"]))

    best: IKSolution | None = None
    for idx, q0 in enumerate(seeds):
        sol = solve_ik_single(
            m, d, meta, target_pos, n_tgt, q0, enforce_constraints=enforce_constraints
        )
        if sol.success:
            # If warm_start succeeded directly on continuous branch, return immediately
            if warm_start is not None and idx == 0:
                return sol
            if best is None or not best.success or sol.min_margin_rad > best.min_margin_rad:
                best = sol
        elif best is None or (not best.success and sol.pos_err_mm + sol.tilt_err_deg < best.pos_err_mm + best.tilt_err_deg):
            best = sol
    assert best is not None
    return best
