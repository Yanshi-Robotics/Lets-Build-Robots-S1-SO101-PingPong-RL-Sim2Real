#!/usr/bin/env python3
"""M3: End-to-end latency decomposition, 5-grasp pose spread (Grasp-Pose DR),
6-DoF pitched-grasp + wrist-camera silhouette alignment, and top-camera world-tilt check.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from scipy.optimize import minimize

from audit_teleop_data import load_episodes
from video_io import decode_frames_bgr
from vision_white_ball import segment_red_rubber


def _rot_xyz_quat(roll_deg: float, pitch_deg: float, yaw_deg: float) -> np.ndarray:
    """Intrinsic XYZ Euler (deg) -> MuJoCo quaternion [w, x, y, z]."""
    rx, ry, rz = np.deg2rad([roll_deg, pitch_deg, yaw_deg]) / 2.0
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    w = cx * cy * cz - sx * sy * sz
    x = sx * cy * cz + cx * sy * sz
    y = cx * sy * cz - sx * cy * sz
    z = cx * cy * sz + sx * sy * cz
    return np.array([w, x, y, z], dtype=np.float64)


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def build_wrist_align_model(repo: Path, m1: dict) -> mujoco.MjModel:
    """Build lightweight SO-101 + M1 CN-2 CS visual scene for fast wrist-camera silhouette IoU fitting."""
    so101_assets = repo / "balance/assets/so101/assets"
    cn2_dir = repo / "real2sim/assets/cn2_paddle"
    # Base alignment: cn2_paddle (+X butt->tip, +Y left, +Z red rubber normal)
    # mapped into gripper frame (-Z tool axis = butt->tip, +X right, +Y toward wrist camera):
    #   paddle +X -> gripper -Z
    #   paddle +Y -> gripper -X
    #   paddle +Z -> gripper +Y
    # Verify det(R) = det([[0,-1,0],[0,0,1],[-1,0,0]]) = +1!
    xml = f"""<mujoco model="wrist_align">
  <compiler angle="radian"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.8 0.8 0.8" ambient="0.4 0.4 0.4" specular="0.1 0.1 0.1"/>
  </visual>
  <asset>
    <mesh name="wrist_roll_follower" file="{so101_assets}/wrist_roll_follower_so101_v1.stl"/>
    <mesh name="moving_jaw" file="{so101_assets}/moving_jaw_so101_v1.stl"/>
    <mesh name="cn2_wood" file="{cn2_dir}/cn2_wood_core.stl"/>
    <mesh name="cn2_rubber" file="{cn2_dir}/cn2_red_rubber.stl"/>
    <mesh name="cn2_handle" file="{cn2_dir}/cn2_handle.stl"/>
    <material name="jaw_mat" rgba="0.93 0.93 0.93 1"/>
    <material name="wood_mat" rgba="0.86 0.72 0.48 1"/>
    <material name="rubber_mat" rgba="0.95 0.08 0.08 1"/>
    <material name="handle_mat" rgba="0.72 0.56 0.42 1"/>
  </asset>
  <worldbody>
    <light pos="0 0.5 0.5" dir="0 -1 -0.5" diffuse="0.9 0.9 0.9"/>
    <body name="gripper" pos="0 0 0">
      <camera name="wrist" pos="0.0025 0.058 -0.024" mode="fixed" fovy="62" xyaxes="1 0 0 0 0.906 -0.424"/>
      <geom name="jaw_fixed" type="mesh" mesh="wrist_roll_follower" material="jaw_mat" pos="0 -0.00022 0.00095" quat="0 1 0 0"/>
      <body name="jaw_moving" pos="0.0202 0.0188 -0.0234" quat="0.707107 0.707107 0 0">
        <geom name="jaw_mov_g" type="mesh" mesh="moving_jaw" material="jaw_mat" pos="0 0 0.0189" quat="1 0 0 0"/>
      </body>
      <body name="paddle_mount" pos="0 0.005 -0.025" quat="1 0 0 0">
        <geom name="p_wood" type="mesh" mesh="cn2_wood" material="wood_mat"/>
        <geom name="p_rubber" type="mesh" mesh="cn2_rubber" material="rubber_mat"/>
        <geom name="p_handle" type="mesh" mesh="cn2_handle" material="handle_mat"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    return mujoco.MjModel.from_xml_string(xml)


def base_paddle_quat() -> np.ndarray:
    """Rotation mapping cn2_paddle (+X tip, +Y left, +Z rubber) -> gripper (-Z tip, -X left, +Y rubber)."""
    R = np.array(
        [
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.ravel())
    return q


def measure_camera_lag(ep: dict, t0: float, t1: float) -> dict:
    """Cross-correlate joint speed vs wrist image frame-diff speed over [t0, t1]."""
    t = ep["timestamp"]
    a = ep["action"]
    s = ep["state"]
    g_idx = ep["global_frame_index"]
    idxs = np.where((t >= t0) & (t <= t1))[0]
    if len(idxs) < 40 or ep["wrist_video"] is None:
        return {"ok": False}

    frames_map = decode_frames_bgr(ep["wrist_video"], [int(g_idx[i]) for i in idxs])
    # Compute joint velocity norm (deg/s) and wrist image L1 motion signal on upper half (background + paddle motion)
    j_vel_a = np.linalg.norm(np.diff(a[idxs, :5], axis=0), axis=1)
    j_vel_s = np.linalg.norm(np.diff(s[idxs, :5], axis=0), axis=1)

    grays = []
    for i in idxs:
        fr = frames_map.get(int(g_idx[i]))
        if fr is None:
            grays.append(None)
        else:
            grays.append(cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (160, 120), interpolation=cv2.INTER_AREA).astype(np.float32))

    img_diff = np.array(
        [
            float(np.abs(grays[k] - grays[k - 1]).mean()) if (grays[k] is not None and grays[k - 1] is not None) else 0.0
            for k in range(1, len(grays))
        ],
        dtype=np.float64,
    )

    def best_lag(x: np.ndarray, y: np.ndarray, k_min: int = -2, k_max: int = 8) -> tuple[int, float]:
        xn = (x - x.mean()) / max(x.std(), 1e-6)
        yn = (y - y.mean()) / max(y.std(), 1e-6)
        bk, bc = 0, -2.0
        for k in range(k_min, k_max + 1):
            if k >= 0:
                c = float(np.mean(xn[: len(xn) - k] * yn[k:])) if k > 0 else float(np.mean(xn * yn))
            else:
                c = float(np.mean(xn[-k:] * yn[: len(yn) + k]))
            if c > bc:
                bc, bk = c, k
        return bk, bc

    k_as, r_as = best_lag(j_vel_a, j_vel_s, 0, 8)
    k_si, r_si = best_lag(j_vel_s, img_diff, -2, 8)
    k_ai, r_ai = best_lag(j_vel_a, img_diff, 0, 10)
    return {
        "ok": True,
        "action_to_state_frames": k_as,
        "action_to_state_ms": round(k_as * 1000.0 / 30.0, 1),
        "action_to_state_corr": round(r_as, 3),
        "state_to_image_frames": k_si,
        "state_to_image_ms": round(k_si * 1000.0 / 30.0, 1),
        "state_to_image_corr": round(r_si, 3),
        "action_to_image_frames": k_ai,
        "action_to_image_ms": round(k_ai * 1000.0 / 30.0, 1),
        "action_to_image_corr": round(r_ai, 3),
    }


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="M3: Calibrate latency, 5-grasp pose DR, and 6-DoF wrist alignment.")
    ap.add_argument("--m1-json", type=Path, default=repo / "data/paddle_measurements/derived/cn2_m1_asset_summary.json")
    ap.add_argument("--out-json", type=Path, default=repo / "reports/real2sim_v2/m3_latency_and_grasp.json")
    ap.add_argument("--out-overlay", type=Path, default=repo / "reports/real2sim_v2/m3_wrist_grasp_alignment.jpg")
    args = ap.parse_args()

    m1 = json.loads(args.m1_json.read_text(encoding="utf-8"))
    _, eps_b1 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_20261202")
    _, eps_b2 = load_episodes(repo / "data/teleop_calibration/cn2_real2sim_10ep_120s_20261203")
    all_eps = [*eps_b1, *eps_b2]

    # 1. Measure end-to-end latency on active clamped segments of Batch 2 Ep0 & Ep1
    lat_b2_0 = measure_camera_lag(eps_b2[0], 14.0, 47.0)
    lat_b2_1 = measure_camera_lag(eps_b2[1], 32.0, 55.0)
    lat_b1_1 = measure_camera_lag(eps_b1[1], 30.0, 52.0)

    # 2. Extract 1 clean hover wrist frame + 1 top frame per independent grasp (5 independent desktop grasps!)
    grasp_picks = [
        (eps_b1[0], 22.0, "1202_ep0"),
        (eps_b1[1], 40.5, "1202_ep1"),
        (eps_b1[2], 38.0, "1202_ep2"),
        (eps_b2[0], 21.5, "1203_ep0"),
        (eps_b2[1], 41.3, "1203_ep1"),
    ]

    grasp_stats = []
    real_masks = {}
    real_frames = {}
    top_world_tilts = []

    for ep, t_pick, tag in grasp_picks:
        li = int(np.argmin(np.abs(ep["timestamp"] - t_pick)))
        vf = int(ep["global_frame_index"][li])
        w_fr = decode_frames_bgr(ep["wrist_video"], [vf]).get(vf)
        t_fr = decode_frames_bgr(ep["top_video"], [vf]).get(vf)
        assert w_fr is not None, f"Missing wrist frame for {tag}"
        hull_mask, _, binfo = segment_red_rubber(w_fr)
        assert binfo["found"], f"Red rubber not found for {tag}"
        # Use tight raw-red intersection inside hull (removes background snack wrapper bridging on rim!)
        hsv_w = cv2.cvtColor(w_fr, cv2.COLOR_BGR2HSV)
        raw_r = cv2.bitwise_or(
            cv2.inRange(hsv_w, np.array([0, 145, 145], np.uint8), np.array([9, 255, 255], np.uint8)),
            cv2.inRange(hsv_w, np.array([170, 145, 145], np.uint8), np.array([180, 255, 255], np.uint8)),
        )
        raw_r = cv2.morphologyEx(raw_r, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        raw_r = cv2.morphologyEx(raw_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
        n_cc, lbls, st_cc, _ = cv2.connectedComponentsWithStats(raw_r, connectivity=8)
        best_c = 1 + int(np.argmax(st_cc[1:, cv2.CC_STAT_AREA]))
        clean_mask = (lbls == best_c).astype(np.uint8) * 255
        real_masks[tag] = clean_mask > 0
        real_frames[tag] = w_fr

        # Approximate px->mm scale at blade plane: real blade width = 148.4 mm
        px_per_mm = (2.0 * binfo["axes"][0]) / 148.4
        grasp_stats.append(
            {
                "tag": tag,
                "t_s": round(float(ep["timestamp"][li]), 2),
                "blade_center_px": [round(binfo["center"][0], 1), round(binfo["center"][1], 1)],
                "blade_axes_px": [round(binfo["axes"][0], 1), round(binfo["axes"][1], 1)],
                "px_per_mm": round(px_per_mm, 3),
                "top_clipped": binfo["top_clipped"],
            }
        )

        # Offline top-camera world tilt check: real red rubber is ~148.4 x 143.0 mm (aspect ~0.964 when flat)
        if t_fr is not None:
            thull, _, tinfo = segment_red_rubber(t_fr)
            if tinfo["found"]:
                # Fit ellipse to top-camera red rubber contour (exclude handle/background noise)
                cnts, _ = cv2.findContours(thull, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cnt = max(cnts, key=cv2.contourArea)
                if len(cnt) >= 5:
                    _, (ax1, ax2), _ = cv2.fitEllipse(cnt)
                    minor, major = min(ax1, ax2), max(ax1, ax2)
                    ratio = (minor / max(major, 1.0)) / 0.9636
                    est_tilt_deg = math.degrees(math.acos(float(np.clip(ratio, 0.0, 1.0))))
                    top_world_tilts.append({"tag": tag, "minor_major_ratio": round(minor / major, 3), "est_world_tilt_deg": round(est_tilt_deg, 1)})

    # Compute empirical 5-grasp spread in mm
    cxs = np.array([g["blade_center_px"][0] for g in grasp_stats])
    cys = np.array([g["blade_center_px"][1] for g in grasp_stats])
    ppm = float(np.median([g["px_per_mm"] for g in grasp_stats]))
    lateral_spread_mm = float((cxs.max() - cxs.min()) / ppm)
    depth_spread_mm = float((cys.max() - cys.min()) / ppm)
    lateral_std_mm = float(cxs.std() / ppm)
    depth_std_mm = float(cys.std() / ppm)

    # 3. Fit nominal 6-DoF pitched-grasp pose + wrist camera tilt/fovy to maximize red-rubber IoU
    # Target reference: clean zero-lift desktop grasp Batch 2 Ep1 t=41.3s (and cross-check on Ep0 t=21.5s)
    align_m = build_wrist_align_model(repo, m1)
    align_d = mujoco.MjData(align_m)
    pid = align_m.body("paddle_mount").id
    cid = align_m.camera("wrist").id
    q_base = base_paddle_quat()

    # Render at 160x120 during optimization (16x faster!) then verify at full 640x480
    try:
        ren_fast = mujoco.Renderer(align_m, height=120, width=160)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        ren_fast = mujoco.Renderer(align_m, height=120, width=160)

    ref_tag = "1203_ep1"
    target_mask_160 = cv2.resize(real_masks[ref_tag].astype(np.uint8) * 255, (160, 120), interpolation=cv2.INTER_NEAREST) > 127

    def render_red_mask(params: np.ndarray, renderer: mujoco.Renderer) -> tuple[np.ndarray, np.ndarray]:
        # params: [dx, dy, dz, roll_d, pitch_d, yaw_d, cam_y, cam_z, cam_tilt_deg, cam_fovy]
        # Note: positive pitch_d rotates paddle (+X butt->tip, +Z red rubber) UP toward +Y wrist camera!
        dx, dy, dz, roll_d, pitch_d, yaw_d, cam_y, cam_z, cam_tilt_deg, cam_fovy = params
        align_m.body_pos[pid] = np.array([dx, dy, dz], dtype=np.float64)
        q_delta = _rot_xyz_quat(pitch_d, yaw_d, roll_d)
        align_m.body_quat[pid] = _quat_mul(q_delta, q_base)
        th = math.radians(cam_tilt_deg)
        align_m.cam_pos[cid] = np.array([0.0025, cam_y, cam_z], dtype=np.float64)
        align_m.cam_fovy[cid] = float(cam_fovy)
        R_cam = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, math.cos(th), math.sin(th)],
                [0.0, -math.sin(th), math.cos(th)],
            ],
            dtype=np.float64,
        )
        q_cam = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_cam, R_cam.ravel())
        align_m.cam_quat[cid] = q_cam
        mujoco.mj_forward(align_m, align_d)
        renderer.update_scene(align_d, camera="wrist")
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        r1 = cv2.inRange(hsv, np.array([0, 120, 70], np.uint8), np.array([10, 255, 255], np.uint8))
        r2 = cv2.inRange(hsv, np.array([168, 120, 70], np.uint8), np.array([180, 255, 255], np.uint8))
        return (cv2.bitwise_or(r1, r2) > 0), bgr

    # Properly normalized O(1) parameterization with PHYSICAL mid-handle seating & real camera mount bounds
    # (eliminates pinhole scale-depth degeneracy that previously slid the handle butt to jaw tips z=-86.5 mm!).
    # Mid-handle (x=41.35 mm) sits between jaw pads (z_jaw ~ -75 mm) at pitch ~ 25-38 deg -> butt z in [-50, -30] mm.
    bounds = [
        (-0.022, 0.022),  # dx (m): lateral offset in jaws
        (-0.032, 0.008),  # dy (m): butt tucked slightly behind jaw axis as blade pitches UP
        (-0.052, -0.028), # dz (m): physical mid-handle seating (butt tucked inside jaws, NOT floating at jaw tips!)
        (-12.0, 12.0),    # roll_d (deg)
        (12.0, 44.0),     # pitch_d (deg > 0): oblique flat-table grasp pitches blade UP toward +Y wrist camera
        (-12.0, 12.0),    # yaw_d (deg)
        (0.048, 0.088),   # cam_y (m): real physical H65 wrist-camera mount height above gripper axis
        (-0.038, 0.022),  # cam_z (m): real camera mount z along gripper
        (14.0, 46.0),     # cam_tilt_deg
        (60.0, 94.0),     # cam_fovy (wide-angle H65 UVC lens)
    ]
    lo_arr = np.array([b[0] for b in bounds], dtype=np.float64)
    hi_arr = np.array([b[1] for b in bounds], dtype=np.float64)
    span_arr = hi_arr - lo_arr

    def to_phys(u: np.ndarray) -> np.ndarray:
        return lo_arr + np.clip(u, 0.0, 1.0) * span_arr

    def to_unit(p: np.ndarray) -> np.ndarray:
        return (p - lo_arr) / span_arr

    def loss_unit(u: np.ndarray) -> float:
        over = np.maximum(0.0, -u) + np.maximum(0.0, u - 1.0)
        if np.any(over > 0):
            return 1.0 + float(20.0 * np.sum(over**2))
        sim_m, _ = render_red_mask(to_phys(u), ren_fast)
        inter = float(np.sum(sim_m & target_mask_160))
        union = float(np.sum(sim_m | target_mask_160))
        return 1.0 - inter / max(1.0, union)

    best_p = np.array([0.004, -0.015, -0.042, 0.0, 31.0, 0.0, 0.068, -0.012, 26.0, 78.0], dtype=np.float64)
    best_l = 1.0
    for dz0 in (-0.048, -0.040, -0.032):
        for pitch0 in (24.0, 33.0):
            for cy0 in (0.058, 0.076):
                for fovy0 in (72.0, 84.0):
                    p_try = np.array([0.004, -0.015, dz0, 0.0, pitch0, 0.0, cy0, -0.012, 26.0, fovy0], dtype=np.float64)
                    lv = loss_unit(to_unit(p_try))
                    if lv < best_l:
                        best_l, best_p = lv, p_try

    opt1 = minimize(loss_unit, to_unit(best_p), method="Powell", options={"maxiter": 60, "xtol": 2e-3, "ftol": 2e-4})
    opt2 = minimize(loss_unit, opt1.x, method="Nelder-Mead", options={"maxiter": 350, "xatol": 1e-3, "fatol": 1e-4})
    p_opt = to_phys(opt2.x)
    ren_fast.close()

    # Full 640x480 verification on ref_tag AND cross-check across all 5 grasps
    ren_full = mujoco.Renderer(align_m, height=480, width=640)
    sim_mask_full, sim_bgr = render_red_mask(p_opt, ren_full)
    ren_full.close()

    ious = {}
    for tag in [g["tag"] for g in grasp_stats]:
        rm = real_masks[tag]
        inter = float(np.sum(sim_mask_full & rm))
        union = float(np.sum(sim_mask_full | rm))
        ious[tag] = round(inter / max(1.0, union), 4)

    # Save visual 3-panel Sim-vs-Real wrist alignment sheet: Real | MuJoCo Sim | Red-Rubber IoU Overlay
    real_ref = real_frames[ref_tag].copy()
    overlay = cv2.addWeighted(real_ref, 0.55, sim_bgr, 0.45, 0.0)
    cnt_r, _ = cv2.findContours(real_masks[ref_tag].astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt_s, _ = cv2.findContours(sim_mask_full.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnt_r, -1, (0, 255, 100), 2)
    cv2.drawContours(overlay, cnt_s, -1, (255, 230, 0), 2)

    def label_img(im: np.ndarray, txt: str) -> np.ndarray:
        out = cv2.resize(im, (480, 360), interpolation=cv2.INTER_AREA)
        cv2.rectangle(out, (0, 0), (480, 28), (18, 22, 30), -1)
        cv2.putText(out, txt, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 245, 150), 1, cv2.LINE_AA)
        return out

    sheet = np.hstack(
        [
            label_img(real_ref, f"Real Wrist ({ref_tag})"),
            label_img(sim_bgr, f"MuJoCo CN-2 CS Render (fovy={p_opt[9]:.1f} deg)"),
            label_img(overlay, f"Overlay: Green=Real, Cyan=Sim (IoU={ious[ref_tag]:.3f})"),
        ]
    )
    args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_overlay), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    q_final = _quat_mul(_rot_xyz_quat(p_opt[4], p_opt[5], p_opt[3]), q_base)
    R_final = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R_final, q_final)
    R_final = R_final.reshape(3, 3)
    blade_center_paddle = np.array([0.2376 - 0.5 * 0.1430, 0.0, 0.0067], dtype=np.float64)
    blade_center_gripper = p_opt[:3] + R_final @ blade_center_paddle
    com_paddle = np.array(m1["inertia"]["com_m"], dtype=np.float64)
    com_gripper = p_opt[:3] + R_final @ com_paddle

    dr_depth_mm = round(max(2.0 * depth_std_mm, 12.0), 1)
    dr_lateral_mm = round(max(2.0 * lateral_std_mm, 8.0), 1)

    res = {
        "latency_measurements": {
            "batch2_ep0": lat_b2_0,
            "batch2_ep1": lat_b2_1,
            "batch1_ep1": lat_b1_1,
            "recommended_rl_action_to_vision_steps_30hz": [2, 5],
            "recommended_rl_action_to_vision_ms": [67, 167],
        },
        "five_grasp_empirical_spread": {
            "grasps": grasp_stats,
            "median_px_per_mm_at_blade": round(ppm, 3),
            "depth_range_mm": round(depth_spread_mm, 1),
            "depth_std_mm": round(depth_std_mm, 1),
            "lateral_range_mm": round(lateral_spread_mm, 1),
            "lateral_std_mm": round(lateral_std_mm, 1),
            "recommended_grasp_dr": {
                "depth_mm_plus_minus": dr_depth_mm,
                "lateral_mm_plus_minus": dr_lateral_mm,
                "pitch_deg_plus_minus": 8.0,
                "roll_deg_plus_minus": 6.0,
                "yaw_deg_plus_minus": 8.0,
            },
        },
        "fitted_nominal_grasp_in_gripper": {
            "reference_grasp": ref_tag,
            "paddle_origin_pos_m": [round(float(v), 5) for v in p_opt[:3]],
            "paddle_quat_wxyz": [round(float(v), 6) for v in q_final],
            "delta_euler_roll_pitch_yaw_deg": [round(float(p_opt[3]), 2), round(float(p_opt[4]), 2), round(float(p_opt[5]), 2)],
            "blade_center_gripper_mm": [round(float(v * 1000.0), 1) for v in blade_center_gripper],
            "com_gripper_mm": [round(float(v * 1000.0), 1) for v in com_gripper],
        },
        "fitted_wrist_camera": {
            "pos_m": [0.0025, round(float(p_opt[6]), 5), round(float(p_opt[7]), 5)],
            "tilt_deg": round(float(p_opt[8]), 2),
            "fovy_deg": round(float(p_opt[9]), 2),
        },
        "silhouette_iou_by_grasp": ious,
        "reference_iou": ious[ref_tag],
        "pass_iou_ge_0p88": bool(ious[ref_tag] >= 0.88),
        "top_camera_world_tilt_audit": top_world_tilts,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
