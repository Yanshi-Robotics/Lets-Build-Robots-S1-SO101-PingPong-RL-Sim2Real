#!/usr/bin/env python3
"""M5.1: Assemble the complete V2 Real2Sim MuJoCo scene (`scene_cn2_direct_grasp.xml`)
and update `configs/cn2_paddle_default.json` with calibrated M0-M4 parameters.

Strictly read-only with respect to frozen `balance/MANIFEST.json` files: reads base SO-101
STL meshes from `../../balance/assets/so101/assets` without modifying a single byte in `balance/`.
"""
from __future__ import annotations

import argparse
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


def build_v2_scene_xml(
    repo: Path,
    m0: dict,
    m1: dict,
    m2: dict,
    m3: dict,
    out_xml: Path,
) -> Path:
    """Create self-contained scene_cn2_direct_grasp.xml from frozen SO-101 + calibrated M1/M2/M3."""
    base_xml = repo / "balance/assets/so101/so101_new_calib_paddle.xml"
    tree = ET.parse(base_xml)
    root = tree.getroot()
    root.set("model", "so101_cn2_direct_grasp_v2")

    # 1. Update compiler meshdir to point cleanly to frozen SO-101 STLs via relative path
    # out_xml sits at real2sim/assets/scene_cn2_direct_grasp.xml -> 2 levels up is repo root
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", "../../balance/assets/so101/assets")

    # Add simulation option + visual settings at top
    opt = ET.Element("option", {"timestep": "0.0020833333333333333", "gravity": "0 0 -9.81", "integrator": "implicitfast"})
    vis = ET.Element("visual")
    ET.SubElement(vis, "global", {"offwidth": "640", "offheight": "480"})
    ET.SubElement(vis, "headlight", {"diffuse": "0.75 0.75 0.75", "ambient": "0.35 0.35 0.35", "specular": "0.2 0.2 0.2"})
    root.insert(1, opt)
    root.insert(2, vis)

    # 2. Replace old adult MIT paddle meshes/materials with calibrated M1 YINHE CN-2 CS meshes
    asset = root.find("asset")
    assert asset is not None
    for elem in list(asset):
        if elem.attrib.get("name", "").startswith("paddle_"):
            asset.remove(elem)
    # Relative to meshdir (balance/assets/so101/assets -> 4 levels up to repo root)
    cn2_rel = "../../../../real2sim/assets/cn2_paddle"
    for name, fname in [
        ("cn2_wood_core", f"{cn2_rel}/cn2_wood_core.stl"),
        ("cn2_red_rubber", f"{cn2_rel}/cn2_red_rubber.stl"),
        ("cn2_handle", f"{cn2_rel}/cn2_handle.stl"),
        ("cn2_blade_col", f"{cn2_rel}/cn2_blade_col.stl"),
        ("cn2_handle_col", f"{cn2_rel}/cn2_handle_col.stl"),
    ]:
        ET.SubElement(asset, "mesh", {"name": name, "file": fname})
    ET.SubElement(asset, "material", {"name": "cn2_wood_mat", "rgba": "0.86 0.72 0.48 1.0", "roughness": "0.55", "specular": "0.15"})
    ET.SubElement(asset, "material", {"name": "cn2_rubber_mat", "rgba": "0.88 0.12 0.10 1.0", "roughness": "0.45", "specular": "0.25"})
    ET.SubElement(asset, "material", {"name": "cn2_handle_mat", "rgba": "0.72 0.56 0.42 1.0", "roughness": "0.65", "specular": "0.10"})
    ET.SubElement(asset, "texture", {"name": "desk_grid", "type": "2d", "builtin": "checker", "rgb1": "0.14 0.30 0.26", "rgb2": "0.17 0.34 0.29", "width": "256", "height": "256"})
    ET.SubElement(asset, "material", {"name": "desk_mat", "texture": "desk_grid", "texrepeat": "20 20", "reflectance": "0.04"})

    # 3. Update worldbody: add light, cutting-mat desk, top camera, white ping-pong ball, calibrated wrist cam & CN-2 paddle
    wb = root.find("worldbody")
    assert wb is not None
    wb.insert(0, ET.Element("light", {"pos": "0.25 0.0 1.1", "dir": "0 0 -1", "diffuse": "0.85 0.85 0.85"}))
    wb.insert(1, ET.Element("geom", {"name": "desk", "type": "plane", "size": "1.5 1.5 0.01", "material": "desk_mat", "condim": "3"}))
    wb.insert(2, ET.Element("camera", {"name": "top", "pos": "0.26 0.0 0.72", "mode": "fixed", "fovy": "56", "xyaxes": "0 1 0 -1 0 0"}))

    # Find gripper body, update wrist camera & replace paddle body
    gripper = None
    for body in wb.iter("body"):
        if body.attrib.get("name") == "gripper":
            gripper = body
            break
    assert gripper is not None, "gripper body not found in SO-101 XML"

    # Update wrist camera from M3 calibration
    cam_cfg = m3["fitted_wrist_camera"]
    tilt_rad = math.radians(float(cam_cfg["tilt_deg"]))
    xyaxes_str = f"1 0 0 0 {math.cos(tilt_rad):.5f} {-math.sin(tilt_rad):.5f}"
    for cam in gripper.findall("camera"):
        if cam.attrib.get("name") == "wrist":
            cam.set("pos", " ".join(f"{v:.5f}" for v in cam_cfg["pos_m"]))
            cam.set("fovy", f"{float(cam_cfg['fovy_deg']):.2f}")
            cam.set("xyaxes", xyaxes_str)

    # Replace old paddle body with calibrated M1+M3 CN-2 CS paddle body
    for child in list(gripper):
        if child.tag == "body" and child.attrib.get("name") == "paddle":
            gripper.remove(child)

    grasp = m3["fitted_nominal_grasp_in_gripper"]
    inertia = m1["inertia"]
    dims = m1["dims_m"]
    top_z = 0.5 * dims["t_wood_m"] + dims["t_rubber_m"]
    blade_cx = dims["total_length_m"] - 0.5 * dims["red_rubber_length_m"]

    p_body = ET.SubElement(
        gripper,
        "body",
        {
            "name": "paddle",
            "pos": " ".join(f"{v:.5f}" for v in grasp["paddle_origin_pos_m"]),
            "quat": " ".join(f"{v:.6f}" for v in grasp["paddle_quat_wxyz"]),
        },
    )
    ET.SubElement(
        p_body,
        "inertial",
        {
            "pos": " ".join(f"{v:.6f}" for v in inertia["com_m"]),
            "mass": f"{inertia['mass_kg']:.6f}",
            "fullinertia": " ".join(f"{v:.8g}" for v in inertia["fullinertia_kg_m2"]),
        },
    )
    ET.SubElement(p_body, "geom", {"name": "paddle_vis_wood", "type": "mesh", "class": "visual", "mesh": "cn2_wood_core", "material": "cn2_wood_mat", "mass": "0"})
    ET.SubElement(p_body, "geom", {"name": "paddle_vis_rubber", "type": "mesh", "class": "visual", "mesh": "cn2_red_rubber", "material": "cn2_rubber_mat", "mass": "0"})
    ET.SubElement(p_body, "geom", {"name": "paddle_vis_handle", "type": "mesh", "class": "visual", "mesh": "cn2_handle", "material": "cn2_handle_mat", "mass": "0"})
    ET.SubElement(
        p_body,
        "geom",
        {
            "name": "paddle_blade",
            "type": "mesh",
            "class": "collision",
            "mesh": "cn2_blade_col",
            "rgba": "0.90 0.15 0.15 0.45",
            "mass": "0",
            "condim": "4",
            "friction": "0.85 0.008 0.0002",
            "solref": "0.004 1",
        },
    )
    ET.SubElement(
        p_body,
        "geom",
        {
            "name": "paddle_handle_col",
            "type": "mesh",
            "class": "collision",
            "mesh": "cn2_handle_col",
            "rgba": "0.20 0.60 0.90 0.45",
            "mass": "0",
        },
    )
    ET.SubElement(
        p_body,
        "site",
        {
            "name": "blade_center",
            "pos": f"{blade_cx:.5f} 0 {top_z:.5f}",
            "size": "0.006",
            "group": "4",
            "rgba": "1 0.9 0 0.45",
        },
    )

    # Add ITTF 40 mm / 2.7 g hollow white ping-pong ball (I = 2/3 m r^2 = 7.2e-7 kg·m^2)
    ball_body = ET.SubElement(wb, "body", {"name": "ball", "pos": "0.25 0.0 0.35"})
    ET.SubElement(ball_body, "freejoint", {"name": "ball_joint"})
    ET.SubElement(ball_body, "inertial", {"pos": "0 0 0", "mass": "0.0027", "diaginertia": "7.2e-7 7.2e-7 7.2e-7"})
    ET.SubElement(
        ball_body,
        "geom",
        {
            "name": "ball_geom",
            "type": "sphere",
            "size": "0.020",
            "rgba": "0.98 0.98 0.98 1.0",
            "condim": "4",
            "friction": "0.60 0.004 0.0001",
            "solref": "0.004 1",
        },
    )

    # 4. Inject M2 fitted 5 V STS3215 joint damping/frictionloss/armature and actuator kp/kv/forcerange
    fitted = m2["fitted_actuators"]
    for joint in wb.iter("joint"):
        jn = joint.attrib.get("name")
        if jn in fitted:
            p = fitted[jn]
            joint.set("damping", f"{p['damping']:.4f}")
            joint.set("frictionloss", f"{p['frictionloss']:.4f}")
            joint.set("armature", f"{p['armature']:.4f}")
            if jn == "wrist_flex":
                joint.set("range", "-1.658063 1.658063")  # physical ±95 deg URDF limit

    act_el = root.find("actuator")
    assert act_el is not None
    for pos_act in act_el.findall("position"):
        an = pos_act.attrib.get("name")
        if an in fitted:
            p = fitted[an]
            pos_act.set("kp", f"{p['kp']:.4f}")
            pos_act.set("kv", f"{p['kv']:.4f}")
            pos_act.set("forcerange", "-1.348 1.348")
            if an == "wrist_flex":
                pos_act.set("ctrlrange", "-1.570796 1.483530")  # software-protected [-90, +85] deg
        elif an == "gripper":
            pos_act.set("kp", "16.0")
            pos_act.set("kv", "0.5")
            pos_act.set("forcerange", "-0.40 0.40")  # F6 derated Torque_Limit=300 (~30% of 1.348 N·m)

    ET.indent(tree, space="  ")
    out_xml.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out_xml, encoding="utf-8", xml_declaration=True)

    # Compile verification
    m_check = mujoco.MjModel.from_xml_path(str(out_xml))
    d_check = mujoco.MjData(m_check)
    mujoco.mj_forward(m_check, d_check)
    assert abs(float(m_check.body("paddle").mass[0]) - 0.118) < 1e-4
    print(f"[OK] Compiled V2 Real2Sim scene: {out_xml} (nbody={m_check.nbody}, ngeom={m_check.ngeom}, nu={m_check.nu})")
    return out_xml


def solve_q_ready_v2(m: mujoco.MjModel) -> dict:
    """Solve lowest-torque level retracted ready pose (min_margin >= 20 deg, wf <= 74 deg, z >= 0.18 m, ncon = 0)."""
    from scipy.optimize import minimize

    d = mujoco.MjData(m)
    qadr = [m.joint(j).qposadr[0] for j in ARM_JOINTS]
    vadr = [m.joint(j).dofadr[0] for j in ARM_JOINTS]
    jids = [m.joint(j).id for j in ARM_JOINTS]
    grip_qadr = m.joint("gripper").qposadr[0]
    q_lo = np.rad2deg(m.jnt_range[jids, 0])
    q_hi = np.rad2deg(m.jnt_range[jids, 1])

    # Park ball away so ncon only reflects arm-desk/self collisions
    ball_qadr = m.joint("ball_joint").qposadr[0]

    best = None
    for sl in np.linspace(-82.0, -45.0, 20):
        for ef in np.linspace(-10.0, 50.0, 31):
            # Analytic initial wrist_flex estimate from blade pitch at wf=0
            mujoco.mj_resetData(m, d)
            d.qpos[ball_qadr : ball_qadr + 3] = [-0.6, 0.0, 0.05]
            d.qpos[grip_qadr] = 0.22
            d.qpos[qadr] = np.deg2rad([0.0, sl, ef, 0.0, -87.7])
            mujoco.mj_forward(m, d)
            n0 = d.site("blade_center").xmat.reshape(3, 3)[:, 2]
            ang0 = math.degrees(math.atan2(n0[0], n0[2]))
            for sgn in (1.0, -1.0):
                wf = sgn * ang0
                if wf < -70.0 or wf > 74.0:
                    continue
                d.qpos[qadr] = np.deg2rad([0.0, sl, ef, wf, -87.7])
                mujoco.mj_forward(m, d)
                n = d.site("blade_center").xmat.reshape(3, 3)[:, 2]
                tilt = math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0))))
                if tilt > 2.5 or d.ncon > 0:
                    continue
                bc = d.site("blade_center").xpos
                if bc[2] < 0.18 or bc[0] < 0.14:
                    continue
                q_deg = np.array([0.0, sl, ef, wf, -87.7])
                margins = np.minimum(q_deg - q_lo, q_hi - q_deg)
                min_m = float(np.min(margins[1:4]))
                if min_m < 20.0:
                    continue
                tau = np.abs(d.qfrc_bias[vadr])
                peak = float(np.max(tau))
                # Prefer lowest peak torque, breaking ties toward comfortable shoulder (-65 deg) & higher z
                score = peak + 0.0005 * abs(sl + 65.0) - 0.02 * bc[2]
                if best is None or score < best[0]:
                    best = (score, q_deg.copy())

    assert best is not None, "Failed to find valid level Q_READY_V2"
    q_init = best[1]

    def level_obj(x: np.ndarray) -> float:
        d.qpos[ball_qadr : ball_qadr + 3] = [-0.6, 0.0, 0.05]
        d.qpos[grip_qadr] = 0.22
        d.qpos[qadr] = np.deg2rad([0.0, q_init[1], q_init[2], x[0], x[1]])
        mujoco.mj_forward(m, d)
        n = d.site("blade_center").xmat.reshape(3, 3)[:, 2]
        return float(n[0] ** 2 + n[1] ** 2 + (1.0 - n[2]) ** 2)

    opt = minimize(level_obj, [q_init[3], q_init[4]], method="Nelder-Mead", options={"xatol": 1e-3, "fatol": 1e-8})
    q_opt = np.array([0.0, q_init[1], q_init[2], float(opt.x[0]), float(opt.x[1])])
    d.qpos[ball_qadr : ball_qadr + 3] = [-0.6, 0.0, 0.05]
    d.qpos[grip_qadr] = 0.22
    d.qpos[qadr] = np.deg2rad(q_opt)
    mujoco.mj_forward(m, d)
    n = d.site("blade_center").xmat.reshape(3, 3)[:, 2]
    tau = d.qfrc_bias[vadr].copy()
    margins = np.minimum(q_opt - q_lo, q_hi - q_opt)
    bc = d.site("blade_center").xpos.copy()
    return {
        "q_ready_v2_deg": [round(float(v), 2) for v in q_opt],
        "blade_center_world_m": [round(float(v), 4) for v in bc],
        "level_tilt_deg": round(math.degrees(math.acos(float(np.clip(n[2], -1.0, 1.0)))), 3),
        "static_gravity_torque_nm": [round(float(v), 4) for v in tau],
        "peak_static_torque_nm": round(float(np.max(np.abs(tau))), 4),
        "margins_to_limits_deg": [round(float(v), 1) for v in margins],
        "min_arm_margin_deg": round(float(np.min(margins[1:4])), 1),
    }


def update_cn2_config(repo: Path, m0: dict, m1: dict, m2: dict, m3: dict, m4: dict, ready_v2: dict) -> Path:
    """Update configs/cn2_paddle_default.json to v2 schema while keeping eval_cn2_paddle.py keys compatible."""
    grasp = m3["fitted_nominal_grasp_in_gripper"]
    cfg = {
        "schema_version": 2,
        "model": "YINHE CN-2 CS (Children's 5-Ply Wood Short-Handle Penhold, Single-Sided Rubber)",
        "note": "Real2Sim calibrated parameters for YINHE CN-2 CS (118.0 g bare handle) from Steps 1-4 physical measurements and 5 real 30 Hz teleop episodes (P=32, D=32, 5 V STS3215).",
        "calibration_status": "calibrated_static_dynamics_grasp_vision_v2",
        # Backward-compatible keys read by frozen balance/scripts/eval_cn2_paddle.py
        "mass_g": 118.0,
        "blade_width_mm": 148.4,
        "blade_length_mm": 154.9,
        "blade_total_thickness_mm": 9.6,
        "wood_ply_thickness_mm": 5.8,
        "handle_length_mm": 82.7,
        "clamped_blade_center_z_mm": grasp["blade_center_gripper_mm"][2],
        "com_gripper_mm": grasp["com_gripper_mm"],
        "inertia_diag_kg_m2": m1["inertia"]["diag_inertia_kg_m2"],
        # Extended v2 Real2Sim calibration fields
        "paddle_geometry_mm": {
            "total_length_mm": 237.6,
            "red_rubber_length_mm": 143.0,
            "rubber_sponge_thickness_mm": 3.8,
            "handle_width_waist_mm": 24.0,
            "handle_width_butt_mm": 31.8,
            "handle_thickness_mm": 20.8,
            "l_com_from_butt_mm": 138.0,
            "com_in_paddle_frame_m": m1["inertia"]["com_m"],
            "fullinertia_in_paddle_frame_kg_m2": m1["inertia"]["fullinertia_kg_m2"],
        },
        "joint_offsets_deg": m0["offsets_deg"],
        "standard_ready_pose_real_deg": m0["standard_ready_pose_real_deg"],
        "q_ready_v2": ready_v2,
        "actuators_5v_sysid": {
            "servo_pid_registers": {"arm_kp": 32, "arm_kd": 32, "gripper_kp": 16, "gripper_torque_limit": 300},
            "forcerange_5v_stall_nm": 1.348,
            "command_delay_steps_30hz": m2["command_delay_steps_30hz"],
            "held_out_rmse_deg": m2["held_out_overall_rmse_deg"],
            "mean_static_sag_err_deg": m2["mean_static_sag_err_lift_elbow_wf_deg"],
            "joints": m2["fitted_actuators"],
        },
        "direct_grasp_and_camera": {
            "nominal_grasp_in_gripper": grasp,
            "wrist_camera": m3["fitted_wrist_camera"],
            "recommended_grasp_dr": m3["five_grasp_empirical_spread"]["recommended_grasp_dr"],
            "recommended_action_to_vision_steps_30hz": m3["latency_measurements"]["recommended_rl_action_to_vision_steps_30hz"],
            "reference_silhouette_iou": m3["reference_iou"],
        },
        "vision_validation": {
            "blade_detection_rate_pct": m4["overall_blade_detection_rate_pct"],
            "empty_glare_fp_rate_pct": m4["empty_glare_fp_rate_pct"],
            "ball_detected_frames": m4["ball_detected_frames"],
        },
    }
    cfg_path = repo / "configs/cn2_paddle_default.json"
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Updated {cfg_path} | Q_READY_V2={ready_v2['q_ready_v2_deg']} peak_tau={ready_v2['peak_static_torque_nm']} Nm margin={ready_v2['min_arm_margin_deg']} deg")
    return cfg_path


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Assemble V2 Real2Sim scene and update CN-2 config.")
    ap.add_argument("--out-xml", type=Path, default=repo / "real2sim/assets/scene_cn2_direct_grasp.xml")
    args = ap.parse_args()

    m0 = json.loads((repo / "data/paddle_measurements/derived/m0_joint_offsets.json").read_text(encoding="utf-8"))
    m1 = json.loads((repo / "data/paddle_measurements/derived/cn2_m1_asset_summary.json").read_text(encoding="utf-8"))
    m2 = json.loads((repo / "reports/real2sim_v2/m2_sysid_results.json").read_text(encoding="utf-8"))
    m3 = json.loads((repo / "reports/real2sim_v2/m3_latency_and_grasp.json").read_text(encoding="utf-8"))
    m4 = json.loads((repo / "reports/real2sim_v2/m4_vision_validation.json").read_text(encoding="utf-8"))

    out_xml = build_v2_scene_xml(repo, m0, m1, m2, m3, args.out_xml)
    m_check = mujoco.MjModel.from_xml_path(str(out_xml))
    ready_v2 = solve_q_ready_v2(m_check)
    update_cn2_config(repo, m0, m1, m2, m3, m4, ready_v2)


if __name__ == "__main__":
    main()
