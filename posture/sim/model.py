"""Model variant generation and hardware torque/voltage baselines for SO-101 + paddle.

Derives 5V / 7.4V / 12V x 90g / 150g / 200g XML variants directly from the vendored
`balance/assets/so101/so101_new_calib_paddle.xml` and records exact SHA-256 hashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

POSTURE_ROOT = Path(__file__).resolve().parent.parent
RL_REPO_ROOT = POSTURE_ROOT.parent
BALANCE_ASSETS = RL_REPO_ROOT / "balance" / "assets" / "so101"
SOURCE_XML = BALANCE_ASSETS / "so101_new_calib_paddle.xml"
SOURCE_MESHDIR = BALANCE_ASSETS / "assets"
VARIANTS_DIR = POSTURE_ROOT / "temp" / "models"

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIP_ROT_DEG = -90.0  # Real clamping: blade edge-on to wrist camera

# Upstream balance env home pose (`sim/env.py:27, 92`)
HOME_Q_GRIP0 = np.array([0.0, -0.65, 0.15, 0.5, -1.52212], dtype=np.float64)
HOME_Q = HOME_Q_GRIP0.copy()
HOME_Q[4] -= np.deg2rad(GRIP_ROT_DEG)

# Upstream shoulder_pan joint origin in world coordinates (`so101_new_calib_paddle.xml:59`)
PAN_AXIS_X = 0.0388353

# Upstream paddle inertial baseline (`so101_new_calib_paddle.xml:143`)
BASE_PADDLE_MASS_KG = 0.090
BASE_PADDLE_COM = np.array([0.0, 0.005, -0.185], dtype=np.float64)
BASE_PADDLE_DIAGINERTIA = np.array([2.5e-4, 4.0e-4, 2.5e-4], dtype=np.float64)
BASE_BLADE_POS = np.array([0.0, 0.005, -0.215], dtype=np.float64)
WRIST_TO_GRIPPER_Y = 0.0611  # `so101_new_calib_paddle.xml:110`

# Upstream controller velocity ceiling (`sim/env.py:64, 94-95`)
CONTROL_HZ = 30.0
ACTION_SCALE_RAD = 0.04
CONTROLLER_MAX_QD_RAD_S = CONTROL_HZ * ACTION_SCALE_RAD  # 1.20 rad/s
PHYSICS_DT = 1.0 / 480.0
N_SUBSTEPS = 16


@dataclass(frozen=True)
class VoltageSpec:
    name: str
    voltage_v: float
    stall_nm: float
    peak65_nm: float
    continuous_nm: float
    continuous_range_nm: tuple[float, float]
    no_load_current_a: float
    stall_current_a: float
    no_load_speed_rad_s: float
    provenance: str


VOLTAGE_SPECS: dict[str, VoltageSpec] = {
    "5V": VoltageSpec(
        name="5V",
        voltage_v=5.0,
        stall_nm=1.348,
        peak65_nm=0.876,
        continuous_nm=0.350,
        continuous_range_nm=(0.33, 0.41),
        no_load_current_a=0.18,
        stall_current_a=1.82,
        no_load_speed_rad_s=3.66,  # 3.66 rad/s * 0.246 m ~= 0.90 m/s blade speed
        provenance="Derived for 7.4V STS3215-C001 on Season 1 5V 4A PSU (0.49 N·m is the 7.4V continuous point, not 5V)",
    ),
    "4.7V": VoltageSpec(
        name="4.7V",
        voltage_v=4.7,
        stall_nm=1.267,
        peak65_nm=0.824,
        continuous_nm=0.331,
        continuous_range_nm=(0.31, 0.39),
        no_load_current_a=0.17,
        stall_current_a=1.71,
        no_load_speed_rad_s=3.44,
        provenance="Derived undervoltage brownout (~6% supply droop under multi-joint load)",
    ),
    "7.4V": VoltageSpec(
        name="7.4V",
        voltage_v=7.4,
        stall_nm=1.910,
        peak65_nm=1.243,
        continuous_nm=0.490,
        continuous_range_nm=(0.47, 0.55),
        no_load_current_a=0.18,
        stall_current_a=2.70,
        no_load_speed_rad_s=5.24,
        provenance="Manufacturer ST-3215-C001 rated @ 7.4V (19.5 kg·cm stall)",
    ),
    "12V": VoltageSpec(
        name="12V",
        voltage_v=12.0,
        stall_nm=2.940,
        peak65_nm=1.910,
        continuous_nm=0.980,
        continuous_range_nm=(0.90, 1.05),
        no_load_current_a=0.20,
        stall_current_a=2.40,
        no_load_speed_rad_s=5.76,
        provenance="Manufacturer STS3215-12V (Seeed Pro kit, 30 kg·cm stall)",
    ),
}


def estimate_current_a(torque_nm: float, spec: VoltageSpec) -> float:
    """Linear brushed-DC torque-to-current estimate bounded at stall current."""
    frac = min(abs(torque_nm) / spec.stall_nm, 1.5)
    return float(spec.no_load_current_a + frac * (spec.stall_current_a - spec.no_load_current_a))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_variant_xml(
    voltage: str = "5V",
    paddle_mass_g: int = 200,
    grip_rot_deg: float = GRIP_ROT_DEG,
    clamp_offset_mm: float = 0.0,
    include_ball: bool = False,
    out_path: Path | None = None,
) -> tuple[Path, str]:
    """Copy upstream XML, adjust forcerange, paddle mass/inertia, grip rotation, and floor.

    Note: 90g / 150g / 200g mass, CoM, and clamp offset are model assumptions until physically measured.
    """
    spec = VOLTAGE_SPECS[voltage]
    tree = ET.parse(SOURCE_XML)
    root = tree.getroot()
    root.set("model", f"so101_paddle_{voltage}_{paddle_mass_g}g")

    # Point meshdir to vendored absolute path so variant XML loads cleanly from anywhere
    compiler = root.find("compiler")
    assert compiler is not None
    compiler.set("meshdir", str(SOURCE_MESHDIR))

    # Add MuJoCo solver option matching scene_balance.xml + env.py timestep
    option = root.find("option")
    if option is None:
        option = ET.Element("option")
        root.insert(0, option)
    option.set("timestep", f"{PHYSICS_DT:.12f}")
    option.set("cone", "elliptic")
    option.set("impratio", "10")

    # Add ground plane matching scene_balance.xml (z = 0)
    worldbody = root.find("worldbody")
    assert worldbody is not None
    floor = ET.Element(
        "geom",
        {
            "name": "floor",
            "type": "plane",
            "pos": "0 0 0",
            "size": "0 0 0.05",
            "rgba": "0.22 0.28 0.34 1",
        },
    )
    worldbody.insert(0, floor)

    if include_ball:
        ball_body = ET.SubElement(worldbody, "body", {"name": "ball", "pos": "0.35 0 0.35"})
        ET.SubElement(ball_body, "freejoint", {"name": "ball_joint"})
        ET.SubElement(
            ball_body,
            "inertial",
            {"pos": "0 0 0", "mass": "0.0027", "diaginertia": "7.2e-7 7.2e-7 7.2e-7"},
        )
        ET.SubElement(
            ball_body,
            "geom",
            {
                "name": "ball_geom",
                "type": "sphere",
                "size": "0.02",
                "rgba": "1 0.5 0.1 1",
                "condim": "4",
                "friction": "0.6 0.005 0.0001",
                "solref": "0.004 1",
            },
        )

    # Rotate paddle body for real clamping angle (-90 deg) and scale mass/inertia + optional clamp shift
    paddle_body = root.find(".//body[@name='paddle']")
    assert paddle_body is not None
    half_rad = math.radians(grip_rot_deg) / 2.0
    paddle_body.set("quat", f"{math.cos(half_rad):.12f} 0 0 {math.sin(half_rad):.12f}")

    dz_m = -clamp_offset_mm * 1e-3  # +offset_mm pushes paddle further out along tool axis (-z)
    scale = (paddle_mass_g / 1000.0) / BASE_PADDLE_MASS_KG
    com = BASE_PADDLE_COM + np.array([0.0, 0.0, dz_m])
    diag_i = BASE_PADDLE_DIAGINERTIA * scale

    inertial = paddle_body.find("inertial")
    assert inertial is not None
    inertial.set("mass", f"{paddle_mass_g / 1000.0:.6f}")
    inertial.set("pos", f"{com[0]:.6f} {com[1]:.6f} {com[2]:.6f}")
    inertial.set("diaginertia", f"{diag_i[0]:.8e} {diag_i[1]:.8e} {diag_i[2]:.8e}")

    blade_geom = paddle_body.find("geom[@name='paddle_blade']")
    assert blade_geom is not None
    blade_pos = BASE_BLADE_POS + np.array([0.0, 0.0, dz_m])
    blade_geom.set("pos", f"{blade_pos[0]:.6f} {blade_pos[1]:.6f} {blade_pos[2]:.6f}")

    # Shift visual meshes consistently if clamp_offset_mm != 0
    if abs(clamp_offset_mm) > 1e-9:
        for g in paddle_body.findall("geom"):
            if g.get("name", "").startswith("paddle_visual_"):
                parts = [float(x) for x in g.get("pos", "0 0 0").split()]
                parts[2] += dz_m
                g.set("pos", f"{parts[0]:.6f} {parts[1]:.6f} {parts[2]:.6f}")

    # Update actuator forcerange explicitly on every actuator (overriding upstream ±3.35)
    frc = f"{-spec.stall_nm:.6f} {spec.stall_nm:.6f}"
    for pos_el in root.findall(".//actuator/position"):
        pos_el.set("forcerange", frc)

    if out_path is None:
        VARIANTS_DIR.mkdir(parents=True, exist_ok=True)
        tag = f"so101_paddle_{voltage}_{paddle_mass_g}g_rot{int(round(grip_rot_deg))}"
        if abs(clamp_offset_mm) > 1e-9:
            tag += f"_dz{clamp_offset_mm:+.1f}mm".replace("+", "p").replace("-", "m")
        if include_ball:
            tag += "_ball"
        out_path = VARIANTS_DIR / f"{tag}.xml"
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)

    xml_bytes = ET.tostring(root, encoding="utf-8", xml_declaration=True)
    out_path.write_bytes(xml_bytes)
    return out_path, sha256_bytes(xml_bytes)


def load_model(
    voltage: str = "5V",
    paddle_mass_g: int = 200,
    grip_rot_deg: float = GRIP_ROT_DEG,
    clamp_offset_mm: float = 0.0,
    include_ball: bool = False,
) -> tuple[mujoco.MjModel, mujoco.MjData, dict]:
    xml_path, digest = build_variant_xml(
        voltage=voltage,
        paddle_mass_g=paddle_mass_g,
        grip_rot_deg=grip_rot_deg,
        clamp_offset_mm=clamp_offset_mm,
        include_ball=include_ball,
    )
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=int)
    v_adr = np.array([m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=int)
    j_ids = np.array([m.joint(j).id for j in ARM_JOINTS], dtype=int)
    act_ids = np.array([m.actuator(j).id for j in ARM_JOINTS], dtype=int)
    grip_qadr = int(m.joint("gripper").qposadr[0])
    grip_act = int(m.actuator("gripper").id)
    meta = {
        "voltage": voltage,
        "paddle_mass_g": paddle_mass_g,
        "grip_rot_deg": grip_rot_deg,
        "clamp_offset_mm": clamp_offset_mm,
        "xml_path": str(xml_path),
        "xml_sha256": digest,
        "source_xml_sha256": sha256_bytes(SOURCE_XML.read_bytes()),
        "q_adr": q_adr,
        "v_adr": v_adr,
        "j_ids": j_ids,
        "act_ids": act_ids,
        "grip_qadr": grip_qadr,
        "grip_act": grip_act,
        "q_lo": m.jnt_range[j_ids, 0].copy(),
        "q_hi": m.jnt_range[j_ids, 1].copy(),
        "blade_geom": int(m.geom("paddle_blade").id),
        "floor_geom": int(m.geom("floor").id),
        "grip_body": int(m.body("gripper").id),
        "base_body": int(m.body("base").id),
        "shoulder_body": int(m.body("shoulder").id),
        "forcerange_arm": m.actuator_forcerange[act_ids].tolist(),
    }
    return m, d, meta


def generate_standard_variant_manifest() -> dict:
    """Build all 3x3 canonical variants (5V/7.4V/12V x 90/150/200g) plus 4.7V and record SHA-256."""
    records = []
    for voltage in ("5V", "4.7V", "7.4V", "12V"):
        for mass_g in (90, 150, 200):
            path, digest = build_variant_xml(voltage=voltage, paddle_mass_g=mass_g, grip_rot_deg=GRIP_ROT_DEG)
            records.append(
                {
                    "voltage": voltage,
                    "paddle_mass_g": mass_g,
                    "grip_rot_deg": GRIP_ROT_DEG,
                    "forcerange_nm": [-VOLTAGE_SPECS[voltage].stall_nm, VOLTAGE_SPECS[voltage].stall_nm],
                    "xml_file": path.name,
                    "sha256": digest,
                    "mass_assumption_note": "Model assumption (unmeasured physical paddle); CoM/inertia scaled from 90g upstream baseline.",
                }
            )
    manifest = {
        "source_xml": "balance/assets/so101/so101_new_calib_paddle.xml",
        "source_xml_sha256": sha256_bytes(SOURCE_XML.read_bytes()),
        "mujoco_version": mujoco.__version__,
        "variants": records,
    }
    ev_dir = POSTURE_ROOT / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    (ev_dir / "model_variants.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest
