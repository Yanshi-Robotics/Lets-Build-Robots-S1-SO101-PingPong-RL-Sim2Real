"""Configuration and path discovery for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_M3_DIR = REPO_ROOT.parents[1] / "M3-Trained-Models" / "rl" / "cn2_direct_grasp_v2"
DEFAULT_RUNS_ROOT = (
    REPO_ROOT.parents[1] / "R1-Experiment" / "RL-PingPong-Balance-V2-2026-12-01" / "runs"
)
DEFAULT_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml"
DEFAULT_SIM_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_sim_interactive.xml"
DEFAULT_CN2_CONFIG = REPO_ROOT / "configs" / "cn2_paddle_default.json"
# Calibrated SO-101 REST pose matching physical Leader arm resting on desk (all 5 joints within <=10 deg!)
SIM_REST_Q_DEG: tuple[float, float, float, float, float] = (0.9, -100.5, 94.0, 74.0, 6.0)
SIM_REST_GRIP_PCT: float = 70.0


def resolve_default_weights_dir() -> Path:
    if (DEFAULT_M3_DIR / "controller_v2.pt").exists():
        return DEFAULT_M3_DIR
    local_w = REPO_ROOT / "rl_v2" / "weights"
    if (local_w / "controller_v2.pt").exists():
        return local_w
    return DEFAULT_M3_DIR


def resolve_default_session_dir(mode: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "real" if mode == "real" else "sim"
    root = DEFAULT_RUNS_ROOT if DEFAULT_RUNS_ROOT.parent.exists() else (REPO_ROOT / "runs_local")
    return root / f"{prefix}_{stamp}"


@dataclass
class HarnessConfig:
    mode: str = "sim"  # "sim" | "real"
    dry_run: bool = False  # Real mode only: read-only, torque untouched, zero motor writes
    host: str = "127.0.0.1"
    port: int = 8180
    fps: float = 30.0

    # Frozen RL + Vision artifacts
    weights_dir: Path = field(default_factory=resolve_default_weights_dir)
    mapper_type: str = "poly2"  # "poly2" | "mlp"
    scene_xml: Path = DEFAULT_SCENE_XML
    sim_scene_xml: Path = DEFAULT_SIM_SCENE_XML
    cn2_config: Path = DEFAULT_CN2_CONFIG
    session_dir: Path | None = None

    # Real hardware arguments (used when mode == "real")
    follower_port: str = "/dev/ttyACM0"
    leader_port: str = "/dev/ttyACM1"
    follower_id: str = "so101-follower"
    leader_id: str = "so101-leader"
    follower_calibration_dir: Path | None = None
    leader_calibration_dir: Path | None = None
    cameras_json: Path | None = None
    arm_kp: int = 32
    arm_kd: int = 32
    gripper_kp: int = 16
    gripper_torque_limit: int = 300

    # RL Trigger & Safety Guardrails
    teleop_max_align_deg: float = 15.0  # Refuse TELEOP whenever max|leader - follower| > 15 deg
    action_scale_rad: float = 0.04
    sag_cal_s: float = 1.5  # Static gravity-sag feed-forward calibration inside RL_ARMED
    arm_consec_frames: int = 5  # 5 consecutive white-ball detections -> RL_ACTIVE
    lost_drop_frames: int = 10  # 10 consecutive missed frames (0.33 s) -> immediate HOLD
    max_ball_dist_mm: float = 68.0  # > 68 mm off paddle center -> immediate HOLD
    max_dev_deg: float = 25.0  # Max joint target excursion from q_hold
    max_rl_s: float = 30.0  # Thermal safety cap per continuous run
    auto_stop_at_10s: bool = False  # If True, stop automatically upon reaching 10.0 s PASS
    temp_warn_c: float = 52.0
    temp_stop_c: float = 58.0
    volt_warn_v: float = 4.5
    volt_stop_v: float = 4.2
    cooldown_warn_s: float = 240.0  # 4-min elevated-torque duty-cycle warning

    # Sim sandbox defaults
    sim_start_pose: str = "rest"  # "rest" (default: matches resting physical Leader + free paddle on desk) | "ready"
    sim_dr_scale: float = 0.0
    sim_latency: int = 2
    sim_seed: int = 777001

    @property
    def controller_path(self) -> Path:
        return self.weights_dir / "controller_v2.pt"

    @property
    def poly2_path(self) -> Path:
        return self.weights_dir / "poly2_mapper.json"

    @property
    def mlp_path(self) -> Path:
        return self.weights_dir / "estimator_v2.pt"

    def ensure_session_dir(self) -> Path:
        if self.session_dir is None:
            self.session_dir = resolve_default_session_dir(self.mode)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        return self.session_dir
