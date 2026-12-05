"""Configuration and path discovery for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BUNDLED_WEIGHTS_DIR = REPO_ROOT / "rl_v2" / "weights"
DEFAULT_RUNS_ROOT = REPO_ROOT / "runs_local"
DEFAULT_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_cn2_direct_grasp.xml"
DEFAULT_SIM_SCENE_XML = REPO_ROOT / "real2sim" / "assets" / "scene_sim_interactive.xml"
DEFAULT_CN2_CONFIG = REPO_ROOT / "configs" / "cn2_paddle_default.json"
# Calibrated SO-101 REST pose matching physical Leader arm resting on desk (all 5 joints within <=10 deg!)
SIM_REST_Q_DEG: tuple[float, float, float, float, float] = (0.9, -100.5, 94.0, 74.0, 6.0)
SIM_REST_GRIP_PCT: float = 70.0


def default_follower_port() -> str:
    if sys.platform.startswith("linux"):
        return "/dev/ttyACM0"
    if sys.platform == "win32":
        return "COM3"
    return ""


def default_leader_port() -> str:
    if sys.platform.startswith("linux"):
        return "/dev/ttyACM1"
    if sys.platform == "win32":
        return "COM4"
    return ""


def resolve_default_weights_dir() -> Path:
    env_dir = os.environ.get("SO101_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if (DEFAULT_BUNDLED_WEIGHTS_DIR / "controller_v2.pt").is_file():
        return DEFAULT_BUNDLED_WEIGHTS_DIR
    cwd_weights = Path.cwd() / "rl_v2" / "weights"
    if (cwd_weights / "controller_v2.pt").is_file():
        return cwd_weights
    return DEFAULT_BUNDLED_WEIGHTS_DIR


def resolve_default_session_dir(mode: str) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = "real" if mode == "real" else "sim"
    env_runs = os.environ.get("SO101_RUNS_DIR", "").strip()
    root = Path(env_runs).expanduser() if env_runs else DEFAULT_RUNS_ROOT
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
    follower_port: str = field(default_factory=default_follower_port)
    leader_port: str = field(default_factory=default_leader_port)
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
    teleop_max_align_deg: float = 15.0  # Pure FSM default; interactive Start Teleop uses smooth soft-catchup
    teleop_soft_catchup_deg_per_tick: float = 1.2  # <= 36 deg/s smooth leader catch-up (zero snap, zero alignment deadlock)
    action_scale_rad: float = 0.04
    sag_cal_s: float = 0.8  # Static gravity-sag feed-forward calibration inside RL_ARMED
    arm_consec_frames: int = 2  # Bounce-tolerant leaky trigger (2 detections reject 1-frame glare, fast catch on drops)
    lost_drop_frames: int = 8  # Steady-state missed frames (0.27 s) -> immediate HOLD
    catch_window_s: float = 1.2  # Initial post-drop bounce-catching window
    catch_lost_drop_frames: int = 12  # Bounce occlusion grace (0.40 s) during initial catch window
    catch_max_pos_jump_norm: float = 0.22  # Rate-limits single-frame monocular bounce parallax jumps
    max_ball_dist_mm: float = 68.0  # > 68 mm off paddle center -> immediate HOLD
    max_dev_deg: float = 35.0  # Max joint target excursion from q_hold (wrist_flex still hard-clamped [-90, +85])
    max_rl_s: float = 30.0  # Thermal safety cap per continuous run
    auto_stop_at_10s: bool = False  # If True, stop automatically upon reaching 10.0 s PASS
    temp_warn_c: float = 52.0
    temp_stop_c: float = 58.0
    volt_warn_v: float = 4.5
    volt_stop_v: float = 4.2
    cooldown_warn_s: float = 240.0  # 4-min elevated-torque duty-cycle warning

    # Prepare & RL Safety Guardrails (Single Source of Truth)
    rl_min_blade_consec_frames: int = 5
    rl_max_tilt_deg: float = 6.0  # Advisory / legacy run_rl tilt bound
    rl_min_blade_z_mm: float = 140.0
    rl_max_wrist_flex_deg: float = 85.0
    rl_min_voltage_v: float = 4.4
    rl_max_temp_c: float = 55.0
    real_grip_hold_max_pct: float = 45.0
    prepare_auto_rl_hold_s: float = 0.8  # Retained for config compatibility (Prepare -> RL is now explicit via Prepare Complete)
    prepare_max_joint_vel_deg_s: float = 8.0
    rl_auto_rearm_cooldown_s: float = 0.6  # Clean empty-blade settle after smoothly returning to q_prepare_deg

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
