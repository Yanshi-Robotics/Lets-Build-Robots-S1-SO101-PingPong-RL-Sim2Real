"""Unified Sim (MuJoCo Sandbox) & Real (5 V SO-101 LeRobot) backends for the RL Balancing Harness.

Safety & Threading Guarantees:
  - RealBackend owns `follower.bus` / `leader.bus` exclusively inside one 30 Hz thread (`_control_loop`).
  - Heavy MuJoCo 3D digital-twin rendering runs on its own dedicated thread (`_twin_render_loop`)
    so OpenGL/EGL contexts stay thread-affine and NEVER block the 30 Hz motor heartbeat.
  - MP4 & NPZ disk writes run asynchronously inside `AsyncRunRecorder`.
  - Teardown NEVER disables torque mid-air if the arm is elevated; torque-off requires explicit
    hand-supported confirmation (`confirm_torque_off(hand_supported=True)`).
"""
from __future__ import annotations

import json
import math
import os
import stat
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "real2sim") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "real2sim"))

from gripper_guard import (
    ALL_JOINTS,
    ARM_JOINTS as GUARD_ARM_JOINTS,
    ArmSafetyConfig,
    ArmSafetyGuard,
    GripperGuardConfig,
    configure_safe_follower_registers,
)
from vision_white_ball import DetectionResult, detect_white_ball_on_blade, draw_detection_overlay
from rl_v2.env_cn2 import (
    ARM_JOINTS,
    BLADE_RADIUS_M,
    CN2DirectGraspEnv,
    GRIPPER_CLAMPED_RAD,
    load_nominal_ready_q_rad,
)
from rl_v2.estimator_v2 import EstV2Runner, Poly2Mapper, extract_vis_feature, load_estimator_v2
from rl_v2.harness.capabilities import CapabilityInput, CapabilityReport, evaluate_capabilities
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import HarnessConfig, SIM_REST_GRIP_PCT, SIM_REST_Q_DEG
from rl_v2.harness.preflight import auto_discover_calibration_dir, auto_discover_cameras_json
from rl_v2.harness.recorder import AsyncRunRecorder
from rl_v2.harness.retract import System0RetractPlanner
from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput, compute_leader_alignment
from rl_v2.harness.vision_diag import compute_wrist_vision_diag, empty_vision_diag
from rl_v2.ppo_v2 import controller_action_v2, load_controller_v2


def _decode_signed_10bit(raw: int) -> float:
    mag = int(raw) & 0x3FF
    return -float(mag) if (int(raw) & 0x400) else float(mag)


def _encode_jpg(bgr: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return bytes(buf) if ok else b""


def _placeholder_jpg(title: str, subtitle: str = "", w: int = 480, h: int = 360) -> bytes:
    img = np.full((h, w, 3), (244, 246, 249), dtype=np.uint8)
    cv2.putText(img, title, (28, h // 2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (42, 48, 58), 2, cv2.LINE_AA)
    if subtitle:
        cv2.putText(img, subtitle, (28, h // 2 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (110, 120, 136), 1, cv2.LINE_AA)
    return _encode_jpg(img, quality=80)


class _CamGrabber:
    """Non-blocking background OpenCV camera grabber with monotonic timestamps."""

    def __init__(self, spec: dict) -> None:
        src = spec["index_or_path"]
        src = int(src) if str(src).isdigit() else str(src)
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if sys.platform.startswith("linux") else cv2.VideoCapture(src)
        fourcc = spec.get("fourcc", "MJPG")
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(spec.get("width", 640)))
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(spec.get("height", 480)))
        self.cap.set(cv2.CAP_PROP_FPS, int(spec.get("fps", 30)))
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera: {src}")
        self.rotation = int(spec.get("rotation", 0))
        self._stop = False
        self._lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._ts: float = 0.0
        self._opened_at: float = time.perf_counter()
        self._consec_fail: int = 0
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _rotate(self, frame: np.ndarray) -> np.ndarray:
        if self.rotation == 180:
            return cv2.rotate(frame, cv2.ROTATE_180)
        if self.rotation == 90:
            return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        if self.rotation == 270:
            return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
        return frame

    def _loop(self) -> None:
        while not self._stop:
            try:
                ok, f = self.cap.read()
            except Exception:
                ok, f = False, None
            ts = time.perf_counter()
            if ok and f is not None and f.size > 0:
                rf = self._rotate(f)
                with self._lock:
                    self._frame = rf
                    self._ts = ts
                    self._consec_fail = 0
            else:
                with self._lock:
                    self._consec_fail += 1
                # Avoid 100% CPU busy-spin when USB camera is unplugged
                time.sleep(0.02)

    def read_latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._ts

    def read_latest_status(self, stale_timeout_s: float = 0.55) -> tuple[np.ndarray | None, float, float, bool]:
        """Return `(frame_copy, ts, age_s, healthy)` with USB hot-unplug / stale-frame detection."""
        now = time.perf_counter()
        with self._lock:
            has_frame = self._frame is not None and self._ts > 0.0
            if has_frame:
                age_s = max(0.0, now - self._ts)
                healthy = age_s <= float(stale_timeout_s)
                frame = self._frame.copy() if healthy else None
                return frame, self._ts, age_s, healthy
            age_s = max(0.0, now - self._opened_at)
            return None, 0.0, age_s, False

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.2)
        try:
            self.cap.release()
        except Exception:
            pass


class BaseHarnessController:
    """Shared controller orchestration for both SimBackend and RealBackend."""

    def __init__(self, cfg: HarnessConfig) -> None:
        self.cfg = cfg
        self.session_dir = cfg.ensure_session_dir()
        self.ctrl = load_controller_v2(cfg.controller_path)
        self.poly2 = Poly2Mapper.load(cfg.poly2_path) if cfg.poly2_path.exists() else None
        self.est_model = load_estimator_v2(cfg.mlp_path) if cfg.mlp_path.exists() else None
        self.est_runner = EstV2Runner(self.est_model) if self.est_model is not None else None
        if cfg.mapper_type == "poly2" and self.poly2 is None and self.est_runner is not None:
            cfg.mapper_type = "mlp"

        self.leveler = CartesianLeveler(cfg.scene_xml)
        self.recorder = AsyncRunRecorder(self.session_dir, fps=cfg.fps)
        self.fsm = BalanceHarnessFSM(
            cfg=cfg,
            policy_fn=lambda obs34: controller_action_v2(self.ctrl, obs34),
            act_hist=self.ctrl.act_hist,
        )

        self._lock = threading.Lock()
        self._cmd_queue: deque[tuple[str, dict[str, Any]]] = deque()
        self._ramp_queue: deque[np.ndarray] = deque()
        self._stop_evt = threading.Event()
        self.ready_evt = threading.Event()
        self.startup_error: str | None = None

        # Latest encoded JPEG streams (read by HTTP MJPEG endpoints without blocking 30 Hz loop)
        self._jpg_lock = threading.Lock()
        self._jpg_wrist = _placeholder_jpg("Wrist Camera", "Starting stream...")
        self._jpg_mujoco = _placeholder_jpg("MuJoCo 3D Digital Twin", "Starting renderer...")
        self._jpg_top = _placeholder_jpg("Top Camera / Radar", "No top camera attached")

        # Live telemetry snapshot exposed by /api/state
        self._state_lock = threading.Lock()
        self._trail_mm: deque[list[float]] = deque(maxlen=90)
        self._torque_on_since: float | None = None
        self._blade_visible_consec: int = 0
        self._hw_fault: bool = False
        self._hw_fault_msg: str = ""
        self._last_vision_diag: dict[str, Any] = empty_vision_diag()

        # Phase 3/4: 3-step workflow supervisor, explicit Prepare Complete, 2-button RL Mode, E-Stop & System0 Retract
        self._workflow_stage: str = "prepare"  # "prepare" | "rl"
        self._rl_substate: str = ""  # "" | "paused" | "sag_cal" | "armed" | "active" | "returning_prepare" | "safety_locked"
        self._prepare_started: bool = False
        self._rl_policy_enabled: bool = False
        self._q_prepare_deg: np.ndarray | None = None
        self._grip_prepare_pct: float = 15.0
        self._sag_cal_done_for_prepare: bool = False
        self._returning_to_prepare: bool = False
        self._prepare_stable_s: float = 0.0
        self._rl_rearm_clear_s: float = 0.0
        self._rl_safety_locked: bool = False
        self._low_v_consec: int = 0
        self._estop_active: bool = False
        self._estop_return_stage: str = "prepare"
        self._retract = System0RetractPlanner()
        self._retract_torque_off_on_done: bool = False

        self._snapshot: dict[str, Any] = {
            "mode": HarnessMode.IDLE.value,
            "backend": cfg.mode,
            "workflow_stage": "prepare",
            "rl_substate": "",
            "prepare_started": False,
            "rl_policy_enabled": False,
            "can_prepare": False,
            "prepare_blockers": ["系统初始化中"],
            "can_complete_prepare": False,
            "complete_prepare_blockers": ["请先点击 Start Teleop"],
            "can_start_rl_mode": False,
            "can_cancel_rl_mode": False,
            "q_prepare_deg": None,
            "prepare_auto_rl_progress": 0.0,
            "prepare_auto_rl_hold_s": float(cfg.prepare_auto_rl_hold_s),
            "rl_rearm_progress": 0.0,
            "rl_rearm_cooldown_s": float(cfg.rl_auto_rearm_cooldown_s),
            "estop_active": False,
            "estop_return_stage": "prepare",
            "retract_state": self._retract.status_dict(),
            "sim_dragging_ball_3d": False,
            "connected": True,
            "can_disconnect": False,
            "can_select_mode": False,
            "dry_run": cfg.dry_run,
            "mapper_type": cfg.mapper_type,
            "auto_stop_at_10s": cfg.auto_stop_at_10s,
            "torque_enabled": False,
            # Single-source-of-truth capability gating flags & blockers
            "gripper_holding": False,
            "paddle_grasped": False,
            "blade_visible_consec": 0,
            "can_teleop": False,
            "teleop_blockers": ["系统初始化中"],
            "can_cartesian": False,
            "cartesian_allowed": False,
            "cartesian_blockers": ["系统初始化中"],
            "can_level": False,
            "level_blockers": ["系统初始化中"],
            "can_run_rl": False,
            "rl_blockers": ["系统初始化中"],
            "rl_readiness_checks": [],
            "leader_connected": False,
            "leader_source": "virtual",  # "physical" | "virtual"
            "phys_leader_connected": False,
            "phys_leader_port": "",
            "phys_leader_msg": "未连接实体主臂",
            "leader_deg": None,
            "leader_max_diff_deg": None,
            "leader_worst_joint": None,
            "leader_joint_diffs_deg": [],
            "leader_aligned": False,
            "teleop_align_limit_deg": float(cfg.teleop_max_align_deg),
            "leader_status_msg": "未连接主臂",
            "session_dir": str(self.session_dir),
            "event_msg": "Initializing...",
            "q_deg": [0.0] * 5,
            "q_target_deg": [0.0] * 5,
            "grip_pct": 15.0,
            "gripper_locked": False,
            "fk_frame": "gripper",  # "blade" when holding paddle | "gripper" when ungrasped
            "blade_fk": None,
            "gripper_fk": {"x_mm": 0.0, "y_mm": 0.0, "z_mm": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
            "ball_visible": False,
            "blade_visible": False,
            "ball_uw_mm": [0.0, 0.0],
            "ball_vel_mm_s": [0.0, 0.0],
            "dist_mm": 0.0,
            "trail_mm": [],
            "balance_s": 0.0,
            "armed_wait_s": 0.0,
            "sag_cal_progress": 0.0,
            "arm_consec_count": 0,
            "arm_consec_target": cfg.arm_consec_frames,
            "lost_consec_count": 0,
            "lost_drop_target": cfg.lost_drop_frames,
            "passed_10s_live": False,
            "voltage_v": [5.0] * 6,
            "current_ma": [0.0] * 6,
            "load_pct": [0.0] * 6,
            "temp_c": [28.0] * 6,
            "min_voltage_v": 5.0,
            "max_temp_c": 28.0,
            "loop_hz": 30.0,
            "torque_duty_s": 0.0,
            "cooldown_warn": False,
            "safety_alerts": [],
            "vision_diag": empty_vision_diag(),
            "hw_health": {
                "hw_fault": False,
                "fault_msg": "",
                "follower_ok": True,
                "wrist_cam_ok": True,
                "wrist_cam_age_ms": 0.0,
                "top_cam_ok": False,
            },
            "sim_has_ball": False,
            "sim_ball_gt_uw_mm": [0.0, 0.0],
            "sim_paddle_grasped": False,
            "sim_handle_dist_mm": 999.0,
            "sim_grasp_hint": "请切 TELEOP 用主臂移动夹爪到桌面球拍木柄处，合拢夹爪即可抓起球拍",
            "sim_grasp_state": {
                "grasped": False,
                "handle_dist_mm": 999.0,
                "roll_err_deg": 0.0,
                "yaw_err_deg": 0.0,
                "n_dot": 0.0,
                "w_dot": 0.0,
                "wrist_roll_deg": 0.0,
                "orientation_ok": False,
                "status": "far",
                "hint_zh": "请切 TELEOP 用主臂移动夹爪到桌面球拍木柄处，合拢夹爪即可抓起球拍",
            },
            "sim_grasp_tilt_deg": 0.0,
            "sim_torque_cap_nm": 1.348,
        }

    # ---- Thread-Safe Public API for HTTP Server & Tests ----

    def enqueue_command(self, cmd: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        """Queue an operator command and wait briefly (<= 1.5 s) for control-thread acknowledgement."""
        res_holder: dict[str, Any] = {}
        done_evt = threading.Event()
        self._cmd_queue.append((cmd, {"payload": payload or {}, "res": res_holder, "evt": done_evt}))
        if not done_evt.wait(timeout=1.5):
            return {"ok": False, "msg": f"Command '{cmd}' timed out waiting for control loop."}
        return res_holder

    def get_snapshot(self) -> dict[str, Any]:
        with self._state_lock:
            return dict(self._snapshot)

    def get_jpeg(self, stream: str) -> bytes:
        with self._jpg_lock:
            if stream == "wrist":
                return self._jpg_wrist
            if stream == "mujoco":
                return self._jpg_mujoco
            return self._jpg_top

    def list_runs(self) -> list[dict[str, Any]]:
        return self.recorder.list_runs()

    def update_run_note(self, run_id: int, note: str) -> bool:
        return self.recorder.update_note(run_id, note)

    def get_run_telemetry(self, run_id: int) -> dict[str, Any] | None:
        return self.recorder.load_run_telemetry(run_id)

    def get_run_video_path(self, run_id: int, stream: str) -> Path | None:
        return self.recorder.get_run_video_path(run_id, stream)

    def _predict_ball(self, det: DetectionResult) -> tuple[np.ndarray, bool]:
        f5 = extract_vis_feature(det)
        if self.cfg.mapper_type == "poly2" and self.poly2 is not None:
            return self.poly2.predict_one(f5)
        if self.est_runner is not None:
            return self.est_runner.update(f5)
        return np.zeros(2, dtype=np.float64), False

    def _apply_common_command(
        self,
        cmd: str,
        payload: dict[str, Any],
        q_cur_deg: np.ndarray,
        grip_cur_pct: float,
        leader_deg: np.ndarray | None,
        caps: CapabilityReport,
        now_s: float,
        wall_s: float,
    ) -> tuple[bool, str, list[str]]:
        if cmd == "estop":
            self._retract.cancel("紧急停止已触发，中止回 REST 并原地定住")
            self._retract_torque_off_on_done = False
            self._ramp_queue.clear()
            if not self._estop_active:
                self._estop_return_stage = self._workflow_stage
            self._estop_active = True
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            if (not self.cfg.dry_run) and (not self._hw_fault):
                q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
                self.fsm.enter_hold(
                    q_lock,
                    grip_cur_pct,
                    now_s=now_s,
                    wall_s=wall_s,
                    reason="🛑 紧急停止 (E-Stop) · 已原地定住",
                    outcome_if_rl="MANUAL_STOP",
                )
            msg = "🛑 已触发紧急停止：机械臂已原地定住，请选择「恢复运行」或「断开并卸力」。"
            with self._state_lock:
                self._snapshot["estop_active"] = True
                self._snapshot["estop_return_stage"] = self._estop_return_stage
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["retract_state"] = self._retract.status_dict()
                self._snapshot["can_teleop"] = False
                self._snapshot["can_cartesian"] = False
                self._snapshot["cartesian_allowed"] = False
                self._snapshot["can_level"] = False
                self._snapshot["can_run_rl"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "estop_resume":
            if not self._estop_active:
                return True, "当前未处于紧急停止状态。", []
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），无法恢复运行，请先断开检查硬件。"
                return False, m, [m]
            self._estop_active = False
            self._rl_safety_locked = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            checks_by_key = {c.key: c.ok for c in caps.rl_readiness_checks}
            can_resume_rl = (
                self._estop_return_stage == "rl"
                and (not self.cfg.dry_run)
                and self.fsm.mode == HarnessMode.HOLD
                and self.fsm.torque_enabled
                and checks_by_key.get("paddle_grasped", False)
                and checks_by_key.get("blade_visible", False)
                and checks_by_key.get("safe_pose", False)
                and checks_by_key.get("power_thermal", False)
            )
            if can_resume_rl:
                self._workflow_stage = "rl"
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = "paused"
                msg = "▶ 已解除急停并回到 RL 模式（定住不动），可点击「Start RL Mode」重新启动策略。"
            else:
                self._workflow_stage = "prepare"
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = ""
                if self._estop_return_stage == "rl":
                    msg = "▶ 已解除急停：已安全返回 Prepare 模式（HOLD）。"
                else:
                    msg = "▶ 已解除急停，恢复至 Prepare 模式（HOLD）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["estop_active"] = False
                self._snapshot["workflow_stage"] = self._workflow_stage
                self._snapshot["rl_policy_enabled"] = self._rl_policy_enabled
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "return_to_rest":
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，禁止驱动电机回 REST。"
                return False, m, [m]
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），禁止执行回 REST。"
                return False, m, [m]
            is_sim = self.cfg.mode == "sim"
            if (not is_sim) and caps.paddle_grasped and (not bool(payload.get("paddle_removed", False))):
                m = "真机当前仍夹持球拍！请先单手取下球拍并勾选「我已取下球拍」后再执行回 REST。"
                return False, m, [m]
            self._ramp_queue.clear()
            self._estop_active = False
            self._rl_safety_locked = False
            self._prepare_started = False
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._q_prepare_deg = None
            self._sag_cal_done_for_prepare = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_cur_pct,
                now_s=now_s,
                wall_s=wall_s,
                reason="正在执行防刮桌 3 航点平滑回 REST...",
                outcome_if_rl="MANUAL_STOP",
            )
            self._workflow_stage = "prepare"
            self._rl_substate = ""
            is_sim_holding = bool(payload.get("_sim_paddle_grasped", False)) if is_sim else False
            self._retract.start(
                q_cur_deg,
                grip_cur_pct,
                is_sim_holding_paddle=is_sim_holding,
                open_gripper_first=(not is_sim),
            )
            self._retract_torque_off_on_done = (not is_sim) and bool(payload.get("torque_off_on_done", True))
            msg = "🏠 已启动防刮桌 3 航点平滑回 REST 位姿（可随时按紧急停止中止）..."
            with self._state_lock:
                self._snapshot["workflow_stage"] = "prepare"
                self._snapshot["prepare_started"] = False
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = ""
                self._snapshot["q_prepare_deg"] = None
                self._snapshot["estop_active"] = False
                self._snapshot["retract_state"] = self._retract.status_dict()
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "complete_prepare":
            if not caps.can_complete_prepare:
                return (
                    False,
                    "无法完成 Prepare：" + "；".join(caps.complete_prepare_blockers),
                    list(caps.complete_prepare_blockers),
                )
            self._ramp_queue.clear()
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_cur_pct,
                now_s=now_s,
                wall_s=wall_s,
                reason="Prepare Complete · 已锁定当前姿态并进入 RL Mode",
            )
            if self._torque_on_since is None:
                self._torque_on_since = now_s
            self._q_prepare_deg = q_lock.copy()
            self._grip_prepare_pct = float(grip_cur_pct)
            self._sag_cal_done_for_prepare = False
            self._workflow_stage = "rl"
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._rl_safety_locked = False
            self._rl_substate = "paused"
            self._rl_rearm_clear_s = 0.0
            msg = "✓ Prepare 已完成！已锁定当前姿态进入 RL Mode（定住不动），点击「Start RL Mode」启动策略。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["workflow_stage"] = "rl"
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = "paused"
                self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_teleop"] = False
                self._snapshot["can_cartesian"] = False
                self._snapshot["cartesian_allowed"] = False
                self._snapshot["can_level"] = False
                self._snapshot["can_start_rl_mode"] = True
                self._snapshot["can_cancel_rl_mode"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "start_rl_mode":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode，请先在 Prepare Mode 点击「Prepare Complete」。"
                return False, m, [m]
            if self._rl_policy_enabled:
                return True, "RL 策略已在运行中（有球即动，无球恢复 Prepare 姿态）。", []
            if not caps.can_start_rl_mode:
                m = "当前硬件/供电/视觉状态不满足启动 RL 策略条件，请检查安全状态。"
                return False, m, [m]
            self._ramp_queue.clear()
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            self._rl_policy_enabled = True
            self._rl_safety_locked = False
            self._low_v_consec = 0
            self._rl_rearm_clear_s = 0.0
            q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
            self._q_prepare_deg = q_prep.copy()
            diff_prep = float(np.max(np.abs(self.fsm.q_hold_deg - q_prep)))
            if diff_prep > 2.0:
                for pt in self.leveler.cosine_ramp(self.fsm.q_hold_deg, q_prep, fps=self.cfg.fps, max_speed_rad_s=0.35):
                    self._ramp_queue.append(pt)
                self._returning_to_prepare = True
                self._rl_substate = "returning_prepare"
                msg = "▶ 已启动 RL Mode：正在平滑回到 Prepare 姿态，到位后放球即动！"
                self.fsm._last_event = msg
            else:
                self._returning_to_prepare = False
                if self._sag_cal_done_for_prepare:
                    ok, msg = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                    self._rl_substate = "armed" if ok else "paused"
                else:
                    ok, msg = self.fsm.start_rl(q_prep, now_s=now_s)
                    self._rl_substate = "sag_cal" if ok else "paused"
                if not ok:
                    self._rl_policy_enabled = False
                    return False, msg, [msg]
                msg = "▶ 已启动 RL Mode：拍面识别到白球即刻平衡，无球时自动恢复 Prepare 姿态！"
                self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = True
                self._snapshot["rl_substate"] = self._rl_substate
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = False
                self._snapshot["can_cancel_rl_mode"] = True
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "cancel_rl_mode":
            if self._workflow_stage != "rl":
                m = "当前不在 RL Mode。"
                return False, m, [m]
            if self._estop_active or self._retract.active:
                m = "当前处于急停或回位状态。"
                return False, m, [m]
            self._ramp_queue.clear()
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._rl_rearm_clear_s = 0.0
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            self.fsm.enter_hold(
                q_lock,
                grip_cur_pct,
                now_s=now_s,
                wall_s=wall_s,
                reason="Cancel RL Mode · 恢复定住不动",
                outcome_if_rl="MANUAL_STOP",
            )
            self._rl_substate = "paused"
            msg = "⏹ 已取消 RL Mode：机械臂已原地定住不动（HOLD）。"
            self.fsm._last_event = msg
            with self._state_lock:
                self._snapshot["rl_policy_enabled"] = False
                self._snapshot["rl_substate"] = "paused"
                self._snapshot["mode"] = self.fsm.mode.value
                self._snapshot["can_start_rl_mode"] = True
                self._snapshot["can_cancel_rl_mode"] = False
                self._snapshot["event_msg"] = msg
            return True, msg, []

        if cmd == "rl_rearm":
            if self._workflow_stage != "rl" or self._estop_active or self._retract.active:
                m = "当前不在可重新待球的 RL 模式。"
                return False, m, [m]
            if self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                return True, "当前已处于 RL 待球/平衡状态。", []
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
            ok, msg = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
            if ok:
                self._rl_policy_enabled = True
                self._rl_safety_locked = False
                self._returning_to_prepare = False
                self._rl_substate = "armed"
                self._rl_rearm_clear_s = 0.0
            return ok, msg, ([] if ok else [msg])

        if cmd == "teleop":
            if not caps.can_teleop:
                return False, "无法启动遥操 (Start Teleop)：" + "；".join(caps.teleop_blockers), list(caps.teleop_blockers)
            self._ramp_queue.clear()
            self._prepare_stable_s = 0.0
            # Soft-catchup teleop (<= 36 deg/s) replaces the old 15-deg alignment wall so Prepare never deadlocks!
            ok, msg = self.fsm.enter_teleop(
                q_cur_deg,
                grip_cur_pct,
                leader_deg=leader_deg,
                allow_align_bypass=True,
            )
            if ok:
                self._prepare_started = True
                if self._torque_on_since is None:
                    self._torque_on_since = now_s
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["prepare_started"] = True
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "hold":
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，禁止上电定住电机。"
                return False, m, [m]
            if self._hw_fault:
                m = f"硬件通信异常（{self._hw_fault_msg or '串口断连'}），已停止电机写入，请检查硬件后重连或切回 SIM。"
                return False, m, [m]
            if self._retract.active:
                self._retract.cancel("已中止回 REST 并原地定住 (HOLD)")
                self._retract_torque_off_on_done = False
            self._ramp_queue.clear()
            self._prepare_stable_s = 0.0
            if self._workflow_stage == "rl":
                self._rl_policy_enabled = False
                self._returning_to_prepare = False
                self._rl_substate = "paused"
            # Keep last commanded Goal_Position when torque was already ON -> ZERO gravity-sag dip on TELEOP/RL -> HOLD!
            q_lock = np.asarray(payload.get("_q_hold_ref_deg", q_cur_deg), dtype=np.float64)
            ok, msg = self.fsm.enter_hold(q_lock, grip_cur_pct, now_s=now_s, wall_s=wall_s, reason="Operator HOLD")
            if ok:
                if self._torque_on_since is None:
                    self._torque_on_since = now_s
                with self._state_lock:
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_cartesian"] = (not self.cfg.dry_run) and (self._workflow_stage != "rl") and (not self._estop_active)
                    self._snapshot["cartesian_allowed"] = self._snapshot["can_cartesian"]
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "run_rl":
            if self._workflow_stage == "rl" and self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                return True, "已处于 RL 平衡模式。", []
            if not caps.can_run_rl:
                return False, "无法开启 RL 平衡：" + "；".join(caps.rl_blockers), list(caps.rl_blockers)
            self._ramp_queue.clear()
            if self.est_runner is not None:
                self.est_runner.reset()
            self._trail_mm.clear()
            # Preserve exact q_hold_deg (which already includes gravity-sag feed-forward!) during RL_ARMED!
            ok, msg = self.fsm.start_rl(self.fsm.q_hold_deg, now_s=now_s, gate_blockers=caps.rl_blockers)
            if ok:
                self._q_prepare_deg = self.fsm.q_hold_deg.copy()
                self._grip_prepare_pct = float(grip_cur_pct)
                self._sag_cal_done_for_prepare = False
                self._workflow_stage = "rl"
                self._rl_policy_enabled = True
                self._returning_to_prepare = False
                self._rl_substate = "sag_cal"
                self._rl_safety_locked = False
                self._prepare_stable_s = 0.0
                self._rl_rearm_clear_s = 0.0
                with self._state_lock:
                    self._snapshot["workflow_stage"] = "rl"
                    self._snapshot["rl_policy_enabled"] = True
                    self._snapshot["rl_substate"] = "sag_cal"
                    self._snapshot["q_prepare_deg"] = [round(float(x), 2) for x in self._q_prepare_deg]
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_teleop"] = False
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "torque_off":
            if self.cfg.dry_run:
                m = "当前为只读体检模式 (Dry-Run)，舵机未上电。"
                return False, m, [m]
            self._retract.cancel("已卸载力矩")
            self._retract_torque_off_on_done = False
            self._ramp_queue.clear()
            hand_ok = bool(payload.get("hand_supported", False))
            ok, msg = self.fsm.request_torque_off(hand_supported=hand_ok)
            if ok:
                self._torque_on_since = None
                self._workflow_stage = "prepare"
                self._rl_substate = ""
                self._estop_active = False
                self._prepare_stable_s = 0.0
                with self._state_lock:
                    self._snapshot["workflow_stage"] = "prepare"
                    self._snapshot["rl_substate"] = ""
                    self._snapshot["estop_active"] = False
                    self._snapshot["mode"] = self.fsm.mode.value
                    self._snapshot["can_cartesian"] = False
                    self._snapshot["cartesian_allowed"] = False
                    self._snapshot["can_level"] = False
                    self._snapshot["can_run_rl"] = False
                    self._snapshot["torque_enabled"] = False
                    self._snapshot["event_msg"] = msg
            return ok, msg, ([] if ok else [msg])

        if cmd == "cartesian_nudge":
            if not caps.can_cartesian:
                return False, "无法笛卡尔微调：" + "；".join(caps.cartesian_blockers), list(caps.cartesian_blockers)
            dpitch = float(payload.get("dpitch_deg", 0.0))
            droll = float(payload.get("droll_deg", 0.0))
            has_tilt = abs(dpitch) > 1e-6 or abs(droll) > 1e-6
            if has_tilt and not caps.can_level:
                return False, "无法调整拍面倾角：" + "；".join(caps.level_blockers), list(caps.level_blockers)
            q_start = self._ramp_queue[-1] if self._ramp_queue else self.fsm.q_hold_deg.copy()
            if caps.paddle_grasped:
                ok, q_end, msg = self.leveler.solve_nudge(
                    q_start,
                    dx_m=float(payload.get("dx_mm", 0.0)) * 1e-3,
                    dy_m=float(payload.get("dy_mm", 0.0)) * 1e-3,
                    dz_m=float(payload.get("dz_mm", 0.0)) * 1e-3,
                    dpitch_deg=dpitch,
                    droll_deg=droll,
                )
            else:
                ok, q_end, msg = self.leveler.solve_gripper_nudge(
                    q_start,
                    dx_m=float(payload.get("dx_mm", 0.0)) * 1e-3,
                    dy_m=float(payload.get("dy_mm", 0.0)) * 1e-3,
                    dz_m=float(payload.get("dz_mm", 0.0)) * 1e-3,
                )
            if ok:
                self._prepare_stable_s = 0.0
                for pt in self.leveler.cosine_ramp(q_start, q_end, fps=self.cfg.fps, max_speed_rad_s=0.35):
                    self._ramp_queue.append(pt)
            return ok, msg, ([] if ok else [msg])

        if cmd == "level_paddle":
            if not caps.can_level:
                return False, "无法一键调平：" + "；".join(caps.level_blockers), list(caps.level_blockers)
            q_start = self._ramp_queue[-1] if self._ramp_queue else self.fsm.q_hold_deg.copy()
            # Use ACTUAL measured blade orientation (captures 5V gravity sag + grasp skew!)
            fk = payload.get("_live_blade_fk") or self.leveler.blade_fk(q_cur_deg)
            ok, q_end, msg = self.leveler.solve_nudge(
                q_start,
                dpitch_deg=-float(fk["pitch_deg"]),
                droll_deg=-float(fk["roll_deg"]),
            )
            if ok:
                self._prepare_stable_s = 0.0
                for pt in self.leveler.cosine_ramp(q_start, q_end, fps=self.cfg.fps, max_speed_rad_s=0.35):
                    self._ramp_queue.append(pt)
                return True, f"正在平滑调平拍面 (Pitch {-float(fk['pitch_deg']):+.1f}°, Roll {-float(fk['roll_deg']):+.1f}°)。", []
            return False, msg, [msg]

        if cmd == "set_mapper":
            mt = str(payload.get("mapper_type", "poly2")).lower()
            if mt not in ("poly2", "mlp"):
                return False, f"Unsupported mapper_type: {mt}", []
            if mt == "poly2" and self.poly2 is None:
                return False, "poly2_mapper.json not found.", []
            if mt == "mlp" and self.est_runner is None:
                return False, "estimator_v2.pt not found.", []
            self.cfg.mapper_type = mt
            if self.est_runner is not None:
                self.est_runner.reset()
            return True, f"Switched vision mapper to {mt.upper()}.", []

        if cmd == "set_options":
            if "auto_stop_at_10s" in payload:
                self.cfg.auto_stop_at_10s = bool(payload["auto_stop_at_10s"])
            if "max_rl_s" in payload:
                self.cfg.max_rl_s = float(np.clip(float(payload["max_rl_s"]), 5.0, 60.0))
            return True, f"Options updated (auto_stop_10s={self.cfg.auto_stop_at_10s}, max_rl_s={self.cfg.max_rl_s:.0f}s).", []

        return False, f"Unknown command: {cmd}", []

    def _step_workflow_supervisor(
        self,
        *,
        dt: float,
        now_s: float,
        wall_s: float,
        q_meas_deg: np.ndarray,
        qd_meas_deg: np.ndarray,
        grip_meas_pct: float,
        q_hold_ref_deg: np.ndarray,
        blade_fk_eval: dict[str, float] | None,
        caps: CapabilityReport,
        out: Any,
        vis_ok: bool,
        blade_found: bool,
        wrist_cam_ok: bool,
        min_v: float,
        max_t: float,
        dragging_3d: bool = False,
    ) -> None:
        """Explicit 3-step workflow supervisor:
        - Prepare Mode: NEVER auto-switches to RL; operator clicks `Start Teleop` -> `Prepare Complete`.
        - RL Mode:
          * `rl_policy_enabled == False` -> stays strictly stationary (`paused` / HOLD).
          * `rl_policy_enabled == True` -> ball present -> `RL_ACTIVE`; ball leaves -> smoothly returns
            to saved `q_prepare_deg`, settles briefly on clean blade, then automatically re-arms `RL_ARMED`.
        """
        if self._estop_active or self._retract.active or self.cfg.dry_run or self._hw_fault:
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            return

        # ---- Stage A: Prepare Mode (strictly manual Prepare Complete; zero auto-RL jump!) ----
        if self._workflow_stage == "prepare":
            self._rl_substate = ""
            self._rl_policy_enabled = False
            self._returning_to_prepare = False
            self._prepare_stable_s = 0.0
            self._rl_rearm_clear_s = 0.0
            return

        # ---- Stage B: RL Mode (2-button Start RL Mode / Cancel RL Mode) ----
        if self._workflow_stage == "rl":
            self._prepare_stable_s = 0.0
            if not self._rl_policy_enabled:
                self._rl_substate = "safety_locked" if self._rl_safety_locked else "paused"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
                return

            if out.mode == HarnessMode.RL_ACTIVE:
                self._sag_cal_done_for_prepare = True
                self._rl_substate = "active"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
            elif out.mode == HarnessMode.RL_ARMED:
                if out.sag_cal_progress >= 1.0:
                    self._sag_cal_done_for_prepare = True
                self._rl_substate = "sag_cal" if out.sag_cal_progress < 1.0 else "armed"
                self._returning_to_prepare = False
                self._rl_rearm_clear_s = 0.0
            elif out.mode == HarnessMode.HOLD:
                if min_v <= float(self.cfg.rl_min_voltage_v):
                    self._low_v_consec += 1
                else:
                    self._low_v_consec = 0
                safety_tripped = (
                    (out.run_ended is not None and out.run_ended.outcome == "SAFETY_STOP")
                    or (not wrist_cam_ok)
                    or (self._low_v_consec >= 10)
                    or (max_t >= float(self.cfg.rl_max_temp_c))
                )
                if safety_tripped:
                    self._rl_safety_locked = True
                    self._rl_policy_enabled = False
                    self._returning_to_prepare = False
                    self._rl_substate = "safety_locked"
                    self._rl_rearm_clear_s = 0.0
                    return

                q_prep = self._q_prepare_deg.copy() if self._q_prepare_deg is not None else self.fsm.q_hold_deg.copy()
                if not self._returning_to_prepare:
                    # Smoothly return from drop posture back to exact Prepare Complete posture!
                    self._ramp_queue.clear()
                    diff_prep = float(np.max(np.abs(self.fsm.q_hold_deg - q_prep)))
                    if diff_prep > 1.2:
                        for pt in self.leveler.cosine_ramp(self.fsm.q_hold_deg, q_prep, fps=self.cfg.fps, max_speed_rad_s=0.35):
                            self._ramp_queue.append(pt)
                    else:
                        self.fsm.q_hold_deg = q_prep.copy()
                    self._returning_to_prepare = True
                    self._rl_substate = "returning_prepare"
                    self._rl_rearm_clear_s = 0.0
                    self.fsm._last_event = "拍面无球 · 正在平滑恢复至 Prepare 姿态..."
                    return

                self._rl_substate = "returning_prepare"
                if len(self._ramp_queue) > 0:
                    self._rl_rearm_clear_s = 0.0
                    return

                # Arrived at q_prepare_deg -> brief clean empty-blade settle, then back to RL_ARMED!
                self.fsm.q_hold_deg = q_prep.copy()
                clean_empty_blade = (not vis_ok) and blade_found and (not dragging_3d)
                if clean_empty_blade:
                    self._rl_rearm_clear_s += dt
                    if self._rl_rearm_clear_s >= max(0.15, float(self.cfg.rl_auto_rearm_cooldown_s)):
                        if self.est_runner is not None:
                            self.est_runner.reset()
                        self._trail_mm.clear()
                        self._returning_to_prepare = False
                        if self._sag_cal_done_for_prepare:
                            ok_ra, _ = self.fsm.rearm_rl_fast(q_prep, now_s=now_s)
                            next_sub = "armed"
                        else:
                            ok_ra, _ = self.fsm.start_rl(q_prep, now_s=now_s)
                            next_sub = "sag_cal"
                        if ok_ra:
                            self._rl_substate = next_sub
                            self._rl_rearm_clear_s = 0.0
                            self.fsm._last_event = "✓ 已恢复至 Prepare 姿态 · RL 待球就绪，放球即动！"
                else:
                    self._rl_rearm_clear_s = 0.0
            else:
                self._rl_policy_enabled = False
                self._rl_substate = "paused"
                self._rl_rearm_clear_s = 0.0

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


_CAMERA_PRESETS: dict[str, tuple[float, float, float]] = {
    "default": (132.0, -24.0, 0.62),
    "top": (90.0, -76.0, 0.68),
    "side": (180.0, -14.0, 0.60),
    "front": (90.0, -18.0, 0.58),
}


def _resolve_camera_preset(name: str) -> tuple[float, float, float]:
    return _CAMERA_PRESETS.get(str(name or "default").strip().lower(), _CAMERA_PRESETS["default"])


_NOMINAL_PADDLE_REL_POS = np.array([0.00559, -0.01637, -0.05197], dtype=np.float64)
_NOMINAL_PADDLE_REL_QUAT = np.array([0.595448, -0.376558, 0.391882, 0.591671], dtype=np.float64)
_PADDLE_DESK_POS = np.array([0.195, 0.0, 0.057], dtype=np.float64)
_PADDLE_DESK_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
# Parked on the extended desk plane well outside default/orbit 3D, wrist, and top camera FOVs
_BALL_PARK_POS = np.array([1.60, -1.60, 0.021], dtype=np.float64)


def _quat_slerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    a = np.asarray(q0, dtype=np.float64)
    b = np.asarray(q1, dtype=np.float64)
    a = a / max(1e-12, float(np.linalg.norm(a)))
    b = b / max(1e-12, float(np.linalg.norm(b)))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    if dot > 0.9995:
        out = a + float(alpha) * (b - a)
        return out / max(1e-12, float(np.linalg.norm(out)))
    theta_0 = math.acos(dot)
    sin_0 = math.sin(theta_0)
    theta = theta_0 * float(alpha)
    return (math.sin(theta_0 - theta) / sin_0) * a + (math.sin(theta) / sin_0) * b


def _grip_pct_to_rad(pct: float) -> float:
    return float(np.clip(np.interp(float(pct), [0.0, 100.0], [-0.08, 1.55]), -0.15, 2.0))


def _grip_rad_to_pct(rad: float) -> float:
    return float(np.clip(np.interp(float(rad), [-0.08, 1.55], [0.0, 100.0]), 0.0, 100.0))


class _InteractiveSimWorld:
    """HD Studio MuJoCo world with REST startup, free-body paddle cradle, hybrid physical Leader grasp, and 4x MSAA."""

    def __init__(self, xml_path: Path, cn2_config: Path, seed: int = 777001) -> None:
        self.m = mujoco.MjModel.from_xml_path(str(xml_path))
        self.d = mujoco.MjData(self.m)
        self.cn2_config = cn2_config
        self.rng = np.random.default_rng(seed)
        self.n_substeps = 16  # 16 * (1/480 s) = 1/30 s exact 30 Hz control rate
        self.ball_radius = 0.020

        self.q_adr = np.array([self.m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.v_adr = np.array([self.m.joint(j).dofadr[0] for j in ARM_JOINTS], dtype=np.int32)
        self.act_ids = np.array([self.m.actuator(j).id for j in ARM_JOINTS], dtype=np.int32)
        self.grip_qadr = int(self.m.joint("gripper").qposadr[0])
        self.grip_vadr = int(self.m.joint("gripper").dofadr[0])
        self.grip_act = int(self.m.actuator("gripper").id)
        self.paddle_qadr = int(self.m.joint("paddle_free").qposadr[0])
        self.paddle_vadr = int(self.m.joint("paddle_free").dofadr[0])
        self.ball_qadr = int(self.m.joint("ball_joint").qposadr[0])
        self.ball_vadr = int(self.m.joint("ball_joint").dofadr[0])

        self.gripper_bid = int(self.m.body("gripper").id)
        self.paddle_bid = int(self.m.body("paddle").id)
        self.gripperframe_sid = int(self.m.site("gripperframe").id)
        self.blade_sid = int(self.m.site("blade_center").id)
        self.handle_sid = int(self.m.site("handle_grasp_center").id)
        self.grasp_eq_id = int(self.m.equality("grasp_weld").id)

        self._nom_R_rel = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(self._nom_R_rel, _NOMINAL_PADDLE_REL_QUAT)
        self._nom_R_rel = self._nom_R_rel.reshape(3, 3)

        self.paddle_grasped: bool = False
        self.grasp_tilt_deg: float = 0.0
        self.torque_cap_nm: float = 1.348
        self._cur_rel_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._cur_rel_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self._weld_blend_tick: int = 0
        self._weld_blend_total: int = 8
        self._weld_start_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._weld_target_pos = _NOMINAL_PADDLE_REL_POS.copy()
        self._weld_start_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self._weld_target_quat = _NOMINAL_PADDLE_REL_QUAT.copy()

        # HD Offscreen Renderers (640x480 native wrist + 960x720 4x MSAA 3D Studio Twin)
        self.ren_wrist = mujoco.Renderer(self.m, height=480, width=640)
        self.ren_3d = mujoco.Renderer(self.m, height=720, width=960)
        self.cam3d = mujoco.MjvCamera()
        self.ball_dragging: bool = False
        self._drag_preview_pos: np.ndarray | None = None
        self._drag_on_blade: bool = False
        self._drag_uw_mm: tuple[float, float] = (0.0, 0.0)
        self._cam_scene_ready: bool = False
        self.reset_camera()

    def reset_camera(self) -> None:
        self.apply_camera_preset("default")

    def apply_camera_preset(self, preset: str) -> None:
        az, el, dist = _resolve_camera_preset(preset)
        self.cam3d.lookat[:] = [0.21, 0.0, 0.13]
        self.cam3d.distance = dist
        self.cam3d.azimuth = az
        self.cam3d.elevation = el

    def close(self) -> None:
        self.ren_wrist.close()
        self.ren_3d.close()

    def _set_paddle_weld_relpose(self, rel_pos: np.ndarray, rel_quat: np.ndarray) -> None:
        self._cur_rel_pos = np.asarray(rel_pos, dtype=np.float64).copy()
        q = np.asarray(rel_quat, dtype=np.float64).copy()
        q /= max(1e-12, float(np.linalg.norm(q)))
        self._cur_rel_quat = q
        self.m.eq_data[self.grasp_eq_id, 3:6] = self._cur_rel_pos
        self.m.eq_data[self.grasp_eq_id, 6:10] = self._cur_rel_quat

    def _place_paddle_in_gripper(self) -> None:
        """Place free-body paddle rigidly at current weld relpose inside gripper (zero impulse)."""
        mujoco.mj_forward(self.m, self.d)
        g_pos = self.d.xpos[self.gripper_bid].copy()
        g_mat = self.d.xmat[self.gripper_bid].reshape(3, 3).copy()
        R_rel = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_rel, self._cur_rel_quat)
        R_world = g_mat @ R_rel.reshape(3, 3)
        q_world = np.zeros(4, dtype=np.float64)
        mujoco.mju_mat2Quat(q_world, R_world.ravel())
        p_world = g_pos + g_mat @ self._cur_rel_pos
        self.d.qpos[self.paddle_qadr : self.paddle_qadr + 3] = p_world
        self.d.qpos[self.paddle_qadr + 3 : self.paddle_qadr + 7] = q_world
        self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def park_ball(self) -> None:
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = _BALL_PARK_POS
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def spawn_ball_on_blade(self, u_mm: float = 0.0, w_mm: float = 0.0, height_mm: float = 6.0, speed_mps: float = 0.015) -> None:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        h_m = float(np.clip(height_mm, 2.0, 180.0)) * 1e-3
        u_clamped = float(np.clip(u_mm, -68.0, 68.0)) * 1e-3
        w_clamped = float(np.clip(w_mm, -68.0, 68.0)) * 1e-3
        pos = c + n_ax * (self.ball_radius + h_m) + u_ax * u_clamped + w_ax * w_clamped
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = pos
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.d.qvel[self.ball_vadr : self.ball_vadr + 3] = speed_mps * (math.cos(ang) * u_ax + math.sin(ang) * w_ax)
        self.d.qvel[self.ball_vadr + 3 : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)

    def reset_to_rest(self) -> tuple[np.ndarray, float]:
        """Start arm in calibrated SO-101 REST pose (matches resting desk Leader) with free paddle on desk cradle."""
        mujoco.mj_resetData(self.m, self.d)
        self.m.actuator_forcerange[self.act_ids, 0] = -1.348
        self.m.actuator_forcerange[self.act_ids, 1] = 1.348
        self.torque_cap_nm = 1.348
        self.grasp_tilt_deg = 0.0
        self._weld_blend_tick = 0
        self._set_paddle_weld_relpose(_NOMINAL_PADDLE_REL_POS, _NOMINAL_PADDLE_REL_QUAT)
        self.d.eq_active[self.grasp_eq_id] = 0
        self.paddle_grasped = False

        q_rest_rad = np.deg2rad(np.array(SIM_REST_Q_DEG, dtype=np.float64))
        g_open_rad = _grip_pct_to_rad(SIM_REST_GRIP_PCT)
        self.d.qpos[self.q_adr] = q_rest_rad
        self.d.qpos[self.grip_qadr] = g_open_rad
        self.d.ctrl[self.act_ids] = q_rest_rad
        self.d.ctrl[self.grip_act] = g_open_rad
        self.d.qpos[self.paddle_qadr : self.paddle_qadr + 3] = _PADDLE_DESK_POS
        self.d.qpos[self.paddle_qadr + 3 : self.paddle_qadr + 7] = _PADDLE_DESK_QUAT
        self.park_ball()
        for _ in range(48):
            mujoco.mj_step(self.m, self.d)
        return np.rad2deg(self.d.ctrl[self.act_ids]), SIM_REST_GRIP_PCT

    def reset_to_ready_grasped(self, *, dr_seed: int | None = None) -> tuple[np.ndarray, float]:
        """Shortcut: place arm at level READY pose already clamping the paddle (gravity-sag compensated)."""
        mujoco.mj_resetData(self.m, self.d)
        rel_pos = _NOMINAL_PADDLE_REL_POS.copy()
        rel_quat = _NOMINAL_PADDLE_REL_QUAT.copy()
        self.grasp_tilt_deg = 0.0
        self._weld_blend_tick = 0
        self.torque_cap_nm = 1.348
        if dr_seed is not None:
            r = np.random.default_rng(dr_seed)
            depth_off = float(r.uniform(-0.012, 0.012))
            rel_pos = _NOMINAL_PADDLE_REL_POS - depth_off * self._nom_R_rel[:, 0]
            pitch_d = float(r.uniform(-5.0, 5.0))
            roll_d = float(r.uniform(-4.0, 4.0))
            self.grasp_tilt_deg = float(math.hypot(pitch_d, roll_d))
            q_pert = np.zeros(4, dtype=np.float64)
            mujoco.mju_euler2Quat(q_pert, np.deg2rad([roll_d, pitch_d, 0.0]), "xyz")
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, _NOMINAL_PADDLE_REL_QUAT, q_pert)
            rel_quat = q_out
            self.torque_cap_nm = float(r.uniform(1.05, 1.35))
        self.m.actuator_forcerange[self.act_ids, 0] = -self.torque_cap_nm
        self.m.actuator_forcerange[self.act_ids, 1] = self.torque_cap_nm
        self._set_paddle_weld_relpose(rel_pos, rel_quat)
        self.d.eq_active[self.grasp_eq_id] = 1
        self.paddle_grasped = True

        q_ready = load_nominal_ready_q_rad(self.cn2_config)
        self.d.qpos[self.q_adr] = q_ready
        self.d.qpos[self.grip_qadr] = GRIPPER_CLAMPED_RAD
        self.d.ctrl[self.act_ids] = q_ready
        self.d.ctrl[self.grip_act] = GRIPPER_CLAMPED_RAD
        self._place_paddle_in_gripper()
        self.park_ball()

        # Settle & apply 1-shot static gravity-sag feed-forward so paddle hovers dead-level in HOLD
        for _ in range(120):
            mujoco.mj_step(self.m, self.d)
        sag_ff = self.d.ctrl[self.act_ids] - self.d.qpos[self.q_adr]
        lo = self.m.actuator_ctrlrange[self.act_ids, 0]
        hi = self.m.actuator_ctrlrange[self.act_ids, 1]
        self.d.ctrl[self.act_ids] = np.clip(q_ready + sag_ff, lo, hi)
        for _ in range(120):
            mujoco.mj_step(self.m, self.d)
        return np.rad2deg(self.d.ctrl[self.act_ids]), _grip_rad_to_pct(GRIPPER_CLAMPED_RAD)

    def snap_arm_to_deg(self, q_target_deg: np.ndarray, grip_pct: float) -> np.ndarray:
        q_c = np.asarray(q_target_deg, dtype=np.float64).copy()
        q_c[3] = float(np.clip(q_c[3], -90.0, 85.0))
        lo = self.m.actuator_ctrlrange[self.act_ids, 0]
        hi = self.m.actuator_ctrlrange[self.act_ids, 1]
        q_rad = np.clip(np.deg2rad(q_c), lo, hi)
        q_c = np.rad2deg(q_rad)
        g_rad = GRIPPER_CLAMPED_RAD if self.paddle_grasped else _grip_pct_to_rad(grip_pct)
        self.d.qpos[self.q_adr] = q_rad
        self.d.qvel[self.v_adr] = 0.0
        self.d.qpos[self.grip_qadr] = g_rad
        self.d.qvel[self.grip_vadr] = 0.0
        self.d.ctrl[self.act_ids] = q_rad
        self.d.ctrl[self.grip_act] = g_rad
        if self.paddle_grasped:
            self._place_paddle_in_gripper()
        else:
            mujoco.mj_forward(self.m, self.d)
        return q_c

    def blade_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        c = self.d.site_xpos[self.blade_sid].copy()
        R = self.d.site_xmat[self.blade_sid].reshape(3, 3)
        return c, R[:, 2].copy(), R[:, 1].copy(), R[:, 0].copy()

    def live_blade_fk(self) -> dict[str, float]:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        # Same blade-frame convention as CartesianLeveler.blade_fk: tip-up (+) pitch, left-up (+) roll
        pitch_deg = math.degrees(math.asin(float(np.clip(w_ax[2], -1.0, 1.0))))
        roll_deg = math.degrees(math.asin(float(np.clip(u_ax[2], -1.0, 1.0))))
        tilt_deg = math.degrees(math.acos(float(np.clip(n_ax[2], -1.0, 1.0))))
        return {
            "x_mm": round(float(c[0] * 1000.0), 1),
            "y_mm": round(float(c[1] * 1000.0), 1),
            "z_mm": round(float(c[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "total_tilt_deg": round(tilt_deg, 2),
        }

    def live_gripper_fk(self) -> dict[str, float]:
        pos = self.d.site_xpos[self.gripperframe_sid]
        R = self.d.site_xmat[self.gripperframe_sid].reshape(3, 3)
        pitch_deg = math.degrees(math.asin(float(np.clip(R[2, 0], -1.0, 1.0))))
        roll_deg = math.degrees(math.asin(float(np.clip(R[2, 1], -1.0, 1.0))))
        return {
            "x_mm": round(float(pos[0] * 1000.0), 1),
            "y_mm": round(float(pos[1] * 1000.0), 1),
            "z_mm": round(float(pos[2] * 1000.0), 1),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
        }

    def ball_in_blade(self) -> tuple[float, float, float, float]:
        c, n_ax, u_ax, w_ax = self.blade_frame()
        rel = self.d.qpos[self.ball_qadr : self.ball_qadr + 3] - c
        u = float(rel @ u_ax)
        w = float(rel @ w_ax)
        h = float(rel @ n_ax) - self.ball_radius
        return u, w, h, float(math.hypot(u, w))

    def handle_proximity(self) -> tuple[float, float]:
        """Compute distance (mm) from jaw clamp center (`gripperframe`) to wooden handle segment `x in [0.015, 0.080]`."""
        p_jaw = self.d.site_xpos[self.gripperframe_sid]
        p_pad = self.d.xpos[self.paddle_bid]
        R_pad = self.d.xmat[self.paddle_bid].reshape(3, 3)
        rel_p = R_pad.T @ (p_jaw - p_pad)
        proj_x = float(np.clip(rel_p[0], 0.015, 0.080))
        closest_local = np.array([proj_x, 0.0, 0.0], dtype=np.float64)
        dist_m = float(np.linalg.norm(rel_p - closest_local))
        return dist_m * 1000.0, proj_x

    def handle_alignment(self, q_meas_deg: np.ndarray) -> dict[str, Any]:
        """Decompose gripper-to-handle proximity & orientation to prevent silent 180-deg flip welds."""
        dist_mm, proj_x = self.handle_proximity()
        R_g = self.d.xmat[self.gripper_bid].reshape(3, 3)
        R_p = self.d.xmat[self.paddle_bid].reshape(3, 3)
        n_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 2])
        u_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 1])
        w_exp_in_p = R_p.T @ (R_g @ self._nom_R_rel[:, 0])

        roll_err_deg = math.degrees(math.atan2(float(u_exp_in_p[2]), float(u_exp_in_p[1])))
        yaw_err_deg = math.degrees(math.atan2(float(w_exp_in_p[1]), float(w_exp_in_p[0])))
        n_dot = float(n_exp_in_p[2])
        w_dot = float(w_exp_in_p[0])
        wr_deg = float(q_meas_deg[4])

        is_reversed = (abs(roll_err_deg) > 115.0) or (n_dot < 0.25)
        is_crooked = (not is_reversed) and ((abs(roll_err_deg) > 35.0) or (n_dot < 0.50) or (w_dot < 0.50))
        orientation_ok = (not is_reversed) and (not is_crooked)

        if self.paddle_grasped:
            status = "grasped"
            hint = "✓ 已夹紧乒乓球拍！抬起调平后切「原地定住 HOLD」→「开启 RL」→ 鼠标拖白球上拍（TELEOP 张大夹爪 >62% 可松拍）"
        elif dist_mm <= 42.0:
            if is_reversed:
                status = "reversed"
                hint = (
                    f"⚠️ 腕转方向反了（wrist_roll {wr_deg:+.0f}° · 滚转偏差 {abs(roll_err_deg):.0f}°）："
                    "请将腕转调至约 -85° 使腕部相机朝向红胶皮上方后再合爪！"
                )
            elif is_crooked:
                status = "crooked"
                hint = (
                    f"⚠️ 夹爪偏歪 {abs(roll_err_deg):.0f}°（wrist_roll {wr_deg:+.0f}°）："
                    "请把腕转微调至 -125°~-45° 对齐木柄方向再合拢夹爪！"
                )
            else:
                status = "ready"
                hint = f"✨ 夹爪已对准木柄 ({dist_mm:.0f} mm · 偏差 {abs(roll_err_deg):.0f}°)！合拢夹爪 (<34%) 即可平稳抓起球拍！"
        elif dist_mm <= 75.0:
            if is_reversed:
                status = "reversed"
                hint = (
                    f"靠近木柄 ({dist_mm:.0f} mm)，但腕转方向反了（wrist_roll {wr_deg:+.0f}°），"
                    "请先反向转到约 -85° 再继续靠近抓取！"
                )
            elif is_crooked:
                status = "crooked"
                hint = f"靠近木柄 ({dist_mm:.0f} mm)，建议先将腕转 wrist_roll ({wr_deg:+.0f}°) 调至约 -85° 对齐木柄"
            else:
                status = "far"
                hint = f"继续靠近木柄（当前 {dist_mm:.0f} mm，腕转方向正确），到位后合拢夹爪即可抓起"
        else:
            status = "far"
            hint = f"桌面自由球拍待抓取：请切 TELEOP 用主臂移动夹爪靠近木柄（当前距木柄 {dist_mm:.0f} mm，也可点「🏓 快捷持拍」）"

        return {
            "grasped": bool(self.paddle_grasped),
            "handle_dist_mm": round(float(dist_mm), 1),
            "proj_x": float(proj_x),
            "roll_err_deg": round(float(roll_err_deg), 1),
            "yaw_err_deg": round(float(yaw_err_deg), 1),
            "n_dot": round(float(n_dot), 2),
            "w_dot": round(float(w_dot), 2),
            "wrist_roll_deg": round(wr_deg, 1),
            "orientation_ok": bool(orientation_ok),
            "is_reversed": bool(is_reversed),
            "is_crooked": bool(is_crooked),
            "status": status,
            "hint_zh": hint,
        }

    def advance_weld_blend(self) -> None:
        """Smoothly interpolate grasp_weld relpose over ~8 ticks so engagement has zero snap impulse."""
        if not self.paddle_grasped or self._weld_blend_tick <= 0:
            return
        self._weld_blend_tick -= 1
        progress = 1.0 - (self._weld_blend_tick / max(1, self._weld_blend_total))
        alpha = 0.5 * (1.0 - math.cos(math.pi * progress))
        pos = (1.0 - alpha) * self._weld_start_pos + alpha * self._weld_target_pos
        quat = _quat_slerp(self._weld_start_quat, self._weld_target_quat, alpha)
        self._set_paddle_weld_relpose(pos, quat)

    def update_grasp(
        self,
        grip_pct: float,
        in_teleop: bool,
        q_meas_deg: np.ndarray,
    ) -> tuple[str | None, dict[str, Any]]:
        """Orientation-gated smooth physical grasp: refuses crooked/reversed grasps instead of silent flip."""
        info = self.handle_alignment(q_meas_deg)
        if not in_teleop:
            return None, info

        if (not self.paddle_grasped) and info["handle_dist_mm"] <= 42.0 and grip_pct <= 34.0:
            if not info["orientation_ok"]:
                if info["is_reversed"]:
                    msg = (
                        f"⛔ 拒绝抓取：腕转方向反了（wrist_roll={info['wrist_roll_deg']:+.0f}°），"
                        "请反向转至约 -85°（使腕摄朝向红胶皮上方）再合爪，已阻止静默翻转！"
                    )
                else:
                    msg = (
                        f"⛔ 拒绝抓取：夹爪偏歪 {abs(info['roll_err_deg']):.0f}°（wrist_roll={info['wrist_roll_deg']:+.0f}°），"
                        "请将腕转调至 -125°~-45° 对齐木柄后再合爪！"
                    )
                return msg, info

            # Valid orientation: compute smooth current->clamped relpose so engagement never teleports!
            g_pos = self.d.xpos[self.gripper_bid].copy()
            g_mat = self.d.xmat[self.gripper_bid].reshape(3, 3).copy()
            p_pos = self.d.xpos[self.paddle_bid].copy()
            p_mat = self.d.xmat[self.paddle_bid].reshape(3, 3).copy()

            cur_rel_pos = g_mat.T @ (p_pos - g_pos)
            cur_rel_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mat2Quat(cur_rel_quat, (g_mat.T @ p_mat).ravel())

            s_m = float(np.clip(info["proj_x"], 0.030, 0.068))
            tgt_rel_pos = _NOMINAL_PADDLE_REL_POS - (s_m - 0.0488) * self._nom_R_rel[:, 0]
            # Preserve realistic small grasp tilt within V2 RL DR envelope (+-5 deg)
            roll_skew = float(np.clip(info["roll_err_deg"] * 0.25, -5.0, 5.0))
            yaw_skew = float(np.clip(info["yaw_err_deg"] * 0.25, -5.0, 5.0))
            q_pert = np.zeros(4, dtype=np.float64)
            mujoco.mju_euler2Quat(q_pert, np.deg2rad([roll_skew, 0.0, yaw_skew]), "xyz")
            tgt_rel_quat = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(tgt_rel_quat, _NOMINAL_PADDLE_REL_QUAT, q_pert)

            self.grasp_tilt_deg = round(float(math.hypot(roll_skew, yaw_skew)), 2)
            self._weld_start_pos = cur_rel_pos
            self._weld_target_pos = tgt_rel_pos
            self._weld_start_quat = cur_rel_quat
            self._weld_target_quat = tgt_rel_quat
            self._weld_blend_tick = self._weld_blend_total
            self._set_paddle_weld_relpose(cur_rel_pos, cur_rel_quat)
            self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0
            self.d.eq_active[self.grasp_eq_id] = 1
            self.paddle_grasped = True
            info = self.handle_alignment(q_meas_deg)
            return "✓ 已平稳夹紧乒乓球拍！请抬起至安全高度并调平，点「原地定住 HOLD」→「开启 RL」后拖放白球！", info

        if self.paddle_grasped and grip_pct >= 62.0:
            self.d.eq_active[self.grasp_eq_id] = 0
            self.paddle_grasped = False
            self._weld_blend_tick = 0
            info = self.handle_alignment(q_meas_deg)
            return "已张开夹爪，球拍已物理释放回桌面。", info

        return None, info

    def force_release_paddle_onto_cradle(self) -> None:
        """Cleanly release the SIM paddle weld so the paddle settles gently onto the desk cradle."""
        self.d.eq_active[self.grasp_eq_id] = 0
        self.paddle_grasped = False
        self._weld_blend_tick = 0
        self.d.qvel[self.paddle_vadr : self.paddle_vadr + 6] = 0.0

    def _ensure_3d_scene(self) -> None:
        if not self._cam_scene_ready:
            self.ren_3d.update_scene(self.d, camera=self.cam3d)
            self._cam_scene_ready = True

    def _cam3d_basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
        self._ensure_3d_scene()
        cam = self.ren_3d.scene.camera[0]
        eye = np.asarray(cam.pos, dtype=np.float64)
        fwd = np.asarray(cam.forward, dtype=np.float64)
        fwd = fwd / max(1e-12, float(np.linalg.norm(fwd)))
        up = np.asarray(cam.up, dtype=np.float64)
        up = up / max(1e-12, float(np.linalg.norm(up)))
        right = np.cross(fwd, up)
        right = right / max(1e-12, float(np.linalg.norm(right)))
        up = np.cross(right, fwd)
        half_h = 0.5 * (float(cam.frustum_top) - float(cam.frustum_bottom))
        aspect = float(self.ren_3d.width) / max(1.0, float(self.ren_3d.height))
        half_w = half_h * aspect
        near = float(cam.frustum_near)
        return eye, fwd, right, up, half_w, half_h, near

    def screen_ray(self, nx: float, ny: float) -> tuple[np.ndarray, np.ndarray]:
        """Cast exact perspective ray from MuJoCo `ren_3d.scene.camera[0]` at normalized viewport coords (nx, ny) in [0,1]."""
        eye, fwd, right, up, half_w, half_h, near = self._cam3d_basis()
        ndc_x = (float(np.clip(nx, 0.0, 1.0)) - 0.5) * 2.0
        ndc_y = (0.5 - float(np.clip(ny, 0.0, 1.0))) * 2.0
        ray_dir = fwd * near + right * (ndc_x * half_w) + up * (ndc_y * half_h)
        ray_dir = ray_dir / max(1e-12, float(np.linalg.norm(ray_dir)))
        return eye, ray_dir

    def project_world_to_pixel(self, world_pos: np.ndarray) -> tuple[int, int] | None:
        eye, fwd, right, up, half_w, half_h, near = self._cam3d_basis()
        v = np.asarray(world_pos, dtype=np.float64) - eye
        depth = float(v @ fwd)
        if depth <= 1e-4:
            return None
        ndc_x = (float(v @ right) * near) / (depth * max(1e-9, half_w))
        ndc_y = (float(v @ up) * near) / (depth * max(1e-9, half_h))
        px = int(round((ndc_x * 0.5 + 0.5) * self.ren_3d.width))
        py = int(round((0.5 - ndc_y * 0.5) * self.ren_3d.height))
        if -100 <= px <= self.ren_3d.width + 100 and -100 <= py <= self.ren_3d.height + 100:
            return px, py
        return None

    def raycast_to_blade_plane(self, nx: float, ny: float, hover_height_mm: float = 50.0) -> dict[str, Any]:
        """Intersect 3D viewport cursor ray with a real horizontal drop plane above the paddle/desk.

        Computes the true vertical (-Z gravity) landing point so releasing the ball lets MuJoCo
        gravity & full rigid-body collisions take over naturally (on the blade OR onto the desk).
        """
        eye, ray_dir = self.screen_ray(nx, ny)
        c, n_ax, u_ax, w_ax = self.blade_frame()
        h_m = float(np.clip(hover_height_mm, 4.0, 180.0)) * 1e-3
        z_plane = max(self.ball_radius + 0.010, float(c[2]) + self.ball_radius + h_m)
        z_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        p0 = np.array([float(c[0]), float(c[1]), z_plane], dtype=np.float64)
        denom = float(ray_dir[2])
        if abs(denom) < 1e-5:
            return {
                "hit": False,
                "on_blade": False,
                "u_mm": 0.0,
                "w_mm": 0.0,
                "dist_mm": 999.0,
                "drop_gap_mm": round(h_m * 1000.0, 1),
                "world_pos": p0.tolist(),
                "land_pos": [float(c[0]), float(c[1]), 0.002],
            }
        t = float((z_plane - eye[2]) / denom)
        if t <= 0.02:
            return {
                "hit": False,
                "on_blade": False,
                "u_mm": 0.0,
                "w_mm": 0.0,
                "dist_mm": 999.0,
                "drop_gap_mm": round(h_m * 1000.0, 1),
                "world_pos": p0.tolist(),
                "land_pos": [float(c[0]), float(c[1]), 0.002],
            }
        hit_pos = eye + t * ray_dir
        # Keep held physical ball inside a comfortable desk/workspace halo
        rel_xy = hit_pos[:2] - c[:2]
        r_xy = float(np.linalg.norm(rel_xy))
        if r_xy > 0.34:
            hit_pos[:2] = c[:2] + rel_xy * (0.34 / r_xy)
        hit_pos[2] = z_plane

        # True vertical gravity drop projection (-Z) onto blade plane vs desk
        on_blade = False
        u_mm, w_mm, dist_mm = 0.0, 0.0, 999.0
        land_pos = np.array([hit_pos[0], hit_pos[1], 0.002], dtype=np.float64)
        drop_gap_mm = max(0.0, (float(hit_pos[2]) - self.ball_radius) * 1000.0)
        if float(n_ax[2]) > 0.25:
            t_blade = float(np.dot(hit_pos - c, n_ax) / float(n_ax[2]))
            p_blade = hit_pos - t_blade * z_up
            rel_b = p_blade - c
            u_mm = float(rel_b @ u_ax) * 1000.0
            w_mm = float(rel_b @ w_ax) * 1000.0
            dist_mm = float(math.hypot(u_mm, w_mm))
            if t_blade >= 0.0 and dist_mm <= 74.0:
                on_blade = True
                land_pos = p_blade + n_ax * 0.002
                drop_gap_mm = max(0.0, (t_blade - self.ball_radius) * 1000.0)
                # Prevent clipping through a strongly tilted blade while hovering
                if t_blade < self.ball_radius + 0.003:
                    hit_pos[2] += (self.ball_radius + 0.003 - t_blade)
                    drop_gap_mm = 3.0

        return {
            "hit": True,
            "on_blade": on_blade,
            "u_mm": round(u_mm, 1),
            "w_mm": round(w_mm, 1),
            "dist_mm": round(dist_mm, 1),
            "drop_gap_mm": round(drop_gap_mm, 1),
            "world_pos": hit_pos.tolist(),
            "land_pos": land_pos.tolist(),
        }

    def ball_is_in_scene(self) -> bool:
        ball_pos = self.d.qpos[self.ball_qadr : self.ball_qadr + 3]
        return float(np.linalg.norm(ball_pos - _BALL_PARK_POS)) >= 0.10

    def raycast_hit_ball(self, nx: float, ny: float, pad_m: float = 0.028) -> bool:
        """Return True if the 3D cursor ray hits the live white ping-pong ball (on paddle OR desk)."""
        if not self.ball_is_in_scene():
            return False
        ball_pos = self.d.qpos[self.ball_qadr : self.ball_qadr + 3]
        eye, ray_dir = self.screen_ray(nx, ny)
        v = ball_pos - eye
        t = float(np.dot(v, ray_dir))
        if t <= 0.02:
            return False
        perp = float(np.linalg.norm(v - t * ray_dir))
        return perp <= (self.ball_radius + float(pad_m))

    def set_ball_preview_3d(
        self,
        world_pos: np.ndarray,
        *,
        on_blade: bool,
        u_mm: float,
        w_mm: float,
        land_pos: np.ndarray | None = None,
        drop_gap_mm: float = 50.0,
    ) -> None:
        self.ball_dragging = True
        self._drag_preview_pos = np.asarray(world_pos, dtype=np.float64).copy()
        self._drag_on_blade = bool(on_blade)
        self._drag_uw_mm = (float(u_mm), float(w_mm))
        self._drag_land_pos = (
            np.asarray(land_pos, dtype=np.float64).copy()
            if land_pos is not None
            else np.array([float(world_pos[0]), float(world_pos[1]), 0.002], dtype=np.float64)
        )
        self._drag_gap_mm = float(drop_gap_mm)
        self.apply_ball_drag_pin()
        mujoco.mj_forward(self.m, self.d)

    def release_ball_drag_physically(self) -> tuple[bool, float, float, float]:
        """Unpin the 3D rigid-body ball right where held so real MuJoCo gravity & collisions take over!"""
        pos = (
            self._drag_preview_pos.copy()
            if self._drag_preview_pos is not None
            else self.d.qpos[self.ball_qadr : self.ball_qadr + 3].copy()
        )
        on_blade = bool(self._drag_on_blade)
        u_mm, w_mm = self._drag_uw_mm
        gap_mm = float(getattr(self, "_drag_gap_mm", 50.0))
        self.ball_dragging = False
        self._drag_preview_pos = None
        self._drag_on_blade = False
        self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = pos
        self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0
        mujoco.mj_forward(self.m, self.d)
        return on_blade, u_mm, w_mm, gap_mm

    def apply_ball_drag_pin(self) -> None:
        if self.ball_dragging and self._drag_preview_pos is not None:
            self.d.qpos[self.ball_qadr : self.ball_qadr + 3] = self._drag_preview_pos
            self.d.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self.d.qvel[self.ball_vadr : self.ball_vadr + 6] = 0.0

    def cancel_ball_drag(self, *, park: bool = False) -> None:
        self.ball_dragging = False
        self._drag_preview_pos = None
        self._drag_on_blade = False
        if park:
            self.park_ball()

    def render_wrist_bgr(self) -> np.ndarray:
        self.ren_wrist.update_scene(self.d, camera="wrist")
        return cv2.cvtColor(self.ren_wrist.render(), cv2.COLOR_RGB2BGR)

    def render_3d_bgr(self) -> np.ndarray:
        self.ren_3d.update_scene(self.d, camera=self.cam3d)
        self._cam_scene_ready = True
        bgr = cv2.cvtColor(self.ren_3d.render(), cv2.COLOR_RGB2BGR)
        if self.ball_dragging and self._drag_preview_pos is not None:
            surf_pt = getattr(self, "_drag_land_pos", None)
            if surf_pt is None:
                surf_pt = np.array([self._drag_preview_pos[0], self._drag_preview_pos[1], 0.002], dtype=np.float64)
            p_ball = self.project_world_to_pixel(self._drag_preview_pos)
            p_surf = self.project_world_to_pixel(surf_pt)
            col = (72, 215, 110) if self._drag_on_blade else (40, 175, 250)
            gap_mm = float(getattr(self, "_drag_gap_mm", 50.0))
            if p_ball is not None and p_surf is not None:
                cv2.line(bgr, p_ball, p_surf, col, 2, cv2.LINE_AA)
                cv2.circle(bgr, p_surf, 16, col, 2, cv2.LINE_AA)
                cv2.circle(bgr, p_surf, 4, col, -1, cv2.LINE_AA)
                lbl = (
                    f"FREE DROP h={gap_mm:.0f}mm ({self._drag_uw_mm[0]:+.0f},{self._drag_uw_mm[1]:+.0f})"
                    if self._drag_on_blade
                    else f"FREE DROP -> DESK (h={gap_mm:.0f}mm)"
                )
                cv2.putText(bgr, lbl, (max(12, p_surf[0] - 110), max(28, p_surf[1] - 24)), cv2.FONT_HERSHEY_SIMPLEX, 0.54, col, 2, cv2.LINE_AA)
        return bgr


class SimHarnessBackend(BaseHarnessController):
    """HD Interactive 30 Hz MuJoCo Sandbox Backend (REST startup + Physical Leader paddle grasp + Drag-and-Drop ball)."""

    def __init__(self, cfg: HarnessConfig) -> None:
        super().__init__(cfg)
        self._thread: threading.Thread | None = None
        self._virtual_leader_deg = np.array(SIM_REST_Q_DEG, dtype=np.float64)
        self._virtual_grip_pct = SIM_REST_GRIP_PCT
        self._sim_has_ball = False

    def start(self) -> None:
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="SimHarnessLoop", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self.recorder.close()

    def _loop(self) -> None:
        # All MuJoCo EGL rendering stays strictly inside this single thread!
        world = _InteractiveSimWorld(
            xml_path=self.cfg.sim_scene_xml,
            cn2_config=self.cfg.cn2_config,
            seed=self.cfg.sim_seed,
        )
        if self.cfg.sim_start_pose == "ready":
            q_init_cmd_deg, grip_init_pct = world.reset_to_ready_grasped()
            init_reason = "仿真就绪 · 已持拍水平定住 (HOLD)"
        else:
            q_init_cmd_deg, grip_init_pct = world.reset_to_rest()
            init_reason = "仿真已按 REST 姿态定住 (HOLD) · 切 TELEOP 可直接用主臂夹起桌面球拍"

        self._virtual_leader_deg = q_init_cmd_deg.copy()
        self._virtual_grip_pct = float(grip_init_pct)
        self._sim_has_ball = False
        self.fsm.enter_hold(q_init_cmd_deg, self._virtual_grip_pct, reason=init_reason)
        self._torque_on_since = time.perf_counter()

        # Optionally attach real physical SO101Leader (strictly read-only, torque OFF!) just like Cartesian Control
        phys_leader = None
        phys_leader_port = ""
        phys_leader_msg = "未接入实体主臂，使用网页虚拟滑块"
        leader_source = "virtual"

        def _try_connect_phys_leader() -> tuple[Any, str, str]:
            port = (self.cfg.leader_port or "").strip()
            if not port or not os.path.exists(port):
                return None, "", f"未检测到实体主臂串口 ({port or '未配置'})，当前使用虚拟滑块"
            try:
                real_p = os.path.realpath(port)
                if not stat.S_ISCHR(os.stat(real_p).st_mode):
                    return None, "", "测试虚拟节点，使用网页虚拟滑块"
            except OSError as exc:
                return None, "", f"实体主臂串口不可访问 ({exc})"
            l_cal_dir = self.cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.cfg.leader_id)
            if l_cal_dir is None or not (l_cal_dir / f"{self.cfg.leader_id}.json").is_file():
                return None, "", f"缺少主臂标定档 {self.cfg.leader_id}.json，使用网页虚拟滑块"
            try:
                from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
                from lerobot.teleoperators.so_leader.so_leader import SO101Leader

                ld = SO101Leader(
                    SO101LeaderConfig(
                        port=port,
                        id=self.cfg.leader_id,
                        calibration_dir=l_cal_dir,
                        use_degrees=True,
                    )
                )
                ld.bus.connect()
                if not ld.bus.is_calibrated:
                    ld.bus.disconnect(disable_torque=False)
                    return None, "", f"串口 {os.path.basename(real_p)} 与 {self.cfg.leader_id}.json 标定不匹配（可能主从接反）"
                ld.configure()  # Torque OFF so operator moves Leader freely by hand
                return ld, real_p, f"实体主臂在线 ({os.path.basename(real_p)} · 零力矩只读)"
            except Exception as exc:
                return None, "", f"实体主臂未连接 ({exc})"

        phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
        if phys_leader is not None:
            leader_source = "physical"
            self.fsm._last_event = f"{init_reason} · {phys_leader_msg}"

        # Seed initial wrist frame, vision diagnostics, FK, and capabilities before ready_evt
        q_init_meas = np.rad2deg(world.d.qpos[world.q_adr])
        g_init_meas = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
        init_wrist = world.render_wrist_bgr()
        init_det = detect_white_ball_on_blade(init_wrist)
        self._blade_visible_consec = 1 if init_det.blade_found else 0
        self._last_vision_diag = compute_wrist_vision_diag(init_wrist, init_det, self._blade_visible_consec)
        init_blade_fk = world.live_blade_fk() if world.paddle_grasped else self.leveler.blade_fk(q_init_meas)
        init_grip_fk = world.live_gripper_fk()
        init_grasp_state = world.handle_alignment(q_init_meas)
        init_caps = evaluate_capabilities(
            CapabilityInput(
                backend="sim",
                mode=self.fsm.mode,
                torque_enabled=self.fsm.torque_enabled,
                dry_run=False,
                leader_connected=True,
                leader_aligned=(phys_leader is None),
                leader_max_diff_deg=0.0 if phys_leader is None else None,
                sim_paddle_grasped=world.paddle_grasped,
                gripper_locked=world.paddle_grasped,
                grip_pct=g_init_meas,
                blade_visible=init_det.blade_found,
                blade_visible_consec=self._blade_visible_consec,
                wrist_cam_ok=True,
                blade_fk=init_blade_fk,
                wrist_flex_deg=float(q_init_meas[3]),
                min_voltage_v=5.0,
                max_temp_c=33.5,
            ),
            self.cfg,
        )
        with self._state_lock:
            self._snapshot.update(init_caps.to_state_dict())
            self._snapshot.update(
                {
                    "mode": HarnessMode.HOLD.value,
                    "torque_enabled": True,
                    "leader_connected": True,
                    "leader_source": leader_source,
                    "phys_leader_connected": phys_leader is not None,
                    "phys_leader_port": phys_leader_port,
                    "phys_leader_msg": phys_leader_msg,
                    "leader_aligned": phys_leader is None,
                    "leader_max_diff_deg": 0.0 if phys_leader is None else None,
                    "q_deg": [round(float(x), 2) for x in q_init_meas],
                    "q_target_deg": [round(float(x), 2) for x in q_init_cmd_deg],
                    "grip_pct": round(g_init_meas, 1),
                    "fk_frame": "blade" if world.paddle_grasped else "gripper",
                    "blade_fk": init_blade_fk if world.paddle_grasped else None,
                    "gripper_fk": init_grip_fk,
                    "vision_diag": self._last_vision_diag,
                    "sim_paddle_grasped": world.paddle_grasped,
                    "sim_handle_dist_mm": init_grasp_state["handle_dist_mm"],
                    "sim_grasp_hint": init_grasp_state["hint_zh"],
                    "sim_grasp_state": init_grasp_state,
                    "event_msg": self.fsm._last_event,
                }
            )
        self.ready_evt.set()

        dt_target = 1.0 / self.cfg.fps
        t_prev = time.perf_counter()
        q_cmd_prev_deg = np.rad2deg(world.d.ctrl[world.act_ids])
        delay_q: deque[np.ndarray] = deque([q_cmd_prev_deg.copy()] * max(1, self.cfg.sim_latency + 1))
        tick = 0
        hz_ema = self.cfg.fps
        last_volt_6 = np.full(6, 5.0, dtype=np.float64)
        last_temp_6 = np.full(6, 33.5, dtype=np.float64)
        last_blade_found = bool(init_det.blade_found)

        def _reset_delay_to(q_deg: np.ndarray) -> None:
            nonlocal q_cmd_prev_deg
            q_cmd_prev_deg = q_deg.copy()
            delay_q.clear()
            for _ in range(max(1, self.cfg.sim_latency + 1)):
                delay_q.append(q_deg.copy())
            self._ramp_queue.clear()

        def _compute_sim_caps(
            q_cur: np.ndarray,
            g_cur: float,
            leader_now: np.ndarray,
            volt_now: np.ndarray,
            temp_now: np.ndarray,
        ) -> tuple[CapabilityReport, bool, float | None, str | None, list[float], dict[str, float]]:
            l_al, l_md, l_ws, l_df = compute_leader_alignment(
                q_cur, leader_now, max_align_deg=self.cfg.teleop_max_align_deg
            )
            bfk = world.live_blade_fk() if world.paddle_grasped else self.leveler.blade_fk(q_cur)
            c = evaluate_capabilities(
                CapabilityInput(
                    backend="sim",
                    mode=self.fsm.mode,
                    torque_enabled=self.fsm.torque_enabled,
                    dry_run=False,
                    leader_connected=True,
                    leader_aligned=bool(l_al),
                    leader_max_diff_deg=l_md,
                    leader_worst_joint=l_ws,
                    sim_paddle_grasped=world.paddle_grasped,
                    gripper_locked=world.paddle_grasped,
                    grip_pct=g_cur,
                    blade_visible=last_blade_found,
                    blade_visible_consec=self._blade_visible_consec,
                    wrist_cam_ok=True,
                    blade_fk=bfk,
                    wrist_flex_deg=float(q_cur[3]),
                    min_voltage_v=float(np.min(volt_now)),
                    max_temp_c=float(np.max(temp_now)),
                    workflow_stage=self._workflow_stage,
                    estop_active=self._estop_active,
                    retract_active=self._retract.active,
                    prepare_started=self._prepare_started,
                    rl_policy_enabled=self._rl_policy_enabled,
                ),
                self.cfg,
            )
            return c, l_al, l_md, l_ws, l_df, bfk

        try:
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                wall_s = time.time()
                dt = max(1e-3, t0 - t_prev)
                t_prev = t0
                hz_ema = 0.9 * hz_ema + 0.1 * (1.0 / dt)

                q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                qd_meas_deg = np.rad2deg(world.d.qvel[world.v_adr])
                grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))

                # Read live physical Leader arm angles + gripper trigger at 30 Hz (zero torque, passive!)
                phys_leader_deg: np.ndarray | None = None
                phys_leader_grip: float | None = None
                if phys_leader is not None:
                    try:
                        l_dict = phys_leader.bus.sync_read("Present_Position")
                        phys_leader_deg = np.array([float(l_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                        phys_leader_grip = float(l_dict["gripper"])
                    except Exception as exc:
                        phys_leader_msg = f"实体主臂通信中断（已切回虚拟滑块）：{exc}"
                        try:
                            phys_leader.bus.disconnect(disable_torque=False)
                        except Exception:
                            pass
                        phys_leader = None
                        phys_leader_port = ""
                        leader_source = "virtual"
                        if self.fsm.mode == HarnessMode.TELEOP:
                            self.fsm.enter_hold(q_cmd_prev_deg, grip_meas_pct, reason="实体主臂断开 · 自动定住 (HOLD)")

                active_leader_deg = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                active_leader_grip = (
                    phys_leader_grip if (leader_source == "physical" and phys_leader_grip is not None) else self._virtual_grip_pct
                )

                # Drain queued operator commands with live Single-Source-of-Truth capability enforcement
                while self._cmd_queue:
                    cmd, item = self._cmd_queue.popleft()
                    pl = item["payload"]
                    blockers: list[str] = []
                    extra_res: dict[str, Any] = {}
                    pose_locked = (self._workflow_stage == "rl") or self._estop_active or self._retract.active
                    pose_lock_msg = (
                        "紧急停止已激活，禁止调整姿态（请先点击「恢复」）。"
                        if self._estop_active
                        else (
                            "正在平滑回 REST 位姿中，暂不可调整姿态。"
                            if self._retract.active
                            else "当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）。"
                        )
                    )
                    if cmd == "check_leader":
                        if phys_leader is not None:
                            leader_source = "physical"
                            ok, msg = True, f"{phys_leader_msg}（已选为当前主臂输入）"
                        else:
                            phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
                            if phys_leader is not None:
                                leader_source = "physical"
                                ok, msg = True, f"实体主臂连接成功：{phys_leader_msg}"
                            else:
                                ok, msg = False, phys_leader_msg
                    elif cmd == "set_sim_leader_source":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            want = str(pl.get("source", "virtual")).strip().lower()
                            if want == "physical":
                                if phys_leader is None:
                                    phys_leader, phys_leader_port, phys_leader_msg = _try_connect_phys_leader()
                                if phys_leader is not None:
                                    leader_source = "physical"
                                    if self.fsm.mode == HarnessMode.TELEOP:
                                        self.fsm.enter_hold(q_cmd_prev_deg, grip_meas_pct, reason="切换实体主臂 · 先定住 (HOLD)")
                                    ok, msg = True, f"已切换为实体主臂控制：{phys_leader_msg}"
                                else:
                                    ok, msg = False, phys_leader_msg
                            else:
                                leader_source = "virtual"
                                self._virtual_leader_deg = q_meas_deg.copy()
                                self._virtual_grip_pct = grip_meas_pct
                                ok, msg = True, "已切换为网页虚拟主臂滑块（已同步当前仿真姿态）。"
                    elif cmd == "sim_snap_to_leader":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            q_c = world.snap_arm_to_deg(active_leader_deg, active_leader_grip)
                            _reset_delay_to(q_c)
                            self.fsm.enter_hold(q_c, active_leader_grip, reason="仿真臂已同步到主臂当前姿态（偏差 0.0°）")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "仿真臂已同步到主臂当前姿态（偏差 0.0°），现在点击「切换遥操 TELEOP」即可带动仿真！"
                    elif cmd == "sim_reset_rest":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            self._prepare_started = False
                            world.cancel_ball_drag(park=False)
                            q_rest, g_rest = world.reset_to_rest()
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            last_blade_found = False
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rest.copy()
                            self._virtual_grip_pct = g_rest
                            _reset_delay_to(q_rest)
                            self.fsm.enter_hold(q_rest, g_rest, reason="仿真已重置为 REST 姿态 · 球拍归位桌面支架")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "仿真已重置为 REST 休息姿态，自由球拍已放回桌面支架。"
                    elif cmd in ("sim_reset_ready", "sim_quick_grasp_ready"):
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            world.cancel_ball_drag(park=False)
                            q_rdy, g_rdy = world.reset_to_ready_grasped()
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rdy.copy()
                            self._virtual_grip_pct = g_rdy
                            _reset_delay_to(q_rdy)
                            leader_source = "virtual"
                            self._prepare_started = True
                            self.fsm.enter_hold(q_rdy, g_rdy, reason="已快捷持拍就绪 · 请点击「Prepare Complete」进入 RL Mode")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            grip_meas_pct = _grip_rad_to_pct(float(world.d.qpos[world.grip_qadr]))
                            ok, msg = True, "已快捷持拍到 Ready 姿态，现在请点击「Prepare Complete」进入 RL Mode！"
                    elif cmd == "sim_teleop_pose":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            if "q_deg" in pl and len(pl["q_deg"]) == 5:
                                self._virtual_leader_deg = np.asarray(pl["q_deg"], dtype=np.float64)
                                leader_source = "virtual"
                            if "grip_pct" in pl:
                                self._virtual_grip_pct = float(np.clip(float(pl["grip_pct"]), 0.0, 100.0))
                                leader_source = "virtual"
                            if pl.get("preset") == "ready":
                                q_rdy, g_rdy = world.reset_to_ready_grasped()
                                self._blade_visible_consec = 0
                                self._virtual_leader_deg = q_rdy.copy()
                                self._virtual_grip_pct = g_rdy
                                _reset_delay_to(q_rdy)
                                self.fsm.enter_hold(q_rdy, g_rdy, reason="已快捷持拍到水平 Ready 姿态 (HOLD)")
                            ok, msg = True, "主臂目标姿态已更新。"
                    elif cmd == "sim_align_leader":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        elif leader_source == "physical" and phys_leader_deg is not None:
                            q_c = world.snap_arm_to_deg(phys_leader_deg, phys_leader_grip or grip_meas_pct)
                            _reset_delay_to(q_c)
                            self.fsm.enter_hold(q_c, grip_meas_pct, reason="仿真臂已同步对齐实体主臂姿态（偏差 0.0°）")
                            q_meas_deg = np.rad2deg(world.d.qpos[world.q_adr])
                            ok, msg = True, "已将仿真臂同步对齐到实体主臂当前姿态（偏差 0.0°），可直接切换 TELEOP！"
                        else:
                            self._virtual_leader_deg = q_meas_deg.copy()
                            ok, msg = True, "已将虚拟主臂对齐到从臂当前姿态（偏差 0.0°），可随时切入 TELEOP。"
                    elif cmd == "sim_offset_leader":
                        if pose_locked:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            leader_source = "virtual"
                            off = float(pl.get("offset_deg", 24.0))
                            signed_off = -abs(off) if (q_meas_deg[2] + abs(off) > 90.0) else abs(off)
                            self._virtual_leader_deg = q_meas_deg.copy()
                            self._virtual_leader_deg[2] = float(np.clip(q_meas_deg[2] + signed_off, -90.0, 90.0))
                            ok, msg = True, f"已将虚拟主臂肘关节偏移 {signed_off:+.0f}°（可测试主从距离过远拒绝切换 TELEOP）。"
                    elif cmd == "sim_pick_ball_3d":
                        nx = float(pl.get("nx", 0.5))
                        ny = float(pl.get("ny", 0.5))
                        hit = world.raycast_hit_ball(nx, ny)
                        extra_res["hit"] = bool(hit)
                        ok, msg = True, ("已抓住 3D 物理白球，松手自由落体" if hit else "未命中 3D 白球")
                    elif cmd == "sim_drag_ball_3d":
                        action = str(pl.get("action", "move")).strip().lower()
                        nx = float(pl.get("nx", 0.5))
                        ny = float(pl.get("ny", 0.5))
                        hover_mm = float(pl.get("height_mm", pl.get("drop_height_mm", 50.0)))
                        if action == "cancel":
                            world.cancel_ball_drag(park=True)
                            self._sim_has_ball = False
                            ok, msg = True, "已取消 3D 拖球。"
                        else:
                            hit = world.raycast_to_blade_plane(nx, ny, hover_height_mm=hover_mm)
                            extra_res.update(
                                {
                                    "hit": hit["hit"],
                                    "on_blade": hit["on_blade"],
                                    "u_mm": hit["u_mm"],
                                    "w_mm": hit["w_mm"],
                                    "dist_mm": hit["dist_mm"],
                                    "drop_gap_mm": hit["drop_gap_mm"],
                                }
                            )
                            if action == "move":
                                if hit["hit"]:
                                    world.set_ball_preview_3d(
                                        np.asarray(hit["world_pos"], dtype=np.float64),
                                        on_blade=hit["on_blade"],
                                        u_mm=hit["u_mm"],
                                        w_mm=hit["w_mm"],
                                        land_pos=np.asarray(hit["land_pos"], dtype=np.float64),
                                        drop_gap_mm=hit["drop_gap_mm"],
                                    )
                                    self._sim_has_ball = True
                                ok, msg = True, f"3D 悬停落高 {hit['drop_gap_mm']:.0f} mm"
                            elif action == "drop":
                                if hit["hit"]:
                                    world.set_ball_preview_3d(
                                        np.asarray(hit["world_pos"], dtype=np.float64),
                                        on_blade=hit["on_blade"],
                                        u_mm=hit["u_mm"],
                                        w_mm=hit["w_mm"],
                                        land_pos=np.asarray(hit["land_pos"], dtype=np.float64),
                                        drop_gap_mm=hit["drop_gap_mm"],
                                    )
                                on_blade_rel, u_rel, w_rel, gap_rel = world.release_ball_drag_physically()
                                self._sim_has_ball = True
                                if on_blade_rel:
                                    ok, msg = (
                                        True,
                                        f"松手自由落体！白球从拍面上方 {gap_rel:.0f} mm 处垂直落下 ({u_rel:+.0f}, {w_rel:+.0f}) mm",
                                    )
                                else:
                                    self._trail_mm.clear()
                                    ok, msg = (
                                        True,
                                        f"松手自由落体！白球在拍面外自然掉落桌面（h={gap_rel:.0f} mm），可在 3D 视图抓起或从右侧重拖。",
                                    )
                            else:
                                ok, msg = False, f"不支持的 3D 拖球动作: {action}"
                    elif cmd == "sim_drop_ball":
                        if not world.paddle_grasped:
                            ok, msg = False, "尚未持拍，请先抓取桌面球拍（或点击「🏓 快捷持拍」）后再放白球到拍面。"
                            blockers = [msg]
                        else:
                            world.cancel_ball_drag(park=False)
                            u_mm = float(pl.get("u_mm", world.rng.uniform(-16.0, 16.0)))
                            w_mm = float(pl.get("w_mm", world.rng.uniform(-16.0, 16.0)))
                            height_mm = float(pl.get("height_mm", 6.0))
                            speed_mps = float(pl.get("speed_mps", 0.015))
                            world.spawn_ball_on_blade(u_mm=u_mm, w_mm=w_mm, height_mm=height_mm, speed_mps=speed_mps)
                            self._sim_has_ball = True
                            ok, msg = True, f"已将白球放至拍面 ({u_mm:+.0f}, {w_mm:+.0f}) mm（落高 {height_mm:.0f} mm）"
                    elif cmd == "sim_nudge_ball":
                        if self._sim_has_ball:
                            _, _, u_ax, w_ax = world.blade_frame()
                            if "dv_u_mps" in pl or "dv_w_mps" in pl:
                                dv_u = float(np.clip(float(pl.get("dv_u_mps", 0.0)), -0.35, 0.35))
                                dv_w = float(np.clip(float(pl.get("dv_w_mps", 0.0)), -0.35, 0.35))
                                world.d.qvel[world.ball_vadr : world.ball_vadr + 3] += dv_u * u_ax + dv_w * w_ax
                                ok, msg = True, f"已对白球施加定向弹拨 ({dv_u:+.2f}, {dv_w:+.2f}) m/s"
                            else:
                                ang = float(world.rng.uniform(0.0, 2.0 * math.pi))
                                dv = float(pl.get("dv_mps", 0.14))
                                world.d.qvel[world.ball_vadr : world.ball_vadr + 3] += dv * (math.cos(ang) * u_ax + math.sin(ang) * w_ax)
                                ok, msg = True, f"已对白球施加 {dv:.2f} m/s 随机扰动"
                        else:
                            ok, msg = False, "拍面上还没有白球，请在左侧 MuJoCo 3D 视图中拖放白球到拍面。"
                    elif cmd == "sim_camera_orbit":
                        if pl.get("reset"):
                            world.reset_camera()
                        else:
                            world.cam3d.azimuth = float((world.cam3d.azimuth + float(pl.get("d_azimuth", 0.0))) % 360.0)
                            world.cam3d.elevation = float(np.clip(world.cam3d.elevation + float(pl.get("d_elevation", 0.0)), -80.0, -5.0))
                            world.cam3d.distance = float(np.clip(world.cam3d.distance + float(pl.get("d_distance", 0.0)), 0.30, 1.15))
                        ok, msg = True, "3D camera updated."
                    elif cmd == "sim_camera_preset":
                        preset = str(pl.get("preset", "default")).strip().lower()
                        world.apply_camera_preset(preset)
                        ok, msg = True, f"3D camera preset: {preset}"
                    elif cmd == "sim_remove_ball":
                        world.cancel_ball_drag(park=True)
                        self._sim_has_ball = False
                        self._trail_mm.clear()
                        ok, msg = True, "已移走白球（验证落球立刻定住）"
                    elif cmd == "sim_randomize_grasp":
                        if pose_locked or self.fsm.mode == HarnessMode.RL_ACTIVE:
                            ok, msg, blockers = False, pose_lock_msg, [pose_lock_msg]
                        else:
                            self._prepare_stable_s = 0.0
                            world.cancel_ball_drag(park=False)
                            new_seed = int(pl.get("seed", world.rng.integers(1, 999_999)))
                            q_rdy, g_rdy = world.reset_to_ready_grasped(dr_seed=new_seed)
                            self._sim_has_ball = False
                            self._blade_visible_consec = 0
                            self._trail_mm.clear()
                            self._virtual_leader_deg = q_rdy.copy()
                            self._virtual_grip_pct = g_rdy
                            _reset_delay_to(q_rdy)
                            self.fsm.enter_hold(q_rdy, g_rdy, reason=f"随机夹紧抓姿 seed={new_seed}")
                            ok, msg = True, f"已随机物理夹紧抓姿（抓歪 {world.grasp_tilt_deg:.1f}° · 5V限幅 {world.torque_cap_nm:.2f} Nm）。"
                    else:
                        if cmd in ("hold", "estop", "return_to_rest", "complete_prepare", "cancel_rl_mode") and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg}
                        if cmd == "level_paddle" and world.paddle_grasped:
                            pl = {**pl, "_live_blade_fk": world.live_blade_fk()}
                        if cmd == "return_to_rest":
                            world.cancel_ball_drag(park=True)
                            self._sim_has_ball = False
                            pl = {**pl, "_sim_paddle_grasped": world.paddle_grasped}
                        if cmd == "estop":
                            world.cancel_ball_drag(park=False)
                        cur_l = phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                        cmd_caps, _, _, _, _, _ = _compute_sim_caps(q_meas_deg, grip_meas_pct, cur_l, last_volt_6, last_temp_6)
                        ok, msg, blockers = self._apply_common_command(
                            cmd, pl, q_meas_deg, grip_meas_pct, cur_l, cmd_caps, t0, wall_s
                        )
                    item["res"]["ok"] = ok
                    item["res"]["msg"] = msg
                    if extra_res:
                        item["res"].update(extra_res)
                    if blockers:
                        item["res"]["blockers"] = blockers
                    item["evt"].set()

                # Re-sync active_leader_deg in case command switched leader_source or updated virtual leader
                active_leader_deg = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                active_leader_grip = (
                    phys_leader_grip if (leader_source == "physical" and phys_leader_grip is not None) else self._virtual_grip_pct
                )

                # Step Alice System 0 3-waypoint Return-to-Rest trajectory if active; else pop Cartesian ramp
                if self._retract.active and self.fsm.mode == HarnessMode.HOLD:
                    rt = self._retract.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = rt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(rt.grip_target_pct)
                    self.fsm._last_event = self._retract._last_msg
                    if rt.release_sim_paddle_now and world.paddle_grasped:
                        world.force_release_paddle_onto_cradle()
                        world.park_ball()
                        self._sim_has_ball = False
                        self._trail_mm.clear()
                    if rt.done:
                        self._virtual_leader_deg = q_meas_deg.copy()
                        self._virtual_grip_pct = grip_meas_pct
                        self._retract_torque_off_on_done = False
                        self._workflow_stage = "prepare"
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                # Render HD 640x480 wrist RGB -> run exact real white-ball detector + Poly2/MLP mapper
                wrist_bgr = world.render_wrist_bgr()
                det = detect_white_ball_on_blade(wrist_bgr)
                p_est, vis_ok = self._predict_ball(det)
                last_blade_found = bool(det.blade_found)
                self._blade_visible_consec = (self._blade_visible_consec + 1) if det.blade_found else 0
                if tick % 2 == 0:
                    self._last_vision_diag = compute_wrist_vision_diag(wrist_bgr, det, self._blade_visible_consec)

                # Simulated 5 V telemetry derived directly from MuJoCo actuator forces (with 5 V rail RC smoothing)
                frc_nm = np.abs(world.d.actuator_force[world.act_ids])
                load_5 = np.clip(frc_nm / max(0.2, world.torque_cap_nm) * 100.0, 0.0, 100.0)
                g_load = 22.0 if world.paddle_grasped else 6.0
                load_6 = np.r_[load_5, g_load]
                cur_6 = load_6 * 8.5
                v_raw = max(4.35, 5.05 - 0.00022 * float(np.sum(cur_6)))
                v_sag = 0.80 * float(last_volt_6[0]) + 0.20 * v_raw
                volt_6 = np.full(6, v_sag, dtype=np.float64)
                temp_6 = np.full(6, 33.5 + 0.05 * float(load_6[2]), dtype=np.float64)
                last_volt_6 = volt_6
                last_temp_6 = temp_6

                # Keep sim_has_ball True whenever the physical ball is active in the workspace (paddle OR desk)
                if self._sim_has_ball:
                    bpos = world.d.qpos[world.ball_qadr : world.ball_qadr + 3]
                    if (not world.ball_is_in_scene()) or math.hypot(float(bpos[0]), float(bpos[1])) > 1.5:
                        self._sim_has_ball = False

                step_in = StepInput(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=vis_ok,
                    blade_visible=det.blade_found,
                    voltage_v=volt_6,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=temp_6,
                    leader_deg=active_leader_deg,
                    leader_grip_pct=active_leader_grip,
                )
                out = self.fsm.step(step_in, wall_s=wall_s)

                # Orientation-gated smooth physical grasp engage / release controlled by Leader gripper trigger in TELEOP!
                grasp_evt, grasp_state = world.update_grasp(
                    out.grip_target_pct,
                    in_teleop=(out.mode == HarnessMode.TELEOP),
                    q_meas_deg=q_meas_deg,
                )
                if grasp_evt:
                    self.fsm._last_event = grasp_evt
                world.advance_weld_blend()

                # Apply delayed command in MuJoCo physics
                q_cmd_now_deg = out.q_target_deg.copy()
                q_cmd_now_deg[3] = float(np.clip(q_cmd_now_deg[3], -90.0, 85.0))
                if out.mode == HarnessMode.RL_ACTIVE:
                    delay_q.append(q_cmd_now_deg)
                    q_applied_deg = delay_q.popleft()
                else:
                    delay_q.clear()
                    for _ in range(max(1, self.cfg.sim_latency)):
                        delay_q.append(q_cmd_now_deg.copy())
                    q_applied_deg = q_cmd_now_deg

                if out.torque_enabled:
                    world.d.ctrl[world.act_ids] = np.deg2rad(q_applied_deg)
                    if world.paddle_grasped:
                        # Lock jaw cleanly on handle in HOLD/RL; allow opening in TELEOP to release
                        g_cmd = GRIPPER_CLAMPED_RAD if out.mode != HarnessMode.TELEOP else max(GRIPPER_CLAMPED_RAD, _grip_pct_to_rad(out.grip_target_pct))
                        world.d.ctrl[world.grip_act] = g_cmd
                    else:
                        world.d.ctrl[world.grip_act] = _grip_pct_to_rad(out.grip_target_pct)
                else:
                    world.d.ctrl[world.act_ids] = world.d.qpos[world.q_adr]
                    world.d.ctrl[world.grip_act] = world.d.qpos[world.grip_qadr]
                q_cmd_prev_deg = q_cmd_now_deg

                for _ in range(world.n_substeps):
                    if world.ball_dragging:
                        world.apply_ball_drag_pin()
                    mujoco.mj_step(world.m, world.d)
                if world.ball_dragging:
                    world.apply_ball_drag_pin()
                    mujoco.mj_forward(world.m, world.d)

                # Clean HD frames for Web UI; keep HUD banner on archived MP4
                wrist_clean = draw_detection_overlay(wrist_bgr, det, label="", banner_above=False)
                wrist_hud = draw_detection_overlay(
                    wrist_bgr,
                    det,
                    f"SIM WRIST [{out.mode.value}] | dist={out.dist_est_mm:.1f}mm | t={out.balance_s:.1f}s",
                    banner_above=True,
                )

                # Recorder hooks
                if out.run_started is not None:
                    self.recorder.start_run(out.run_started)
                if out.mode == HarnessMode.RL_ACTIVE:
                    self.recorder.push_tick(
                        {
                            "t_s": out.balance_s,
                            "q_deg": q_meas_deg.copy(),
                            "q_target_deg": q_cmd_now_deg.copy(),
                            "action_rl": out.action_rl.copy(),
                            "ball_obs": out.ball_obs_4d.copy(),
                            "dist_mm": out.dist_est_mm,
                            "voltage_v": volt_6.copy(),
                            "current_ma": cur_6.copy(),
                            "load_pct": load_6.copy(),
                            "temp_c": temp_6.copy(),
                        },
                        wrist_bgr=wrist_hud,
                    )
                if out.run_ended is not None:
                    self.recorder.end_run(out.run_ended)

                # Encode crisp HD MJPEG frames (15 Hz: 640x480 wrist Q90 + 960x720 4xMSAA 3D Twin Q92)
                if tick % 2 == 0:
                    arm_bgr = world.render_3d_bgr()
                    j_w = _encode_jpg(wrist_clean, 90)
                    j_m = _encode_jpg(arm_bgr, 92)
                    with self._jpg_lock:
                        self._jpg_wrist = j_w
                        self._jpg_mujoco = j_m

                # Live telemetry, FK (blade when grasped, gripper when ungrasped), & unified capabilities
                grip_fk = world.live_gripper_fk()
                u_gt_m, w_gt_m, _, _ = world.ball_in_blade()
                uw_mm = [round(float(out.ball_obs_4d[0] * BLADE_RADIUS_M * 1000.0), 1), round(float(out.ball_obs_4d[1] * BLADE_RADIUS_M * 1000.0), 1)]
                if vis_ok:
                    self._trail_mm.append(uw_mm)
                duty_s = (t0 - self._torque_on_since) if self._torque_on_since is not None else 0.0
                active_leader_now = (
                    phys_leader_deg if (leader_source == "physical" and phys_leader_deg is not None) else self._virtual_leader_deg
                )
                caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_sim_caps(
                    q_meas_deg, grip_meas_pct, active_leader_now, volt_6, temp_6
                )
                self._step_workflow_supervisor(
                    dt=dt,
                    now_s=t0,
                    wall_s=wall_s,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_hold_ref_deg=q_cmd_prev_deg,
                    blade_fk_eval=blade_fk_eval,
                    caps=caps,
                    out=out,
                    vis_ok=bool(vis_ok),
                    blade_found=bool(det.blade_found),
                    wrist_cam_ok=True,
                    min_v=float(np.min(volt_6)),
                    max_t=float(np.max(temp_6)),
                    dragging_3d=bool(world.ball_dragging),
                )
                # Refresh capabilities immediately if workflow supervisor just auto-entered RL or re-armed
                if self.fsm.mode != out.mode:
                    caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_sim_caps(
                        q_meas_deg, grip_meas_pct, active_leader_now, volt_6, temp_6
                    )
                src_label = "实体主臂" if leader_source == "physical" else "虚拟主臂"
                grasp_pub = {k: v for k, v in grasp_state.items() if k != "proj_x"}
                prep_prog = min(1.0, self._prepare_stable_s / max(0.05, float(self.cfg.prepare_auto_rl_hold_s)))
                rearm_prog = min(1.0, self._rl_rearm_clear_s / max(0.2, float(self.cfg.rl_auto_rearm_cooldown_s)))

                with self._state_lock:
                    self._snapshot.update(caps.to_state_dict())
                    self._snapshot.update(
                        {
                            "mode": self.fsm.mode.value,
                            "workflow_stage": self._workflow_stage,
                            "rl_substate": self._rl_substate,
                            "prepare_started": bool(self._prepare_started),
                            "rl_policy_enabled": bool(self._rl_policy_enabled),
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else None
                            ),
                            "prepare_auto_rl_progress": round(float(prep_prog), 2),
                            "prepare_auto_rl_hold_s": float(self.cfg.prepare_auto_rl_hold_s),
                            "rl_rearm_progress": round(float(rearm_prog), 2),
                            "rl_rearm_cooldown_s": float(self.cfg.rl_auto_rearm_cooldown_s),
                            "estop_active": bool(self._estop_active),
                            "estop_return_stage": self._estop_return_stage,
                            "retract_state": self._retract.status_dict(),
                            "sim_dragging_ball_3d": bool(world.ball_dragging),
                            "mapper_type": self.cfg.mapper_type,
                            "auto_stop_at_10s": self.cfg.auto_stop_at_10s,
                            "torque_enabled": out.torque_enabled,
                            "leader_connected": True,
                            "leader_source": leader_source,
                            "phys_leader_connected": phys_leader is not None,
                            "phys_leader_port": phys_leader_port,
                            "phys_leader_msg": phys_leader_msg,
                            "leader_deg": [round(float(x), 2) for x in active_leader_now],
                            "leader_max_diff_deg": l_max_diff,
                            "leader_worst_joint": l_worst,
                            "leader_joint_diffs_deg": l_diffs,
                            "leader_aligned": bool(l_aligned),
                            "teleop_align_limit_deg": float(self.cfg.teleop_max_align_deg),
                            "leader_status_msg": (
                                f"{src_label}已对齐 (最大差 {l_max_diff:.1f}°)"
                                if l_aligned
                                else f"{src_label}偏移过大：{l_worst} 差 {l_max_diff:.1f}° > {self.cfg.teleop_max_align_deg:.0f}°"
                            ),
                            "event_msg": self.fsm._last_event,
                            "q_deg": [round(float(x), 2) for x in q_meas_deg],
                            "q_target_deg": [round(float(x), 2) for x in q_cmd_now_deg],
                            "grip_pct": round(grip_meas_pct, 1),
                            "gripper_locked": bool(world.paddle_grasped),
                            "fk_frame": "blade" if world.paddle_grasped else "gripper",
                            "blade_fk": blade_fk_eval if world.paddle_grasped else None,
                            "gripper_fk": grip_fk,
                            "ball_visible": bool(vis_ok),
                            "blade_visible": bool(det.blade_found),
                            "ball_uw_mm": uw_mm,
                            "ball_vel_mm_s": [round(float(out.ball_obs_4d[2] * 500.0), 1), round(float(out.ball_obs_4d[3] * 500.0), 1)],
                            "dist_mm": round(float(out.dist_est_mm), 1),
                            "trail_mm": list(self._trail_mm),
                            "balance_s": round(float(out.balance_s), 2),
                            "armed_wait_s": round(float(out.armed_wait_s), 2),
                            "sag_cal_progress": round(float(out.sag_cal_progress), 2),
                            "arm_consec_count": int(out.arm_consec_count),
                            "lost_consec_count": int(out.lost_consec_count),
                            "passed_10s_live": bool(out.passed_10s_live),
                            "voltage_v": [round(float(x), 2) for x in volt_6],
                            "current_ma": [round(float(x), 1) for x in cur_6],
                            "load_pct": [round(float(x), 1) for x in load_6],
                            "temp_c": [round(float(x), 1) for x in temp_6],
                            "min_voltage_v": round(float(np.min(volt_6)), 2),
                            "max_temp_c": round(float(np.max(temp_6)), 1),
                            "loop_hz": round(float(hz_ema), 1),
                            "torque_duty_s": round(float(duty_s), 1),
                            "cooldown_warn": duty_s >= self.cfg.cooldown_warn_s,
                            "safety_alerts": [],
                            "vision_diag": self._last_vision_diag,
                            "hw_health": {
                                "hw_fault": False,
                                "fault_msg": "",
                                "follower_ok": True,
                                "wrist_cam_ok": True,
                                "wrist_cam_age_ms": 0.0,
                                "top_cam_ok": False,
                            },
                            "sim_has_ball": self._sim_has_ball,
                            "sim_ball_gt_uw_mm": [round(float(u_gt_m * 1000.0), 1), round(float(w_gt_m * 1000.0), 1)],
                            "sim_paddle_grasped": bool(world.paddle_grasped),
                            "sim_handle_dist_mm": grasp_state["handle_dist_mm"],
                            "sim_grasp_hint": grasp_state["hint_zh"],
                            "sim_grasp_state": grasp_pub,
                            "sim_grasp_tilt_deg": round(float(world.grasp_tilt_deg), 2),
                            "sim_torque_cap_nm": round(float(world.torque_cap_nm), 2),
                        }
                    )

                tick += 1
                sleep_s = dt_target - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            if phys_leader is not None:
                try:
                    phys_leader.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
            world.close()


class RealHarnessBackend(BaseHarnessController):
    """Real 5 V SO-101 Hardware Backend: dedicated 30 Hz bus thread + decoupled 15 Hz MuJoCo 3D twin."""

    def __init__(
        self,
        cfg: HarnessConfig,
        *,
        follower_factory: Any = None,
        leader_factory: Any = None,
        cams_factory: Any = None,
        enable_twin: bool = True,
    ) -> None:
        super().__init__(cfg)
        self.guard = ArmSafetyGuard(
            ArmSafetyConfig(
                temp_warn_c=cfg.temp_warn_c,
                temp_stop_c=cfg.temp_stop_c,
                voltage_warn_v=cfg.volt_warn_v,
            ),
            GripperGuardConfig(),
        )
        self._follower_factory = follower_factory
        self._leader_factory = leader_factory
        self._cams_factory = cams_factory
        self._enable_twin = bool(enable_twin)
        self._ctrl_thread: threading.Thread | None = None
        self._twin_thread: threading.Thread | None = None
        self._q_mirror_lock = threading.Lock()
        self._q_mirror_deg = np.rad2deg(load_nominal_ready_q_rad(cfg.cn2_config))
        self._grip_mirror_pct = 70.0
        self._paddle_grasped_mirror = False
        self._ball_mirror_uw: tuple[float, float] | None = None
        self._twin_cam_az = 135.0
        self._twin_cam_el = -22.0
        self._twin_cam_dist = 0.62

    def start(self) -> None:
        self._stop_evt.clear()
        self._ctrl_thread = threading.Thread(target=self._control_loop, name="RealMotor30Hz", daemon=True)
        self._ctrl_thread.start()
        if self._enable_twin:
            self._twin_thread = threading.Thread(target=self._twin_render_loop, name="RealTwinRender", daemon=True)
            self._twin_thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._ctrl_thread is not None:
            self._ctrl_thread.join(timeout=4.0)
        if self._twin_thread is not None:
            self._twin_thread.join(timeout=3.0)
        self.recorder.close()

    def _twin_render_loop(self) -> None:
        """Separate thread owning its own HD MuJoCo EGL context (960x720 4x MSAA) to mirror real robot joints in 3D."""
        m = mujoco.MjModel.from_xml_path(str(self.cfg.sim_scene_xml))
        d = mujoco.MjData(m)
        q_adr = np.array([m.joint(j).qposadr[0] for j in ARM_JOINTS], dtype=np.int32)
        grip_qadr = int(m.joint("gripper").qposadr[0])
        paddle_qadr = int(m.joint("paddle_free").qposadr[0])
        ball_qadr = int(m.joint("ball_joint").qposadr[0])
        gripper_bid = int(m.body("gripper").id)
        blade_site = int(m.site("blade_center").id)
        R_rel = np.zeros(9, dtype=np.float64)
        mujoco.mju_quat2Mat(R_rel, _NOMINAL_PADDLE_REL_QUAT)
        R_rel = R_rel.reshape(3, 3)
        ren = mujoco.Renderer(m, height=720, width=960)
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.21, 0.0, 0.14]
        cam.distance = 0.62
        cam.azimuth = 132
        cam.elevation = -24
        try:
            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                with self._q_mirror_lock:
                    q_deg = self._q_mirror_deg.copy()
                    g_pct = self._grip_mirror_pct
                    p_grasped = self._paddle_grasped_mirror
                    b_uw = self._ball_mirror_uw
                    cam.azimuth = self._twin_cam_az
                    cam.elevation = self._twin_cam_el
                    cam.distance = self._twin_cam_dist
                mujoco.mj_resetData(m, d)
                d.qpos[q_adr] = np.deg2rad(q_deg)
                d.qpos[grip_qadr] = _grip_pct_to_rad(g_pct)
                mujoco.mj_forward(m, d)
                if p_grasped:
                    g_pos = d.xpos[gripper_bid]
                    g_mat = d.xmat[gripper_bid].reshape(3, 3)
                    q_w = np.zeros(4, dtype=np.float64)
                    mujoco.mju_mat2Quat(q_w, (g_mat @ R_rel).ravel())
                    d.qpos[paddle_qadr : paddle_qadr + 3] = g_pos + g_mat @ _NOMINAL_PADDLE_REL_POS
                    d.qpos[paddle_qadr + 3 : paddle_qadr + 7] = q_w
                else:
                    d.qpos[paddle_qadr : paddle_qadr + 3] = _PADDLE_DESK_POS
                    d.qpos[paddle_qadr + 3 : paddle_qadr + 7] = _PADDLE_DESK_QUAT
                mujoco.mj_forward(m, d)
                if b_uw is not None and p_grasped:
                    c = d.site_xpos[blade_site]
                    R = d.site_xmat[blade_site].reshape(3, 3)
                    d.qpos[ball_qadr : ball_qadr + 3] = c + R[:, 2] * 0.020 + R[:, 1] * (b_uw[0] * 1e-3) + R[:, 0] * (b_uw[1] * 1e-3)
                else:
                    d.qpos[ball_qadr : ball_qadr + 3] = _BALL_PARK_POS
                mujoco.mj_forward(m, d)
                ren.update_scene(d, camera=cam)
                arm_bgr = cv2.cvtColor(ren.render(), cv2.COLOR_RGB2BGR)
                jpg = _encode_jpg(arm_bgr, 90)
                with self._jpg_lock:
                    self._jpg_mujoco = jpg
                sleep_s = (1.0 / 15.0) - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        finally:
            ren.close()

    def _control_loop(self) -> None:
        cams: dict[str, Any] = {}
        follower = None
        leader = None
        leader_status_msg = "未配置主臂端口"
        torque_hw_on = False
        try:
            if self._cams_factory is not None:
                cams = dict(self._cams_factory(self.cfg))
            else:
                cam_path = self.cfg.cameras_json or auto_discover_cameras_json()
                if cam_path and cam_path.exists():
                    cam_specs = json.loads(cam_path.read_text(encoding="utf-8"))
                    for cname in ("wrist", "top"):
                        if cname in cam_specs and cam_specs[cname].get("index_or_path"):
                            try:
                                cams[cname] = _CamGrabber(cam_specs[cname])
                            except Exception as exc:
                                if cname == "wrist":
                                    raise RuntimeError(f"无法打开腕部摄像头 (wrist): {exc}") from exc
            if "wrist" not in cams:
                raise RuntimeError("真机模式需要有效的腕部摄像头 (wrist)，请检查 cameras.json。")

            f_cal_dir = self.cfg.follower_calibration_dir or auto_discover_calibration_dir("follower", self.cfg.follower_id)
            l_cal_dir = self.cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.cfg.leader_id)

            if self._follower_factory is not None:
                follower = self._follower_factory(self.cfg)
            else:
                # Lazy import so `--mode sim` and unit tests never require LeRobot hardware packages
                from lerobot.robots.so_follower.config_so_follower import SO101FollowerConfig
                from lerobot.robots.so_follower.so_follower import SO101Follower

                follower = SO101Follower(
                    SO101FollowerConfig(
                        port=self.cfg.follower_port,
                        id=self.cfg.follower_id,
                        calibration_dir=f_cal_dir,
                        use_degrees=True,
                        disable_torque_on_disconnect=False,
                        position_p_coefficient=self.cfg.arm_kp,
                        position_d_coefficient=self.cfg.arm_kd,
                    )
                )
            follower.bus.connect()
            if not follower.bus.is_calibrated:
                raise RuntimeError(
                    f"从臂 {self.cfg.follower_port} 的舵机 EEPROM 与标定档 {self.cfg.follower_id}.json 不一致（可能主从臂串口接反）。"
                )

            def _try_connect_leader() -> tuple[Any, str]:
                if self._leader_factory is not None:
                    return self._leader_factory(self.cfg)
                if not (self.cfg.leader_port or "").strip():
                    return None, "未配置主臂端口（HOLD / 笛卡尔 / RL 仍可用）"
                try:
                    from lerobot.teleoperators.so_leader.config_so_leader import SO101LeaderConfig
                    from lerobot.teleoperators.so_leader.so_leader import SO101Leader

                    ld = SO101Leader(
                        SO101LeaderConfig(
                            port=self.cfg.leader_port,
                            id=self.cfg.leader_id,
                            calibration_dir=l_cal_dir,
                            use_degrees=True,
                        )
                    )
                    ld.bus.connect()
                    if not ld.bus.is_calibrated:
                        ld.bus.disconnect(disable_torque=False)
                        return None, f"主臂 {self.cfg.leader_port} 标定不匹配（可能串口接反）"
                    ld.configure()  # torque OFF so Leader moves freely by hand
                    return ld, "主臂已连接（请对齐后切换遥操）"
                except Exception as exc:
                    return None, f"主臂未就绪：{exc}"

            leader, leader_status_msg = _try_connect_leader()

            dt_target = 1.0 / self.cfg.fps
            f_pos = follower.bus.sync_read("Present_Position")
            q_prev_deg = np.array([float(f_pos[j]) for j in ARM_JOINTS], dtype=np.float64)
            grip_init_pct = float(f_pos["gripper"])
            q_cmd_prev_deg = q_prev_deg.copy()

            # Real hardware workflow: immediately lock in HOLD with zero jump upon passing preflight!
            if not self.cfg.dry_run:
                configure_safe_follower_registers(
                    follower.bus,
                    arm_kp=self.cfg.arm_kp,
                    arm_kd=self.cfg.arm_kd,
                    gripper_kp=self.cfg.gripper_kp,
                    gripper_kd=self.cfg.arm_kd,
                    gripper_torque_limit=self.cfg.gripper_torque_limit,
                )
                follower.bus.sync_write("Goal_Position", {m: float(f_pos[m]) for m in ALL_JOINTS})
                follower.bus.enable_torque()
                torque_hw_on = True
                self.fsm.enter_hold(
                    q_prev_deg,
                    grip_init_pct,
                    reason="真机体检通过 · 已原地定住 (HOLD)，可笛卡尔微调或对齐后切 TELEOP",
                )
                self._torque_on_since = time.perf_counter()
            else:
                self.fsm._last_event = "真机只读体检模式 (Dry-Run)：零力矩写入，仅读取姿态与双摄画面。"

            last_v = np.full(6, 5.0, dtype=np.float64)
            last_temp = np.full(6, 30.0, dtype=np.float64)
            last_load_6 = np.zeros(6, dtype=np.float64)
            last_cur_6 = np.zeros(6, dtype=np.float64)
            last_grip_pct = grip_init_pct
            last_blade_found = False
            last_wrist_cam_ok = True
            last_wrist_age_ms = 0.0
            last_top_cam_ok = "top" in cams
            follower_consec_err = 0
            cam_lost_jpg = _placeholder_jpg("WRIST CAM LOST", "USB camera stalled or unplugged")

            def _compute_real_caps(
                q_cur: np.ndarray,
                g_cur: float,
                l_deg: np.ndarray | None,
                v_now: np.ndarray,
                t_now: np.ndarray,
                w_cam_ok: bool,
            ) -> tuple[CapabilityReport, bool, float | None, str | None, list[float], dict[str, float]]:
                l_al, l_md, l_ws, l_df = compute_leader_alignment(
                    q_cur, l_deg, max_align_deg=self.cfg.teleop_max_align_deg
                )
                bfk = self.leveler.blade_fk(q_cur)
                c = evaluate_capabilities(
                    CapabilityInput(
                        backend="real",
                        mode=self.fsm.mode,
                        torque_enabled=self.fsm.torque_enabled and (not self.cfg.dry_run),
                        dry_run=bool(self.cfg.dry_run),
                        hw_fault=self._hw_fault,
                        hw_fault_msg=self._hw_fault_msg,
                        leader_connected=(l_deg is not None),
                        leader_aligned=bool(l_al),
                        leader_max_diff_deg=l_md,
                        leader_worst_joint=l_ws,
                        sim_paddle_grasped=False,
                        gripper_locked=bool(self.guard.gripper_guard.locked),
                        grip_pct=g_cur,
                        blade_visible=last_blade_found,
                        blade_visible_consec=self._blade_visible_consec,
                        wrist_cam_ok=w_cam_ok,
                        blade_fk=bfk,
                        wrist_flex_deg=float(q_cur[3]),
                        min_voltage_v=float(np.min(v_now)),
                        max_temp_c=float(np.max(t_now)),
                        workflow_stage=self._workflow_stage,
                        estop_active=self._estop_active,
                        retract_active=self._retract.active,
                        prepare_started=self._prepare_started,
                        rl_policy_enabled=self._rl_policy_enabled,
                    ),
                    self.cfg,
                )
                return c, l_al, l_md, l_ws, l_df, bfk

            init_caps, _, _, _, _, _ = _compute_real_caps(q_prev_deg, grip_init_pct, None, last_v, last_temp, True)
            with self._state_lock:
                self._snapshot.update(init_caps.to_state_dict())
                self._snapshot.update(
                    {
                        "mode": self.fsm.mode.value,
                        "torque_enabled": torque_hw_on and (not self.cfg.dry_run),
                        "fk_frame": "gripper",
                        "blade_fk": None,
                        "gripper_fk": self.leveler.gripper_fk(q_prev_deg),
                        "event_msg": self.fsm._last_event,
                    }
                )
            self.ready_evt.set()

            t_prev = time.perf_counter()
            hz_ema = self.cfg.fps
            tick = 0

            def _enter_hw_fault(reason: str, now_s: float, wall_s: float) -> None:
                nonlocal follower, torque_hw_on
                if self._hw_fault:
                    return
                self._hw_fault = True
                self._hw_fault_msg = reason
                if self.fsm.mode in (HarnessMode.RL_ACTIVE, HarnessMode.RL_ARMED, HarnessMode.TELEOP):
                    self.fsm.enter_hold(
                        q_cmd_prev_deg,
                        last_grip_pct,
                        now_s=now_s,
                        wall_s=wall_s,
                        reason=reason,
                        outcome_if_rl="SAFETY_STOP",
                    )
                    if self.fsm._pending_run_end is not None:
                        self.recorder.end_run(self.fsm._pending_run_end)
                        self.fsm._pending_run_end = None
                self.fsm._last_event = f"⛔ {reason}（已停止电机写入，安全降级为只读故障态，请检查供电/USB后重连或切回 SIM）"
                torque_hw_on = False
                if follower is not None:
                    try:
                        follower.bus.disconnect(False)
                    except Exception:
                        pass
                    follower = None

            while not self._stop_evt.is_set():
                t0 = time.perf_counter()
                wall_s = time.time()
                dt = max(1e-3, t0 - t_prev)
                t_prev = t0
                hz_ema = 0.9 * hz_ema + 0.1 * (1.0 / dt)

                # If follower serial bus previously died, keep thread alive at 5 Hz draining commands cleanly!
                if self._hw_fault or follower is None:
                    while self._cmd_queue:
                        cmd, item = self._cmd_queue.popleft()
                        pl = item["payload"]
                        if cmd == "sim_camera_orbit":
                            with self._q_mirror_lock:
                                if pl.get("reset"):
                                    self._twin_cam_az, self._twin_cam_el, self._twin_cam_dist = 135.0, -22.0, 0.62
                                else:
                                    self._twin_cam_az = float((self._twin_cam_az + float(pl.get("d_azimuth", 0.0))) % 360.0)
                                    self._twin_cam_el = float(np.clip(self._twin_cam_el + float(pl.get("d_elevation", 0.0)), -80.0, -5.0))
                                    self._twin_cam_dist = float(np.clip(self._twin_cam_dist + float(pl.get("d_distance", 0.0)), 0.32, 1.15))
                            item["res"]["ok"], item["res"]["msg"] = True, "3D digital-twin camera updated."
                        elif cmd == "sim_camera_preset":
                            preset = str(pl.get("preset", "default")).strip().lower()
                            az, el, dist = _resolve_camera_preset(preset)
                            with self._q_mirror_lock:
                                self._twin_cam_az, self._twin_cam_el, self._twin_cam_dist = az, el, dist
                            item["res"]["ok"], item["res"]["msg"] = True, f"3D digital-twin camera preset: {preset}"
                        else:
                            msg = f"从臂串口通信中断（{self._hw_fault_msg}），已禁止硬件写入，请切回 SIM 或检查供电/USB后重连。"
                            item["res"]["ok"], item["res"]["msg"], item["res"]["blockers"] = False, msg, [msg]
                        item["evt"].set()
                    fault_caps, _, _, _, _, _ = _compute_real_caps(
                        q_prev_deg, last_grip_pct, None, last_v, last_temp, False
                    )
                    with self._state_lock:
                        self._snapshot.update(fault_caps.to_state_dict())
                        self._snapshot.update(
                            {
                                "mode": self.fsm.mode.value,
                                "torque_enabled": False,
                                "event_msg": self.fsm._last_event,
                                "loop_hz": 5.0,
                                "safety_alerts": [self._hw_fault_msg],
                                "hw_health": {
                                    "hw_fault": True,
                                    "fault_msg": self._hw_fault_msg,
                                    "follower_ok": False,
                                    "wrist_cam_ok": False,
                                    "wrist_cam_age_ms": last_wrist_age_ms,
                                    "top_cam_ok": False,
                                },
                            }
                        )
                    time.sleep(0.2)
                    continue

                # Resilient 30 Hz follower bus reads (tolerates 1-2 transient glitches; >=3 triggers safe hw_fault)
                try:
                    f_dict = follower.bus.sync_read("Present_Position")
                    ld_raw = follower.bus.sync_read("Present_Load", normalize=False)
                    cur_raw = follower.bus.sync_read("Present_Current", normalize=False)
                    if tick % 6 == 0:
                        vt = follower.bus.sync_read("Present_Voltage", normalize=False)
                        tp = follower.bus.sync_read("Present_Temperature", normalize=False)
                        last_v = np.array([float(vt[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                        last_temp = np.array([float(tp[m]) for m in ALL_JOINTS], dtype=np.float64)
                    follower_consec_err = 0
                except Exception as exc:
                    follower_consec_err += 1
                    if follower_consec_err >= 3:
                        _enter_hw_fault(f"从臂 USB 串口通信中断 ({type(exc).__name__}: {exc})", t0, wall_s)
                    else:
                        time.sleep(0.01)
                    continue

                q_meas_deg = np.array([float(f_dict[j]) for j in ARM_JOINTS], dtype=np.float64)
                grip_meas_pct = float(f_dict["gripper"])
                last_grip_pct = grip_meas_pct
                qd_meas_deg = (q_meas_deg - q_prev_deg) / dt
                q_prev_deg = q_meas_deg.copy()
                load_6 = np.array([_decode_signed_10bit(ld_raw[m]) * 0.1 for m in ALL_JOINTS], dtype=np.float64)
                cur_6 = np.array([float(int(cur_raw[m]) & 0xFFFF) * 6.5 for m in ALL_JOINTS], dtype=np.float64)
                last_load_6 = load_6
                last_cur_6 = cur_6

                l_dict = None
                if leader is not None:
                    try:
                        l_dict = leader.bus.sync_read("Present_Position")
                    except Exception as exc:
                        leader_status_msg = f"主臂通信中断：{exc}"
                        try:
                            leader.bus.disconnect(disable_torque=False)
                        except Exception:
                            pass
                        leader = None
                        if self.fsm.mode == HarnessMode.TELEOP:
                            self.fsm.enter_hold(q_cmd_prev_deg, grip_meas_pct, reason="主臂断开 · 自动原地定住 (HOLD)")
                leader_deg = np.array([float(l_dict[j]) for j in ARM_JOINTS], dtype=np.float64) if l_dict else None
                leader_grip = float(l_dict["gripper"]) if l_dict else None

                # Read wrist & optional top camera with USB unplug / stale-frame detection
                wrist_bgr, _, w_age_s, wrist_cam_ok = cams["wrist"].read_latest_status(stale_timeout_s=0.55)
                last_wrist_cam_ok = bool(wrist_cam_ok)
                last_wrist_age_ms = round(float(w_age_s * 1000.0), 1)
                if "top" in cams:
                    top_bgr, _, _, top_cam_ok = cams["top"].read_latest_status(stale_timeout_s=0.80)
                    last_top_cam_ok = bool(top_cam_ok)
                else:
                    top_bgr, last_top_cam_ok = None, False

                extra_alerts: list[str] = []
                if wrist_cam_ok and wrist_bgr is not None:
                    det = detect_white_ball_on_blade(wrist_bgr)
                    p_est, vis_ok = self._predict_ball(det)
                    last_blade_found = bool(det.blade_found)
                    self._blade_visible_consec = (self._blade_visible_consec + 1) if det.blade_found else 0
                    if tick % 2 == 0:
                        self._last_vision_diag = compute_wrist_vision_diag(wrist_bgr, det, self._blade_visible_consec)
                else:
                    det = DetectionResult(False, (0, 0), (0, 0), 0, 0, False, False, (0, 0), 0, (0, 0), 0)
                    p_est, vis_ok = np.zeros(2, dtype=np.float64), False
                    last_blade_found = False
                    self._blade_visible_consec = 0
                    if w_age_s > 0.55:
                        extra_alerts.append(f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，已停止视觉追踪")
                        self._last_vision_diag = empty_vision_diag(f"腕部摄像头断流超时 ({last_wrist_age_ms:.0f} ms)，请检查 USB 线")
                        with self._jpg_lock:
                            self._jpg_wrist = cam_lost_jpg
                        if self.fsm.mode in (HarnessMode.RL_ARMED, HarnessMode.RL_ACTIVE):
                            self.fsm.enter_hold(
                                q_cmd_prev_deg,
                                grip_meas_pct,
                                now_s=t0,
                                wall_s=wall_s,
                                reason="腕部摄像头断流超时 · 自动安全定住 (HOLD)",
                                outcome_if_rl="SAFETY_STOP",
                            )

                # Drain queued operator commands with live Single-Source-of-Truth capability enforcement
                while self._cmd_queue:
                    cmd, item = self._cmd_queue.popleft()
                    pl = item["payload"]
                    blockers: list[str] = []
                    if cmd == "sim_camera_orbit":
                        with self._q_mirror_lock:
                            if pl.get("reset"):
                                self._twin_cam_az = 135.0
                                self._twin_cam_el = -22.0
                                self._twin_cam_dist = 0.62
                            else:
                                self._twin_cam_az = float((self._twin_cam_az + float(pl.get("d_azimuth", 0.0))) % 360.0)
                                self._twin_cam_el = float(np.clip(self._twin_cam_el + float(pl.get("d_elevation", 0.0)), -80.0, -5.0))
                                self._twin_cam_dist = float(np.clip(self._twin_cam_dist + float(pl.get("d_distance", 0.0)), 0.32, 1.15))
                        ok, msg = True, "3D digital-twin camera updated."
                    elif cmd == "sim_camera_preset":
                        preset = str(pl.get("preset", "default")).strip().lower()
                        az, el, dist = _resolve_camera_preset(preset)
                        with self._q_mirror_lock:
                            self._twin_cam_az, self._twin_cam_el, self._twin_cam_dist = az, el, dist
                        ok, msg = True, f"3D digital-twin camera preset: {preset}"
                    elif cmd == "check_leader":
                        if leader is not None:
                            ok, msg = True, "主臂已在线，可随时检查偏差并切入遥操。"
                        else:
                            leader, leader_status_msg = _try_connect_leader()
                            ok, msg = (leader is not None), leader_status_msg
                    elif cmd in ("sim_drop_ball", "sim_drag_ball_3d", "sim_pick_ball_3d", "sim_nudge_ball", "sim_remove_ball"):
                        ok, msg = False, "真机模式下不支持模拟放球，请直接将实体乒乓球轻放至真机红胶皮拍面上。"
                        blockers = [msg]
                    else:
                        if cmd in ("hold", "estop", "return_to_rest", "complete_prepare", "cancel_rl_mode") and self.fsm.torque_enabled:
                            pl = {**pl, "_q_hold_ref_deg": q_cmd_prev_deg}
                        cmd_caps, _, _, _, _, _ = _compute_real_caps(
                            q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                        )
                        ok, msg, blockers = self._apply_common_command(
                            cmd, pl, q_meas_deg, grip_meas_pct, leader_deg, cmd_caps, t0, wall_s
                        )
                        if cmd == "return_to_rest" and ok:
                            self.guard.gripper_guard.reset()
                    item["res"]["ok"] = ok
                    item["res"]["msg"] = msg
                    if blockers:
                        item["res"]["blockers"] = blockers
                    item["evt"].set()

                if self._retract.active and self.fsm.mode == HarnessMode.HOLD:
                    rt = self._retract.step(q_meas_deg, grip_meas_pct)
                    self.fsm.q_hold_deg = rt.q_target_deg.copy()
                    self.fsm.grip_hold_pct = float(rt.grip_target_pct)
                    self.fsm._last_event = self._retract._last_msg
                    if rt.done:
                        self._workflow_stage = "prepare"
                        if rt.reached_rest and self._retract_torque_off_on_done:
                            self.fsm.request_torque_off(hand_supported=True)
                            self._torque_on_since = None
                            self.fsm._last_event = "✓ 已安全回到 REST 位姿并完成卸力（可安心断开或重新开始）。"
                        self._retract_torque_off_on_done = False
                elif self.fsm.mode == HarnessMode.HOLD and self._ramp_queue:
                    self.fsm.set_hold_target(self._ramp_queue.popleft())

                step_in = StepInput(
                    now_s=t0,
                    dt_s=dt,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg_s=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_cmd_prev_deg=q_cmd_prev_deg,
                    ball_uv_norm=p_est,
                    ball_visible=vis_ok,
                    blade_visible=det.blade_found,
                    voltage_v=last_v,
                    current_ma=cur_6,
                    load_pct=load_6,
                    temp_c=last_temp,
                    leader_deg=leader_deg,
                    leader_grip_pct=leader_grip,
                )
                out = self.fsm.step(step_in, wall_s=wall_s)

                # Four-layer ArmSafetyGuard filtering before ANY hardware write
                raw_cmd_dict = {j: float(out.q_target_deg[i]) for i, j in enumerate(GUARD_ARM_JOINTS)}
                raw_cmd_dict["gripper"] = float(out.grip_target_pct)
                safe_cmd, safety_st = self.guard.filter_action(
                    cmd=raw_cmd_dict,
                    state=f_dict,
                    dt_s=dt,
                    gripper_load_pct=float(load_6[5]),
                    temps_c={m: float(last_temp[i]) for i, m in enumerate(ALL_JOINTS)},
                    voltages_v={m: float(last_v[i]) for i, m in enumerate(ALL_JOINTS)},
                )
                q_safe_deg = np.array([float(safe_cmd[j]) for j in GUARD_ARM_JOINTS], dtype=np.float64)

                # Hardware torque transitions & writes (STRICTLY SKIPPED in --dry-run!)
                if not self.cfg.dry_run:
                    try:
                        if out.torque_enabled and not torque_hw_on:
                            configure_safe_follower_registers(
                                follower.bus,
                                arm_kp=self.cfg.arm_kp,
                                arm_kd=self.cfg.arm_kd,
                                gripper_kp=self.cfg.gripper_kp,
                                gripper_kd=self.cfg.arm_kd,
                                gripper_torque_limit=self.cfg.gripper_torque_limit,
                            )
                            follower.bus.sync_write("Goal_Position", {m: float(f_dict[m]) for m in ALL_JOINTS})
                            follower.bus.enable_torque()
                            torque_hw_on = True
                        elif (not out.torque_enabled) and torque_hw_on:
                            follower.bus.disable_torque()
                            self.guard.reset()
                            torque_hw_on = False

                        if torque_hw_on:
                            follower.bus.sync_write("Goal_Position", safe_cmd)
                    except Exception as exc:
                        follower_consec_err += 1
                        if follower_consec_err >= 3:
                            _enter_hw_fault(f"从臂 USB 串口写入中断 ({type(exc).__name__}: {exc})", t0, wall_s)
                            continue
                q_cmd_prev_deg = q_safe_deg

                # Compute unified capabilities & FK (only claim blade_fk when paddle_grasped!)
                caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                    q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                )
                self._step_workflow_supervisor(
                    dt=dt,
                    now_s=t0,
                    wall_s=wall_s,
                    q_meas_deg=q_meas_deg,
                    qd_meas_deg=qd_meas_deg,
                    grip_meas_pct=grip_meas_pct,
                    q_hold_ref_deg=q_cmd_prev_deg,
                    blade_fk_eval=blade_fk_eval,
                    caps=caps,
                    out=out,
                    vis_ok=bool(vis_ok),
                    blade_found=bool(det.blade_found),
                    wrist_cam_ok=bool(wrist_cam_ok),
                    min_v=float(np.min(last_v)),
                    max_t=float(np.max(last_temp)),
                    dragging_3d=False,
                )
                if self.fsm.mode != out.mode:
                    caps, l_aligned, l_max_diff, l_worst, l_diffs, blade_fk_eval = _compute_real_caps(
                        q_meas_deg, grip_meas_pct, leader_deg, last_v, last_temp, wrist_cam_ok
                    )
                grip_fk = self.leveler.gripper_fk(q_meas_deg)

                # Publish joints to 3D digital-twin render thread
                uw_mm = [round(float(out.ball_obs_4d[0] * BLADE_RADIUS_M * 1000.0), 1), round(float(out.ball_obs_4d[1] * BLADE_RADIUS_M * 1000.0), 1)]
                with self._q_mirror_lock:
                    self._q_mirror_deg = q_meas_deg.copy()
                    self._grip_mirror_pct = grip_meas_pct
                    self._paddle_grasped_mirror = bool(caps.paddle_grasped)
                    self._ball_mirror_uw = (uw_mm[0], uw_mm[1]) if vis_ok else None

                # Annotated frames & async recording
                wrist_clean = draw_detection_overlay(wrist_bgr, det, label="", banner_above=False) if wrist_bgr is not None else None
                wrist_hud = (
                    draw_detection_overlay(
                        wrist_bgr,
                        det,
                        f"REAL WRIST [{out.mode.value}{'|DRY' if self.cfg.dry_run else ''}] | dist={out.dist_est_mm:.1f}mm | t={out.balance_s:.1f}s",
                        banner_above=True,
                    )
                    if wrist_bgr is not None
                    else None
                )
                if out.run_started is not None:
                    self.recorder.start_run(out.run_started)
                if out.mode == HarnessMode.RL_ACTIVE:
                    self.recorder.push_tick(
                        {
                            "t_s": out.balance_s,
                            "q_deg": q_meas_deg.copy(),
                            "q_target_deg": q_safe_deg.copy(),
                            "action_rl": out.action_rl.copy(),
                            "ball_obs": out.ball_obs_4d.copy(),
                            "dist_mm": out.dist_est_mm,
                            "voltage_v": last_v.copy(),
                            "current_ma": cur_6.copy(),
                            "load_pct": load_6.copy(),
                            "temp_c": last_temp.copy(),
                        },
                        wrist_bgr=wrist_hud,
                        top_bgr=top_bgr,
                    )
                if out.run_ended is not None:
                    self.recorder.end_run(out.run_ended)

                if tick % 2 == 0:
                    j_w = _encode_jpg(wrist_clean, 80) if wrist_clean is not None else None
                    j_t = _encode_jpg(top_bgr, 78) if top_bgr is not None else None
                    with self._jpg_lock:
                        if j_w:
                            self._jpg_wrist = j_w
                        if j_t:
                            self._jpg_top = j_t

                if vis_ok:
                    self._trail_mm.append(uw_mm)
                duty_s = (t0 - self._torque_on_since) if self._torque_on_since is not None else 0.0
                l_msg = leader_status_msg
                if leader_deg is not None and l_max_diff is not None:
                    l_msg = (
                        f"主从已对齐（最大差 {l_max_diff:.1f}° ≤ {self.cfg.teleop_max_align_deg:.0f}°），可切入 TELEOP"
                        if l_aligned
                        else f"主从偏差过大：{l_worst} 差 {l_max_diff:.1f}° > {self.cfg.teleop_max_align_deg:.0f}°，拒绝切入 TELEOP"
                    )
                all_alerts = list(safety_st.messages) + extra_alerts
                prep_prog = min(1.0, self._prepare_stable_s / max(0.05, float(self.cfg.prepare_auto_rl_hold_s)))
                rearm_prog = min(1.0, self._rl_rearm_clear_s / max(0.2, float(self.cfg.rl_auto_rearm_cooldown_s)))
                with self._state_lock:
                    self._snapshot.update(caps.to_state_dict())
                    self._snapshot.update(
                        {
                            "mode": self.fsm.mode.value,
                            "workflow_stage": self._workflow_stage,
                            "rl_substate": self._rl_substate,
                            "prepare_started": bool(self._prepare_started),
                            "rl_policy_enabled": bool(self._rl_policy_enabled),
                            "q_prepare_deg": (
                                [round(float(x), 2) for x in self._q_prepare_deg]
                                if self._q_prepare_deg is not None
                                else None
                            ),
                            "prepare_auto_rl_progress": round(float(prep_prog), 2),
                            "prepare_auto_rl_hold_s": float(self.cfg.prepare_auto_rl_hold_s),
                            "rl_rearm_progress": round(float(rearm_prog), 2),
                            "rl_rearm_cooldown_s": float(self.cfg.rl_auto_rearm_cooldown_s),
                            "estop_active": bool(self._estop_active),
                            "estop_return_stage": self._estop_return_stage,
                            "retract_state": self._retract.status_dict(),
                            "sim_dragging_ball_3d": False,
                            "mapper_type": self.cfg.mapper_type,
                            "auto_stop_at_10s": self.cfg.auto_stop_at_10s,
                            "torque_enabled": out.torque_enabled and (not self.cfg.dry_run),
                            "leader_connected": leader_deg is not None,
                            "leader_source": "physical",
                            "phys_leader_connected": leader_deg is not None,
                            "phys_leader_port": self.cfg.leader_port if leader_deg is not None else "",
                            "phys_leader_msg": leader_status_msg,
                            "leader_deg": [round(float(x), 2) for x in leader_deg] if leader_deg is not None else None,
                            "leader_max_diff_deg": l_max_diff,
                            "leader_worst_joint": l_worst,
                            "leader_joint_diffs_deg": l_diffs,
                            "leader_aligned": bool(l_aligned),
                            "teleop_align_limit_deg": float(self.cfg.teleop_max_align_deg),
                            "leader_status_msg": l_msg,
                            "event_msg": self.fsm._last_event,
                            "q_deg": [round(float(x), 2) for x in q_meas_deg],
                            "q_target_deg": [round(float(x), 2) for x in q_safe_deg],
                            "grip_pct": round(grip_meas_pct, 1),
                            "gripper_locked": bool(safety_st.gripper_locked),
                            "fk_frame": "blade" if caps.paddle_grasped else "gripper",
                            "blade_fk": blade_fk_eval if caps.paddle_grasped else None,
                            "gripper_fk": grip_fk,
                            "ball_visible": bool(vis_ok),
                            "blade_visible": bool(det.blade_found),
                            "ball_uw_mm": uw_mm,
                            "ball_vel_mm_s": [round(float(out.ball_obs_4d[2] * 500.0), 1), round(float(out.ball_obs_4d[3] * 500.0), 1)],
                            "dist_mm": round(float(out.dist_est_mm), 1),
                            "trail_mm": list(self._trail_mm),
                            "balance_s": round(float(out.balance_s), 2),
                            "armed_wait_s": round(float(out.armed_wait_s), 2),
                            "sag_cal_progress": round(float(out.sag_cal_progress), 2),
                            "arm_consec_count": int(out.arm_consec_count),
                            "lost_consec_count": int(out.lost_consec_count),
                            "passed_10s_live": bool(out.passed_10s_live),
                            "voltage_v": [round(float(x), 2) for x in last_v],
                            "current_ma": [round(float(x), 1) for x in cur_6],
                            "load_pct": [round(float(x), 1) for x in load_6],
                            "temp_c": [round(float(x), 1) for x in last_temp],
                            "min_voltage_v": round(float(np.min(last_v)), 2),
                            "max_temp_c": round(float(np.max(last_temp)), 1),
                            "loop_hz": round(float(hz_ema), 1),
                            "torque_duty_s": round(float(duty_s), 1),
                            "cooldown_warn": duty_s >= self.cfg.cooldown_warn_s,
                            "safety_alerts": all_alerts,
                            "vision_diag": self._last_vision_diag,
                            "hw_health": {
                                "hw_fault": False,
                                "fault_msg": "",
                                "follower_ok": True,
                                "wrist_cam_ok": last_wrist_cam_ok,
                                "wrist_cam_age_ms": last_wrist_age_ms,
                                "top_cam_ok": last_top_cam_ok,
                            },
                        }
                    )

                tick += 1
                sleep_s = dt_target - (time.perf_counter() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except Exception as exc:
            self.startup_error = str(exc)
            with self._state_lock:
                self._snapshot["event_msg"] = f"真机启动失败：{exc}"
            self.ready_evt.set()
        finally:
            self.ready_evt.set()
            for g in cams.values():
                try:
                    g.close()
                except Exception:
                    pass
            if leader is not None:
                try:
                    leader.bus.disconnect(disable_torque=False)
                except Exception:
                    pass
            if follower is not None:
                try:
                    # DROP-PROOF TEARDOWN: never disable torque mid-air on unexpected exit!
                    if torque_hw_on:
                        print(
                            "\n[SAFETY NOTICE] Exiting while torque is ON in HOLD — leaving servo torque enabled so paddle does NOT drop! "
                            "Support paddle firmly by hand before switching off 5 V power.",
                            flush=True,
                        )
                    follower.bus.disconnect(False)
                except Exception:
                    pass
