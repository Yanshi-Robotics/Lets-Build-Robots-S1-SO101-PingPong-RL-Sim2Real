"""Comprehensive unit & integration tests for rl_v2.harness (FSM, Cartesian IK, Recorder, SimBackend & HTTP API)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl_v2.env_cn2 import load_nominal_ready_q_rad
from rl_v2.harness.backends import BaseHarnessController, SimHarnessBackend
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import SIM_REST_Q_DEG, HarnessConfig, resolve_default_weights_dir
from rl_v2.harness.manager import HarnessSessionManager
from rl_v2.harness.preflight import run_real_hardware_preflight
from rl_v2.harness.server import HarnessHTTPServer
from rl_v2.harness.state_machine import BalanceHarnessFSM, HarnessMode, StepInput


def _dummy_input(
    t: float,
    q_deg: np.ndarray,
    ball_vis: bool,
    ball_uv: tuple[float, float] = (0.0, 0.0),
    temp_c: float = 35.0,
    volt_v: float = 5.0,
) -> StepInput:
    return StepInput(
        now_s=t,
        dt_s=1.0 / 30.0,
        q_meas_deg=q_deg.copy(),
        qd_meas_deg_s=np.zeros(5),
        grip_meas_pct=15.0,
        q_cmd_prev_deg=q_deg.copy(),
        ball_uv_norm=np.array(ball_uv, dtype=np.float64),
        ball_visible=ball_vis,
        blade_visible=True,
        voltage_v=np.full(6, volt_v),
        current_ma=np.full(6, 250.0),
        load_pct=np.full(6, 30.0),
        temp_c=np.full(6, temp_c),
        leader_deg=q_deg.copy(),
        leader_grip_pct=15.0,
    )


def test_fsm_teleop_hold_rl_drop_freezes_without_auto_restart():
    """Verify exact workflow: IDLE -> TELEOP -> HOLD -> RL_ARMED -> RL_ACTIVE -> DROP -> HOLD (NO auto-restart!)."""
    cfg = HarnessConfig(sag_cal_s=0.1, arm_consec_frames=5, lost_drop_frames=4, max_rl_s=30.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32), act_hist=4)
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])

    assert fsm.mode == HarnessMode.IDLE
    # Cannot start RL directly from IDLE
    ok, _ = fsm.start_rl(q0, now_s=0.0)
    assert not ok

    # Refuses torque-on teleop when Leader differs > 15 deg from Follower
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([0.0, 22.0, 0.0, 0.0, 0.0]))
    assert not ok

    # Aligned teleop succeeds -> then lock in HOLD
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + 2.0)
    assert ok and fsm.mode == HarnessMode.TELEOP
    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD

    # Torque-off refused without hand_supported=True
    ok, _ = fsm.request_torque_off(hand_supported=False)
    assert not ok and fsm.torque_enabled

    # Start RL -> RL_ARMED -> calibrate sag (0.1s = 4 ticks) -> 5 consecutive ball frames -> RL_ACTIVE
    ok, _ = fsm.start_rl(q0, now_s=1.0)
    assert ok and fsm.mode == HarnessMode.RL_ARMED
    t = 1.0
    for _ in range(5):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.RL_ARMED

    started_id = None
    for k in range(5):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.05, -0.05)), wall_s=1000.0 + t)
        if out.run_started is not None:
            started_id = out.run_started
    assert started_id == 1
    assert fsm.mode == HarnessMode.RL_ACTIVE

    # Run 10 active frames with ball present
    for _ in range(10):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.02, 0.02)), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.RL_ACTIVE

    # Simulate ball drop (4 lost frames) -> must transition IMMEDIATELY to HOLD & emit RunSummary!
    ended = None
    for _ in range(4):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=False), wall_s=1000.0 + t)
        if out.run_ended is not None:
            ended = out.run_ended
    assert fsm.mode == HarnessMode.HOLD
    assert ended is not None and ended.outcome == "DROP" and ended.run_id == 1

    # CRITICAL REQUIREMENT #3: Even if a new ball appears for 20 frames in HOLD, RL MUST NOT auto-restart!
    for _ in range(20):
        t += 1.0 / 30.0
        out = fsm.step(_dummy_input(t, q0, ball_vis=True, ball_uv=(0.0, 0.0)), wall_s=1000.0 + t)
        assert out.mode == HarnessMode.HOLD and out.run_started is None

    # Hand-supported torque-off succeeds cleanly
    ok, _ = fsm.request_torque_off(hand_supported=True)
    assert ok and fsm.mode == HarnessMode.IDLE and not fsm.torque_enabled


def test_fsm_thermal_stop_freezes_to_hold():
    cfg = HarnessConfig(sag_cal_s=0.01, arm_consec_frames=2, temp_stop_c=58.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32))
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])
    fsm.enter_hold(q0, 15.0)
    fsm.start_rl(q0, now_s=0.0)
    t = 0.05
    for _ in range(3):
        t += 1.0 / 30.0
        fsm.step(_dummy_input(t, q0, ball_vis=True), wall_s=t)
    assert fsm.mode == HarnessMode.RL_ACTIVE
    t += 1.0 / 30.0
    out = fsm.step(_dummy_input(t, q0, ball_vis=True, temp_c=59.0), wall_s=t)
    assert out.mode == HarnessMode.HOLD
    assert out.run_ended is not None and out.run_ended.outcome == "SAFETY_STOP"


def test_cartesian_ik_nudge_and_speed_capped_cosine_ramp():
    lvl = CartesianLeveler()
    q_nom = np.rad2deg(load_nominal_ready_q_rad())
    fk0 = lvl.blade_fk(q_nom)
    assert fk0["total_tilt_deg"] < 1.0

    # Nudge +8 mm upward in Z and +2 deg pitch -> verify FK moves in right direction and respects wrist_flex <= 85 deg
    ok, q1, _ = lvl.solve_nudge(q_nom, dz_m=0.008, dpitch_deg=2.0)
    assert ok
    assert q1[3] <= 85.0 + 1e-4
    fk1 = lvl.blade_fk(q1)
    assert fk1["z_mm"] - fk0["z_mm"] > 4.0
    assert fk1["pitch_deg"] - fk0["pitch_deg"] > 1.0

    # Verify cosine ramp respects max_speed_rad_s <= 0.35 rad/s
    ramp = lvl.cosine_ramp(q_nom, q1, fps=30.0, max_speed_rad_s=0.35)
    assert len(ramp) >= 4
    prev = q_nom
    for pt in ramp:
        step_speed_rad_s = float(np.max(np.abs(np.deg2rad(pt - prev)))) * 30.0
        assert step_speed_rad_s <= 0.42  # small discrete discretization slack
        prev = pt


def test_sim_backend_and_http_api_end_to_end():
    """Spin up SimHarnessBackend + HarnessHTTPServer on ephemeral port, execute full drop-to-HOLD run, verify CSV/NPZ/MP4."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    with tempfile.TemporaryDirectory() as tmp:
        sess = Path(tmp) / "sim_test"
        cfg = HarnessConfig(
            mode="sim",
            host="127.0.0.1",
            port=0,
            weights_dir=wdir,
            session_dir=sess,
            leader_port="",  # Keep unit test hardware-free even when physical Leader is plugged in
            sim_start_pose="ready",
            sag_cal_s=0.25,
            arm_consec_frames=4,
            lost_drop_frames=5,
            sim_dr_scale=0.0,
        )
        backend = SimHarnessBackend(cfg)
        backend.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _get(path: str) -> bytes:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                assert resp.status == 200
                return resp.read()

        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            # Wait until sim loop is live & wrist JPEG rendered
            deadline = time.time() + 6.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "HOLD":
                    break
                time.sleep(0.1)
            assert st["mode"] == "HOLD"
            assert b"SO-101 5V RL Ping-Pong Test Harness" in _get("/")
            assert len(_get("/snap/wrist")) > 2000
            assert len(_get("/snap/mujoco")) > 2000

            # 1. Cartesian nudge in HOLD
            assert _post("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})["ok"]
            time.sleep(0.25)

            # 2. Click RUN RL -> RL_ARMED -> wait sag cal -> Drag/drop virtual ball with height_mm -> RL_ACTIVE
            assert _post("/api/cmd", {"cmd": "run_rl"})["ok"]
            time.sleep(0.40)
            assert _post("/api/cmd", {"cmd": "sim_drop_ball", "u_mm": 5.0, "w_mm": -5.0, "height_mm": 12.0})["ok"]

            # Wait for RL_ACTIVE
            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.08)
            assert st["mode"] == "RL_ACTIVE", f"Expected RL_ACTIVE, got {st['mode']}"
            assert "sim_ball_gt_uw_mm" in st and len(st["sim_ball_gt_uw_mm"]) == 2
            assert _post("/api/cmd", {"cmd": "sim_nudge_ball", "dv_u_mps": 0.04, "dv_w_mps": -0.03})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_camera_orbit", "d_azimuth": 15.0, "d_elevation": -4.0})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_camera_orbit", "reset": True})["ok"]
            time.sleep(0.4)

            # 3. Remove virtual ball -> must auto-transition IMMEDIATELY to HOLD & record Run #1!
            assert _post("/api/cmd", {"cmd": "sim_remove_ball"})["ok"]
            deadline = time.time() + 3.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                runs = json.loads(_get("/api/runs"))["runs"]
                if st["mode"] == "HOLD" and len(runs) == 1:
                    break
                time.sleep(0.1)
            assert st["mode"] == "HOLD"
            assert len(runs) == 1 and runs[0]["outcome"] == "DROP"

            # Verify note update + CSV + NPZ + MP4 artifacts on disk
            assert _post("/api/runs/note", {"run_id": 1, "note": "smoke-ok"})["ok"]
            assert b"smoke-ok" in _get("/api/runs/csv")
            assert (sess / "run_001.npz").exists()
            assert (sess / "run_001_wrist.mp4").exists()
            assert (sess / "runs_summary.csv").exists()
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            backend.stop()


def test_fsm_refuses_teleop_from_hold_when_leader_misaligned_or_missing():
    """Verify strict workflow rules:
    1) Coming from HOLD (torque already ON!), TELEOP MUST still be refused when Leader is missing or > 15 deg away.
    2) Cartesian set_hold_target MUST be refused in TELEOP and allowed ONLY in HOLD.
    """
    cfg = HarnessConfig(teleop_max_align_deg=15.0)
    fsm = BalanceHarnessFSM(cfg, policy_fn=lambda obs: np.zeros(5, dtype=np.float32))
    q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])

    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD and fsm.torque_enabled

    # Leader missing -> refused, stays in HOLD
    ok, msg = fsm.enter_teleop(q0, 15.0, leader_deg=None)
    assert not ok and fsm.mode == HarnessMode.HOLD and "主臂" in msg

    # Leader > 15 deg away EVEN WHILE torque_enabled=True in HOLD -> refused, stays in HOLD!
    ok, msg = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([0.0, 0.0, 22.0, 0.0, 0.0]))
    assert not ok and fsm.mode == HarnessMode.HOLD and "22.0" in msg and "elbow_flex" in msg

    # Aligned Leader (<= 15 deg) -> TELEOP succeeds
    ok, _ = fsm.enter_teleop(q0, 15.0, leader_deg=q0 + np.array([2.0, -3.0, 4.0, 1.0, -2.0]))
    assert ok and fsm.mode == HarnessMode.TELEOP

    # Cartesian update refused in TELEOP!
    ok, _ = fsm.set_hold_target(q0 + 1.0)
    assert not ok

    # Returning to HOLD re-enables Cartesian target updates
    ok, _ = fsm.enter_hold(q0, 15.0)
    assert ok and fsm.mode == HarnessMode.HOLD
    ok, _ = fsm.set_hold_target(q0 + 1.0)
    assert ok


def test_preflight_and_session_manager_sim_real_switching():
    """Verify Alice-style read-only preflight gating & live SIM <-> REAL switching via HTTP API (zero physical hardware touched)."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    class _MockRealBackend(BaseHarnessController):
        """Synthetic Real backend that starts straight into HOLD without touching serial buses."""

        def start(self) -> None:
            q0 = np.array([0.0, -64.0, 16.0, 72.0, -85.0])
            self.fsm.enter_hold(q0, 15.0, reason="Mock real connected in HOLD")
            with self._state_lock:
                self._snapshot.update(
                    {
                        "mode": HarnessMode.HOLD.value,
                        "backend": "real",
                        "dry_run": self.cfg.dry_run,
                        "torque_enabled": not self.cfg.dry_run,
                        "cartesian_allowed": not self.cfg.dry_run,
                        "leader_connected": True,
                        "leader_aligned": True,
                        "leader_max_diff_deg": 0.0,
                    }
                )
            self.ready_evt.set()

        def stop(self) -> None:
            self._stop_evt.set()
            self.recorder.close()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        # 1. Missing devices -> SHALL_NOT_PASS
        bad_cfg = HarnessConfig(
            mode="sim",
            weights_dir=wdir,
            session_dir=tmp_p / "sess_bad",
            follower_port=str(tmp_p / "missing_ttyACM0"),
            leader_port=str(tmp_p / "missing_ttyACM1"),
            follower_calibration_dir=tmp_p / "missing_cal_f",
            leader_calibration_dir=tmp_p / "missing_cal_l",
            cameras_json=tmp_p / "missing_cams.json",
            sim_dr_scale=0.0,
        )
        pf_bad = run_real_hardware_preflight(bad_cfg, deep_probe=True)
        assert pf_bad["verdict"] == "SHALL_NOT_PASS" and not pf_bad["can_enter_real"]

        # 2. Synthetic temp nodes + valid calibration JSON + cameras.json -> PASS (zero physical bus access)
        fake_f_port = tmp_p / "fake_follower_tty"
        fake_l_port = tmp_p / "fake_leader_tty"
        fake_w_cam = tmp_p / "fake_wrist_cam"
        fake_f_port.write_text("", encoding="utf-8")
        fake_l_port.write_text("", encoding="utf-8")
        fake_w_cam.write_text("", encoding="utf-8")
        cal_payload = json.dumps({j: {"id": i + 1, "homing_offset": 0} for i, j in enumerate(["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"])})
        cal_f_dir = tmp_p / "cal_f"
        cal_l_dir = tmp_p / "cal_l"
        cal_f_dir.mkdir()
        cal_l_dir.mkdir()
        (cal_f_dir / "so101-follower.json").write_text(cal_payload, encoding="utf-8")
        (cal_l_dir / "so101-leader.json").write_text(cal_payload, encoding="utf-8")
        cams_json = tmp_p / "cams.json"
        cams_json.write_text(json.dumps({"wrist": {"index_or_path": str(fake_w_cam)}}), encoding="utf-8")

        good_cfg = HarnessConfig(
            mode="sim",
            weights_dir=wdir,
            session_dir=tmp_p / "sess_good",
            follower_port=str(fake_f_port),
            leader_port=str(fake_l_port),
            follower_calibration_dir=cal_f_dir,
            leader_calibration_dir=cal_l_dir,
            cameras_json=cams_json,
            sim_dr_scale=0.0,
        )
        pf_good = run_real_hardware_preflight(good_cfg, deep_probe=True)
        if any(it["key"] == "lerobot_runtime" and not it["ok"] for it in pf_good["items"]):
            # Inside balance/.venv (without lerobot), mock preflight PASS for SessionManager test
            def _pf_fn(cfg_in, **kw):
                ok = Path(cfg_in.follower_port).exists()
                return {"verdict": "PASS" if ok else "SHALL_NOT_PASS", "can_enter_real": ok, "summary": "mock", "items": []}
        else:
            assert pf_good["verdict"] == "PASS" and pf_good["can_enter_real"]
            _pf_fn = run_real_hardware_preflight

        mgr = HarnessSessionManager(bad_cfg, real_factory=_MockRealBackend, preflight_fn=_pf_fn)
        mgr.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), mgr)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _post(path: str, payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5.0) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        def _get(path: str) -> dict:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            # Sim starts in HOLD with cartesian_allowed=True
            st = _get("/api/state")
            assert st["backend"] == "sim" and st["mode"] == "HOLD" and st["cartesian_allowed"] is True

            # Offset virtual leader > 15 deg -> TELEOP refused, stays in HOLD!
            assert _post("/api/cmd", {"cmd": "sim_offset_leader", "offset_deg": 24.0})[1]["ok"]
            code, res = _post("/api/cmd", {"cmd": "teleop"})
            assert code == 400 and not res["ok"] and "距离过远" in res["msg"]
            assert _get("/api/state")["mode"] == "HOLD"

            # Snap sim arm to leader pose -> aligns to 0 deg immediately -> reset back to Ready
            assert _post("/api/cmd", {"cmd": "sim_snap_to_leader"})[1]["ok"]
            assert _post("/api/cmd", {"cmd": "sim_reset_ready"})[1]["ok"]

            # Align virtual leader -> TELEOP succeeds -> Cartesian is now REFUSED!
            assert _post("/api/cmd", {"cmd": "sim_align_leader"})[1]["ok"]
            assert _post("/api/cmd", {"cmd": "teleop"})[1]["ok"]
            assert _get("/api/state")["mode"] == "TELEOP"
            assert _get("/api/state")["cartesian_allowed"] is False
            code, res = _post("/api/cmd", {"cmd": "cartesian_nudge", "dz_mm": 5.0})
            assert code == 400 and not res["ok"]

            # Back to HOLD -> Cartesian unlocked again!
            assert _post("/api/cmd", {"cmd": "hold"})[1]["ok"]
            assert _get("/api/state")["cartesian_allowed"] is True

            # Attempt switch SIM -> REAL with broken hardware paths -> REFUSED, stays in SIM!
            code, res = _post("/api/switch_mode", {"mode": "real"})
            assert code == 400 and not res["ok"]
            assert _get("/api/state")["backend"] == "sim"

            # Update hardware config to valid synthetic paths -> switch SIM -> REAL succeeds directly into HOLD!
            code, res = _post(
                "/api/switch_mode",
                {
                    "mode": "real",
                    "config": {
                        "follower_port": str(fake_f_port),
                        "leader_port": str(fake_l_port),
                        "follower_calibration_dir": str(cal_f_dir),
                        "leader_calibration_dir": str(cal_l_dir),
                        "cameras_json": str(cams_json),
                    },
                },
            )
            assert code == 200 and res["ok"]
            st_real = _get("/api/state")
            assert st_real["backend"] == "real" and st_real["mode"] == "HOLD" and st_real["cartesian_allowed"] is True

            # Switch cleanly back REAL -> SIM!
            code, res = _post("/api/switch_mode", {"mode": "sim"})
            assert code == 200 and res["ok"]
            assert _get("/api/state")["backend"] == "sim" and _get("/api/state")["mode"] == "HOLD"
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            mgr.stop()


def test_sim_rest_startup_and_leader_paddle_grasp_flow():
    """Verify default Sim REST startup, HD 640x480 + 960x720 streams, Leader TELEOP grasping free paddle, RL balance, and release."""
    wdir = resolve_default_weights_dir()
    if not (wdir / "controller_v2.pt").exists():
        pytest.skip("Frozen controller_v2.pt not present")

    with tempfile.TemporaryDirectory() as tmp:
        cfg = HarnessConfig(
            mode="sim",
            host="127.0.0.1",
            port=0,
            weights_dir=wdir,
            session_dir=Path(tmp) / "sim_grasp_test",
            leader_port="",  # Keep unit test hardware-free
            sag_cal_s=0.20,
            arm_consec_frames=4,
            lost_drop_frames=5,
            sim_dr_scale=0.0,
        )
        assert cfg.sim_start_pose == "rest"
        backend = SimHarnessBackend(cfg)
        backend.start()
        srv = HarnessHTTPServer(("127.0.0.1", 0), backend)
        port = srv.server_address[1]
        t_http = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        t_http.start()

        def _get(path: str) -> bytes:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=3.0) as resp:
                assert resp.status == 200
                return resp.read()

        def _post(path: str, payload: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3.0) as resp:
                return json.loads(resp.read().decode("utf-8"))

        try:
            deadline = time.time() + 6.0
            st = {}
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "HOLD":
                    break
                time.sleep(0.08)

            # 1. Default startup is calibrated REST pose with ungrasped free paddle cleanly ahead on desk cradle
            assert st["mode"] == "HOLD"
            assert st["sim_paddle_grasped"] is False
            assert float(st["sim_handle_dist_mm"]) > 50.0
            q_init = np.array(st["q_deg"], dtype=np.float64)
            assert float(np.max(np.abs(q_init - np.array(SIM_REST_Q_DEG)))) < 6.0

            # 2. Verify HD viewport resolutions (640x480 wrist + 960x720 3D Twin)
            time.sleep(0.15)
            w_img = cv2.imdecode(np.frombuffer(_get("/snap/wrist"), np.uint8), cv2.IMREAD_COLOR)
            m_img = cv2.imdecode(np.frombuffer(_get("/snap/mujoco"), np.uint8), cv2.IMREAD_COLOR)
            assert w_img is not None and w_img.shape[:2] == (480, 640)
            assert m_img is not None and m_img.shape[:2] == (720, 960)

            # 3. Switch to TELEOP, approach wooden handle over desk cradle, close jaw -> physically grasp paddle!
            assert _post("/api/cmd", {"cmd": "teleop"})["ok"]
            q_pick = [2.0, -29.5, 45.9, 45.6, -85.0]
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick, "grip_pct": 70.0})["ok"]
            time.sleep(0.75)
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_pick, "grip_pct": 12.0})["ok"]

            deadline = time.time() + 3.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["sim_paddle_grasped"]:
                    break
                time.sleep(0.08)
            assert st["sim_paddle_grasped"] is True, f"Paddle not grasped (dist={st.get('sim_handle_dist_mm')} mm)"

            # 4. Lift grasped paddle to Ready, lock HOLD, level, start RL, drag-drop ball -> RL_ACTIVE!
            q_rdy = np.rad2deg(load_nominal_ready_q_rad()).tolist()
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "q_deg": q_rdy, "grip_pct": 12.0})["ok"]
            time.sleep(0.75)
            assert _post("/api/cmd", {"cmd": "hold"})["ok"]
            assert _post("/api/cmd", {"cmd": "level_paddle"})["ok"]
            time.sleep(0.45)
            assert _post("/api/cmd", {"cmd": "run_rl"})["ok"]
            time.sleep(0.35)
            assert _post("/api/cmd", {"cmd": "sim_drop_ball", "u_mm": 0.0, "w_mm": 0.0, "height_mm": 8.0})["ok"]

            deadline = time.time() + 4.0
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "RL_ACTIVE":
                    break
                time.sleep(0.08)
            assert st["mode"] == "RL_ACTIVE", f"Expected RL_ACTIVE after manual grasp & drop, got {st['mode']}"

            # 5. Stop RL -> TELEOP -> open gripper trigger (>62%) -> release paddle back onto desk!
            assert _post("/api/cmd", {"cmd": "hold"})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_align_leader"})["ok"]
            assert _post("/api/cmd", {"cmd": "teleop"})["ok"]
            assert _post("/api/cmd", {"cmd": "sim_teleop_pose", "grip_pct": 85.0})["ok"]
            deadline = time.time() + 2.5
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if not st["sim_paddle_grasped"]:
                    break
                time.sleep(0.08)
            assert st["sim_paddle_grasped"] is False

            # 6. Quick reset back to REST
            assert _post("/api/cmd", {"cmd": "sim_reset_rest"})["ok"]
            deadline = time.time() + 1.5
            while time.time() < deadline:
                st = json.loads(_get("/api/state"))
                if st["mode"] == "HOLD":
                    break
                time.sleep(0.05)
            assert st["mode"] == "HOLD" and st["sim_paddle_grasped"] is False
        finally:
            srv.shutdown()
            srv.server_close()
            t_http.join(timeout=2.0)
            backend.stop()
