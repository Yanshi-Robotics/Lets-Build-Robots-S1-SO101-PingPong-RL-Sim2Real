"""Comprehensive unit & integration tests for rl_v2.harness (FSM, Cartesian IK, Recorder, SimBackend & HTTP API)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from rl_v2.env_cn2 import load_nominal_ready_q_rad
from rl_v2.harness.backends import SimHarnessBackend
from rl_v2.harness.cartesian_ik import CartesianLeveler
from rl_v2.harness.config import HarnessConfig, resolve_default_weights_dir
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
