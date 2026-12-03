"""Unit tests for four-layer motor protection (gripper_guard.py)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gripper_guard import AdaptiveGripperGuard, ArmSafetyGuard, GripperGuardConfig


def test_gripper_bites_on_handle_stall_and_clamps_deep_command() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig())
    dt = 1.0 / 30.0
    # Closing freely from 35% down to 13%: must pass through unchanged
    for pos in [35.0, 28.0, 21.0, 15.0]:
        out = guard.filter_command(cmd_pct=pos - 5.0, state_pct=pos, dt_s=dt)
        assert not guard.locked
        assert out == pos - 5.0

    # Paddle handle stops jaw at 12.0% while user squeezes Leader to 0.5% (-11.5% gap)
    out = 0.5
    for _ in range(6):  # 200 ms > 150 ms engage hold
        out = guard.filter_command(cmd_pct=0.5, state_pct=12.0, dt_s=dt)
    assert guard.locked
    # Clamped safely to 12.0 - 1.5 = 10.5% instead of 0.5% stall!
    assert abs(out - 10.5) < 1e-6


def test_gripper_hysteresis_rejects_vibration_and_releases_on_explicit_open() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig())
    dt = 1.0 / 30.0
    for _ in range(6):
        guard.filter_command(cmd_pct=2.0, state_pct=12.0, dt_s=dt)
    assert guard.locked

    # Handling vibration (+/-1.5% jitter) and brief +3% command must NOT release
    for cmd_j, st_j in [(13.0, 11.8), (15.0, 12.2), (11.0, 12.1), (14.5, 11.9)]:
        out = guard.filter_command(cmd_pct=cmd_j, state_pct=st_j, dt_s=dt)
        assert guard.locked
        assert out >= 10.5

    # Explicit open command (cmd > state + 4.0%) held for >= 100 ms (4 frames) releases cleanly
    out = 0.0
    for _ in range(4):
        out = guard.filter_command(cmd_pct=25.0, state_pct=12.0, dt_s=dt)
    assert not guard.locked
    assert out == 25.0


def test_gripper_load_trigger_locks_immediately() -> None:
    guard = AdaptiveGripperGuard(GripperGuardConfig(load_lock_threshold_pct=15.0))
    out = guard.filter_command(cmd_pct=5.0, state_pct=12.5, dt_s=1.0 / 30.0, present_load_pct=-18.0)
    assert guard.locked
    assert abs(out - 11.0) < 1e-6


def test_arm_safety_clamps_wrist_flex_step_and_flags_thermal_brownout() -> None:
    guard = ArmSafetyGuard()
    state = {
        "shoulder_pan.pos": 0.0,
        "shoulder_lift.pos": -60.0,
        "elbow_flex.pos": 45.0,
        "wrist_flex.pos": 80.0,
        "wrist_roll.pos": -83.0,
        "gripper.pos": 12.0,
    }
    cmd = {
        "shoulder_pan.pos": 25.0,   # > 10 deg step -> clamped to +10.0
        "shoulder_lift.pos": -62.0,
        "elbow_flex.pos": 46.0,
        "wrist_flex.pos": 102.7,    # > 85 deg soft limit -> clamped to 85.0
        "wrist_roll.pos": -84.0,
        "gripper.pos": 2.0,
    }
    filtered, status = guard.filter_action(
        cmd=cmd,
        state=state,
        dt_s=1.0 / 30.0,
        temps_c={"shoulder_lift": 59.0, "elbow_flex": 49.0},
        voltages_v={"shoulder_lift": 4.4, "elbow_flex": 4.9},
    )
    assert filtered["wrist_flex.pos"] == 85.0
    assert filtered["shoulder_pan.pos"] == 10.0
    assert status.clamped_wrist
    assert "shoulder_pan" in status.clamped_step_joints
    assert status.thermal_warning and status.thermal_stop
    assert status.voltage_warning


def test_pre_torque_alignment_rejects_large_mismatch() -> None:
    guard = ArmSafetyGuard()
    follower = {j: 0.0 for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}
    leader_bad = dict(follower, shoulder_lift=25.0)
    ok, diffs = guard.check_pre_torque_alignment(leader_bad, follower)
    assert not ok
    assert diffs["shoulder_lift"] == 25.0
