"""Four-layer motor protection for SO-101 5 V STS3215 hardware.

Reusable across:
  1. Real2Sim calibration teleoperation (record_calibration_teleop.py)
  2. VLA tabletop paddle picking inference
  3. 5 V RL ping-pong balancing deployment

Layers:
  1. Hardware register derating on F6 gripper only (P=16, Torque_Limit=300) while
     keeping arm joints F1-F5 crisp at P=32, D=32.
  2. Software AdaptiveGripperGuard: detects physical stall against the paddle handle
     (cmd < state - trigger_gap & |vel| < max_stall_vel for >= hold_s) and clamps the
     command to (state - bite_margin), eliminating sustained -10%..-20% overload stall;
     requires explicit open hysteresis (cmd > state + release_gap for >= release_s) to
     release so handling vibrations never accidentally drop the paddle.
  3. ArmSafetyGuard: soft joint limits (including wrist_flex in [-90, +85] deg to
     prevent the +102.7 deg hard-stop excursion observed in teleop) and per-step delta cap.
  4. Thermal & 5 V brownout watchdog (>= 52 C warning, >= 58 C safe-stop; < 4.5 V warning).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

ARM_JOINTS = (
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
)
ALL_JOINTS = (*ARM_JOINTS, "gripper")


@dataclass
class GripperGuardConfig:
    trigger_gap_pct: float = 2.0
    max_stall_vel_pct_s: float = 1.5
    engage_hold_s: float = 0.15
    bite_margin_pct: float = 1.5
    release_gap_pct: float = 4.0
    release_hold_s: float = 0.10
    handle_min_open_pct: float = 7.0
    handle_max_open_pct: float = 24.0
    load_lock_threshold_pct: float = 15.0


class AdaptiveGripperGuard:
    """Position-lag + zero-velocity bite-and-hold guard with release hysteresis."""

    def __init__(self, cfg: GripperGuardConfig | None = None) -> None:
        self.cfg = cfg or GripperGuardConfig()
        self.locked: bool = False
        self.bite_state_pct: float | None = None
        self._stall_accum_s: float = 0.0
        self._release_accum_s: float = 0.0
        self._prev_state_pct: float | None = None

    def reset(self) -> None:
        self.locked = False
        self.bite_state_pct = None
        self._stall_accum_s = 0.0
        self._release_accum_s = 0.0
        self._prev_state_pct = None

    def filter_command(
        self,
        cmd_pct: float,
        state_pct: float,
        dt_s: float,
        present_load_pct: float | None = None,
    ) -> float:
        """Return safe gripper command (in LeRobot 0..100% range)."""
        c = self.cfg
        dt = max(float(dt_s), 1e-4)
        vel_pct_s = 0.0 if self._prev_state_pct is None else (state_pct - self._prev_state_pct) / dt
        self._prev_state_pct = float(state_pct)

        in_handle_band = c.handle_min_open_pct <= state_pct <= c.handle_max_open_pct

        if not self.locked:
            # Optional secondary load trigger if live Present_Load is provided
            load_triggered = (
                present_load_pct is not None
                and abs(present_load_pct) >= c.load_lock_threshold_pct
                and cmd_pct < state_pct
                and in_handle_band
            )
            stalling = (
                in_handle_band
                and (cmd_pct < state_pct - c.trigger_gap_pct)
                and (abs(vel_pct_s) <= c.max_stall_vel_pct_s)
            )
            if load_triggered:
                self.locked = True
                self.bite_state_pct = float(state_pct)
                self._stall_accum_s = 0.0
                self._release_accum_s = 0.0
            elif stalling:
                self._stall_accum_s += dt
                if self._stall_accum_s >= c.engage_hold_s:
                    self.locked = True
                    self.bite_state_pct = float(state_pct)
                    self._stall_accum_s = 0.0
                    self._release_accum_s = 0.0
            else:
                self._stall_accum_s = 0.0

        if self.locked:
            assert self.bite_state_pct is not None
            # Hysteresis release: require explicit open command well above current jaw state
            if cmd_pct > state_pct + c.release_gap_pct:
                self._release_accum_s += dt
                if self._release_accum_s >= c.release_hold_s:
                    self.locked = False
                    self.bite_state_pct = None
                    self._release_accum_s = 0.0
                    return float(cmd_pct)
            else:
                self._release_accum_s = 0.0
            # Keep firm safe bite without driving deep into overload stall
            safe_floor = max(0.0, self.bite_state_pct - c.bite_margin_pct)
            return float(max(cmd_pct, safe_floor))

        return float(cmd_pct)


@dataclass
class ArmSafetyConfig:
    wrist_flex_min_deg: float = -90.0
    wrist_flex_max_deg: float = 85.0
    max_step_deg: float = 10.0
    temp_warn_c: float = 52.0
    temp_stop_c: float = 58.0
    voltage_warn_v: float = 4.5
    max_align_diff_deg: float = 15.0


@dataclass
class SafetyStatus:
    clamped_wrist: bool = False
    clamped_step_joints: tuple[str, ...] = ()
    gripper_locked: bool = False
    thermal_warning: bool = False
    thermal_stop: bool = False
    voltage_warning: bool = False
    messages: tuple[str, ...] = ()


class ArmSafetyGuard:
    """Combines soft joint limits, per-step delta cap, gripper bite guard, and thermal watchdog."""

    def __init__(
        self,
        arm_cfg: ArmSafetyConfig | None = None,
        gripper_cfg: GripperGuardConfig | None = None,
    ) -> None:
        self.arm_cfg = arm_cfg or ArmSafetyConfig()
        self.gripper_guard = AdaptiveGripperGuard(gripper_cfg)

    def reset(self) -> None:
        self.gripper_guard.reset()

    def check_pre_torque_alignment(
        self,
        leader_deg: Mapping[str, float],
        follower_deg: Mapping[str, float],
    ) -> tuple[bool, dict[str, float]]:
        """Refuse instant torque-on jump if Leader and Follower differ > max_align_diff_deg."""
        diffs = {}
        ok = True
        for j in ARM_JOINTS:
            d = float(leader_deg[j]) - float(follower_deg[j])
            if j == "wrist_roll":
                d = (d + 180.0) % 360.0 - 180.0
            diffs[j] = round(d, 2)
            if abs(d) > self.arm_cfg.max_align_diff_deg:
                ok = False
        return ok, diffs

    def filter_action(
        self,
        cmd: Mapping[str, float],
        state: Mapping[str, float],
        dt_s: float,
        gripper_load_pct: float | None = None,
        temps_c: Mapping[str, float] | None = None,
        voltages_v: Mapping[str, float] | None = None,
    ) -> tuple[dict[str, float], SafetyStatus]:
        """Filter full 6-DOF command dict (`joint` or `joint.pos` keys supported)."""
        use_suffix = any(k.endswith(".pos") for k in cmd)
        key = lambda j: f"{j}.pos" if use_suffix else j

        out: dict[str, float] = {}
        clamped_wrist = False
        step_clamped: list[str] = []
        msgs: list[str] = []

        for j in ARM_JOINTS:
            raw_c = float(cmd[key(j)])
            cur_s = float(state[key(j)])
            if j == "wrist_flex":
                clipped = min(max(raw_c, self.arm_cfg.wrist_flex_min_deg), self.arm_cfg.wrist_flex_max_deg)
                if clipped != raw_c:
                    clamped_wrist = True
                    msgs.append(f"wrist_flex clamped {raw_c:.1f} -> {clipped:.1f} deg")
                raw_c = clipped
            delta = raw_c - cur_s
            if j == "wrist_roll":
                delta = (delta + 180.0) % 360.0 - 180.0
            if abs(delta) > self.arm_cfg.max_step_deg:
                step_clamped.append(j)
                raw_c = cur_s + (self.arm_cfg.max_step_deg if delta > 0 else -self.arm_cfg.max_step_deg)
            out[key(j)] = float(raw_c)

        g_safe = self.gripper_guard.filter_command(
            cmd_pct=float(cmd[key("gripper")]),
            state_pct=float(state[key("gripper")]),
            dt_s=dt_s,
            present_load_pct=gripper_load_pct,
        )
        out[key("gripper")] = g_safe

        t_warn = t_stop = v_warn = False
        if temps_c:
            max_t = max(float(v) for v in temps_c.values())
            if max_t >= self.arm_cfg.temp_stop_c:
                t_stop = True
                t_warn = True
                msgs.append(f"THERMAL STOP: max motor temp {max_t:.1f} C >= {self.arm_cfg.temp_stop_c} C")
            elif max_t >= self.arm_cfg.temp_warn_c:
                t_warn = True
                msgs.append(f"THERMAL WARN: max motor temp {max_t:.1f} C >= {self.arm_cfg.temp_warn_c} C")
        if voltages_v:
            min_v = min(float(v) for v in voltages_v.values())
            if min_v < self.arm_cfg.voltage_warn_v:
                v_warn = True
                msgs.append(f"5V BROWNOUT WARN: min bus voltage {min_v:.2f} V < {self.arm_cfg.voltage_warn_v} V")

        return out, SafetyStatus(
            clamped_wrist=clamped_wrist,
            clamped_step_joints=tuple(step_clamped),
            gripper_locked=self.gripper_guard.locked,
            thermal_warning=t_warn,
            thermal_stop=t_stop,
            voltage_warning=v_warn,
            messages=tuple(msgs),
        )


def configure_safe_follower_registers(
    bus,
    arm_kp: int = 32,
    arm_kd: int = 32,
    gripper_kp: int = 16,
    gripper_kd: int = 32,
    gripper_torque_limit: int = 300,
    gripper_max_torque_limit: int = 450,
    gripper_protection_current: int = 220,
    gripper_overload_torque: int = 25,
) -> dict[str, dict[str, int]]:
    """Apply crisp P=32/D=32 on arm joints F1-F5 and derated anti-stall registers on F6 gripper."""
    applied: dict[str, dict[str, int]] = {}
    with bus.torque_disabled():
        for motor in ARM_JOINTS:
            bus.write("P_Coefficient", motor, int(arm_kp))
            bus.write("I_Coefficient", motor, 0)
            bus.write("D_Coefficient", motor, int(arm_kd))
            applied[motor] = {"P_Coefficient": arm_kp, "I_Coefficient": 0, "D_Coefficient": arm_kd}
        bus.write("P_Coefficient", "gripper", int(gripper_kp))
        bus.write("I_Coefficient", "gripper", 0)
        bus.write("D_Coefficient", "gripper", int(gripper_kd))
        bus.write("Max_Torque_Limit", "gripper", int(gripper_max_torque_limit))
        bus.write("Torque_Limit", "gripper", int(gripper_torque_limit))
        bus.write("Protection_Current", "gripper", int(gripper_protection_current))
        bus.write("Overload_Torque", "gripper", int(gripper_overload_torque))
        applied["gripper"] = {
            "P_Coefficient": gripper_kp,
            "I_Coefficient": 0,
            "D_Coefficient": gripper_kd,
            "Max_Torque_Limit": gripper_max_torque_limit,
            "Torque_Limit": gripper_torque_limit,
            "Protection_Current": gripper_protection_current,
            "Overload_Torque": gripper_overload_torque,
        }
    return applied
