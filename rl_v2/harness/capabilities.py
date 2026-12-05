"""Single-source-of-truth capability & admission gating for SO-101 5 V RL Harness.

Zero hardware or GUI imports: 100% deterministic & unit-testable.
Both `/api/state` (UI rendering) and `POST /api/cmd` (HTTP 400 enforcement) consume
`evaluate_capabilities()` so frontend and backend can never drift out of sync.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from rl_v2.harness.config import HarnessConfig
from rl_v2.harness.state_machine import HarnessMode


@dataclass
class CapabilityInput:
    backend: str  # "sim" | "real"
    mode: HarnessMode
    torque_enabled: bool
    dry_run: bool
    hw_fault: bool = False
    hw_fault_msg: str = ""
    leader_connected: bool = False
    leader_aligned: bool = False
    leader_max_diff_deg: float | None = None
    leader_worst_joint: str | None = None
    # Grasp & vision
    sim_paddle_grasped: bool = False
    gripper_locked: bool = False
    grip_pct: float = 70.0
    blade_visible: bool = False
    blade_visible_consec: int = 0
    wrist_cam_ok: bool = True
    # Kinematics (always evaluated for blade_center when checking safe RL pose)
    blade_fk: dict[str, float] | None = None
    wrist_flex_deg: float = 0.0
    # 5 V Power & thermal
    min_voltage_v: float = 5.0
    max_temp_c: float = 30.0
    # 3-Step Workflow & Safety Locks (Phase 3 / Phase 4)
    workflow_stage: str = "prepare"  # "select_mode" | "prepare" | "rl"
    estop_active: bool = False
    retract_active: bool = False
    prepare_started: bool = False
    rl_policy_enabled: bool = False


@dataclass
class ReadinessCheck:
    key: str
    label: str
    ok: bool
    detail: str


@dataclass
class CapabilityReport:
    gripper_holding: bool
    paddle_grasped: bool
    blade_visible_consec: int
    can_prepare: bool
    prepare_blockers: list[str]
    can_complete_prepare: bool
    complete_prepare_blockers: list[str]
    can_start_rl_mode: bool
    can_cancel_rl_mode: bool
    can_teleop: bool
    teleop_blockers: list[str]
    can_cartesian: bool
    cartesian_blockers: list[str]
    can_level: bool
    level_blockers: list[str]
    can_run_rl: bool
    rl_blockers: list[str]
    rl_readiness_checks: list[ReadinessCheck]

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "gripper_holding": self.gripper_holding,
            "paddle_grasped": self.paddle_grasped,
            "blade_visible_consec": self.blade_visible_consec,
            "can_prepare": self.can_prepare,
            "prepare_blockers": list(self.prepare_blockers),
            "can_complete_prepare": self.can_complete_prepare,
            "complete_prepare_blockers": list(self.complete_prepare_blockers),
            "can_start_rl_mode": self.can_start_rl_mode,
            "can_cancel_rl_mode": self.can_cancel_rl_mode,
            "can_teleop": self.can_teleop,
            "teleop_blockers": list(self.teleop_blockers),
            "can_cartesian": self.can_cartesian,
            "cartesian_allowed": self.can_cartesian,  # backwards-compatible alias
            "cartesian_blockers": list(self.cartesian_blockers),
            "can_level": self.can_level,
            "level_blockers": list(self.level_blockers),
            "can_run_rl": self.can_run_rl,
            "rl_blockers": list(self.rl_blockers),
            "rl_readiness_checks": [asdict(c) for c in self.rl_readiness_checks],
        }


def evaluate_capabilities(inp: CapabilityInput, cfg: HarnessConfig) -> CapabilityReport:
    """Compute unified capability flags, blocker messages, and RL readiness checklist."""
    is_sim = str(inp.backend).lower() == "sim"
    min_blade_frames = max(1, int(cfg.rl_min_blade_consec_frames))
    blade_consec = max(0, int(inp.blade_visible_consec))
    blade_stable = bool(inp.wrist_cam_ok and blade_consec >= min_blade_frames)

    if is_sim:
        gripper_holding = bool(inp.sim_paddle_grasped)
        paddle_grasped = bool(inp.sim_paddle_grasped)
    else:
        gripper_holding = bool(inp.gripper_locked or (float(inp.grip_pct) <= float(cfg.real_grip_hold_max_pct)))
        paddle_grasped = bool(gripper_holding and blade_stable)

    min_v = float(inp.min_voltage_v)
    max_t = float(inp.max_temp_c)
    volt_ok = min_v > float(cfg.rl_min_voltage_v)
    temp_ok = max_t < float(cfg.rl_max_temp_c)
    pwr_ok = volt_ok and temp_ok

    # ---- 0. Can-Prepare Gate (checked immediately upon entering Prepare Mode; zero 15-deg alignment wall!) ----
    prepare_blockers: list[str] = []
    if inp.workflow_stage != "prepare":
        prepare_blockers.append("当前不在 Prepare Mode")
    if inp.estop_active:
        prepare_blockers.append("紧急停止已激活，请先点击「恢复」")
    if inp.retract_active:
        prepare_blockers.append("正在平滑回 REST 位姿中")
    if inp.dry_run:
        prepare_blockers.append("当前为只读体检模式 (Dry-Run)，禁止驱动电机 Prepare")
    if inp.hw_fault:
        prepare_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not inp.wrist_cam_ok:
        prepare_blockers.append("腕部摄像头未就绪或断流")
    if not volt_ok:
        prepare_blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V）")
    if not temp_ok:
        prepare_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C）")
    if not inp.leader_connected:
        prepare_blockers.append("未检测到主臂 (Leader Arm)，请接入主臂后重试")
    can_prepare = len(prepare_blockers) == 0

    # ---- 1. TELEOP Gate (Start Teleop uses smooth soft-catchup; NO 15-deg refusal deadlock!) ----
    teleop_blockers: list[str] = []
    if inp.estop_active:
        teleop_blockers.append("紧急停止已激活，请先点击「恢复」解除急停")
    if inp.retract_active:
        teleop_blockers.append("正在平滑回 REST 位姿中，暂不可切换遥操")
    if inp.workflow_stage == "rl":
        teleop_blockers.append("当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）")
    if inp.dry_run:
        teleop_blockers.append("当前为只读体检模式 (Dry-Run)，禁止驱动电机遥操")
    if inp.hw_fault:
        teleop_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止切入遥操")
    if inp.mode == HarnessMode.RL_ACTIVE:
        teleop_blockers.append("当前正在 RL 平衡运行中，请先停止 RL 再切换遥操")
    if not inp.leader_connected:
        teleop_blockers.append("未检测到主臂 (Leader Arm)，请先接入主臂并点击重新检测")
    can_teleop = len(teleop_blockers) == 0

    # ---- 1b. Explicit Prepare Complete Gate (must have started Teleop + grasped + blade visible + healthy 5V) ----
    complete_prepare_blockers: list[str] = []
    if inp.workflow_stage != "prepare":
        complete_prepare_blockers.append("当前不在 Prepare Mode")
    if inp.estop_active:
        complete_prepare_blockers.append("紧急停止已激活，请先点击「恢复」")
    if inp.retract_active:
        complete_prepare_blockers.append("正在平滑回 REST 位姿中")
    if inp.dry_run:
        complete_prepare_blockers.append("只读体检模式 (Dry-Run) 不可进入 RL Mode")
    if inp.hw_fault:
        complete_prepare_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}）")
    if not inp.prepare_started:
        complete_prepare_blockers.append("请先点击「Start Teleop」开始遥操抓拍并摆好位置")
    if is_sim:
        if not inp.sim_paddle_grasped:
            complete_prepare_blockers.append("尚未持拍：请先用主臂抓取桌面球拍")
    else:
        if not (gripper_holding or inp.blade_visible):
            complete_prepare_blockers.append("尚未检测到已持拍或红胶皮入镜")
    if not inp.wrist_cam_ok:
        complete_prepare_blockers.append("腕部摄像头断流")
    elif not inp.blade_visible:
        complete_prepare_blockers.append("腕部视野未检测到红胶皮，请调整拍面使其入镜")
    if not volt_ok:
        complete_prepare_blockers.append(f"5V 供电电压过低（{min_v:.2f} V）")
    if not temp_ok:
        complete_prepare_blockers.append(f"舵机温度过高（{max_t:.1f} °C）")
    can_complete_prepare = len(complete_prepare_blockers) == 0

    # ---- 1c. RL Mode 2-Button Gates (Start RL Mode / Cancel RL Mode) ----
    rl_stage_healthy = (
        inp.workflow_stage == "rl"
        and (not inp.estop_active)
        and (not inp.retract_active)
        and (not inp.dry_run)
        and (not inp.hw_fault)
        and inp.wrist_cam_ok
        and pwr_ok
    )
    can_start_rl_mode = bool(rl_stage_healthy and (not inp.rl_policy_enabled))
    can_cancel_rl_mode = bool(
        inp.workflow_stage == "rl"
        and (not inp.estop_active)
        and (not inp.retract_active)
        and inp.rl_policy_enabled
    )

    # ---- 2. Cartesian Micro-Nudge Gate (HOLD-only in Prepare Mode) ----
    cartesian_blockers: list[str] = []
    if inp.estop_active:
        cartesian_blockers.append("紧急停止已激活，请先点击「恢复」解除急停")
    if inp.retract_active:
        cartesian_blockers.append("正在平滑回 REST 位姿中，暂不可笛卡尔微调")
    if inp.workflow_stage == "rl":
        cartesian_blockers.append("当前处于 RL 模式，姿态已锁定不可调整（如需重新定位请点「停止并结束」）")
    if inp.dry_run:
        cartesian_blockers.append("当前为只读体检模式 (Dry-Run)，禁止笛卡尔运动")
    if inp.hw_fault:
        cartesian_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止笛卡尔运动")
    if inp.mode != HarnessMode.HOLD:
        cartesian_blockers.append(f"笛卡尔微调仅在原地定住 (HOLD) 态可用（当前为 {inp.mode.value}）")
    elif not inp.torque_enabled:
        cartesian_blockers.append("舵机尚未上电定住，请先点击「原地定住 HOLD」")
    can_cartesian = len(cartesian_blockers) == 0

    # ---- 3. Paddle Leveling / Blade Tilt Gate (HOLD + Grasped!) ----
    level_blockers: list[str] = list(cartesian_blockers)
    if not paddle_grasped:
        if is_sim:
            level_blockers.append("未持拍：请先用主臂抓取桌面球拍（或点击「🏓 快捷持拍」）后再调平拍面")
        elif not gripper_holding:
            level_blockers.append(
                f"未持拍：夹爪未锁紧且开度 {inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%，请先夹紧球拍"
            )
        elif not inp.wrist_cam_ok:
            level_blockers.append("腕部摄像头断流，无法确认已持拍")
        else:
            level_blockers.append(
                f"红胶皮尚未稳定入镜（{blade_consec}/{min_blade_frames} 帧），请确认已夹紧球拍并让红胶皮入镜"
            )
    can_level = len(level_blockers) == 0

    # ---- 4. Strict RUN RL Admission Gate (5 Mandatory Checks) ----
    rl_blockers: list[str] = []
    checks: list[ReadinessCheck] = []

    # Check 4.1: HOLD + Torque + Non-dry-run + No HW fault + Not E-Stopped/Retracting
    hold_ok = (
        (not inp.dry_run)
        and (not inp.hw_fault)
        and (not inp.estop_active)
        and (not inp.retract_active)
        and (inp.mode == HarnessMode.HOLD)
        and bool(inp.torque_enabled)
    )
    if hold_ok:
        hold_detail = "HOLD 定住 · 力矩已上电"
    elif inp.estop_active:
        hold_detail = "急停锁存中"
        rl_blockers.append("紧急停止已激活，请先点击「恢复」")
    elif inp.retract_active:
        hold_detail = "正在回 REST"
        rl_blockers.append("正在平滑回 REST 位姿中")
    elif inp.dry_run:
        hold_detail = "只读体检 (Dry-Run) 禁止 RL"
        rl_blockers.append("当前为只读体检模式 (Dry-Run)，禁止启动 RL")
    elif inp.hw_fault:
        hold_detail = "硬件通信故障"
        rl_blockers.append(f"硬件通信异常（{inp.hw_fault_msg or '串口断连'}），禁止启动 RL")
    elif inp.mode != HarnessMode.HOLD:
        hold_detail = f"当前为 {inp.mode.value}，须先切 HOLD"
        rl_blockers.append(f"必须先处于原地定住 (HOLD) 态才可开启 RL（当前为 {inp.mode.value}）")
    else:
        hold_detail = "力矩未上电"
        rl_blockers.append("舵机力矩未上电，请先点击「原地定住 HOLD」")
    checks.append(ReadinessCheck("hold_mode", "定住上电", hold_ok, hold_detail))

    # Check 4.2: Paddle grasped (Sim: sim_paddle_grasped; Real: GripperGuard locked or grip <= 45%)
    if is_sim:
        grasp_ok = bool(inp.sim_paddle_grasped)
        grasp_detail = "已物理夹紧球拍" if grasp_ok else "未持拍（请抓起球拍或点「🏓 快捷持拍」）"
        if not grasp_ok:
            rl_blockers.append("尚未持拍：请先通过遥操夹起球拍（或点击「🏓 快捷持拍」）")
    else:
        grasp_ok = gripper_holding
        if inp.gripper_locked:
            grasp_detail = f"F6 咬合锁定 ({inp.grip_pct:.0f}%)"
        elif grasp_ok:
            grasp_detail = f"夹爪已夹持 ({inp.grip_pct:.0f}% ≤ {cfg.real_grip_hold_max_pct:.0f}%)"
        else:
            grasp_detail = f"未夹紧 ({inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%)"
            rl_blockers.append(
                f"尚未持拍：夹爪未锁紧且开度 {inp.grip_pct:.0f}% > {cfg.real_grip_hold_max_pct:.0f}%"
            )
    checks.append(ReadinessCheck("paddle_grasped", "已持拍", grasp_ok, grasp_detail))

    # Check 4.3: Red rubber visible >= 5 consecutive frames (& live wrist camera)
    if not inp.wrist_cam_ok:
        vis_ok = False
        vis_detail = "腕摄断流"
        rl_blockers.append("腕部摄像头断流，无法检测红胶皮")
    elif blade_stable:
        vis_ok = True
        vis_detail = f"已稳定锁定 ({min(blade_consec, 99)}/{min_blade_frames} 帧)"
    else:
        vis_ok = False
        vis_detail = f"红胶皮 {blade_consec}/{min_blade_frames} 帧"
        rl_blockers.append(f"红胶皮未连续稳定入镜（当前 {blade_consec}/{min_blade_frames} 帧）")
    checks.append(ReadinessCheck("blade_visible", "红胶皮入镜", vis_ok, vis_detail))

    # Check 4.4: Safe working pose (tilt <= 15 deg, z >= 120 mm, wrist_flex <= 85 deg)
    wf = float(inp.wrist_flex_deg)
    if not grasp_ok or inp.blade_fk is None:
        pose_ok = False
        pose_detail = f"需持拍抬高 ≥{cfg.rl_min_blade_z_mm:.0f}mm · 倾角 ≤{cfg.rl_max_tilt_deg:.0f}°"
        if wf > cfg.rl_max_wrist_flex_deg:
            rl_blockers.append(f"腕俯角超限 (wrist_flex {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°)")
        else:
            rl_blockers.append(
                f"未处于安全持拍工作位姿（须持拍抬高 ≥ {cfg.rl_min_blade_z_mm:.0f} mm 且拍面倾角 ≤ {cfg.rl_max_tilt_deg:.0f}°）"
            )
    else:
        tilt = float(inp.blade_fk.get("total_tilt_deg", 999.0))
        z_mm = float(inp.blade_fk.get("z_mm", -999.0))
        pose_issues: list[str] = []
        if tilt > cfg.rl_max_tilt_deg:
            pose_issues.append(f"倾角 {tilt:.1f}° > {cfg.rl_max_tilt_deg:.0f}°")
            rl_blockers.append(f"拍面倾角过大（{tilt:.1f}° > {cfg.rl_max_tilt_deg:.0f}°，请先调平拍面）")
        if z_mm < cfg.rl_min_blade_z_mm:
            pose_issues.append(f"高度 {z_mm:.0f}mm < {cfg.rl_min_blade_z_mm:.0f}mm")
            rl_blockers.append(f"拍面高度过低（z = {z_mm:.0f} mm < {cfg.rl_min_blade_z_mm:.0f} mm，请抬离桌面）")
        if wf > cfg.rl_max_wrist_flex_deg:
            pose_issues.append(f"腕俯 {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°")
            rl_blockers.append(f"腕俯角超限（wrist_flex = {wf:.1f}° > {cfg.rl_max_wrist_flex_deg:.0f}°）")
        pose_ok = len(pose_issues) == 0
        pose_detail = (
            f"倾角 {tilt:.1f}° · 高度 {z_mm:.0f}mm · 腕俯 {wf:.0f}°"
            if pose_ok
            else " · ".join(pose_issues)
        )
    checks.append(ReadinessCheck("safe_pose", "安全位姿", pose_ok, pose_detail))

    # Check 4.5: 5V power & thermal health (min_v > 4.4V, max_temp < 55C)
    min_v = float(inp.min_voltage_v)
    max_t = float(inp.max_temp_c)
    volt_ok = min_v > float(cfg.rl_min_voltage_v)
    temp_ok = max_t < float(cfg.rl_max_temp_c)
    pwr_ok = volt_ok and temp_ok
    if not volt_ok:
        rl_blockers.append(f"5V 供电电压过低（{min_v:.2f} V ≤ {cfg.rl_min_voltage_v:.1f} V）")
    if not temp_ok:
        rl_blockers.append(f"舵机温度过高（{max_t:.1f} °C ≥ {cfg.rl_max_temp_c:.0f} °C，请先冷却）")
    pwr_detail = f"{min_v:.2f} V · {max_t:.1f} °C"
    checks.append(ReadinessCheck("power_thermal", "5V 供电/温控", pwr_ok, pwr_detail))

    can_run_rl = len(rl_blockers) == 0

    return CapabilityReport(
        gripper_holding=gripper_holding,
        paddle_grasped=paddle_grasped,
        blade_visible_consec=blade_consec,
        can_prepare=can_prepare,
        prepare_blockers=prepare_blockers,
        can_complete_prepare=can_complete_prepare,
        complete_prepare_blockers=complete_prepare_blockers,
        can_start_rl_mode=can_start_rl_mode,
        can_cancel_rl_mode=can_cancel_rl_mode,
        can_teleop=can_teleop,
        teleop_blockers=teleop_blockers,
        can_cartesian=can_cartesian,
        cartesian_blockers=cartesian_blockers,
        can_level=can_level,
        level_blockers=level_blockers,
        can_run_rl=can_run_rl,
        rl_blockers=rl_blockers,
        rl_readiness_checks=checks,
    )
