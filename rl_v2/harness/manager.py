"""Live SIM <-> REAL session orchestrator with Alice-style hardware preflight gating."""
from __future__ import annotations

import copy
import threading
from pathlib import Path
from typing import Any, Callable

from rl_v2.harness.backends import BaseHarnessController, RealHarnessBackend, SimHarnessBackend
from rl_v2.harness.config import HarnessConfig, resolve_default_session_dir
from rl_v2.harness.preflight import (
    auto_discover_calibration_dir,
    auto_discover_cameras_json,
    discover_serial_ports,
    run_real_hardware_preflight,
)


class HarnessSessionManager:
    """Thread-safe runtime manager allowing seamless in-UI switching between SIM and REAL backends.

    Guarantees:
      - Switching SIM -> REAL runs strictly read-only Alice-style hardware preflight first;
        if any required check fails (`SHALL_NOT_PASS`), refuses to switch and keeps SIM running.
      - Switching SIM -> REAL (non-dry-run) connects the physical arm directly into `HOLD` (定住)
        with zero jump. If Real startup fails for any reason, rolls back safely to SIM.
      - Switching REAL -> SIM preserves physical torque on disconnect if the arm is elevated so
        the paddle NEVER drops mid-air.
    """

    def __init__(
        self,
        cfg: HarnessConfig,
        *,
        sim_factory: Callable[[HarnessConfig], BaseHarnessController] = SimHarnessBackend,
        real_factory: Callable[[HarnessConfig], BaseHarnessController] = RealHarnessBackend,
        preflight_fn: Callable[..., dict[str, Any]] = run_real_hardware_preflight,
    ) -> None:
        self.base_cfg = copy.deepcopy(cfg)
        self._sim_factory = sim_factory
        self._real_factory = real_factory
        self._preflight_fn = preflight_fn
        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._active: BaseHarnessController | None = None
        self._last_preflight: dict[str, Any] | None = None

    @property
    def active_backend(self) -> BaseHarnessController:
        with self._lock:
            assert self._active is not None, "HarnessSessionManager has not been started."
            return self._active

    @property
    def session_dir(self) -> Path:
        return self.active_backend.session_dir

    def _make_cfg(self, mode: str, *, dry_run: bool = False) -> HarnessConfig:
        c = copy.deepcopy(self.base_cfg)
        c.mode = mode
        c.dry_run = bool(dry_run) if mode == "real" else False
        # Preserve explicit session_dir on initial launch; create clean mode-prefixed folder when hot-switching
        if self._active is not None and self.base_cfg.session_dir is None:
            c.session_dir = resolve_default_session_dir(mode)
        return c

    def start(self) -> None:
        with self._lock:
            self._stop_evt.clear()
            c = self._make_cfg(self.base_cfg.mode, dry_run=self.base_cfg.dry_run)
            backend = self._real_factory(c) if c.mode == "real" else self._sim_factory(c)
            backend.start()
            backend.ready_evt.wait(timeout=8.0)
            if backend.startup_error:
                err = backend.startup_error
                backend.stop()
                raise RuntimeError(f"Initial {c.mode} backend startup failed: {err}")
            self._active = backend

    def stop(self) -> None:
        with self._lock:
            self._stop_evt.set()
            if self._active is not None:
                self._active.stop()
                self._active = None

    # ---- Hardware Config & Alice-Style Preflight ----

    def get_hardware_config(self) -> dict[str, Any]:
        with self._lock:
            f_cal = self.base_cfg.follower_calibration_dir or auto_discover_calibration_dir("follower", self.base_cfg.follower_id)
            l_cal = self.base_cfg.leader_calibration_dir or auto_discover_calibration_dir("leader", self.base_cfg.leader_id)
            cams = self.base_cfg.cameras_json or auto_discover_cameras_json()
            return {
                "follower_port": self.base_cfg.follower_port,
                "leader_port": self.base_cfg.leader_port,
                "follower_id": self.base_cfg.follower_id,
                "leader_id": self.base_cfg.leader_id,
                "follower_calibration_dir": str(f_cal) if f_cal else "",
                "leader_calibration_dir": str(l_cal) if l_cal else "",
                "cameras_json": str(cams) if cams else "",
                "teleop_max_align_deg": float(self.base_cfg.teleop_max_align_deg),
                "discovered_ports": discover_serial_ports(),
            }

    def update_hardware_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            if "follower_port" in updates:
                self.base_cfg.follower_port = str(updates["follower_port"]).strip()
            if "leader_port" in updates:
                self.base_cfg.leader_port = str(updates["leader_port"]).strip()
            if "follower_id" in updates and str(updates["follower_id"]).strip():
                self.base_cfg.follower_id = str(updates["follower_id"]).strip()
            if "leader_id" in updates and str(updates["leader_id"]).strip():
                self.base_cfg.leader_id = str(updates["leader_id"]).strip()
            if "follower_calibration_dir" in updates:
                val = str(updates["follower_calibration_dir"]).strip()
                self.base_cfg.follower_calibration_dir = Path(val) if val else None
            if "leader_calibration_dir" in updates:
                val = str(updates["leader_calibration_dir"]).strip()
                self.base_cfg.leader_calibration_dir = Path(val) if val else None
            if "cameras_json" in updates:
                val = str(updates["cameras_json"]).strip()
                self.base_cfg.cameras_json = Path(val) if val else None
            return {"ok": True, "config": self.get_hardware_config()}

    def _verified_sim_leader_port(self) -> str | None:
        if self._active is None or self._active.cfg.mode != "sim":
            return None
        snap = self._active.get_snapshot()
        if snap.get("phys_leader_connected") and snap.get("phys_leader_port"):
            return str(snap["phys_leader_port"])
        return None

    def run_preflight(self, *, deep_probe: bool = True, updates: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if updates:
                self.update_hardware_config(updates)
            real_live = bool(self._active is not None and self._active.cfg.mode == "real")
            sim_l_port = self._verified_sim_leader_port()
            cfg_copy = copy.deepcopy(self.base_cfg)
        kwargs: dict[str, Any] = {"deep_probe": deep_probe, "real_currently_active": real_live}
        if sim_l_port:
            kwargs["leader_already_verified_port"] = sim_l_port
        res = self._preflight_fn(cfg_copy, **kwargs)
        with self._lock:
            self._last_preflight = res
        return res

    def switch_mode(
        self,
        target_mode: str,
        *,
        dry_run: bool = False,
        updates: dict[str, Any] | None = None,
        skip_preflight: bool = False,
    ) -> dict[str, Any]:
        mode = str(target_mode).strip().lower()
        if mode not in ("sim", "real"):
            return {"ok": False, "msg": f"不支持的模式：{target_mode}"}

        with self._lock:
            if updates:
                self.update_hardware_config(updates)
            cur = self._active
            cur_mode = cur.cfg.mode if cur is not None else "sim"
            cur_dry = bool(cur.cfg.dry_run) if cur is not None else False

            if cur is not None and cur_mode == mode and cur_dry == bool(dry_run if mode == "real" else False):
                return {"ok": True, "mode": mode, "dry_run": cur_dry, "msg": f"当前已处于 {mode.upper()} 模式。"}

            # Gate SIM -> REAL through Alice-style read-only hardware preflight!
            preflight_report: dict[str, Any] | None = None
            if mode == "real" and not skip_preflight:
                sim_l_port = self._verified_sim_leader_port()
                pf_kw: dict[str, Any] = {"deep_probe": True, "real_currently_active": (cur_mode == "real")}
                if sim_l_port:
                    pf_kw["leader_already_verified_port"] = sim_l_port
                preflight_report = self._preflight_fn(copy.deepcopy(self.base_cfg), **pf_kw)
                self._last_preflight = preflight_report
                if not preflight_report.get("can_enter_real"):
                    return {
                        "ok": False,
                        "mode": cur_mode,
                        "msg": preflight_report.get("summary", "真机硬件检测未通过，拒绝切换。"),
                        "preflight": preflight_report,
                    }

            # Stop existing backend safely (Real keeps physical torque ON if elevated to prevent drops!)
            was_real_torque = bool(cur is not None and cur_mode == "real" and cur.get_snapshot().get("torque_enabled"))
            if cur is not None:
                cur.stop()
                self._active = None

            # Start target backend
            next_cfg = self._make_cfg(mode, dry_run=dry_run)
            nxt = self._real_factory(next_cfg) if mode == "real" else self._sim_factory(next_cfg)
            nxt.start()
            nxt.ready_evt.wait(timeout=8.0)

            if nxt.startup_error or not nxt.ready_evt.is_set():
                err_msg = nxt.startup_error or "后端启动超时（8 s）"
                nxt.stop()
                # Roll back cleanly to SIM so Web UI stays alive
                sim_cfg = self._make_cfg("sim", dry_run=False)
                fallback = self._sim_factory(sim_cfg)
                fallback.start()
                fallback.ready_evt.wait(timeout=6.0)
                self._active = fallback
                return {
                    "ok": False,
                    "mode": "sim",
                    "msg": f"切入真机模式失败（已安全回退 SIM）：{err_msg}",
                    "preflight": preflight_report,
                }

            self._active = nxt
            if mode == "real":
                msg = (
                    "已切入 REAL 只读体检模式 (Dry-Run)：零力矩写入，仅监测双摄与姿态。"
                    if dry_run
                    else "硬件检测通过！已连接真机并立即进入原地定住 (HOLD)，可笛卡尔微调或对齐后切 TELEOP。"
                )
            else:
                msg = (
                    "已切回 SIM 仿真沙盒（注：真机退出时仍保持上电定住以防坠落，如需断电请先手托球拍）。"
                    if was_real_torque
                    else "已切回 SIM 仿真沙盒（原地定住 HOLD，可直接拖拽白球测试）。"
                )
            return {
                "ok": True,
                "mode": mode,
                "dry_run": bool(dry_run) if mode == "real" else False,
                "msg": msg,
                "preflight": preflight_report,
            }

    # ---- Delegated Controller API (Drop-in Compatible with HarnessHTTPServer) ----

    def enqueue_command(self, cmd: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            b = self._active
        if b is None:
            return {"ok": False, "msg": "后端正在切换中，请稍后再试。"}
        return b.enqueue_command(cmd, payload)

    def get_snapshot(self) -> dict[str, Any]:
        with self._lock:
            b = self._active
            pf = self._last_preflight
        if b is None:
            return {"mode": "IDLE", "backend": "switching", "event_msg": "正在切换模式..."}
        snap = b.get_snapshot()
        snap["supports_mode_switch"] = True
        snap["last_preflight_verdict"] = pf.get("verdict") if pf else None
        return snap

    def get_jpeg(self, stream: str) -> bytes:
        with self._lock:
            b = self._active
        return b.get_jpeg(stream) if b is not None else b""

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            b = self._active
        return b.list_runs() if b is not None else []

    def update_run_note(self, run_id: int, note: str) -> bool:
        with self._lock:
            b = self._active
        return b.update_run_note(run_id, note) if b is not None else False
