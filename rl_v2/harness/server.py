"""Zero-dependency local HTTP + MJPEG server for the SO-101 5 V RL Balancing Harness."""
from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from rl_v2.harness.backends import BaseHarnessController

WEB_UI_PATH = Path(__file__).resolve().parent / "web_ui.html"


class HarnessHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], controller: BaseHarnessController) -> None:
        self.controller = controller
        self.ui_html = WEB_UI_PATH.read_bytes()
        super().__init__(server_address, HarnessRequestHandler)


class HarnessRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-poll GET access logs; errors still print via log_error
        return

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(raw, "application/json; charset=utf-8", status=status)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        raw = self.rfile.read(min(length, 65_536))
        return json.loads(raw.decode("utf-8"))

    def _stream_mjpeg(self, stream_name: str, fps: float = 15.0) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        boundary = b"--frame\r\n"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Connection", "close")
        self.end_headers()
        dt = 1.0 / max(1.0, fps)
        try:
            while not srv.controller._stop_evt.is_set():
                t0 = time.perf_counter()
                jpg = srv.controller.get_jpeg(stream_name)
                if jpg:
                    header = (
                        boundary
                        + b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header + jpg + b"\r\n")
                    self.wfile.flush()
                rem = dt - (time.perf_counter() - t0)
                if rem > 0:
                    time.sleep(rem)
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def do_GET(self) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        path = urlparse(self.path).path

        if path in ("/", "/index.html"):
            self._send_bytes(srv.ui_html, "text/html; charset=utf-8")
            return
        if path == "/api/state":
            self._send_json(srv.controller.get_snapshot())
            return
        if path == "/api/hardware_config":
            if hasattr(srv.controller, "get_hardware_config"):
                self._send_json(srv.controller.get_hardware_config())
            else:
                self._send_json({"discovered_ports": []})
            return
        if path == "/api/runs":
            self._send_json({"session_dir": str(srv.controller.session_dir), "runs": srv.controller.list_runs()})
            return
        if path == "/api/runs/csv":
            csv_path = srv.controller.session_dir / "runs_summary.csv"
            body = csv_path.read_bytes() if csv_path.exists() else b"run_id,timestamp,mode,mapper_type,balance_s,outcome\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/csv; charset=utf-8")
            self.send_header("Content-Disposition", 'attachment; filename="runs_summary.csv"')
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/stream/wrist":
            self._stream_mjpeg("wrist", fps=15.0)
            return
        if path == "/stream/mujoco":
            self._stream_mjpeg("mujoco", fps=15.0)
            return
        if path == "/stream/top":
            self._stream_mjpeg("top", fps=12.0)
            return
        if path.startswith("/snap/"):
            stream_name = path.split("/snap/", 1)[1]
            if stream_name in ("wrist", "mujoco", "top"):
                self._send_bytes(srv.controller.get_jpeg(stream_name), "image/jpeg")
                return

        self._send_json({"error": f"Not found: {path}"}, status=404)

    def do_POST(self) -> None:
        srv: HarnessHTTPServer = self.server  # type: ignore[assignment]
        path = urlparse(self.path).path
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json({"ok": False, "msg": f"Invalid JSON: {exc}"}, status=400)
            return

        if path == "/api/preflight":
            if hasattr(srv.controller, "run_preflight"):
                res = srv.controller.run_preflight(
                    deep_probe=bool(body.get("deep_probe", True)),
                    updates=body.get("config") if isinstance(body.get("config"), dict) else None,
                )
                self._send_json(res, status=200)
            else:
                self._send_json({"verdict": "SHALL_NOT_PASS", "can_enter_real": False, "summary": "当前实例未启用模式切换管理器。", "items": []}, status=400)
            return

        if path == "/api/switch_mode":
            if hasattr(srv.controller, "switch_mode"):
                res = srv.controller.switch_mode(
                    str(body.get("mode", "")),
                    dry_run=bool(body.get("dry_run", False)),
                    updates=body.get("config") if isinstance(body.get("config"), dict) else None,
                )
                self._send_json(res, status=200 if res.get("ok") else 400)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持热切 SIM/REAL 模式。"}, status=400)
            return

        if path == "/api/hardware_config":
            if hasattr(srv.controller, "update_hardware_config"):
                res = srv.controller.update_hardware_config(body)
                self._send_json(res, status=200)
            else:
                self._send_json({"ok": False, "msg": "当前实例不支持动态修改硬件配置。"}, status=400)
            return

        if path == "/api/cmd":
            cmd = str(body.get("cmd", "")).strip()
            if not cmd:
                self._send_json({"ok": False, "msg": "Missing `cmd` field."}, status=400)
                return
            res = srv.controller.enqueue_command(cmd, body)
            self._send_json(res, status=200 if res.get("ok") else 400)
            return

        if path == "/api/runs/note":
            rid = int(body.get("run_id", 0))
            note = str(body.get("note", ""))
            ok = srv.controller.update_run_note(rid, note)
            self._send_json({"ok": ok}, status=200 if ok else 404)
            return

        self._send_json({"error": f"Not found: {path}"}, status=404)
