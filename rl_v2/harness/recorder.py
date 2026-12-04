"""Asynchronous per-run logger (MP4 + NPZ + JSONL + CSV) decoupled from the 30 Hz motor loop."""
from __future__ import annotations

import csv
import json
import queue
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rl_v2.harness.state_machine import RunSummary

CSV_COLUMNS = [
    "run_id",
    "timestamp",
    "mode",
    "mapper_type",
    "armed_wait_s",
    "balance_s",
    "passed_10s",
    "outcome",
    "reason",
    "final_dist_mm",
    "min_voltage_v",
    "peak_current_ma",
    "peak_elbow_load_pct",
    "max_temp_c",
    "frames",
    "note",
]


class AsyncRunRecorder:
    """Background worker that writes per-run MP4s, NPZ telemetry, and runs_summary.csv without stalling 30 Hz."""

    def __init__(self, session_dir: Path, fps: float = 30.0) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._q: queue.Queue[tuple[str, Any]] = queue.Queue(maxsize=600)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._summaries: list[dict[str, Any]] = []
        self._thread = threading.Thread(target=self._worker, name="HarnessRecorder", daemon=True)
        self._thread.start()

    def start_run(self, run_id: int) -> None:
        self._enqueue(("start", int(run_id)))

    def push_tick(
        self,
        tick_data: dict[str, Any],
        wrist_bgr: np.ndarray | None = None,
        top_bgr: np.ndarray | None = None,
    ) -> None:
        # Never block the 30 Hz motor thread; drop video copy only if queue is full
        item = (
            "tick",
            (
                tick_data,
                None if wrist_bgr is None else wrist_bgr.copy(),
                None if top_bgr is None else top_bgr.copy(),
            ),
        )
        try:
            self._q.put_nowait(item)
        except queue.Full:
            pass

    def end_run(self, summary: RunSummary) -> None:
        self._enqueue(("end", summary))

    def update_note(self, run_id: int, note: str) -> bool:
        with self._lock:
            found = False
            for row in self._summaries:
                if int(row["run_id"]) == int(run_id):
                    row["note"] = str(note)
                    found = True
                    break
            if found:
                self._flush_index_locked()
            return found

    def list_runs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._summaries]

    def close(self) -> None:
        self._enqueue(("close", None))
        self._thread.join(timeout=5.0)

    def _enqueue(self, item: tuple[str, Any]) -> None:
        try:
            self._q.put(item, timeout=1.0)
        except queue.Full:
            pass

    def _flush_index_locked(self) -> None:
        jsonl_path = self.session_dir / "runs_index.jsonl"
        csv_path = self.session_dir / "runs_summary.csv"
        with jsonl_path.open("w", encoding="utf-8") as fj:
            for row in self._summaries:
                fj.write(json.dumps(row, ensure_ascii=False) + "\n")
        with csv_path.open("w", encoding="utf-8", newline="") as fc:
            w = csv.DictWriter(fc, fieldnames=CSV_COLUMNS)
            w.writeheader()
            for row in self._summaries:
                w.writerow({k: row.get(k, "") for k in CSV_COLUMNS})

    def _worker(self) -> None:
        active_id: int | None = None
        buf: dict[str, list] = {}
        w_wrist: cv2.VideoWriter | None = None
        w_top: cv2.VideoWriter | None = None

        def _release_writers() -> None:
            nonlocal w_wrist, w_top
            if w_wrist is not None:
                w_wrist.release()
                w_wrist = None
            if w_top is not None:
                w_top.release()
                w_top = None

        while not self._stop.is_set():
            try:
                kind, payload = self._q.get(timeout=0.2)
            except queue.Empty:
                continue

            if kind == "close":
                _release_writers()
                break

            if kind == "start":
                _release_writers()
                active_id = int(payload)
                buf = {
                    k: []
                    for k in (
                        "t_s",
                        "q_deg",
                        "q_target_deg",
                        "action_rl",
                        "ball_obs",
                        "dist_mm",
                        "voltage_v",
                        "current_ma",
                        "load_pct",
                        "temp_c",
                    )
                }

            elif kind == "tick" and active_id is not None:
                td, f_wrist, f_top = payload
                for k in buf:
                    if k in td:
                        buf[k].append(td[k])
                if f_wrist is not None:
                    if w_wrist is None:
                        h, w = f_wrist.shape[:2]
                        p = self.session_dir / f"run_{active_id:03d}_wrist.mp4"
                        w_wrist = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    w_wrist.write(f_wrist)
                if f_top is not None:
                    if w_top is None:
                        h, w = f_top.shape[:2]
                        p = self.session_dir / f"run_{active_id:03d}_top.mp4"
                        w_top = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))
                    w_top.write(f_top)

            elif kind == "end":
                summary: RunSummary = payload
                rid = summary.run_id
                _release_writers()
                if buf and buf.get("t_s"):
                    npz_path = self.session_dir / f"run_{rid:03d}.npz"
                    np.savez_compressed(npz_path, **{k: np.asarray(v) for k, v in buf.items()})
                buf = {}
                active_id = None
                row = asdict(summary)
                row["timestamp"] = datetime.fromtimestamp(summary.started_at_wall).isoformat(timespec="seconds")
                row["npz_file"] = f"run_{rid:03d}.npz"
                row["wrist_mp4"] = f"run_{rid:03d}_wrist.mp4"
                with self._lock:
                    self._summaries.append(row)
                    self._flush_index_locked()
