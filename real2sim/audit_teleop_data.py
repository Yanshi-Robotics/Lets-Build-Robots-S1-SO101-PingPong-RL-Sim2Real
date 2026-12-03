#!/usr/bin/env python3
"""Offline audit for Real2Sim teleoperation calibration datasets.

Supports both:
  1. LeRobot v3 datasets (meta/info.json + data/chunk-*/file-*.parquet + videos/**/*.mp4)
  2. Single-bus full-telemetry recordings from record_calibration_teleop.py (meta.json + episode_*.npz + *.mp4)

Outputs a structured JSON summary and a visual contact sheet of wrist/top keyframes
across all episodes for human/agent verification.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyarrow.parquet as pq

from video_io import decode_frames_bgr

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_roll",
    "gripper",
]


@dataclass
class PlateauSummary:
    start_s: float
    end_s: float
    duration_s: float
    mean_state_deg: list[float]
    mean_action_deg: list[float]
    mean_err_deg: list[float]
    max_arm_jitter_deg: float


def _find_video_file(ds_dir: Path, camera_key: str, ep_idx: int) -> Path | None:
    """Locate wrist or top MP4 file for either LeRobot v3 or npz recordings."""
    # Single-bus layout
    direct = ds_dir / f"episode_{ep_idx + 1:03d}_{camera_key}.mp4"
    if direct.exists():
        return direct
    # LeRobot v3 layout: videos/observation.images.<cam>/chunk-000/file-000.mp4
    cam_dir = ds_dir / "videos" / f"observation.images.{camera_key}"
    if cam_dir.exists():
        mp4s = sorted(cam_dir.rglob("*.mp4"))
        if mp4s:
            return mp4s[0]
    return None


def _extract_frame(video_path: Path | None, frame_idx: int) -> np.ndarray | None:
    if video_path is None or not video_path.exists():
        return None
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(0, frame_idx)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def load_episodes(ds_dir: Path) -> tuple[str, list[dict[str, Any]]]:
    """Load episodes from either LeRobot v3 parquet or record_calibration_teleop npz."""
    info_path = ds_dir / "meta" / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        parquets = sorted((ds_dir / "data").rglob("*.parquet"))
        tables = [pq.read_table(p).to_pydict() for p in parquets]
        act = np.concatenate([np.asarray(t["action"], dtype=np.float64) for t in tables], axis=0)
        st = np.concatenate([np.asarray(t["observation.state"], dtype=np.float64) for t in tables], axis=0)
        ts = np.concatenate([np.asarray(t["timestamp"], dtype=np.float64) for t in tables], axis=0)
        ep_col = np.concatenate([np.asarray(t["episode_index"], dtype=np.int64) for t in tables], axis=0)
        g_idx = np.concatenate([np.asarray(t["index"], dtype=np.int64) for t in tables], axis=0)

        # LeRobot v3 packs multiple episodes into a single video chunk; use global frame index
        episodes = []
        for e in sorted(int(x) for x in np.unique(ep_col)):
            mask = ep_col == e
            episodes.append(
                {
                    "dataset": ds_dir.name,
                    "episode_index": e,
                    "fps": float(info.get("fps", 30.0)),
                    "timestamp": ts[mask],
                    "action": act[mask],
                    "state": st[mask],
                    "global_frame_index": g_idx[mask],
                    "wrist_video": _find_video_file(ds_dir, "wrist", e),
                    "top_video": _find_video_file(ds_dir, "top", e),
                    "has_motor_telemetry": False,
                    "load_pct": None,
                    "voltage_v": None,
                    "temp_c": None,
                }
            )
        return "lerobot_v3", episodes

    # Single-bus .npz layout
    npz_files = sorted(ds_dir.glob("episode_*.npz"))
    if not npz_files:
        raise FileNotFoundError(f"No LeRobot meta/info.json or episode_*.npz found in {ds_dir}")
    episodes = []
    for idx, npz_path in enumerate(npz_files):
        z = np.load(npz_path)
        t_arr = np.asarray(z["t_state_s"], dtype=np.float64)
        t_arr = t_arr - t_arr[0]
        episodes.append(
            {
                "dataset": ds_dir.name,
                "episode_index": idx,
                "fps": 30.0,
                "timestamp": t_arr,
                "action": np.asarray(z["action_deg"], dtype=np.float64),
                "state": np.asarray(z["state_deg"], dtype=np.float64),
                "global_frame_index": np.arange(len(t_arr), dtype=np.int64),
                "wrist_video": _find_video_file(ds_dir, "wrist", idx),
                "top_video": _find_video_file(ds_dir, "top", idx),
                "has_motor_telemetry": "load_pct" in z,
                "load_pct": np.asarray(z["load_pct"], dtype=np.float64) if "load_pct" in z else None,
                "voltage_v": np.asarray(z["voltage_v"], dtype=np.float64) if "voltage_v" in z else None,
                "temp_c": np.asarray(z["temp_c"], dtype=np.float64) if "temp_c" in z else None,
            }
        )
    return "single_bus_npz", episodes


def _vel_lag_frames(a: np.ndarray, s: np.ndarray, max_lag: int = 10) -> tuple[int, float]:
    da = np.diff(a)
    ds = np.diff(s)
    if np.std(da) < 0.05 or np.std(ds) < 0.05:
        return 0, 0.0
    da_n = (da - da.mean()) / da.std()
    ds_n = (ds - ds.mean()) / ds.std()
    best_k, best_r = 0, -2.0
    for k in range(0, max_lag + 1):
        r = float(np.mean(da_n[: len(da_n) - k] * ds_n[k:])) if k > 0 else float(np.mean(da_n * ds_n))
        if r > best_r:
            best_r, best_k = r, k
    return best_k, best_r


def _find_static_clamped_plateaus(
    t: np.ndarray,
    a: np.ndarray,
    s: np.ndarray,
    min_dur_s: float = 1.5,
    max_arm_speed_dps: float = 3.0,
) -> list[PlateauSummary]:
    fps = 1.0 / max(float(np.median(np.diff(t))), 1e-3)
    min_frames = max(10, int(round(min_dur_s * fps)))
    speed = np.max(np.abs(np.diff(a[:, :5], axis=0)) * fps, axis=1)
    speed = np.r_[speed, speed[-1]]
    clamped = (s[:, 5] > 5.0) & (s[:, 5] < 22.0)
    mask = clamped & (speed < max_arm_speed_dps)
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return []
    runs: list[tuple[int, int]] = []
    start = prev = int(idx[0])
    for k in idx[1:]:
        k_i = int(k)
        if k_i == prev + 1:
            prev = k_i
        else:
            if prev - start + 1 >= min_frames:
                runs.append((start, prev))
            start = prev = k_i
    if prev - start + 1 >= min_frames:
        runs.append((start, prev))
    out = []
    for r0, r1 in runs:
        seg_s = s[r0 : r1 + 1]
        seg_a = a[r0 : r1 + 1]
        seg_e = seg_a - seg_s
        out.append(
            PlateauSummary(
                start_s=round(float(t[r0]), 2),
                end_s=round(float(t[r1]), 2),
                duration_s=round(float(t[r1] - t[r0]), 2),
                mean_state_deg=[round(float(v), 2) for v in seg_s.mean(axis=0)],
                mean_action_deg=[round(float(v), 2) for v in seg_a.mean(axis=0)],
                mean_err_deg=[round(float(v), 2) for v in seg_e.mean(axis=0)],
                max_arm_jitter_deg=round(float(seg_s[:, :5].std(axis=0).max()), 3),
            )
        )
    return out


def _annotate_tile(img: np.ndarray | None, label: str, size: tuple[int, int] = (320, 240)) -> np.ndarray:
    if img is None:
        tile = np.full((size[1], size[0], 3), 32, dtype=np.uint8)
        cv2.putText(tile, "NO FRAME", (70, size[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (120, 120, 255), 2)
    else:
        tile = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    cv2.rectangle(tile, (0, 0), (size[0], 24), (18, 22, 30), -1)
    cv2.putText(tile, label, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 240, 120), 1, cv2.LINE_AA)
    return tile


def audit_datasets(dataset_dirs: list[Path], out_json: Path, out_sheet: Path | None) -> dict[str, Any]:
    all_summaries = []
    sheet_rows = []
    total_frames = 0
    total_plateaus = 0
    total_wf_over_85 = 0

    for ds_dir in dataset_dirs:
        fmt, episodes = load_episodes(ds_dir)
        for ep in episodes:
            t = ep["timestamp"]
            a = ep["action"]
            s = ep["state"]
            g_idx = ep["global_frame_index"]
            dt = np.diff(t)
            err = a - s
            clamped = (s[:, 5] > 5.0) & (s[:, 5] < 22.0)
            hover_like = clamped & (s[:, 1] < -35.0) & (s[:, 4] < -40.0)
            fps_eff = float(1.0 / max(np.median(dt), 1e-6))
            lags = {}
            for j in range(5):
                k, r = _vel_lag_frames(a[:, j], s[:, j])
                lags[JOINT_NAMES[j]] = {"frames": k, "ms": round(k * 1000.0 / fps_eff, 1), "corr": round(r, 3)}

            plateaus = _find_static_clamped_plateaus(t, a, s)
            wf_over_85 = int(np.sum(s[:, 3] > 85.0))
            wf_peak = float(s[:, 3].max())
            g_err = err[:, 5]

            ep_summary: dict[str, Any] = {
                "dataset": ep["dataset"],
                "format": fmt,
                "episode_index": ep["episode_index"],
                "frames": int(len(t)),
                "duration_s": round(float(t[-1] - t[0]), 2),
                "fps_median": round(fps_eff, 2),
                "max_dt_ms": round(float(np.max(dt) * 1000.0), 2),
                "nan_count": int(np.isnan(a).sum() + np.isnan(s).sum()),
                "vel_cross_corr_lag": lags,
                "clamped_seconds": round(float(clamped.sum() / fps_eff), 2),
                "hover_seconds": round(float(hover_like.sum() / fps_eff), 2),
                "wrist_flex_max_deg": round(wf_peak, 2),
                "wrist_flex_over_85_frames": wf_over_85,
                "gripper_gap_below_minus3_sec": round(float(((g_err < -3.0) & clamped).sum() / fps_eff), 2),
                "gripper_gap_below_minus5_sec": round(float(((g_err < -5.0) & clamped).sum() / fps_eff), 2),
                "gripper_worst_gap_pct": round(float(g_err[clamped].min()), 2) if clamped.any() else 0.0,
                "gripper_median_gap_pct": round(float(np.median(g_err[clamped])), 2) if clamped.any() else 0.0,
                "static_plateaus": [asdict(p) for p in plateaus],
                "has_motor_telemetry": ep["has_motor_telemetry"],
            }
            if ep["has_motor_telemetry"] and ep["temp_c"] is not None:
                ep_summary["motor_telemetry"] = {
                    "max_temp_c": round(float(np.nanmax(ep["temp_c"])), 1),
                    "min_voltage_v": round(float(np.nanmin(ep["voltage_v"])), 2),
                    "peak_abs_load_pct": [round(float(v), 1) for v in np.nanmax(np.abs(ep["load_pct"]), axis=0)],
                }

            all_summaries.append(ep_summary)
            total_frames += len(t)
            total_plateaus += len(plateaus)
            total_wf_over_85 += wf_over_85

            # Extract 4 representative wrist frames + 1 top frame via AV1-safe batch decode
            if out_sheet is not None:
                c_idx = np.where(clamped)[0]
                h_idx = np.where(hover_like)[0]
                picks = []
                if len(c_idx) > 0:
                    picks.append(("grasp", int(c_idx[min(10, len(c_idx) - 1)])))
                else:
                    picks.append(("t20%", int(0.2 * len(t))))
                if len(h_idx) >= 3:
                    picks.append(("hover1", int(h_idx[int(0.2 * len(h_idx))])))
                    picks.append(("hover2", int(h_idx[int(0.55 * len(h_idx))])))
                    picks.append(("hover3", int(h_idx[int(0.85 * len(h_idx))])))
                else:
                    for frac, tag in [(0.4, "t40%"), (0.6, "t60%"), (0.8, "t80%")]:
                        picks.append((tag, int(frac * len(t))))
                wrist_indices = [int(g_idx[li]) for _, li in picks]
                wrist_frames = decode_frames_bgr(ep["wrist_video"], wrist_indices) if ep["wrist_video"] else {}
                row_tiles = []
                for tag, local_i in picks:
                    vf = int(g_idx[local_i])
                    frame = wrist_frames.get(vf)
                    lbl = f"{ep['dataset'][-4:]} Ep{ep['episode_index']} {tag} t={t[local_i]:.1f}s"
                    row_tiles.append(_annotate_tile(frame, lbl))
                top_local = picks[2][1]
                top_vf = int(g_idx[top_local])
                top_frames = decode_frames_bgr(ep["top_video"], [top_vf]) if ep["top_video"] else {}
                row_tiles.append(_annotate_tile(top_frames.get(top_vf), f"TOP Ep{ep['episode_index']} t={t[top_local]:.1f}s"))
                sheet_rows.append(np.hstack(row_tiles))

    if out_sheet is not None and sheet_rows:
        out_sheet.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_sheet), np.vstack(sheet_rows), [int(cv2.IMWRITE_JPEG_QUALITY), 90])

    # Overall verdict
    all_clean_fps = all(ep["fps_median"] >= 25.0 and ep["nan_count"] == 0 for ep in all_summaries)
    enough_episodes = len(all_summaries) >= 3
    has_plateaus = total_plateaus >= 3
    report = {
        "datasets": [str(d) for d in dataset_dirs],
        "total_episodes": len(all_summaries),
        "total_frames": total_frames,
        "total_static_plateaus": total_plateaus,
        "total_wrist_flex_over_85_frames": total_wf_over_85,
        "ready_for_real2sim_modeling": bool(all_clean_fps and enough_episodes and has_plateaus),
        "notes": [
            "Standard lerobot-record datasets include 30 Hz action/state/timestamps/wrist/top video; Present_Load/Voltage/Temperature registers are optional refinement via record_calibration_teleop.py.",
            f"Detected {total_wf_over_85} frames with wrist_flex > 85 deg across all episodes -> enforce wrist_flex <= 85 deg soft limit in gripper_guard.py.",
        ],
        "episodes": all_summaries,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Real2Sim teleoperation calibration datasets.")
    ap.add_argument("datasets", nargs="+", type=Path, help="One or more dataset directories.")
    ap.add_argument("--out-json", type=Path, required=True, help="Path to write JSON audit report.")
    ap.add_argument("--out-sheet", type=Path, default=None, help="Optional path for wrist/top keyframe contact sheet.")
    args = ap.parse_args()
    rep = audit_datasets(args.datasets, args.out_json, args.out_sheet)
    print(
        f"Audit complete: {rep['total_episodes']} episodes, {rep['total_frames']} frames, "
        f"{rep['total_static_plateaus']} static plateaus, ready={rep['ready_for_real2sim_modeling']}"
    )
    print(f"Saved report -> {args.out_json}")
    if args.out_sheet:
        print(f"Saved sheet  -> {args.out_sheet}")


if __name__ == "__main__":
    main()
