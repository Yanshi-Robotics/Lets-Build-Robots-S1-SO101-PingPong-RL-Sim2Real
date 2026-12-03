#!/usr/bin/env python3
"""M4: Validate adaptive red-rubber + white-ball detector on real wrist-camera videos.

Evaluates:
  1. Blade detection rate across all 5 episodes' clamped hover frames (including mild top clipping).
  2. False-positive rate on empty-blade hover frames under real room specular glare.
  3. True-positive detection and trajectory stability on real white-ball-on-blade segments.
  4. Saves an annotated visual inspection contact sheet + JSON metrics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from audit_teleop_data import load_episodes
from video_io import decode_frames_bgr
from vision_white_ball import detect_white_ball_on_blade, draw_detection_overlay


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Validate V2 red-rubber + white-ball wrist detector on real videos.")
    ap.add_argument(
        "datasets",
        nargs="*",
        type=Path,
        default=[
            repo / "data/teleop_calibration/cn2_real2sim_20261202",
            repo / "data/teleop_calibration/cn2_real2sim_10ep_120s_20261203",
        ],
    )
    ap.add_argument("--out-json", type=Path, default=repo / "reports/real2sim_v2/m4_vision_validation.json")
    ap.add_argument("--out-sheet", type=Path, default=repo / "reports/real2sim_v2/m4_vision_validation.jpg")
    ap.add_argument("--stride", type=int, default=3, help="Evaluate every N-th frame (3 = 10 Hz).")
    args = ap.parse_args()

    # Verified empty-blade airborne hover segments (no ball on paddle, with real room overhead glare)
    empty_windows = {
        ("cn2_real2sim_20261202", 0): (14.0, 29.0),
        ("cn2_real2sim_20261202", 1): (41.0, 54.0),
        ("cn2_real2sim_10ep_120s_20261203", 0): (16.0, 27.0),
        ("cn2_real2sim_10ep_120s_20261203", 1): (36.0, 44.0),
    }
    # Verified real white-ball-on-blade windows (all 3 real ball-on-blade episodes!)
    ball_windows = {
        ("cn2_real2sim_20261202", 2): (52.0, 59.5),
        ("cn2_real2sim_10ep_120s_20261203", 0): (31.0, 34.5),
        ("cn2_real2sim_10ep_120s_20261203", 1): (44.5, 47.0),
    }

    empty_total = empty_blade_ok = empty_fp = 0
    ball_total = ball_blade_ok = ball_tp = 0
    ball_tracks = []
    empty_samples = []
    ball_samples = []
    blade_centers = []

    for ds_dir in args.datasets:
        _, episodes = load_episodes(ds_dir)
        for ep in episodes:
            key = (ep["dataset"], ep["episode_index"])
            vid = ep["wrist_video"]
            if vid is None or not vid.exists():
                continue
            t = ep["timestamp"]
            g_idx = ep["global_frame_index"]

            # Pre-collect all frame indices needed from this episode and decode in ONE fast PyAV pass
            empty_idxs = np.array([], dtype=np.int64)
            ball_idxs = np.array([], dtype=np.int64)
            if key in empty_windows:
                t0, t1 = empty_windows[key]
                empty_idxs = np.where((t >= t0) & (t <= t1))[0][:: args.stride]
            if key in ball_windows:
                t0, t1 = ball_windows[key]
                ball_idxs = np.where((t >= t0) & (t <= t1))[0][:: max(1, args.stride // 2)]
            needed = [int(g_idx[li]) for li in np.concatenate([empty_idxs, ball_idxs])]
            frames_map = decode_frames_bgr(vid, needed)

            # 1. Empty-blade glare false-positive benchmark
            if len(empty_idxs) > 0:
                picked = False
                for li in empty_idxs:
                    frame = frames_map.get(int(g_idx[li]))
                    if frame is None:
                        continue
                    res = detect_white_ball_on_blade(frame)
                    empty_total += 1
                    if res.blade_found:
                        empty_blade_ok += 1
                        blade_centers.append(
                            {
                                "dataset": ep["dataset"],
                                "ep": ep["episode_index"],
                                "t_s": round(float(t[li]), 2),
                                "cx": round(res.blade_center_px[0], 1),
                                "cy": round(res.blade_center_px[1], 1),
                                "rx": round(res.blade_axes_px[0], 1),
                                "ry": round(res.blade_axes_px[1], 1),
                                "top_clipped": res.blade_top_clipped,
                            }
                        )
                    if res.ball_found:
                        empty_fp += 1
                    if not picked and li >= empty_idxs[len(empty_idxs) // 2]:
                        picked = True
                        lbl = f"EMPTY-GLARE {ep['dataset'][-4:]} Ep{ep['episode_index']} t={t[li]:.1f}s FP={res.ball_found}"
                        empty_samples.append(cv2.resize(draw_detection_overlay(frame, res, lbl), (400, 300)))

            # 2. Ball-on-blade detection sweep (find actual visible ball frames)
            if len(ball_idxs) > 0:
                seg_hits = []
                for li in ball_idxs:
                    frame = frames_map.get(int(g_idx[li]))
                    if frame is None:
                        continue
                    res = detect_white_ball_on_blade(frame)
                    ball_total += 1
                    if res.blade_found:
                        ball_blade_ok += 1
                    if res.ball_found:
                        ball_tp += 1
                        seg_hits.append((float(t[li]), res, frame))
                if seg_hits:
                    chosen = [seg_hits[0], seg_hits[len(seg_hits) // 2]] if len(seg_hits) >= 2 else [seg_hits[0]]
                    for ts_f, res, fr in chosen:
                        lbl = f"BALL-ON-BLADE {ep['dataset'][-4:]} Ep{ep['episode_index']} t={ts_f:.1f}s"
                        ball_samples.append(cv2.resize(draw_detection_overlay(fr, res, lbl), (400, 300)))
                    ball_tracks.append(
                        {
                            "dataset": ep["dataset"],
                            "ep": ep["episode_index"],
                            "detected_frames": len(seg_hits),
                            "time_span_s": [round(seg_hits[0][0], 2), round(seg_hits[-1][0], 2)],
                            "radius_px_median": round(float(np.median([x[1].ball_radius_px for x in seg_hits])), 1),
                            "u_range": [
                                round(float(min(x[1].ball_norm_uv[0] for x in seg_hits)), 3),
                                round(float(max(x[1].ball_norm_uv[0] for x in seg_hits)), 3),
                            ],
                            "v_range": [
                                round(float(min(x[1].ball_norm_uv[1] for x in seg_hits)), 3),
                                round(float(max(x[1].ball_norm_uv[1] for x in seg_hits)), 3),
                            ],
                        }
                    )

    # Compose 2-row visual validation sheet (Row 1: 4 empty glare frames; Row 2: up to 4 ball-on-blade frames)
    def pad_row(tiles: list[np.ndarray], n: int = 4) -> np.ndarray:
        out = list(tiles[:n])
        while len(out) < n:
            out.append(np.full((300, 400, 3), 24, dtype=np.uint8))
        return np.hstack(out)

    sheet = np.vstack([pad_row(empty_samples, 4), pad_row(ball_samples, 4)])
    args.out_sheet.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.out_sheet), sheet, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

    empty_fp_rate = empty_fp / max(1, empty_total)
    blade_rate = (empty_blade_ok + ball_blade_ok) / max(1, empty_total + ball_total)
    metrics = {
        "empty_hover_frames_tested": empty_total,
        "empty_blade_detected": empty_blade_ok,
        "empty_glare_false_positives": empty_fp,
        "empty_glare_fp_rate_pct": round(empty_fp_rate * 100.0, 2),
        "ball_window_frames_tested": ball_total,
        "ball_detected_frames": ball_tp,
        "overall_blade_detection_rate_pct": round(blade_rate * 100.0, 2),
        "ball_tracks": ball_tracks,
        "pass_glare_under_1pct": bool(empty_fp_rate < 0.01 and blade_rate > 0.95 and ball_tp >= 5),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
