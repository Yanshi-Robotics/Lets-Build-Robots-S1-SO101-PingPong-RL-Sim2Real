"""Frame-accurate video decoder supporting LeRobot v3 AV1 MP4 (via PyAV) and OpenCV fallback."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def decode_frames_bgr(video_path: Path, frame_indices: list[int]) -> dict[int, np.ndarray]:
    """Decode requested 0-based frame indices into BGR uint8 arrays cleanly (AV1-safe)."""
    if not frame_indices or not video_path.exists():
        return {}
    targets = sorted(set(int(i) for i in frame_indices if i >= 0))
    if not targets:
        return {}
    max_target = targets[-1]
    target_set = set(targets)
    out: dict[int, np.ndarray] = {}

    # Prefer PyAV (handles LeRobot v3 AV1 software decoding via libdav1d cleanly)
    try:
        import av

        with av.open(str(video_path)) as container:
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            for idx, frame in enumerate(container.decode(video=0)):
                if idx in target_set:
                    out[idx] = frame.to_ndarray(format="bgr24")
                if idx >= max_target:
                    break
        if out:
            return out
    except Exception:
        pass

    # Fallback: OpenCV (for non-AV1 mp4v/h264 files)
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        for idx in targets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, img = cap.read()
            if ok:
                out[idx] = img
        cap.release()
    return out
