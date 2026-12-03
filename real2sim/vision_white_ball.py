"""Adaptive red-rubber + white ping-pong ball detector for V2 direct-grasp wrist camera.

Designed for 640x480 RGB/BGR wrist frames (automatically scales area thresholds for
other resolutions) where the YINHE CN-2 CS red rubber fills the upper-central region
of the frame and a 40 mm white ping-pong ball rolls on top.

Key properties:
  - Builds a paddle-centric coordinate frame directly from the detected red-rubber
    convex hull/ellipse, automatically absorbing grasp-depth (+/-15 mm) and grasp-tilt
    (+/-8 deg) variation across desktop re-grasps.
  - Handles mild top-edge clipping (~8-10% when gripped close to the blade shoulder).
  - Rejects overhead specular glare via HSV saturation/value bounds, area bounds,
    fill ratio, aspect ratio, and circularity checks.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class DetectionResult:
    blade_found: bool
    blade_center_px: tuple[float, float]
    blade_axes_px: tuple[float, float]  # (semi_x, semi_y)
    blade_angle_deg: float
    blade_area_px: float
    blade_top_clipped: bool
    ball_found: bool
    ball_center_px: tuple[float, float]
    ball_radius_px: float
    ball_norm_uv: tuple[float, float]  # normalized to blade center & semi-axes, (-1..1)
    ball_score: float


def segment_red_rubber(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, dict]:
    """Segment the largest red-rubber blade region (ignoring the small red handle stripe)."""
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

    # Red wraps around H=0/180 in OpenCV HSV; S>=130 & V>=135 cleanly isolates bright red rubber from dark background/snacks
    r1 = cv2.inRange(hsv, np.array([0, 130, 135], np.uint8), np.array([10, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv, np.array([168, 130, 135], np.uint8), np.array([180, 255, 255], np.uint8))
    red = cv2.bitwise_or(r1, r2)

    k_open = max(3, int(round(5 * np.sqrt(scale))) | 1)
    k_close = max(5, int(round(7 * np.sqrt(scale))) | 1)
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open)))
    red = cv2.morphologyEx(red, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_close, k_close)))

    n_cc, labels, stats, cen = cv2.connectedComponentsWithStats(red, connectivity=8)
    min_blade_area = 12000.0 * scale
    best_id = -1
    best_area = 0.0
    for cid in range(1, n_cc):
        area = float(stats[cid, cv2.CC_STAT_AREA])
        cy = float(cen[cid][1])
        # Blade sits in upper 80% of the wrist frame; handle red stripe is small & near bottom
        if area >= min_blade_area and cy < 0.82 * h and area > best_area:
            best_area = area
            best_id = cid

    if best_id < 0:
        return np.zeros((h, w), dtype=np.uint8), None, {"found": False}

    blade_mask = (labels == best_id).astype(np.uint8) * 255
    cnts, _ = cv2.findContours(blade_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(cnts, key=cv2.contourArea)
    hull = cv2.convexHull(cnt)
    hull_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(hull_mask, [hull], -1, 255, thickness=cv2.FILLED)

    top_clipped = bool(np.any(blade_mask[0:3, :] > 0))
    if len(hull) >= 5:
        (cx, cy), (ax1, ax2), ang = cv2.fitEllipse(hull)
        # Ensure semi_x corresponds to horizontal width, semi_y to vertical height
        ys_h, xs_h = np.where(hull_mask > 0)
        rx = 0.5 * float(xs_h.max() - xs_h.min())
        ry = 0.5 * float(ys_h.max() - ys_h.min())
        cx = 0.5 * float(xs_h.max() + xs_h.min())
        cy = 0.5 * float(ys_h.max() + ys_h.min())
    else:
        ys_h, xs_h = np.where(hull_mask > 0)
        cx, cy = float(xs_h.mean()), float(ys_h.mean())
        rx = max(1.0, 0.5 * float(xs_h.max() - xs_h.min()))
        ry = max(1.0, 0.5 * float(ys_h.max() - ys_h.min()))
        ang = 0.0

    # Perspective foreshortening at ~31 deg wrist tilt gives natural ry/rx ~ 0.55;
    # only compensate when the far tip is genuinely clipped below that ratio.
    if top_clipped and ry < 0.48 * rx:
        cy = float(ys_h.max()) - 0.52 * rx
        ry = 0.52 * rx

    info = {
        "found": True,
        "center": (float(cx), float(cy)),
        "axes": (max(1.0, float(rx)), max(1.0, float(ry))),
        "angle_deg": float(ang),
        "area_px": float(cv2.contourArea(hull)),
        "top_clipped": top_clipped,
    }
    return hull_mask, hull, info


def detect_white_ball_on_blade(bgr: np.ndarray) -> DetectionResult:
    """Detect red rubber blade + 40 mm white ball inside it with strict red-collar glare rejection."""
    h, w = bgr.shape[:2]
    scale = (h * w) / (480.0 * 640.0)
    hull_mask, _, binfo = segment_red_rubber(bgr)
    if not binfo["found"]:
        return DetectionResult(False, (0.0, 0.0), (1.0, 1.0), 0.0, 0.0, False, False, (0.0, 0.0), 0.0, (0.0, 0.0), 0.0)

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    r1 = cv2.inRange(hsv, np.array([0, 130, 135], np.uint8), np.array([10, 255, 255], np.uint8))
    r2 = cv2.inRange(hsv, np.array([168, 130, 135], np.uint8), np.array([180, 255, 255], np.uint8))
    raw_red = cv2.bitwise_or(r1, r2)

    # Search strictly inside the red-rubber hull (NO lateral outward dilation onto background boxes!),
    # plus exclude the bottom wood-neck border so tan wood never leaks into the search region.
    roi_mask = hull_mask.copy()
    ys_h, _ = np.where(hull_mask > 0)
    y_bot = int(ys_h.max())
    roi_mask[max(0, y_bot - int(10 * np.sqrt(scale))) :, :] = 0

    # True white ping-pong ball: bright (V >= 180) and truly achromatic low saturation (S <= 60)
    white = cv2.inRange(hsv, np.array([0, 0, 180], np.uint8), np.array([180, 60, 255], np.uint8))
    cand = cv2.bitwise_and(white, roi_mask)
    k_m = max(3, int(round(5 * np.sqrt(scale))) | 1)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_m, k_m)))

    min_area = 1200.0 * scale
    max_area = 16000.0 * scale
    cnts, _ = cv2.findContours(cand, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    best_score = 0.0
    best_ball = None
    cx_b, cy_b = binfo["center"]
    rx_b, ry_b = binfo["axes"]
    k_ring = max(5, int(round(19 * np.sqrt(scale))) | 1)
    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_ring, k_ring))

    for cnt in cnts:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_area:
            continue
        perim = float(cv2.arcLength(cnt, True))
        if perim <= 1e-3:
            continue
        circularity = 4.0 * np.pi * area / (perim * perim)
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = max(bw, bh) / max(1.0, float(min(bw, bh)))
        fill = area / max(1.0, float(bw * bh))
        if circularity < 0.50 or aspect > 1.75 or fill < 0.50:
            continue
        m = cv2.moments(cnt)
        if m["m00"] <= 1e-6:
            continue
        bx = float(m["m10"] / m["m00"])
        by = float(m["m01"] / m["m00"])

        c_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(c_mask, [cnt], -1, 255, thickness=cv2.FILLED)
        mean_s = float(hsv[:, :, 1][c_mask > 0].mean())
        mean_v = float(hsv[:, :, 2][c_mask > 0].mean())
        # Reject tan wood, human skin, and dim glare spots
        if mean_s > 46.0 or mean_v < 195.0:
            continue

        # Red-collar verification: a real ball on the red rubber is surrounded by vivid red pixels
        # (rejects white snack boxes / tabletop clutter peeking across a concave blade edge!)
        ring = cv2.subtract(cv2.dilate(c_mask, ring_kernel), c_mask)
        ring_px = int(np.sum(ring > 0))
        red_ring_ratio = float(np.sum((ring > 0) & (raw_red > 0))) / max(1, ring_px)
        if red_ring_ratio < 0.35:
            continue

        score = circularity * fill * red_ring_ratio * (1.0 - mean_s / 100.0)
        if score > best_score:
            best_score = score
            radius = float(np.sqrt(area / np.pi))
            best_ball = (bx, by, radius, score)

    if best_ball is None:
        return DetectionResult(
            True,
            binfo["center"],
            binfo["axes"],
            binfo["angle_deg"],
            binfo["area_px"],
            binfo["top_clipped"],
            False,
            (0.0, 0.0),
            0.0,
            (0.0, 0.0),
            0.0,
        )

    bx, by, br, score = best_ball
    u_norm = (bx - cx_b) / rx_b
    v_norm = (by - cy_b) / ry_b
    return DetectionResult(
        True,
        binfo["center"],
        binfo["axes"],
        binfo["angle_deg"],
        binfo["area_px"],
        binfo["top_clipped"],
        True,
        (bx, by),
        br,
        (float(u_norm), float(v_norm)),
        float(score),
    )


def draw_detection_overlay(bgr: np.ndarray, res: DetectionResult, label: str = "") -> np.ndarray:
    """Render crisp red-rubber hull contour, crosshair, and detected white ball on a copy of bgr."""
    vis = bgr.copy()
    if res.blade_found:
        _, hull, _ = segment_red_rubber(bgr)
        if hull is not None:
            cv2.drawContours(vis, [hull], -1, (0, 255, 120), 2)
        cx, cy = int(round(res.blade_center_px[0])), int(round(res.blade_center_px[1]))
        cv2.line(vis, (cx - 12, cy), (cx + 12, cy), (0, 255, 255), 2)
        cv2.line(vis, (cx, cy - 12), (cx, cy + 12), (0, 255, 255), 2)
    if res.ball_found:
        bx, by = int(round(res.ball_center_px[0])), int(round(res.ball_center_px[1]))
        br = int(round(res.ball_radius_px))
        cv2.circle(vis, (bx, by), br, (255, 220, 0), 2)
        cv2.circle(vis, (bx, by), 3, (0, 120, 255), -1)
        txt = f"BALL u={res.ball_norm_uv[0]:+.2f} v={res.ball_norm_uv[1]:+.2f} r={res.ball_radius_px:.0f}px"
        cv2.putText(vis, txt, (max(8, bx - 90), max(46, by - br - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 230, 60), 2, cv2.LINE_AA)
    if label:
        cv2.rectangle(vis, (0, 0), (vis.shape[1], 26), (18, 22, 30), -1)
        cv2.putText(vis, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (240, 248, 255), 1, cv2.LINE_AA)
    return vis
