#!/usr/bin/env python3
"""M1: Build high-fidelity YINHE CN-2 CS MuJoCo 3D asset from orthographic calibration photos.

Extracts the real non-circular paddle contour from `03-front-flat-horizontal.jpg`,
generates watertight SI-unit (meters) layered visual STLs and a strictly flat-topped
convex blade collider (preventing mesh-ridge ball jitter), solves layer densities
subject to measured mass (118.0 g) and knife-edge CoM (L_com = 138.0 mm), integrates
the full 3D inertia tensor on a 0.5 mm voxel grid, emits `cn2_paddle.xml`, runs physics
sanity checks (including 3 s zero-drift horizontal ball rest), and renders a 6-view
inspection sheet.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np


def _write_binary_stl(path: Path, triangles: np.ndarray) -> None:
    """Write (N, 3, 3) float32 triangles to watertight binary STL."""
    tris = np.asarray(triangles, dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        f.write(b"YINHE CN-2 CS Real2Sim STL".ljust(80, b" "))
        f.write(struct.pack("<I", len(tris)))
        for tri in tris:
            v0, v1, v2 = tri[0], tri[1], tri[2]
            n = np.cross(v1 - v0, v2 - v0)
            norm = float(np.linalg.norm(n))
            n = n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
            f.write(struct.pack("<3f", *n))
            f.write(struct.pack("<3f", *v0))
            f.write(struct.pack("<3f", *v1))
            f.write(struct.pack("<3f", *v2))
            f.write(struct.pack("<H", 0))


def _extrude_symmetric_profile(xs: np.ndarray, half_ys: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """Build watertight closed prism from monotonic x[] and symmetric half-width y(x) >= 0.

    Returns (M, 3, 3) float32 triangles with outward normals. Top face lies strictly at z = z_hi.
    """
    # Build CCW 2D polygon: bottom edge (+x, -y) then top edge (-x, +y)
    pts: list[tuple[float, float]] = []
    for x, hy in zip(xs, half_ys):
        pts.append((float(x), -float(hy)))
    for x, hy in zip(xs[::-1], half_ys[::-1]):
        if hy > 1e-6 or len(pts) == 0:
            pts.append((float(x), float(hy)))
    # Remove consecutive duplicates
    poly = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - poly[-1][0], p[1] - poly[-1][1]) > 1e-6:
            poly.append(p)
    if len(poly) > 2 and math.hypot(poly[0][0] - poly[-1][0], poly[0][1] - poly[-1][1]) < 1e-6:
        poly.pop()

    # Check signed area -> ensure CCW
    area = 0.5 * sum(poly[i][0] * poly[(i + 1) % len(poly)][1] - poly[(i + 1) % len(poly)][0] * poly[i][1] for i in range(len(poly)))
    if area < 0:
        poly.reverse()

    cx = float(np.mean([p[0] for p in poly]))
    cy = 0.0  # guaranteed inside symmetric star-shaped paddle/blade/handle polygons
    n = len(poly)
    tris: list[list[list[float]]] = []
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        # Top cap (+Z outward normal)
        tris.append([[cx, cy, z_hi], [x0, y0, z_hi], [x1, y1, z_hi]])
        # Bottom cap (-Z outward normal)
        tris.append([[cx, cy, z_lo], [x1, y1, z_lo], [x0, y0, z_lo]])
        # Side quad (2 triangles, outward normal)
        tris.append([[x0, y0, z_lo], [x1, y1, z_lo], [x1, y1, z_hi]])
        tris.append([[x0, y0, z_lo], [x1, y1, z_hi], [x0, y0, z_hi]])
    return np.asarray(tris, dtype=np.float32)


def _convex_polygon_prism(xs: np.ndarray, half_ys: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
    """Convex-hull 2D silhouette extruded with strictly planar z_lo / z_hi faces."""
    pts2d = []
    for x, hy in zip(xs, half_ys):
        pts2d.append([x, -hy])
        pts2d.append([x, hy])
    pts_cv = np.asarray(pts2d, dtype=np.float32).reshape(-1, 1, 2)
    hull = cv2.convexHull(pts_cv, clockwise=False).reshape(-1, 2)
    # Ensure CCW
    area = 0.5 * sum(hull[i, 0] * hull[(i + 1) % len(hull), 1] - hull[(i + 1) % len(hull), 0] * hull[i, 1] for i in range(len(hull)))
    if area < 0:
        hull = hull[::-1]
    cx, cy = float(hull[:, 0].mean()), float(hull[:, 1].mean())
    n = len(hull)
    tris = []
    for i in range(n):
        x0, y0 = float(hull[i, 0]), float(hull[i, 1])
        x1, y1 = float(hull[(i + 1) % n, 0]), float(hull[(i + 1) % n, 1])
        tris.append([[cx, cy, z_hi], [x0, y0, z_hi], [x1, y1, z_hi]])
        tris.append([[cx, cy, z_lo], [x1, y1, z_lo], [x0, y0, z_lo]])
        tris.append([[x0, y0, z_lo], [x1, y1, z_lo], [x1, y1, z_hi]])
        tris.append([[x0, y0, z_lo], [x1, y1, z_hi], [x0, y0, z_hi]])
    return np.asarray(tris, dtype=np.float32)


def extract_cn2_profile(
    photo_path: Path,
    total_length_mm: float = 237.6,
    blade_width_mm: float = 148.4,
    handle_length_mm: float = 82.7,
    out_debug_img: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract clean symmetric half-width profile y_half(x) in meters from 03-front-flat-horizontal.jpg.

    In 03-front-flat-horizontal.jpg: blade tip is on the LEFT, handle butt is on the RIGHT.
    We map handle butt -> x = 0 and blade tip -> x = total_length_mm / 1000.
    """
    img = cv2.imread(str(photo_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read paddle photo: {photo_path}")
    h, w = img.shape[:2]
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Cutting mat is dark teal-green (H in 65..105, moderate/high S, low/mid V); steel tape is below y ~ 625
    # Paddle consists of saturated red rubber (H < 15 or H > 165) + warm light wood/tan (H in 10..35, V > 135)
    # + black YINHE logo badge inside handle
    red_mask = ((hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 166)) & (hsv[:, :, 1] >= 90) & (hsv[:, :, 2] >= 70)
    wood_mask = (hsv[:, :, 0] >= 10) & (hsv[:, :, 0] <= 38) & (hsv[:, :, 1] >= 25) & (hsv[:, :, 2] >= 120)
    # Restrict to mat region above steel tape
    roi = np.zeros((h, w), dtype=bool)
    roi[115 : int(0.82 * h), int(0.10 * w) : int(0.95 * w)] = True

    fg = ((red_mask | wood_mask) & roi).astype(np.uint8) * 255
    # Close interior holes (like the black YINHE badge on the handle)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (27, 27)))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

    n_cc, labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    mask = (labels == best).astype(np.uint8) * 255
    # Fill any tiny remaining interior contours
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(mask, cnts, -1, 255, thickness=cv2.FILLED)

    ys_nz, xs_nz = np.where(mask > 0)
    x_min_px, x_max_px = int(xs_nz.min()), int(xs_nz.max())
    y_min_px, y_max_px = int(ys_nz.min()), int(ys_nz.max())

    # Measure raw column height across x_min..x_max, then flip so x=0 is handle butt (x_max_px)
    raw_w_px = []
    for col in range(x_max_px, x_min_px - 1, -1):
        col_y = np.where(mask[:, col] > 0)[0]
        raw_w_px.append(float(col_y[-1] - col_y[0]) if len(col_y) > 1 else 0.0)
    raw_w_px = np.asarray(raw_w_px, dtype=np.float64)

    # Smooth gently while preserving sharp shoulder/handle geometry
    k = 7
    pad = np.pad(raw_w_px, k // 2, mode="edge")
    smooth_w_px = np.convolve(pad, np.ones(k) / k, mode="valid")

    # Resample onto clean 120-point grid in meters, scaled exactly to calibrated total_length & blade_width
    s_raw = np.linspace(0.0, total_length_mm / 1000.0, len(smooth_w_px))
    xs = np.linspace(0.0, total_length_mm / 1000.0, 120)
    w_interp = np.interp(xs, s_raw, smooth_w_px)
    # Exact scale factor so max blade width matches dual-photo cross-checked 148.4 mm
    scale_y = (blade_width_mm / 1000.0) / max(float(w_interp.max()), 1e-6)
    half_ys = 0.5 * w_interp * scale_y
    half_ys[-1] = 0.0  # crisp closed blade tip

    # Report waist & butt widths extracted from real contour
    handle_mask = xs <= handle_length_mm / 1000.0
    waist_mm = float(2.0 * half_ys[handle_mask & (xs >= 0.020) & (xs <= 0.070)].min() * 1000.0)
    butt_mm = float(2.0 * half_ys[2] * 1000.0)

    if out_debug_img is not None:
        vis = img.copy()
        cv2.drawContours(vis, cnts, -1, (0, 255, 100), 2)
        cv2.rectangle(vis, (x_min_px, y_min_px), (x_max_px, y_max_px), (255, 180, 0), 2)
        cv2.putText(
            vis,
            f"Extracted CN-2 contour: L={total_length_mm:.1f}mm W={blade_width_mm:.1f}mm waist={waist_mm:.1f}mm butt={butt_mm:.1f}mm",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        out_debug_img.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_debug_img), vis)

    meta = {
        "source_photo": photo_path.name,
        "bbox_px": [x_min_px, y_min_px, x_max_px, y_max_px],
        "extracted_waist_width_mm": round(waist_mm, 2),
        "extracted_butt_width_mm": round(butt_mm, 2),
        "calibrated_total_length_mm": total_length_mm,
        "calibrated_blade_width_mm": blade_width_mm,
    }
    return xs, half_ys, meta


def compute_layered_inertia(
    xs: np.ndarray,
    half_ys: np.ndarray,
    mass_kg: float = 0.1180,
    l_com_m: float = 0.1380,
    handle_len_m: float = 0.0827,
    red_rubber_len_m: float = 0.1430,
    t_wood_m: float = 0.0058,
    t_rubber_m: float = 0.0038,
    h_handle_m: float = 0.0208,
    dx_m: float = 0.0005,
) -> dict:
    """Solve wood & rubber densities to match (mass_kg, l_com_m) and numerically integrate full 3D inertia."""
    total_len_m = float(xs[-1])
    x_rubber_start = total_len_m - red_rubber_len_m
    h_cheek_m = 0.5 * (h_handle_m - t_wood_m)  # each side cheek thickness = 7.5 mm

    # Integrate exact 2D slices along x with dx = 0.5 mm (analytic in y and z -> exact to <1e-7!)
    gx = np.arange(0.5 * dx_m, total_len_m, dx_m)
    ghy = np.interp(gx, xs, half_ys)
    gw = 2.0 * ghy

    # Region volumes and moments (x, z)
    # 1. Wood core: z in [-t_wood/2, +t_wood/2]
    dV_wood = gw * t_wood_m * dx_m
    # 2. Handle cheeks (wood): x <= handle_len, two slabs at z in [±t_wood/2, ±h_handle/2]
    in_handle = gx <= handle_len_m
    dV_cheeks = np.where(in_handle, gw * (2.0 * h_cheek_m) * dx_m, 0.0)
    # 3. Red rubber + orange sponge: x >= x_rubber_start, z in [+t_wood/2, +t_wood/2 + t_rubber]
    in_rubber = gx >= x_rubber_start
    dV_rubber = np.where(in_rubber, gw * t_rubber_m * dx_m, 0.0)

    V_w = float((dV_wood + dV_cheeks).sum())
    V_r = float(dV_rubber.sum())
    Mx_w = float(((dV_wood + dV_cheeks) * gx).sum())
    Mx_r = float((dV_rubber * gx).sum())

    # Solve 2x2 linear system: rho_w * V_w + rho_r * V_r = m, rho_w * Mx_w + rho_r * Mx_r = m * l_com
    A = np.array([[V_w, V_r], [Mx_w, Mx_r]], dtype=np.float64)
    b = np.array([mass_kg, mass_kg * l_com_m], dtype=np.float64)
    rho_w, rho_r = np.linalg.solve(A, b)

    # Exact center of mass (x_com, 0, z_com)
    z_rubber_c = 0.5 * t_wood_m + 0.5 * t_rubber_m  # +4.8 mm
    m_w = rho_w * V_w
    m_r = rho_r * V_r
    x_com = (rho_w * Mx_w + rho_r * Mx_r) / (m_w + m_r)
    z_com = (m_r * z_rubber_c) / (m_w + m_r)

    # Analytic slab inertia integrated over x slices -> exact 3D inertia tensor about CoM
    def slab_inertia(dm: np.ndarray, x_s: np.ndarray, w_s: np.ndarray, z_lo: float, z_hi: float) -> np.ndarray:
        h_s = z_hi - z_lo
        z_c = 0.5 * (z_lo + z_hi)
        # Local slab moments about slab center
        ixx_loc = dm * (w_s**2 + h_s**2) / 12.0
        iyy_loc = dm * (dx_m**2 + h_s**2) / 12.0
        izz_loc = dm * (dx_m**2 + w_s**2) / 12.0
        # Parallel axis shift to global CoM (x_com, 0, z_com)
        rx = x_s - x_com
        rz = z_c - z_com
        ixx = float((ixx_loc + dm * (rz**2)).sum())
        iyy = float((iyy_loc + dm * (rx**2 + rz**2)).sum())
        izz = float((izz_loc + dm * (rx**2)).sum())
        ixz = float((-dm * rx * rz).sum())
        return np.array([[ixx, 0.0, ixz], [0.0, iyy, 0.0], [ixz, 0.0, izz]], dtype=np.float64)

    I_tot = (
        slab_inertia(rho_w * dV_wood, gx, gw, -0.5 * t_wood_m, 0.5 * t_wood_m)
        + slab_inertia(rho_w * 0.5 * dV_cheeks, gx, gw, 0.5 * t_wood_m, 0.5 * h_handle_m)
        + slab_inertia(rho_w * 0.5 * dV_cheeks, gx, gw, -0.5 * h_handle_m, -0.5 * t_wood_m)
        + slab_inertia(rho_r * dV_rubber, gx, gw, 0.5 * t_wood_m, 0.5 * t_wood_m + t_rubber_m)
    )
    eigvals = np.linalg.eigvalsh(I_tot)
    assert np.all(eigvals > 0), f"Non-positive inertia eigenvalues: {eigvals}"
    assert eigvals[0] + eigvals[1] > eigvals[2], f"Inertia triangle inequality failed: {eigvals}"

    return {
        "mass_kg": round(float(m_w + m_r), 6),
        "wood_plus_handle_mass_g": round(float(m_w * 1000.0), 2),
        "red_rubber_mass_g": round(float(m_r * 1000.0), 2),
        "rho_wood_kg_m3": round(float(rho_w), 1),
        "rho_rubber_kg_m3": round(float(rho_r), 1),
        "com_m": [round(float(x_com), 6), 0.0, round(float(z_com), 6)],
        # MuJoCo fullinertia order: Ixx, Iyy, Izz, Ixy, Ixz, Iyz
        "fullinertia_kg_m2": [
            round(float(I_tot[0, 0]), 8),
            round(float(I_tot[1, 1]), 8),
            round(float(I_tot[2, 2]), 8),
            0.0,
            round(float(I_tot[0, 2]), 8),
            0.0,
        ],
        "diag_inertia_kg_m2": [
            round(float(I_tot[0, 0]), 8),
            round(float(I_tot[1, 1]), 8),
            round(float(I_tot[2, 2]), 8),
        ],
    }


def write_cn2_mjcf(asset_dir: Path, inertia_info: dict, dims: dict) -> Path:
    """Emit compliant standalone cn2_paddle.xml (SI units, group 2 visual, group 3 collision, group 4 sites)."""
    cx, cy, cz = inertia_info["com_m"]
    fi = " ".join(f"{v:.8g}" for v in inertia_info["fullinertia_kg_m2"])
    blade_center_x = dims["total_length_m"] - 0.5 * dims["red_rubber_length_m"]
    top_z = 0.5 * dims["t_wood_m"] + dims["t_rubber_m"]
    mid_handle_x = 0.5 * dims["handle_length_m"]

    xml = f"""<mujoco model="yinhe_cn2_cs_paddle">
  <compiler angle="radian" meshdir="."/>
  <default>
    <default class="cn2_visual">
      <geom type="mesh" group="2" contype="0" conaffinity="0" density="0" mass="0"/>
    </default>
    <default class="cn2_collision">
      <geom type="mesh" group="3" contype="1" conaffinity="1" density="0" mass="0" condim="4" friction="0.85 0.008 0.0002" solref="0.004 1"/>
    </default>
  </default>

  <asset>
    <mesh name="cn2_wood_core" file="cn2_wood_core.stl"/>
    <mesh name="cn2_red_rubber" file="cn2_red_rubber.stl"/>
    <mesh name="cn2_handle" file="cn2_handle.stl"/>
    <mesh name="cn2_blade_col" file="cn2_blade_col.stl"/>
    <mesh name="cn2_handle_col" file="cn2_handle_col.stl"/>

    <material name="cn2_wood_mat" rgba="0.86 0.72 0.48 1.0" roughness="0.55" specular="0.15"/>
    <material name="cn2_rubber_mat" rgba="0.84 0.14 0.12 1.0" roughness="0.45" specular="0.25"/>
    <material name="cn2_handle_mat" rgba="0.72 0.56 0.42 1.0" roughness="0.65" specular="0.10"/>
  </asset>

  <worldbody>
    <!-- Origin (0,0,0) = handle butt centerline at wood midplane; +X = butt->tip, +Y = left, +Z = red rubber normal -->
    <body name="cn2_paddle" pos="0 0 0" quat="1 0 0 0">
      <inertial pos="{cx:.6f} {cy:.6f} {cz:.6f}" mass="{inertia_info['mass_kg']:.6f}" fullinertia="{fi}"/>

      <!-- Visual meshes (group 2, non-colliding, zero mass) -->
      <geom name="cn2_vis_wood" class="cn2_visual" mesh="cn2_wood_core" material="cn2_wood_mat"/>
      <geom name="cn2_vis_rubber" class="cn2_visual" mesh="cn2_red_rubber" material="cn2_rubber_mat"/>
      <geom name="cn2_vis_handle" class="cn2_visual" mesh="cn2_handle" material="cn2_handle_mat"/>

      <!-- Collision prisms (group 3, strictly planar red rubber top at z = +{top_z:.4f} m) -->
      <geom name="cn2_col_blade" class="cn2_collision" mesh="cn2_blade_col" rgba="0.90 0.20 0.20 0.45"/>
      <geom name="cn2_col_handle" class="cn2_collision" mesh="cn2_handle_col" rgba="0.20 0.60 0.90 0.45"/>

      <!-- Semantic affordance sites (group 4) -->
      <site name="blade_center" pos="{blade_center_x:.5f} 0 {top_z:.5f}" size="0.006" group="4" rgba="1 0.9 0 0.45"/>
      <site name="handle_mid_grasp" pos="{mid_handle_x:.5f} 0 0" size="0.006" group="4" rgba="0.1 0.9 0.3 0.45"/>
      <site name="com_marker" pos="{cx:.5f} 0 {cz:.5f}" size="0.005" group="4" rgba="0.2 0.5 1 0.45"/>
    </body>
  </worldbody>
</mujoco>
"""
    xml_path = asset_dir / "cn2_paddle.xml"
    xml_path.write_text(xml, encoding="utf-8")
    return xml_path


def verify_and_render_audit(xml_path: Path, out_sheet: Path, dims: dict, inertia_info: dict) -> dict:
    """Compile cn2_paddle.xml, run 3 s horizontal ball rest check, and render 6-view audit sheet."""
    # Build verification scene with floor + horizontal CN-2 paddle + 40 mm 2.7 g white ping-pong ball
    top_z = 0.5 * dims["t_wood_m"] + dims["t_rubber_m"]
    blade_cx = dims["total_length_m"] - 0.5 * dims["red_rubber_length_m"]
    paddle_z = 0.05
    ball_r = 0.020
    ball_z0 = paddle_z + top_z + ball_r + 0.002

    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.timestep = 1.0 / 480.0
    # Add light + floor + white ball to a temporary verification copy
    verify_xml = f"""<mujoco model="cn2_verify">
  <compiler angle="radian" meshdir="{xml_path.parent}"/>
  <option timestep="0.002083333" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="640" offheight="480"/>
    <headlight diffuse="0.75 0.75 0.75" ambient="0.30 0.30 0.30" specular="0.2 0.2 0.2"/>
  </visual>
  <asset>
    <mesh name="cn2_wood_core" file="cn2_wood_core.stl"/>
    <mesh name="cn2_red_rubber" file="cn2_red_rubber.stl"/>
    <mesh name="cn2_handle" file="cn2_handle.stl"/>
    <mesh name="cn2_blade_col" file="cn2_blade_col.stl"/>
    <mesh name="cn2_handle_col" file="cn2_handle_col.stl"/>
    <material name="cn2_wood_mat" rgba="0.86 0.72 0.48 1.0" roughness="0.55"/>
    <material name="cn2_rubber_mat" rgba="0.84 0.14 0.12 1.0" roughness="0.45"/>
    <material name="cn2_handle_mat" rgba="0.72 0.56 0.42 1.0" roughness="0.65"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.16 0.32 0.28" rgb2="0.19 0.37 0.32" width="256" height="256"/>
    <material name="mat_grid" texture="grid" texrepeat="12 12" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0.2 0.2 0.9" dir="-0.1 -0.1 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="desk" type="plane" size="1 1 0.01" material="mat_grid"/>
    <body name="cn2_paddle" pos="0 0 {paddle_z}">
      <inertial pos="{inertia_info['com_m'][0]} 0 {inertia_info['com_m'][2]}" mass="{inertia_info['mass_kg']}" fullinertia="{' '.join(map(str, inertia_info['fullinertia_kg_m2']))}"/>
      <geom name="vis_wood" type="mesh" group="2" contype="0" conaffinity="0" mass="0" mesh="cn2_wood_core" material="cn2_wood_mat"/>
      <geom name="vis_rubber" type="mesh" group="2" contype="0" conaffinity="0" mass="0" mesh="cn2_red_rubber" material="cn2_rubber_mat"/>
      <geom name="vis_handle" type="mesh" group="2" contype="0" conaffinity="0" mass="0" mesh="cn2_handle" material="cn2_handle_mat"/>
      <geom name="col_blade" type="mesh" group="3" contype="1" conaffinity="1" mass="0" mesh="cn2_blade_col" rgba="0.9 0.2 0.2 0.45" condim="4" friction="0.85 0.008 0.0002" solref="0.004 1"/>
      <geom name="col_handle" type="mesh" group="3" contype="1" conaffinity="1" mass="0" mesh="cn2_handle_col" rgba="0.2 0.6 0.9 0.45"/>
    </body>
    <body name="ball" pos="{blade_cx:.5f} 0 {ball_z0:.5f}">
      <freejoint name="ball_joint"/>
      <inertial pos="0 0 0" mass="0.0027" diaginertia="7.2e-7 7.2e-7 7.2e-7"/>
      <geom name="ball_geom" type="sphere" size="{ball_r}" rgba="0.98 0.98 0.98 1.0" condim="4" friction="0.6 0.004 0.0001" solref="0.004 1"/>
    </body>
  </worldbody>
</mujoco>
"""
    # 1. Verify standalone xml compiles cleanly
    m_standalone = spec.compile()
    standalone_mass = float(m_standalone.body("cn2_paddle").mass[0])
    standalone_com = m_standalone.body("cn2_paddle").ipos.tolist()

    # 2. Verify horizontal ball resting stability for 3.0 seconds
    m = mujoco.MjModel.from_xml_string(verify_xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    p0 = d.body("ball").xpos.copy()
    for _ in range(int(3.0 / m.opt.timestep)):
        mujoco.mj_step(m, d)
    p1 = d.body("ball").xpos.copy()
    drift_xy_mm = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) * 1000.0)
    z_err_mm = float(abs((p1[2] - ball_r) - (paddle_z + top_z)) * 1000.0)

    # 3. Render 6-view inspection sheet (4 visual views + 2 collision-group views)
    try:
        renderer = mujoco.Renderer(m, height=360, width=480)
    except Exception:
        os.environ["MUJOCO_GL"] = "osmesa"
        renderer = mujoco.Renderer(m, height=360, width=480)

    views = [
        ("1. Top Red Rubber (+Z)", [0.12, 0.0, paddle_z], 0.34, 90, -89.0, False),
        ("2. 3/4 Hero + 40mm Ball", [0.12, 0.0, paddle_z + 0.01], 0.34, 135, -35.0, False),
        ("3. Side Layered Profile (9.6mm)", [0.12, 0.0, paddle_z + 0.005], 0.30, 90, -4.0, False),
        ("4. Bottom Wood Back (-Z)", [0.12, 0.0, paddle_z], 0.34, 90, 88.0, False),
        ("5. Collision Prisms Top (Group 3)", [0.12, 0.0, paddle_z], 0.34, 90, -89.0, True),
        ("6. Collision Prisms 3/4 (Flat Top)", [0.12, 0.0, paddle_z + 0.01], 0.34, 135, -28.0, True),
    ]
    tiles = []
    for title, lookat, dist, az, el, show_col in views:
        cam = mujoco.MjvCamera()
        cam.lookat[:] = lookat
        cam.distance = dist
        cam.azimuth = az
        cam.elevation = el
        opt = mujoco.MjvOption()
        opt.geomgroup[2] = 0 if show_col else 1
        opt.geomgroup[3] = 1 if show_col else 0
        renderer.update_scene(d, camera=cam, scene_option=opt)
        rgb = renderer.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        cv2.rectangle(bgr, (0, 0), (480, 28), (18, 24, 34), -1)
        cv2.putText(bgr, title, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 240, 140), 1, cv2.LINE_AA)
        tiles.append(bgr)
    renderer.close()

    sheet = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    out_sheet.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_sheet), sheet)

    return {
        "standalone_mass_kg": round(standalone_mass, 6),
        "standalone_com_m": [round(float(x), 6) for x in standalone_com],
        "ball_rest_3s_xy_drift_mm": round(drift_xy_mm, 4),
        "ball_rest_3s_surface_z_err_mm": round(z_err_mm, 4),
        "pass": bool(abs(standalone_mass - 0.118) < 1e-4 and drift_xy_mm < 0.5 and z_err_mm < 1.0),
    }


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description="Build YINHE CN-2 CS 3D MuJoCo asset from calibration photos.")
    ap.add_argument("--photo", type=Path, default=repo / "data/paddle_measurements/raw/03-front-flat-horizontal.jpg")
    ap.add_argument("--asset-dir", type=Path, default=repo / "real2sim/assets/cn2_paddle")
    ap.add_argument("--derived-dir", type=Path, default=repo / "data/paddle_measurements/derived")
    ap.add_argument("--report-sheet", type=Path, default=repo / "reports/real2sim_v2/cn2_paddle_6view_audit.png")
    args = ap.parse_args()

    dims = {
        "total_length_m": 0.2376,
        "blade_width_m": 0.1484,
        "blade_length_m": 0.1549,
        "red_rubber_length_m": 0.1430,
        "handle_length_m": 0.0827,
        "t_wood_m": 0.0058,
        "t_rubber_m": 0.0038,
        "t_total_m": 0.0096,
        "h_handle_m": 0.0208,
    }

    xs, half_ys, contour_meta = extract_cn2_profile(
        args.photo,
        total_length_mm=dims["total_length_m"] * 1000.0,
        blade_width_mm=dims["blade_width_m"] * 1000.0,
        handle_length_mm=dims["handle_length_m"] * 1000.0,
        out_debug_img=args.derived_dir / "cn2_contour_extraction.jpg",
    )

    # Save exact 2D contour JSON for downstream reproducibility
    args.derived_dir.mkdir(parents=True, exist_ok=True)
    (args.derived_dir / "cn2_contour_profile.json").write_text(
        json.dumps(
            {
                "meta": contour_meta,
                "x_m": [round(float(v), 6) for v in xs],
                "half_y_m": [round(float(v), 6) for v in half_ys],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Export layered visual STLs + strictly planar convex collision prisms
    z_w = 0.5 * dims["t_wood_m"]
    z_top = z_w + dims["t_rubber_m"]
    z_h = 0.5 * dims["h_handle_m"]

    _write_binary_stl(args.asset_dir / "cn2_wood_core.stl", _extrude_symmetric_profile(xs, half_ys, -z_w, z_w))

    x_rub0 = dims["total_length_m"] - dims["red_rubber_length_m"]
    xs_rub = np.concatenate([[x_rub0], xs[xs > x_rub0]])
    hy_rub = np.interp(xs_rub, xs, half_ys)
    _write_binary_stl(args.asset_dir / "cn2_red_rubber.stl", _extrude_symmetric_profile(xs_rub, hy_rub, z_w, z_top))

    # Handle grip cheeks: strictly top & bottom slabs outside wood core (zero z-fighting!)
    # Real CN-2 handle blocks stay ~24-31.8 mm wide (capped at 16 mm half-width so cheeks don't flare onto blade shoulder)
    x_h1 = dims["handle_length_m"]
    xs_han = np.concatenate([xs[xs < x_h1], [x_h1]])
    hy_han = np.minimum(np.interp(xs_han, xs, half_ys), 0.0160)
    tris_h_top = _extrude_symmetric_profile(xs_han, hy_han, z_w + 0.0001, z_h)
    tris_h_bot = _extrude_symmetric_profile(xs_han, hy_han, -z_h, -z_w - 0.0001)
    _write_binary_stl(args.asset_dir / "cn2_handle.stl", np.concatenate([tris_h_top, tris_h_bot], axis=0))

    # Collision prisms: blade starts cleanly at x = handle_length_m, handle covers [0, handle_length_m]
    xs_bld = np.concatenate([[x_h1], xs[xs > x_h1]])
    hy_bld = np.interp(xs_bld, xs, half_ys)
    _write_binary_stl(args.asset_dir / "cn2_blade_col.stl", _convex_polygon_prism(xs_bld, hy_bld, -z_w, z_top))
    _write_binary_stl(args.asset_dir / "cn2_handle_col.stl", _convex_polygon_prism(xs_han, hy_han, -z_h, z_h))

    inertia_info = compute_layered_inertia(
        xs,
        half_ys,
        mass_kg=0.1180,
        l_com_m=0.1380,
        handle_len_m=dims["handle_length_m"],
        red_rubber_len_m=dims["red_rubber_length_m"],
        t_wood_m=dims["t_wood_m"],
        t_rubber_m=dims["t_rubber_m"],
        h_handle_m=dims["h_handle_m"],
    )
    xml_path = write_cn2_mjcf(args.asset_dir, inertia_info, dims)
    verify = verify_and_render_audit(xml_path, args.report_sheet, dims, inertia_info)

    summary = {
        "contour_meta": contour_meta,
        "dims_m": dims,
        "inertia": inertia_info,
        "verification": verify,
        "xml_path": str(xml_path.relative_to(repo)),
    }
    (args.derived_dir / "cn2_m1_asset_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    assert verify["pass"], f"M1 asset verification failed: {verify}"


if __name__ == "__main__":
    main()
