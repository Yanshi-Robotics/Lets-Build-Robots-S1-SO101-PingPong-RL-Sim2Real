"""Full geometric, slicing, bed-fit, camera-FOV, and bending-stiffness audit + CAD engineering sheets for SO-101 R2."""
from __future__ import annotations

import json
import math
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
DELIV = ROOT / "deliverables"
CAD_DIR = ROOT / "cad"
ASSETS_STL = ROOT.parent / "balance" / "assets" / "so101" / "assets"


def check_mesh_and_slices(stl_path: Path, mf_path: Path, step_vol_mm3: float, layer_h: float = 0.2) -> dict:
    mesh = trimesh.load(str(stl_path), force="mesh")
    assert isinstance(mesh, trimesh.Trimesh)
    comps = mesh.split(only_watertight=False)
    zmin, zmax = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    n_layers = int(math.floor((zmax - zmin) / layer_h))
    zs = [zmin + (i + 0.5) * layer_h for i in range(n_layers)]
    empty_layers = 0
    open_contours = 0
    contours_per_layer: list[int] = []
    layer0_area_mm2 = 0.0

    for idx, z in enumerate(zs):
        sec = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
        if sec is None:
            empty_layers += 1
            contours_per_layer.append(0)
            continue
        p2d, _ = sec.to_2D()
        # Check open entities
        for ent in p2d.entities:
            if not ent.closed:
                open_contours += 1
        contours_per_layer.append(len(p2d.entities))
        if idx == 0:
            from functools import reduce
            polys = [p for p in p2d.polygons_closed if p is not None and p.is_valid and p.area > 1e-6]
            if polys:
                reg = reduce(lambda a, b: a.symmetric_difference(b), polys)
                layer0_area_mm2 = float(reg.area)

    # Exact rotated bounding box on 180x180 / 220x220 / 256x256 beds using real XY vertices!
    xy = mesh.vertices[:, :2]
    best_sq = (float("inf"), 0.0, 0.0, 0.0)
    for deg in range(0, 91, 1):
        th = math.radians(deg)
        c, s = math.cos(th), math.sin(th)
        rx = xy[:, 0] * c - xy[:, 1] * s
        ry = xy[:, 0] * s + xy[:, 1] * c
        ex, ey = float(rx.max() - rx.min()), float(ry.max() - ry.min())
        sq = max(ex, ey)
        if sq < best_sq[0]:
            best_sq = (sq, float(deg), ex, ey)

    # 3MF unit & extent verification
    mf_unit = "unknown"
    with zipfile.ZipFile(mf_path, "r") as zin:
        mkey = [k for k in zin.namelist() if k.lower().endswith("3dmodel.model")][0]
        root_xml = ET.fromstring(zin.read(mkey))
        mf_unit = root_xml.attrib.get("unit", "unknown")
    m3 = trimesh.load(str(mf_path), force="mesh")
    mf_delta = float(max(abs(a - b) for a, b in zip(mesh.extents, m3.extents)))

    stl_vol = float(mesh.volume)
    vol_delta = abs(stl_vol - step_vol_mm3) / max(step_vol_mm3, 1e-6)
    return {
        "stl_watertight": bool(mesh.is_watertight),
        "winding_consistent": bool(mesh.is_winding_consistent),
        "mesh_components": len(comps),
        "stl_volume_mm3": round(stl_vol, 3),
        "step_volume_mm3": round(step_vol_mm3, 3),
        "volume_delta_fraction": round(vol_delta, 6),
        "bounds_mm": [[round(float(x), 3) for x in row] for row in mesh.bounds],
        "extents_mm": [round(float(x), 3) for x in mesh.extents],
        "bed_contact_layer0_area_mm2": round(layer0_area_mm2, 1),
        "sliced_layer_height_mm": layer_h,
        "sliced_layers": n_layers,
        "empty_layers": empty_layers,
        "open_contours": open_contours,
        "min_square_bed_mm": round(best_sq[0], 2),
        "min_square_bed_angle_deg": best_sq[1],
        "min_square_bed_xy_mm": [round(best_sq[2], 2), round(best_sq[3], 2)],
        "fits_180x180": bool(best_sq[0] <= 178.0),
        "fits_220x220_straight": bool(max(mesh.extents[0], mesh.extents[1]) <= 218.0),
        "fits_256x256_straight": bool(max(mesh.extents[0], mesh.extents[1]) <= 254.0),
        "3mf_unit": mf_unit,
        "3mf_extent_max_delta_mm": round(mf_delta, 6),
        "limits": "Geometric cross-sections only, not printer-specific G-code or physical print validation.",
    }


def estimate_cantilever_stiffness(gripper_stl: Path, E_pa: float, mass_kg: float) -> dict:
    """Integrate actual cross-section bending stiffness I_xx(z) along Z=-106..-215 mm under 5 N tip load."""
    mesh = trimesh.load(str(gripper_stl), force="mesh")
    # In gripper frame, cantilever runs from z_clamp=-105.8 to z_load=-215.0 (length L = 109.2 mm);
    # bending is in X-Z plane (deflection along X), so second moment of area is about section centroidal Y axis: I_yy = int (x - xbar)^2 dA!
    z_pts = np.linspace(-106.5, -214.0, 55)
    dz = abs(z_pts[1] - z_pts[0]) * 1e-3
    z_load = -215.0
    inv_EI = []
    min_I_mm4 = float("inf")
    for z in z_pts:
        sec = mesh.section(plane_origin=[0.0, 0.0, float(z)], plane_normal=[0.0, 0.0, 1.0])
        if sec is None:
            continue
        # Sample section vertices in XY (plane normal +Z so 2D coords align with X, Y!)
        # Use shapely polygons directly in X, Y via transform
        p2d, T = sec.to_2D()
        # Transform 2D polygon rings back to 3D X,Y to compute exact I about Y (bending in X)
        I_mm4 = 0.0
        A_tot = 0.0
        # Compute centroid X first via polygon triangulation / dense grid over section bbox
        polys = [p for p in p2d.polygons_closed if p is not None and p.is_valid and p.area > 1e-6]
        if not polys:
            continue
        from functools import reduce
        from shapely.geometry import Point

        u = reduce(lambda a, b: a.symmetric_difference(b), polys)
        minx, miny, maxx, maxy = u.bounds
        step = 0.35
        xs = np.arange(minx + step / 2, maxx, step)
        ys = np.arange(miny + step / 2, maxy, step)
        pts_x = []
        for xv in xs:
            for yv in ys:
                if u.contains(Point(float(xv), float(yv))):
                    p3 = T @ np.array([xv, yv, 0.0, 1.0])
                    pts_x.append(float(p3[0]))
        if len(pts_x) < 4:
            continue
        arr_x = np.array(pts_x)
        xbar = float(np.mean(arr_x))
        dA = step * step  # mm^2
        I_mm4 = float(np.sum((arr_x - xbar) ** 2) * dA)
        min_I_mm4 = min(min_I_mm4, I_mm4)
        I_m4 = I_mm4 * 1e-12
        lever_m = abs(z - z_load) * 1e-3
        # Virtual work: delta = int (M(z)^2 / (E*I(z))) dz / F = F * int (lever^2 / (E*I)) dz
        inv_EI.append((lever_m ** 2) / (E_pa * max(I_m4, 1e-13)))

    F_test = 5.0  # N
    delta_m = F_test * float(np.sum(inv_EI) * dz)
    k_n_m = F_test / max(delta_m, 1e-9)
    # Approximate fundamental cantilever frequency with effective tip mass ~0.65 * blade mass
    m_eff = 0.65 * mass_kg
    f1_hz = (1.0 / (2.0 * math.pi)) * math.sqrt(k_n_m / max(m_eff, 1e-6))
    return {
        "load_n": F_test,
        "deflection_5n_mm": round(delta_m * 1000.0, 3),
        "bending_stiffness_n_per_mm": round(k_n_m / 1000.0, 3),
        "est_first_mode_hz": round(f1_hz, 1),
        "min_section_I_mm4": round(min_I_mm4, 2),
        "note": "Euler-Bernoulli integration over real STL cross-sections (isotropic PLA E=2.4 GPa); not FEA or print-anisotropy qualification.",
    }


def _ray_hits_mesh_numpy(tris: np.ndarray, orig: np.ndarray, ray_dir: np.ndarray, max_dist: float) -> bool:
    """Vectorized Moller-Trumbore ray-triangle intersection (pure NumPy, zero rtree dependency)."""
    v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(ray_dir, e2)
    a = np.einsum("ij,ij->i", e1, h)
    mask = np.abs(a) > 1e-9
    if not np.any(mask):
        return False
    f = 1.0 / a[mask]
    s = orig - v0[mask]
    u = f * np.einsum("ij,ij->i", s, h[mask])
    ok = (u >= 0.0) & (u <= 1.0)
    if not np.any(ok):
        return False
    q = np.cross(s[ok], e1[mask][ok])
    v = f[ok] * np.einsum("ij,j->i", q, ray_dir)
    ok2 = (v >= 0.0) & (u[ok] + v <= 1.0)
    if not np.any(ok2):
        return False
    t = f[ok][ok2] * np.einsum("ij,ij->i", e2[mask][ok][ok2], q[ok2])
    return bool(np.any((t > 1e-3) & (t < max_dist - 1.0)))


def check_camera_los(gripper_stl: Path, blade_r_mm: float) -> dict:
    """Verify wrist camera at (2.5, 58.0, -24.0) mm has unobstructed view of the ball across the blade."""
    mesh = trimesh.load(str(gripper_stl), force="mesh")
    tris = mesh.triangles
    cam = np.array([2.5, 58.0, -24.0])
    targets = {
        "center": np.array([33.0, 0.0, -215.0]),
        "near_edge": np.array([33.0, 0.0, -215.0 + blade_r_mm - 10.0]),
        "far_edge": np.array([33.0, 0.0, -215.0 - blade_r_mm + 10.0]),
        "left_edge": np.array([33.0, -blade_r_mm + 10.0, -215.0]),
        "right_edge": np.array([33.0, blade_r_mm - 10.0, -215.0]),
    }
    hits = {}
    for k, tgt in targets.items():
        vec = tgt - cam
        dist = float(np.linalg.norm(vec))
        ray_dir = vec / dist
        blocked = _ray_hits_mesh_numpy(tris, cam, ray_dir, dist)
        hits[k] = {"blocked": bool(blocked), "dist_mm": round(dist, 1)}
    return {"camera_pos_gripper_mm": cam.tolist(), "all_clear": all(not v["blocked"] for v in hits.values()), "rays": hits}


def load_jaw_meshes_gripper() -> tuple[trimesh.Trimesh, trimesh.Trimesh, trimesh.Trimesh]:
    from scipy.spatial.transform import Rotation as R

    def q2m(wxyz):
        w, x, y, z = wxyz
        return R.from_quat([x, y, z, w]).as_matrix()

    fixed = trimesh.load(ASSETS_STL / "wrist_roll_follower_so101_v1.stl", force="mesh")
    fixed.apply_scale(1000.0)
    Tf = np.eye(4)
    Tf[:3, :3] = q2m([0, 1, 0, 0])
    Tf[:3, 3] = [0.0, -0.218214, 0.949706]
    fixed.apply_transform(Tf)

    def jaw_at(deg: float) -> trimesh.Trimesh:
        jm = trimesh.load(ASSETS_STL / "moving_jaw_so101_v1.stl", force="mesh")
        jm.apply_scale(1000.0)
        Tb = np.eye(4)
        Tb[:3, :3] = q2m([0.707107, 0.707107, 0, 0])
        Tb[:3, 3] = [20.2, 18.8, -23.4]
        Tj = np.eye(4)
        Tj[:3, :3] = R.from_euler("z", math.radians(deg)).as_matrix()
        Tg = np.eye(4)
        Tg[:3, 3] = [0.0, 0.0, 18.9]
        jm.apply_transform(Tb @ Tj @ Tg)
        return jm

    return fixed, jaw_at(0.0), jaw_at(30.0)


def make_design_sheet(audit: dict, checks: dict, stiff: dict) -> None:
    """Render clean 3-panel engineering sheet (top view, side profile, specs summary)."""
    m_grip = trimesh.load(CAD_DIR / "SO101_R2_clamp_paddle_gripper_mm.stl", force="mesh")
    v = m_grip.vertices
    pr = audit["presets"]["R2-Align136-Solid"]
    pr_a1 = audit["presets"]["R2-Align120-A1mini"]
    ck = checks["R2-Align136-Solid"]

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.5, "figure.dpi": 180})
    fig = plt.figure(figsize=(13.2, 6.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1.0], height_ratios=[1.0, 0.85], wspace=0.22, hspace=0.34)

    # Panel 1: Top/Back ribbed view (Z vs Y, showing full Ø136 blade + ribs + 3 spines + tapered clamp core)
    ax1 = fig.add_subplot(gs[:, 0])
    # Draw triangle outlines lightly + boundary contour slices for crisp technical look
    faces = m_grip.faces
    # Plot projected edges of faces facing -X (ribbed back)
    fn = m_grip.face_normals
    back_tris = faces[fn[:, 0] < -0.2]
    ax1.tripcolor(v[:, 2], v[:, 1], back_tris, facecolors=v[back_tris, 0].mean(axis=1), cmap="viridis_r", alpha=0.88, shading="flat")
    # Highlight blade center & clamp zone
    ax1.axvline(-215.0, color="#ff4733", linestyle="--", linewidth=1.1, label="Blade Center (Z = -215.0 mm)")
    ax1.axvspan(-103.5, -65.5, color="#0d6efd", alpha=0.10, label="3-Step Jaw Clamp Zone (-65.5..-103.5 mm)")
    ax1.axvline(-107.2, color="#6f42c1", linestyle=":", linewidth=1.2, label="Axial Stop Ring (-105.8..-108.6 mm)")
    ax1.scatter([-215.0], [0.0], color="#ff4733", s=35, zorder=6)
    ax1.annotate("Ø136.0 mm\n100% Solid Ribbed Plate\n(t = 1.2 mm)", xy=(-215, 0), xytext=(-262, 52),
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#444", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#444"))
    ax1.annotate("Tapered Y-Guide\nRails (6-DOF Lock)", xy=(-85, 9.5), xytext=(-140, 44),
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#0d6efd", alpha=0.92),
                 arrowprops=dict(arrowstyle="->", color="#0d6efd"))
    ax1.set_aspect("equal")
    ax1.set_xlim(-295, -52)
    ax1.set_ylim(-82, 82)
    ax1.set_xlabel("Gripper Tool Axis Z (mm)   [Clamp Root → Blade Tip]")
    ax1.set_ylabel("Lateral Y (mm)")
    ax1.set_title("SO101-R2-Align136-Solid — Ribbed Back & 6-DOF Clamp View (Color = X depth)")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.94)

    # Panel 2: Side Profile (Z vs X, showing flat X_top=+13.0 PEI hitting face + tapered spines + 3-step pads)
    ax2 = fig.add_subplot(gs[0, 1])
    side_tris = faces[np.abs(fn[:, 1]) > 0.25]
    ax2.tripcolor(v[:, 2], v[:, 0], side_tris, facecolors=np.ones(len(side_tris)) * 0.35, cmap="Greys", vmin=0, vmax=1, alpha=0.75)
    ax2.axhline(13.0, color="#198754", linestyle="--", linewidth=1.3, label="Flat Hitting Face X_top = +13.0 mm (PEI Bed)")
    ax2.axhline(0.5, color="#fd7e14", linestyle=":", linewidth=1.1, label="Spine Root (12.5 mm height)")
    ax2.set_xlim(-290, -58)
    ax2.set_ylim(-16, 20)
    ax2.set_xlabel("Gripper Tool Axis Z (mm)")
    ax2.set_ylabel("Normal Axis X (mm)")
    ax2.set_title("Side Profile: Flat PEI Hitting Face, Tapered Spines & 3-Step Clamp")
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.6, framealpha=0.94)

    # Panel 3: Engineering Summary Box
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.axis("off")
    summary_lines = [
        "SO101-R2 Open-Source Clampable Paddle (No Gripper Removal)",
        f"• Primary (R2-Align136-Solid): Ø136 mm | 100% Solid PLA = {pr['solid_mass_g']:.2f} g (PLA+ {pr['solid_mass_upper_pla_plus_g']:.2f} g)",
        f"• Print Size: {pr['print_bbox_mm'][0]:.1f} × {pr['print_bbox_mm'][1]:.1f} × {pr['print_bbox_mm'][2]:.2f} mm (220²/256² flat, NO supports)",
        f"• Small-Bed Twin (A1mini): Ø120 mm | 100% Solid = {pr_a1['solid_mass_g']:.2f} g (180² @ 45°: 173.7 mm)",
        "• Optical & Grip Lock: z_c = -215 mm, X_top = +13 mm, grip_rot = -90°",
        "• B-Rep Interference: Fixed 0.000 | Moving (0–45°) 0.000 | Ball 0.000 mm³",
        f"• Stiffness: {stiff['deflection_5n_mm']:.2f} mm @ 5 N | Est. 1st Mode f1 ≈ {stiff['est_first_mode_hz']:.1f} Hz",
        "• Print Spec: Matte Black PLA | Textured PEI | 0.2 mm | 3 walls | 100% solid",
        f"• Mesh Audit: Watertight={ck['stl_watertight']} | {ck['sliced_layers']} layers (0 empty/open) | 3MF Δ=0",
        "Status: CAD & geometry checked only — physical print/fit/CoR/real-arm pending.",
    ]
    ax3.text(
        0.01, 0.98, "\n".join(summary_lines),
        va="top", ha="left", fontsize=7.3, family="sans-serif", linespacing=1.42,
        bbox=dict(boxstyle="round,pad=0.50", facecolor="#f8f9fa", edgecolor="#adb5bd"),
    )

    fig.suptitle("SO-101 R2 Lightweight Clampable Ping-Pong Paddle — Engineering Sheet", fontsize=12.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.90, bottom=0.09)
    fig.savefig(DELIV / "CAD_design_sheet.png", dpi=180)
    fig.savefig(DELIV / "CAD_design_sheet.svg")
    plt.close(fig)


def make_gripper_fit_plot(cam_los: dict) -> None:
    """Render side & top solid-silhouette assembly fit showing official SO-101 jaws, R2 paddle, ball & camera rays."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D

    m_pad = trimesh.load(CAD_DIR / "SO101_R2_clamp_paddle_gripper_mm.stl", force="mesh")
    m_fix, m_jaw0, m_jaw30 = load_jaw_meshes_gripper()

    def draw_proj(ax, mesh: trimesh.Trimesh, ax_x: int, ax_y: int, color: str, alpha: float, zord: int):
        v = mesh.vertices
        ax.tripcolor(
            v[:, ax_x],
            v[:, ax_y],
            mesh.faces,
            facecolors=np.zeros(len(mesh.faces)),
            cmap=matplotlib.colors.ListedColormap([color]),
            alpha=alpha,
            shading="flat",
            zorder=zord,
            rasterized=True,
        )

    plt.rcParams.update({"font.size": 9.0, "axes.titlesize": 10.5, "figure.dpi": 180})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.3))

    # Left: Side view (Z vs X)
    draw_proj(ax1, m_jaw30, 2, 0, "#0dcaf0", 0.25, 2)
    draw_proj(ax1, m_fix, 2, 0, "#6c757d", 0.65, 3)
    draw_proj(ax1, m_jaw0, 2, 0, "#0d6efd", 0.65, 4)
    draw_proj(ax1, m_pad, 2, 0, "#212529", 0.90, 5)

    th = np.linspace(0, 2 * math.pi, 120)
    ax1.plot(-215.0 + 20.0 * np.cos(th), 33.0 + 20.0 * np.sin(th), color="#ff7f11", linewidth=2.2, zorder=7)
    ax1.plot(-147.0 + 20.0 * np.cos(th), 33.0 + 20.0 * np.sin(th), color="#dc3545", linewidth=2.2, zorder=7)
    ax1.set_aspect("equal")
    ax1.set_xlim(-292, -32)
    ax1.set_ylim(-44, 66)
    ax1.set_xlabel("Gripper Tool Axis Z (mm)")
    ax1.set_ylabel("Normal Axis X (mm)")
    ax1.set_title("Side Fit: 3-Step Jaw Lock & Near-Edge Ball Clearance")
    ax1.grid(alpha=0.25)
    h1 = [
        Patch(fc="#6c757d", alpha=0.75, label="Official Fixed Jaw (SO-101)"),
        Patch(fc="#0d6efd", alpha=0.75, label="Official Moving Jaw (q = 0°, Clamped)"),
        Patch(fc="#0dcaf0", alpha=0.35, label="Moving Jaw Open (q = 30°, Insertion)"),
        Patch(fc="#212529", alpha=0.90, label="R2-Align136-Solid Paddle (46.9 g)"),
        Line2D([0], [0], color="#ff7f11", lw=2.2, label="Ø40 mm Ball @ Center (Z = -215 mm)"),
        Line2D([0], [0], color="#dc3545", lw=2.2, label="Ø40 mm Ball @ Near Edge (0.000 mm³ hit)"),
    ]
    ax1.legend(handles=h1, loc="lower left", fontsize=7.4, framealpha=0.95)

    # Right: Top/Camera view (Z vs Y)
    draw_proj(ax2, m_fix, 2, 1, "#6c757d", 0.55, 2)
    draw_proj(ax2, m_jaw0, 2, 1, "#0d6efd", 0.55, 3)
    draw_proj(ax2, m_pad, 2, 1, "#212529", 0.85, 4)

    cam = cam_los["camera_pos_gripper_mm"]
    ax2.scatter([cam[2]], [cam[1]], color="#198754", s=70, marker="^", zorder=8)
    for target_yz in [(-215.0, 0.0), (-157.0, 0.0), (-273.0, 0.0)]:
        ax2.plot([cam[2], target_yz[0]], [cam[1], target_yz[1]], color="#198754", linestyle="--", linewidth=1.3, alpha=0.85, zorder=7)
    ax2.set_aspect("equal")
    ax2.set_xlim(-292, -12)
    ax2.set_ylim(-82, 82)
    ax2.set_xlabel("Gripper Tool Axis Z (mm)")
    ax2.set_ylabel("Lateral Y (mm)")
    ax2.set_title("Top Fit: Tapered Y-Rails & Unobstructed Camera Sightlines")
    ax2.grid(alpha=0.25)
    h2 = [
        Patch(fc="#6c757d", alpha=0.65, label="Fixed Jaw"),
        Patch(fc="#0d6efd", alpha=0.65, label="Moving Jaw (q = 0°)"),
        Patch(fc="#212529", alpha=0.85, label="R2 Paddle + Tapered Y-Guide Rails"),
        Line2D([0], [0], marker="^", color="#198754", ls="--", ms=7, label="Wrist Camera (Y=+58, Z=-24 mm) LOS"),
    ]
    ax2.legend(handles=h2, loc="lower right", fontsize=7.5, framealpha=0.95)

    fig.suptitle("SO-101 R2 Gripper Mechanical Lock & Wrist-Camera Optical Clearance", fontsize=12.0, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(DELIV / "CAD_gripper_fit.png", dpi=180)
    plt.close(fig)


def main() -> None:
    audit = json.loads((DELIV / "cad_audit.json").read_text(encoding="utf-8"))
    E_pa = audit["parameters"]["material"]["youngs_modulus_pa"]

    checks = {}
    for pname, stem in [
        ("R2-Align136-Solid", "SO101_R2_clamp_paddle"),
        ("R2-Align120-A1mini", "SO101_R2_A1mini_paddle"),
    ]:
        pr = audit["presets"][pname]
        ck = check_mesh_and_slices(
            DELIV / f"{stem}_print_mm.stl",
            DELIV / f"{stem}_print_mm.3mf",
            pr["volume_mm3"],
        )
        checks[pname] = ck
        # Hard assertions!
        assert pr["valid"] and pr["solids"] == 1
        assert pr["solid_mass_g"] < 50.0, f"{pname} exceeds 50g: {pr['solid_mass_g']}"
        assert pr["interference_fixed_jaw_mm3"] == 0.0
        assert all(v == 0.0 for v in pr["interference_moving_jaw_mm3"].values())
        assert pr["interference_ball_near_edge_jaw_mm3"] == 0.0
        assert pr["interference_ball_near_edge_fixed_mm3"] == 0.0
        assert ck["stl_watertight"] and ck["winding_consistent"] and ck["mesh_components"] == 1
        assert ck["empty_layers"] == 0 and ck["open_contours"] == 0
        assert ck["3mf_unit"] == "millimeter" and ck["3mf_extent_max_delta_mm"] < 1e-4
        print(
            f"PASS {pname}: mass={pr['solid_mass_g']:.2f}g | layers={ck['sliced_layers']} (0 empty/open) | "
            f"bed0_area={ck['bed_contact_layer0_area_mm2']} mm2 | min_sq_bed={ck['min_square_bed_mm']}mm@{ck['min_square_bed_angle_deg']}deg (180={ck['fits_180x180']}, 220={ck['fits_220x220_straight']})",
            flush=True,
        )

    c_pr = audit["clamp_test_coupon"]
    checks["clamp_test_coupon"] = check_mesh_and_slices(
        DELIV / "SO101_R2_clamp_test_coupon_mm.stl",
        DELIV / "SO101_R2_clamp_test_coupon_mm.3mf",
        c_pr["volume_mm3"],
    )
    assert checks["clamp_test_coupon"]["stl_watertight"] and checks["clamp_test_coupon"]["empty_layers"] == 0

    stiff_136 = estimate_cantilever_stiffness(CAD_DIR / "SO101_R2_clamp_paddle_gripper_mm.stl", E_pa, audit["presets"]["R2-Align136-Solid"]["solid_mass_kg"])
    stiff_120 = estimate_cantilever_stiffness(CAD_DIR / "SO101_R2_A1mini_paddle_gripper_mm.stl", E_pa, audit["presets"]["R2-Align120-A1mini"]["solid_mass_kg"])
    cam_los = check_camera_los(CAD_DIR / "SO101_R2_clamp_paddle_gripper_mm.stl", 68.0)
    assert cam_los["all_clear"], f"Camera LOS blocked: {cam_los}"

    checks["stiffness_R2_Align136"] = stiff_136
    checks["stiffness_R2_Align120"] = stiff_120
    checks["camera_los_R2_Align136"] = cam_los

    (DELIV / "print_geometry_checks.json").write_text(json.dumps(checks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Stiffness 136: {stiff_136}")
    print(f"Stiffness 120: {stiff_120}")
    print(f"Camera LOS clear: {cam_los['all_clear']}")

    make_design_sheet(audit, checks, stiff_136)
    make_gripper_fit_plot(cam_los)
    print("Generated CAD_design_sheet.{png,svg} and CAD_gripper_fit.png")


if __name__ == "__main__":
    main()
