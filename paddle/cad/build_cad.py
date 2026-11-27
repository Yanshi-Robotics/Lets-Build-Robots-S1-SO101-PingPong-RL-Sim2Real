"""Parametric CadQuery 2.6.1 builder for SO-101 R2 clampable lightweight ping-pong paddle (<=50 g, 100% solid PLA).

Coordinate convention (gripper local frame, millimetres):
- +X: paddle hitting-face upward normal (+Z_world when grip_rot_deg = -90 deg).
      Top hitting plane is pinned at X_top = +13.0 mm (matches upstream blade top).
- +Y: lateral across blade width (wrist camera sits at Y = +58 mm).
      Gripper finger symmetry line is at Y_c = -0.22 mm.
- -Z: outward along tool axis; blade center is pinned at Z_c = -215.0 mm.

Print orientation (bed coordinates, millimetres):
- Rotate 180 deg about Y so the flat hitting face X = +13.0 mm rests directly on Z_bed = 0.0 mm
  (textured PEI bed) and all reinforcing ribs, tapered spines, and tapered Y-guide rails grow upward
  with zero supports required.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import cadquery as cq
from OCP.BRepGProp import BRepGProp
from OCP.GProp import GProp_GProps

ROOT = Path(__file__).resolve().parents[1]
VENDOR_DIR = ROOT / "vendor" / "SO-ARM100"
DELIV_DIR = ROOT / "deliverables"


def load_reference_jaws(angles_deg: list[float] | None = None) -> tuple[cq.Shape, dict[float, cq.Shape]]:
    """Load official SO-101 fixed jaw and moving jaw transformed to gripper local frame (mm)."""
    fixed_raw = cq.importers.importStep(str(VENDOR_DIR / "Wrist_Roll_Follower_SO101.step")).solids().val()
    fixed_g = fixed_raw.rotate((0, 0, 0), (1, 0, 0), 180.0).translate((0.0, -0.218214, 0.949706))

    jaw_raw = cq.importers.importStep(str(VENDOR_DIR / "Moving_Jaw_SO101.step")).solids().val()
    jaws: dict[float, cq.Shape] = {}
    for deg in (angles_deg if angles_deg is not None else [0.0, 5.0, 15.0, 30.0, 45.0]):
        # XML L151: body pos=(20.2, 18.8, -23.4), quat Rx(+90), joint Rz(q), geom pos=(0, 0, 18.9)
        j = (
            jaw_raw.translate((0.0, 0.0, 18.9))
            .rotate((0, 0, 0), (0, 0, 1), deg)
            .rotate((0, 0, 0), (1, 0, 0), 90.0)
            .translate((20.2, 18.8, -23.4))
        )
        jaws[float(deg)] = j
    return fixed_g, jaws


def _tapered_prism_xz(y_center: float, width_y: float, pts_xz: list[tuple[float, float]]) -> cq.Shape:
    """Create a solid prism extruded along Y centered at y_center from an (x, z) polygon."""
    # Workplane XZ has local X -> global X, local Y -> global Z, normal -> -Y
    wp = cq.Workplane("XZ").workplane(offset=-(y_center - width_y / 2.0))
    return wp.polyline(pts_xz).close().extrude(-width_y).val()


def _box_bounds(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> cq.Shape:
    dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
    assert dx > 0 and dy > 0 and dz > 0, f"Invalid box bounds: {(x0, x1, y0, y1, z0, z1)}"
    return (
        cq.Workplane("XY")
        .box(dx, dy, dz, centered=False)
        .translate((x0, y0, z0))
        .val()
    )


def _trapezoid_extrude_x(x0: float, x1: float, pts_yz: list[tuple[float, float]]) -> cq.Shape:
    """Extrude a (y, z) polygon from x0 to x1 along +X."""
    plane = cq.Plane(origin=(x0, 0.0, 0.0), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    return cq.Workplane(plane).polyline(pts_yz).close().extrude(x1 - x0).val()


def build_clamp_core(cfg: dict, preset: dict) -> cq.Shape:
    """Build the 6-DOF form-locked 3-step clamp core + tapered Y-guide rails + axial stop ring."""
    ga = cfg["gripper_alignment"]
    yc = ga["jaw_center_y_mm"]
    x_top = ga["blade_top_x_mm"]
    cx = ga["clamp_clearance_x_mm"]
    cy = ga["guide_rail_clearance_y_mm"]
    rw = ga["guide_rail_wall_mm"]
    wx = preset["clamp_wall_x_mm"]
    steps = ga["steps"]

    parts: list[cq.Shape] = []

    # 1. Three stepped clamping pads with clean interior X-recess pockets for lightness (open upward in print, no traps)
    for st in steps:
        z_hi = st["z_start"]  # closer to 0 (e.g., -65.5)
        z_lo = st["z_end"]    # more negative (e.g., -83.4)
        x_lo = st["fixed_x"] + cx
        x_hi = st["moving_x"] - cx
        # Pad spans inner cavity between tapered Y-guide rails so it joins them solidly
        y_in_hi = st["jaw_half_y_start"] + cy
        y_in_lo = st["jaw_half_y_end"] + cy
        y_span_hi = y_in_hi + 0.6  # overlap into side rails
        y_span_lo = y_in_lo + 0.6

        # Tapered trapezoidal pad matching jaw Y envelope
        pts_yz = [
            (yc - y_span_hi, z_hi),
            (yc + y_span_hi, z_hi),
            (yc + y_span_lo, z_lo),
            (yc - y_span_lo, z_lo),
        ]
        pad = _trapezoid_extrude_x(x_lo, x_hi, pts_yz)

        # Weight-relief through-pocket along Y inside the pad (leaves solid top/bottom clamping faces & Z bulkheads!)
        # Wait: for zero-overhang FDM printing (Z_bed = X_top - X), an open-top pocket from x_lo (top in print!)
        # down to x_hi - wx creates a U-channel with solid bottom floor at x_hi (moving-jaw side) and perimeter walls,
        # OR even better: cut central rectangular relief pocket from fixed-jaw side leaving 2.2mm contact rails around perimeter!
        z_len = z_hi - z_lo
        if z_len >= 8.0 and (x_hi - x_lo) >= 12.0:
            pkt_z_hi = z_hi - 2.0
            pkt_z_lo = z_lo + 2.0
            pkt_y_half = min(y_in_lo, y_in_hi) - 2.2
            if pkt_y_half > 2.2 and (pkt_z_hi - pkt_z_lo) > 3.5:
                # Pocket open to fixed-jaw (-X) face (which faces UP during printing!) leaving thick moving-jaw floor
                pkt = _box_bounds(
                    x_lo - 0.5,
                    x_hi - wx - 0.8,
                    yc - pkt_y_half,
                    yc + pkt_y_half,
                    pkt_z_lo,
                    pkt_z_hi,
                )
                pad = pad.cut(pkt)
        parts.append(pad)

    # 2. Tapered Y-guide side rails hugging fixed + moving jaw fingers from z_start of step1 to stop ring!
    # Built as piecewise-linear tapered walls on both -Y and +Y sides, resting FLAT on X = X_top (Z_bed = 0)!
    # Height in X tapers cleanly by step so fixed-jaw side never protrudes past clamping pads and clears moving jaw 0..45 deg.
    z_stop_hi = ga["stop_ring_z_start"]  # -105.8
    z_stop_lo = ga["stop_ring_z_end"]    # -108.6

    # Define rail stations (z, y_inner_half, x_min) going from root (-65.5) to stop ring (-105.8)
    # Note: keep y_inner_half safely outside jaw Y-bounds across 0..45 deg opening!
    stations = [
        (-65.5, 9.45, -11.45),
        (-83.4, 8.20, -11.45),
        (-84.6, 7.80, -9.75),
        (-93.4, 6.95, -9.75),
        (-94.6, 6.65, -7.75),
        (-103.5, 5.20, -7.75),
        (z_stop_hi, 5.00, -7.75),
    ]
    for side in (-1.0, 1.0):
        for i in range(len(stations) - 1):
            z0, yi0, xm0 = stations[i]
            z1, yi1, xm1 = stations[i + 1]
            # Use max(xm0, xm1) so each segment stays strictly inside jaw clearance envelope
            x_min_seg = max(xm0, xm1)
            # Inner & outer Y for this side rail
            if side > 0:
                pts_yz = [
                    (yc + yi0, z0),
                    (yc + yi0 + rw, z0),
                    (yc + yi1 + rw, z1),
                    (yc + yi1, z1),
                ]
            else:
                pts_yz = [
                    (yc - yi0 - rw, z0),
                    (yc - yi0, z0),
                    (yc - yi1, z1),
                    (yc - yi1 - rw, z1),
                ]
            # Rail extends from x_min_seg to x_top (rests flat on print bed Z_bed = 0!)
            parts.append(_trapezoid_extrude_x(x_min_seg, x_top, pts_yz))

    # 3. Axial jaw-tip stop shoulder at Z = -105.8 .. -108.6 mm (strictly beyond Z = -104.43 mm jaw tip!)
    # Connects both side rails solidly across Y and transitions cleanly into the 3 tapered neck spines.
    y_stop_half = 5.00 + rw + 3.5  # flares slightly outward to anchor flanking spines
    stop_ring = _box_bounds(-7.75, x_top, yc - y_stop_half, yc + y_stop_half, z_stop_lo, z_stop_hi)
    # Lightening recess on top (-X side) of stop ring (4.4 mm floor = exact 22 x 0.2 mm layers)
    stop_pkt = _box_bounds(-8.0, x_top - 4.4, yc - 3.6, yc + 3.6, z_stop_lo + 0.6, z_stop_hi - 0.6)
    stop_ring = stop_ring.cut(stop_pkt)
    parts.append(stop_ring)

    # Also bridge the tiny 1.2 mm transitions between steps so the core is one watertight solid
    for i in range(len(steps) - 1):
        za = steps[i]["z_end"]
        zb = steps[i + 1]["z_start"]
        x_lo = max(steps[i]["fixed_x"], steps[i + 1]["fixed_x"]) + cx
        x_hi = min(steps[i]["moving_x"], steps[i + 1]["moving_x"]) - cx
        yh = min(steps[i]["jaw_half_y_end"], steps[i + 1]["jaw_half_y_start"]) + cy + 0.6
        # Left & right thin bridge walls (keeping center open for weight)
        for side in (-1.0, 1.0):
            if side > 0:
                parts.append(_box_bounds(x_lo, x_hi, yc + yh - 2.4, yc + yh, zb - 0.3, za + 0.3))
            else:
                parts.append(_box_bounds(x_lo, x_hi, yc - yh, yc - yh + 2.4, zb - 0.3, za + 0.3))
        # Plus thin floor on moving-jaw side
        parts.append(_box_bounds(x_hi - wx - 0.8, x_hi, yc - yh, yc + yh, zb - 0.3, za + 0.3))

    # Connect step3 tip to stop ring via side rails (already connected!) plus floor bridge at Z=-103.5..-105.8
    # Note: Moving jaw tip ends at Z=-104.43 (X >= +7.90), fixed jaw ends at Z=-104.43 (X <= -7.90),
    # so X in [-7.75, +7.75] at Z=-103.5..-105.8 is 100% clear of BOTH jaws!
    parts.append(_box_bounds(-7.75, 7.75, yc - 5.2, yc + 5.2, z_stop_hi - 0.3, -103.2))
    # Relief pocket in that transition block (open to -X)
    parts[-1] = parts[-1].cut(_box_bounds(-8.0, 5.2, yc - 3.0, yc + 3.0, z_stop_hi + 0.2, -103.8))

    solid = parts[0]
    for p in parts[1:]:
        solid = solid.fuse(p)
    return solid.clean()


def build_paddle_solid(cfg: dict, preset_name: str) -> cq.Shape:
    """Build complete single-piece solid paddle in gripper local frame (mm)."""
    ga = cfg["gripper_alignment"]
    pr = cfg["presets"][preset_name]

    yc = ga["jaw_center_y_mm"]
    zc = ga["blade_center_z_mm"]
    x_top = ga["blade_top_x_mm"]
    R = pr["blade_diameter_mm"] / 2.0
    t_plate = pr["blade_plate_thickness_mm"]
    x_plate_back = x_top - t_plate

    parts: list[cq.Shape] = []

    # 1. Clamp core (6-DOF form-locked handle)
    parts.append(build_clamp_core(cfg, pr))

    # 2. Flat circular blade plate (top face strictly at X = X_top = +13.0 mm!)
    blade_plane = cq.Plane(origin=(x_plate_back, 0.0, zc), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    disk = cq.Workplane(blade_plane).circle(R).extrude(t_plate).val()
    parts.append(disk)

    # 3. Outer rim rib (height above back of plate)
    rim_w = pr["outer_rim_width_mm"]
    rim_h = pr["outer_rim_height_mm"]
    rim_plane = cq.Plane(origin=(x_plate_back - rim_h, 0.0, zc), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    outer_rim = (
        cq.Workplane(rim_plane)
        .circle(R)
        .circle(R - rim_w)
        .extrude(rim_h + 0.2)
        .val()
    )
    parts.append(outer_rim)

    # 4. Inner stiffening ring rib at 0.55 * R
    r_in = pr["inner_ring_ratio"] * R
    ir_w = pr["inner_ring_width_mm"]
    ir_h = pr["inner_ring_height_mm"]
    ir_plane = cq.Plane(origin=(x_plate_back - ir_h, 0.0, zc), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    inner_ring = (
        cq.Workplane(ir_plane)
        .circle(r_in)
        .circle(r_in - ir_w)
        .extrude(ir_h + 0.2)
        .val()
    )
    parts.append(inner_ring)

    # 5. Radial ribs (6 spokes at 30, 90, 150, 210, 270, 330 deg, connecting center hub to outer rim)
    rr_w = pr["radial_rib_width_mm"]
    rr_h = pr["radial_rib_height_mm"]
    rr_plane = cq.Plane(origin=(x_plate_back - rr_h, 0.0, zc), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    for k in range(pr["radial_rib_count"] // 2):
        ang = 30.0 + k * (180.0 / (pr["radial_rib_count"] // 2))
        spoke = (
            cq.Workplane(rr_plane)
            .transformed(rotate=(0.0, 0.0, ang))
            .rect(2.0 * (R - 0.5), rr_w)
            .extrude(rr_h + 0.2)
            .val()
        )
        parts.append(spoke)

    # Center hub disc uniting spines and radial ribs
    hub_h = pr["spine_tip_height_mm"] - t_plate
    hub_plane = cq.Plane(origin=(x_plate_back - hub_h, 0.0, zc), xDir=(0.0, 1.0, 0.0), normal=(1.0, 0.0, 0.0))
    parts.append(cq.Workplane(hub_plane).circle(7.0).extrude(hub_h + 0.2).val())

    # 6. Neck base web & 3 tapered longitudinal spines from stop ring (Z = -107.0) to blade center (Z = -215.0)
    z_neck_start = ga["stop_ring_z_start"] - 0.8  # -106.6 (overlaps inside stop ring)
    z_blade_near = zc + R - 4.0  # overlaps into blade rim
    y_neck_root = 5.0 + ga["guide_rail_wall_mm"] + 3.0  # ~9.6 mm half-width at stop ring
    y_side_blade = pr["side_spine_y_blade_mm"]
    t_neck = pr["neck_plate_thickness_mm"]

    # Lightened neck base web (thin flat web resting on print bed X = X_top, with 2 clean triangular cutouts)
    neck_pts_yz = [
        (yc - y_neck_root, z_neck_start),
        (yc + y_neck_root, z_neck_start),
        (y_side_blade + 4.0, z_blade_near),
        (-(y_side_blade + 4.0), z_blade_near),
    ]
    neck_web = _trapezoid_extrude_x(x_top - t_neck, x_top, neck_pts_yz)
    # Cut 2 sleek weight-relief windows between central spine and flanking spines in the neck span
    z_win_hi = z_neck_start - 7.0
    z_win_lo = z_blade_near + 5.0
    if (z_win_hi - z_win_lo) > 12.0:
        for side in (-1.0, 1.0):
            w_pts = [
                (yc + side * 2.6, z_win_hi),
                (yc + side * (y_neck_root - 2.6), z_win_hi),
                (side * (y_side_blade - 3.0), z_win_lo),
                (yc + side * 2.6, z_win_lo),
            ]
            # ensure consistent winding
            if side < 0:
                w_pts = list(reversed(w_pts))
            cutout = _trapezoid_extrude_x(x_top - t_neck - 1.0, x_top + 1.0, w_pts)
            neck_web = neck_web.cut(cutout)
    parts.append(neck_web)

    # 3 tapered high-stiffness spines (central + 2 splayed flanking spines)
    h_root = pr["spine_root_height_mm"]  # total height from X_top (12.5 mm -> X = +0.5 mm)
    h_tip = pr["spine_tip_height_mm"]    # total height at blade center (3.8 mm -> X = +9.2 mm)
    sw = pr["spine_width_mm"]

    # Central spine: straight along Y = 0 (joining stop ring at yc -> blade center at 0)
    z_sp0 = z_neck_start
    z_sp1 = zc  # runs all the way to blade center!
    c_pts_xz = [
        (x_top, z_sp0),
        (x_top - h_root, z_sp0),
        (x_top - h_tip, z_sp1),
        (x_top, z_sp1),
    ]
    parts.append(_tapered_prism_xz(0.0, sw, c_pts_xz))

    # Flanking spines: loft cleanly from (y = yc ± (y_neck_root - 1.2), z = z_neck_start, h = h_root)
    # to (y = ±y_side_blade, z = zc + 12.0, h = h_tip) so they fan onto the inner stiffening ring!
    z_f1 = zc + 10.0
    for side in (-1.0, 1.0):
        y0 = yc + side * (y_neck_root - 1.0)
        y1 = side * y_side_blade
        # Build lofted rectangular spine between start YZ-normal plane and end plane
        w0 = cq.Workplane(cq.Plane(origin=(0.0, 0.0, z_sp0), xDir=(1.0, 0.0, 0.0), normal=(0.0, 0.0, -1.0)))
        # Create two cross-section wires in XY planes at z_sp0 and z_f1 and loft!
        wire0 = (
            cq.Workplane("XY", origin=(0.0, 0.0, z_sp0))
            .center(x_top - h_root / 2.0, y0)
            .rect(h_root, sw)
            .val()
        )
        wire1 = (
            cq.Workplane("XY", origin=(0.0, 0.0, z_f1))
            .center(x_top - h_tip / 2.0, y1)
            .rect(h_tip, sw)
            .val()
        )
        spine_loft = cq.Solid.makeLoft([wire0, wire1], ruled=True)
        parts.append(spine_loft)

    # Fuse everything into a single clean B-Rep solid
    solid = parts[0]
    for p in parts[1:]:
        solid = solid.fuse(p)
    return solid.clean()


def build_clamp_test_coupon(cfg: dict, preset_name: str) -> cq.Shape:
    """Build a ~5 g short test coupon (clamp core + stop ring only) for fast 15-min jaw tolerance verification."""
    pr = cfg["presets"][preset_name]
    return build_clamp_core(cfg, pr)


def to_print_orientation(shape: cq.Shape, x_top: float) -> cq.Shape:
    """Place flat hitting face X = x_top onto print bed Z_bed = 0.0 mm, shifted into +X/+Y/+Z octant."""
    # Rotate +90 deg about Y: (x, y, z) -> (z, y, -x), then hitting face X=+13 -> Z=-13;
    # Wait: rotate -90 deg about Y maps +X -> +Z; +90 deg about Y maps +X -> -Z (facing DOWN onto bed!).
    pr = shape.rotate((0, 0, 0), (0, 1, 0), 90.0)
    bb = pr.BoundingBox()
    return pr.translate((-bb.xmin, -bb.ymin, -bb.zmin))


def solid_properties(solid: cq.Shape, density_kg_m3: float) -> dict:
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid.wrapped, props)
    vol_mm3 = float(solid.Volume())
    cm = props.CentreOfMass()
    iner = props.MatrixOfInertia()
    bb = solid.BoundingBox()
    rho_kg_mm3 = density_kg_m3 * 1e-9
    return {
        "valid": bool(solid.isValid()),
        "solids": len(solid.Solids()),
        "volume_mm3": round(vol_mm3, 3),
        "solid_mass_g": round(vol_mm3 * rho_kg_mm3 * 1000.0, 3),
        "solid_mass_kg": round(vol_mm3 * rho_kg_mm3, 6),
        "com_gripper_mm": [round(cm.X(), 4), round(cm.Y(), 4), round(cm.Z(), 4)],
        "inertia_com_kg_m2": [
            [float(iner.Value(i, j) * rho_kg_mm3 * 1e-6) for j in range(1, 4)]
            for i in range(1, 4)
        ],
        "bbox_gripper_mm": {
            "x": [round(bb.xmin, 3), round(bb.xmax, 3)],
            "y": [round(bb.ymin, 3), round(bb.ymax, 3)],
            "z": [round(bb.zmin, 3), round(bb.zmax, 3)],
            "extents": [round(bb.xlen, 3), round(bb.ylen, 3), round(bb.zlen, 3)],
        },
    }


def export_3mf_from_stl(stl_path: Path, out_3mf: Path) -> float:
    """Export generic millimeter 3MF from verified STL and return max bbox extent discrepancy (mm)."""
    import trimesh

    mesh = trimesh.load(str(stl_path), force="mesh")
    mesh.metadata["units"] = "millimeters"
    mesh.export(str(out_3mf), file_type="3mf")
    # Ensure XML unit="millimeter" explicitly inside 3D/3dmodel.model
    import zipfile
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(out_3mf, "r") as zin:
        items = {name: zin.read(name) for name in zin.namelist()}
    model_key = [k for k in items if k.lower().endswith("3dmodel.model")][0]
    xml_txt = items[model_key].decode("utf-8")
    if 'unit="millimeter"' not in xml_txt:
        xml_txt = xml_txt.replace("<model ", '<model unit="millimeter" ', 1)
        items[model_key] = xml_txt.encode("utf-8")
        with zipfile.ZipFile(out_3mf, "w", compression=zipfile.ZIP_DEFLATED) as zout:
            for k, v in items.items():
                zout.writestr(k, v)
    reloaded = trimesh.load(str(out_3mf), force="mesh")
    return float(max(abs(a - b) for a, b in zip(mesh.extents, reloaded.extents)))


def main() -> None:
    cfg = json.loads((ROOT / "cad" / "parameters.json").read_text(encoding="utf-8"))
    DELIV_DIR.mkdir(parents=True, exist_ok=True)
    x_top = cfg["gripper_alignment"]["blade_top_x_mm"]
    rho = cfg["material"]["density_kg_m3"]
    rho_hi = cfg["material"]["density_upper_kg_m3"]

    fixed_g, jaws_g = load_reference_jaws([0.0, 5.0, 15.0, 30.0, 45.0])
    results: dict = {"revision": cfg["revision"], "unit": "mm", "presets": {}}

    for preset_name, file_stem in [
        ("R2-Align136-Solid", "SO101_R2_clamp_paddle"),
        ("R2-Align120-A1mini", "SO101_R2_A1mini_paddle"),
    ]:
        print(f"Building {preset_name} ...", flush=True)
        solid = build_paddle_solid(cfg, preset_name)
        assert solid.isValid() and len(solid.Solids()) == 1, f"{preset_name}: invalid or multi-solid ({len(solid.Solids())})"

        props = solid_properties(solid, rho)
        props["solid_mass_upper_pla_plus_g"] = round(props["volume_mm3"] * rho_hi * 1e-6, 3)

        # Interference checks against fixed jaw, moving jaw 0..45 deg, and 40mm ball at near blade edge!
        fixed_ov = float(solid.intersect(fixed_g).Volume())
        jaw_ovs = {f"{deg:.0f}deg": round(float(solid.intersect(j).Volume()), 6) for deg, j in jaws_g.items()}

        # Check 40mm ping-pong ball rolling to the nearest edge of the blade (Z = zc + R) against moving jaw q=0!
        R = cfg["presets"][preset_name]["blade_diameter_mm"] / 2.0
        zc = cfg["gripper_alignment"]["blade_center_z_mm"]
        ball_r = 20.0
        ball_near = cq.Solid.makeSphere(ball_r, cq.Vector(x_top + ball_r, 0.0, zc + R))
        ball_jaw_ov = float(ball_near.intersect(jaws_g[0.0]).Volume())
        ball_fixed_ov = float(ball_near.intersect(fixed_g).Volume())

        # Print orientation & exports
        pr_solid = to_print_orientation(solid, x_top)
        pr_bb = pr_solid.BoundingBox()
        step_path = DELIV_DIR / f"{file_stem}.step"
        stl_path = DELIV_DIR / f"{file_stem}_print_mm.stl"
        mf_path = DELIV_DIR / f"{file_stem}_print_mm.3mf"
        asm_stl = ROOT / "cad" / f"{file_stem}_gripper_mm.stl"

        cq.exporters.export(solid, str(step_path))
        cq.exporters.export(solid, str(asm_stl), tolerance=0.025, angularTolerance=0.05)
        cq.exporters.export(pr_solid, str(stl_path), tolerance=0.025, angularTolerance=0.05)
        mf_delta = export_3mf_from_stl(stl_path, mf_path)

        # Diagonal fit on target bed
        L_bed, W_bed, H_bed = pr_bb.xlen, pr_bb.ylen, pr_bb.zlen
        diag_angle = math.radians(43.0)
        rot_x = L_bed * math.cos(diag_angle) + W_bed * math.sin(diag_angle)
        rot_y = L_bed * math.sin(diag_angle) + W_bed * math.cos(diag_angle)

        # Export assembly STEP (paddle + reference fixed jaw + moving jaw at q=0) for primary preset
        if preset_name == cfg["default_preset"]:
            asm = cq.Compound.makeCompound([solid, fixed_g, jaws_g[0.0]])
            cq.exporters.export(asm, str(DELIV_DIR / "SO101_R2_gripper_assembly.step"))

        props["print_bbox_mm"] = [round(L_bed, 2), round(W_bed, 2), round(H_bed, 2)]
        props["diagonal_43deg_bbox_mm"] = [round(rot_x, 2), round(rot_y, 2)]
        props["interference_fixed_jaw_mm3"] = round(fixed_ov, 6)
        props["interference_moving_jaw_mm3"] = jaw_ovs
        props["interference_ball_near_edge_jaw_mm3"] = round(ball_jaw_ov, 6)
        props["interference_ball_near_edge_fixed_mm3"] = round(ball_fixed_ov, 6)
        props["3mf_extent_max_delta_mm"] = round(mf_delta, 6)
        results["presets"][preset_name] = props
        print(
            f"  -> {preset_name}: mass={props['solid_mass_g']:.2f} g (PLA+ {props['solid_mass_upper_pla_plus_g']:.2f} g) | "
            f"print={props['print_bbox_mm']} | fixed_ov={fixed_ov:.6f} | jaw_ov={jaw_ovs} | ball_ov={ball_jaw_ov:.6f}",
            flush=True,
        )

    # Also build & export fast ~5g clamp tolerance test coupon
    print("Building clamp_test_coupon ...", flush=True)
    coupon = build_clamp_test_coupon(cfg, cfg["default_preset"])
    assert coupon.isValid() and len(coupon.Solids()) == 1
    c_props = solid_properties(coupon, rho)
    c_pr = to_print_orientation(coupon, x_top)
    c_stl = DELIV_DIR / "SO101_R2_clamp_test_coupon_mm.stl"
    c_3mf = DELIV_DIR / "SO101_R2_clamp_test_coupon_mm.3mf"
    cq.exporters.export(coupon, str(DELIV_DIR / "SO101_R2_clamp_test_coupon.step"))
    cq.exporters.export(c_pr, str(c_stl), tolerance=0.025, angularTolerance=0.05)
    c_props["3mf_extent_max_delta_mm"] = round(export_3mf_from_stl(c_stl, c_3mf), 6)
    c_props["print_bbox_mm"] = [round(c_pr.BoundingBox().xlen, 2), round(c_pr.BoundingBox().ylen, 2), round(c_pr.BoundingBox().zlen, 2)]
    results["clamp_test_coupon"] = c_props
    print(f"  -> coupon: mass={c_props['solid_mass_g']:.2f} g | print={c_props['print_bbox_mm']}", flush=True)

    results["parameters"] = cfg
    results["scope"] = cfg["scope"]
    (DELIV_DIR / "cad_audit.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved {DELIV_DIR / 'cad_audit.json'}")


if __name__ == "__main__":
    main()
