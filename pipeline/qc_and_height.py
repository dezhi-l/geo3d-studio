"""AI-ready Quality Control (QC), Auto-Refinement, Ground-Attachment & Height/Floor Estimation.

Operates on extracted building polygons (e.g. from v8.1 Slim-KIPPI) together with the 0.20m
8D LiDAR+SPT pillar grid (and optional DEM + DOM) to:
  1. Triage every polygon into PASS / AUTO_FIXED / MANUAL_REVIEW / REJECTED with explicit `qc_flags`;
  2. Detect geometric/angle anomalies, 3D point-cloud inconsistencies (water/forest/low-HAG FPs,
     merged multi-height blocks, under-segmented overhangs);
  3. Deterministically auto-fix short non-orthogonal corner jags when supported by 3D evidence;
  4. Detect 8-sector `ground_attached` status (slope-attached / podium / ground-occluded buildings):
     - Independent buildings (`ground_attached == 0`): compute exact `height_m`, `ridge_height_m`,
       `z_ground`, `z_eave`, `z_ridge`, and `floors` directly from LiDAR HAG;
     - Ground-attached buildings (`ground_attached == 1`): flag for image/VLM floor estimation
       (`attr_source = "IMAGE_FLOOR_NEEDED"`) while retaining open-side reference height and
       exporting 3-panel `[DOM | DOM+Poly | HAG]` review packets for VLM or human verification.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

from pipeline.pfn_hisup_3d import RES_M


@dataclass
class Pillar2DFields:
    """Dense 0.20m 2D rasters derived once from the 8D SPT pillar cache."""

    x0: float
    y0: float
    res_m: float
    H: int
    W: int
    valid: np.ndarray        # (H, W) bool
    hag_top: np.ndarray      # (H, W) float32, highest occupied band HAG (m)
    hag_low: np.ndarray      # (H, W) float32, lowest occupied band HAG (m)
    planarity: np.ndarray    # (H, W) float32, top-band planarity
    scattering: np.ndarray   # (H, W) float32, top-band scattering
    p_bldg: np.ndarray       # (H, W) float32, top-band SPT building prob
    p_veg: np.ndarray        # (H, W) float32, top-band SPT veg prob
    z_ground: np.ndarray | None = None  # optional (H_dem, W_dem) absolute ground Z
    z_ground_res: float = 2.0


def build_pillar_2d_fields(
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    grid_idx: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    z_ground: np.ndarray | None = None,
    z_ground_res: float = 2.0,
) -> Pillar2DFields:
    """Project sparse (N_occ, 6, 8) 8D SPT pillars into fast 2D float32 rasters for per-polygon QC."""
    H, W = grid_idx.shape
    N_occ = pil_feat.shape[0]
    v = pil_valid > 0.5  # (N_occ, 6)
    has_any = v.any(axis=1)

    # Top occupied band index (0..5) and lowest occupied band index (0..5)
    top_b = np.where(has_any, 5 - np.argmax(v[:, ::-1], axis=1), 0)
    low_b = np.where(has_any, np.argmax(v, axis=1), 0)
    ar = np.arange(N_occ, dtype=np.int64)

    top_f = pil_feat[ar, top_b]  # (N_occ, 8)
    low_f = pil_feat[ar, low_b]  # (N_occ, 8)

    hag_top_1d = np.expm1(np.clip(top_f[:, 0], 0.0, 2.0) * 4.0).astype(np.float32)
    hag_low_1d = np.expm1(np.clip(low_f[:, 0], 0.0, 2.0) * 4.0).astype(np.float32)

    valid = grid_idx >= 0
    ys, xs = np.nonzero(valid)
    idx = grid_idx[ys, xs]

    hag_top = np.zeros((H, W), dtype=np.float32)
    hag_low = np.full((H, W), np.nan, dtype=np.float32)
    planarity = np.zeros((H, W), dtype=np.float32)
    scattering = np.zeros((H, W), dtype=np.float32)
    p_bldg = np.zeros((H, W), dtype=np.float32)
    p_veg = np.zeros((H, W), dtype=np.float32)

    hag_top[ys, xs] = hag_top_1d[idx]
    hag_low[ys, xs] = hag_low_1d[idx]
    planarity[ys, xs] = top_f[idx, 4]
    scattering[ys, xs] = top_f[idx, 5]
    p_bldg[ys, xs] = top_f[idx, 6]
    p_veg[ys, xs] = top_f[idx, 7]

    return Pillar2DFields(
        x0=float(x0),
        y0=float(y0),
        res_m=float(res_m),
        H=H,
        W=W,
        valid=valid,
        hag_top=hag_top,
        hag_low=hag_low,
        planarity=planarity,
        scattering=scattering,
        p_bldg=p_bldg,
        p_veg=p_veg,
        z_ground=z_ground,
        z_ground_res=float(z_ground_res),
    )


def inspect_polygon_geometry(
    poly: Polygon,
    odd_angle_min_deg: float = 35.0,
    odd_angle_max_deg: float = 78.0,
    odd_obtuse_min_deg: float = 102.0,
    odd_obtuse_max_deg: float = 155.0,
    short_edge_m: float = 2.5,
    micro_edge_m: float = 0.50,
    max_normal_verts: int = 10,
    min_width_m: float = 1.80,
) -> dict[str, Any]:
    """Inspect a single building polygon for angle anomalies, micro-jags, and sliver geometry."""
    coords = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    if n < 3:
        return dict(n_verts=n, n_odd_angles=0, min_edge_m=0.0, min_width_m=0.0, flags=["DEGENERATE"])

    prev_pts = np.roll(coords, 1, axis=0)
    next_pts = np.roll(coords, -1, axis=0)
    v1 = prev_pts - coords
    v2 = next_pts - coords
    l1 = np.linalg.norm(v1, axis=1)
    l2 = np.linalg.norm(v2, axis=1)
    denom = np.maximum(l1 * l2, 1e-9)
    cos_a = np.clip(np.sum(v1 * v2, axis=1) / denom, -1.0, 1.0)
    angles_deg = np.degrees(np.arccos(cos_a))

    # An angle is "odd" when it deviates strongly from 90°/180° AND touches a short edge (<2.5m)
    is_odd = (
        ((angles_deg > odd_angle_min_deg) & (angles_deg < odd_angle_max_deg))
        | ((angles_deg > odd_obtuse_min_deg) & (angles_deg < odd_obtuse_max_deg))
    ) & (np.minimum(l1, l2) < short_edge_m)
    is_acute = angles_deg <= odd_angle_min_deg

    min_edge = float(l2.min())
    mrr = poly.minimum_rotated_rectangle
    mrr_coords = np.asarray(mrr.exterior.coords[:-1], dtype=np.float64)
    if len(mrr_coords) >= 4:
        elens = np.linalg.norm(np.diff(np.vstack([mrr_coords, mrr_coords[:1]]), axis=0), axis=1)
        min_w = float(np.sort(elens)[0])
    else:
        min_w = 0.0

    flags: list[str] = []
    if int(is_odd.sum()) > 0 or int(is_acute.sum()) > 0:
        flags.append("ANGLE_ODD")
    if n >= max_normal_verts or min_edge < micro_edge_m:
        flags.append("COMPLEX_VERT")
    if min_w < min_width_m:
        flags.append("SLIVER")

    return dict(
        n_verts=n,
        n_odd_angles=int(is_odd.sum() + is_acute.sum()),
        min_angle_deg=float(angles_deg.min()),
        min_edge_m=round(min_edge, 3),
        min_width_m=round(min_w, 3),
        flags=flags,
    )


def try_autofix_odd_angles(poly: Polygon, max_area_change: float = 0.06) -> tuple[Polygon, bool]:
    """Deterministically snap mild short-edge corner jags to the dominant orthogonal axes."""
    if poly.area < 10.0:
        return poly, False
    coords = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    if n < 5:
        return poly, False

    # Dominant axis from longest edges (mod 90 deg)
    edges = np.roll(coords, -1, axis=0) - coords
    lens = np.linalg.norm(edges, axis=1)
    angs = np.arctan2(edges[:, 1], edges[:, 0])
    # Circular mean at 4x angle (mod pi/2)
    theta = 0.25 * math.atan2(float(np.sum(lens * np.sin(4.0 * angs))), float(np.sum(lens * np.cos(4.0 * angs))))
    c, s = math.cos(-theta), math.sin(-theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    ctr = coords.mean(axis=0)
    local = (coords - ctr) @ rot.T

    # Snap short edges (< 2.5m) that are within 25 deg of axis-aligned to exact H/V
    new_local = local.copy()
    changed = False
    for i in range(n):
        j = (i + 1) % n
        dx, dy = new_local[j, 0] - new_local[i, 0], new_local[j, 1] - new_local[i, 1]
        el = math.hypot(dx, dy)
        if el < 0.05 or el >= 2.5:
            continue
        ang = abs(math.degrees(math.atan2(dy, dx))) % 90.0
        dist_to_ortho = min(ang, 90.0 - ang)
        if 3.0 < dist_to_ortho <= 28.0:
            if abs(dx) >= abs(dy):
                mid_y = 0.5 * (new_local[i, 1] + new_local[j, 1])
                new_local[i, 1] = mid_y
                new_local[j, 1] = mid_y
            else:
                mid_x = 0.5 * (new_local[i, 0] + new_local[j, 0])
                new_local[i, 0] = mid_x
                new_local[j, 0] = mid_x
            changed = True

    if not changed:
        return poly, False

    world = new_local @ rot + ctr
    cand = Polygon(world).buffer(0)
    if cand.geom_type == "MultiPolygon":
        cand = max(cand.geoms, key=lambda g: g.area)
    if cand.geom_type != "Polygon" or cand.is_empty:
        return poly, False
    cand = orient(cand.simplify(0.05, preserve_topology=True), sign=1.0)
    if cand.geom_type != "Polygon" or cand.area <= 0:
        return poly, False

    inter = poly.intersection(cand).area
    union = poly.union(cand).area
    iou = inter / max(union, 1e-6)
    area_diff = abs(cand.area - poly.area) / max(poly.area, 1e-6)
    if iou >= 0.94 and area_diff <= max_area_change:
        g_old = inspect_polygon_geometry(poly)
        g_new = inspect_polygon_geometry(cand)
        if g_new["n_odd_angles"] < g_old["n_odd_angles"]:
            return cand, True
    return poly, False


def inspect_3d_and_height(
    poly: Polygon,
    fields: Pillar2DFields,
    floor_height_m: float = 3.0,
) -> dict[str, Any]:
    """Sample 0.20m 3D pillars inside & around a polygon for 3D QC, ground-attachment, and height/floors."""
    minx, miny, maxx, maxy = poly.bounds
    pad_m = 4.0
    c0 = max(0, int(math.floor((minx - pad_m - fields.x0) / fields.res_m)))
    c1 = min(fields.W, int(math.ceil((maxx + pad_m - fields.x0) / fields.res_m)))
    r0 = max(0, int(math.floor((miny - pad_m - fields.y0) / fields.res_m)))
    r1 = min(fields.H, int(math.ceil((maxy + pad_m - fields.y0) / fields.res_m)))

    lh, lw = r1 - r0, c1 - c0
    if lh < 2 or lw < 2:
        return dict(
            occ_ratio=0.0, mean_p_bldg=0.0, mean_p_veg=0.0, mean_plan=0.0, mean_scat=0.0,
            ground_attached=1, n_gnd_sectors=0, z_ground=np.nan, z_eave=np.nan, z_ridge=np.nan,
            height_m=np.nan, ridge_height_m=np.nan, floors=0, attr_source="OUT_OF_BOUNDS",
            flags_3d=["LOW_OCCUPANCY"],
        )

    # Rasterize polygon into local patch
    pts = np.asarray(poly.exterior.coords, dtype=np.float64)
    px = np.round((pts[:, 0] - fields.x0) / fields.res_m).astype(np.int32) - c0
    py = np.round((pts[:, 1] - fields.y0) / fields.res_m).astype(np.int32) - r0
    mask = np.zeros((lh, lw), dtype=np.uint8)
    cv2.fillPoly(mask, [np.stack([px, py], axis=1)], 1)
    for interior in poly.interiors:
        hpts = np.asarray(interior.coords, dtype=np.float64)
        hx = np.round((hpts[:, 0] - fields.x0) / fields.res_m).astype(np.int32) - c0
        hy = np.round((hpts[:, 1] - fields.y0) / fields.res_m).astype(np.int32) - r0
        cv2.fillPoly(mask, [np.stack([hx, hy], axis=1)], 0)

    in_mask = mask > 0
    n_in = int(in_mask.sum())
    if n_in == 0:
        return dict(
            occ_ratio=0.0, mean_p_bldg=0.0, mean_p_veg=0.0, mean_plan=0.0, mean_scat=0.0,
            ground_attached=1, n_gnd_sectors=0, z_ground=np.nan, z_eave=np.nan, z_ridge=np.nan,
            height_m=np.nan, ridge_height_m=np.nan, floors=0, attr_source="EMPTY_MASK",
            flags_3d=["LOW_OCCUPANCY"],
        )

    val_p = fields.valid[r0:r1, c0:c1]
    hag_t = fields.hag_top[r0:r1, c0:c1]
    hag_l = fields.hag_low[r0:r1, c0:c1]
    plan_p = fields.planarity[r0:r1, c0:c1]
    scat_p = fields.scattering[r0:r1, c0:c1]
    pb_p = fields.p_bldg[r0:r1, c0:c1]
    pv_p = fields.p_veg[r0:r1, c0:c1]

    in_val = in_mask & val_p
    occ_ratio = float(in_val.sum()) / float(n_in)

    # Slightly eroded core for clean roof statistics (avoiding boundary facade pixels)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core_mask = (cv2.erode(mask, k3) > 0) & val_p
    if int(core_mask.sum()) < 5:
        core_mask = in_val

    flags_3d: list[str] = []
    if occ_ratio < 0.15 or int(in_val.sum()) < 5:
        flags_3d.append("LOW_OCCUPANCY")
        return dict(
            occ_ratio=round(occ_ratio, 3), mean_p_bldg=0.0, mean_p_veg=0.0, mean_plan=0.0, mean_scat=0.0,
            ground_attached=1, n_gnd_sectors=0, z_ground=np.nan, z_eave=np.nan, z_ridge=np.nan,
            height_m=np.nan, ridge_height_m=np.nan, floors=0, attr_source="IMAGE_FLOOR_NEEDED",
            flags_3d=flags_3d,
        )

    h_core = hag_t[core_mask]
    mean_pb = float(pb_p[core_mask].mean())
    mean_pv = float(pv_p[core_mask].mean())
    mean_plan = float(plan_p[core_mask].mean())
    mean_scat = float(scat_p[core_mask].mean())

    hag_p25, hag_p35, hag_p50, hag_p75, hag_p92 = [float(x) for x in np.percentile(h_core, [25, 35, 50, 75, 92])]
    is_pitched = (hag_p92 - hag_p25) >= 1.5 and (hag_p92 - hag_p25) <= 6.0
    hag_eave = hag_p35 if is_pitched else hag_p50

    if mean_pv > 0.55 or (mean_scat > 0.35 and mean_plan < 0.30):
        flags_3d.append("VEG_CONTAM")
    if hag_p75 < 1.30:
        flags_3d.append("LOW_HAG")
    if poly.area > 400.0 and (hag_p92 - hag_p25) > 3.8:
        flags_3d.append("MERGED_RISK")

    # Near-perimeter ring (0.4m .. 1.2m) for under-segmentation check
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
    near_ring = (cv2.dilate(mask, k_out) > 0) & ~(cv2.dilate(mask, k_in) > 0) & val_p
    if int(near_ring.sum()) >= 20:
        overhang = near_ring & (pb_p > 0.70) & (np.abs(hag_t - hag_eave) < 1.2)
        if float(overhang.sum()) / float(near_ring.sum()) > 0.30:
            flags_3d.append("UNDER_SEG_RISK")

    # 8-sector exterior ground ring (1.5m .. 3.5m) for ground_attached detection
    k_r1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_r2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (35, 35))
    gnd_ring = (cv2.dilate(mask, k_r2) > 0) & ~(cv2.dilate(mask, k_r1) > 0) & val_p

    cy_l = (poly.centroid.y - fields.y0) / fields.res_m - r0
    cx_l = (poly.centroid.x - fields.x0) / fields.res_m - c0
    ry, rx = np.nonzero(gnd_ring)
    n_gnd_sectors = 0
    has_flush_slope = False
    if len(ry) > 0:
        ang = np.arctan2(ry - cy_l, rx - cx_l)  # [-pi, pi]
        sec = np.floor((ang + np.pi) / (np.pi / 4.0)).astype(np.int32) % 8
        hl_ring = hag_l[ry, rx]
        ht_ring = hag_t[ry, rx]
        pv_ring = pv_p[ry, rx]
        pb_ring = pb_p[ry, rx]
        for s_i in range(8):
            ms = sec == s_i
            if int(ms.sum()) < 5:
                continue
            # Clean ground return in this sector?
            gnd_pts = ms & np.isfinite(hl_ring) & (hl_ring < 0.85) & (pv_ring < 0.55)
            if int(gnd_pts.sum()) >= 3:
                n_gnd_sectors += 1
            # Non-building, non-veg terrain flush with roof eave (hillside/terrace attachment)?
            non_bldg = ms & (pb_ring < 0.45) & (pv_ring < 0.50)
            if int(non_bldg.sum()) >= 8 and float(np.median(ht_ring[non_bldg])) >= (hag_eave - 1.2):
                has_flush_slope = True

    ground_attached = 1 if (has_flush_slope or n_gnd_sectors < 3) else 0
    if ground_attached:
        flags_3d.append("GROUND_ATTACHED")

    # Absolute elevation lookup if z_ground DEM is provided
    z_gnd_val = np.nan
    z_eave_val = np.nan
    z_ridge_val = np.nan
    if fields.z_ground is not None:
        gz_r = int(np.clip(round((poly.centroid.y - fields.y0) / fields.z_ground_res), 0, fields.z_ground.shape[0] - 1))
        gz_c = int(np.clip(round((poly.centroid.x - fields.x0) / fields.z_ground_res), 0, fields.z_ground.shape[1] - 1))
        zv = float(fields.z_ground[gz_r, gz_c])
        if np.isfinite(zv):
            z_gnd_val = round(zv, 2)
            z_eave_val = round(zv + hag_eave, 2)
            z_ridge_val = round(zv + hag_p92, 2)

    # Height & floor assignment
    height_m = round(max(0.0, hag_eave), 2)
    ridge_m = round(max(height_m, hag_p92), 2)
    if ground_attached:
        # Attached to ground/slope or occluded ground -> mark for image/VLM floor estimation,
        # while still giving a conservative reference floor count from open-side height
        floors = max(1, int(round(hag_p75 / floor_height_m))) if hag_p75 >= 1.8 else 0
        attr_source = "IMAGE_FLOOR_NEEDED"
    else:
        # Single-story large-span industrial/commercial shed heuristic
        if poly.area >= 600.0 and height_m <= 8.5 and not is_pitched:
            floors = max(1, int(round(height_m / 4.5)))
        else:
            floors = max(1, int(round(height_m / floor_height_m)))
        attr_source = "LIDAR_HAG"

    return dict(
        occ_ratio=round(occ_ratio, 3),
        mean_p_bldg=round(mean_pb, 3),
        mean_p_veg=round(mean_pv, 3),
        mean_plan=round(mean_plan, 3),
        mean_scat=round(mean_scat, 3),
        ground_attached=ground_attached,
        n_gnd_sectors=n_gnd_sectors,
        z_ground=z_gnd_val,
        z_eave=z_eave_val,
        z_ridge=z_ridge_val,
        height_m=height_m,
        ridge_height_m=ridge_m,
        floors=floors,
        attr_source=attr_source,
        flags_3d=flags_3d,
    )


def run_qc_and_height_pipeline(
    polys: list[Polygon],
    fields: Pillar2DFields,
    floor_height_m: float = 3.0,
    enable_autofix: bool = True,
) -> tuple[list[Polygon], list[dict[str, Any]]]:
    """Run full QC triage, deterministic angle auto-fix, ground-attachment & height/floor attribution."""
    # Pre-index for neighbor micro-gap detection (0.05m .. 0.45m)
    tree = STRtree(polys) if polys else None
    out_polys: list[Polygon] = []
    records: list[dict[str, Any]] = []

    for idx, poly in enumerate(polys):
        geom_info = inspect_polygon_geometry(poly)
        cur_poly = poly
        was_fixed = False

        if enable_autofix and "ANGLE_ODD" in geom_info["flags"]:
            fixed_poly, ok = try_autofix_odd_angles(cur_poly)
            if ok:
                cur_poly = fixed_poly
                was_fixed = True
                geom_info = inspect_polygon_geometry(cur_poly)

        info_3d = inspect_3d_and_height(cur_poly, fields, floor_height_m=floor_height_m)

        flags: list[str] = list(geom_info["flags"]) + list(info_3d["flags_3d"])
        if tree is not None:
            near_ids = tree.query(cur_poly.buffer(0.45))
            for nid in near_ids:
                if int(nid) == idx:
                    continue
                d = cur_poly.distance(polys[int(nid)])
                if 0.05 <= d <= 0.45:
                    flags.append("NEIGHBOR_GAP")
                    break

        # Deduplicate preserving order
        flags = list(dict.fromkeys(flags))

        # Status triage
        is_reject = (
            ("LOW_OCCUPANCY" in flags)
            or ("LOW_HAG" in flags and info_3d["mean_p_bldg"] < 0.45)
            or ("VEG_CONTAM" in flags and info_3d["mean_p_bldg"] < 0.35)
        )
        review_triggers = {"ANGLE_ODD", "MERGED_RISK", "UNDER_SEG_RISK", "VEG_CONTAM", "LOW_HAG", "SLIVER", "GROUND_ATTACHED"}

        if is_reject:
            qc_status = "REJECTED"
        elif any(f in review_triggers for f in flags):
            qc_status = "MANUAL_REVIEW"
        elif was_fixed:
            qc_status = "AUTO_FIXED"
        else:
            qc_status = "PASS"

        # Composite quality score in [0, 1]
        score = 1.0
        if is_reject:
            score = 0.10
        else:
            score -= 0.15 * ("ANGLE_ODD" in flags)
            score -= 0.15 * ("MERGED_RISK" in flags)
            score -= 0.12 * ("UNDER_SEG_RISK" in flags)
            score -= 0.12 * ("VEG_CONTAM" in flags)
            score -= 0.10 * ("GROUND_ATTACHED" in flags)
            score -= 0.08 * ("COMPLEX_VERT" in flags)
            score -= 0.05 * ("NEIGHBOR_GAP" in flags)
            score = max(0.05, min(1.0, score * (0.5 + 0.5 * info_3d["mean_p_bldg"])))

        out_polys.append(cur_poly)
        records.append(
            dict(
                id=idx + 1,
                area_m2=round(cur_poly.area, 2),
                qc_status=qc_status,
                qc_flags=";".join(flags) if flags else "NONE",
                qc_score=round(score, 3),
                n_verts=geom_info["n_verts"],
                n_odd_angles=geom_info["n_odd_angles"],
                occ_ratio=info_3d["occ_ratio"],
                mean_p_bldg=info_3d["mean_p_bldg"],
                mean_p_veg=info_3d["mean_p_veg"],
                ground_attached=info_3d["ground_attached"],
                n_gnd_sectors=info_3d["n_gnd_sectors"],
                z_ground=info_3d["z_ground"],
                z_eave=info_3d["z_eave"],
                z_ridge=info_3d["z_ridge"],
                height_m=info_3d["height_m"],
                ridge_height_m=info_3d["ridge_height_m"],
                floors=info_3d["floors"],
                attr_source=info_3d["attr_source"],
            )
        )

    return out_polys, records


def export_vlm_review_packets(
    polys: list[Polygon],
    records: list[dict[str, Any]],
    rgb_su: np.ndarray,
    fields: Pillar2DFields,
    out_dir: Path,
    dom_res_m: float = 0.20,
    max_packets: int = 24,
    pad_m: float = 15.0,
) -> list[Path]:
    """Export 3-panel `[DOM | DOM+Polygon | HAG]` review crops + JSON manifest for VLM / human QC."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    # Prioritize MANUAL_REVIEW and GROUND_ATTACHED items sorted by lowest qc_score first
    cands = [
        (rec["qc_score"], i, rec)
        for i, rec in enumerate(records)
        if rec["qc_status"] == "MANUAL_REVIEW" or rec["ground_attached"] == 1
    ]
    cands.sort(key=lambda x: x[0])

    H_dom, W_dom = rgb_su.shape[:2]
    manifest = []
    saved: list[Path] = []
    for _, idx, rec in cands[:max_packets]:
        poly = polys[idx]
        minx, miny, maxx, maxy = poly.bounds
        minx -= pad_m
        miny -= pad_m
        maxx += pad_m
        maxy += pad_m

        c0 = max(0, int(round((minx - fields.x0) / dom_res_m)))
        c1 = min(W_dom, int(round((maxx - fields.x0) / dom_res_m)))
        r0 = max(0, int(round((miny - fields.y0) / dom_res_m)))
        r1 = min(H_dom, int(round((maxy - fields.y0) / dom_res_m)))
        if c1 - c0 < 4 or r1 - r0 < 4:
            continue

        img = np.asarray(rgb_su[r0:r1, c0:c1])
        ext_dom = [fields.x0 + c0 * dom_res_m, fields.x0 + c1 * dom_res_m, fields.y0 + r1 * dom_res_m, fields.y0 + r0 * dom_res_m]

        hc0 = max(0, int(round((minx - fields.x0) / fields.res_m)))
        hc1 = min(fields.W, int(round((maxx - fields.x0) / fields.res_m)))
        hr0 = max(0, int(round((miny - fields.y0) / fields.res_m)))
        hr1 = min(fields.H, int(round((maxy - fields.y0) / fields.res_m)))
        hag_crop = fields.hag_top[hr0:hr1, hc0:hc1]
        ext_hag = [fields.x0 + hc0 * fields.res_m, fields.x0 + hc1 * fields.res_m, fields.y0 + hr1 * fields.res_m, fields.y0 + hr0 * fields.res_m]

        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6), dpi=120)
        axes[0].imshow(img, extent=ext_dom)
        axes[0].set_title("1. DOM Context", fontsize=10, fontweight="bold")
        axes[1].imshow(img, extent=ext_dom)
        xs, ys = poly.exterior.xy
        axes[1].plot(xs, ys, color="#ff2a2a", lw=2.0)
        axes[1].set_title(f"2. Pred #{rec['id']} ({rec['qc_flags']})", fontsize=10, fontweight="bold")
        axes[2].imshow(np.clip(hag_crop, 0, 25), extent=ext_hag, cmap="turbo", vmin=0, vmax=25)
        axes[2].plot(xs, ys, color="white", lw=1.6, ls="--")
        axes[2].set_title(f"3. LiDAR HAG (H={rec['height_m']}m, F={rec['floors']})", fontsize=10, fontweight="bold")
        for a in axes:
            a.set_xlim(minx, maxx)
            a.set_ylim(miny, maxy)
            a.axis("off")
        plt.tight_layout()
        png_p = out_dir / f"review_bldg_{rec['id']:04d}.png"
        plt.savefig(png_p, bbox_inches="tight")
        plt.close(fig)
        saved.append(png_p)
        manifest.append(dict(image=png_p.name, **rec))

    (out_dir / "vlm_review_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    return saved
