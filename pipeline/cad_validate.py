"""S2Bench-Inspired Phase 1: Pure-Python Deterministic GT-Free CAD Quality Gate (`validate()`).

Evaluates every exported building polygon WITHOUT ground truth using 4 physical & geometric assertions:
  1. Edge <-> 3D LiDAR Roof-Boundary Distance Residual (`EDGE_LIDAR_MISMATCH`)
  2. Interior 3D HAG Bimodality Detection (`HAG_BIMODAL_MERGE`)
  3. Adjacent Polygon Topology & Spike Check (`TOPO_OVERLAP`, `TOPO_SLIVER_GAP`, `TOPO_ACUTE_SPIKE`)
  4. Principal-Axis Orthogonality Assertion (`NON_ORTHO_EDGE`)

Produces per-building `PASS / FLAG` status, human-readable `fail_reasons`, and a ranked
`risk_score` to route only the top 5%~10% hard-tail buildings to Phase-2 surgical refinement.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from shapely.geometry import LineString, Polygon
from shapely.strtree import STRtree

from .pfn_hisup_3d import RES_M


def _corner_angles_deg(poly: Polygon) -> list[float]:
    """Return interior turning angles in degrees `(0..180]` for all exterior vertices."""
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    n = len(coords)
    if n < 3:
        return []
    angles: list[float] = []
    for i in range(n):
        v1 = coords[i - 1] - coords[i]
        v2 = coords[(i + 1) % n] - coords[i]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 1e-6 or n2 < 1e-6:
            continue
        cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
        angles.append(math.degrees(math.acos(cos_a)))
    return angles


def _detect_roof_step_bimodality(
    z_sub: np.ndarray,
    poly_mask: np.ndarray,
    valid_roof_mask: np.ndarray,
    res_m: float,
    eave_erode_m: float = 1.0,
    min_mode_frac: float = 0.18,
    min_mode_area_m2: float = 12.0,
    min_gap_m: float = 2.2,
    plane_tol_m: float = 0.80,
    min_boundary_jump_m: float = 1.5,
) -> float:
    """Detect a genuine vertical roof-step discontinuity on absolute `Z_roof` (immune to hillside slope & eaves).

    1. Erodes `poly_mask` inward by `eave_erode_m` (default 1.0m) to strip overhanging eave rims;
    2. Fits a single 3D plane `z = a*x + b*y + c` to interior roof points — if `p90(|res|) < plane_tol_m`,
       the roof is ONE continuous flat or pitched plane (e.g. hillside factory) -> returns `0.0`;
    3. Otherwise runs 1D 2-means and verifies a sharp vertical step (`>= min_boundary_jump_m`)
       along the transition between the two elevation tiers.
    """
    pixel_area_m2 = res_m * res_m
    erode_px = max(1, int(round(eave_erode_m / res_m)))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    inner = cv2.erode(poly_mask.astype(np.uint8), kern, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    m_use = inner & valid_roof_mask
    ys, xs = np.where(m_use)
    n = len(ys)
    if n < 30 or (n * pixel_area_m2) < 2.0 * min_mode_area_m2:
        return 0.0

    z_vals = z_sub[ys, xs].astype(np.float64)
    lo_c, hi_c = float(np.percentile(z_vals, 20)), float(np.percentile(z_vals, 80))
    if hi_c - lo_c < min_gap_m:
        return 0.0

    # 1. Single 3D plane fit check: eliminates hillside factories & single pitched roofs!
    xm = (xs.astype(np.float64) - xs.mean()) * res_m
    ym = (ys.astype(np.float64) - ys.mean()) * res_m
    A = np.column_stack([xm, ym, np.ones(n, dtype=np.float64)])
    coef, _, _, _ = np.linalg.lstsq(A, z_vals, rcond=None)
    plane_res = np.abs(z_vals - (A @ coef))
    if float(np.percentile(plane_res, 90)) < plane_tol_m:
        return 0.0

    # 2. 1D 2-means bimodal split
    for _ in range(5):
        mid = 0.5 * (lo_c + hi_c)
        m_hi = z_vals >= mid
        m_lo = ~m_hi
        if not np.any(m_lo) or not np.any(m_hi):
            return 0.0
        lo_c = float(z_vals[m_lo].mean())
        hi_c = float(z_vals[m_hi].mean())

    mid = 0.5 * (lo_c + hi_c)
    m_hi = z_vals >= mid
    m_lo = ~m_hi
    n_lo, n_hi = int(m_lo.sum()), int(m_hi.sum())
    if min(n_lo, n_hi) / n < min_mode_frac:
        return 0.0
    if min(n_lo, n_hi) * pixel_area_m2 < min_mode_area_m2:
        return 0.0

    med_lo = float(np.median(z_vals[m_lo]))
    med_hi = float(np.median(z_vals[m_hi]))
    gap = med_hi - med_lo
    std_within = 0.5 * (float(np.std(z_vals[m_lo])) + float(np.std(z_vals[m_hi])))
    if gap < min_gap_m or std_within >= 0.45 * gap:
        return 0.0

    # 3. Verify true vertical step discontinuity along the tier boundary (not a smooth ramp!)
    tier = np.zeros(z_sub.shape, dtype=np.uint8)
    tier[ys[m_lo], xs[m_lo]] = 1
    tier[ys[m_hi], xs[m_hi]] = 2
    jumps = []
    for dy, dx in ((0, 1), (1, 0)):
        a = tier[: -dy if dy else None, : -dx if dx else None]
        b = tier[dy:, dx:]
        diff = ((a == 1) & (b == 2)) | ((a == 2) & (b == 1))
        if np.any(diff):
            za = z_sub[: -dy if dy else None, : -dx if dx else None][diff]
            zb = z_sub[dy:, dx:][diff]
            jumps.append(np.abs(za - zb))
    if not jumps:
        return 0.0
    if float(np.median(np.concatenate(jumps))) < min_boundary_jump_m:
        return 0.0
    return gap


def validate_cad_buildings(
    polys: list[Polygon],
    max_hag_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    z_roof_map: np.ndarray | None = None,
    min_roof_hag_m: float = 1.8,
    edge_res_thresh_m: float = 0.85,
    hag_gap_thresh_m: float = 2.2,
    sliver_gap_m: float = 0.30,
    overlap_area_m2: float = 0.25,
    min_spike_deg: float = 35.0,
    non_ortho_thresh_deg: float = 12.0,
) -> list[dict]:
    """Run all 4 GT-free S2Bench-style deterministic quality assertions on `polys`.

    Returns a list of dicts (1 per polygon) containing:
      - `id`, `area_m2`, `n_verts`
      - `edge_lidar_res_m`, `hag_bimodal_gap_m`, `topo_overlap_m2`, `topo_sliver_m`, `min_angle_deg`, `non_ortho_deg`
      - `val_status` (`"PASS"` or `"FLAG"`), `fail_reasons` (comma-separated), `risk_score` (float)
    """
    H, W = max_hag_map.shape
    pix_area = res_m * res_m

    # Precompute 3D LiDAR roof-boundary distance field once for the entire scene (<0.1s!)
    roof_bin = (max_hag_map >= min_roof_hag_m).astype(np.uint8)
    kern3 = np.ones((3, 3), np.uint8)
    roof_edge = cv2.morphologyEx(roof_bin, cv2.MORPH_GRADIENT, kern3) > 0
    if np.any(roof_edge):
        # Distance (in meters) from every pixel to nearest 3D LiDAR roof boundary pixel
        dist_to_lidar_edge_m = cv2.distanceTransform((~roof_edge).astype(np.uint8), cv2.DIST_L2, 5) * res_m
    else:
        dist_to_lidar_edge_m = np.full((H, W), 99.0, dtype=np.float32)

    # Spatial index for fast O(N log N) neighbor topology checks
    tree = STRtree(polys) if polys else None
    results: list[dict] = []

    for i, poly in enumerate(polys):
        if poly is None or poly.is_empty:
            results.append(
                dict(
                    id=i, area_m2=0.0, n_verts=0, edge_lidar_res_m=99.0, hag_bimodal_gap_m=0.0,
                    topo_overlap_m2=0.0, topo_sliver_m=99.0, min_angle_deg=0.0, non_ortho_deg=0.0,
                    val_status="FLAG", fail_reasons="EMPTY_GEOM", risk_score=10.0,
                )
            )
            continue

        reasons: list[str] = []
        risk = 0.0

        # 1. Edge <-> 3D LiDAR roof-boundary distance residual
        ext_line = LineString(poly.exterior.coords)
        perim = float(ext_line.length)
        n_samp = max(8, min(256, int(round(perim / 0.60))))
        dists_s = np.linspace(0.0, perim, n_samp, endpoint=False)
        res_vals = []
        for d in dists_s:
            pt = ext_line.interpolate(float(d))
            gx = int(np.clip(round((pt.x - x0) / res_m), 0, W - 1))
            gy = int(np.clip(round((pt.y - y0) / res_m), 0, H - 1))
            res_vals.append(float(dist_to_lidar_edge_m[gy, gx]))
        edge_res = float(np.percentile(res_vals, 75)) if res_vals else 0.0
        if edge_res > edge_res_thresh_m:
            reasons.append("EDGE_LIDAR_MISMATCH")
            risk += (edge_res - edge_res_thresh_m) * 2.0

        # 2. Interior 3D Roof-Step bimodality on absolute Z_roof (eroding 1.0m eave rim & ignoring continuous slopes)
        minx, miny, maxx, maxy = poly.bounds
        bx0 = max(0, int(np.floor((minx - x0) / res_m)))
        by0 = max(0, int(np.floor((miny - y0) / res_m)))
        bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + 1)
        by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + 1)
        hag_gap = 0.0
        if bx1 > bx0 and by1 > by0:
            m = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
            c = np.asarray(poly.exterior.coords, dtype=np.float64)
            cv2.fillPoly(
                m,
                [np.stack([np.round((c[:, 0] - x0) / res_m) - bx0, np.round((c[:, 1] - y0) / res_m) - by0], axis=1).astype(np.int32).reshape(-1, 1, 2)],
                1,
            )
            h_sub = max_hag_map[by0:by1, bx0:bx1]
            z_src = z_roof_map[by0:by1, bx0:bx1] if z_roof_map is not None else h_sub
            hag_gap = _detect_roof_step_bimodality(
                z_src, m, h_sub >= min_roof_hag_m, res_m=res_m, min_gap_m=hag_gap_thresh_m
            )
        if hag_gap >= hag_gap_thresh_m:
            reasons.append("HAG_BIMODAL_MERGE")
            risk += 1.5 + 0.2 * (hag_gap - hag_gap_thresh_m)

        # 3. Adjacent topology check (micro-overlap, narrow sliver gap, acute spike)
        max_ov = 0.0
        min_gap = 99.0
        if tree is not None:
            cand_box = poly.buffer(sliver_gap_m + 0.05)
            for j in tree.query(cand_box):
                j = int(j)
                if j == i:
                    continue
                other = polys[j]
                if other is None or other.is_empty:
                    continue
                if poly.intersects(other):
                    ov = float(poly.intersection(other).area)
                    if ov > max_ov:
                        max_ov = ov
                else:
                    gd = float(poly.distance(other))
                    if gd < min_gap:
                        min_gap = gd
        if max_ov > overlap_area_m2:
            reasons.append("TOPO_OVERLAP")
            risk += 1.5
        if 0.02 < min_gap < sliver_gap_m:
            reasons.append("TOPO_SLIVER_GAP")
            risk += 1.0

        angles = _corner_angles_deg(poly)
        min_ang = min(angles) if angles else 90.0
        if min_ang < min_spike_deg:
            reasons.append("TOPO_ACUTE_SPIKE")
            risk += 1.5

        # 4. Principal-axis orthogonality assertion
        no_errs = [min(abs(a - 90.0), abs(a - 180.0), abs(a)) for a in angles]
        non_ortho = float(np.percentile(no_errs, 75)) if no_errs else 0.0
        if non_ortho > non_ortho_thresh_deg:
            reasons.append("NON_ORTHO_EDGE")
            risk += (non_ortho - non_ortho_thresh_deg) / 15.0

        results.append(
            dict(
                id=i,
                area_m2=round(float(poly.area), 1),
                n_verts=len(poly.exterior.coords) - 1,
                edge_lidar_res_m=round(edge_res, 3),
                hag_bimodal_gap_m=round(hag_gap, 2),
                topo_overlap_m2=round(max_ov, 2),
                topo_sliver_m=round(min_gap, 3) if min_gap < 90.0 else -1.0,
                min_angle_deg=round(min_ang, 1),
                non_ortho_deg=round(non_ortho, 2),
                val_status="FLAG" if reasons else "PASS",
                fail_reasons=",".join(reasons) if reasons else "OK",
                risk_score=round(risk, 3),
            )
        )
    return results
