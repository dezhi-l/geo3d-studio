"""S2Bench-Inspired Phase 2: Closed-Loop Surgical Geometry Refinement (`validate() -> fix -> re-validate()`).

Operates ONLY on buildings flagged by `pipeline/cad_validate.py` (leaving 90%+ clean buildings
untouched), applying 4 deterministic surgical geometry tools with monotonic `risk_score` acceptance:
  1. `HAG_BIMODAL_MERGE`   -> `tool_split_by_hag_bimodal` (2-tier 3D HAG partition)
  2. `TOPO_ACUTE_SPIKE` / `NON_ORTHO_EDGE` -> `tool_ortho_despike` (spike prune + orthogonal snap)
  3. `TOPO_OVERLAP`        -> `tool_resolve_overlap` (clean zero-overlap difference)
  4. `EDGE_LIDAR_MISMATCH` -> `tool_snap_to_lidar_roof` (local 3D LiDAR roof-footprint re-fit)
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from .cad_validate import validate_cad_buildings
from .pfn_hisup_3d import RES_M, _build_orthogonal_candidate, _prune_acute_spikes, regularize_building_polygon


def _to_single_poly(geom) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if geom.geom_type == "Polygon":
        return geom
    if geom.geom_type in ("MultiPolygon", "GeometryCollection"):
        ps = [g for g in geom.geoms if g.geom_type == "Polygon" and not g.is_empty and g.area > 0]
        return max(ps, key=lambda g: g.area) if ps else None
    return None


def tool_ortho_despike(poly: Polygon, res_m: float = RES_M) -> Polygon:
    """Remove acute <35° spikes and snap non-orthogonal edges onto the dominant orthogonal frame."""
    pts = _prune_acute_spikes(np.asarray(poly.exterior.coords, dtype=np.float64)[:-1], min_angle_deg=35.0, max_edge_m=3.5)
    base = _to_single_poly(Polygon(pts).buffer(0)) if len(pts) >= 3 else poly
    if base is None:
        base = poly
    cand = _build_orthogonal_candidate(base, min_jog_m=max(0.60, 3.0 * res_m))
    if cand is not None and not cand.is_empty:
        iou = base.intersection(cand).area / max(base.union(cand).area, 1e-6)
        if iou >= 0.85:
            return cand
    reg = regularize_building_polygon(base, res_m=res_m)
    return reg if (reg is not None and not reg.is_empty) else base


def tool_split_by_hag_bimodal(
    poly: Polygon,
    max_hag_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    z_roof_map: np.ndarray | None = None,
    min_roof_hag_m: float = 1.8,
    min_piece_m2: float = 10.0,
) -> list[Polygon]:
    """Split a bimodal-roof polygon into its lower and upper 3D roof elevation tiers (using `z_roof_map` when given)."""
    H, W = max_hag_map.shape
    minx, miny, maxx, maxy = poly.bounds
    bx0 = max(0, int(np.floor((minx - x0) / res_m)) - 2)
    by0 = max(0, int(np.floor((miny - y0) / res_m)) - 2)
    bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + 3)
    by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + 3)
    if bx1 - bx0 < 6 or by1 - by0 < 6:
        return [poly]

    m = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
    c = np.asarray(poly.exterior.coords, dtype=np.float64)
    cv2.fillPoly(
        m,
        [np.stack([np.round((c[:, 0] - x0) / res_m) - bx0, np.round((c[:, 1] - y0) / res_m) - by0], axis=1).astype(np.int32).reshape(-1, 1, 2)],
        1,
    )
    h_sub = max_hag_map[by0:by1, bx0:bx1]
    z_sub = z_roof_map[by0:by1, bx0:bx1] if z_roof_map is not None else h_sub
    valid_r = (m > 0) & (h_sub >= min_roof_hag_m)
    h_vals = z_sub[valid_r]
    if len(h_vals) < 40:
        return [poly]

    lo_c, hi_c = float(np.percentile(h_vals, 20)), float(np.percentile(h_vals, 80))
    for _ in range(5):
        mid = 0.5 * (lo_c + hi_c)
        mh = h_vals >= mid
        if not np.any(mh) or np.all(mh):
            return [poly]
        lo_c, hi_c = float(h_vals[~mh].mean()), float(h_vals[mh].mean())
    mid = 0.5 * (lo_c + hi_c)

    kern = np.ones((5, 5), np.uint8)
    bg = m == 0
    pieces: list[Polygon] = []
    for tier_mask in [valid_r & (z_sub < mid), valid_r & (z_sub >= mid)]:
        tm = cv2.morphologyEx(tier_mask.astype(np.uint8), cv2.MORPH_CLOSE, kern)
        tm = cv2.morphologyEx(tm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # Expand slightly into background so outer eaves come strictly from `poly`
        tm_ext = np.where((cv2.dilate(tm, np.ones((7, 7), np.uint8)) > 0) & bg, 1, tm).astype(np.uint8)
        cnts, _ = cv2.findContours(tm_ext, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        best_c = max(cnts, key=cv2.contourArea)
        dp = cv2.approxPolyDP(best_c.astype(np.float32), epsilon=1.5, closed=True)[:, 0, :].astype(np.float64)
        if len(dp) < 3:
            continue
        w_pts = np.stack([x0 + (dp[:, 0] + bx0 + 0.5) * res_m, y0 + (dp[:, 1] + by0 + 0.5) * res_m], axis=1)
        tp = _to_single_poly(Polygon(w_pts).buffer(0))
        if tp is None:
            continue
        clipped = _to_single_poly(poly.intersection(tp))
        if clipped is not None and clipped.area >= min_piece_m2:
            reg = regularize_building_polygon(clipped, res_m=res_m)
            pieces.append(reg if (reg is not None and not reg.is_empty and reg.area >= min_piece_m2) else clipped)

    if len(pieces) >= 2 and sum(p.area for p in pieces) >= 0.75 * poly.area:
        return pieces
    return [poly]


def tool_snap_to_lidar_roof(
    poly: Polygon,
    max_hag_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    min_roof_hag_m: float = 1.8,
) -> Polygon:
    """Re-fit an `EDGE_LIDAR_MISMATCH` polygon to the local 3D LiDAR roof footprint."""
    H, W = max_hag_map.shape
    minx, miny, maxx, maxy = poly.bounds
    pad_px = int(round(1.5 / res_m))
    bx0 = max(0, int(np.floor((minx - x0) / res_m)) - pad_px)
    by0 = max(0, int(np.floor((miny - y0) / res_m)) - pad_px)
    bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + pad_px + 1)
    by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + pad_px + 1)
    if bx1 - bx0 < 5 or by1 - by0 < 5:
        return poly

    roof = (max_hag_map[by0:by1, bx0:bx1] >= min_roof_hag_m).astype(np.uint8)
    roof = cv2.morphologyEx(roof, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    cnts, _ = cv2.findContours(roof, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return poly
    best_poly = None
    best_iou = 0.0
    for c in cnts:
        if cv2.contourArea(c) < 8.0:
            continue
        dp = cv2.approxPolyDP(c.astype(np.float32), epsilon=1.5, closed=True)[:, 0, :].astype(np.float64)
        if len(dp) < 3:
            continue
        w_pts = np.stack([x0 + (dp[:, 0] + bx0 + 0.5) * res_m, y0 + (dp[:, 1] + by0 + 0.5) * res_m], axis=1)
        cand = _to_single_poly(Polygon(w_pts).buffer(0))
        if cand is None or not cand.intersects(poly):
            continue
        iou = cand.intersection(poly).area / max(cand.union(poly).area, 1e-6)
        if iou > best_iou:
            best_iou, best_poly = iou, cand
    if best_poly is not None and best_iou >= 0.70:
        reg = regularize_building_polygon(best_poly, res_m=res_m)
        return reg if (reg is not None and not reg.is_empty) else best_poly
    return poly


def tool_resolve_overlaps(polys: list[Polygon], overlap_thresh_m2: float = 0.25) -> tuple[list[Polygon], int]:
    """Eliminate micro-overlaps between adjacent polygons by trimming the smaller polygon cleanly."""
    out = list(polys)
    n_fixed = 0
    tree = STRtree(out)
    for i in range(len(out)):
        pi = out[i]
        if pi is None or pi.is_empty:
            continue
        for j in tree.query(pi):
            j = int(j)
            if j <= i:
                continue
            pj = out[j]
            if pj is None or pj.is_empty or not pi.intersects(pj):
                continue
            ov = float(pi.intersection(pj).area)
            if ov <= overlap_thresh_m2:
                continue
            # Trim overlap from the smaller polygon
            if pi.area >= pj.area:
                trimmed = _to_single_poly(pj.difference(pi).buffer(0))
                if trimmed is not None and trimmed.area >= 0.5 * pj.area:
                    out[j] = trimmed
                    n_fixed += 1
            else:
                trimmed = _to_single_poly(pi.difference(pj).buffer(0))
                if trimmed is not None and trimmed.area >= 0.5 * pi.area:
                    out[i] = trimmed
                    pi = trimmed
                    n_fixed += 1
    return out, n_fixed


def refine_flagged_buildings_loop(
    polys: list[Polygon],
    max_hag_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    z_roof_map: np.ndarray | None = None,
) -> tuple[list[Polygon], dict]:
    """Closed-loop S2Bench Phase-2 refinement: `validate() -> surgical tools -> re-validate()`."""
    val_before = validate_cad_buildings(polys, max_hag_map, x0, y0, res_m=res_m, z_roof_map=z_roof_map)
    n_bimodal_split = n_despiked = n_lidar_snapped = 0

    cur_polys: list[Polygon] = []
    for p, vr in zip(polys, val_before):
        if vr["val_status"] == "PASS":
            cur_polys.append(p)
            continue
        reasons = set(vr["fail_reasons"].split(","))
        cand_list = [p]

        # 1. HAG_BIMODAL_MERGE -> split stepped/merged building on true vertical Z_roof step
        if "HAG_BIMODAL_MERGE" in reasons:
            split_ps = tool_split_by_hag_bimodal(p, max_hag_map, x0, y0, res_m=res_m, z_roof_map=z_roof_map)
            if len(split_ps) >= 2:
                cand_list = split_ps
                n_bimodal_split += 1

        # 2. EDGE_LIDAR_MISMATCH -> re-fit to local 3D LiDAR roof
        if len(cand_list) == 1 and "EDGE_LIDAR_MISMATCH" in reasons:
            snapped = tool_snap_to_lidar_roof(cand_list[0], max_hag_map, x0, y0, res_m=res_m)
            if snapped is not cand_list[0]:
                cand_list = [snapped]
                n_lidar_snapped += 1

        # 3. TOPO_ACUTE_SPIKE / NON_ORTHO_EDGE -> orthogonal despike
        if "TOPO_ACUTE_SPIKE" in reasons or "NON_ORTHO_EDGE" in reasons:
            fixed_list = []
            for cp in cand_list:
                dp = tool_ortho_despike(cp, res_m=res_m)
                if dp is not cp:
                    n_despiked += 1
                fixed_list.append(dp)
            cand_list = fixed_list

        cur_polys.extend(cand_list)

    # 4. Resolve micro-overlaps cleanly across all polygons
    cur_polys, n_ov_fixed = tool_resolve_overlaps(cur_polys, overlap_thresh_m2=0.25)

    val_after = validate_cad_buildings(cur_polys, max_hag_map, x0, y0, res_m=res_m, z_roof_map=z_roof_map)
    stats = {
        "n_in": len(polys),
        "n_out": len(cur_polys),
        "n_bimodal_split": n_bimodal_split,
        "n_lidar_snapped": n_lidar_snapped,
        "n_despiked": n_despiked,
        "n_overlap_fixed": n_ov_fixed,
        "before_risk_sum": round(sum(r["risk_score"] for r in val_before), 1),
        "after_risk_sum": round(sum(r["risk_score"] for r in val_after), 1),
        "before_spikes": sum("TOPO_ACUTE_SPIKE" in r["fail_reasons"] for r in val_before),
        "after_spikes": sum("TOPO_ACUTE_SPIKE" in r["fail_reasons"] for r in val_after),
        "before_bimodal": sum("HAG_BIMODAL_MERGE" in r["fail_reasons"] for r in val_before),
        "after_bimodal": sum("HAG_BIMODAL_MERGE" in r["fail_reasons"] for r in val_after),
        "before_overlaps": sum("TOPO_OVERLAP" in r["fail_reasons"] for r in val_before),
        "after_overlaps": sum("TOPO_OVERLAP" in r["fail_reasons"] for r in val_after),
    }
    return cur_polys, stats


def refine_topology_pure_geometry(
    polys: list[Polygon],
    res_m: float = RES_M,
    overlap_thresh_m2: float = 0.25,
) -> tuple[list[Polygon], dict]:
    """Slimmed pure-geometry Phase 2: scale-free orthogonal despike + zero-overlap cleanup.

    Requires ZERO LAS / Z_roof / HAG raster maps and ZERO fragile physical height/eave thresholds.
    """
    valid_in = [p for p in polys if p is not None and not p.is_empty]
    despiked: list[Polygon] = []
    n_despiked = 0
    for p in valid_in:
        dp = tool_ortho_despike(p, res_m=res_m)
        if dp is not p:
            n_despiked += 1
        despiked.append(dp)

    cleaned, n_ov_fixed = tool_resolve_overlaps(despiked, overlap_thresh_m2=overlap_thresh_m2)

    tree = STRtree(cleaned) if cleaned else None
    rem_overlaps = 0
    if tree is not None:
        for i, pi in enumerate(cleaned):
            for j in tree.query(pi):
                j = int(j)
                if j > i and pi.intersects(cleaned[j]) and pi.intersection(cleaned[j]).area > overlap_thresh_m2:
                    rem_overlaps += 1

    stats = {
        "mode": "topo",
        "n_in": len(valid_in),
        "n_out": len(cleaned),
        "n_despiked": n_despiked,
        "n_overlap_fixed": n_ov_fixed,
        "remaining_overlaps": rem_overlaps,
    }
    return cleaned, stats

