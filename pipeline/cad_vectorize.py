"""Stage-3: 3D Height-Tiered Splitting + MDL-Auto Straight-Line CAD Vectorization (GPKG / GeoJSON / DXF)."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import ezdxf
import geopandas as gpd
import laspy
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely.geometry import Polygon, box
from shapely.ops import unary_union


def find_1d_wall_peaks(coords: np.ndarray, weights: np.ndarray, c_min: float, c_max: float, min_sep_px: float = 4.5) -> np.ndarray:
    """Find global wall line coordinates along a canonical axis via weighted 1D density peaks."""
    span = int(np.ceil(c_max - c_min)) + 5
    if span < 6:
        return np.array([c_min, c_max], dtype=np.float64)
    hist = np.zeros(span, dtype=np.float64)
    idx = np.clip(np.round(coords - c_min + 2.0).astype(np.int32), 0, span - 1)
    np.add.at(hist, idx, weights)
    smooth = gaussian_filter1d(hist, sigma=1.1)

    thr = max(4.5, 0.10 * float(smooth.max()))
    peaks = []
    for i in range(1, span - 1):
        if smooth[i] >= thr and smooth[i] >= smooth[i - 1] and smooth[i] >= smooth[i + 1]:
            d = smooth[i - 1] - 2.0 * smooth[i] + smooth[i + 1]
            off = 0.5 * (smooth[i - 1] - smooth[i + 1]) / d if abs(d) > 1e-6 else 0.0
            pos = c_min - 2.0 + i + np.clip(off, -0.5, 0.5)
            peaks.append((float(smooth[i]), pos))

    peaks.sort(reverse=True)
    kept = []
    for _, pos in peaks:
        if all(abs(pos - kp) >= min_sep_px for kp in kept):
            kept.append(pos)

    if not kept or (min(kept) - c_min) > min_sep_px:
        kept.append(c_min)
    if (c_max - max(kept)) > min_sep_px:
        kept.append(c_max)
    kept.sort()
    if len(kept) > 18:
        outer = [kept[0], kept[-1]]
        inner = sorted([p for _, p in peaks if kept[0] + min_sep_px <= p <= kept[-1] - min_sep_px][:16])
        kept = sorted(outer + inner)
    return np.array(kept, dtype=np.float64)


def estimate_dominant_angle(sub_m: np.ndarray) -> float:
    """Estimate primary building orientation theta_0 in [0, pi/2) from mask contour."""
    cnts, _ = cv2.findContours(sub_m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0
    bins = np.zeros(180, dtype=np.float64)
    for cnt in cnts:
        if len(cnt) < 6:
            continue
        p = cv2.approxPolyDP(cnt, 1.8, True)[:, 0, :].astype(np.float64)
        n = len(p)
        if n < 3:
            continue
        for i in range(n):
            v = p[(i + 1) % n] - p[i]
            l = float(np.hypot(v[0], v[1]))
            if l >= 4.0:
                deg = np.degrees(np.arctan2(v[1], v[0])) % 90.0
                bins[int(round(deg * 2.0)) % 180] += l
    if bins.max() < 1.0:
        return 0.0
    ext = np.concatenate([bins[-6:], bins, bins[:6]])
    sm = gaussian_filter1d(ext, sigma=2.0)[6:-6]
    return float(np.radians(int(np.argmax(sm)) * 0.5))


def regularize_multi_angle_cad(
    sub_m: np.ndarray,
    r0: int,
    c0: int,
    theta0: float,
    x0_map: float,
    y0_map: float,
    G: float = 0.1,
    min_area_m2: float = 5.0,
) -> Polygon | None:
    """Crisp straight-line CAD regularizer for multi-angle / oblique buildings."""
    cnts, _ = cv2.findContours(sub_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    ext_cnt = max(cnts, key=cv2.contourArea)
    approx = cv2.approxPolyDP(ext_cnt, 5.5, True)[:, 0, :].astype(np.float64)
    if len(approx) < 3:
        return None

    base_deg = np.degrees(theta0) % 90.0
    canon_degs = [(base_deg + k * 45.0) % 180.0 for k in range(4)]

    n = len(approx)
    lines = []
    for i in range(n):
        p0, p1 = approx[i], approx[(i + 1) % n]
        v = p1 - p0
        l = float(np.hypot(v[0], v[1]))
        if l < 1e-3:
            continue
        mid = 0.5 * (p0 + p1)
        ang = np.degrees(np.arctan2(v[1], v[0])) % 180.0
        best_a, best_d = ang, 180.0
        for ca in canon_degs:
            d = min(abs(ang - ca), 180.0 - abs(ang - ca))
            if d < best_d:
                best_d, best_a = d, ca
        use_a = np.radians(best_a if best_d <= 14.0 else ang)
        lines.append((mid, np.array([np.cos(use_a), np.sin(use_a)], dtype=np.float64), l))

    if len(lines) < 3:
        return None

    merged = [lines[0]]
    for mid, dvec, l in lines[1:]:
        pm, pd, pl = merged[-1]
        if abs(float(np.dot(pd, dvec))) > np.cos(np.radians(8.0)):
            wsum = pl + l
            merged[-1] = ((pm * pl + mid * l) / wsum, pd if pl >= l else dvec, wsum)
        else:
            merged.append((mid, dvec, l))
    if len(merged) >= 3 and abs(float(np.dot(merged[0][1], merged[-1][1]))) > np.cos(np.radians(8.0)):
        pm, pd, pl = merged[0]
        mm, md, ml = merged[-1]
        merged[0] = ((pm * pl + mm * ml) / (pl + ml), pd if pl >= ml else md, pl + ml)
        merged.pop()
    if len(merged) < 3:
        return None

    new_pts = []
    m = len(merged)
    for i in range(m):
        p1, d1, _ = merged[i]
        p2, d2, _ = merged[(i + 1) % m]
        det = d1[0] * d2[1] - d1[1] * d2[0]
        if abs(det) < 0.12:
            new_pts.append(0.5 * (p1 + p2))
        else:
            dp = p2 - p1
            t = (dp[0] * d2[1] - dp[1] * d2[0]) / det
            pt = p1 + t * d1
            new_pts.append(0.5 * (p1 + p2) if np.hypot(pt[0] - p1[0], pt[1] - p1[1]) > 80.0 else pt)

    pts_arr = np.array(new_pts, dtype=np.float64)
    wx = x0_map + (c0 + pts_arr[:, 0] + 0.5) * G
    wy = y0_map + (r0 + pts_arr[:, 1] + 0.5) * G
    poly = Polygon(np.stack([wx, wy], axis=1)).buffer(0)
    if poly.is_empty:
        return None
    if hasattr(poly, "geoms"):
        poly = max(poly.geoms, key=lambda g: g.area)
    if poly.geom_type != "Polygon" or poly.area < min_area_m2:
        return None
    return poly.simplify(0.15, preserve_topology=True)


def reconstruct_orthogonal_cad(
    sub_m: np.ndarray,
    r0: int,
    c0: int,
    x0_map: float,
    y0_map: float,
    G: float = 0.1,
    min_area_m2: float = 5.0,
    mdl_lambda_px: float = 3.0,
    min_sep_px: float = 5.0,
) -> Polygon | None:
    """Canonical 0/90 deg line-arrangement + MDL energy minimization for orthogonal CAD footprints."""
    H_s, W_s = sub_m.shape
    if float(sub_m.sum()) < min_area_m2 / (G * G):
        return None

    theta = estimate_dominant_angle(sub_m)
    ct, st = float(np.cos(theta)), float(np.sin(theta))

    cnts, _ = cv2.findContours(sub_m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    b_pts = np.vstack([c[:, 0, :] for c in cnts if len(c) >= 4]).astype(np.float64)
    bu = b_pts[:, 0] * ct + b_pts[:, 1] * st
    bv = -b_pts[:, 0] * st + b_pts[:, 1] * ct

    u_coords, u_wts, v_coords, v_wts = [], [], [], []
    for cnt in cnts:
        pts = cnt[:, 0, :].astype(np.float64)
        if len(pts) < 6:
            continue
        dv_xy = np.roll(pts, -3, axis=0) - np.roll(pts, 3, axis=0)
        du = dv_xy[:, 0] * ct + dv_xy[:, 1] * st
        dv = -dv_xy[:, 0] * st + dv_xy[:, 1] * ct
        mag = np.hypot(du, dv) + 1e-6
        pu = pts[:, 0] * ct + pts[:, 1] * st
        pv = -pts[:, 0] * st + pts[:, 1] * ct
        w_u = np.maximum(0.0, np.abs(dv) / mag - 0.60) / 0.40
        w_v = np.maximum(0.0, np.abs(du) / mag - 0.60) / 0.40
        if (w_u > 0.05).any():
            u_coords.append(pu[w_u > 0.05])
            u_wts.append(w_u[w_u > 0.05])
        if (w_v > 0.05).any():
            v_coords.append(pv[w_v > 0.05])
            v_wts.append(w_v[w_v > 0.05])

    if not u_coords or not v_coords:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)

    u_lines = find_1d_wall_peaks(np.concatenate(u_coords), np.concatenate(u_wts), float(bu.min()), float(bu.max()), min_sep_px=min_sep_px)
    v_lines = find_1d_wall_peaks(np.concatenate(v_coords), np.concatenate(v_wts), float(bv.min()), float(bv.max()), min_sep_px=min_sep_px)
    nu, nv = len(u_lines) - 1, len(v_lines) - 1
    if nu < 1 or nv < 1:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)

    yy, xx = np.mgrid[0:H_s, 0:W_s]
    ui = np.searchsorted(u_lines, xx * ct + yy * st) - 1
    vi = np.searchsorted(v_lines, -xx * st + yy * ct) - 1
    in_grid = (ui >= 0) & (ui < nu) & (vi >= 0) & (vi < nv)

    cell_tot = np.zeros((nu, nv), dtype=np.float64)
    cell_fg = np.zeros((nu, nv), dtype=np.float64)
    flat_idx = ui[in_grid] * nv + vi[in_grid]
    np.add.at(cell_tot.ravel(), flat_idx, 1.0)
    np.add.at(cell_fg.ravel(), flat_idx, (sub_m[in_grid] > 0).astype(np.float64))

    du_len, dv_len = np.diff(u_lines), np.diff(v_lines)
    cell_area = np.outer(du_len, dv_len)
    f_occ = np.where(cell_tot > 0, cell_fg / np.maximum(cell_tot, 1.0), 0.0)

    x = (f_occ >= 0.48).astype(np.int32)
    if x.sum() == 0:
        x[np.unravel_index(int(np.argmax(f_occ * cell_area)), x.shape)] = 1

    for _ in range(12):
        changed = False
        for i in range(nu):
            for j in range(nv):
                cur = x[i, j]
                d_data = cell_area[i, j] * ((1.0 - 2.0 * f_occ[i, j]) if cur == 0 else (2.0 * f_occ[i, j] - 1.0))
                d_perim = 0.0
                for ni, nj, elen in [
                    (i - 1, j, dv_len[j]), (i + 1, j, dv_len[j]),
                    (i, j - 1, du_len[i]), (i, j + 1, du_len[i]),
                ]:
                    nb = x[ni, nj] if (0 <= ni < nu and 0 <= nj < nv) else 0
                    d_perim += (elen if nb == 0 else -elen) * (1.0 if cur == 0 else -1.0)
                if cur == 0 and f_occ[i, j] < 0.18 and cell_area[i, j] >= 300.0:
                    continue
                if d_data + mdl_lambda_px * d_perim < -1e-6:
                    x[i, j] = 1 - cur
                    changed = True
        if not changed:
            break

    if x.sum() == 0:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)

    cell_polys = [box(u_lines[i], v_lines[j], u_lines[i + 1], v_lines[j + 1]) for i in range(nu) for j in range(nv) if x[i, j] == 1]
    cad_uv = unary_union(cell_polys).buffer(0)
    if cad_uv.is_empty:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)
    if hasattr(cad_uv, "geoms"):
        cad_uv = max(cad_uv.geoms, key=lambda g: g.area)
    if cad_uv.geom_type != "Polygon":
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)
    cad_uv = cad_uv.simplify(0.05, preserve_topology=True)

    def uv_to_world_ring(ring):
        uv = np.asarray(ring.coords, dtype=np.float64)
        px = uv[:, 0] * ct - uv[:, 1] * st
        py = uv[:, 0] * st + uv[:, 1] * ct
        return np.stack([x0_map + (c0 + px + 0.5) * G, y0_map + (r0 + py + 0.5) * G], axis=1)

    ext_w = uv_to_world_ring(cad_uv.exterior)
    holes_w = [uv_to_world_ring(ir) for ir in cad_uv.interiors if Polygon(ir).area >= 1000.0]
    poly_cad = Polygon(ext_w, holes_w).buffer(0)
    if poly_cad.is_empty:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)
    if hasattr(poly_cad, "geoms"):
        poly_cad = max(poly_cad.geoms, key=lambda g: g.area)
    if poly_cad.geom_type != "Polygon" or poly_cad.area < min_area_m2:
        return regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G, min_area_m2)
    return poly_cad


def mdl_select_cad(
    sub_m: np.ndarray,
    r0: int,
    c0: int,
    x0_map: float,
    y0_map: float,
    G: float = 0.1,
    min_area_m2: float = 5.0,
) -> Polygon | None:
    """Orthogonal-priority MDL selection between 90-deg Orthogonal CAD and Multi-Angle Straight-Line CAD.

    Accepts clean 90-deg Orthogonal CAD directly whenever its mask IoU >= 0.72 (bridging small tree
    bites and voxel staircase jitter without switching to noisy multi-angle edges). Falls back to
    MDL comparison (vertex penalty 1.2 m^2/vertex) only for genuinely oblique / diagonal footprints.
    """
    H_s, W_s = sub_m.shape
    theta = estimate_dominant_angle(sub_m)
    p_orth = reconstruct_orthogonal_cad(sub_m, r0, c0, x0_map, y0_map, G=G, min_area_m2=min_area_m2)
    p_ma = regularize_multi_angle_cad(sub_m, r0, c0, theta, x0_map, y0_map, G=G, min_area_m2=min_area_m2)

    def rasterize(poly: Polygon) -> np.ndarray:
        m = np.zeros((H_s, W_s), dtype=np.uint8)
        e = np.asarray(poly.exterior.coords)
        epx = np.round((e[:, 0] - x0_map) / G - c0 - 0.5).astype(np.int32)
        epy = np.round((e[:, 1] - y0_map) / G - r0 - 0.5).astype(np.int32)
        cv2.fillPoly(m, [np.stack([epx, epy], axis=1)], 1)
        for ir in poly.interiors:
            ip = np.asarray(ir.coords)
            ipx = np.round((ip[:, 0] - x0_map) / G - c0 - 0.5).astype(np.int32)
            ipy = np.round((ip[:, 1] - y0_map) / G - r0 - 0.5).astype(np.int32)
            cv2.fillPoly(m, [np.stack([ipx, ipy], axis=1)], 0)
        return m

    orth_ok = p_orth is not None and not p_orth.is_empty and p_orth.geom_type == "Polygon" and p_orth.area >= min_area_m2
    ma_ok = p_ma is not None and not p_ma.is_empty and p_ma.geom_type == "Polygon" and p_ma.area >= min_area_m2
    if not orth_ok and not ma_ok:
        return None
    if orth_ok and not ma_ok:
        return p_orth
    if ma_ok and not orth_ok:
        return p_ma

    # Orthogonal-priority gate: keep crisp 90-deg CAD whenever it fits the mask well (IoU >= 0.72)
    m_orth = rasterize(p_orth)
    inter_o = float(((m_orth > 0) & (sub_m > 0)).sum())
    union_o = float(((m_orth > 0) | (sub_m > 0)).sum())
    if inter_o / max(union_o, 1.0) >= 0.72:
        return p_orth

    m_ma = rasterize(p_ma)
    cost_o = float(((m_orth > 0) ^ (sub_m > 0)).sum()) * (G * G) + 1.2 * (len(p_orth.exterior.coords) - 1)
    cost_m = float(((m_ma > 0) ^ (sub_m > 0)).sum()) * (G * G) + 1.2 * (len(p_ma.exterior.coords) - 1)
    return p_orth if cost_o <= cost_m else p_ma


def split_by_3d_height_tiers(
    sub_m: np.ndarray,
    z_sub: np.ndarray,
    min_tier_m2: float = 15.0,
    dz_split: float = 1.6,
    G: float = 0.1,
) -> list[np.ndarray]:
    """Split a connected building component into distinct 3D roof height tiers when |dZ| >= dz_split."""
    area_m2 = float(sub_m.sum()) * (G * G)
    if area_m2 < min_tier_m2 * 2.2:
        return [sub_m]

    vals = z_sub[(sub_m > 0) & np.isfinite(z_sub)]
    if len(vals) < 100:
        return [sub_m]
    if (float(np.percentile(vals, 90)) - float(np.percentile(vals, 10))) < 2.2:
        return [sub_m]

    z_lo, z_hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
    nb = max(8, int(np.ceil((z_hi - z_lo) / 0.25)))
    hist, edges = np.histogram(vals, bins=nb, range=(z_lo, z_hi))
    sm = gaussian_filter1d(hist.astype(np.float64), sigma=1.4)
    centers = 0.5 * (edges[:-1] + edges[1:])

    peaks = []
    min_pk_h = max(25.0, 0.08 * float(sm.max()))
    for i in range(1, len(sm) - 1):
        if sm[i] >= min_pk_h and sm[i] >= sm[i - 1] and sm[i] >= sm[i + 1]:
            peaks.append((float(sm[i]), float(centers[i])))
    peaks.sort(reverse=True)
    kept_z = []
    for _, zp in peaks:
        if all(abs(zp - kz) >= dz_split for kz in kept_z):
            kept_z.append(zp)
    kept_z.sort()
    if len(kept_z) <= 1:
        return [sub_m]

    z_fill = np.where((sub_m > 0) & np.isfinite(z_sub), z_sub, float(np.median(vals))).astype(np.float32)
    z_sm = cv2.GaussianBlur(z_fill, (0, 0), 3.0)
    tier_id = np.argmin(np.abs(z_sm[..., None] - np.array(kept_z, dtype=np.float32)[None, None, :]), axis=-1)

    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw_parts = []
    for ti in range(len(kept_z)):
        tm = cv2.morphologyEx(((sub_m > 0) & (tier_id == ti)).astype(np.uint8), cv2.MORPH_OPEN, k5)
        n_c, cc, st, _ = cv2.connectedComponentsWithStats(tm, connectivity=8)
        for ci in range(1, n_c):
            a_m2 = st[ci, cv2.CC_STAT_AREA] * (G * G)
            if a_m2 >= min_tier_m2:
                pm = (cc == ci).astype(np.uint8)
                med_z = float(np.median(z_sub[(pm > 0) & np.isfinite(z_sub)]))
                raw_parts.append([pm, med_z, a_m2])

    if len(raw_parts) <= 1:
        return [sub_m]

    kept_parts = []
    for pm, mz, am in sorted(raw_parts, key=lambda x: -x[2]):
        merged = False
        for kp in kept_parts:
            if abs(mz - kp[1]) < 1.35:
                kp[0] = np.maximum(kp[0], pm)
                kp[2] += am
                merged = True
                break
        if not merged:
            kept_parts.append([pm, mz, am])

    if len(kept_parts) <= 1:
        return [sub_m]

    assigned = np.zeros_like(sub_m, dtype=np.int32)
    for i, kp in enumerate(kept_parts, start=1):
        assigned[kp[0] > 0] = i
    unass = (sub_m > 0) & (assigned == 0)
    if unass.any():
        ay, ax = np.where(assigned > 0)
        uy, ux = np.where(unass)
        _, ni = cKDTree(np.stack([ax, ay], axis=1)).query(np.stack([ux, uy], axis=1))
        assigned[uy, ux] = assigned[ay[ni], ax[ni]]
    return [(assigned == i).astype(np.uint8) for i in range(1, len(kept_parts) + 1)]


def geom_stats(polys: list[Polygon]) -> dict:
    if not polys:
        return dict(n=0, mean_verts=0.0, oblique_pct=0.0)
    verts, tot_len, obl_len = [], 0.0, 0.0
    for p in polys:
        if p.is_empty:
            continue
        coords = list(p.exterior.coords)[:-1]
        verts.append(len(coords))
        n = len(coords)
        if n < 3:
            continue
        angs, lens = [], []
        for i in range(n):
            dx, dy = coords[(i + 1) % n][0] - coords[i][0], coords[(i + 1) % n][1] - coords[i][1]
            l = float(np.hypot(dx, dy))
            if l > 1e-3:
                angs.append(np.degrees(np.arctan2(dy, dx)) % 90.0)
                lens.append(l)
        if not lens:
            continue
        rad = np.radians(np.array(angs) * 4.0)
        w = np.array(lens)
        dom = (np.degrees(np.arctan2((w * np.sin(rad)).sum(), (w * np.cos(rad)).sum())) / 4.0) % 90.0
        for a, l in zip(angs, lens):
            tot_len += l
            if min(abs(a - dom), 90.0 - abs(a - dom)) > 5.0:
                obl_len += l
    return dict(
        n=len(polys),
        mean_verts=float(np.mean(verts)) if verts else 0.0,
        oblique_pct=float(obl_len / max(tot_len, 1e-6) * 100.0),
    )


def export_dxf(path: Path, gdf: gpd.GeoDataFrame):
    """Export CAD footprints + courtyard holes to AutoCAD R2010 DXF."""
    doc = ezdxf.new("R2010")
    msp = doc.modelspace()
    doc.layers.add("BUILDING_CAD", color=2)
    doc.layers.add("COURTYARD_HOLE", color=4)
    for _, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        polys = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        for p in polys:
            ext = [(float(x), float(y)) for x, y in p.exterior.coords]
            if len(ext) >= 3:
                msp.add_lwpolyline(ext, close=True, dxfattribs={"layer": "BUILDING_CAD"})
            for hole in p.interiors:
                hc = [(float(x), float(y)) for x, y in hole.coords]
                if len(hc) >= 3:
                    msp.add_lwpolyline(hc, close=True, dxfattribs={"layer": "COURTYARD_HOLE"})
    doc.saveas(str(path))


def vectorize_las_to_cad(
    las_path: Path,
    out_dir: Path,
    prefix: str,
    grid_res: float = 0.1,
    min_area_m2: float = 5.0,
    dz_split: float = 1.6,
    crs: str = "EPSG:4548",
) -> tuple[Path, gpd.GeoDataFrame]:
    """Vectorize ASPRS-classified LAS (2=Ground, 6=Building) into height-tiered MDL-Auto CAD (GPKG/DXF/GeoJSON)."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    las = laspy.read(str(las_path))
    cls = np.asarray(las.classification, dtype=np.uint8)
    lx = np.asarray(las.x, dtype=np.float64)
    ly = np.asarray(las.y, dtype=np.float64)
    lz = np.asarray(las.z, dtype=np.float64)
    mb = cls == 6
    mg = cls == 2
    print(f"[CAD] Loaded {las_path.name} | Building(6)={mb.sum():,} | Ground(2)={mg.sum():,}", flush=True)

    bx, by, bz = lx[mb], ly[mb], lz[mb]
    x0 = float(np.floor(bx.min())) - 2.0
    y0 = float(np.floor(by.min())) - 2.0
    W = int(np.ceil((float(bx.max()) - x0) / grid_res)) + 20
    H = int(np.ceil((float(by.max()) - y0) / grid_res)) + 20

    px = np.clip(((bx - x0) / grid_res).astype(np.int32), 0, W - 1)
    py = np.clip(((by - y0) / grid_res).astype(np.int32), 0, H - 1)
    b_mask = np.zeros((H, W), dtype=np.uint8)
    z_roof = np.full((H, W), -1e9, dtype=np.float32)
    b_mask[py, px] = 1
    np.maximum.at(z_roof, (py, px), bz.astype(np.float32))

    k5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    k3 = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    b_mask = cv2.morphologyEx(cv2.morphologyEx(b_mask, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k3)
    z_roof = np.where(z_roof > -1e8, z_roof, cv2.dilate(z_roof, k5))
    z_roof[z_roof < -1e8] = np.nan

    gx, gy, gz = lx[mg], ly[mg], lz[mg]
    gkey = np.floor(gx - x0).astype(np.int64) * 100000 + np.floor(gy - y0).astype(np.int64)
    _, g_first = np.unique(gkey, return_index=True)
    gnd_tree = cKDTree(np.stack([gx[g_first], gy[g_first]], axis=1))
    gnd_z = gz[g_first]

    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(b_mask, connectivity=8)
    rows, n_split = [], 0
    for cid in range(1, n_cc):
        if stats[cid, cv2.CC_STAT_AREA] * (grid_res * grid_res) < min_area_m2:
            continue
        xb, yb, wb, hb = stats[cid, cv2.CC_STAT_LEFT], stats[cid, cv2.CC_STAT_TOP], stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
        pad = 6
        r0, r1 = max(0, yb - pad), min(H, yb + hb + pad)
        c0, c1 = max(0, xb - pad), min(W, xb + wb + pad)
        sub_m = (cc_map[r0:r1, c0:c1] == cid).astype(np.uint8)
        z_sub = z_roof[r0:r1, c0:c1]

        tiers = split_by_3d_height_tiers(sub_m, z_sub, min_tier_m2=15.0, dz_split=dz_split, G=grid_res)
        if len(tiers) > 1:
            n_split += 1

        for tm in tiers:
            a_t = float(tm.sum()) * (grid_res * grid_res)
            if a_t < min_area_m2:
                continue
            zv = z_sub[(tm > 0) & np.isfinite(z_sub)]
            h_roof = float(np.median(zv)) if len(zv) > 0 else 0.0
            cy_l, cx_l = np.mean(np.where(tm > 0), axis=1)
            wx_c, wy_c = x0 + (c0 + cx_l) * grid_res, y0 + (r0 + cy_l) * grid_res
            _, gi = gnd_tree.query([wx_c, wy_c], k=min(8, len(gnd_z)))
            h_gnd = float(np.median(gnd_z[gi]))
            h_net_raw = h_roof - h_gnd
            if h_net_raw < 1.5 and a_t < 100.0:
                continue

            poly = mdl_select_cad(tm, r0, c0, x0, y0, G=grid_res, min_area_m2=min_area_m2)
            if poly is None or poly.is_empty:
                continue
            polys = list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]
            for p in polys:
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_empty or p.area < min_area_m2:
                    continue
                rows.append(dict(
                    geometry=p,
                    area_m2=round(float(p.area), 2),
                    h_roof_m=round(h_roof, 2),
                    h_gnd_m=round(h_gnd, 2),
                    hag_m=round(max(1.5, h_net_raw), 2),
                    n_verts=len(p.exterior.coords) - 1,
                ))

    gdf = gpd.GeoDataFrame(rows, crs=crs)
    gdf.insert(0, "bldg_id", np.arange(1, len(gdf) + 1))

    p_gpkg = out_dir / f"{prefix}.gpkg"
    gdf.to_file(p_gpkg, driver="GPKG")
    gdf.to_file(out_dir / f"{prefix}.geojson", driver="GeoJSON")
    export_dxf(out_dir / f"{prefix}.dxf", gdf)
    st = geom_stats(list(gdf.geometry))
    print(
        f"[CAD] Done in {time.time()-t0:.1f}s -> {st['n']} polys ({n_split} multi-tier splits), "
        f"mean_verts={st['mean_verts']:.2f}, oblique={st['oblique_pct']:.1f}% -> {p_gpkg}",
        flush=True,
    )
    return p_gpkg, gdf
