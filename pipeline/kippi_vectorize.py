"""Native KIPPI Building Vectorizer (`pipeline/kippi_vectorize.py`).

Combines:
  1. Direct 0.10m `Body` probability-gradient Line Segment Detection (`cv2.createLineSegmentDetector`)
     + 0.28m DP contour segments (preserves both crisp eaves and shared interior party walls);
  2. 3-Stage Angle & Collinearity Regularization (parallel + orthogonal snapping within `ortho_tol_deg`,
     genuine long diagonal preservation for `>= min_diag_len_m` road-side chamfers, and global
     collinear merging within `offset_tol_m`);
  3. 2D Planar Line Arrangement (`GEOS node + polygonize`) + Exact Dinic Max-Flow / Min-Cut cell
     labeling (`scipy.sparse.csgraph.maximum_flow`) with edge-gradient discounted perimeter regularization.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from shapely import node as shp_node
from shapely.geometry import LineString, MultiLineString, Polygon
from shapely.ops import polygonize, unary_union

from pipeline.cad_refine_loop import tool_resolve_overlaps
from pipeline.cgal_regularize import absorb_ortho_micro_steps
from pipeline.dual_field_fpn import decode_body_innerdist_watershed
from pipeline.pfn_hisup_3d import filter_nested_polygons_p2

_LSD = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)


def _clean_poly(g, min_area: float = 0.5) -> Polygon | None:
    if g is None or g.is_empty:
        return None
    p = g.buffer(0)
    if p.geom_type == "MultiPolygon":
        p = max(p.geoms, key=lambda x: x.area)
    elif p.geom_type == "GeometryCollection":
        ps = [x for x in p.geoms if x.geom_type == "Polygon" and x.area >= min_area]
        if not ps:
            return None
        p = max(ps, key=lambda x: x.area)
    if not isinstance(p, Polygon) or p.is_empty or p.area < min_area:
        return None
    return p


def _remove_collinear_vertices(poly: Polygon, ang_tol_deg: float = 2.5) -> Polygon:
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    n = len(coords)
    if n <= 4:
        return poly
    cos_tol = math.cos(math.radians(ang_tol_deg))
    keep: list[np.ndarray] = []
    for i in range(n):
        v1 = coords[i] - coords[(i - 1) % n]
        v2 = coords[(i + 1) % n] - coords[i]
        l1, l2 = float(np.hypot(v1[0], v1[1])), float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-3 or l2 < 1e-3:
            continue
        if float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)) < cos_tol:
            keep.append(coords[i])
    if len(keep) < 3:
        return poly
    holes = [
        list(_remove_collinear_vertices(Polygon(h.coords), ang_tol_deg).exterior.coords)
        for h in poly.interiors
        if Polygon(h.coords).area >= 2.0
    ]
    out = _clean_poly(Polygon(keep, holes), min_area=0.5)
    return out if out is not None else poly


def _cell_mean_prob(cell: Polygon, prob_crop: np.ndarray, bx0: int, by0: int, x0: float, y0: float, res_m: float) -> float:
    minx, miny, maxx, maxy = cell.bounds
    H, W = prob_crop.shape
    cx0 = max(0, int(np.floor((minx - x0) / res_m)) - bx0)
    cy0 = max(0, int(np.floor((miny - y0) / res_m)) - by0)
    cx1 = min(W, int(np.ceil((maxx - x0) / res_m)) - bx0 + 1)
    cy1 = min(H, int(np.ceil((maxy - y0) / res_m)) - by0 + 1)
    if cx1 <= cx0 or cy1 <= cy0:
        pt = cell.representative_point()
        return float(prob_crop[int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1)), int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))])
    m = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    ext = np.asarray(cell.exterior.coords, dtype=np.float64)
    pts = np.stack([np.round((ext[:, 0] - x0) / res_m) - bx0 - cx0, np.round((ext[:, 1] - y0) / res_m) - by0 - cy0], axis=1).astype(np.int32)
    cv2.fillPoly(m, [pts.reshape(-1, 1, 2)], 1)
    bm = m > 0
    if not np.any(bm):
        pt = cell.representative_point()
        return float(prob_crop[int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1)), int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))])
    return float(prob_crop[cy0:cy1, cx0:cx1][bm].mean())


def _edge_mean_grad(seg, grad_crop: np.ndarray, bx0: int, by0: int, x0: float, y0: float, res_m: float) -> float:
    H, W = grad_crop.shape
    n_s = max(2, min(32, int(math.ceil(float(seg.length) / max(res_m, 0.05))) + 1))
    vals = [
        float(grad_crop[int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1)), int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))])
        for k in range(n_s)
        for pt in (seg.interpolate((k + 0.5) / n_s, normalized=True),)
    ]
    return float(np.mean(vals)) if vals else 0.0


def _ang_diff_pi(a: float, b: float) -> float:
    d = abs((a - b) % math.pi)
    return min(d, math.pi - d)


def kippi_vectorize_polygon(
    poly_raw: Polygon,
    body_crop: np.ndarray,
    bx0: int,
    by0: int,
    x0: float,
    y0: float,
    res_m: float = 0.10,
    ortho_tol_deg: float = 18.0,
    min_diag_len_m: float = 3.50,
    offset_tol_m: float = 0.35,
    perim_w: float = 0.35,
    max_lines: int = 32,
    max_cells: int = 1200,
    micro_step_m: float = 0.40,
    fill_thresh: float = 0.46,
) -> Polygon:
    """Vectorize a single raw building contour via native KIPPI (LSD + SegReg + Arrangement Min-Cut)."""
    if poly_raw is None or poly_raw.is_empty or poly_raw.area < 0.8:
        return poly_raw

    minx, miny, maxx, maxy = poly_raw.bounds
    pad_m = 0.80
    bpad = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    cx_b, cy_b = 0.5 * (bpad[0] + bpad[2]), 0.5 * (bpad[1] + bpad[3])
    diag = math.hypot(bpad[2] - bpad[0], bpad[3] - bpad[1]) + 4.0

    # 1. Extract native segments from 0.10m Body probability LSD + 0.28m DP contour
    raw_segs: list[tuple[float, float, float, float]] = []
    img_u8 = np.clip(body_crop * 255.0, 0, 255).astype(np.uint8)
    lsd_lines, _, _, _ = _LSD.detect(img_u8)
    bnd_zone = poly_raw.boundary.buffer(0.70)
    if lsd_lines is not None:
        for seg in lsd_lines[:, 0, :]:
            wx0 = x0 + (float(seg[0]) + bx0 + 0.5) * res_m
            wy0 = y0 + (float(seg[1]) + by0 + 0.5) * res_m
            wx1 = x0 + (float(seg[2]) + bx0 + 0.5) * res_m
            wy1 = y0 + (float(seg[3]) + by0 + 0.5) * res_m
            L = math.hypot(wx1 - wx0, wy1 - wy0)
            if L < 0.70:
                continue
            if not LineString([(wx0, wy0), (wx1, wy1)]).intersects(bnd_zone):
                continue
            ang = math.atan2(wy1 - wy0, wx1 - wx0) % math.pi
            raw_segs.append((ang, 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1), L * 1.2))

    simp = poly_raw.simplify(0.28, preserve_topology=True)
    if simp.geom_type == "MultiPolygon":
        simp = max(simp.geoms, key=lambda g: g.area)
    fallback = simp if (isinstance(simp, Polygon) and not simp.is_empty and simp.area >= 0.5) else poly_raw

    if isinstance(simp, Polygon) and not simp.is_empty:
        c = np.asarray(simp.exterior.coords, dtype=np.float64)
        for k in range(len(c) - 1):
            dx, dy = float(c[k + 1, 0] - c[k, 0]), float(c[k + 1, 1] - c[k, 1])
            L = math.hypot(dx, dy)
            if L < 0.50:
                continue
            ang = math.atan2(dy, dx) % math.pi
            raw_segs.append((ang, 0.5 * (c[k, 0] + c[k + 1, 0]), 0.5 * (c[k, 1] + c[k + 1, 1]), L))

    if len(raw_segs) < 3:
        return fallback

    # 2a. Parallel + Orthogonal Angle Regularization (preserving genuine long diagonals >= min_diag_len_m)
    angs_arr = np.array([s[0] % (0.5 * math.pi) for s in raw_segs], dtype=np.float64)
    lens_arr = np.array([s[3] for s in raw_segs], dtype=np.float64)
    theta0 = 0.25 * float(np.angle(np.sum((lens_arr ** 2) * np.exp(1j * 4.0 * angs_arr))))
    if theta0 < 0.0:
        theta0 += 0.5 * math.pi
    theta1 = theta0 + 0.5 * math.pi
    tol_rad = math.radians(ortho_tol_deg)

    reg_segs: list[tuple[float, float, float, float]] = []
    diag_cands: list[tuple[float, float, float, float]] = []
    for ang, mx, my, L in raw_segs:
        d0, d1 = _ang_diff_pi(ang, theta0), _ang_diff_pi(ang, theta1)
        if min(d0, d1) <= tol_rad or L < min_diag_len_m:
            reg_segs.append((theta0 if d0 <= d1 else theta1, mx, my, L))
        else:
            diag_cands.append((ang, mx, my, L))

    diag_cands.sort(key=lambda t: t[3], reverse=True)
    diag_groups: list[list] = []
    for item in diag_cands:
        placed = False
        for grp in diag_groups:
            if _ang_diff_pi(item[0], grp[0]) <= math.radians(8.0):
                grp[1].append(item)
                placed = True
                break
        if not placed:
            diag_groups.append([item[0], [item]])
    for _, items in diag_groups:
        ws = np.array([it[3] for it in items], dtype=np.float64)
        zs = np.sum(ws * np.exp(1j * 2.0 * np.array([it[0] for it in items], dtype=np.float64)))
        m_ang = (0.5 * float(np.angle(zs))) % math.pi
        for _, mx, my, L in items:
            reg_segs.append((m_ang, mx, my, L))

    # 2b. Collinear Merging into shared CAD support lines
    reg_segs.sort(key=lambda t: t[3], reverse=True)
    clusters: list[list[float]] = []  # [ang, sum_w_rho, sum_w, ref_rho]
    for ang, mx, my, L in reg_segs:
        nx, ny = -math.sin(ang), math.cos(ang)
        rho = (mx - cx_b) * nx + (my - cy_b) * ny
        placed = False
        for cl in clusters:
            if _ang_diff_pi(ang, cl[0]) <= math.radians(2.0) and abs(rho - cl[3]) <= offset_tol_m:
                cl[1] += L * rho
                cl[2] += L
                cl[3] = cl[1] / cl[2]
                placed = True
                break
        if not placed:
            clusters.append([ang, L * rho, L, rho])

    clusters.sort(key=lambda cl: cl[2], reverse=True)
    clusters = clusters[:max_lines]

    # 3. 2D Planar Line Arrangement (`GEOS node + polygonize`)
    box_poly = Polygon([(bpad[0], bpad[1]), (bpad[2], bpad[1]), (bpad[2], bpad[3]), (bpad[0], bpad[3])])
    box_ring = box_poly.exterior
    lines: list[LineString] = [
        LineString([(bpad[0], bpad[1]), (bpad[2], bpad[1])]),
        LineString([(bpad[2], bpad[1]), (bpad[2], bpad[3])]),
        LineString([(bpad[2], bpad[3]), (bpad[0], bpad[3])]),
        LineString([(bpad[0], bpad[3]), (bpad[0], bpad[1])]),
    ]
    for ang, _, _, rho in clusters:
        tx, ty = math.cos(ang), math.sin(ang)
        nx, ny = -ty, tx
        px, py = cx_b + rho * nx, cy_b + rho * ny
        seg = LineString([(px - diag * tx, py - diag * ty), (px + diag * tx, py + diag * ty)]).intersection(box_poly)
        if isinstance(seg, LineString) and seg.length > 0.05:
            lines.append(seg)

    try:
        cells = [c for c in polygonize(shp_node(MultiLineString(lines))) if c.area >= 0.02]
    except Exception:
        return fallback
    if len(cells) < 2 or len(cells) > max_cells:
        return fallback

    # 4. Exact Dinic Max-Flow / Min-Cut cell labeling
    gx = cv2.Sobel(body_crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(body_crop, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.clip(np.hypot(gx, gy) / 1.5, 0.0, 1.0)

    K = len(cells)
    SRC, SNK = K, K + 1
    SCALE = 1000.0
    rows: list[int] = []
    cols: list[int] = []
    caps: list[int] = []

    def _add(u: int, v: int, cap_f: float, bidir: bool = False) -> None:
        ci = max(1, int(round(cap_f * SCALE)))
        rows.append(u)
        cols.append(v)
        caps.append(ci)
        if bidir:
            rows.append(v)
            cols.append(u)
            caps.append(ci)

    allow_zone = poly_raw.buffer(0.65)
    for k, c in enumerate(cells):
        A = float(c.area)
        if c.exterior.distance(box_ring) < 1e-3 or not c.intersects(allow_zone):
            _add(k, SNK, 1e5)
            continue
        r_ov = float(c.intersection(poly_raw).area) / max(A, 1e-6)
        p_mean = _cell_mean_prob(c, body_crop, bx0, by0, x0, y0, res_m)
        diff = (0.65 * p_mean + 0.35 * r_ov) - fill_thresh
        if diff >= 0.0:
            _add(SRC, k, max(0.01, A * diff * 1.4))
        else:
            _add(k, SNK, max(0.01, A * (-diff) * 1.4))

    bounds_arr = np.array([c.bounds for c in cells], dtype=np.float64)
    for i in range(K):
        b0 = bounds_arr[i]
        cand = np.where(
            (bounds_arr[i + 1 :, 0] <= b0[2] + 1e-3)
            & (bounds_arr[i + 1 :, 2] >= b0[0] - 1e-3)
            & (bounds_arr[i + 1 :, 1] <= b0[3] + 1e-3)
            & (bounds_arr[i + 1 :, 3] >= b0[1] - 1e-3)
        )[0] + (i + 1)
        for j in cand:
            sh = cells[i].boundary.intersection(cells[j].boundary)
            L_sh = float(sh.length)
            if L_sh < 0.03:
                continue
            g_e = _edge_mean_grad(sh, grad_mag, bx0, by0, x0, y0, res_m)
            _add(i, int(j), perim_w * L_sh * (1.0 - 0.55 * g_e), bidir=True)

    graph = csr_matrix((caps, (rows, cols)), shape=(K + 2, K + 2), dtype=np.int64)
    residual = graph - maximum_flow(graph, SRC, SNK).flow
    visited = np.zeros(K + 2, dtype=bool)
    visited[SRC] = True
    queue = [SRC]
    indptr, indices, data = residual.indptr, residual.indices, residual.data
    while queue:
        u = queue.pop()
        for idx in range(indptr[u], indptr[u + 1]):
            if data[idx] > 0:
                v = int(indices[idx])
                if not visited[v]:
                    visited[v] = True
                    queue.append(v)

    fg_cells = [cells[k] for k in range(K) if visited[k]]
    if not fg_cells:
        return fallback
    out = _clean_poly(unary_union(fg_cells), min_area=0.5)
    if out is None:
        return fallback

    # Re-preserve valid interior courtyards (>= 3.0 m^2)
    if poly_raw.interiors:
        kept_holes = [
            Polygon(h.coords)
            for h in poly_raw.interiors
            if Polygon(h.coords).area >= 3.0
            and _cell_mean_prob(Polygon(h.coords), body_crop, bx0, by0, x0, y0, res_m) < 0.35
        ]
        if kept_holes:
            out_h = _clean_poly(out.difference(unary_union(kept_holes)), min_area=0.5)
            if out_h is not None:
                out = out_h

    out = _remove_collinear_vertices(out.simplify(0.05, preserve_topology=True))
    if micro_step_m > 0.0:
        out = absorb_ortho_micro_steps(out, max_step_m=micro_step_m)
    iou = out.intersection(poly_raw).area / max(out.union(poly_raw).area, 1e-6)
    return out if iou >= 0.72 else fallback


def decode_hysteresis_kippi(
    body_prob: np.ndarray,
    dist_prob: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = 0.10,
    hi_thresh: float = 0.45,
    lo_thresh: float = 0.15,
    dist_thresh: float = 0.50,
    split_core_min_m2: float = 1.0,
    saddle_thresh: float | None = None,
    ortho_tol_deg: float = 18.0,
    min_diag_len_m: float = 3.50,
    offset_tol_m: float = 0.35,
    perim_w: float = 0.35,
    max_lines: int = 32,
    max_cells: int = 1200,
    micro_step_m: float = 0.40,
) -> list[Polygon]:
    """Unified Hysteresis Watershed + Native KIPPI (LSD + SegReg + Dinic Min-Cut) CAD Decoder."""
    H, W = body_prob.shape
    raw = list(
        decode_body_innerdist_watershed(
            body_prob,
            dist_prob,
            x0,
            y0,
            res_m=res_m,
            body_thresh=hi_thresh,
            dist_thresh=dist_thresh,
            split_core_min_m2=split_core_min_m2,
            outer_first=True,
            saddle_thresh=saddle_thresh,
            regularize_ortho=False,
        )
    )
    fg_hi = body_prob >= hi_thresh
    rescue_mask = np.zeros((H, W), dtype=np.float32)
    if lo_thresh is not None and lo_thresh < hi_thresh:
        fg_lo = body_prob >= lo_thresh
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(fg_lo.astype(np.uint8), connectivity=8)
        min_rescue_px = max(4, int(round(0.48 / (res_m * res_m))))
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < min_rescue_px:
                continue
            bx = int(stats[cid, cv2.CC_STAT_LEFT])
            by = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            sub_c = cc[by : by + bh, bx : bx + bw] == cid
            if not np.any(fg_hi[by : by + bh, bx : bx + bw] & sub_c):
                rescue_mask[by : by + bh, bx : bx + bw][sub_c] = 1.0
        if np.any(rescue_mask > 0):
            raw.extend(
                decode_body_innerdist_watershed(
                    rescue_mask,
                    dist_prob,
                    x0,
                    y0,
                    res_m=res_m,
                    body_thresh=0.50,
                    dist_thresh=dist_thresh,
                    split_core_min_m2=split_core_min_m2,
                    outer_first=True,
                    saddle_thresh=saddle_thresh,
                    regularize_ortho=False,
                )
            )

    if not raw:
        return []

    fg_all = fg_hi | (rescue_mask > 0)
    work_prob = np.where(rescue_mask > 0, np.maximum(body_prob, hi_thresh + 0.10), body_prob)
    kern = np.ones((3, 3), np.uint8)
    pad_px = max(8, int(round(1.20 / res_m)))

    out_polys: list[Polygon] = []
    for p in raw:
        minx, miny, maxx, maxy = p.bounds
        bx0 = max(0, int(np.floor((minx - x0) / res_m)) - pad_px)
        by0 = max(0, int(np.floor((miny - y0) / res_m)) - pad_px)
        bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + pad_px + 1)
        by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + pad_px + 1)
        sub_b = work_prob[by0:by1, bx0:bx1].copy()
        sub_fg = fg_all[by0:by1, bx0:bx1]
        own_m = np.zeros_like(sub_fg, dtype=np.uint8)
        ext_c = np.asarray(p.exterior.coords, dtype=np.float64)
        pts_c = np.stack(
            [np.round((ext_c[:, 0] - x0) / res_m) - bx0, np.round((ext_c[:, 1] - y0) / res_m) - by0],
            axis=1,
        ).astype(np.int32)
        cv2.fillPoly(own_m, [pts_c.reshape(-1, 1, 2)], 1)
        sub_b[sub_fg & (~(cv2.dilate(own_m, kern) > 0))] = 0.0
        out_polys.append(
            kippi_vectorize_polygon(
                p,
                sub_b,
                bx0,
                by0,
                x0,
                y0,
                res_m=res_m,
                ortho_tol_deg=ortho_tol_deg,
                min_diag_len_m=min_diag_len_m,
                offset_tol_m=offset_tol_m,
                perim_w=perim_w,
                max_lines=max_lines,
                max_cells=max_cells,
                micro_step_m=micro_step_m,
            )
        )

    out_polys = filter_nested_polygons_p2(out_polys, overlap_thresh=0.50)
    cleaned, _ = tool_resolve_overlaps(out_polys)
    if micro_step_m > 0.0:
        cleaned = [absorb_ortho_micro_steps(_remove_collinear_vertices(p), max_step_m=min(micro_step_m, 0.50)) for p in cleaned]
        cleaned, _ = tool_resolve_overlaps(cleaned)
    return cleaned
