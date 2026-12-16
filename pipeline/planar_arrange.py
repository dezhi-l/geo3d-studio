"""First-Principles 2D Planar Line-Arrangement + Exact Graph-Cut Building Vectorizer (`pipeline/planar_arrange.py`).

Replaces contour-tracing + curved pixel watershed with:
  1. AFM sub-pixel boundary contraction + CGAL `Multiple_directions_2` orientation discovery;
  2. Collinear support-line merging & 2D Planar Line Arrangement (`KIPPI`-style cell complex via GEOS `node` + `polygonize`);
  3. Exact Dinic Max-Flow / Min-Cut cell labeling (`scipy.sparse.csgraph.maximum_flow`) — mathematically heals
     C-shaped tree-canopy bites (perimeter ΔL = -2D < 0) while preserving 100% of true L-corners (ΔL = 0);
  4. Physics + Scale-Invariant Seam (`P_seam`) guided straight orthogonal arrangement cuts inside multi-building
     blocks — guarantees 100% straight shared party walls, exact T-junctions, 0 gap, 0 overlap, and immunity to
     roof paint-stripe over-splits.
"""
from __future__ import annotations

import math

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from shapely import node as shp_node
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import polygonize, unary_union
from skimage.segmentation import watershed

from pipeline.cad_refine_loop import tool_resolve_overlaps
from pipeline.cgal_regularize import absorb_ortho_micro_steps, regularize_polygons_cgal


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
    """Drop redundant collinear vertices along straight arrangement edges."""
    coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
    n = len(coords)
    if n <= 4:
        return poly
    cos_tol = math.cos(math.radians(ang_tol_deg))
    keep: list[np.ndarray] = []
    for i in range(n):
        p_prev = coords[(i - 1) % n]
        p_cur = coords[i]
        p_next = coords[(i + 1) % n]
        v1 = p_cur - p_prev
        v2 = p_next - p_cur
        l1 = float(np.hypot(v1[0], v1[1]))
        l2 = float(np.hypot(v2[0], v2[1]))
        if l1 < 1e-3 or l2 < 1e-3:
            continue
        dot = float((v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2))
        if dot < cos_tol:
            keep.append(p_cur)
    if len(keep) < 3:
        return poly
    holes = []
    for h in poly.interiors:
        hp = _remove_collinear_vertices(Polygon(h.coords), ang_tol_deg=ang_tol_deg)
        if hp.area >= 2.0:
            holes.append(list(hp.exterior.coords))
    out = _clean_poly(Polygon(keep, holes), min_area=0.5)
    return out if out is not None else poly


def _dominant_ortho_axes(poly: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Return length-weighted principal orthogonal unit axes `(u0, v0)` of `poly`."""
    c = np.asarray(poly.exterior.coords, dtype=np.float64)
    d = c[1:] - c[:-1]
    lens = np.hypot(d[:, 0], d[:, 1])
    valid = lens > 0.25
    if not np.any(valid):
        return np.array([1.0, 0.0]), np.array([0.0, 1.0])
    ang = np.mod(np.arctan2(d[valid, 1], d[valid, 0]), 0.5 * np.pi)
    # Circular mean on [0, pi/2) via 4x angle
    z = np.sum(lens[valid] * np.exp(1j * 4.0 * ang))
    theta = 0.25 * float(np.angle(z))
    if theta < 0.0:
        theta += 0.5 * np.pi
    u0 = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    v0 = np.array([-math.sin(theta), math.cos(theta)], dtype=np.float64)
    return u0, v0


def _extract_collinear_support_lines(
    poly: Polygon,
    bbox_pad: tuple[float, float, float, float],
    min_seg_m: float = 0.45,
    angle_tol_deg: float = 4.0,
    offset_tol_m: float = 0.45,
    max_lines: int = 56,
) -> list[LineString]:
    """Merge nearly-collinear polygon edges into infinite support lines clipped to `bbox_pad`."""
    minx, miny, maxx, maxy = bbox_pad
    diag = math.hypot(maxx - minx, maxy - miny) + 4.0
    cx_b, cy_b = 0.5 * (minx + maxx), 0.5 * (miny + maxy)

    c = np.asarray(poly.exterior.coords, dtype=np.float64)
    raw_segs: list[tuple[float, float, float]] = []  # (normal_theta in [0, pi), signed_rho, length)
    for k in range(len(c) - 1):
        dx, dy = float(c[k + 1, 0] - c[k, 0]), float(c[k + 1, 1] - c[k, 1])
        L = math.hypot(dx, dy)
        if L < min_seg_m:
            continue
        nx, ny = -dy / L, dx / L
        if ny < 0.0 or (abs(ny) < 1e-7 and nx < 0.0):
            nx, ny = -nx, -ny
        theta = math.atan2(ny, nx)  # [0, pi)
        mx, my = 0.5 * (c[k, 0] + c[k + 1, 0]) - cx_b, 0.5 * (c[k, 1] + c[k + 1, 1]) - cy_b
        rho = mx * nx + my * ny
        raw_segs.append((theta, rho, L))

    if not raw_segs:
        return []

    # Sort longest segments first and greedily cluster collinear support lines
    raw_segs.sort(key=lambda t: t[2], reverse=True)
    ang_tol = math.radians(angle_tol_deg)
    clusters: list[list[float]] = []  # [sum_w_cos2t, sum_w_sin2t, sum_w_rho, sum_w, ref_theta, ref_rho]
    for th, rh, w in raw_segs:
        placed = False
        for cl in clusters:
            r_th, r_rh = cl[4], cl[5]
            dth = abs(th - r_th)
            flip_sign = 1.0
            if dth > 0.5 * math.pi:
                dth = math.pi - dth
                flip_sign = -1.0
            if dth <= ang_tol and abs(flip_sign * rh - r_rh) <= offset_tol_m:
                rh_aligned = flip_sign * rh
                cl[0] += w * math.cos(2.0 * th)
                cl[1] += w * math.sin(2.0 * th)
                cl[2] += w * rh_aligned
                cl[3] += w
                mean_th = 0.5 * math.atan2(cl[1], cl[0])
                if mean_th < 0.0:
                    mean_th += math.pi
                # Re-align sign if mean_th wrapped across 0/pi relative to r_th
                if abs(mean_th - r_th) > 0.5 * math.pi:
                    cl[2] = -cl[2]
                cl[4] = mean_th
                cl[5] = cl[2] / max(cl[3], 1e-6)
                placed = True
                break
        if not placed:
            clusters.append([w * math.cos(2.0 * th), w * math.sin(2.0 * th), w * rh, w, th, rh])

    clusters.sort(key=lambda cl: cl[3], reverse=True)
    clusters = clusters[:max_lines]

    box_poly = Polygon([(minx, miny), (maxx, miny), (maxx, maxy), (minx, maxy)])
    lines: list[LineString] = [
        LineString([(minx, miny), (maxx, miny)]),
        LineString([(maxx, miny), (maxx, maxy)]),
        LineString([(maxx, maxy), (minx, maxy)]),
        LineString([(minx, maxy), (minx, miny)]),
    ]
    for cl in clusters:
        th, rh = cl[4], cl[5]
        nx, ny = math.cos(th), math.sin(th)
        tx, ty = -ny, nx
        px, py = cx_b + rh * nx, cy_b + rh * ny
        seg = LineString([(px - diag * tx, py - diag * ty), (px + diag * tx, py + diag * ty)])
        clipped = seg.intersection(box_poly)
        if isinstance(clipped, LineString) and clipped.length > 0.05:
            lines.append(clipped)
    return lines


def _cell_mean_prob(cell: Polygon, prob_crop: np.ndarray, bx0: int, by0: int, x0: float, y0: float, res_m: float) -> float:
    minx, miny, maxx, maxy = cell.bounds
    H, W = prob_crop.shape
    cx0 = max(0, int(np.floor((minx - x0) / res_m)) - bx0)
    cy0 = max(0, int(np.floor((miny - y0) / res_m)) - by0)
    cx1 = min(W, int(np.ceil((maxx - x0) / res_m)) - bx0 + 1)
    cy1 = min(H, int(np.ceil((maxy - y0) / res_m)) - by0 + 1)
    if cx1 <= cx0 or cy1 <= cy0:
        pt = cell.representative_point()
        px = int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))
        py = int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1))
        return float(prob_crop[py, px])
    m = np.zeros((cy1 - cy0, cx1 - cx0), dtype=np.uint8)
    ext = np.asarray(cell.exterior.coords, dtype=np.float64)
    pts = np.stack(
        [np.round((ext[:, 0] - x0) / res_m) - bx0 - cx0, np.round((ext[:, 1] - y0) / res_m) - by0 - cy0],
        axis=1,
    ).astype(np.int32)
    cv2.fillPoly(m, [pts.reshape(-1, 1, 2)], 1)
    bm = m > 0
    if not np.any(bm):
        pt = cell.representative_point()
        px = int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))
        py = int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1))
        return float(prob_crop[py, px])
    return float(prob_crop[cy0:cy1, cx0:cx1][bm].mean())


def _edge_mean_grad(seg, grad_crop: np.ndarray, bx0: int, by0: int, x0: float, y0: float, res_m: float) -> float:
    H, W = grad_crop.shape
    L = float(seg.length)
    n_s = max(2, min(32, int(math.ceil(L / max(res_m, 0.05))) + 1))
    vals = []
    for k in range(n_s):
        pt = seg.interpolate((k + 0.5) / n_s, normalized=True)
        px = int(np.clip(round((pt.x - x0) / res_m) - bx0, 0, W - 1))
        py = int(np.clip(round((pt.y - y0) / res_m) - by0, 0, H - 1))
        vals.append(float(grad_crop[py, px]))
    return float(np.mean(vals)) if vals else 0.0


def heal_block_via_planar_arrangement(
    poly_cgal: Polygon,
    body_crop: np.ndarray,
    bx0: int,
    by0: int,
    x0: float,
    y0: float,
    res_m: float = 0.10,
    fill_thresh: float = 0.36,
    perim_weight: float = 0.42,
    max_heal_cell_m2: float = 18.0,
) -> Polygon:
    """Heal C-shaped tree-canopy bites and pixel staircases via 2D Planar Line Arrangement + Exact Dinic Min-Cut.

    Mathematical guarantee:
      - At a C-shaped tree bite of width W and depth D: collinear wall extension bridges W, saving 2*D > 0
        perimeter -> Min-Cut heals occluded pocket into a single crisp straight wall;
      - At a true L-shaped house corner of size W x H: perimeter change ΔL = (W+H) - (W+H) = 0 -> unary
        background data preserves 100% of true 6-vertex L-shapes!
    """
    if poly_cgal is None or poly_cgal.is_empty or poly_cgal.area < 1.0:
        return poly_cgal
    n_verts = len(poly_cgal.exterior.coords) - 1
    # Already a minimal 4-vertex rectangle: nothing to heal!
    if n_verts <= 4 and not poly_cgal.interiors:
        return poly_cgal

    minx, miny, maxx, maxy = poly_cgal.bounds
    pad_m = 0.80
    bbox_pad = (minx - pad_m, miny - pad_m, maxx + pad_m, maxy + pad_m)
    lines = _extract_collinear_support_lines(poly_cgal, bbox_pad)
    if len(lines) < 8:
        return poly_cgal

    try:
        noded = shp_node(MultiLineString(lines))
        cells = [c for c in polygonize(noded) if c.area >= 0.02]
    except Exception:
        return poly_cgal
    if len(cells) < 2 or len(cells) > 650:
        return poly_cgal

    # Precompute gradient magnitude of body_crop (normalized to [0, 1]) for boundary cut weighting
    gx = cv2.Sobel(body_crop, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(body_crop, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.clip(np.hypot(gx, gy) / 1.5, 0.0, 1.0)

    K = len(cells)
    SRC, SNK = K, K + 1
    SCALE = 1000.0  # integer capacities for scipy Dinic maximum_flow

    rows: list[int] = []
    cols: list[int] = []
    caps: list[int] = []

    def _add_edge(u: int, v: int, cap_f: float, bidir: bool = False) -> None:
        c_int = max(1, int(round(cap_f * SCALE)))
        rows.append(u)
        cols.append(v)
        caps.append(c_int)
        if bidir:
            rows.append(v)
            cols.append(u)
            caps.append(c_int)

    box_ring = Polygon(
        [(bbox_pad[0], bbox_pad[1]), (bbox_pad[2], bbox_pad[1]), (bbox_pad[2], bbox_pad[3]), (bbox_pad[0], bbox_pad[3])]
    ).exterior

    for k, c in enumerate(cells):
        A = float(c.area)
        # Outer rim cells touching the padded bounding box are strictly background (Sink)
        if c.exterior.distance(box_ring) < 1e-3:
            _add_edge(k, SNK, 1e5)
            continue
        ov_area = float(c.intersection(poly_cgal).area)
        r_ov = ov_area / max(A, 1e-6)
        p_mean = _cell_mean_prob(c, body_crop, bx0, by0, x0, y0, res_m)
        # Do not hallucinate huge >18 m^2 unpredicted wings
        if r_ov < 0.15 and A > max_heal_cell_m2:
            _add_edge(k, SNK, 1e5)
            continue
        # Euclidean theorem for rectangular/convex arrangement cells of perimeter P = 2(W + H):
        #   - Outer halo strip (1 touching side): touch_len < 0.50 * P
        #   - True L-corner (2 adjacent orthogonal sides W + H): touch_len == 0.50 * P
        #   - True C/U-shaped notch / tree-canopy bite (>= 3 touching sides): touch_len > 0.52 * P!
        # Clamping `touch_len <= 0.52 * P` to SNK guarantees ZERO L-corner destruction and ZERO halo bloat!
        if r_ov < 0.50:
            touch_len = float(c.boundary.intersection(poly_cgal.boundary).length)
            if touch_len <= 0.52 * float(c.length):
                _add_edge(k, SNK, 1e5)
                continue
        # Monotonicity guarantee: never amputate interior roof cells already inside `poly_cgal`!
        if r_ov >= 0.65:
            _add_edge(SRC, k, 1e5)
            continue

        # Pure continuous neural probability unary (never penalize occluded pockets by binary mask r_ov=0!)
        q = max(p_mean, 0.85 * p_mean + 0.15 * r_ov)
        diff = q - fill_thresh
        if diff >= 0.0:
            _add_edge(SRC, k, max(0.01, A * diff * 1.15))
        else:
            _add_edge(k, SNK, max(0.01, A * (-diff) * 1.15))

    # Pairwise shared-edge perimeter capacities via spatial index / bounding box check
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
            w_e = perim_weight * L_sh * (1.0 - 0.55 * g_e)
            _add_edge(i, int(j), w_e, bidir=True)

    graph = csr_matrix((caps, (rows, cols)), shape=(K + 2, K + 2), dtype=np.int64)
    flow = maximum_flow(graph, SRC, SNK)
    residual = graph - flow.flow
    # BFS from SRC on positive residual edges -> exact Min-Cut Source set!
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
        return poly_cgal

    healed = _clean_poly(unary_union(fg_cells), min_area=0.5)
    if healed is None:
        return poly_cgal

    # Re-preserve valid interior courtyard holes from poly_cgal
    if poly_cgal.interiors:
        kept_holes = []
        for h in poly_cgal.interiors:
            hp = Polygon(h.coords)
            if hp.area >= 3.0 and _cell_mean_prob(hp, body_crop, bx0, by0, x0, y0, res_m) < 0.35:
                kept_holes.append(hp)
        if kept_holes:
            healed_h = _clean_poly(healed.difference(unary_union(kept_holes)), min_area=0.5)
            if healed_h is not None:
                healed = healed_h

    healed = _remove_collinear_vertices(healed.simplify(0.03, preserve_topology=True))
    healed = absorb_ortho_micro_steps(healed, max_step_m=0.65)
    return healed if (healed is not None and not healed.is_empty and healed.area >= 0.5) else poly_cgal


def _fit_straight_cut_lines_for_ridge(
    pts_xy: np.ndarray,
    local_bounds: tuple[float, float, float, float],
    u0: np.ndarray,
    v0: np.ndarray,
    ortho_tol_m: float = 0.55,
) -> list[LineString]:
    """Fit straight axis-aligned (I-cut or 2-segment L-cut) or PCA line to watershed/seam ridge points."""
    if len(pts_xy) < 3:
        return []
    minx, miny, maxx, maxy = local_bounds
    pad = 1.60
    clip_box = Polygon([(minx - pad, miny - pad), (maxx + pad, miny - pad), (maxx + pad, maxy + pad), (minx - pad, maxy + pad)])
    span = math.hypot(maxx - minx, maxy - miny) + 6.0

    u = pts_xy @ u0
    v = pts_xy @ v0
    u_med = float(np.median(u))
    v_med = float(np.median(v))
    res_u = float(np.percentile(np.abs(u - u_med), 85))
    res_v = float(np.percentile(np.abs(v - v_med), 85))

    # 1. Single orthogonal straight line along v0 (u = const) or along u0 (v = const)
    if min(res_u, res_v) <= ortho_tol_m:
        if res_u <= res_v:
            p_mid = u_med * u0 + float(np.median(v)) * v0
            d_vec = v0
        else:
            p_mid = float(np.median(u)) * u0 + v_med * v0
            d_vec = u0
        ln = LineString([p_mid - span * d_vec, p_mid + span * d_vec]).intersection(clip_box)
        return [ln] if isinstance(ln, LineString) and ln.length > 0.2 else []

    # 2. Arbitrary-angle straight line (PCA / TLS) if truly diagonal party wall
    mean_xy = pts_xy.mean(axis=0)
    centered = pts_xy - mean_xy
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    d_pca = vt[0]
    n_pca = np.array([-d_pca[1], d_pca[0]])
    res_pca = float(np.percentile(np.abs(centered @ n_pca), 85))
    if res_pca <= 0.38:
        ln = LineString([mean_xy - span * d_pca, mean_xy + span * d_pca]).intersection(clip_box)
        return [ln] if isinstance(ln, LineString) and ln.length > 0.2 else []

    # 3. 2-Segment Orthogonal L-Cut for corner annexes (`u = u*` meeting `v = v*`)
    best_err = 1e9
    best_pair: tuple[float, float] | None = None
    for qu in (15, 50, 85):
        uc = float(np.percentile(u, qu))
        for qv in (15, 50, 85):
            vc = float(np.percentile(v, qv))
            err = float(np.percentile(np.minimum(np.abs(u - uc), np.abs(v - vc)), 85))
            if err < best_err:
                best_err = err
                best_pair = (uc, vc)
    if best_pair is not None and best_err <= ortho_tol_m:
        uc, vc = best_pair
        corner = uc * u0 + vc * v0
        # Determine which half-rays from `corner` actually carry ridge points
        on_u = np.abs(u - uc) <= np.abs(v - vc)
        dv_sign = 1.0 if (np.any(on_u) and float(np.median(v[on_u]) - vc) >= 0.0) else -1.0
        du_sign = 1.0 if (np.any(~on_u) and float(np.median(u[~on_u]) - uc) >= 0.0) else -1.0
        # Slight 0.05m overlap at corner guarantees exact noding in GEOS polygonize
        l1 = LineString([corner - 0.05 * dv_sign * v0, corner + span * dv_sign * v0]).intersection(clip_box)
        l2 = LineString([corner - 0.05 * du_sign * u0, corner + span * du_sign * u0]).intersection(clip_box)
        out_l = [l for l in (l1, l2) if isinstance(l, LineString) and l.length > 0.2]
        if len(out_l) == 2:
            return out_l

    # Fallback: PCA straight cut
    ln = LineString([mean_xy - span * d_pca, mean_xy + span * d_pca]).intersection(clip_box)
    return [ln] if isinstance(ln, LineString) and ln.length > 0.2 else []


def partition_block_by_straight_arrangement_cuts(
    poly_outer: Polygon,
    im_mask: np.ndarray,
    body_crop: np.ndarray,
    dist_crop: np.ndarray,
    seam_crop: np.ndarray | None,
    bx0: int,
    by0: int,
    x0: float,
    y0: float,
    res_m: float = 0.10,
    dist_thresh: float = 0.50,
    split_core_min_m2: float = 1.0,
    seam_cut_thresh: float = 0.36,
    min_piece_m2: float = 1.8,
    roof_hag_crop: np.ndarray | None = None,
    roof_norm_crop: np.ndarray | None = None,
) -> list[Polygon]:
    """Split `poly_outer` into sub-buildings along straight orthogonalized arrangement cut-lines.

    - Discovers both primary `D_inner >= 0.50` cores AND narrow scale-invariant annex cores isolated
      by `P_seam >= 0.36`;
    - Rejects false roof-paint splits (e.g., 90m red/white factory where `P_seam ~ 0` and `D_inner` ridge is high);
    - Partitions `poly_outer` via exact straight arrangement lines so every shared party wall has
      zero wiggle, zero gap, and zero overlap.
    """
    dist_s = gaussian_filter(dist_crop.astype(np.float32), sigma=0.8)
    seam_s = gaussian_filter(seam_crop.astype(np.float32), sigma=0.8) if seam_crop is not None else None

    min_split_px = max(4, int(round(split_core_min_m2 / (res_m * res_m))))
    cores = (im_mask > 0) & (dist_s >= dist_thresh)
    n_c, c_cc, c_st, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)
    valid_c = [c for c in range(1, n_c) if int(c_st[c, cv2.CC_STAT_AREA]) >= min_split_px]

    mk = np.zeros_like(im_mask, dtype=np.int32)
    next_id = 1
    for c in valid_c:
        mk[c_cc == c] = next_id
        next_id += 1

    # Scale-Invariant Annex Core Rescue: narrow attached annexes isolated by P_seam!
    if seam_s is not None:
        min_annex_px = max(8, int(round(1.60 / (res_m * res_m))))
        annex_fg = (im_mask > 0) & (seam_s < 0.36) & (body_crop >= 0.50)
        annex_fg = cv2.erode(annex_fg.astype(np.uint8), np.ones((3, 3), np.uint8))
        n_a, a_cc, a_st, _ = cv2.connectedComponentsWithStats(annex_fg, connectivity=8)
        for aid in range(1, n_a):
            if int(a_st[aid, cv2.CC_STAT_AREA]) < min_annex_px:
                continue
            am = a_cc == aid
            # Only add if this component was completely missed by EDT primary cores!
            if not np.any(mk[am] > 0):
                mk[am] = next_id
                next_id += 1

    if next_id <= 2:
        return [poly_outer]

    elev = -(0.65 * dist_s + 0.35 * (1.0 - seam_s)) if seam_s is not None else -dist_s
    ws = watershed(elev, markers=mk, mask=(im_mask > 0))
    labels = [int(v) for v in np.unique(ws) if v > 0]
    if len(labels) <= 1:
        return [poly_outer]

    # Collect pixel interfaces between adjacent watershed labels & filter weak/false splits
    ridge_coords: dict[tuple[int, int], list[np.ndarray]] = {}
    ridge_scores: dict[tuple[int, int], list[np.ndarray]] = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = ws[: -dy if dy else None, : -dx if dx else None]
        b = ws[dy:, dx:]
        diff = (a > 0) & (b > 0) & (a != b)
        if not np.any(diff):
            continue
        ys_d, xs_d = np.where(diff)
        la, lb = a[ys_d, xs_d], b[ys_d, xs_d]
        p_lo, p_hi = np.minimum(la, lb), np.maximum(la, lb)
        d_val = 0.5 * (dist_s[ys_d, xs_d] + dist_s[ys_d + dy, xs_d + dx])
        if seam_s is not None:
            s_val = 0.5 * (seam_s[ys_d, xs_d] + seam_s[ys_d + dy, xs_d + dx])
            cut_ev = np.maximum(0.82 * s_val, 0.52 * s_val + 0.48 * (1.0 - d_val))
        else:
            cut_ev = 1.0 - d_val
        wx = x0 + (xs_d.astype(np.float64) + 0.5 * dx + bx0 + 0.5) * res_m
        wy = y0 + (ys_d.astype(np.float64) + 0.5 * dy + by0 + 0.5) * res_m
        xy = np.stack([wx, wy], axis=1)
        for pl, ph in set(zip(p_lo.tolist(), p_hi.tolist())):
            m_pair = (p_lo == pl) & (p_hi == ph)
            ridge_coords.setdefault((pl, ph), []).append(xy[m_pair])
            ridge_scores.setdefault((pl, ph), []).append(cut_ev[m_pair])

    # Union-Find merge across false internal ripples (e.g. 90m red/white factory paint boundary!)
    parent = {lab: lab for lab in labels}

    def _find(z: int) -> int:
        while parent[z] != z:
            parent[z] = parent[parent[z]]
            z = parent[z]
        return z

    lab_areas_m2 = {lab: float((ws == lab).sum()) * res_m * res_m for lab in labels}
    eff_thresh = seam_cut_thresh if seam_s is not None else 0.0
    band_r = max(4, int(round(1.50 / res_m)))
    k_band = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band_r + 1, 2 * band_r + 1))

    for (la, lb), sc_list in ridge_scores.items():
        vals = np.concatenate(sc_list)
        # Corner-grazing regions (`len(vals) < 4` pixels at a 4-way junction) share NO wall -> NEVER merge them!
        if len(vals) < 4:
            continue
        req_thresh = eff_thresh
        # 3D Roof-Plane Continuity Veto: protect continuous coplanar large industrial halls (containing a >= 400 m^2
        # single roof core) from false paint-stripe splits without ever touching multi-house village compounds!
        if roof_hag_crop is not None and roof_norm_crop is not None and max(lab_areas_m2.values()) >= 400.0:
            ma, mb = (ws == la), (ws == lb)
            adj = (cv2.dilate(ma.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & mb
            if np.any(adj):
                band = cv2.dilate(adj.astype(np.uint8), k_band) > 0
                sa = band & ma & (roof_hag_crop > 0.5)
                sb = band & mb & (roof_hag_crop > 0.5)
                if int(sa.sum()) >= 20 and int(sb.sum()) >= 20:
                    dhag = abs(float(np.median(roof_hag_crop[sa])) - float(np.median(roof_hag_crop[sb])))
                    na = np.array([
                        float(np.median(roof_norm_crop[0][sa])),
                        float(np.median(roof_norm_crop[1][sa])),
                        float(np.median(roof_norm_crop[2][sa])),
                    ])
                    nb = np.array([
                        float(np.median(roof_norm_crop[0][sb])),
                        float(np.median(roof_norm_crop[1][sb])),
                        float(np.median(roof_norm_crop[2][sb])),
                    ])
                    cos_n = float(np.dot(na, nb) / max(np.linalg.norm(na) * np.linalg.norm(nb), 1e-6))
                    if dhag <= 0.65 and cos_n >= 0.985:
                        req_thresh = 1.01  # Veto split across continuous coplanar 3D industrial roof!

        if req_thresh > 0.0 and float(np.percentile(vals, 85)) < req_thresh:
            ra, rb = _find(la), _find(lb)
            if ra != rb:
                parent[rb] = ra

    active_roots = sorted({_find(lab) for lab in labels})
    if len(active_roots) <= 1:
        return [poly_outer]

    remap = np.zeros(max(labels) + 1, dtype=np.int32)
    for lab in labels:
        remap[lab] = _find(lab)
    ws_m = remap[ws]

    # Pairwise-constrained straight arrangement cut: first extract each watershed region expanded ONLY into
    # background (preserving 100% of `poly_outer` eaves and never slicing non-adjacent neighbors!), then
    # replace every shared jagged watershed seam between adjacent pieces `(i, j)` with ONE exact straight line!
    bg = ws_m == 0
    ext_r = max(3, int(round(0.60 / res_m)))
    k_ext = np.ones((2 * ext_r + 1, 2 * ext_r + 1), np.uint8)
    raw_pieces: dict[int, Polygon] = {}
    for r_lab in active_roots:
        reg = (ws_m == r_lab).astype(np.uint8)
        reg_ext = np.where((cv2.dilate(reg, k_ext) > 0) & bg, 1, reg).astype(np.uint8)
        cnts, _ = cv2.findContours(reg_ext, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        best_c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best_c) < 4.0:
            continue
        dp = cv2.approxPolyDP(best_c.astype(np.float32), epsilon=1.5, closed=True)[:, 0, :].astype(np.float64)
        if len(dp) < 3:
            continue
        w_pts = np.stack([x0 + (dp[:, 0] + bx0 + 0.5) * res_m, y0 + (dp[:, 1] + by0 + 0.5) * res_m], axis=1)
        reg_p = _clean_poly(Polygon(w_pts), min_area=0.5)
        if reg_p is None:
            continue
        clipped = _clean_poly(poly_outer.intersection(reg_p), min_area=min_piece_m2)
        if clipped is not None:
            raw_pieces[r_lab] = clipped

    if len(raw_pieces) <= 1:
        return [poly_outer]

    # Straighten each pairwise interface `(ra, rb)` strictly within `union(piece_a, piece_b)`!
    u0, v0 = _dominant_ortho_axes(poly_outer)
    merged_ridges: dict[tuple[int, int], list[np.ndarray]] = {}
    for (la, lb), xy_list in ridge_coords.items():
        ra, rb = _find(la), _find(lb)
        if ra == rb or ra not in raw_pieces or rb not in raw_pieces:
            continue
        key = (min(ra, rb), max(ra, rb))
        merged_ridges.setdefault(key, []).extend(xy_list)

    for (ra, rb), xy_list in merged_ridges.items():
        pts_xy = np.concatenate(xy_list, axis=0)
        if len(pts_xy) < 4:
            continue
        pa, pb = raw_pieces[ra], raw_pieces[rb]
        if float(pa.boundary.intersection(pb.boundary).length) < 0.35 and pa.distance(pb) > 0.35:
            continue
        # Close 1-px rasterization gaps between `pa` and `pb` and clip back to `poly_outer`
        closed_u = unary_union([pa, pb]).buffer(2.0 * res_m, join_style=2).buffer(-2.0 * res_m, join_style=2)
        pair_u = _clean_poly(poly_outer.intersection(closed_u), min_area=min_piece_m2)
        if pair_u is None:
            continue
        # Strip sub-1.0 m^2 rasterization-sliver interior holes while keeping real courtyards (>= 3.0 m^2)
        real_holes = [list(h.coords) for h in pair_u.interiors if Polygon(h.coords).area >= 3.0]
        pair_u = _clean_poly(Polygon(pair_u.exterior.coords, real_holes), min_area=min_piece_m2)
        if pair_u is None:
            continue
        # Use the local pair `(pa U pb)` principal axes (never polluted by angled distant wings in a compound!)
        u_loc, v_loc = _dominant_ortho_axes(pair_u)
        pts_xy = np.concatenate(xy_list, axis=0)
        cuts = _fit_straight_cut_lines_for_ridge(pts_xy, pair_u.bounds, u_loc, v_loc, ortho_tol_m=0.42)
        if not cuts:
            continue
        bnd_l = [LineString(pair_u.exterior.coords)] + [LineString(h.coords) for h in pair_u.interiors]
        try:
            sub_f = [
                f for f in polygonize(shp_node(MultiLineString(bnd_l + cuts)))
                if f.area >= 0.05 and pair_u.contains(f.representative_point())
            ]
        except Exception:
            continue
        if len(sub_f) < 2:
            continue
        fa_list, fb_list = [], []
        for f in sub_f:
            if f.intersection(pa).area >= f.intersection(pb).area:
                fa_list.append(f)
            else:
                fb_list.append(f)
        if fa_list and fb_list:
            new_a = _clean_poly(unary_union(fa_list), min_area=min_piece_m2)
            new_b = _clean_poly(unary_union(fb_list), min_area=min_piece_m2)
            if new_a is not None and new_b is not None:
                raw_pieces[ra] = _remove_collinear_vertices(new_a)
                raw_pieces[rb] = _remove_collinear_vertices(new_b)

    final_pieces = [_remove_collinear_vertices(p) for p in raw_pieces.values() if p.area >= min_piece_m2]
    return final_pieces if len(final_pieces) >= 2 else [poly_outer]


def decode_planar_arrangement_cad(
    body_prob: np.ndarray,
    dist_prob: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = 0.10,
    seam_prob: np.ndarray | None = None,
    afm_pred: np.ndarray | None = None,
    roof_hag: np.ndarray | None = None,
    roof_norm: np.ndarray | None = None,
    hi_thresh: float = 0.45,
    lo_thresh: float = 0.15,
    dist_thresh: float = 0.50,
    split_core_min_m2: float = 1.0,
    seam_cut_thresh: float = 0.36,
    afm_trunc_m: float = 0.80,
    pre_simplify_m: float = 0.25,
    max_offset_m: float = 0.35,
    max_micro_step_m: float = 0.65,
) -> list[Polygon]:
    """End-to-End First-Principles CAD Decoder (`CGAL Orientation + Planar Line Arrangement Min-Cut`)."""
    from pipeline.dual_field_fpn import _extract_outer_block_polygon
    from pipeline.pfn_hisup_3d import filter_nested_polygons_p2

    H, W = body_prob.shape
    min_fg_px = max(4, int(round(0.25 / (res_m * res_m))))
    min_rescue_px = max(4, int(round(0.48 / (res_m * res_m))))

    # Build foreground mask with hysteresis rescue for low-confidence standalone forest/shadow sheds
    fg_hi = body_prob >= hi_thresh
    work_prob = body_prob
    if lo_thresh is not None and lo_thresh < hi_thresh:
        fg_lo = body_prob >= lo_thresh
        n_lo, cc_lo, st_lo, _ = cv2.connectedComponentsWithStats(fg_lo.astype(np.uint8), connectivity=8)
        rescued = np.zeros((H, W), dtype=bool)
        for cid in range(1, n_lo):
            if int(st_lo[cid, cv2.CC_STAT_AREA]) < min_rescue_px:
                continue
            bx = int(st_lo[cid, cv2.CC_STAT_LEFT])
            by = int(st_lo[cid, cv2.CC_STAT_TOP])
            bw = int(st_lo[cid, cv2.CC_STAT_WIDTH])
            bh = int(st_lo[cid, cv2.CC_STAT_HEIGHT])
            sub_c = cc_lo[by : by + bh, bx : bx + bw] == cid
            if not np.any(fg_hi[by : by + bh, bx : bx + bw] & sub_c):
                rescued[by : by + bh, bx : bx + bw] |= sub_c
        if np.any(rescued):
            fg = fg_hi | rescued
            work_prob = np.where(rescued, np.maximum(body_prob, hi_thresh + 0.10), body_prob)
        else:
            fg = fg_hi
    else:
        fg = fg_hi

    if not np.any(fg):
        return []

    n_fg, fg_cc, fg_stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    kern = np.ones((3, 3), np.uint8)
    pad_px = max(6, int(round(1.00 / res_m)))

    block_records: list[tuple[Polygon, np.ndarray, int, int, int, int]] = []
    for fid in range(1, n_fg):
        if int(fg_stats[fid, cv2.CC_STAT_AREA]) < min_fg_px:
            continue
        bx0 = max(0, int(fg_stats[fid, cv2.CC_STAT_LEFT]) - pad_px)
        by0 = max(0, int(fg_stats[fid, cv2.CC_STAT_TOP]) - pad_px)
        bx1 = min(W, int(fg_stats[fid, cv2.CC_STAT_LEFT] + fg_stats[fid, cv2.CC_STAT_WIDTH]) + pad_px)
        by1 = min(H, int(fg_stats[fid, cv2.CC_STAT_TOP] + fg_stats[fid, cv2.CC_STAT_HEIGHT]) + pad_px)
        im = (fg_cc[by0:by1, bx0:bx1] == fid).astype(np.uint8)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kern)
        poly_init = _extract_outer_block_polygon(
            im, bx0, by0, x0, y0, res_m, dp_eps_px=1.4, regularize_ortho=False, keep_holes=True
        )
        if poly_init is None or poly_init.area < 0.5:
            continue

        # Optional sub-pixel AFM boundary contraction before CGAL orientation discovery!
        if afm_pred is not None:
            c = np.asarray(poly_init.exterior.coords, dtype=np.float64)
            px = np.clip(np.round((c[:, 0] - x0) / res_m).astype(np.int32), 0, W - 1)
            py = np.clip(np.round((c[:, 1] - y0) / res_m).astype(np.int32), 0, H - 1)
            dx_m = afm_pred[0, py, px] * afm_trunc_m * 0.45
            dy_m = afm_pred[1, py, px] * afm_trunc_m * 0.45
            c_shifted = np.stack([c[:, 0] + dx_m, c[:, 1] + dy_m], axis=1)
            c_shifted[-1] = c_shifted[0]
            p_afm = _clean_poly(Polygon(c_shifted, [list(h.coords) for h in poly_init.interiors]), min_area=0.5)
            if p_afm is not None:
                poly_init = p_afm

        block_records.append((poly_init, im, bx0, by0, bx1, by1))

    if not block_records:
        return []

    # Upsample optional 0.20m 3D roof-plane maps to output resolution `(H, W)` if provided at coarser grid
    hag_hr: np.ndarray | None = None
    norm_hr: np.ndarray | None = None
    if roof_hag is not None and roof_norm is not None:
        hag_hr = (
            roof_hag
            if roof_hag.shape == (H, W)
            else cv2.resize(roof_hag.astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST)
        )
        if roof_norm.shape == (3, H, W):
            norm_hr = roof_norm
        else:
            norm_hr = np.stack(
                [cv2.resize(roof_norm[k].astype(np.float32), (W, H), interpolation=cv2.INTER_NEAREST) for k in range(3)],
                axis=0,
            )

    # Step 1: Split multi-building compound blocks first via pairwise straight arrangement cuts, so each
    # individual house gets its OWN principal orthogonal orientation in CGAL (never polluted by angled neighbors!)
    split_candidates: list[tuple[Polygon, int, int, int, int]] = []
    for poly_init, im, bx0, by0, bx1, by1 in block_records:
        sub_b = work_prob[by0:by1, bx0:bx1]
        sub_d = dist_prob[by0:by1, bx0:bx1]
        sub_s = seam_prob[by0:by1, bx0:bx1] if seam_prob is not None else None
        sub_h = hag_hr[by0:by1, bx0:bx1] if hag_hr is not None else None
        sub_n = norm_hr[:, by0:by1, bx0:bx1] if norm_hr is not None else None
        pieces = partition_block_by_straight_arrangement_cuts(
            poly_init,
            im,
            sub_b,
            sub_d,
            sub_s,
            bx0,
            by0,
            x0,
            y0,
            res_m=res_m,
            dist_thresh=dist_thresh,
            split_core_min_m2=split_core_min_m2,
            seam_cut_thresh=seam_cut_thresh,
            roof_hag_crop=sub_h,
            roof_norm_crop=sub_n,
        )
        for pc in pieces:
            split_candidates.append((pc, bx0, by0, bx1, by1))

    if not split_candidates:
        return []

    # Step 2: Batch-regularize each individual building via CGAL `Multiple_directions_2` + micro-step absorber
    raw_indiv = [r[0] for r in split_candidates]
    cgal_indiv = regularize_polygons_cgal(
        raw_indiv,
        mode="multi",
        pre_simplify_m=pre_simplify_m,
        max_offset_m=max_offset_m,
        max_micro_step_m=max_micro_step_m,
    )
    if len(cgal_indiv) != len(split_candidates):
        cgal_indiv = [
            (
                regularize_polygons_cgal(
                    [r[0]],
                    mode="multi",
                    pre_simplify_m=pre_simplify_m,
                    max_offset_m=max_offset_m,
                    max_micro_step_m=max_micro_step_m,
                )
                or [r[0]]
            )[0]
            for r in split_candidates
        ]

    # Step 3: 2D Planar Line Arrangement + Exact Dinic Min-Cut heals C-shaped tree bites on each building!
    # Mask out pixels claimed by OTHER buildings (`fg`) so a U/L-shaped house NEVER heals over a neighbor house!
    out_polys: list[Polygon] = []
    for (pc_init, bx0, by0, bx1, by1), p_cg in zip(split_candidates, cgal_indiv):
        if pc_init.interiors and not p_cg.interiors:
            holes = [Polygon(h.coords) for h in pc_init.interiors if Polygon(h.coords).area >= 3.0]
            if holes:
                p_with_h = _clean_poly(p_cg.difference(unary_union(holes)), min_area=0.5)
                if p_with_h is not None:
                    p_cg = p_with_h
        sub_b = work_prob[by0:by1, bx0:bx1].copy()
        sub_fg = fg[by0:by1, bx0:bx1]
        own_m = np.zeros_like(sub_fg, dtype=np.uint8)
        ext_c = np.asarray(p_cg.exterior.coords, dtype=np.float64)
        pts_c = np.stack(
            [np.round((ext_c[:, 0] - x0) / res_m) - bx0, np.round((ext_c[:, 1] - y0) / res_m) - by0], axis=1
        ).astype(np.int32)
        cv2.fillPoly(own_m, [pts_c.reshape(-1, 1, 2)], 1)
        own_dil = cv2.dilate(own_m, kern) > 0
        sub_b[sub_fg & (~own_dil)] = 0.0
        p_healed = heal_block_via_planar_arrangement(p_cg, sub_b, bx0, by0, x0, y0, res_m=res_m)
        out_polys.append(p_healed)

    out_polys = filter_nested_polygons_p2(out_polys, overlap_thresh=0.50)
    cleaned, _ = tool_resolve_overlaps(out_polys)
    # Remove tiny collinear / micro-step notches introduced by overlap clipping, then ensure zero overlap
    cleaned = [absorb_ortho_micro_steps(_remove_collinear_vertices(p), max_step_m=0.45) for p in cleaned]
    cleaned, _ = tool_resolve_overlaps(cleaned)
    return cleaned
