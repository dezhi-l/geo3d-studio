"""Upstream Building Instance Refinement:
1. Eave-1m Foliage Pre-Cleaning (`clean_eave_foliage_1m`):
   Removes high-scattering overhanging foliage ONLY within the outer 1.0m eave buffer of each
   building footprint — strictly protecting 100% of interior roof points (no holes in white/green
   corrugated metal roofs).
2. Joint Instance Splitting (`split_connected_buildings`):
   Combines three complementary geometric cues:
     (a) 3D height-tier connected components (vertical step >= 2.2m splits tiers, sloped roofs stay intact);
     (b) 2D narrow-neck opening + Voronoi reassignment (breaks narrow <= 1.2m bridges between touching houses);
     (c) Axial roof-normal orientation clustering (mod 180 deg: opposing slopes of the SAME gable roof
         share the same axial angle and stay intact, while touching perpendicular-ridge neighbors split!).
"""
from __future__ import annotations

import cv2
import numpy as np
import pgeof
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely.geometry import Polygon

from .graph_components import connected_components_torch


def _compute_local_pgeof(xyz: np.ndarray, k: int = 16) -> np.ndarray:
    """Compute offset-subtracted local pgeof features (11 dims) for a building point cloud."""
    origin = xyz.min(axis=0)
    pos = (xyz - origin).astype(np.float32)
    N = len(pos)
    k_use = min(k, N)
    _, nn = cKDTree(pos).query(pos, k=k_use, workers=-1)
    nn_flat = np.ascontiguousarray(nn.ravel().astype(np.uint32))
    nn_ptr = np.ascontiguousarray(np.arange(N + 1, dtype=np.uint32) * k_use)
    return np.nan_to_num(
        pgeof.compute_features(np.ascontiguousarray(pos), nn_flat, nn_ptr, k_min=5, verbose=False),
        0.0,
    ).astype(np.float32)


def clean_eave_foliage_1m(
    xyz: np.ndarray,
    footprint: Polygon | None = None,
    eave_band_m: float = 1.0,
    scat_thresh: float = 0.35,
    plan_thresh: float = 0.25,
    min_keep: int = 30,
) -> np.ndarray:
    """Remove high-scattering foliage ONLY within the outer `eave_band_m` (1.0m) buffer of a building.

    Interior roof points (strictly inside `footprint.buffer(-eave_band_m)`) are NEVER dropped.
    """
    if len(xyz) < min_keep:
        return xyz

    gf = _compute_local_pgeof(xyz)
    plan, scat = gf[:, 1], gf[:, 2]
    is_foliage = (scat >= scat_thresh) & (plan <= plan_thresh)

    if footprint is not None and not footprint.is_empty:
        inner = footprint.buffer(-eave_band_m)
        if not inner.is_empty and inner.area > 1.0:
            in_interior = contains_xy(inner, xyz[:, 0], xyz[:, 1])
            drop = (~in_interior) & is_foliage
        else:
            # Very narrow building (< 2m wide): only drop extreme volumetric foliage
            drop = (scat >= max(scat_thresh + 0.10, 0.45)) & (plan <= 0.18)
    else:
        # Fallback without polygon: use convex-hull-like 2D distance from boundary on 0.25m raster
        drop = is_foliage & _outer_band_mask_2d(xyz[:, :2], band_m=eave_band_m)

    keep = ~drop
    return xyz[keep] if int(keep.sum()) >= min_keep else xyz


def _outer_band_mask_2d(xy: np.ndarray, band_m: float = 1.0, res: float = 0.25) -> np.ndarray:
    x0, y0 = xy.min(axis=0) - 1.0
    W = int(np.ceil((xy[:, 0].max() - x0) / res)) + 4
    H = int(np.ceil((xy[:, 1].max() - y0) / res)) + 4
    px = np.clip(np.floor((xy[:, 0] - x0) / res).astype(np.int32), 0, W - 1)
    py = np.clip(np.floor((xy[:, 1] - y0) / res).astype(np.int32), 0, H - 1)
    m = np.zeros((H, W), dtype=np.uint8)
    m[py, px] = 1
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    dist_m = cv2.distanceTransform(m, cv2.DIST_L2, 5) * res
    return dist_m[py, px] <= band_m


def filter_roof_surface(xyz: np.ndarray, nz_min: float = 0.45, min_keep: int = 30) -> np.ndarray:
    """Keep roof surface points (|nz| >= nz_min) without percentile-Z truncation (safe on steep hillsides)."""
    if len(xyz) < min_keep:
        return xyz
    gf = _compute_local_pgeof(xyz)
    nz = np.abs(gf[:, 6])
    m = nz >= nz_min
    return xyz[m] if int(m.sum()) >= min_keep else xyz


def split_roof_tiers_3d(xyz_roof: np.ndarray, r_3d: float = 2.2, min_pts: int = 30) -> list[np.ndarray]:
    """Split roof cloud into 3D connected height tiers (sloped roofs stay intact, vertical steps >= r_3d split)."""
    if len(xyz_roof) < min_pts:
        return [xyz_roof]
    loc = xyz_roof - xyz_roof.min(axis=0)
    pairs = cKDTree(loc).query_pairs(r=r_3d, output_type="ndarray")
    if len(pairs) == 0:
        return [xyz_roof]
    _, labels = connected_components_torch(len(xyz_roof), pairs[:, 0], pairs[:, 1])
    vals, cnts = np.unique(labels, return_counts=True)
    tiers = [xyz_roof[labels == v] for v in vals[np.argsort(-cnts)] if cnts[v] >= min_pts]
    if not tiers:
        return [xyz_roof]
    tiers.sort(key=lambda pts: float(np.median(pts[:, 2])))
    return tiers


def split_narrow_neck_2d(
    xyz: np.ndarray,
    neck_erode_m: float = 0.75,
    grid_res: float = 0.25,
    min_core_m2: float = 8.0,
    min_pts: int = 30,
) -> list[np.ndarray]:
    """Split adjacent buildings joined only by a narrow <= 2*neck_erode_m bridge via 2D erosion + Voronoi."""
    if len(xyz) < min_pts * 2:
        return [xyz]
    xy = xyz[:, :2]
    x0, y0 = xy.min(axis=0) - 1.0
    W = int(np.ceil((xy[:, 0].max() - x0) / grid_res)) + 4
    H = int(np.ceil((xy[:, 1].max() - y0) / grid_res)) + 4
    px = np.clip(np.floor((xy[:, 0] - x0) / grid_res).astype(np.int32), 0, W - 1)
    py = np.clip(np.floor((xy[:, 1] - y0) / grid_res).astype(np.int32), 0, H - 1)

    mask = np.zeros((H, W), dtype=np.uint8)
    mask[py, px] = 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

    r_px = max(1, int(round(neck_erode_m / grid_res)))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
    eroded = cv2.erode(mask, ker)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(eroded, connectivity=8)

    valid_cids = [cid for cid in range(1, n_cc) if stats[cid, cv2.CC_STAT_AREA] * (grid_res * grid_res) >= min_core_m2]
    if len(valid_cids) <= 1:
        return [xyz]

    # Voronoi-assign every point to its nearest surviving eroded core
    core_pts, core_lbl = [], []
    for new_id, cid in enumerate(valid_cids):
        cy, cx = np.where(cc == cid)
        core_pts.append(np.stack([cx, cy], axis=1).astype(np.float32))
        core_lbl.append(np.full(len(cx), new_id, dtype=np.int32))
    tree = cKDTree(np.vstack(core_pts))
    lbl_all = np.concatenate(core_lbl)
    _, ni = tree.query(np.stack([px, py], axis=1).astype(np.float32), workers=-1)
    pt_lbl = lbl_all[ni]

    parts = [xyz[pt_lbl == k] for k in range(len(valid_cids)) if int((pt_lbl == k).sum()) >= min_pts]
    return parts if len(parts) > 1 else [xyz]


def split_by_roof_normal_orientation(
    xyz: np.ndarray,
    angle_diff_deg: float = 35.0,
    min_part_pts: int = 40,
) -> list[np.ndarray]:
    """Split equal-height touching pitched buildings whose roof ridge orientations differ by >= angle_diff_deg.

    Uses axial horizontal normal orientation `atan2(ny, nx) mod 180 deg` so opposing slopes of the
    SAME double-pitched gable roof share the EXACT SAME peak and are never split!
    """
    if len(xyz) < min_part_pts * 2:
        return [xyz]
    gf = _compute_local_pgeof(xyz)
    nx, ny, nz = gf[:, 4], gf[:, 5], np.abs(gf[:, 6])
    horiz = np.hypot(nx, ny)
    # Strictly pitched roof faces (tilt ~26..65 deg); never trigger on flat/gently-sloped commercial or factory roofs
    m_slope = (nz >= 0.42) & (nz <= 0.90) & (horiz >= 0.40)
    if int(m_slope.sum()) < min_part_pts * 2 or float(m_slope.mean()) < 0.55:
        return [xyz]

    # Axial angle in [0, 180): opposing slopes of one gable roof have identical axial angle!
    ang_deg = np.degrees(np.arctan2(ny[m_slope], nx[m_slope])) % 180.0
    hist, _ = np.histogram(ang_deg, bins=90, range=(0.0, 180.0))  # 2-deg bins
    ext = np.concatenate([hist[-6:], hist, hist[:6]]).astype(np.float64)
    sm = gaussian_filter1d(ext, sigma=2.0)[6:-6]

    min_pk = max(15.0, 0.22 * float(sm.max()))
    peaks = []
    for i in range(90):
        if sm[i] >= min_pk and sm[i] >= sm[(i - 1) % 90] and sm[i] >= sm[(i + 1) % 90]:
            peaks.append((float(sm[i]), i * 2.0 + 1.0))
    peaks.sort(reverse=True)

    kept_ang: list[float] = []
    for _, a in peaks:
        if all(min(abs(a - ka), 180.0 - abs(a - ka)) >= angle_diff_deg for ka in kept_ang):
            kept_ang.append(a)
    if len(kept_ang) <= 1:
        return [xyz]

    # Assign sloped points to nearest orientation peak, then Voronoi-propagate in XY to flat/ridge points
    s_idx = np.flatnonzero(m_slope)
    diffs = np.stack([np.minimum(np.abs(ang_deg - ka), 180.0 - np.abs(ang_deg - ka)) for ka in kept_ang], axis=1)
    s_lbl = diffs.argmin(axis=1)

    # Verify each orientation group forms a spatially coherent cluster (prevents splitting hipped roofs!)
    xy = xyz[:, :2]
    xy_s = xy[s_idx]
    valid_groups = []
    for gi in range(len(kept_ang)):
        mg = s_lbl == gi
        if int(mg.sum()) < min_part_pts:
            continue
        valid_groups.append(gi)
    if len(valid_groups) <= 1:
        return [xyz]

    # Check spatial separation between orientation centroids (if centroids coincide < 2.5m, it's a single hipped roof!)
    cents = [xy_s[s_lbl == gi].mean(axis=0) for gi in valid_groups]
    if max(float(np.linalg.norm(c1 - c2)) for i, c1 in enumerate(cents) for c2 in cents[i + 1 :]) < 2.5:
        return [xyz]

    tree = cKDTree(xy_s)
    _, ni = tree.query(xy, workers=-1)
    pt_lbl = s_lbl[ni]

    parts = [xyz[pt_lbl == gi] for gi in valid_groups if int((pt_lbl == gi).sum()) >= min_part_pts]
    if len(parts) <= 1:
        return [xyz]

    # Spatial contiguity guard: reject Swiss-cheese / leopard-spot shredding!
    # Every real split building must form ONE cohesive 2D connected component (>= 85% of its pixels).
    x0, y0 = xy.min(axis=0) - 1.0
    res = 0.5
    W = int(np.ceil((xy[:, 0].max() - x0) / res)) + 4
    H = int(np.ceil((xy[:, 1].max() - y0) / res)) + 4
    ker = np.ones((3, 3), np.uint8)
    for part in parts:
        px = np.clip(np.floor((part[:, 0] - x0) / res).astype(np.int32), 0, W - 1)
        py = np.clip(np.floor((part[:, 1] - y0) / res).astype(np.int32), 0, H - 1)
        m = np.zeros((H, W), dtype=np.uint8)
        m[py, px] = 1
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
        n_cc, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if n_cc <= 1:
            return [xyz]
        areas = stats[1:, cv2.CC_STAT_AREA]
        if float(areas.max()) / max(float(areas.sum()), 1.0) < 0.85:
            return [xyz]

    return parts


def split_connected_buildings(
    xyz: np.ndarray,
    footprint: Polygon | None = None,
    eave_band_m: float = 1.0,
    r_3d: float = 2.2,
    neck_erode_m: float = 0.75,
    min_pts: int = 30,
) -> list[np.ndarray]:
    """Full upstream clean + joint building splitting:
    1. Outer 1.0m eave foliage cleaning (protects interior roof);
    2. Roof surface extraction (|nz| >= 0.45);
    3. 3D height-tier split -> 2D narrow-neck split -> roof-normal orientation split.
    """
    pts_clean = clean_eave_foliage_1m(xyz, footprint=footprint, eave_band_m=eave_band_m, min_keep=min_pts)
    pts_roof = filter_roof_surface(pts_clean, nz_min=0.45, min_keep=min_pts)

    out: list[np.ndarray] = []
    for tier in split_roof_tiers_3d(pts_roof, r_3d=r_3d, min_pts=min_pts):
        for neck_part in split_narrow_neck_2d(tier, neck_erode_m=neck_erode_m, min_pts=min_pts):
            for orient_part in split_by_roof_normal_orientation(neck_part, min_part_pts=max(min_pts, 40)):
                if len(orient_part) >= min_pts:
                    out.append(orient_part)
    return out if out else [pts_roof]
