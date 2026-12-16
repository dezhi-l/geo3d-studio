"""Pass-1.5 fine segmentation: per-voxel TIN HAG -> HAG-aware Cut-Pursuit re-partition -> fresh 9+4 features.

Why: Pass-0 superpoints are built before any terrain knowledge (RGB + geometry only), so a single
superpoint can straddle roof edge + ground, wall foot + ground, or tree crown + low roof. Its single
label then causes both misses (漏分) and false positives (误分). After Pass-1 we know the terrain, so:
  1. evaluate the Delaunay TIN DTM at every voxel  -> voxel-level HAG (not superpoint-mean HAG)
  2. re-run Cut-Pursuit on [pure geometry + log1p(HAG)]  -> superpoints break at height jumps
  3. recompute the minimal 9-d node / 4-d edge features on the new partition (HAG now per-voxel mean)
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from .config import PROFILE_1TO500
from .tin_hag import run_cp


def tin_dtm_vertices(sp_pos: np.ndarray, p_gnd: np.ndarray, gnd_clean: np.ndarray, grid_m: float = 2.0):
    """Confidence-weighted 2m ground vertices (same as delaunay_tin_hag) -> (xy (M,2), z (M,))."""
    gi = np.where(gnd_clean)[0]
    if len(gi) < 4:
        return None
    gxy, gz, gw = sp_pos[gi, :2], sp_pos[gi, 2], (p_gnd[gi] ** 2).astype(np.float64) + 1e-9
    key = np.floor(gxy[:, 0] / grid_m).astype(np.int64) * 1000000 + np.floor(gxy[:, 1] / grid_m).astype(np.int64)
    _, inv = np.unique(key, return_inverse=True)
    M = int(inv.max()) + 1
    ws = np.bincount(inv, weights=gw, minlength=M)
    ux = np.bincount(inv, weights=gxy[:, 0] * gw, minlength=M) / ws
    uy = np.bincount(inv, weights=gxy[:, 1] * gw, minlength=M) / ws
    uz = np.bincount(inv, weights=gz * gw, minlength=M) / ws
    return (np.stack([ux, uy], 1), uz) if M >= 4 else None


def voxel_hag(vox_pos: np.ndarray, verts) -> np.ndarray:
    """Evaluate TIN DTM at every voxel (nearest-vertex fallback outside the hull)."""
    if verts is None:
        return np.zeros(len(vox_pos), np.float32)
    vxy, vz = verts
    dtm = LinearNDInterpolator(vxy, vz)(vox_pos[:, :2])
    bad = ~np.isfinite(dtm)
    if bad.any():
        _, ni = cKDTree(vxy).query(vox_pos[bad, :2], workers=-1)
        dtm[bad] = vz[ni]
    return np.maximum(0.0, vox_pos[:, 2] - dtm).astype(np.float32)


def repartition_with_hag(
    vox_pos: np.ndarray,
    gf8: np.ndarray,
    hag: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    cfg: dict = PROFILE_1TO500,
    hag_w: float = 1.0,
    vox_sem: np.ndarray | None = None,
    sem_w: float = 0.35,
) -> tuple[np.ndarray, int]:
    """HAG-aware (+ optional EZ-SP-style Z-buffer semantic) L0 Cut-Pursuit.

    `log1p(HAG)` breaks height jumps (wall foot / low roof vs ground). When `vox_sem` (e.g.
    L2-normalized top-8 Z-buffer DINOv3 PCA channels, strictly zero for occluded voxels) is provided,
    superpoints also break cleanly along equal-height roof-vs-bush semantic boundaries.
    """
    eu, ev, ew = edges
    cols = [
        gf8[:, 0], gf8[:, 1], gf8[:, 2], gf8[:, 3], gf8[:, 6], gf8[:, 7],
        hag_w * np.log1p(hag),
    ]
    if vox_sem is not None and vox_sem.size > 0:
        # Normalize semantic vectors to unit L2 norm (keeping occluded zero vectors strictly 0)
        norms = np.linalg.norm(vox_sem, axis=1, keepdims=True)
        sem_n = np.where(norms > 1e-6, vox_sem / np.maximum(norms, 1e-6), 0.0).astype(np.float32)
        cols.append(sem_w * sem_n)
    feat = np.column_stack(cols).astype(np.float32)
    return run_cp(vox_pos, feat, eu, ev, ew, reg=cfg["cp_reg"], sw=cfg["cp_sw"], min_comp=cfg["cp_min_comp"])


def features_9p4(
    vox_pos: np.ndarray,
    gf8: np.ndarray,
    hag: np.ndarray,
    sp: np.ndarray,
    S: int,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    vox_s: float = 0.25,
) -> dict:
    """Minimal 9-d node (6 geom + log area + log z_span + log1p(mean voxel HAG)) and 4-d edge features."""
    sz = np.bincount(sp, minlength=S).astype(np.float32)
    inv_sz = 1.0 / np.maximum(sz, 1.0)
    mean = lambda w: np.bincount(sp, weights=w, minlength=S) * inv_sz
    sp_pos = np.stack([mean(vox_pos[:, a]) for a in range(3)], 1).astype(np.float32)
    g = np.stack([mean(gf8[:, c]) for c in range(8)], 1).astype(np.float32)
    zmin = np.full(S, np.inf, np.float32); zmax = np.full(S, -np.inf, np.float32)
    np.minimum.at(zmin, sp, vox_pos[:, 2]); np.maximum.at(zmax, sp, vox_pos[:, 2])
    sp_hag = mean(hag).astype(np.float32)

    x = np.column_stack([
        g[:, 0], g[:, 1], g[:, 2], g[:, 3], g[:, 6], g[:, 7],
        np.log1p(sz * vox_s * vox_s), np.log1p(zmax - zmin), np.log1p(sp_hag),
    ]).astype(np.float32)

    eu, ev, _ = edges
    su, sv = sp[eu], sp[ev]
    m = su != sv
    a, b = np.minimum(su[m], sv[m]).astype(np.int64), np.maximum(su[m], sv[m]).astype(np.int64)
    k = np.unique(a * S + b)
    a, b = k // S, k % S
    src, dst = np.concatenate([a, b]), np.concatenate([b, a])
    d = sp_pos[dst] - sp_pos[src]
    dist = np.linalg.norm(d, axis=1)
    nu, nv = g[src, 4:7], g[dst, 4:7]
    e4 = np.column_stack([
        d[:, 2] / np.maximum(dist, 1e-4),
        np.log1p(dist),
        np.abs((nu * nv).sum(1)),
        np.abs(g[dst, 1] - g[src, 1]),
    ]).astype(np.float32)
    e5 = np.column_stack([
        e4,
        np.abs(g[dst, 2] - g[src, 2]),  # |scat_v - scat_u|: zero-param contrast between planar roof & volumetric tree
    ]).astype(np.float32)
    return dict(x9=x, edge_index=np.stack([src, dst]), ea4=e4, ea5=e5, sp_pos=sp_pos, sz=sz, hag_sp=sp_hag, sp=sp, n_sp=S)


def refine_graph(
    g: dict,
    p1_probs: np.ndarray,
    gnd_clean: np.ndarray,
    cfg: dict = PROFILE_1TO500,
    vox_sem: np.ndarray | None = None,
    sem_w: float = 0.35,
) -> dict:
    """Full Pass-1.5: needs a graph built with keep_voxel_map=True."""
    verts = tin_dtm_vertices(g["sp_pos"].numpy(), p1_probs[:, 0], gnd_clean)
    hag = voxel_hag(g["vox_pos"], verts)
    sp, S = repartition_with_hag(
        g["vox_pos"], g["vox_gf8"], hag, g["vox_edges"], cfg, vox_sem=vox_sem, sem_w=sem_w
    )
    out = features_9p4(g["vox_pos"], g["vox_gf8"], hag, sp, S, g["vox_edges"], cfg["vox_s"])
    out["vox_hag"] = hag
    return out


def build_valid_gt_mask(gt_body: np.ndarray, margin_px: int = 300) -> np.ndarray:
    """Build valid GT coverage mask from labeled buildings (convex hull + small margin) so
    unlabeled city blocks outside survey coverage are marked ignore (-1) instead of fake negatives!
    """
    pts_y, pts_x = np.where(gt_body > 0)
    if len(pts_x) < 10:
        return np.ones(gt_body.shape, dtype=bool)
    # Downsample boundary for ultra-fast convex hull
    step = max(1, len(pts_x) // 50_000)
    pts = np.stack([pts_x[::step], pts_y[::step]], axis=1).astype(np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros(gt_body.shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 1)
    if margin_px > 0:
        # Erode slightly? No — shrink by 0, keep exact hull; unlabeled blocks outside hull stay 0!
        pass
    return mask > 0


def label_refined_superpoints(
    sp: np.ndarray,
    S: int,
    vox_gf8: np.ndarray,
    vox_hag: np.ndarray,
    vox_gt_b: np.ndarray,
    vox_gt_e: np.ndarray,
    vox_valid_gt: np.ndarray | None = None,
) -> np.ndarray:
    """Assign official DALES-8 training labels (0=gnd, 1=veg, 7=bldg, -1=ignore) on HAG-refined superpoints.

    GT hygiene built in:
      1. Superpoints outside `vox_valid_gt` (unlabeled city blocks) are strictly ignored (-1);
      2. High-scattering overhanging tree crowns inside 2D roof footprints are ignored (-1) instead
         of forcing the model to learn foliage geometry as 7_building;
      3. Low ruins/patios (< 1.0m roof HAG) remain ignored (-1).
    """
    sz = np.maximum(np.bincount(sp, minlength=S).astype(np.float32), 1.0)
    mean = lambda w: np.bincount(sp, weights=w, minlength=S) / sz

    sp_gb = mean(vox_gt_b.astype(np.float32))
    sp_ge = mean(vox_gt_e.astype(np.float32))
    sp_hag = mean(vox_hag.astype(np.float32))
    sp_plan = mean(vox_gf8[:, 1])
    sp_scat = mean(vox_gf8[:, 2])
    sp_vert = mean(vox_gf8[:, 3])
    sp_nz = mean(vox_gf8[:, 6])

    y = np.full(S, -1, dtype=np.int64)
    m_gnd = (sp_gb <= 0.05) & (sp_ge <= 0.10) & (sp_hag <= 0.6) & (sp_nz >= 0.60)
    y[m_gnd] = 0
    m_veg = (sp_gb <= 0.05) & (sp_ge <= 0.10) & (~m_gnd)
    y[m_veg] = 1

    # Pure-3D overhanging foliage guard inside 2D roof footprints
    m_overhang_tree = (sp_gb >= 0.30) & (sp_scat >= 0.38) & (sp_plan <= 0.22)

    m_roof = (sp_gb >= 0.55) & (sp_hag >= 1.0) & (sp_nz >= 0.40) & (sp_plan >= 0.25) & (~m_overhang_tree)
    m_wall = (
        ((sp_gb >= 0.20) | (sp_ge >= 0.40))
        & (sp_hag >= 0.25)
        & (sp_vert >= 0.58)
        & (sp_plan >= 0.35)
        & (sp_scat <= 0.25)
        & (~m_roof)
    )
    y[m_roof | m_wall] = 7

    if vox_valid_gt is not None:
        sp_valid = mean(vox_valid_gt.astype(np.float32))
        y[sp_valid < 0.80] = -1
    return y
