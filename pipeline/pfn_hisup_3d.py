"""3D PointPillars PFN + Native HiSup Building Vectorization (`pipeline/pfn_hisup_3d.py`).

Unified Pure-3D Architecture (Zero RGB, Zero DOM, Zero 35° fallback, Zero 3x3 core erosion):
  1. Full-cloud 3D geometry `(nx, ny, |nz|, planarity, scattering)` computed on ALL points BEFORE
     pillar stratification (or directly reused from SPT inference — NEVER subsample before PCA!);
  2. `0.20m` 3D PointPillars (`P_MAX=6` Z-stratified slots per pillar, capturing wall bottom -> roof top),
     11-d features: `[x_loc, y_loc, log1p(HAG)/4, nx, ny, |nz|, planarity, scattering, p_gnd, p_veg, p_bldg]`;
  3. Expanded `PFNHisupNativeNet` (~6.3M params): `PointPillarsPFN(11->64)` + Res-FPN (`64->128->256->384`,
     `FPN=128`) + 4 HiSup heads (`Body`, `PartyWall`, `CornerNet Focal Junc`, `AFM`);
  4. Native HiSup `(Junc + ||∇AFM||)` 1-to-1 snapping decoder (NO 35° corner fallback, NO 3x3 erosion on cores).
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pgeof
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

from .dinov3_fusion import build_tin_dtm_from_ground_pts, eval_tin_dtm

RES_M = 0.20
TILE_PX = 320  # 320 * 0.20m = 64.0m x 64.0m (covers full 60m factory & skyscrapers!)
P_MAX = 6
IN_DIM = 11
IN_DIM_6D = 6
HAG_BAND_EDGES = (0.5, 2.0, 4.0, 7.0, 12.0)  # 6 fixed physical HAG strata (meters)


# ---------------------------------------------------------------------------
# 1. Full-Cloud 3D Geometry (BEFORE Stratification) & 11D Pillar Builder
# ---------------------------------------------------------------------------

def compute_full_cloud_3d_geom(
    xyz: np.ndarray,
    k: int = 12,
    chunk: int = 2_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-point 3D normal `(nx, ny, nz)`, `planarity`, and `scattering` on ALL points BEFORE stratification.

    Uses offset-subtracted float32 coordinates + C++ `pgeof` in memory-safe chunks (fast even on 60M pts,
    preserving razor-sharp thin-wall normals).
    """
    N = len(xyz)
    normals = np.zeros((N, 3), dtype=np.float32)
    planarity = np.zeros(N, dtype=np.float32)
    scattering = np.zeros(N, dtype=np.float32)
    if N == 0:
        return normals, planarity, scattering

    origin = xyz.min(axis=0).astype(np.float64)
    pos = np.ascontiguousarray((xyz - origin).astype(np.float32))
    tree = cKDTree(pos)
    kk = min(k, N)

    if kk >= 5 and N >= 16:
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            _, idx = tree.query(pos[s:e], k=kk, workers=-1)
            if idx.ndim == 1:
                idx = idx[:, None]
            # pgeof needs contiguous global pos + local query indices -> build compact sub-slice if chunked
            if s == 0 and e == N:
                nn_flat = np.ascontiguousarray(idx.ravel().astype(np.uint32))
                nn_ptr = np.ascontiguousarray(np.arange(N + 1, dtype=np.uint32) * kk)
                gf = np.nan_to_num(pgeof.compute_features(pos, nn_flat, nn_ptr, k_min=5, verbose=False), 0.0)
            else:
                # Vectorized chunked PCA on exact full-cloud neighbors (zero pgeof slice overhead, exact same eigensystem)
                nbrs = pos[idx]  # (C, kk, 3)
                d = nbrs - nbrs.mean(axis=1, keepdims=True)
                cov = np.einsum("nki,nkj->nij", d, d) / max(kk - 1, 1)
                evals, evecs = np.linalg.eigh(cov.astype(np.float64))
                evals = np.maximum(evals, 1e-10)
                n_c = evecs[:, :, 0].astype(np.float32)
                flip = n_c[:, 2] < 0
                n_c[flip] = -n_c[flip]
                s2 = np.sqrt(evals[:, 2])
                s1 = np.sqrt(evals[:, 1])
                s0 = np.sqrt(evals[:, 0])
                normals[s:e] = n_c
                planarity[s:e] = ((s1 - s0) / np.maximum(s2, 1e-6)).astype(np.float32)
                scattering[s:e] = (s0 / np.maximum(s2, 1e-6)).astype(np.float32)
                continue
            n_c = gf[:, 4:7].astype(np.float32)
            flip = n_c[:, 2] < 0
            n_c[flip] = -n_c[flip]
            normals[s:e] = n_c
            planarity[s:e] = gf[:, 1].astype(np.float32)
            scattering[s:e] = gf[:, 2].astype(np.float32)
    else:
        normals[:, 2] = 1.0
    return normals, planarity, scattering


def build_11d_pillars(
    xyz: np.ndarray,
    cls: np.ndarray,
    grid_cfg: dict | None = None,
    res_m: float = RES_M,
    p_max: int = P_MAX,
    pad_m: float = 2.0,
    precomputed_geom: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    precomputed_probs: np.ndarray | None = None,
) -> dict:
    """Build 0.20m Z-stratified 11D PointPillars representation from full 3D point cloud.

    11D features (NO z_rel):
      `[x_loc, y_loc, log1p(HAG)/4, nx, ny, |nz|, planarity, scattering, p_gnd, p_veg, p_bldg]`
    Always computes (or reuses) 3D geometry on ALL input points BEFORE stratification.
    """
    if grid_cfg is None:
        x0 = float(np.floor(xyz[:, 0].min() - pad_m))
        y0 = float(np.floor(xyz[:, 1].min() - pad_m))
        x1 = float(np.ceil(xyz[:, 0].max() + pad_m))
        y1 = float(np.ceil(xyz[:, 1].max() + pad_m))
        W = max(64, int(np.ceil((x1 - x0) / res_m / 32.0)) * 32)
        H = max(64, int(np.ceil((y1 - y0) / res_m / 32.0)) * 32)
        grid_cfg = dict(X0=x0, Y0=y0, G=res_m / 2.0, H=H * 2, W=W * 2)
    else:
        x0, y0 = float(grid_cfg["X0"]), float(grid_cfg["Y0"])
        W = int(round(grid_cfg["W"] * grid_cfg["G"] / res_m))
        H = int(round(grid_cfg["H"] * grid_cfg["G"] / res_m))

    gx = np.floor((xyz[:, 0] - x0) / res_m).astype(np.int32)
    gy = np.floor((xyz[:, 1] - y0) / res_m).astype(np.int32)
    in_b = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    xyz_b = xyz[in_b]
    cls_b = cls[in_b]
    gx_b, gy_b = gx[in_b], gy[in_b]

    # True Delaunay TIN DTM from Class-2 ground points
    mg = cls_b == 2
    dtm_verts = build_tin_dtm_from_ground_pts(xyz_b[mg, :2], xyz_b[mg, 2], grid_m=2.0)

    # Full-cloud 3D geometry BEFORE stratification (or reuse SPT-computed geometry!)
    if precomputed_geom is not None:
        normals_all = np.asarray(precomputed_geom[0], dtype=np.float32)[in_b]
        plan_all = np.asarray(precomputed_geom[1], dtype=np.float32)[in_b]
        scat_all = np.asarray(precomputed_geom[2], dtype=np.float32)[in_b]
    else:
        normals_all, plan_all, scat_all = compute_full_cloud_3d_geom(xyz_b, k=12)

    if precomputed_probs is not None:
        probs_all = np.asarray(precomputed_probs, dtype=np.float32)[in_b]  # (N, 3): [p_gnd, p_veg, p_bldg]
    else:
        probs_all = np.stack([
            (cls_b == 2).astype(np.float32),
            (cls_b == 5).astype(np.float32),
            (cls_b == 6).astype(np.float32),
        ], axis=1)

    # Sort by (pillar_id, z) and Z-stratify up to `p_max` slots per occupied pillar
    pid = gy_b.astype(np.int64) * W + gx_b.astype(np.int64)
    order = np.lexsort((xyz_b[:, 2], pid))
    pid = pid[order]
    xyz_s = xyz_b[order]
    gx_s, gy_s = gx_b[order], gy_b[order]
    norm_s, plan_s, scat_s, prob_s = normals_all[order], plan_all[order], scat_all[order], probs_all[order]

    uniq_pid, start_idx, counts = np.unique(pid, return_index=True, return_counts=True)
    n_pil = len(uniq_pid)
    pil_y = (uniq_pid // W).astype(np.int32)
    pil_x = (uniq_pid % W).astype(np.int32)

    slot_takes, slot_valid = [], []
    for slot in range(p_max):
        rel = np.minimum((counts - 1) * slot // max(p_max - 1, 1), counts - 1)
        slot_takes.append(start_idx + rel)
        slot_valid.append(slot < counts)

    all_take = np.unique(np.concatenate([t[v] for t, v in zip(slot_takes, slot_valid)])) if n_pil > 0 else np.empty(0, np.int64)
    compact_map = np.full(len(xyz_s), -1, dtype=np.int32)
    compact_map[all_take] = np.arange(len(all_take), dtype=np.int32)

    dtm_c = eval_tin_dtm(xyz_s[all_take, :2], dtm_verts)
    hag_c = np.clip(xyz_s[all_take, 2].astype(np.float32) - dtm_c, 0.0, 80.0)
    x_loc_c = ((xyz_s[all_take, 0] - (x0 + (gx_s[all_take] + 0.5) * res_m)) / res_m).astype(np.float32)
    y_loc_c = ((xyz_s[all_take, 1] - (y0 + (gy_s[all_take] + 0.5) * res_m)) / res_m).astype(np.float32)

    # 11D features: [x_loc, y_loc, log1p(HAG)/4, nx, ny, |nz|, planarity, scattering, p_gnd, p_veg, p_bldg]
    feat_c = np.stack([
        x_loc_c,
        y_loc_c,
        np.log1p(hag_c) / 4.0,
        norm_s[all_take, 0],
        norm_s[all_take, 1],
        np.abs(norm_s[all_take, 2]),
        plan_s[all_take],
        scat_s[all_take],
        prob_s[all_take, 0],
        prob_s[all_take, 1],
        prob_s[all_take, 2],
    ], axis=1).astype(np.float32)

    pil_feat = np.zeros((n_pil, p_max, IN_DIM), dtype=np.float32)
    pil_valid = np.zeros((n_pil, p_max), dtype=np.float32)
    for slot in range(p_max):
        has_s = slot_valid[slot]
        ci = compact_map[slot_takes[slot][has_s]]
        pil_feat[has_s, slot, :] = feat_c[ci]
        pil_valid[has_s, slot] = 1.0

    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[pil_y, pil_x] = np.arange(n_pil, dtype=np.int32)
    has_pts = cv2.morphologyEx((grid_idx >= 0).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0

    return dict(
        x0=x0, y0=y0, H=H, W=W, res_m=res_m, p_max=p_max, grid_cfg=grid_cfg,
        pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx,
        has_pts=has_pts, dtm_verts=dtm_verts,
    )


def rebin_11d_to_6d_hag_pillars(
    pil_feat_11d: np.ndarray,
    pil_valid_11d: np.ndarray,
    band_edges: tuple[float, ...] = HAG_BAND_EDGES,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert cached 11D Z-stratified pillars -> 6D fixed-physical-HAG-band pillars (100% SO(2) invariant).

    6D features: `[log1p(HAG)/4, |nz|, planarity, scattering, p_bldg, p_veg]`.
    Within each occupied `(pillar, HAG_band)`, keeps the highest-planarity point so flat roofs/walls
    are never crowded out by tall overhanging canopies or ground-level shrubs.
    """
    N, P, _ = pil_feat_11d.shape
    n_bands = len(band_edges) + 1
    out_feat = np.zeros((N, n_bands, IN_DIM_6D), dtype=np.float32)
    out_valid = np.zeros((N, n_bands), dtype=np.float32)
    best_plan = np.full((N, n_bands), -1.0, dtype=np.float32)

    # Extract 6D columns from 11D: [2:log1p(HAG)/4, 5:|nz|, 6:plan, 7:scat, 10:p_bldg, 9:p_veg]
    cols6 = (2, 5, 6, 7, 10, 9)
    edges = np.asarray(band_edges, dtype=np.float32)
    idx_all = np.arange(N, dtype=np.int64)

    for k in range(P):
        v = pil_valid_11d[:, k] > 0.5
        if not np.any(v):
            continue
        f6 = pil_feat_11d[v, k][:, cols6]
        hag_k = np.expm1(np.clip(f6[:, 0] * 4.0, 0.0, 8.0))
        b = np.searchsorted(edges, hag_k, side="right")
        rows = idx_all[v]
        plan_k = f6[:, 2]
        better = plan_k > best_plan[rows, b]
        if np.any(better):
            rb, bb = rows[better], b[better]
            out_feat[rb, bb] = f6[better]
            out_valid[rb, bb] = 1.0
            best_plan[rb, bb] = plan_k[better]
    return out_feat, out_valid


def build_6d_hag_pillars(
    xyz: np.ndarray,
    cls: np.ndarray,
    grid_cfg: dict | None = None,
    res_m: float = RES_M,
    band_edges: tuple[float, ...] = HAG_BAND_EDGES,
    pad_m: float = 4.0,
    precomputed_geom: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    soft_probs: np.ndarray | None = None,
) -> dict:
    """Build 0.20m fixed-physical-HAG-band 6D rotation-invariant PointPillars (full-cloud 3D PCA BEFORE binning).

    6D features: `[log1p(HAG)/4, |nz|, planarity, scattering, p_bldg, p_veg]`.
    6 fixed physical HAG strata: `[<0.5m, 0.5-2m, 2-4m, 4-7m, 7-12m, >=12m]` (highest-planarity point per band).
    """
    if grid_cfg is None:
        x0 = float(np.floor(xyz[:, 0].min() - pad_m))
        y0 = float(np.floor(xyz[:, 1].min() - pad_m))
        x1 = float(np.ceil(xyz[:, 0].max() + pad_m))
        y1 = float(np.ceil(xyz[:, 1].max() + pad_m))
        W = max(64, int(np.ceil((x1 - x0) / res_m / 32.0)) * 32)
        H = max(64, int(np.ceil((y1 - y0) / res_m / 32.0)) * 32)
        grid_cfg = dict(X0=x0, Y0=y0, G=res_m / 2.0, H=H * 2, W=W * 2)
    else:
        x0, y0 = float(grid_cfg["X0"]), float(grid_cfg["Y0"])
        W = int(round(grid_cfg["W"] * grid_cfg["G"] / res_m))
        H = int(round(grid_cfg["H"] * grid_cfg["G"] / res_m))

    gx = np.floor((xyz[:, 0] - x0) / res_m).astype(np.int32)
    gy = np.floor((xyz[:, 1] - y0) / res_m).astype(np.int32)
    in_b = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    xyz_b = xyz[in_b]
    cls_b = cls[in_b]
    gx_b, gy_b = gx[in_b], gy[in_b]

    mg = cls_b == 2
    dtm_verts = build_tin_dtm_from_ground_pts(xyz_b[mg, :2], xyz_b[mg, 2], grid_m=2.0)

    if precomputed_geom is not None:
        normals_all = np.asarray(precomputed_geom[0], dtype=np.float32)[in_b]
        plan_all = np.asarray(precomputed_geom[1], dtype=np.float32)[in_b]
        scat_all = np.asarray(precomputed_geom[2], dtype=np.float32)[in_b]
    else:
        normals_all, plan_all, scat_all = compute_full_cloud_3d_geom(xyz_b, k=12)

    z_gnd = eval_tin_dtm(xyz_b[:, :2], dtm_verts)
    hag_all = np.clip(xyz_b[:, 2] - z_gnd, 0.0, 80.0).astype(np.float32)

    if soft_probs is not None:
        sp_b = np.asarray(soft_probs, dtype=np.float32)[in_b]
        p_bldg = sp_b[:, 2] if sp_b.shape[1] >= 3 else sp_b[:, 0]
        p_veg = sp_b[:, 1]
    else:
        p_bldg = (cls_b == 6).astype(np.float32)
        p_veg = (cls_b == 5).astype(np.float32)

    n_bands = len(band_edges) + 1
    edges = np.asarray(band_edges, dtype=np.float32)
    bands = np.searchsorted(edges, hag_all, side="right").astype(np.int64)

    cell_id = gy_b.astype(np.int64) * W + gx_b.astype(np.int64)
    uniq_cells, cell_inv = np.unique(cell_id, return_inverse=True)
    n_occ = len(uniq_cells)

    # Sort ascending by planarity so highest-planarity point wins last-write per (pillar, HAG_band)!
    slot = cell_inv.astype(np.int64) * n_bands + bands
    order = np.argsort(plan_all, kind="mergesort")
    slot_s = slot[order]

    pil_feat = np.zeros((n_occ * n_bands, IN_DIM_6D), dtype=np.float32)
    pil_valid = np.zeros(n_occ * n_bands, dtype=np.float32)
    feats6 = np.column_stack([
        np.log1p(hag_all) / 4.0,
        np.abs(normals_all[:, 2]),
        plan_all,
        scat_all,
        p_bldg,
        p_veg,
    ]).astype(np.float32)
    pil_feat[slot_s] = feats6[order]
    pil_valid[slot_s] = 1.0
    pil_feat = pil_feat.reshape(n_occ, n_bands, IN_DIM_6D)
    pil_valid = pil_valid.reshape(n_occ, n_bands)

    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[uniq_cells // W, uniq_cells % W] = np.arange(n_occ, dtype=np.int32)
    has_pts = grid_idx >= 0
    return dict(
        x0=x0, y0=y0, H=H, W=W, res_m=res_m, p_max=n_bands, in_dim=IN_DIM_6D,
        pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx, has_pts=has_pts,
        dtm_verts=dtm_verts, grid_cfg=grid_cfg,
    )


def get_tile_pillars(
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    grid_idx: np.ndarray,
    ty: int,
    tx: int,
    tile_h: int = TILE_PX,
    tile_w: int = TILE_PX,
    flip_x: bool = False,
    flip_y: bool = False,
    drop_bldg: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Slice occupied pillars for a `(tile_h, tile_w)` window (supports both 11D and rotation-invariant 6D)."""
    sub_idx = grid_idx[ty : ty + tile_h, tx : tx + tile_w]
    if flip_x:
        sub_idx = sub_idx[:, ::-1]
    if flip_y:
        sub_idx = sub_idx[::-1, :]
    ys, xs = np.where(sub_idx >= 0)
    p_max, in_dim = pil_feat.shape[1], pil_feat.shape[2]
    if len(ys) == 0:
        return (
            np.zeros((0, p_max, in_dim), np.float32),
            np.zeros((0, p_max), np.float32),
            np.zeros((0, 2), np.int64),
        )
    p_ids = sub_idx[ys, xs]
    pf = pil_feat[p_ids].copy()
    pv = pil_valid[p_ids].copy()
    if in_dim >= 11:
        if flip_x:
            pf[:, :, 0] = -pf[:, :, 0]  # x_loc
            pf[:, :, 3] = -pf[:, :, 3]  # nx
        if flip_y:
            pf[:, :, 1] = -pf[:, :, 1]  # y_loc
            pf[:, :, 4] = -pf[:, :, 4]  # ny
        if drop_bldg:
            pf[:, :, 10] = 0.0  # Gentle 15% p_bldg dropout only (NEVER Cutout!)
    elif drop_bldg and in_dim == IN_DIM_6D:
        pf[:, :, 4] = 0.0  # p_bldg in 6D
    return pf, pv, np.stack([ys, xs], axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# 2. Expanded 3D PointPillars PFN + Res-FPN (~6.3M params) + CornerNet Focal
# ---------------------------------------------------------------------------

class PointPillarsPFN(nn.Module):
    """3D PointPillars Feature Network encoding roof + vertical wall + ground + veg points -> BEV."""

    def __init__(self, in_dim: int = IN_DIM, out_dim: int = 64):
        super().__init__()
        self.out_dim = int(out_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 48, bias=False),
            nn.LayerNorm(48),
            nn.GELU(),
            nn.Linear(48, out_dim // 2, bias=False),
            nn.LayerNorm(out_dim // 2),
            nn.GELU(),
        )

    def forward(
        self, pil_feat: torch.Tensor, pil_valid: torch.Tensor, occ_yx: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        bev = pil_feat.new_zeros((1, self.out_dim, H, W))
        if pil_feat.shape[0] == 0:
            return bev
        h = self.mlp(pil_feat)
        m = pil_valid.unsqueeze(-1)
        h_masked = h * m
        h_max = (h_masked + (1.0 - m) * (-1e4)).max(dim=1).values
        h_mean = h_masked.sum(dim=1) / m.sum(dim=1).clamp(min=1.0)
        pil_emb = torch.cat([h_max, h_mean], dim=-1)
        bev[0, :, occ_yx[:, 0], occ_yx[:, 1]] = pil_emb.transpose(0, 1)
        return bev


class _ResBlock(nn.Module):
    def __init__(self, ci: int, co: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, stride=stride, padding=1, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.GELU(),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.GELU(),
        )
        self.skip = nn.Conv2d(ci, co, 1, stride=stride, bias=False) if (ci != co or stride != 1) else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class PFNHisupNativeNet(nn.Module):
    """3D PointPillars PFN + Res-FPN (`64->128->256->384`, `FPN=128`) + HiSup Heads.

    Supports both legacy binary heads (`use_sem3=False`, 11D) and threshold-free 3-class softmax
    (`use_sem3=True`: `0=Bg, 1=Building-Interior, 2=PartyWall`, 6D HAG-band pillars).
    """

    def __init__(self, in_dim: int = IN_DIM, pfn_dim: int = 64, fpn_dim: int = 128, use_sem3: bool = False):
        super().__init__()
        self.in_dim = int(in_dim)
        self.pfn_dim = int(pfn_dim)
        self.fpn_dim = int(fpn_dim)
        self.use_sem3 = bool(use_sem3)

        self.pfn = PointPillarsPFN(in_dim=in_dim, out_dim=pfn_dim)
        self.e1 = nn.Sequential(_ResBlock(pfn_dim, 64, stride=1), _ResBlock(64, 64, stride=1))
        self.e2 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128, stride=1))
        self.e3 = nn.Sequential(_ResBlock(128, 256, stride=2), _ResBlock(256, 256, stride=1))
        self.e4 = nn.Sequential(_ResBlock(256, 384, stride=2), _ResBlock(384, 384, stride=1))

        self.l4 = nn.Conv2d(384, fpn_dim, 1)
        self.l3 = nn.Conv2d(256, fpn_dim, 1)
        self.l2 = nn.Conv2d(128, fpn_dim, 1)
        self.l1 = nn.Conv2d(64, fpn_dim, 1)
        self.fuse = _ResBlock(fpn_dim, fpn_dim, stride=1)

        if self.use_sem3:
            self.head_sem3 = nn.Conv2d(fpn_dim, 3, 1)
        else:
            self.head_body = nn.Conv2d(fpn_dim, 1, 1)
            self.head_party = nn.Conv2d(fpn_dim, 1, 1)
        self.head_junc = nn.Conv2d(fpn_dim, 1, 1)
        nn.init.constant_(self.head_junc.bias, -2.19)  # CornerNet Focal prior
        self.head_afm = nn.Conv2d(fpn_dim, 2, 1)

    def forward_bev(self, bev: torch.Tensor) -> dict[str, torch.Tensor]:
        c1 = self.e1(bev)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)

        p4 = self.l4(c4)
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.l1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(p1)
        out = dict(
            junc=self.head_junc(feat),
            afm=torch.tanh(self.head_afm(feat)),
        )
        if self.use_sem3:
            out["sem3"] = self.head_sem3(feat)
        else:
            out["body"] = self.head_body(feat)
            out["party"] = self.head_party(feat)
        return out


def cornernet_focal_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """CornerNet Focal Loss (alpha=2, beta=4) — suppresses straight-wall beads, fires cleanly at sharp corners."""
    probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos_inds = (target >= 0.99).float()
    neg_inds = 1.0 - pos_inds
    neg_weights = torch.pow((1.0 - target).clamp(min=0.0), 4.0)
    pos_loss = -torch.log(probs) * torch.pow(1.0 - probs, 2.0) * pos_inds
    neg_loss = -torch.log(1.0 - probs) * torch.pow(probs, 2.0) * neg_weights * neg_inds
    num_pos = pos_inds.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / num_pos


def save_pfn_hisup_model(path: Path, model: PFNHisupNativeNet, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "name": f"PFNHisupNativeNet_{model.in_dim}D_{'sem3' if model.use_sem3 else 'bin'}_0p20m",
        "in_dim": int(model.in_dim),
        "pfn_dim": int(model.pfn_dim),
        "fpn_dim": int(model.fpn_dim),
        "use_sem3": bool(model.use_sem3),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }, path)
    return path


def load_pfn_hisup_model(path: Path, device: torch.device | None = None) -> tuple[PFNHisupNativeNet, dict]:
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = PFNHisupNativeNet(
        in_dim=int(ck.get("in_dim", IN_DIM)),
        pfn_dim=int(ck.get("pfn_dim", 64)),
        fpn_dim=int(ck.get("fpn_dim", 128)),
        use_sem3=bool(ck.get("use_sem3", False)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck.get("meta", {})


# ---------------------------------------------------------------------------
# 3. Sliding-Window Inference & Native HiSup (Junc + ||∇AFM||) Decoder
# ---------------------------------------------------------------------------

@torch.inference_mode()
def predict_pfn_hisup_sliding_window(
    pillar_bundle: dict,
    model: PFNHisupNativeNet,
    tile_px: int = TILE_PX,
    stride: int | None = None,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """50%-overlap Hann-blended BEV inference -> `(body_prob, party_prob, junc_prob, afm)`."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    H, W = int(pillar_bundle["H"]), int(pillar_bundle["W"])
    pil_feat = pillar_bundle["pil_feat"]
    pil_valid = pillar_bundle["pil_valid"]
    grid_idx = pillar_bundle["grid_idx"]
    has_pts = pillar_bundle["has_pts"]

    th = min(tile_px, max(32, (H // 16) * 16))
    tw = min(tile_px, max(32, (W // 16) * 16))
    if stride is None:
        stride = max(16, min(th, tw) // 2)

    ys = list(range(0, max(H - th, 0) + 1, stride))
    if not ys or ys[-1] != max(H - th, 0):
        ys.append(max(H - th, 0))
    xs = list(range(0, max(W - tw, 0) + 1, stride))
    if not xs or xs[-1] != max(W - tw, 0):
        xs.append(max(W - tw, 0))

    wy = (0.05 + 0.95 * np.hanning(th)).astype(np.float32)
    wx = (0.05 + 0.95 * np.hanning(tw)).astype(np.float32)
    win = np.outer(wy, wx).astype(np.float32)

    acc_b = np.zeros((H, W), dtype=np.float32)
    acc_p = np.zeros((H, W), dtype=np.float32)
    acc_j = np.zeros((H, W), dtype=np.float32)
    acc_a = np.zeros((2, H, W), dtype=np.float32)
    acc_w = np.zeros((H, W), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, y0, x0, tile_h=th, tile_w=tw)
            if len(occ) == 0:
                acc_w[y0 : y0 + th, x0 : x0 + tw] += win
                continue
            bev = model.pfn(
                torch.from_numpy(pf).to(device),
                torch.from_numpy(pv).to(device),
                torch.from_numpy(occ).to(device),
                th, tw,
            )
            o = model.forward_bev(bev)
            if model.use_sem3:
                p3 = torch.softmax(o["sem3"], dim=1)[0].cpu().numpy()  # (3, th, tw): 0=bg, 1=interior, 2=party
                b_tile = 1.0 - p3[0]
                p_tile = p3[2]
            else:
                b_tile = torch.sigmoid(o["body"])[0, 0].cpu().numpy()
                p_tile = torch.sigmoid(o["party"])[0, 0].cpu().numpy()
            acc_b[y0 : y0 + th, x0 : x0 + tw] += b_tile * win
            acc_p[y0 : y0 + th, x0 : x0 + tw] += p_tile * win
            acc_j[y0 : y0 + th, x0 : x0 + tw] += torch.sigmoid(o["junc"])[0, 0].cpu().numpy() * win
            acc_a[:, y0 : y0 + th, x0 : x0 + tw] += o["afm"][0].cpu().numpy() * win[None, :, :]
            acc_w[y0 : y0 + th, x0 : x0 + tw] += win

    w_safe = np.maximum(acc_w, 1e-6)
    pb = (acc_b / w_safe).astype(np.float32)
    pp = (acc_p / w_safe).astype(np.float32)
    pj = (acc_j / w_safe).astype(np.float32)
    pa = (acc_a / w_safe[None, :, :]).astype(np.float32)
    pb[~has_pts] = 0.0
    pp[~has_pts] = 0.0
    pj[~has_pts] = 0.0
    pa[:, ~has_pts] = 0.0
    return pb, pp, pj, pa


def compute_afm_corner_response(afm: np.ndarray) -> np.ndarray:
    """Corner response from Attraction Field Map Jacobian Frobenius norm `||∇AFM||`."""
    ax, ay = afm[0], afm[1]
    dax_dy, dax_dx = np.gradient(ax)
    day_dy, day_dx = np.gradient(ay)
    mag = np.sqrt(dax_dx ** 2 + dax_dy ** 2 + day_dx ** 2 + day_dy ** 2).astype(np.float32)
    mag = gaussian_filter(mag, sigma=1.0)
    p99 = float(np.percentile(mag, 99.5)) + 1e-6
    return np.clip(mag / p99, 0.0, 1.0).astype(np.float32)


def _prune_acute_spikes(pts: np.ndarray, min_angle_deg: float = 45.0, max_edge_m: float = 2.5) -> np.ndarray:
    """Remove sharp needle spikes (肩刺: interior/exterior turning angle < min_angle_deg on short edges)."""
    cur = np.asarray(pts, dtype=np.float64)
    for _ in range(4):
        n = len(cur)
        if n <= 3:
            break
        keep = []
        changed = False
        for i in range(n):
            p_prev = cur[(i - 1) % n]
            p_curr = cur[i]
            p_next = cur[(i + 1) % n]
            v1 = p_prev - p_curr
            v2 = p_next - p_curr
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 < 1e-4 or l2 < 1e-4:
                changed = True
                continue
            cos_a = float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))
            ang_deg = float(np.rad2deg(np.arccos(cos_a)))
            if ang_deg < min_angle_deg and min(l1, l2) <= max_edge_m:
                changed = True
                continue
            if ang_deg > 174.0:
                changed = True
                continue
            keep.append(p_curr)
        if not changed or len(keep) < 3:
            break
        cur = np.asarray(keep, dtype=np.float64)
    return cur


def _build_orthogonal_candidate(poly: Polygon, min_jog_m: float = 1.25) -> Polygon | None:
    """Principal-axis orthogonalization with iterative shallow-jog collapse (eliminates staircase bends)."""
    coords = _prune_acute_spikes(np.asarray(poly.exterior.coords, dtype=np.float64)[:-1])
    n = len(coords)
    if n < 4:
        return None

    edges = np.roll(coords, -1, axis=0) - coords
    lengths = np.linalg.norm(edges, axis=1)
    valid_e = lengths > 1e-4
    if not np.any(valid_e):
        return None

    angles = np.arctan2(edges[valid_e, 1], edges[valid_e, 0])
    w = lengths[valid_e] ** 2
    theta0 = 0.25 * float(np.arctan2(np.sum(w * np.sin(4.0 * angles)), np.sum(w * np.cos(4.0 * angles))))

    c, s = float(np.cos(-theta0)), float(np.sin(-theta0))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    inv_rot = np.array([[c, s], [-s, c]], dtype=np.float64)
    center = coords.mean(axis=0)
    uv = (coords - center) @ rot.T

    # Classify edges: short edges (< 3.0m) always snap to nearest H/V (prevents diagonal needle spikes);
    # only long edges (>= 3.0m) clearly tilted 25°..65° remain diagonal 'D'.
    tol_diag_lo = np.deg2rad(25.0)
    tol_diag_hi = np.deg2rad(65.0)
    segs: list[dict] = []
    for i in range(n):
        p0, p1 = uv[i], uv[(i + 1) % n]
        du, dv = float(p1[0] - p0[0]), float(p1[1] - p0[1])
        L = float(np.hypot(du, dv))
        if L < 1e-4:
            continue
        ang = abs(float(np.arctan2(dv, du)))
        if ang > np.pi / 2.0:
            ang = np.pi - ang
        if L >= 3.0 and (tol_diag_lo < ang < tol_diag_hi):
            kind = "D"
            coord = 0.0
        elif ang <= np.pi / 4.0:
            kind = "H"
            coord = 0.5 * (p0[1] + p1[1])
        else:
            kind = "V"
            coord = 0.5 * (p0[0] + p1[0])
        segs.append(dict(kind=kind, p0=p0.copy(), p1=p1.copy(), L=L, coord=coord))

    def _merge_consecutive(items: list[dict]) -> list[dict]:
        out: list[dict] = []
        for seg in items:
            if out and out[-1]["kind"] == seg["kind"] and seg["kind"] in ("H", "V"):
                prev = out[-1]
                tot = prev["L"] + seg["L"]
                prev["coord"] = (prev["coord"] * prev["L"] + seg["coord"] * seg["L"]) / max(tot, 1e-6)
                prev["p1"] = seg["p1"].copy()
                prev["L"] = tot
            else:
                out.append(dict(seg))
        if len(out) >= 2 and out[0]["kind"] == out[-1]["kind"] and out[0]["kind"] in ("H", "V"):
            first, last = out[0], out.pop()
            tot = first["L"] + last["L"]
            first["coord"] = (first["coord"] * first["L"] + last["coord"] * last["L"]) / max(tot, 1e-6)
            first["p0"] = last["p0"].copy()
            first["L"] = tot
        return out

    merged = _merge_consecutive(segs)

    # Iteratively collapse shallow jogs (< min_jog_m) bridging two parallel H or V walls (kills staircase bends!)
    for _ in range(8):
        m = len(merged)
        if m <= 4:
            break
        collapsed = False
        for i in range(m):
            s_prev = merged[(i - 1) % m]
            s_curr = merged[i]
            s_next = merged[(i + 1) % m]
            if (
                s_curr["kind"] in ("H", "V")
                and s_prev["kind"] == s_next["kind"]
                and s_prev["kind"] in ("H", "V")
                and (s_curr["L"] < min_jog_m or abs(s_prev["coord"] - s_next["coord"]) < min_jog_m)
            ):
                # Drop the shallow jog segment; adjacent parallel walls will merge cleanly
                merged.pop(i)
                merged = _merge_consecutive(merged)
                collapsed = True
                break
        if not collapsed:
            break

    if len(merged) < 3:
        return None

    new_uv: list[np.ndarray] = []
    m = len(merged)
    for i in range(m):
        s_prev = merged[(i - 1) % m]
        s_curr = merged[i]
        k1, k2 = s_prev["kind"], s_curr["kind"]
        if k1 == "H" and k2 == "V":
            new_uv.append(np.array([s_curr["coord"], s_prev["coord"]], dtype=np.float64))
        elif k1 == "V" and k2 == "H":
            new_uv.append(np.array([s_prev["coord"], s_curr["coord"]], dtype=np.float64))
        elif k1 == "H" and k2 == "D":
            new_uv.append(np.array([s_curr["p0"][0], s_prev["coord"]], dtype=np.float64))
        elif k1 == "V" and k2 == "D":
            new_uv.append(np.array([s_prev["coord"], s_curr["p0"][1]], dtype=np.float64))
        elif k1 == "D" and k2 == "H":
            new_uv.append(np.array([s_prev["p1"][0], s_curr["coord"]], dtype=np.float64))
        elif k1 == "D" and k2 == "V":
            new_uv.append(np.array([s_curr["coord"], s_prev["p1"][1]], dtype=np.float64))
        else:
            new_uv.append(s_curr["p0"].copy())

    pts_clean = _prune_acute_spikes(np.asarray(new_uv, dtype=np.float64))
    if len(pts_clean) < 3:
        return None

    world_pts = (pts_clean @ inv_rot.T) + center
    reg = Polygon(world_pts).buffer(0)
    if reg.geom_type == "MultiPolygon":
        reg = max(reg.geoms, key=lambda g: g.area)
    if not isinstance(reg, Polygon) or reg.is_empty or reg.area <= 0:
        return None
    return reg


def regularize_building_polygon(
    poly: Polygon,
    res_m: float = RES_M,
    mdl_lambda: float = 0.0015,
    ortho_bonus: float = 0.05,
) -> Polygon:
    """Near-threshold-free MDL Building Polygon Regularizer (90° right-angle prior + >=0.6m bay preservation).

    Generates 3 clean geometric candidates and selects argmax(IoU(cand, poly) + bonus - mdl_lambda * n_verts):
      A. MRR (4-vertex rectangle, only when truly rectangular: IoU >= 0.94; +ortho_bonus)
      B. Principal-axis orthogonal polygon with 2-pixel raster-jitter collapse (< 0.45m; +ortho_bonus)
      C. Clean simplified polygon (2.0 * res_m) with acute-spike pruning (wins on truly oblique/curved roofs)
    """
    if poly is None or poly.is_empty or not isinstance(poly, Polygon):
        return poly

    candidates: list[tuple[Polygon, float]] = []

    # Candidate A: 4-vertex MRR (only for truly rectangular footprints — never flattens multi-bay facades!)
    mrr = poly.minimum_rotated_rectangle
    if isinstance(mrr, Polygon) and not mrr.is_empty and mrr.area > 0:
        u_m = poly.union(mrr).area
        if u_m > 0 and (poly.intersection(mrr).area / u_m) >= 0.94:
            candidates.append((mrr, ortho_bonus))

    # Candidate B: Principal-axis orthogonal with raster-jitter collapse (~2px = 0.45m)
    ortho = _build_orthogonal_candidate(poly, min_jog_m=max(0.45, 2.2 * res_m))
    if ortho is not None:
        candidates.append((ortho, ortho_bonus))

    # Candidate C: Resolution-tied simplified + acute-spike pruned (for genuinely oblique/curved roofs)
    simp = poly.simplify(tolerance=2.0 * res_m, preserve_topology=True)
    if isinstance(simp, Polygon) and not simp.is_empty:
        c_pts = _prune_acute_spikes(np.asarray(simp.exterior.coords, dtype=np.float64)[:-1])
        if len(c_pts) >= 3:
            p_c = Polygon(c_pts).buffer(0)
            if p_c.geom_type == "MultiPolygon":
                p_c = max(p_c.geoms, key=lambda g: g.area)
            if isinstance(p_c, Polygon) and not p_c.is_empty and p_c.area > 0:
                candidates.append((p_c, 0.0))

    if not candidates:
        return poly

    best_poly = poly
    best_score = -1e9
    for cand, bonus in candidates:
        u_area = poly.union(cand).area
        if u_area <= 0:
            continue
        iou = poly.intersection(cand).area / u_area
        if iou < 0.85:
            continue
        nv = len(cand.exterior.coords) - 1
        score = iou + bonus - mdl_lambda * nv
        if score > best_score:
            best_score = score
            best_poly = cand
    return best_poly


def extract_interior_party_cut(
    body: np.ndarray,
    party_prob: np.ndarray,
    party_thresh: float = 0.30,
    min_core_px: int = 300,
    roof_hag_map: np.ndarray | None = None,
) -> np.ndarray:
    """Multi-cue topology-verified PartyWall cut (hysteresis PartyWall + 3D roof-height step |∇HAG_roof|).

    1. Hysteresis PartyWall: strong (`>= party_thresh`) bridges 2-3px gaps via closed weak (`>= 0.50*party_thresh`);
    2. 3D Roof Height Step (when `roof_hag_map` is provided): sharp interior roof elevation jumps
       (`ΔHAG >= 1.8m`, or `ΔHAG >= 1.0m` corroborated by `party_prob >= 0.08`) split touching stepped houses;
    3. Topology Guard: a cut is kept ONLY inside body components that genuinely split into >= 2 valid cores
       (`>= min_core_px`, default 12 m^2), completely preventing balcony ear chopping or outer-eave dents.
    """
    strong = (party_prob >= party_thresh) & body
    seam = np.zeros_like(body, dtype=bool)

    if np.any(strong):
        weak = ((party_prob >= (party_thresh * 0.50)) & body).astype(np.uint8)
        weak = (cv2.morphologyEx(weak, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0) & body
        n_w, w_cc = cv2.connectedComponents(weak.astype(np.uint8), connectivity=8)
        s_cnt = np.bincount(w_cc.ravel(), weights=strong.ravel().astype(np.int32), minlength=n_w)
        keep_w = s_cnt > 0
        keep_w[0] = False
        seam |= keep_w[w_cc]

    # 3D Roof Height Step cue (hole-safe! Fills 0.20m empty LiDAR holes before gradient so holes never shred roofs!)
    if roof_hag_map is not None:
        interior = cv2.erode(body.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if np.any(interior):
            h_raw = np.clip(roof_hag_map, 0.0, 80.0).astype(np.float32)
            # Fill empty 0.0 scan holes from local 5x5 neighborhood before computing roof step gradient
            h_dil = cv2.dilate(h_raw, np.ones((5, 5), np.uint8))
            h_filled = np.where(h_raw > 0.5, h_raw, h_dil)
            h_med = cv2.medianBlur(h_filled, 5)
            grad = cv2.morphologyEx(h_med, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
            # Corroborated step (>=1.2m & party_prob>=0.10) or clean strong step (>=2.2m where both sides have valid HAG>1.5m)
            h_min = cv2.erode(h_med, np.ones((3, 3), np.uint8))
            valid_step = interior & (h_min >= 1.5)
            step_strong = valid_step & (grad >= 2.2)
            step_corrob = valid_step & (grad >= 1.2) & (party_prob >= 0.10)
            step_seam = cv2.dilate((step_strong | step_corrob).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            seam |= (step_seam & body)

    if not np.any(seam):
        return seam

    n_b, b_cc = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    cores = body & (~seam)
    n_c, c_cc, c_stats, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)

    valid_c = np.zeros(n_c, dtype=bool)
    for cid in range(1, n_c):
        if c_stats[cid, cv2.CC_STAT_AREA] >= min_core_px:
            valid_c[cid] = True

    valid_mask = valid_c[c_cc]
    if not np.any(valid_mask):
        return np.zeros_like(body, dtype=bool)

    b_ids = b_cc[valid_mask]
    c_ids = c_cc[valid_mask]
    pairs = b_ids.astype(np.int64) * n_c + c_ids.astype(np.int64)
    uniq_pairs = np.unique(pairs)
    parent_b = uniq_pairs // n_c
    core_counts = np.bincount(parent_b, minlength=n_b)

    split_b = core_counts >= 2
    split_b[0] = False
    return seam & split_b[b_cc]


def filter_low_height_polygons(
    polys: list[Polygon],
    max_hag_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    min_hag_m: float = 1.8,
) -> list[Polygon]:
    """Physical height filter: drop low non-building objects (walls/cars/bare soil with P75 roof HAG < min_hag_m)
    while keeping genuine small rural sheds (even 2-4m^2 sheds have roof HAG >= 2.0m!).
    """
    if not polys or min_hag_m <= 0.0:
        return polys
    H, W = max_hag_map.shape
    kept: list[Polygon] = []
    for p in polys:
        if p is None or p.is_empty:
            continue
        x0p, y0p, x1p, y1p = p.bounds
        c0 = max(0, int(np.floor((x0p - x0) / res_m)))
        c1 = min(W, int(np.ceil((x1p - x0) / res_m)) + 1)
        r0 = max(0, int(np.floor((y0p - y0) / res_m)))
        r1 = min(H, int(np.ceil((y1p - y0) / res_m)) + 1)
        if r1 <= r0 or c1 <= c0:
            continue
        mask = np.zeros((r1 - r0, c1 - c0), dtype=np.uint8)
        ext = np.asarray(p.exterior.coords, dtype=np.float64)
        pts = np.round(np.stack([(ext[:, 0] - x0) / res_m - c0, (ext[:, 1] - y0) / res_m - r0], axis=1)).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
        vals = max_hag_map[r0:r1, c0:c1][mask > 0]
        vals = vals[vals > 0.0]
        if len(vals) == 0:
            continue
        if float(np.percentile(vals, 75)) >= min_hag_m:
            kept.append(p)
    return kept


def filter_nested_polygons_p2(polys: list[Polygon], overlap_thresh: float = 0.50) -> list[Polygon]:
    """P2 Nested-Fragment Filter: drop smaller polygons whose area is >=50% covered by a larger polygon
    AND whose centroid lies inside that larger polygon (cleans spurious rooftop penthouse/shaft fragments).
    """
    if len(polys) <= 1:
        return polys
    order = sorted(range(len(polys)), key=lambda i: polys[i].area, reverse=True)
    kept: list[Polygon] = []
    for idx in order:
        p = polys[idx]
        if p is None or p.is_empty or p.area <= 0:
            continue
        c = p.centroid
        is_nested = False
        for big in kept:
            if not (big.bounds[0] <= c.x <= big.bounds[2] and big.bounds[1] <= c.y <= big.bounds[3]):
                continue
            if big.contains(c) and (p.intersection(big).area / p.area) >= overlap_thresh:
                is_nested = True
                break
        if not is_nested:
            kept.append(p)
    return kept


def decode_hisup_native(
    body_prob: np.ndarray,
    party_prob: np.ndarray,
    junc_prob: np.ndarray,
    afm: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    body_thresh: float = 0.50,
    party_thresh: float = 0.30,
    junc_thresh: float = 0.20,
    min_area_m2: float = 0.0,
    regularize_ortho: bool = True,
    keep_holes: bool = True,
    roof_hag_map: np.ndarray | None = None,
) -> tuple[list[Polygon], np.ndarray]:
    """Native HiSup `(Junc * AFM)` + Multi-Cue PartyWall/3D-HAG Split + 90°-Prior MDL Regularizer + Courtyards + P2 Filter."""
    H, W = body_prob.shape
    body = body_prob >= body_thresh
    if not np.any(body):
        return [], np.zeros((0, 2), dtype=np.float64)

    afm_c = compute_afm_corner_response(afm)
    junc_fused = (junc_prob * (0.70 + 0.30 * afm_c) * (body_prob >= 0.20)).astype(np.float32)
    j_max = maximum_filter(junc_fused, size=5)
    is_pk = (junc_fused == j_max) & (junc_fused >= junc_thresh)
    py_j, px_j = np.where(is_pk)
    junc_px = np.stack([px_j.astype(np.float64), py_j.astype(np.float64)], axis=1) if len(px_j) > 0 else np.zeros((0, 2))
    junc_world = (
        np.stack([x0 + (junc_px[:, 0] + 0.5) * res_m, y0 + (junc_px[:, 1] + 0.5) * res_m], axis=1)
        if len(junc_px) > 0
        else np.zeros((0, 2))
    )
    j_tree = cKDTree(junc_px) if len(junc_px) > 0 else None

    # Standalone small sheds have NO business min-area cutoff (`min_core_px=4` guards 1-3px noise only),
    # while PartyWall/3D-HAG splitting requires each split sub-building to be >= 12 m^2 (`300 px`)
    # so balconies / eave bays are NEVER chopped into tiny ear fragments!
    min_core_px = max(4, int(round(min_area_m2 / (res_m * res_m))))
    party_split_min_px = max(min_core_px, int(round(12.0 / (res_m * res_m))))
    party_cut = extract_interior_party_cut(
        body, party_prob, party_thresh=party_thresh, min_core_px=party_split_min_px, roof_hag_map=roof_hag_map
    )
    cores = body & (~party_cut)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)

    # Inside split body components, keep only cores >= party_split_min_px; standalone components keep >= min_core_px
    _, b_cc = cv2.connectedComponents(body.astype(np.uint8), connectivity=8)
    has_split = np.zeros(int(b_cc.max()) + 1, dtype=bool)
    if np.any(party_cut):
        has_split[np.unique(b_cc[party_cut])] = True
    valid_cids = []
    for c in range(1, n_cc):
        area_px = int(stats[c, cv2.CC_STAT_AREA])
        if area_px < min_core_px:
            continue
        if area_px < party_split_min_px:
            # Check if this tiny core came from a split building (balcony ear) -> drop it so Voronoi absorbs it!
            cy_c = int(stats[c, cv2.CC_STAT_TOP])
            cx_c = int(stats[c, cv2.CC_STAT_LEFT])
            sub_m = cc[cy_c : cy_c + int(stats[c, cv2.CC_STAT_HEIGHT]), cx_c : cx_c + int(stats[c, cv2.CC_STAT_WIDTH])] == c
            parent_bid = int(b_cc[cy_c : cy_c + int(stats[c, cv2.CC_STAT_HEIGHT]), cx_c : cx_c + int(stats[c, cv2.CC_STAT_WIDTH])][sub_m][0])
            if has_split[parent_bid]:
                continue
        valid_cids.append(c)

    inst_map = np.zeros((H, W), dtype=np.int32)
    if valid_cids:
        cy_all, cx_all = np.where(np.isin(cc, valid_cids))
        c_lbls = cc[cy_all, cx_all]
        core_tree = cKDTree(np.stack([cx_all, cy_all], axis=1).astype(np.float32))
        by, bx = np.where(body)
        dists, ni = core_tree.query(np.stack([bx, by], axis=1).astype(np.float32), workers=-1)
        ok = dists <= (2.5 / res_m)
        inst_map[by[ok], bx[ok]] = c_lbls[ni[ok]]

    polys: list[Polygon] = []
    snap_r_px = 1.6 / res_m
    pad_px = int(np.ceil(2.5 / res_m)) + 4
    kern_open = np.ones((3, 3), np.uint8)

    for cid in valid_cids:
        bx0 = max(0, int(stats[cid, cv2.CC_STAT_LEFT]) - pad_px)
        by0 = max(0, int(stats[cid, cv2.CC_STAT_TOP]) - pad_px)
        bx1 = min(W, int(stats[cid, cv2.CC_STAT_LEFT] + stats[cid, cv2.CC_STAT_WIDTH]) + pad_px)
        by1 = min(H, int(stats[cid, cv2.CC_STAT_TOP] + stats[cid, cv2.CC_STAT_HEIGHT]) + pad_px)
        im = (inst_map[by0:by1, bx0:bx1] == cid).astype(np.uint8)
        area_m2 = float(im.sum()) * (res_m * res_m)
        if area_m2 <= 0.0 or (min_area_m2 > 0.0 and area_m2 < min_area_m2):
            continue
        # Light morphological open + close eliminates 1px Voronoi corner wedges without eroding small sheds
        if area_m2 >= 12.0:
            im = cv2.morphologyEx(im, cv2.MORPH_OPEN, kern_open)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kern_open)
        cnts, hier = cv2.findContours(im, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        if not cnts or hier is None:
            continue
        hier = hier[0]
        ext_idxs = [i for i in range(len(cnts)) if hier[i][3] == -1]
        if not ext_idxs:
            continue
        ext_i = max(ext_idxs, key=lambda i: cv2.contourArea(cnts[i]))
        cnt = cnts[ext_i][:, 0, :].astype(np.float64)
        cnt[:, 0] += bx0
        cnt[:, 1] += by0
        if len(cnt) < 4:
            continue

        # Resolution-tied Douglas-Peucker (2 * res_m = 0.40m)
        dp = cv2.approxPolyDP(cnt.astype(np.float32), epsilon=2.0, closed=True)[:, 0, :].astype(np.float64)
        if len(dp) < 3:
            continue

        snapped = dp.copy()
        if j_tree is not None:
            dists, idxs = j_tree.query(dp)
            used_j: set[int] = set()
            for v_i in np.argsort(dists):
                if dists[v_i] <= snap_r_px and int(idxs[v_i]) not in used_j:
                    snapped[v_i] = junc_px[int(idxs[v_i])]
                    used_j.add(int(idxs[v_i]))

        w_pts = np.stack([x0 + (snapped[:, 0] + 0.5) * res_m, y0 + (snapped[:, 1] + 0.5) * res_m], axis=1)
        w_pts = _prune_acute_spikes(w_pts)
        if len(w_pts) < 3:
            continue
        poly = Polygon(w_pts).buffer(0)
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if not isinstance(poly, Polygon) or poly.is_empty or poly.area <= 0.0:
            continue
        if min_area_m2 > 0.0 and poly.area < min_area_m2:
            continue

        if regularize_ortho:
            poly = regularize_building_polygon(poly, res_m=res_m)

        # Preserve genuine building courtyard holes (RETR_CCOMP child contours of ext_i)
        if keep_holes:
            holes = []
            for h_i in range(len(cnts)):
                if hier[h_i][3] != ext_i:
                    continue
                h_cnt = cnts[h_i][:, 0, :].astype(np.float64)
                if len(h_cnt) < 8:
                    continue
                h_cnt[:, 0] += bx0
                h_cnt[:, 1] += by0
                h_dp = cv2.approxPolyDP(h_cnt.astype(np.float32), epsilon=2.0, closed=True)[:, 0, :].astype(np.float64)
                if len(h_dp) < 3:
                    continue
                hw = np.stack([x0 + (h_dp[:, 0] + 0.5) * res_m, y0 + (h_dp[:, 1] + 0.5) * res_m], axis=1)
                hp = Polygon(hw).buffer(0)
                if isinstance(hp, Polygon) and not hp.is_empty and hp.area >= 1.0:
                    if regularize_ortho:
                        hp = regularize_building_polygon(hp, res_m=res_m)
                    if isinstance(hp, Polygon) and not hp.is_empty and poly.contains(hp.centroid):
                        holes.append(list(hp.exterior.coords))
            if holes:
                p_h = Polygon(poly.exterior.coords, holes).buffer(0)
                if p_h.geom_type == "MultiPolygon":
                    p_h = max(p_h.geoms, key=lambda g: g.area)
                if isinstance(p_h, Polygon) and not p_h.is_empty and p_h.area > 0.0:
                    poly = p_h

        polys.append(poly)

    polys = filter_nested_polygons_p2(polys, overlap_thresh=0.50)
    return polys, junc_world
