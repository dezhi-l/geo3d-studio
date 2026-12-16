"""3D-Native Visual Feature Lifting (Route B):
Lifts frozen 2D DINOv3-SAT dense patch features directly onto 3D superpoint nodes via
Z-Buffer top-down visibility gating — ZERO 2D segmentation masks, ZERO 2D->3D back-projection!

Physics:
  - Every 3D voxel `(x, y, z)` checks its height against the local top-surface `Z_max(x, y)`.
  - If `Z_max - z < dz_occl` (default 1.0m): the voxel is visible to the top-down orthophoto (`vis=1`),
    so it bilinearly samples the 2D DINOv3 feature map.
  - If `Z_max - z >= dz_occl`: the voxel is occluded by overhanging tree canopy or eaves (`vis=0`),
    so its visual feature is strictly zeroed (never contaminated by canopy green!).
  - Superpoints aggregate ONLY visible voxels -> `[vis_ratio, mean_visible_dino_pca]`.
  - When no orthophoto is available at inference time, setting `vis=0` seamlessly falls back to Pure-3D SPT.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def compute_topdown_visibility(
    xyz: np.ndarray,
    cell_m: float = 0.4,
    dz_occl: float = 1.0,
) -> np.ndarray:
    """Compute top-down Z-buffer visibility mask `(N,) bool` for 3D points/voxels.

    Points within `dz_occl` meters of the highest point in their `(cell_m x cell_m)` XY column
    are marked visible (`True`); lower occluded points (e.g. roof under overhanging tree canopy,
    wall foot under eave) are marked occluded (`False`).
    """
    N = len(xyz)
    if N == 0:
        return np.zeros(0, dtype=bool)
    x0, y0 = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    gx = np.floor((xyz[:, 0] - x0) / cell_m).astype(np.int64)
    gy = np.floor((xyz[:, 1] - y0) / cell_m).astype(np.int64)
    stride_x = int(gy.max()) + 2
    key = gx * stride_x + gy
    _, inv = np.unique(key, return_inverse=True)
    M = int(inv.max()) + 1
    z_f = xyz[:, 2].astype(np.float64)
    z_max = np.full(M, -np.inf, dtype=np.float64)
    np.maximum.at(z_max, inv, z_f)
    return (z_max[inv] - z_f) < dz_occl


def fit_pca_projection(
    feats_list: list[np.ndarray],
    out_dim: int = 24,
    max_samples: int = 50_000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit zero-leakage PCA projection strictly on training-tile DINOv3 patch tokens.

    Args:
      feats_list: list of `(C, h, w)` or `(N, C)` float arrays from training tiles ONLY.
    Returns:
      `(mean (C,) float32, proj (C, out_dim) float32)` such that `z = (x - mean) @ proj`.
    """
    rows = []
    for f in feats_list:
        arr = np.asarray(f, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.reshape(arr.shape[0], -1).T  # (h*w, C)
        rows.append(arr)
    X = np.vstack(rows)
    if len(X) > max_samples:
        rng = np.random.default_rng(seed)
        X = X[rng.choice(len(X), size=max_samples, replace=False)]
    mean = X.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xc = (X - mean).astype(np.float32)
    # Economy SVD via covariance (C=1024 -> 1024x1024 eigendecomposition takes <0.05s!)
    cov = (Xc.T @ Xc) / max(len(Xc) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov.astype(np.float64))
    order = np.argsort(eigvals)[::-1][:out_dim]
    proj = eigvecs[:, order].astype(np.float32)
    return mean, proj


def apply_pca_map(feat_chw: np.ndarray, mean: np.ndarray, proj: np.ndarray) -> np.ndarray:
    """Project `(C, h, w)` dense feature map to `(out_dim, h, w)` float32."""
    C, h, w = feat_chw.shape
    flat = feat_chw.reshape(C, -1).T.astype(np.float32)
    out = (flat - mean[None, :]) @ proj
    return out.T.reshape(proj.shape[1], h, w).astype(np.float32)


def sample_2d_feature_map(
    xy: np.ndarray,
    feat_dhw: np.ndarray,
    x0: float,
    y0: float,
    pixel_size_m: float,
) -> np.ndarray:
    """Bilinearly sample `(D, H, W)` 2D feature map at world coordinates `xy (N, 2)` -> `(N, D)` float32."""
    D, H, W = feat_dhw.shape
    if len(xy) == 0:
        return np.zeros((0, D), dtype=np.float32)
    # Pixel center convention: pixel index i spans [i, i+1), center at i + 0.5
    u = (xy[:, 0] - x0) / pixel_size_m
    v = (xy[:, 1] - y0) / pixel_size_m
    # Normalize to [-1, 1] for F.grid_sample(align_corners=False)
    gn_x = (u / W) * 2.0 - 1.0
    gn_y = (v / H) * 2.0 - 1.0
    grid = torch.from_numpy(np.stack([gn_x, gn_y], axis=-1).astype(np.float32)).view(1, -1, 1, 2)
    f_t = torch.from_numpy(np.ascontiguousarray(feat_dhw, dtype=np.float32)).unsqueeze(0)
    sampled = F.grid_sample(f_t, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return sampled[0, :, :, 0].T.numpy().astype(np.float32)


def lift_2d_features_to_voxels(
    vox_world: np.ndarray,
    feat_dhw: np.ndarray,
    x0: float,
    y0: float,
    pixel_size_m: float,
    cell_m: float = 0.4,
    dz_occl: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D feature map `(D, H, W)` onto 3D voxels with Z-buffer visibility gating.

    Returns:
      - `vox_feat (N, D)` float32: sampled visual feature for visible voxels, strictly 0 for occluded voxels;
      - `vox_vis (N,)` bool: top-down Z-buffer visibility mask.
    """
    D = feat_dhw.shape[0]
    vis = compute_topdown_visibility(vox_world, cell_m=cell_m, dz_occl=dz_occl)
    vox_feat = np.zeros((len(vox_world), D), dtype=np.float32)
    if np.any(vis):
        vox_feat[vis] = sample_2d_feature_map(vox_world[vis, :2], feat_dhw, x0, y0, pixel_size_m)
    return vox_feat, vis


def lift_2d_features_to_superpoints(
    vox_world: np.ndarray,
    vox_sp: np.ndarray,
    n_sp: int,
    feat_dhw: np.ndarray,
    x0: float,
    y0: float,
    pixel_size_m: float,
    cell_m: float = 0.4,
    dz_occl: float = 1.0,
    precomputed: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Lift 2D feature map `(D, H, W)` onto 3D superpoints with Z-buffer visibility gating.

    Returns:
      - `sp_feat (n_sp, D)` float32: mean visual feature over VISIBLE voxels in each superpoint
        (strictly 0 for fully occluded superpoints);
      - `sp_vis (n_sp,)` float32: fraction of visible voxels in each superpoint, in `[0, 1]`.
    """
    if precomputed is not None:
        vox_feat, vis = precomputed
        D = vox_feat.shape[1]
    else:
        vox_feat, vis = lift_2d_features_to_voxels(
            vox_world, feat_dhw, x0, y0, pixel_size_m, cell_m=cell_m, dz_occl=dz_occl
        )
        D = feat_dhw.shape[0]
    tot_cnt = np.bincount(vox_sp, minlength=n_sp).astype(np.float32)
    vis_cnt = np.bincount(vox_sp[vis], minlength=n_sp).astype(np.float32)
    sp_vis = np.where(tot_cnt > 0, vis_cnt / np.maximum(tot_cnt, 1.0), 0.0).astype(np.float32)

    sp_feat = np.zeros((n_sp, D), dtype=np.float32)
    if np.any(vis):
        sp_v = vox_sp[vis]
        vox_feat_vis = vox_feat[vis]
        inv_vc = np.where(vis_cnt > 0, 1.0 / np.maximum(vis_cnt, 1.0), 0.0).astype(np.float32)
        for d in range(D):
            sp_feat[:, d] = np.bincount(sp_v, weights=vox_feat_vis[:, d], minlength=n_sp) * inv_vc

    return sp_feat, sp_vis


def extract_dinov3_map_tiled(
    rgb_u8: np.ndarray,
    extractor,
    pixel_size_m: float = 0.1,
    tile_size: int = 512,
    stride: int = 256,
) -> tuple[np.ndarray, float]:
    """Extract seamless `(1024, H//16, W//16)` DINOv3-SAT map with 50% overlap at native `pixel_size_m`.

    At native 0.1m/px, each ViT-L/16 patch token covers 1.6m x 1.6m (4x finer area resolution than 0.2m/px).
    """
    H, W, _ = rgb_u8.shape
    H16, W16 = (H // 16) * 16, (W // 16) * 16
    hf, wf = H16 // 16, W16 // 16
    t_p = tile_size // 16
    feat_acc = np.zeros((1024, hf, wf), dtype=np.float32)
    w_acc = np.zeros((1, hf, wf), dtype=np.float32)

    ys = list(range(0, max(H16 - tile_size, 0) + 1, stride))
    if not ys or ys[-1] != max(H16 - tile_size, 0):
        ys.append(max(H16 - tile_size, 0))
    xs = list(range(0, max(W16 - tile_size, 0) + 1, stride))
    if not xs or xs[-1] != max(W16 - tile_size, 0):
        xs.append(max(W16 - tile_size, 0))

    for y0 in ys:
        for x0 in xs:
            tile = np.asarray(rgb_u8[y0 : y0 + tile_size, x0 : x0 + tile_size], dtype=np.uint8)
            f = extractor.extract_dense(tile).squeeze(0).numpy()
            fy, fx = y0 // 16, x0 // 16
            feat_acc[:, fy : fy + t_p, fx : fx + t_p] += f
            w_acc[:, fy : fy + t_p, fx : fx + t_p] += 1.0

    return feat_acc / np.maximum(w_acc, 1.0), pixel_size_m * 16.0


def apply_visual_modality_dropout(
    x: torch.Tensor,
    geom_dim: int = 9,
    drop_p: float = 0.40,
    training: bool = True,
) -> torch.Tensor:
    """Randomly zero visual channels `[geom_dim:]` (vis + DINO PCA) per-graph or per-node during training.

    Uses 50% graph-level dropout (teaches full DOM-absent fallback) + 50% node-level dropout
    (teaches robustness to partial occlusion / shadowed roofs), never touching the 9-d 3D geometry!
    """
    if (not training) or drop_p <= 0.0 or x.shape[1] <= geom_dim:
        return x
    dev = x.device
    # Graph-level drop with prob drop_p * 0.5
    if float(torch.rand(1, device=dev)) < (drop_p * 0.5):
        out = x.clone()
        out[:, geom_dim:] = 0.0
        return out
    # Node-level drop on remaining graphs with prob drop_p * 0.5
    keep = (torch.rand((x.shape[0], 1), device=dev) >= (drop_p * 0.5)).float()
    return torch.cat([x[:, :geom_dim], x[:, geom_dim:] * keep], dim=1)
