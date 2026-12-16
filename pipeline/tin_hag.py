"""Stage-0 & Stage-1.5: Offset-Subtracted 0.25m Superpoint Graph Builder + Zero-Parameter Delaunay TIN HAG."""
from __future__ import annotations

from collections import deque

import cv2
import numpy as np
import pgeof
import torch
from pycut_pursuit.cp_d0_dist import cp_d0_dist
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree

from .config import PGEOF_INV_COLS, PROFILE_1TO500
from .graph_components import connected_components_torch


def run_cp(
    pos: np.ndarray,
    feat: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    ew: np.ndarray,
    reg: float,
    sw: float,
    min_comp: int,
) -> tuple[np.ndarray, int]:
    """L0 Cut-Pursuit superpoint partition on sparse voxel graph."""
    N = len(pos)
    order = np.argsort(eu, kind="mergesort")
    eu_s = eu[order]
    ev_s = ev[order].astype(np.uint32)
    ew_s = (ew[order] * reg).astype(np.float32)
    counts = np.bincount(eu_s, minlength=N)
    src_csr = np.zeros(N + 1, dtype=np.uint32)
    np.cumsum(counts, out=src_csr[1:])

    x = np.hstack([pos - pos.mean(0, keepdims=True), feat]).astype(np.float32)
    n_dim, n_feat = pos.shape[1], feat.shape[1]
    coor_w = np.ones(n_dim + n_feat, dtype=np.float32)
    coor_w[:n_dim] *= sw

    sp, _, clusters = cp_d0_dist(
        n_dim + n_feat,
        np.asfortranarray(x.T),
        src_csr,
        ev_s,
        edge_weights=ew_s,
        vert_weights=np.ones(N, dtype=np.float32),
        coor_weights=coor_w,
        min_comp_weight=float(min_comp),
        cp_dif_tol=1e-2,
        cp_it_max=15,
        split_damp_ratio=0.7,
        verbose=False,
        max_num_threads=8,
        balance_parallel_split=True,
        compute_Time=False,
        compute_List=True,
        compute_Graph=False,
    )
    return sp.astype(np.int32), len(clusters)


def compute_radius_capped_pgeof(pos: np.ndarray, dists: np.ndarray, nn: np.ndarray, r_max: float) -> np.ndarray:
    """Compute 8-dim dimensionless pgeof with physical radius cap r_max (keeps >=5 nearest if sparse)."""
    N, k = nn.shape
    keep = dists <= r_max
    keep[:, :min(5, k)] = True
    counts = keep.sum(axis=1).astype(np.uint32)
    nn_ptr = np.zeros(N + 1, dtype=np.uint32)
    np.cumsum(counts, out=nn_ptr[1:])
    nn_flat = np.ascontiguousarray(nn[keep].astype(np.uint32))
    gf_all = np.nan_to_num(
        pgeof.compute_features(np.ascontiguousarray(pos, dtype=np.float32), nn_flat, nn_ptr, k_min=5, verbose=False),
        0.0,
    ).astype(np.float32)
    gf_all[:, 6] = np.abs(gf_all[:, 6])  # |nz|
    return np.ascontiguousarray(gf_all[:, PGEOF_INV_COLS], dtype=np.float32)


def physical_local_z_features(
    sp_pos: np.ndarray,
    z_min_sp: np.ndarray,
    radii: tuple[float, ...] = (4.0, 14.0, 35.0),
) -> tuple[list[np.ndarray], np.ndarray]:
    """Density-independent local relative height (min & p10) on uniform 1.0m / 2.0m XY grids."""
    xy = sp_pos[:, :2]
    x_min, y_min = float(xy[:, 0].min()), float(xy[:, 1].min())
    x_max, y_max = float(xy[:, 0].max()), float(xy[:, 1].max())

    W1 = int(np.floor(x_max - x_min)) + 3
    H1 = int(np.floor(y_max - y_min)) + 3
    gx1 = np.clip(np.floor(xy[:, 0] - x_min).astype(np.int32) + 1, 0, W1 - 1)
    gy1 = np.clip(np.floor(xy[:, 1] - y_min).astype(np.int32) + 1, 0, H1 - 1)

    grid_zmin = np.full((H1, W1), 1e9, dtype=np.float32)
    np.minimum.at(grid_zmin, (gy1, gx1), z_min_sp.astype(np.float32))

    gx2 = np.floor((xy[:, 0] - x_min) / 2.0).astype(np.int64)
    gy2 = np.floor((xy[:, 1] - y_min) / 2.0).astype(np.int64)
    key2 = gx2 * 100000 + gy2
    u_keys, inv2 = np.unique(key2, return_inverse=True)
    M2 = len(u_keys)
    cell_z2 = np.full(M2, 1e9, dtype=np.float32)
    np.minimum.at(cell_z2, inv2, z_min_sp.astype(np.float32))
    cnt2 = np.maximum(np.bincount(inv2, minlength=M2), 1)
    cell_x2 = np.bincount(inv2, weights=xy[:, 0], minlength=M2) / cnt2
    cell_y2 = np.bincount(inv2, weights=xy[:, 1], minlength=M2) / cnt2
    tree2 = cKDTree(np.stack([cell_x2, cell_y2], axis=1))

    z_rel_feats = []
    for rad in radii:
        r_px = max(1, int(round(rad)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
        z_lo = cv2.erode(grid_zmin, ker)[gy1, gx1]
        z_lo = np.where(z_lo < 1e8, z_lo, z_min_sp)

        k_est = min(M2, max(12, int(np.ceil(np.pi * (rad / 2.0) ** 2 * 1.15))))
        d2, i2 = tree2.query(np.stack([cell_x2, cell_y2], axis=1), k=k_est, workers=-1)
        if d2.ndim == 1:
            d2, i2 = d2[:, None], i2[:, None]
        z_nb = np.where(d2 <= rad, cell_z2[i2], np.nan)
        z_p10 = np.nanpercentile(z_nb, 10, axis=1).astype(np.float32)[inv2]

        z_rel_feats.append(np.log1p(np.maximum(0.0, sp_pos[:, 2] - z_lo)).astype(np.float32))
        z_rel_feats.append(np.log1p(np.maximum(0.0, sp_pos[:, 2] - z_p10)).astype(np.float32))

    ker4 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    z_lo4 = cv2.erode(grid_zmin, ker4)[gy1, gx1]
    z_lo4 = np.where(z_lo4 < 1e8, z_lo4, z_min_sp)
    z_rel_4m = np.maximum(0.0, sp_pos[:, 2] - z_lo4).astype(np.float32)
    return z_rel_feats, z_rel_4m


def build_tile_graph(
    xyz_raw: np.ndarray,
    rgb_raw: np.ndarray | None = None,
    rx0: float | None = None,
    ry0: float | None = None,
    gt_b_raw: np.ndarray | None = None,
    gt_e_raw: np.ndarray | None = None,
    cfg: dict = PROFILE_1TO500,
    keep_raw_map: bool = False,
    keep_voxel_map: bool = False,
) -> dict | None:
    """Build offset-subtracted 0.25m physical-meter 3D superpoint graph (float64 offset -> float32 local)."""
    vox_s = cfg["vox_s"]
    if rx0 is None:
        rx0 = float(xyz_raw[:, 0].min())
    if ry0 is None:
        ry0 = float(xyz_raw[:, 1].min())
    z0 = float(xyz_raw[:, 2].min())

    loc = (xyz_raw.astype(np.float64) - np.array([rx0, ry0, z0], dtype=np.float64)).astype(np.float32)
    grid = np.floor(loc / vox_s).astype(np.int32)
    _, rep, inv = np.unique(grid, axis=0, return_index=True, return_inverse=True)
    N = len(rep)
    if N < 500:
        return None

    if rgb_raw is None:
        rgb_raw = np.full((len(xyz_raw), 3), 0.5, dtype=np.float32)

    cnt = np.bincount(inv, minlength=N).astype(np.float32)
    pos = np.zeros((N, 3), dtype=np.float32)
    rgb = np.zeros((N, 3), dtype=np.float32)
    for ax in range(3):
        pos[:, ax] = np.bincount(inv, weights=loc[:, ax], minlength=N) / cnt
        rgb[:, ax] = np.bincount(inv, weights=rgb_raw[:, ax], minlength=N) / cnt

    tree = cKDTree(pos)
    dists, nn = tree.query(pos, k=cfg["pgeof_k"], workers=-1)
    gf8 = compute_radius_capped_pgeof(pos, dists, nn, r_max=cfg["pgeof_rmax"])

    k_g = 10
    nb_u = np.repeat(np.arange(N, dtype=np.int32), k_g - 1)
    nb_v = nn[:, 1:k_g].ravel().astype(np.int32)
    nb_d = dists[:, 1:k_g].ravel().astype(np.float32)
    keep_e = (nb_u < nb_v) & (nb_d < cfg["cp_dmax"])
    eu, ev, ed = nb_u[keep_e], nb_v[keep_e], nb_d[keep_e]
    ew = 1.0 / (ed / vox_s + 0.1)

    p_feat = np.column_stack([rgb * 1.5, gf8[:, 1], gf8[:, 2], gf8[:, 3], gf8[:, 4], gf8[:, 5], gf8[:, 6]]).astype(np.float32)
    sp, S = run_cp(pos, p_feat, eu, ev, ew, reg=cfg["cp_reg"], sw=cfg["cp_sw"], min_comp=cfg["cp_min_comp"])

    sz = np.bincount(sp, minlength=S).astype(np.float32)
    inv_sz = 1.0 / np.maximum(sz, 1.0)
    sp_pos = np.zeros((S, 3), dtype=np.float32)
    sp_rgb = np.zeros((S, 3), dtype=np.float32)
    sp_rgb_sq = np.zeros((S, 3), dtype=np.float32)
    for ax in range(3):
        sp_pos[:, ax] = np.bincount(sp, weights=pos[:, ax], minlength=S) * inv_sz
        sp_rgb[:, ax] = np.bincount(sp, weights=rgb[:, ax], minlength=S) * inv_sz
        sp_rgb_sq[:, ax] = np.bincount(sp, weights=rgb[:, ax] ** 2, minlength=S) * inv_sz
    sp_rgb_std = np.sqrt(np.maximum(sp_rgb_sq - sp_rgb ** 2, 0.0))

    sp_gf = np.zeros((S, 8), dtype=np.float32)
    for fi in range(8):
        sp_gf[:, fi] = np.bincount(sp, weights=gf8[:, fi], minlength=S) * inv_sz
    sp_gf_std = np.zeros((S, 5), dtype=np.float32)
    for j, fi in enumerate([0, 1, 2, 3, 6]):
        sq = np.bincount(sp, weights=gf8[:, fi] ** 2, minlength=S) * inv_sz
        sp_gf_std[:, j] = np.sqrt(np.maximum(sq - sp_gf[:, fi] ** 2, 0.0))

    z_min_sp = np.full(S, 1e9, dtype=np.float32)
    z_max_sp = np.full(S, -1e9, dtype=np.float32)
    x_min_sp = np.full(S, 1e9, dtype=np.float32)
    x_max_sp = np.full(S, -1e9, dtype=np.float32)
    y_min_sp = np.full(S, 1e9, dtype=np.float32)
    y_max_sp = np.full(S, -1e9, dtype=np.float32)
    np.minimum.at(z_min_sp, sp, pos[:, 2])
    np.maximum.at(z_max_sp, sp, pos[:, 2])
    np.minimum.at(x_min_sp, sp, pos[:, 0])
    np.maximum.at(x_max_sp, sp, pos[:, 0])
    np.minimum.at(y_min_sp, sp, pos[:, 1])
    np.maximum.at(y_max_sp, sp, pos[:, 1])
    z_span = np.maximum(0.0, z_max_sp - z_min_sp)
    xy_span = np.hypot(np.maximum(0.0, x_max_sp - x_min_sp), np.maximum(0.0, y_max_sp - y_min_sp))
    area_m2 = sz * (vox_s * vox_s)

    z_rel_feats, z_rel_4m = physical_local_z_features(sp_pos, z_min_sp, radii=(4.0, 14.0, 35.0))

    r_c, g_c, b_c = sp_rgb[:, 0], sp_rgb[:, 1], sp_rgb[:, 2]
    node_x = np.column_stack([
        sp_rgb,
        sp_rgb_std,
        2.0 * g_c - r_c - b_c,
        g_c - r_c,
        (r_c + g_c + b_c) / 3.0,
        sp_gf,
        sp_gf_std,
        *z_rel_feats,
        np.log1p(area_m2),
        np.log1p(z_span),
        np.log1p(xy_span),
        z_span / (xy_span + 0.5),
        sp_gf[:, 1] * (1.0 - sp_gf[:, 2]),
    ]).astype(np.float32)

    su, sv = sp[eu], sp[ev]
    m_diff = su != sv
    su, sv = su[m_diff], sv[m_diff]
    a_s, b_s = np.minimum(su, sv), np.maximum(su, sv)
    ek = a_s.astype(np.int64) * S + b_s.astype(np.int64)
    _, ui = np.unique(ek, return_index=True)
    eu_sp = a_s[ui].astype(np.int64)
    ev_sp = b_s[ui].astype(np.int64)
    src = np.concatenate([eu_sp, ev_sp])
    dst = np.concatenate([ev_sp, eu_sp])
    edge_index = np.stack([src, dst], axis=0)

    dpos = sp_pos[dst] - sp_pos[src]
    dist3 = np.linalg.norm(dpos, axis=1, keepdims=True)
    dpos_n = dpos / np.maximum(dist3, 1e-4)
    n_u = sp_gf[src, 4:7]
    n_v = sp_gf[dst, 4:7]
    ndot = np.abs(np.sum(n_u * n_v, axis=1, keepdims=True))
    rgb_d = np.linalg.norm(sp_rgb[dst] - sp_rgb[src], axis=1, keepdims=True)
    plan_d = np.abs(sp_gf[dst, 1:2] - sp_gf[src, 1:2])
    vert_d = np.abs(sp_gf[dst, 3:4] - sp_gf[src, 3:4])
    edge_attr = np.hstack([dpos_n, np.log1p(dist3), ndot, rgb_d, plan_d, vert_d]).astype(np.float32)

    out = dict(
        x=torch.from_numpy(node_x),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_attr),
        sz=torch.from_numpy(sz),
        sp_pos=torch.from_numpy(sp_pos),
        n_sp=S,
        rx0=rx0,
        ry0=ry0,
        z0=z0,
    )

    if gt_b_raw is not None and gt_e_raw is not None:
        gt_b = np.bincount(inv, weights=gt_b_raw, minlength=N) / cnt
        gt_e = np.bincount(inv, weights=gt_e_raw, minlength=N) / cnt
        sp_gt_b = np.bincount(sp, weights=gt_b, minlength=S) * inv_sz
        sp_gt_e = np.bincount(sp, weights=gt_e, minlength=S) * inv_sz
        sp_nz, sp_plan, sp_scat, sp_vert = sp_gf[:, 6], sp_gf[:, 1], sp_gf[:, 2], sp_gf[:, 3]
        y = np.full(S, -1, dtype=np.int64)
        m_gnd = (sp_gt_b <= 0.05) & (sp_gt_e <= 0.10) & (z_rel_4m <= 0.9) & (sp_nz >= 0.60)
        y[m_gnd] = 0
        m_veg = (sp_gt_b <= 0.05) & (sp_gt_e <= 0.10) & (~m_gnd)
        y[m_veg] = 1
        z_rel_35m = np.expm1(z_rel_feats[4])
        m_roof = (sp_gt_b >= 0.65) & (z_rel_35m >= 1.2) & (sp_nz >= 0.45) & (sp_plan >= 0.30)
        m_wall = (
            ((sp_gt_b >= 0.20) | (sp_gt_e >= 0.45))
            & (z_rel_35m >= 0.8)
            & (sp_vert >= 0.60)
            & (sp_plan >= 0.40)
            & (sp_scat <= 0.22)
            & (~m_roof)
        )
        y[m_roof | m_wall] = 7
        out["y"] = torch.from_numpy(y)

    if keep_raw_map:
        out["raw_sp"] = sp[inv]
        out["z_raw"] = xyz_raw[:, 2].astype(np.float32)
    if keep_voxel_map:
        out["vox_inv"] = inv
        out["vox_gf8"] = gf8
        out["vox_edges"] = (eu, ev, ew)
        out["vox_pos"] = pos
        out["vox_rgb"] = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
        out["vox_sp"] = sp
    return out


def filter_connected_ground(is_gnd: np.ndarray, edge_index: np.ndarray, area_m2: np.ndarray) -> np.ndarray:
    """Keep ground connected components forming the main terrain skeleton (auto-drops isolated rooftop leaks)."""
    S = len(is_gnd)
    if not np.any(is_gnd):
        return is_gnd
    u, v = edge_index[0], edge_index[1]
    mg = is_gnd[u] & is_gnd[v]
    n_cc, labels = connected_components_torch(S, u[mg], v[mg])
    gnd_area = np.bincount(labels, weights=np.where(is_gnd, area_m2, 0.0), minlength=n_cc)
    max_a = float(gnd_area.max())
    if max_a <= 0.0:
        return is_gnd
    keep_cc = gnd_area >= 0.01 * max_a
    return is_gnd & keep_cc[labels]


def delaunay_tin_hag(
    sp_pos: np.ndarray,
    p_gnd: np.ndarray,
    gnd_clean: np.ndarray,
    grid_m: float = 2.0,
) -> np.ndarray:
    """Zero-parameter Delaunay TIN linear terrain interpolation from connected ground skeleton (~0.018s/tile)."""
    xy, z = sp_pos[:, :2], sp_pos[:, 2]
    gi = np.where(gnd_clean)[0]
    if len(gi) < 4:
        return np.zeros(len(z), dtype=np.float32)

    gxy, gz, gw = xy[gi], z[gi], (p_gnd[gi] ** 2).astype(np.float64)
    gx = np.floor(gxy[:, 0] / grid_m).astype(np.int64)
    gy = np.floor(gxy[:, 1] / grid_m).astype(np.int64)
    _, inv = np.unique(gx * 1000000 + gy, return_inverse=True)
    M = int(inv.max()) + 1
    ws = np.bincount(inv, weights=gw, minlength=M)
    ux = np.bincount(inv, weights=gxy[:, 0] * gw, minlength=M) / np.maximum(ws, 1e-9)
    uy = np.bincount(inv, weights=gxy[:, 1] * gw, minlength=M) / np.maximum(ws, 1e-9)
    uz = (np.bincount(inv, weights=gz * gw, minlength=M) / np.maximum(ws, 1e-9)).astype(np.float32)

    if M < 4:
        return np.zeros(len(z), dtype=np.float32)
    tin = LinearNDInterpolator(np.stack([ux, uy], axis=1), uz)
    dtm = tin(xy).astype(np.float32)
    nan_m = ~np.isfinite(dtm)
    if nan_m.any():
        tree = cKDTree(np.stack([ux, uy], axis=1))
        _, ni = tree.query(xy[nan_m], workers=-1)
        dtm[nan_m] = uz[ni]
    return np.maximum(0.0, z - dtm).astype(np.float32)
