"""Pure-3D EZ-SP (inspired by Geist, Landrieu & Robert, arXiv:2512.00385):
Fast, Lightweight, Learnable Superpoint-Based 3D Point Cloud Segmentation (Zero RGB, Zero DOM).

Three lean stages (< 400k params total, 100% native PyTorch CPU/MPS/CUDA):
  Stage A: `EZSPEmbedder` (< 45k params) — 3-layer residual voxel-graph MLP producing unit-sphere
           8-d semantic embeddings + auxiliary DALES-8 logits, trained with `surrogate_partition_loss`
           (pulls intra-class edges together and carves a margin chasm across inter-class boundaries).
  Stage B: `ezsp_partition` — keeps homogeneous voxel edges `||e_u - e_v|| < tau` and runs our
           `wcc_by_max_propagation` (`pipeline/graph_components.py`), followed by vectorized tiny-
           component merging along minimum embedding distance.
  Stage C: `ezsp_superpoint_features` — aggregates 9-d pure geometry (with TIN-HAG) + 8-d learned
           embeddings (`17-d` node + `5-d` SO(2)-invariant pure-geom edge) for `SuperpointTransformerDALES8`.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .graph_components import connected_components_torch
from .refine import features_9p4, repartition_with_hag


def _neighbor_mean(h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
    """Compute undirected mean neighbor features via native `index_add_` (CPU/MPS/CUDA, zero torch-scatter)."""
    N, C = h.shape
    u = torch.cat([src, dst], dim=0)
    v = torch.cat([dst, src], dim=0)
    agg = torch.zeros((N, C), dtype=h.dtype, device=h.device)
    agg.index_add_(0, v, h[u])
    deg = torch.zeros(N, dtype=h.dtype, device=h.device)
    deg.index_add_(0, v, torch.ones(v.shape[0], dtype=h.dtype, device=h.device))
    return agg / deg.clamp(min=1.0).unsqueeze(1)


class _VoxelGraphBlock(nn.Module):
    """Lightweight Edge-Contrast Residual Block (`h`, `mean_nb`, `h - mean_nb`)."""

    def __init__(self, hid: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(hid * 3, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, hid),
        )
        self.norm = nn.LayerNorm(hid)

    def forward(self, h: torch.Tensor, src: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
        nb = _neighbor_mean(h, src, dst)
        return self.norm(h + self.mlp(torch.cat([h, nb, h - nb], dim=1)))


class EZSPEmbedder(nn.Module):
    """Lightweight (< 45k params) Pure-3D voxel embedding backbone for learnable superpoint partitioning.

    Input:
      - `x_vox (N, 9)`: `[8-d pgeof, log1p(vox_hag)]` (zero RGB)
      - `src, dst (E,)`: undirected 3D voxel graph edges
    Outputs:
      - `emb (N, emb_dim)`: unit L2-normalized semantic embeddings (`||e_u - e_v|| in [0, 2]`)
      - `logits (N, n_cls)`: auxiliary per-voxel DALES-8 logits
    """

    def __init__(self, in_ch: int = 9, emb_dim: int = 8, hid: int = 48, n_layers: int = 3, n_cls: int = 8):
        super().__init__()
        self.in_ch = in_ch
        self.emb_dim = emb_dim
        self.stem = nn.Sequential(
            nn.Linear(in_ch, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
        )
        self.blocks = nn.ModuleList([_VoxelGraphBlock(hid) for _ in range(n_layers)])
        self.emb_head = nn.Linear(hid, emb_dim)
        self.cls_head = nn.Linear(hid, n_cls)

    def forward(
        self, x_vox: torch.Tensor, src: torch.Tensor, dst: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.stem(x_vox)
        for blk in self.blocks:
            h = blk(h, src, dst)
        emb = F.normalize(self.emb_head(h), p=2, dim=-1, eps=1e-6)
        logits = self.cls_head(h)
        return emb, logits


def surrogate_partition_loss(
    emb: torch.Tensor,
    logits: torch.Tensor,
    y_vox: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    cls_w: torch.Tensor | None = None,
    margin: float = 1.0,
    alpha_trans: float = 1.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """EZ-SP differentiable surrogate partition loss:
    Voxel semantic CE + intra-class attraction + inter-class boundary margin repulsion.
    """
    valid_v = y_vox >= 0
    if valid_v.any():
        loss_ce = F.cross_entropy(logits, y_vox, weight=cls_w, ignore_index=-1)
    else:
        loss_ce = logits.sum() * 0.0

    yu, yv = y_vox[src], y_vox[dst]
    valid_e = (yu >= 0) & (yv >= 0)
    if valid_e.any():
        sv, dv = src[valid_e], dst[valid_e]
        same = yu[valid_e] == yv[valid_e]
        diff = ~same
        dist = torch.norm(emb[sv] - emb[dv], p=2, dim=-1)
        loss_same = (dist[same] ** 2).mean() if same.any() else dist.sum() * 0.0
        loss_diff = (F.relu(margin - dist[diff]) ** 2).mean() if diff.any() else dist.sum() * 0.0
    else:
        loss_same = logits.sum() * 0.0
        loss_diff = logits.sum() * 0.0

    loss = loss_ce + alpha_trans * (loss_same + 2.0 * loss_diff)
    stats = dict(
        ce=float(loss_ce.detach()),
        same=float(loss_same.detach()),
        diff=float(loss_diff.detach()),
    )
    return loss, stats


def ezsp_partition(
    emb: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    edge_thresh: float = 0.45,
    min_comp: int = 10,
    n_merge_passes: int = 3,
) -> tuple[np.ndarray, int]:
    """Fast learnable superpoint partitioning using `wcc_by_max_propagation` on learned voxel embeddings.

    1. Keep homogeneous edges where `||emb[u] - emb[v]||_2 < edge_thresh`;
    2. Compute Weakly Connected Components via `connected_components_torch`;
    3. Vectorized merge of tiny components (`< min_comp`) into their most-similar adjacent component.
    """
    N = len(emb)
    if N == 0:
        return np.empty(0, dtype=np.int32), 0
    if len(eu) == 0:
        return np.arange(N, dtype=np.int32), N

    d_e = np.linalg.norm(emb[eu] - emb[ev], axis=1)
    keep = d_e < edge_thresh
    n_cc, sp = connected_components_torch(N, eu[keep], ev[keep])

    # Vectorized tiny-component absorption into most-similar neighbor component
    if min_comp > 1 and n_cc > 1:
        u_bi = np.concatenate([eu, ev])
        v_bi = np.concatenate([ev, eu])
        d_bi = np.concatenate([d_e, d_e])
        for _ in range(n_merge_passes):
            sz = np.bincount(sp, minlength=n_cc)
            small = sz < min_comp
            if not np.any(small) or np.all(small):
                break
            su, sv = sp[u_bi], sp[v_bi]
            # Cross-component edges from a small component to any larger (or >= min_comp) neighbor
            m_cand = small[su] & (su != sv) & (sz[sv] > sz[su])
            if not np.any(m_cand):
                break
            cu, cv, cd = su[m_cand], sv[m_cand], d_bi[m_cand]
            # Sort descending by distance so smallest distance wins last-write!
            order = np.argsort(-cd)
            best_nb = np.arange(n_cc, dtype=np.int32)
            best_nb[cu[order]] = cv[order]
            sp = best_nb[sp]
            _, sp = np.unique(sp, return_inverse=True)
            sp = sp.astype(np.int32)
            n_cc = int(sp.max()) + 1

    return sp, n_cc


def ezsp_partition_wcc(
    vox_pos: np.ndarray,
    gf8: np.ndarray,
    hag: np.ndarray,
    emb: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    cell_m: float = 2.5,
    tau_emb: float = 0.22,
    cos_n: float = 0.90,
    tau_hag: float = 0.18,
    min_comp: int = 12,
    tau_scat: float | None = None,
) -> tuple[np.ndarray, int]:
    """100% Pure-PyTorch EZ-SP partitioner powered by `wcc_by_max_propagation` (`torch-graph-components`).

    Replaces C++ `cut_pursuit` with spatially-bounded (`cell_m`) multi-cue WCC (`emb + normal + HAG`
    + optional `scattering` contrast cut) so single noisy bridge voxels can never chain a building roof
    into adjacent vegetation, followed by vectorized tiny-component absorption (`< min_comp`).
    """
    N = len(emb)
    if N == 0:
        return np.empty(0, dtype=np.int32), 0
    if len(eu) == 0:
        return np.arange(N, dtype=np.int32), N

    lhag = np.log1p(np.clip(hag, 0.0, None)).astype(np.float32)
    nrm = gf8[:, 4:7].astype(np.float32)
    nrm = nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)

    c_ijk = np.floor((vox_pos - vox_pos.min(axis=0)) / cell_m).astype(np.int64)
    cell_id = c_ijk[:, 0] * 1_000_000 + c_ijk[:, 1] * 1_000 + c_ijk[:, 2]

    d_emb = np.linalg.norm(emb[eu] - emb[ev], axis=1)
    dot_n = np.abs(np.sum(nrm[eu] * nrm[ev], axis=1))
    d_hag = np.abs(lhag[eu] - lhag[ev])

    keep = (cell_id[eu] == cell_id[ev]) & (d_emb < tau_emb) & (dot_n > cos_n) & (d_hag < tau_hag)
    if tau_scat is not None:
        scat = gf8[:, 2].astype(np.float32)
        keep = keep & (np.abs(scat[eu] - scat[ev]) < tau_scat)
    S, sp = connected_components_torch(N, eu[keep], ev[keep])

    if min_comp > 1 and S > 1:
        u_bi = np.concatenate([eu, ev])
        v_bi = np.concatenate([ev, eu])
        edge_cost = d_emb + d_hag + (1.0 - dot_n)
        cost_bi = np.concatenate([edge_cost, edge_cost])
        for _ in range(3):
            sz = np.bincount(sp, minlength=S)
            small = sz < min_comp
            if not np.any(small) or np.all(small):
                break
            su_b, sv_b = sp[u_bi], sp[v_bi]
            mc = small[su_b] & (su_b != sv_b) & (sz[sv_b] > sz[su_b])
            if not np.any(mc):
                break
            cu, cv, cd = su_b[mc], sv_b[mc], cost_bi[mc]
            order = np.argsort(-cd)
            best = np.arange(S, dtype=np.int32)
            best[cu[order]] = cv[order]
            sp = best[sp]
            _, sp = np.unique(sp, return_inverse=True)
            sp = sp.astype(np.int32)
            S = int(sp.max()) + 1
    return sp, S


def ezsp_partition_cut_pursuit(
    vox_pos: np.ndarray,
    gf8: np.ndarray,
    hag: np.ndarray,
    emb: np.ndarray,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    emb_w: float = 0.8,
) -> tuple[np.ndarray, int]:
    """Global-energy L0 Cut-Pursuit partitioning on `[6-d geom, log1p(HAG), emb_w * learned_emb]`.

    Unlike single-linkage WCC (where a single noisy bridge voxel can chain an entire roof into the
    surrounding forest), L0 Cut-Pursuit minimizes global partition variance energy so learned EZ-SP
    embeddings carve razor-sharp, chain-free superpoints.
    """
    return repartition_with_hag(vox_pos, gf8, hag, edges, vox_sem=emb, sem_w=emb_w)


def ezsp_superpoint_features(
    vox_pos: np.ndarray,
    gf8: np.ndarray,
    hag: np.ndarray,
    emb: np.ndarray,
    sp: np.ndarray,
    S: int,
    edges: tuple[np.ndarray, np.ndarray, np.ndarray],
    vox_s: float = 0.25,
) -> dict:
    """Build EZ-SP superpoint graph: `17-d` node `[9-d pure geom, 8-d mean learned emb]` + `5-d` pure-geom edge."""
    base = features_9p4(vox_pos, gf8, hag, sp, S, edges, vox_s=vox_s)
    sz = base["sz"]
    inv_sz = 1.0 / np.maximum(sz, 1.0)
    D = emb.shape[1]
    sp_emb = np.zeros((S, D), dtype=np.float32)
    for d in range(D):
        sp_emb[:, d] = np.bincount(sp, weights=emb[:, d], minlength=S) * inv_sz
    base["sp_emb"] = sp_emb
    base["x17"] = np.column_stack([base["x9"], sp_emb]).astype(np.float32)
    return base
