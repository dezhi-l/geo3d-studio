"""Stage-2.5: Lightweight Voxel-Level Residual Fine Classifier (VoxelRefinerMLP).

Targets superpoint-level failure modes that cannot be split by HAG alone:
  1. Wall-foot voxels (HAG ~ 0-1m, high verticality & planarity) merged into ground superpoints.
  2. Overhanging tree-crown voxels (high scattering, low planarity) merged into roof superpoints.

Input per 0.25m voxel (10 dims, pure geometry + superpoint context, ZERO RGB):
  - log1p(vox_hag)                                    (1)
  - vox_gf8: lin, plan, scat, vert, |nz|, curv        (6)
  - sp_probs: [P_sp(ground), P_sp(veg), P_sp(bldg)]   (3)

Architecture:
  Residual MLP: logits = log(sp_probs + eps) + delta_mlp(norm(x))
  Last layer is zero-initialized so the model starts at the exact superpoint prediction
  and only learns targeted voxel-level corrections where local geometry contradicts the superpoint.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 3-class compact mapping <-> official DALES-8 {0: ground, 1: veg, 7: building}
COMPACT_TO_DALES8 = np.array([0, 1, 7], dtype=np.int64)
VOX_GF8_COLS = [0, 1, 2, 3, 6, 7]  # lin, plan, scat, vert, |nz|, curv


def build_voxel_features(
    vox_hag: np.ndarray,
    vox_gf8: np.ndarray,
    sp_probs_dales8: np.ndarray,
    vox_sp: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble (N, 10) voxel features and (N, 3) aligned superpoint probabilities [gnd, veg, bldg]."""
    sp_p3 = sp_probs_dales8[:, [0, 1, 7]].astype(np.float32)
    sp_p3 = sp_p3 / np.maximum(sp_p3.sum(axis=1, keepdims=True), 1e-6)
    vox_p3 = sp_p3[vox_sp]
    feats = np.column_stack([
        np.log1p(np.maximum(0.0, vox_hag)).astype(np.float32),
        vox_gf8[:, VOX_GF8_COLS].astype(np.float32),
        vox_p3,
    ]).astype(np.float32)
    return feats, vox_p3


class VoxelRefinerMLP(nn.Module):
    """Lightweight residual MLP (~5k params) that refines superpoint probabilities per voxel."""

    def __init__(self, in_ch: int = 10, hid: int = 64, n_cls: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_ch, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
        )
        self.delta = nn.Linear(hid, n_cls)
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, x_norm: torch.Tensor, sp_p3: torch.Tensor) -> torch.Tensor:
        base_logits = torch.log(sp_p3.clamp(min=1e-4))
        return base_logits + self.delta(self.net(x_norm))


def train_voxel_refiner(
    feats_list: list[np.ndarray],
    sp_p3_list: list[np.ndarray],
    y3_list: list[np.ndarray],
    epochs: int = 15,
    batch_size: int = 8192,
    lr: float = 3e-3,
    device: torch.device | None = None,
    seed: int = 42,
) -> tuple[VoxelRefinerMLP, torch.Tensor, torch.Tensor]:
    """Train VoxelRefinerMLP on valid voxels (y3 in {0, 1, 2}; -1 ignored) with auto class weights."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    X = np.concatenate(feats_list, axis=0)
    P = np.concatenate(sp_p3_list, axis=0)
    Y = np.concatenate(y3_list, axis=0)
    valid = (Y >= 0) & (Y < 3)
    X, P, Y = X[valid], P[valid], Y[valid]

    mu = torch.from_numpy(X.mean(axis=0, keepdims=True).astype(np.float32))
    sd = torch.from_numpy(np.maximum(X.std(axis=0, keepdims=True), 1e-4).astype(np.float32))

    cnt = np.bincount(Y, minlength=3).astype(np.float64)
    w_cls = np.sqrt(cnt.max() / np.maximum(cnt, 1.0))
    w_cls = (w_cls / w_cls.mean()).astype(np.float32)

    torch.manual_seed(seed)
    model = VoxelRefinerMLP(in_ch=X.shape[1], hid=64, n_cls=3).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    w_t = torch.from_numpy(w_cls).to(device)

    X_t = (torch.from_numpy(X) - mu) / sd
    P_t = torch.from_numpy(P)
    Y_t = torch.from_numpy(Y.astype(np.int64))
    N = len(Y_t)
    rng = np.random.default_rng(seed)

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(N)
        for s in range(0, N, batch_size):
            idx = perm[s : s + batch_size]
            xb = X_t[idx].to(device)
            pb = P_t[idx].to(device)
            yb = Y_t[idx].to(device)
            opt.zero_grad()
            logits = model(xb, pb)
            loss = F.cross_entropy(logits, yb, weight=w_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    model.eval()
    return model, mu, sd


def boundary_voxel_mask(vox_sp: np.ndarray, vox_edges: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """Return boolean mask (N,) of voxels touching at least one neighbor from a different superpoint."""
    eu, ev, _ = vox_edges
    diff = vox_sp[eu] != vox_sp[ev]
    mask = np.zeros(len(vox_sp), dtype=bool)
    mask[eu[diff]] = True
    mask[ev[diff]] = True
    return mask


@torch.inference_mode()
def predict_voxel_dales8(
    model: VoxelRefinerMLP,
    mu: torch.Tensor,
    sd: torch.Tensor,
    vox_hag: np.ndarray,
    vox_gf8: np.ndarray,
    sp_probs_dales8: np.ndarray,
    vox_sp: np.ndarray,
    device: torch.device | None = None,
    chunk_size: int = 131072,
    boundary_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Run batched voxel-level refinement and return DALES-8 class predictions (0=gnd, 1=veg, 7=bldg).

    If `boundary_mask` is provided, only voxels where `boundary_mask == True` are refined; interior
    superpoint voxels strictly preserve the superpoint argmax.
    """
    if device is None:
        device = next(model.parameters()).device
    feats, vox_p3 = build_voxel_features(vox_hag, vox_gf8, sp_probs_dales8, vox_sp)
    base_pred = COMPACT_TO_DALES8[vox_p3.argmax(axis=1)]
    if boundary_mask is not None:
        idx = np.flatnonzero(boundary_mask)
        if len(idx) == 0:
            return base_pred
        out = base_pred.copy()
        model.eval()
        for s in range(0, len(idx), chunk_size):
            sl = idx[s : s + chunk_size]
            xb = ((torch.from_numpy(feats[sl]) - mu) / sd).to(device)
            pb = torch.from_numpy(vox_p3[sl]).to(device)
            out[sl] = COMPACT_TO_DALES8[model(xb, pb).argmax(dim=1).cpu().numpy()]
        return out

    N = len(feats)
    out = np.empty(N, dtype=np.int64)
    model.eval()
    for s in range(0, N, chunk_size):
        e = min(N, s + chunk_size)
        xb = ((torch.from_numpy(feats[s:e]) - mu) / sd).to(device)
        pb = torch.from_numpy(vox_p3[s:e]).to(device)
        pred3 = model(xb, pb).argmax(dim=1).cpu().numpy()
        out[s:e] = COMPACT_TO_DALES8[pred3]
    return out


def save_voxel_refiner(path: Path, model: VoxelRefinerMLP, mu: torch.Tensor, sd: torch.Tensor):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "mu": mu.cpu(),
            "sd": sd.cpu(),
        },
        path,
    )


def load_voxel_refiner(path: Path, device: torch.device | None = None):
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = VoxelRefinerMLP(in_ch=10, hid=64, n_cls=3).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, ck["mu"], ck["sd"], device
