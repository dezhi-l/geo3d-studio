"""Unit tests for Stage-2.5 VoxelRefinerMLP (feature schema, residual identity, wall-foot & overhang fixes)."""
from __future__ import annotations

import numpy as np
import torch

from pipeline.config import PROFILE_1TO500
from pipeline.refine import tin_dtm_vertices, voxel_hag
from pipeline.tin_hag import build_tile_graph
from pipeline.voxel_refine import (
    VoxelRefinerMLP,
    boundary_voxel_mask,
    build_voxel_features,
    load_voxel_refiner,
    predict_voxel_dales8,
    save_voxel_refiner,
    train_voxel_refiner,
)


def _voxel_labels(g, lab):
    inv = g["vox_inv"]
    cnt = np.zeros((len(g["vox_pos"]), 8))
    np.add.at(cnt, (inv, lab), 1)
    return cnt.argmax(1)


def test_voxel_refiner_zero_init_matches_superpoint():
    """Zero-initialized residual head must reproduce the exact superpoint argmax."""
    N = 128
    rng = np.random.default_rng(0)
    sp_p = np.zeros((N, 8), np.float32)
    p3 = rng.dirichlet([1.0, 1.0, 1.0], size=N).astype(np.float32)
    sp_p[:, [0, 1, 7]] = p3
    hag = rng.uniform(0, 10, N).astype(np.float32)
    gf8 = rng.uniform(0, 1, (N, 8)).astype(np.float32)
    vsp = np.arange(N, dtype=np.int32)

    m = VoxelRefinerMLP()
    mu = torch.zeros(1, 10)
    sd = torch.ones(1, 10)
    pred = predict_voxel_dales8(m, mu, sd, hag, gf8, sp_p, vsp, device=torch.device("cpu"))
    expected = np.array([0, 1, 7])[p3.argmax(1)]
    assert np.array_equal(pred, expected)


def test_voxel_refiner_fixes_wallfoot_and_overhang(hard_scene, tmp_path):
    """On the hard scene (overhanging tree + wall-foot), VoxelRefinerMLP must beat superpoint majority."""
    xyz, lab = hard_scene
    g = build_tile_graph(xyz, cfg=PROFILE_1TO500, keep_voxel_map=True)
    vlab = _voxel_labels(g, lab)
    pos = g["vox_pos"]
    hag = voxel_hag(pos, tin_dtm_vertices(pos, np.ones(len(pos)), vlab == 0))

    # Build noisy superpoint probabilities from superpoint majority (simulating Stage-2 SPT output)
    S = int(g["vox_sp"].max()) + 1
    sp_cnt = np.zeros((S, 8), np.float32)
    np.add.at(sp_cnt, (g["vox_sp"], vlab), 1.0)
    sp_probs = (sp_cnt + 0.05) / (sp_cnt.sum(axis=1, keepdims=True) + 0.40)

    # Baseline superpoint accuracy on voxels
    base_pred = np.array([0, 1, 7])[sp_probs[:, [0, 1, 7]].argmax(1)][g["vox_sp"]]
    base_acc = float((base_pred == vlab).mean())

    # Map DALES-8 {0, 1, 7} -> compact {0, 1, 2}
    y3 = np.full(len(vlab), -1, dtype=np.int64)
    y3[vlab == 0] = 0
    y3[vlab == 1] = 1
    y3[vlab == 7] = 2

    feats, sp_p3 = build_voxel_features(hag, g["vox_gf8"], sp_probs, g["vox_sp"])
    assert feats.shape == (len(vlab), 10) and np.isfinite(feats).all()

    model, mu, sd = train_voxel_refiner(
        [feats], [sp_p3], [y3], epochs=12, batch_size=4096, device=torch.device("cpu")
    )
    ckpt = tmp_path / "vr.pt"
    save_voxel_refiner(ckpt, model, mu, sd)
    m2, mu2, sd2, _ = load_voxel_refiner(ckpt, device=torch.device("cpu"))

    ref_pred = predict_voxel_dales8(m2, mu2, sd2, hag, g["vox_gf8"], sp_probs, g["vox_sp"], device=torch.device("cpu"))
    ref_acc = float((ref_pred == vlab).mean())
    assert ref_acc > base_acc, (base_acc, ref_acc)

    # Boundary-only mode must NEVER alter interior superpoint voxels
    bmask = boundary_voxel_mask(g["vox_sp"], g["vox_edges"])
    assert 0 < bmask.sum() < len(bmask)
    bnd_pred = predict_voxel_dales8(
        m2, mu2, sd2, hag, g["vox_gf8"], sp_probs, g["vox_sp"], device=torch.device("cpu"), boundary_mask=bmask
    )
    assert np.array_equal(bnd_pred[~bmask], base_pred[~bmask])
