"""Unit tests for 3D-native Z-buffer DINOv3 visual feature lifting onto superpoints."""
from __future__ import annotations

import numpy as np
import torch

from pipeline.dinov3_3d_lift import (
    apply_pca_map,
    apply_visual_modality_dropout,
    compute_topdown_visibility,
    fit_pca_projection,
    lift_2d_features_to_superpoints,
    lift_2d_features_to_voxels,
)
from pipeline.refine import repartition_with_hag


def test_zbuffer_visibility_separates_canopy_and_occluded_roof():
    """Overhanging canopy (Z=14m) must be visible (True); roof underneath (Z=7m) must be occluded (False)."""
    # Column 1 (x=5, y=5): roof at 7m occluded by tree at 14m
    # Column 2 (x=15, y=5): unobstructed roof at 7m
    xyz = np.array([
        [611005.1, 2569005.1, 7.0],   # occluded roof
        [611005.1, 2569005.1, 14.0],  # overhanging tree canopy
        [611015.1, 2569005.1, 7.0],   # open roof
        [611015.1, 2569005.1, 7.4],   # slightly higher ridge on same roof (< 1.0m)
    ])
    vis = compute_topdown_visibility(xyz, cell_m=0.4, dz_occl=1.0)
    assert list(vis) == [False, True, True, True]


def test_lift_2d_features_never_contaminates_occluded_roof_superpoint():
    """An occluded roof superpoint (sp=0) under canopy (sp=1) must get sp_vis=0 and sp_feat=0 (no canopy leak)."""
    # Feature map (2, 10, 10) covering [611000..611020, 2569000..2569020] at 2.0m/px
    feat = np.zeros((2, 10, 10), dtype=np.float32)
    feat[0, :, :5] = 5.0   # left half (x < 611010): canopy signature in ch0
    feat[1, :, 5:] = 9.0   # right half (x >= 611010): open roof signature in ch1

    vox_world = np.array([
        [611005.0, 2569005.0, 7.0],   # sp 0: occluded roof under canopy
        [611005.0, 2569005.0, 14.0],  # sp 1: overhanging canopy
        [611015.0, 2569005.0, 7.0],   # sp 2: open roof
    ])
    vox_sp = np.array([0, 1, 2], dtype=np.int32)

    sp_feat, sp_vis = lift_2d_features_to_superpoints(
        vox_world, vox_sp, n_sp=3, feat_dhw=feat, x0=611000.0, y0=2569000.0, pixel_size_m=2.0
    )
    assert sp_vis[0] == 0.0 and np.allclose(sp_feat[0], [0.0, 0.0]), "Occluded roof SP leaked canopy features!"
    assert sp_vis[1] == 1.0 and np.allclose(sp_feat[1], [5.0, 0.0], atol=1e-4)
    assert sp_vis[2] == 1.0 and np.allclose(sp_feat[2], [0.0, 9.0], atol=1e-4)


def test_pca_fit_apply_and_visual_dropout():
    rng = np.random.default_rng(0)
    f1 = rng.normal(size=(64, 8, 8)).astype(np.float32)
    mean, proj = fit_pca_projection([f1], out_dim=12)
    assert mean.shape == (64,) and proj.shape == (64, 12)
    out = apply_pca_map(f1, mean, proj)
    assert out.shape == (12, 8, 8) and np.isfinite(out).all()

    # Visual dropout must NEVER touch the first 9 geometry dims
    x = torch.ones((50, 22), dtype=torch.float32)
    xd = apply_visual_modality_dropout(x, geom_dim=9, drop_p=1.0, training=True)
    assert torch.allclose(xd[:, :9], torch.ones((50, 9)))
    assert (xd[:, 9:] == 0.0).any()


def test_ezsp_semantic_repartition_splits_equal_height_roof_and_bush():
    """EZ-SP semantic Cut-Pursuit must split equal-height flat roof vs flat bush that pure geometry merges."""
    # 10m x 4m flat grid at 0.5m spacing (20 x 8 = 160 voxels), identical HAG=3.0m & identical flat geometry!
    xs, ys = np.meshgrid(np.arange(0, 10, 0.5), np.arange(0, 4, 0.5))
    vox_pos = np.c_[xs.ravel(), ys.ravel(), np.full(xs.size, 3.0)].astype(np.float32)
    N = len(vox_pos)
    gf8 = np.zeros((N, 8), dtype=np.float32)
    gf8[:, 1] = 0.9  # planarity
    gf8[:, 6] = 1.0  # |nz|
    hag = np.full(N, 3.0, dtype=np.float32)

    # 4-connected grid edges
    H, W = 8, 20
    eu_l, ev_l = [], []
    for r in range(H):
        for c in range(W):
            u = r * W + c
            if c + 1 < W:
                eu_l.append(u); ev_l.append(u + 1)
            if r + 1 < H:
                eu_l.append(u); ev_l.append(u + W)
    eu = np.array(eu_l, dtype=np.int32)
    ev = np.array(ev_l, dtype=np.int32)
    ew = np.ones(len(eu), dtype=np.float32)
    is_left = vox_pos[:, 0] < 5.0

    # Pure geometry+HAG sees identical features across x=5.0 -> superpoints straddle the semantic boundary
    sp_pure, _ = repartition_with_hag(vox_pos, gf8, hag, (eu, ev, ew), vox_sem=None)
    shared_pure = set(sp_pure[is_left].tolist()) & set(sp_pure[~is_left].tolist())
    assert len(shared_pure) >= 1, "Expected pure geometry+HAG to straddle equal-height boundary"

    # EZ-SP semantic vector: left half (x < 5m) = roof, right half (x >= 5m) = bush -> 100% pure split!
    vox_sem = np.zeros((N, 8), dtype=np.float32)
    vox_sem[is_left, 0] = 1.0
    vox_sem[~is_left, 1] = 1.0
    sp_sem, _ = repartition_with_hag(vox_pos, gf8, hag, (eu, ev, ew), vox_sem=vox_sem, sem_w=0.6)
    shared_sem = set(sp_sem[is_left].tolist()) & set(sp_sem[~is_left].tolist())
    assert len(shared_sem) == 0, f"EZ-SP semantic repartition left {len(shared_sem)} boundary-straddling SPs!"


def test_v4_3d_lift_checkpoint_load_and_infer_with_and_without_dom(tmp_path):
    """v4 (34+5) checkpoint must run cleanly with pca_map AND gracefully fall back when pca_map=None."""
    from pipeline.config import PROFILE_1TO500
    from pipeline.spt_model import SuperpointTransformerDALES8, infer_tile_modelA, load_modelA
    from pipeline.tin_hag import build_tile_graph

    rng = np.random.default_rng(7)
    xs, ys = np.meshgrid(np.arange(0, 20, 0.4), np.arange(0, 20, 0.4))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 6) & (gx <= 14) & (gy >= 6) & (gy <= 14)
    z = np.where(in_b, 8.0, 0.0) + rng.normal(0, 0.02, gx.size)
    pts = np.stack([gx + 611000.0, gy + 2569000.0, z + 100.0], axis=1)

    g = build_tile_graph(pts, None, rx0=611000.0, ry0=2569000.0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    m1 = SuperpointTransformerDALES8(in_ch=9, edge_ch=4)
    m2 = SuperpointTransformerDALES8(in_ch=34, edge_ch=5)
    ckpt = tmp_path / "v4_dummy.pt"
    torch.save({
        "in_ch_s2": 34, "edge_ch_s1": 4, "edge_ch_s2": 5, "hag_repart": True, "sem_repart": True,
        "stage1_state_dict": m1.state_dict(), "mu1": torch.zeros(1, 9), "sd1": torch.ones(1, 9),
        "stage2_state_dict": m2.state_dict(), "mu2": torch.zeros(1, 34), "sd2": torch.ones(1, 34),
        "pca_mean": np.zeros(1024, dtype=np.float32), "pca_proj": np.zeros((1024, 24), dtype=np.float32),
    }, ckpt)

    m1_l, mu1, sd1, m2_l, mu2, sd2, dev = load_modelA(ckpt, device=torch.device("cpu"))
    assert m2_l.in_ch == 34 and m2_l.sem_repart is True

    pca_map = rng.normal(size=(24, 16, 16)).astype(np.float32)
    pred_dom, hag_dom = infer_tile_modelA(g, m1_l, mu1, sd1, m2_l, mu2, sd2, dev, pca_map=pca_map, map_x0=611000.0, map_y0=2569000.0, map_res_m=1.6)
    assert len(pred_dom) == len(hag_dom) and len(pred_dom) > 0

    pred_nodom, hag_nodom = infer_tile_modelA(g, m1_l, mu1, sd1, m2_l, mu2, sd2, dev, pca_map=None)
    assert len(pred_nodom) == len(hag_nodom) and len(pred_nodom) > 0
