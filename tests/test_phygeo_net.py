"""Unit tests for PhyGeoNet (8D signed-normal pillars, scale-invariant P_seam, 2D AFM, warm-start, save/load)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from pipeline.dual_field_fpn import SlimConvNeXtDualFieldNet, save_dual_field_model
from pipeline.phygeo_net import (
    PhyGeoNet,
    build_phygeo_targets,
    compute_tile_afm_targets,
    flip_8d_pillars,
    load_phygeo_model,
    phygeo_loss,
    save_phygeo_model,
)


def test_phygeo_targets_scale_invariant_seam_and_afm():
    # Large main house [2..12m] touching narrow 1.8m annex [12..13.8m] along x = 12.0m
    main_h = Polygon([(2.0, 2.0), (12.0, 2.0), (12.0, 9.0), (2.0, 9.0)])
    annex = Polygon([(12.0, 3.0), (13.8, 3.0), (13.8, 7.0), (12.0, 7.0)])
    t = build_phygeo_targets([main_h, annex], x0=0.0, y0=0.0, H=120, W=160, res_m=0.10)

    # Seam line must light up strictly along x ~ 120 px (12.0m) and stay 0 deep inside main_h (x = 70 px)
    assert int(t["gt_seam_line"][40:60, 119:122].max()) == 1
    assert int(t["gt_seam_line"][40:60, 65:75].max()) == 0

    afm, band = compute_tile_afm_targets(t["gt_wall_1px"], res_m=0.10, trunc_m=0.80)
    assert afm.shape == (2, 120, 160)
    # At x = 116 px (0.4m left of party wall x=120), Δx must pull positively toward +x!
    assert float(afm[0, 50, 116]) > 0.35
    assert float(band[50, 116]) == 1.0


def test_flip_8d_pillars_inverts_signed_normals():
    pf = np.zeros((2, 6, 8), dtype=np.float32)
    pf[:, 0, 1] = 0.6   # nx
    pf[:, 0, 2] = -0.4  # ny
    occ = np.array([[5, 10], [12, 20]], dtype=np.int32)

    pf_hv, occ_hv = flip_8d_pillars(pf, occ, H=32, W=64, fl_h=True, fl_v=True)
    assert np.allclose(pf_hv[:, 0, 1], -0.6)
    assert np.allclose(pf_hv[:, 0, 2], 0.4)
    assert occ_hv[0, 1] == 53 and occ_hv[0, 0] == 26


def test_phygeo_net_forward_loss_and_6d_warm_start(tmp_path: Path):
    # Save a 6D v7.5 checkpoint and verify channel-aligned warm-start into 8D PhyGeoNet!
    m6 = SlimConvNeXtDualFieldNet(in_dim=6, pretrained_convnext=False, out_scale=2)
    ck6 = tmp_path / "v75_6d.pt"
    save_dual_field_model(ck6, m6)

    m8 = PhyGeoNet(in_dim=8, pretrained_convnext=False, out_scale=2)
    loaded = m8.warm_start_from_v75(ck6)
    assert loaded > 50
    # Signed normal columns (1, 2) start cleanly at 0.0 so step-0 preserves exact 6D behavior!
    assert float(m8.pfn.mlp[0].weight[:, 1:3].abs().max().item()) == 0.0

    f_bev = torch.randn(1, 64, 32, 32)
    rgb = torch.rand(1, 3, 64, 64)
    out = m8.forward_multimodal(f_bev, rgb_hi=rgb, drop_dom=False, return_ff=True)
    assert out["body_logit"].shape == (1, 1, 64, 64)
    assert out["dist_logit"].shape == (1, 1, 64, 64)
    assert out["seam_logit"].shape == (1, 1, 64, 64)
    assert out["afm_pred"].shape == (1, 2, 64, 64)
    assert out["ff_pred"].shape == (1, 4, 32, 32)

    ones = torch.ones(1, 64, 64)
    zeros = torch.zeros(1, 64, 64)
    afm_gt = torch.zeros(1, 2, 64, 64)
    loss, stats = phygeo_loss(out, ones, ones, ones, zeros, zeros, afm_gt, ones, ones)
    assert float(loss.item()) > 0.0
    assert "seam" in stats and "afm" in stats

    p8 = tmp_path / "v80_phygeo.pt"
    save_phygeo_model(p8, m8, meta={"tag": "v8.0-unit"})
    m8_loaded, meta = load_phygeo_model(p8, device="cpu")
    assert m8_loaded.in_dim == 8 and meta["tag"] == "v8.0-unit"

    # Extract 3D roof plane maps from 8D pillars prefers building band over overhanging tree band
    from pipeline.phygeo_net import extract_roof_plane_maps_from_8d_pillars

    pf_t = np.zeros((1, 2, 8), dtype=np.float32)
    pf_t[0, 0] = [np.log1p(12.0) / 4.0, 0.0, 0.0, 0.5, 0.2, 0.8, 0.1, 0.9]  # high tree crown
    pf_t[0, 1] = [np.log1p(5.0) / 4.0, 0.1, -0.2, 0.97, 0.9, 0.1, 0.9, 0.1]  # roof under canopy
    pv_t = np.ones((1, 2), dtype=np.float32)
    gidx_t = np.full((4, 4), -1, dtype=np.int32)
    gidx_t[1, 2] = 0
    hag_m, norm_m = extract_roof_plane_maps_from_8d_pillars(pf_t, pv_t, gidx_t)
    assert abs(float(hag_m[1, 2]) - 5.0) < 0.05
    assert abs(float(norm_m[2, 1, 2]) - 0.97) < 1e-4
