"""Unit tests for v7.5-Slim (`SlimConvNeXtDualFieldNet`, FFL loss, OHEM, canopy occlusion, saddle=None)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from shapely.geometry import Polygon

from pipeline.dual_field_fpn import (
    SlimConvNeXtDualFieldNet,
    apply_canopy_rgb_occlusion,
    build_gt_tangent_map,
    decode_body_innerdist_watershed,
    dual_field_loss,
    ffl_loss,
    load_dual_field_model,
    save_dual_field_model,
)


def test_slim_convnext_dual_field_net_forward_and_roundtrip(tmp_path: Path):
    m = SlimConvNeXtDualFieldNet(pretrained_convnext=False)
    f_bev = torch.randn(1, 64, 32, 32)
    rgb_hi = torch.rand(1, 3, 64, 64)

    out_mm = m.forward_multimodal(f_bev, rgb_hi=rgb_hi, drop_dom=False, return_ff=True)
    assert out_mm["body_logit"].shape == (1, 1, 32, 32)
    assert out_mm["dist_logit"].shape == (1, 1, 32, 32)
    assert out_mm["ff_pred"].shape == (1, 4, 32, 32)

    out_3d = m.forward_multimodal(f_bev, rgb_hi=None, drop_dom=True, return_ff=False)
    assert "ff_pred" not in out_3d
    assert float(out_3d["gate"].abs().max().item()) == 0.0

    p = tmp_path / "v75_unit.pt"
    save_dual_field_model(p, m, meta={"tag": "v7.5-unit"})
    m2, meta = load_dual_field_model(p, device="cpu")
    assert isinstance(m2, SlimConvNeXtDualFieldNet)
    assert meta["tag"] == "v7.5-unit"


def test_ffl_loss_ohem_and_canopy_occlusion():
    poly = Polygon([(2.0, 2.0), (10.0, 2.0), (10.0, 8.0), (2.0, 8.0)])
    tx, ty, bm = build_gt_tangent_map([poly], x0=0.0, y0=0.0, H=64, W=64, res_m=0.20)
    assert bm.sum() > 20
    gt_body = np.zeros((64, 64), dtype=np.float32)
    gt_body[10:40, 10:50] = 1.0

    ff_pred = torch.zeros(1, 4, 64, 64, requires_grad=True)
    l_ff = ffl_loss(
        ff_pred,
        torch.from_numpy(tx).unsqueeze(0),
        torch.from_numpy(ty).unsqueeze(0),
        torch.from_numpy(bm).unsqueeze(0),
        torch.from_numpy(gt_body).unsqueeze(0),
    )
    assert float(l_ff.item()) > 0.0
    l_ff.backward()
    assert ff_pred.grad is not None

    bl = torch.zeros(1, 1, 64, 64)
    dl = torch.zeros(1, 1, 64, 64)
    gb_t = torch.from_numpy(gt_body).unsqueeze(0)
    ones = torch.ones_like(gb_t)
    l0, _ = dual_field_loss(bl, dl, gb_t, gb_t, ones, torch.zeros_like(gb_t), ones, ohem_bg_w=0.0)
    l3, _ = dual_field_loss(bl, dl, gb_t, gb_t, ones, torch.zeros_like(gb_t), ones, ohem_bg_w=3.0)
    assert float(l3.item()) > 0.0 and float(l0.item()) > 0.0

    # Canopy occlusion pastes green pixels onto roof while preserving shape/range
    rgb = np.full((128, 128, 3), 0.5, dtype=np.float32)
    rgb[0:40, 0:40] = [0.1, 0.7, 0.1]  # green canopy in background
    aug = apply_canopy_rgb_occlusion(rgb, gt_body, rng=np.random.default_rng(0), max_patches=1)
    assert aug.shape == rgb.shape
    assert float(aug[:, :, 1].max()) >= 0.69


def test_decode_saddle_none_pure_050():
    H, W = 64, 64
    body = np.zeros((H, W), dtype=np.float32)
    dist = np.zeros((H, W), dtype=np.float32)
    body[10:40, 10:50] = 0.95
    dist[14:36, 14:26] = 0.90
    dist[14:36, 34:46] = 0.90
    dist[14:36, 26:34] = 0.40  # shallow saddle > 0.35

    polys_merged = decode_body_innerdist_watershed(body, dist, x0=0.0, y0=0.0, res_m=0.20, saddle_thresh=0.35)
    polys_split = decode_body_innerdist_watershed(body, dist, x0=0.0, y0=0.0, res_m=0.20, saddle_thresh=None)
    assert len(polys_merged) == 1
    assert len(polys_split) == 2


def test_slim_convnext_hr_0p1m_head_and_seam_zero_loss(tmp_path: Path):
    m = SlimConvNeXtDualFieldNet(pretrained_convnext=False, out_scale=2)
    f_bev = torch.randn(1, 64, 32, 32)
    rgb_hi = torch.rand(1, 3, 64, 64)

    out_mm = m.forward_multimodal(f_bev, rgb_hi=rgb_hi, drop_dom=False, return_ff=True)
    assert out_mm["body_logit"].shape == (1, 1, 64, 64)
    assert out_mm["dist_logit"].shape == (1, 1, 64, 64)
    assert out_mm["ff_pred"].shape == (1, 4, 32, 32)

    out_3d = m.forward_multimodal(f_bev, rgb_hi=None, drop_dom=True, return_ff=False)
    assert out_3d["body_logit"].shape == (1, 1, 64, 64)
    assert float(out_3d["gate"].abs().max().item()) == 0.0

    p = tmp_path / "v75_hr0p1m_unit.pt"
    save_dual_field_model(p, m, meta={"tag": "v7.5-hr-unit"})
    m2, meta = load_dual_field_model(p, device="cpu")
    assert isinstance(m2, SlimConvNeXtDualFieldNet)
    assert m2.out_scale == 2
    assert m2.dist_use_rgb_fine is False
    assert m2.hr_fuse_dist is not None
    assert meta["tag"] == "v7.5-hr-unit"

    # Sharp-valley seam_zero_w increases loss when predicted InnerDist bridges a gt_dist==0 seam trench
    bl = torch.zeros(1, 1, 64, 64)
    dl = torch.full((1, 1, 64, 64), 2.0)  # sigmoid ~ 0.88 bridging the trench
    gb = torch.ones(1, 64, 64)
    gd = torch.ones(1, 64, 64)
    gd[:, :, 31:33] = 0.0
    gs = torch.zeros(1, 64, 64)
    gs[:, :, 29:35] = 1.0
    ones = torch.ones(1, 64, 64)
    l_no_sz, m0 = dual_field_loss(bl, dl, gb, gd, ones, gs, ones, seam_zero_w=0.0)
    l_with_sz, m2_loss = dual_field_loss(bl, dl, gb, gd, ones, gs, ones, seam_zero_w=2.0)
    assert float(l_with_sz.item()) > float(l_no_sz.item())
    assert m0["seam_zero"] == 0.0 and m2_loss["seam_zero"] > 0.5

    # Canopy occlusion also works when gt_body is already at 0.10m (same H, W as rgb_hi)
    rgb = np.full((64, 64, 3), 0.5, dtype=np.float32)
    rgb[0:20, 0:20] = [0.1, 0.7, 0.1]
    gb_hr = np.zeros((64, 64), dtype=np.float32)
    gb_hr[30:55, 30:55] = 1.0
    aug = apply_canopy_rgb_occlusion(rgb, gb_hr, rng=np.random.default_rng(0), max_patches=1)
    assert aug.shape == rgb.shape
