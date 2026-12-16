"""Unit tests for `pipeline/dual_field_fpn.py` (Dual-Channel Body + InnerDist FPN + Watershed + MDL)."""
from __future__ import annotations

import numpy as np
import torch
from shapely.geometry import Polygon

from pipeline.dual_field_fpn import (
    DualFieldFPNNet,
    build_body_and_inner_dist_targets,
    decode_body_innerdist_watershed,
    dual_field_loss,
    filter_tree_fp_polygons,
    load_dual_field_model,
    save_dual_field_model,
)
from pipeline.multimodal_v6 import MultiModalV6Net, save_multimodal_v6_model


def test_dual_field_targets_and_watershed_decoder_splits_touching_and_keeps_tiny_shed():
    # Two directly touching 10m x 8m houses + one tiny 2.2m x 2.2m standalone shed + one courtyard house
    p_left = Polygon([(2.0, 2.0), (12.0, 2.0), (12.0, 10.0), (2.0, 10.0)])
    p_right = Polygon([(12.0, 2.0), (22.0, 2.0), (22.0, 10.0), (12.0, 10.0)])
    p_tiny = Polygon([(26.0, 2.0), (28.2, 2.0), (28.2, 4.2), (26.0, 4.2)])
    p_court = Polygon(
        [(2.0, 14.0), (18.0, 14.0), (18.0, 28.0), (2.0, 28.0)],
        holes=[[(6.0, 18.0), (14.0, 18.0), (14.0, 24.0), (6.0, 24.0)]],
    )

    t = build_body_and_inner_dist_targets([p_left, p_right, p_tiny, p_court], x0=0.0, y0=0.0, H=160, W=160, res_m=0.20)
    # Party wall along x = 12.0m (col 60) has strictly 0.0 inner distance valley between two 1.0 plateaus!
    assert t["gt_dist"][30, 30] > 0.95
    assert t["gt_dist"][30, 85] > 0.95
    assert t["gt_dist"][30, 60] < 0.05
    assert t["gt_seam"][30, 60] == 1
    # Tiny shed gets upweighted (>2.5x) and peaks near 1.0
    assert t["gt_weight"][15, 135] > 2.5

    # Decode from oracle fields -> must recover ALL 4 buildings (2 touching split + 1 tiny shed + 1 courtyard hole!)
    polys = decode_body_innerdist_watershed(
        t["gt_body"].astype(np.float32),
        t["gt_dist"],
        x0=0.0,
        y0=0.0,
        res_m=0.20,
    )
    assert len(polys) == 4
    areas = sorted(p.area for p in polys)
    assert 3.5 <= areas[0] <= 6.5  # tiny shed preserved!
    assert any(len(p.interiors) == 1 for p in polys)  # courtyard hole preserved!


def test_dual_field_net_forward_loss_backward_and_warmstart(tmp_path):
    torch.manual_seed(0)
    model = DualFieldFPNNet(in_dim=6, dino_dim=24)
    B, H, W = 2, 64, 64
    f_bev = torch.randn(B, 64, H, W, requires_grad=True)
    rgb = torch.randn(B, 3, H * 2, W * 2)
    dino = torch.randn(B, 24, H // 8, W // 8)

    out = model.forward_multimodal(f_bev, rgb_hi=rgb, dino_lr=dino)
    assert out["body_logit"].shape == (B, 1, H, W)
    assert out["dist_logit"].shape == (B, 1, H, W)

    gb = torch.randint(0, 2, (B, H, W)).float()
    gd = torch.rand(B, H, W) * gb
    gw = torch.ones(B, H, W) + gb * 2.0
    gs = torch.zeros(B, H, W)
    vm = torch.ones(B, H, W)

    loss, st = dual_field_loss(out["body_logit"], out["dist_logit"], gb, gd, gw, gs, vm)
    assert torch.isfinite(loss) and st["loss"] > 0.0
    loss.backward()
    assert f_bev.grad is not None and torch.isfinite(f_bev.grad).all()

    # Warm-start from MultiModalV6Net + save/load roundtrip
    v6 = MultiModalV6Net(in_dim=6, dino_dim=24)
    p6 = tmp_path / "v6.pt"
    save_multimodal_v6_model(p6, v6)
    n_loaded = model.load_backbone_from_v6(p6)
    assert n_loaded > 50

    p7 = tmp_path / "df.pt"
    save_dual_field_model(p7, model, meta={"arch": "dual_field"})
    m2, meta = load_dual_field_model(p7)
    assert meta["arch"] == "dual_field" and m2.in_dim == 6


def test_saddle_merge_and_tree_fp_guard():
    # Single 16m x 8m roof with a shallow 0.45 ripple in the middle -> Saddle-Merge keeps it as 1 building!
    H, W = 80, 120
    body = np.zeros((H, W), dtype=np.float32)
    dist = np.zeros((H, W), dtype=np.float32)
    body[20:60, 20:100] = 0.95
    dist[20:60, 20:100] = 0.90
    dist[20:60, 58:62] = 0.44  # shallow dip (<0.50 creates 2 cores, but saddle 0.44 > 0.35 -> must merge!)
    polys = decode_body_innerdist_watershed(body, dist, x0=0.0, y0=0.0, res_m=0.20, saddle_thresh=0.35)
    assert len(polys) == 1

    # Tree-FP guard rejects pure-vegetation polygon while keeping real building
    p_bldg = Polygon([(2.0, 2.0), (8.0, 2.0), (8.0, 6.0), (2.0, 6.0)])
    p_tree = Polygon([(12.0, 2.0), (15.0, 2.0), (15.0, 5.0), (12.0, 5.0)])
    pb_m = np.zeros((H, W), dtype=np.float32)
    pv_m = np.zeros((H, W), dtype=np.float32)
    pb_m[10:30, 10:40] = 0.70; pv_m[10:30, 10:40] = 0.15
    pb_m[10:25, 60:75] = 0.05; pv_m[10:25, 60:75] = 0.75
    kept = filter_tree_fp_polygons([p_bldg, p_tree], pb_m, pv_m, x0=0.0, y0=0.0, res_m=0.20)
    assert len(kept) == 1 and abs(kept[0].area - 24.0) < 1e-3

