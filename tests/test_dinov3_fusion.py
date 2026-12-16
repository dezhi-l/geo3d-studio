"""Unit tests for DINOv3-SAT + TIN-HAG + SPT fusion head."""
from __future__ import annotations

import numpy as np
import torch

from pipeline.dinov3_fusion import (
    DINOv3TinSptFusionHead,
    load_fusion_head,
    predict_scene_sliding_window,
    rasterize_las_geo_0p2m,
    refine_las_with_fusion_mask,
    save_fusion_head,
)


def test_fusion_head_shapes_and_spt_dropout():
    head = DINOv3TinSptFusionHead(dino_dim=1024, geo_dim=4, hid=64)
    dino = torch.randn(2, 1024, 32, 32)
    geo = torch.randn(2, 4, 128, 128)
    head.train()
    out_tr = head(dino, geo, spt_drop_p=0.5)
    assert out_tr.shape == (2, 1, 128, 128) and torch.isfinite(out_tr).all()
    head.eval()
    out_ev = head(dino, geo, spt_drop_p=0.5)
    assert out_ev.shape == (2, 1, 128, 128)


def test_fusion_head_learns_to_rescue_spt_veg_mistake():
    """When SPT wrongly calls a building Veg (ch2=1, ch3=0) but DINO+HAG say building, head must rescue it."""
    torch.manual_seed(0)
    head = DINOv3TinSptFusionHead(dino_dim=16, geo_dim=4, hid=32)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2)

    # Synthetic 4x4 patch grid -> 16x16 output: top-left quadrant is a building misclassified by SPT as Veg!
    dino = torch.zeros(4, 16, 4, 4)
    dino[:, 0, :2, :2] = 3.0   # DINOv3 strong building semantic feature
    geo = torch.zeros(4, 4, 16, 16)
    geo[:, 0, :8, :8] = 1.8    # TIN-HAG ~ 5m
    geo[:, 2, :8, :8] = 1.0    # SPT wrongly predicts Veg!
    geo[:, 1, 8:, :] = 1.0     # Ground outside
    y = torch.zeros(4, 1, 16, 16)
    y[:, :, :8, :8] = 1.0

    head.train()
    for _ in range(40):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(head(dino, geo, spt_drop_p=0.3), y)
        loss.backward()
        opt.step()

    head.eval()
    probs = torch.sigmoid(head(dino[:1], geo[:1]))[0, 0].detach().numpy()
    assert float(probs[:8, :8].mean()) > 0.85
    assert float(probs[8:, 8:].mean()) < 0.15


def test_save_and_load_fusion_head_roundtrip(tmp_path):
    torch.manual_seed(1)
    head = DINOv3TinSptFusionHead(dino_dim=32, geo_dim=4, hid=24)
    head.eval()
    ckpt = tmp_path / "fusion.pt"
    save_fusion_head(ckpt, head, meta={"res_m": 0.2, "scenes": ["0825-1", "city"]})

    loaded, meta = load_fusion_head(ckpt, device=torch.device("cpu"))
    assert meta["res_m"] == 0.2 and meta["scenes"] == ["0825-1", "city"]
    dino = torch.randn(1, 32, 4, 4)
    geo = torch.randn(1, 4, 16, 16)
    with torch.no_grad():
        assert torch.allclose(head(dino, geo), loaded(dino, geo), atol=1e-6)


def test_rasterize_las_geo_0p2m_tin_hag_and_pinhole_fill():
    """0.25m LAS -> 0.20m grid must close 1px checkerboard pinholes and compute exact hillside TIN HAG."""
    grid_cfg = dict(X0=611000.0, Y0=2569000.0, G=0.1, H=200, W=200)  # 20m x 20m -> 100x100 at 0.2m
    xs, ys = np.meshgrid(np.arange(0.5, 19.5, 0.25), np.arange(0.5, 19.5, 0.25))
    gx, gy = xs.ravel(), ys.ravel()
    # Sloped terrain z = 100 + 0.2 * x
    gz = 100.0 + 0.2 * gx
    in_bldg = (gx >= 6.0) & (gx <= 14.0) & (gy >= 6.0) & (gy <= 14.0)
    z = gz.copy()
    z[in_bldg] += 8.0  # Exact 8.0m HAG above sloped terrain
    cls = np.where(in_bldg, 6, 2).astype(np.uint8)
    xyz = np.stack([gx + grid_cfg["X0"], gy + grid_cfg["Y0"], z], axis=1)

    ras = rasterize_las_geo_0p2m(xyz, cls, grid_cfg, res_m=0.2)
    assert ras["geo"].shape == (4, 100, 100)
    # Interior of building [35..65, 35..65] must have ZERO checkerboard holes and exact 8.0m TIN HAG!
    bldg_core = ras["spt_bldg"][35:65, 35:65]
    assert bldg_core.all(), "0.25m -> 0.20m rasterization left checkerboard pinholes inside roof!"
    hag_core = ras["hag"][35:65, 35:65]
    assert np.allclose(hag_core, 8.0, atol=0.35)


def test_predict_scene_sliding_window_overlap_and_edges():
    """50% overlapping sliding window must cover non-divisible (80, 96) scene cleanly with finite probs."""
    torch.manual_seed(2)
    head = DINOv3TinSptFusionHead(dino_dim=16, geo_dim=4, hid=16).eval()
    rgb = np.zeros((80, 96, 3), dtype=np.uint8)
    geo = np.zeros((4, 80, 96), dtype=np.float32)

    def dummy_feat(tile_rgb: np.ndarray) -> torch.Tensor:
        th, tw, _ = tile_rgb.shape
        return torch.ones((1, 16, th // 16, tw // 16), dtype=torch.float32)

    prob = predict_scene_sliding_window(
        rgb, geo, head, feat_fn=dummy_feat, tile_size=64, stride=32, device=torch.device("cpu")
    )
    assert prob.shape == (80, 96) and prob.dtype == np.float32
    assert np.isfinite(prob).all() and (prob >= 0.0).all() and (prob <= 1.0).all()


def test_refine_las_with_fusion_mask_3d_guards():
    """3D back-projection must rescue missed roofs, prune FP eaves, and protect ground & overhanging trees."""
    grid_cfg = dict(X0=611000.0, Y0=2569000.0, G=0.1, H=200, W=200)  # 100x100 at 0.2m
    xs, ys = np.meshgrid(np.arange(1.0, 19.0, 1.0), np.arange(1.0, 19.0, 1.0))
    gnd = np.c_[xs.ravel() + grid_cfg["X0"], ys.ravel() + grid_cfg["Y0"], np.full(xs.size, 100.0)]

    # Special test points at (10m, 10m) inside fusion mask & (16m, 16m) outside fusion mask:
    missed_roof = np.array([[611010.0, 2569010.0, 106.0]])       # cls=5, HAG=6m -> MUST rescue to 6
    overhang_tree = np.array([[611010.0, 2569010.0, 113.0]])     # cls=5, 7m above roof -> MUST stay 5
    ground_under = np.array([[611010.0, 2569010.0, 100.0]])      # cls=2, HAG=0m -> MUST stay 2
    fp_eave = np.array([[611016.0, 2569016.0, 105.0]])           # cls=6 outside mask -> MUST prune to 5

    xyz = np.vstack([gnd, missed_roof, overhang_tree, ground_under, fp_eave])
    cls = np.concatenate([
        np.full(len(gnd), 2, dtype=np.uint8),
        np.array([5, 5, 2, 6], dtype=np.uint8),
    ])
    prob_map = np.zeros((100, 100), dtype=np.float32)
    prob_map[40:60, 40:60] = 0.9  # covers x,y in [8m..12m]

    refined = refine_las_with_fusion_mask(xyz, cls, prob_map, grid_cfg, res_m=0.2)
    assert refined[-4] == 6, "Missed roof (cls=5 inside fusion mask) was not rescued!"
    assert refined[-3] == 5, "Overhanging tall tree crown above roof was wrongly turned into building!"
    assert refined[-2] == 2, "Ground point under fusion mask was wrongly turned into building!"
    assert refined[-1] == 5, "False-positive building outside fusion mask was not pruned!"


def test_rasterize_las_geo_0p2m_building_priority_penetrates_tree_overhang():
    """Class-6 roof surface must override overhanging Class-5 canopy without exposing lower wall/ground."""
    grid_cfg = dict(X0=611000.0, Y0=2569000.0, G=0.1, H=100, W=100)  # 50x50 at 0.2m
    xs, ys = np.meshgrid(np.arange(1.0, 9.0, 1.0), np.arange(1.0, 9.0, 1.0))
    gnd = np.c_[xs.ravel() + grid_cfg["X0"], ys.ravel() + grid_cfg["Y0"], np.full(xs.size, 100.0)]

    # Same cell (5.1m, 5.1m) -> px=25, py=25: ground(0m) + wall(3m, cls=6) + roof(8m, cls=6) + overhanging tree(14m, cls=5)
    col = np.array([
        [611005.1, 2569005.1, 100.0],
        [611005.1, 2569005.1, 103.0],
        [611005.1, 2569005.1, 108.0],
        [611005.1, 2569005.1, 114.0],
    ])
    xyz = np.vstack([gnd, col])
    cls = np.concatenate([np.full(len(gnd), 2, dtype=np.uint8), np.array([2, 6, 6, 5], dtype=np.uint8)])

    ras_top = rasterize_las_geo_0p2m(xyz, cls, grid_cfg, res_m=0.2, building_priority=False)
    assert not ras_top["spt_bldg"][25, 25]  # top-surface gets occluded by tree!
    assert abs(float(ras_top["hag"][25, 25]) - 14.0) < 0.2

    ras_pri = rasterize_las_geo_0p2m(xyz, cls, grid_cfg, res_m=0.2, building_priority=True)
    assert ras_pri["spt_bldg"][25, 25], "Building-priority failed to penetrate overhanging tree canopy!"
    assert abs(float(ras_pri["hag"][25, 25]) - 8.0) < 0.2, "Expected top roof HAG=8m (not wall 3m or tree 14m)!"
