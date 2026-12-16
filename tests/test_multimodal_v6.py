"""Unit tests for v6.1 Streamlined Multi-Modal Network & Decoder Enhancements."""
from __future__ import annotations

import numpy as np
import torch
from shapely.geometry import Polygon

from pipeline.multimodal_v6 import (
    MultiModalV6Net,
    load_multimodal_v6_model,
    predict_multimodal_v6_sliding_window,
    save_multimodal_v6_model,
)
from pipeline.pfn_hisup_3d import (
    IN_DIM_6D,
    decode_hisup_native,
    filter_nested_polygons_p2,
)


def test_multimodal_v6_all_four_modality_modes_and_roundtrip(tmp_path):
    """MultiModalV6Net must support RGB+DINOv3, RGB-only, DINOv3-only, and NoDOM Pure-3D seamlessly."""
    H, W = 64, 64
    model = MultiModalV6Net(in_dim=IN_DIM_6D, dino_dim=24, pfn_dim=32, dom_dim=16, fpn_dim=32).eval()
    pil_feat = torch.randn(40, 6, IN_DIM_6D)
    pil_valid = torch.ones(40, 6)
    occ_yx = torch.stack([torch.randint(0, H, (40,)), torch.randint(0, W, (40,))], dim=1)
    rgb_hi = torch.rand(1, 3, H * 2, W * 2)
    dino_lr = torch.randn(1, 24, H // 8, W // 8)

    with torch.inference_mode():
        f_bev = model.encode_bev(pil_feat, pil_valid, occ_yx, H, W)
        assert f_bev.shape == (1, 32, H, W)

        # 1. Full RGB + DINOv3
        o_full = model.forward_multimodal(f_bev, rgb_hi=rgb_hi, dino_lr=dino_lr)
        assert o_full["sem3"].shape == (1, 3, H, W)
        assert o_full["junc"].shape == (1, 1, H, W)
        assert o_full["afm"].shape == (1, 2, H, W)
        assert o_full["gate"].shape == (1, 1, H, W) and float(o_full["gate"].abs().sum()) > 0.0

        # 2. RGB-only (independently optional — no DINOv3 required!)
        o_rgb = model.forward_multimodal(f_bev, rgb_hi=rgb_hi, dino_lr=None)
        assert float(o_rgb["gate"].abs().sum()) > 0.0

        # 3. DINOv3-only (independently optional — no RGB required!)
        o_dino = model.forward_multimodal(f_bev, rgb_hi=None, dino_lr=dino_lr)
        assert float(o_dino["gate"].abs().sum()) > 0.0

        # 4. NoDOM Pure-3D & explicit drop_dom=True -> exact zero gate
        o_none = model.forward_multimodal(f_bev, rgb_hi=None, dino_lr=None)
        o_drop = model.forward_multimodal(f_bev, rgb_hi=rgb_hi, dino_lr=dino_lr, drop_dom=True)
        assert float(o_none["gate"].abs().sum()) == 0.0
        assert torch.allclose(o_none["sem3"], o_drop["sem3"], atol=1e-5)

    # Save / load round-trip + sliding-window inference
    ckpt = tmp_path / "mm_v6.pt"
    save_multimodal_v6_model(ckpt, model, meta={"test": True})
    m_loaded, meta = load_multimodal_v6_model(ckpt, device=torch.device("cpu"))
    assert meta["test"] is True

    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[10:20, 10:20] = np.arange(100, dtype=np.int32).reshape(10, 10)
    bundle = dict(
        H=H, W=W,
        pil_feat=np.random.randn(100, 6, IN_DIM_6D).astype(np.float32),
        pil_valid=np.ones((100, 6), dtype=np.float32),
        grid_idx=grid_idx,
        has_pts=grid_idx >= 0,
    )
    rgb_u8 = np.random.randint(0, 255, (H * 2, W * 2, 3), dtype=np.uint8)
    dino_np = np.random.randn(H // 8, W // 8, 24).astype(np.float32)
    pb, pp, pj, pa, pg = predict_multimodal_v6_sliding_window(
        bundle, m_loaded, rgb_0p1m=rgb_u8, dino_1p6m=dino_np, tile_px=64, stride=32, device=torch.device("cpu")
    )
    assert pb.shape == (H, W) and pp.shape == (H, W) and pj.shape == (H, W) and pa.shape == (2, H, W) and pg.shape == (H, W)


def test_decode_no_min_area_preserves_small_shed_and_courtyard_hole():
    """Default `min_area_m2=0.0` preserves a small 2.5m² shed AND `RETR_CCOMP` preserves a courtyard hole."""
    H, W = 128, 128
    res_m = 0.20
    body = np.zeros((H, W), dtype=np.float32)
    # 1. Small 1.6m x 1.6m (~2.56 m^2) rural shed (would have been dropped under old 4.5 m^2 cutoff!)
    body[10:18, 10:18] = 0.95
    # 2. Courtyard building (12m x 12m outer with 4m x 4m = 16 m^2 inner hole)
    body[40:100, 40:100] = 0.95
    body[60:80, 60:80] = 0.05

    party = np.zeros((H, W), dtype=np.float32)
    junc = np.zeros((H, W), dtype=np.float32)
    afm = np.zeros((2, H, W), dtype=np.float32)

    polys, _ = decode_hisup_native(body, party, junc, afm, x0=0.0, y0=0.0, res_m=res_m)
    assert len(polys) == 2, f"Expected 2 polygons (small 2.5m² shed + courtyard building), got {len(polys)}"
    areas = sorted([p.area for p in polys])
    assert 1.5 <= areas[0] <= 4.0, f"Small shed area unexpected: {areas[0]:.2f}"
    big = max(polys, key=lambda p: p.area)
    assert len(big.interiors) == 1, f"Expected 1 courtyard interior ring, got {len(big.interiors)}"


def test_filter_nested_polygons_p2_drops_rooftop_fragment():
    """P2 nested filter drops a small rooftop elevator-shaft fragment inside a larger building."""
    big = Polygon([[0, 0], [30, 0], [30, 20], [0, 20]])
    nested_shaft = Polygon([[12, 8], [16, 8], [16, 12], [12, 12]])
    separate = Polygon([[40, 0], [50, 0], [50, 10], [40, 10]])

    kept = filter_nested_polygons_p2([nested_shaft, big, separate], overlap_thresh=0.50)
    assert len(kept) == 2
    assert all(p.area >= 99.0 for p in kept)


def test_filter_low_height_polygons_keeps_small_shed_drops_low_wall():
    """Physical height filter (min_hag_m=1.8m) keeps a 2.5m² 2.6m-tall shed while dropping a 1.1m low wall/car."""
    from pipeline.pfn_hisup_3d import filter_low_height_polygons

    max_hag = np.zeros((100, 100), dtype=np.float32)
    # Small 2.5m² shed at [2..3.6m, 2..3.6m] with roof HAG = 2.6m
    max_hag[10:18, 10:18] = 2.6
    # Low 4m x 2m wall/car at [10..14m, 10..12m] with HAG = 1.1m
    max_hag[50:60, 50:70] = 1.1

    shed = Polygon([[2.0, 2.0], [3.6, 2.0], [3.6, 3.6], [2.0, 3.6]])
    low_wall = Polygon([[10.0, 10.0], [14.0, 10.0], [14.0, 12.0], [10.0, 12.0]])

    kept = filter_low_height_polygons([shed, low_wall], max_hag, x0=0.0, y0=0.0, res_m=0.20, min_hag_m=1.8)
    assert len(kept) == 1 and abs(kept[0].area - shed.area) < 1e-4
