"""Unit tests for Minimal 2-Channel Pure-3D HiSup (`pipeline/hisup_3d.py`)."""
from __future__ import annotations

import geopandas as gpd
import numpy as np
import torch

from pipeline.hisup_3d import (
    HiSup2ChHAGNet,
    build_2ch_hag_input,
    decode_hisup_polygons,
    export_hisup_cad,
    load_hisup_model,
    predict_hisup_sliding_window,
    rasterize_polygons,
    save_hisup_model,
)


def test_hisup_2ch_net_forward_and_bldg_dropout():
    model = HiSup2ChHAGNet(fpn_dim=64, pretrained=False)
    x = torch.randn(2, 2, 128, 128)
    model.train()
    out = model(x, bldg_drop_p=0.5)
    assert out["body"].shape == (2, 1, 128, 128)
    assert out["party"].shape == (2, 1, 128, 128)
    assert out["junc"].shape == (2, 1, 128, 128)
    assert out["afm"].shape == (2, 2, 128, 128)
    assert float(out["afm"].detach().abs().max()) <= 1.0 + 1e-5


def test_save_and_load_hisup_model_roundtrip(tmp_path):
    torch.manual_seed(0)
    m = HiSup2ChHAGNet(fpn_dim=32, pretrained=False).eval()
    ckpt = tmp_path / "hisup_2ch.pt"
    save_hisup_model(ckpt, m, meta={"res_m": 0.2, "channels": ["HAG_bldg", "HAG_all"]})
    m2, meta = load_hisup_model(ckpt, device=torch.device("cpu"))
    assert meta["res_m"] == 0.2
    x = torch.randn(1, 2, 64, 64)
    with torch.no_grad():
        o1, o2 = m(x), m2(x)
        for k in ("body", "party", "junc", "afm"):
            assert torch.allclose(o1[k], o2[k], atol=1e-6)


def test_build_2ch_hag_input_strips_veg_and_auto_bounds():
    """Ch0 (HAG_bldg) must strictly zero Class-5 vegetation while Ch1 (HAG_all) preserves full TIN-HAG."""
    xs, ys = np.meshgrid(np.arange(0, 20, 0.25), np.arange(0, 20, 0.25))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 4) & (gx <= 10) & (gy >= 4) & (gy <= 10)
    in_v = (gx >= 13) & (gx <= 18) & (gy >= 4) & (gy <= 10)
    z = np.where(in_b, 8.0, np.where(in_v, 6.0, 0.0)) + 100.0
    cls = np.where(in_b, 6, np.where(in_v, 5, 2)).astype(np.uint8)
    xyz = np.stack([gx + 611000.0, gy + 2569000.0, z], axis=1)

    inp = build_2ch_hag_input(xyz, cls, grid_cfg=None, res_m=0.2)
    x2 = inp["x2"]
    assert x2.shape[0] == 2
    x0, y0 = inp["grid_cfg"]["X0"], inp["grid_cfg"]["Y0"]
    # Building center (611007, 2569007) -> both ch0 and ch1 ~ log1p(8)
    bx, by = int((611007.0 - x0) / 0.2), int((2569007.0 - y0) / 0.2)
    assert x2[0, by, bx] > 1.8 and x2[1, by, bx] > 1.8
    # Veg center (611015, 2569007) -> ch0 MUST be 0.0, ch1 ~ log1p(6)
    vx, vy = int((611015.0 - x0) / 0.2), int((2569007.0 - y0) / 0.2)
    assert x2[0, vy, vx] == 0.0 and x2[1, vy, vx] > 1.5


def test_decode_hisup_polygons_corner_fallback_prevents_clipped_corner():
    """Regression test: a 20m x 10m rectangle missing 1 of its 4 junction peaks must NOT clip that corner!"""
    H, W = 120, 160  # 0.2m/px -> 24m x 32m
    body = np.zeros((H, W), dtype=np.float32)
    party = np.zeros((H, W), dtype=np.float32)
    junc = np.zeros((H, W), dtype=np.float32)

    # Rectangle x in [30..130] (20m), y in [35..85] (10m)
    body[35:85, 30:130] = 0.95
    # Put junction peaks on ONLY 3 of the 4 corners (miss top-right corner (129, 84)!)
    for (cx, cy) in [(30, 35), (129, 35), (30, 84)]:
        junc[cy, cx] = 0.9

    polys, _ = decode_hisup_polygons(body, party, junc, x0=611000.0, y0=2569000.0, res_m=0.2)
    assert len(polys) == 1
    p = polys[0]
    assert len(p.exterior.coords) - 1 == 4, f"Expected intact 4-corner rectangle, got {len(p.exterior.coords)-1} verts!"
    pred_m = rasterize_polygons(polys, (611000.0, 2569000.0, 611000.0 + W * 0.2, 2569000.0 + H * 0.2), res_m=0.2)
    gt_m = body >= 0.5
    iou = int((pred_m & gt_m).sum()) / max(int((pred_m | gt_m).sum()), 1)
    assert iou > 0.92, f"Missing corner was clipped! IoU={iou:.3f}"


def test_decode_hisup_polygons_party_wall_splits_adjacent_houses():
    """Two touching 10m x 10m houses separated by a party wall must decode into 2 zero-gap polygons."""
    H, W = 100, 160
    body = np.zeros((H, W), dtype=np.float32)
    party = np.zeros((H, W), dtype=np.float32)
    junc = np.zeros((H, W), dtype=np.float32)
    body[25:75, 25:125] = 0.95
    party[25:75, 73:77] = 0.85  # vertical party wall splitting left [25..75] and right [75..125]
    for cx in (25, 75, 124):
        for cy in (25, 74):
            junc[cy, cx] = 0.9

    polys, _ = decode_hisup_polygons(body, party, junc, x0=549000.0, y0=4937000.0, res_m=0.2)
    assert len(polys) == 2, f"Expected 2 split adjacent houses, got {len(polys)}"


def test_predict_sliding_window_and_export_cad(tmp_path):
    model = HiSup2ChHAGNet(fpn_dim=32, pretrained=False).eval()
    x2 = np.zeros((2, 80, 96), dtype=np.float32)
    has_pts = np.ones((80, 96), dtype=bool)
    pb, pp, pj = predict_hisup_sliding_window(x2, has_pts, model, tile_size=64, stride=32, device=torch.device("cpu"))
    assert pb.shape == (80, 96) and pp.shape == (80, 96) and pj.shape == (80, 96)

    # Verify export_hisup_cad produces GPKG/GeoJSON/DXF with 3D height attributes
    from shapely.geometry import box
    poly = box(611004.0, 2569004.0, 611014.0, 2569012.0)
    xyz = np.array([
        [611002.0, 2569002.0, 100.0], [611016.0, 2569002.0, 100.0],
        [611002.0, 2569014.0, 100.0], [611016.0, 2569014.0, 100.0],
        [611009.0, 2569008.0, 107.5],
    ])
    cls = np.array([2, 2, 2, 2, 6], dtype=np.uint8)
    dtm_verts = (xyz[:4, :2], xyz[:4, 2])
    p_gpkg, gdf = export_hisup_cad([poly], xyz, cls, dtm_verts, tmp_path, prefix="test_hisup")
    assert p_gpkg.exists() and (tmp_path / "test_hisup.geojson").exists() and (tmp_path / "test_hisup.dxf").exists()
    gdf_r = gpd.read_file(p_gpkg)
    assert len(gdf_r) == 1 and abs(float(gdf_r.iloc[0]["hag_m"]) - 7.5) < 0.2


def test_run_hisup_on_las_end_to_end(tmp_path):
    """run_hisup_cad.py end-to-end smoke test on a synthetic LAS + saved 2-ch HiSup checkpoint."""
    from pipeline.spt_model import write_las12
    from run_hisup_cad import run_hisup_on_las

    xs, ys = np.meshgrid(np.arange(0, 20, 0.5), np.arange(0, 20, 0.5))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 5) & (gx <= 15) & (gy >= 5) & (gy <= 15)
    z = np.where(in_b, 8.0, 0.0) + 100.0
    cls = np.where(in_b, 6, 2).astype(np.uint8)
    xyz = np.stack([gx + 611000.0, gy + 2569000.0, z], axis=1)
    las_p = tmp_path / "synth.las"
    write_las12(las_p, xyz, None, cls)

    ckpt_p = tmp_path / "dummy_hisup.pt"
    m = HiSup2ChHAGNet(fpn_dim=32, pretrained=False).eval()
    save_hisup_model(ckpt_p, m)

    p_gpkg, gdf, _ = run_hisup_on_las(las_p, tmp_path / "out", prefix="synth_hisup", ckpt_path=ckpt_p, mode="2ch", tile_size=64, stride=32)
    assert p_gpkg.exists() and (tmp_path / "out/synth_hisup.dxf").exists()
