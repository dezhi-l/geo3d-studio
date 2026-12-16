"""Baseline tests for SPT model, graph-cut, LAS IO and CAD vectorization."""
from __future__ import annotations

import laspy
import numpy as np
import torch

from pipeline.cad_vectorize import mdl_select_cad, split_by_3d_height_tiers, vectorize_las_to_cad
from pipeline.config import CKPT_PATH, PROFILE_1TO500
from pipeline.spt_model import (
    SuperpointTransformerDALES8,
    adaptive_graphcut_building,
    dales8_to_asprs,
    infer_tile_modelA,
    load_modelA,
    write_las12,
)
from pipeline.tin_hag import build_tile_graph


def test_model_forward_shape():
    m = SuperpointTransformerDALES8(in_ch=9, edge_ch=4)
    x = torch.randn(10, 9)
    ei = torch.tensor([[0, 1, 2], [1, 2, 3]])
    assert m(x, ei, torch.randn(3, 4)).shape == (10, 8)


def test_graphcut_fixes_isolated_flip():
    # 5 coplanar same-height nodes, middle one weakly predicts ground
    probs = np.zeros((5, 8), np.float32)
    probs[:, 7] = 0.9; probs[:, 0] = 0.1
    probs[2, 7], probs[2, 0] = 0.45, 0.55
    u = np.array([0, 1, 1, 2, 2, 3, 3, 4]); v = np.array([1, 0, 2, 1, 3, 2, 4, 3])
    e4 = np.zeros((8, 4), np.float32); e4[:, 2] = 1.0
    assert (adaptive_graphcut_building(probs, np.stack([u, v]), e4, np.full(5, 8.0)) == 7).all()


def test_asprs_mapping():
    assert dales8_to_asprs(np.array([0, 1, 7])).tolist() == [2, 5, 6]


def test_las_roundtrip_and_cad(tmp_path, scene):
    xyz, lab = scene
    p = tmp_path / "s.las"
    write_las12(p, xyz, None, dales8_to_asprs(lab))
    las = laspy.read(str(p))
    assert np.allclose(np.asarray(las.x), xyz[:, 0], atol=2e-3)
    _, gdf = vectorize_las_to_cad(p, tmp_path, "t", grid_res=0.1)
    assert len(gdf) == 1
    assert abs(gdf.geometry.iloc[0].area - 240.0) / 240.0 < 0.06
    assert (tmp_path / "t.dxf").exists()


def test_height_tier_split():
    m = np.zeros((200, 200), np.uint8); m[20:180, 20:180] = 1
    z = np.full(m.shape, np.nan, np.float32)
    rng = np.random.default_rng(0)
    z[20:180, 20:100] = 10.0; z[20:180, 100:180] = 25.0
    z += rng.normal(0, 0.3, z.shape).astype(np.float32)  # realistic roof noise
    assert len(split_by_3d_height_tiers(m, z, dz_split=1.6)) == 2


def test_mdl_select_cad_prefers_clean_orthogonal_under_notch():
    """A rectangular footprint with a small tree-bite notch should yield a clean 4-vertex orthogonal polygon."""
    m = np.zeros((160, 220), np.uint8)
    m[20:140, 20:200] = 1
    m[20:32, 95:115] = 0  # small 1.2m x 2.0m tree bite on top edge
    poly = mdl_select_cad(m, 0, 0, 0.0, 0.0, G=0.1, min_area_m2=5.0)
    assert poly is not None
    assert len(poly.exterior.coords) - 1 <= 6
    assert abs(poly.area - 216.0) / 216.0 < 0.05


def test_infer_tile_modelA_v2_hag_repart(scene):
    """Default Joint v2 checkpoint must run HAG-repartitioned inference cleanly on synthetic scene."""
    xyz, _ = scene
    g = build_tile_graph(xyz, cfg=PROFILE_1TO500, keep_voxel_map=True)
    m1, mu1, sd1, m2, mu2, sd2, dev = load_modelA(CKPT_PATH, device=torch.device("cpu"))
    assert getattr(m2, "hag_repart", False) is True
    pred_sp, hag_sp = infer_tile_modelA(g, m1, mu1, sd1, m2, mu2, sd2, dev)
    assert len(pred_sp) == len(hag_sp) == int(g["vox_sp"].max()) + 1
    assert set(np.unique(pred_sp)).issubset({0, 1, 7})
