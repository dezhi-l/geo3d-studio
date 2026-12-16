"""Baseline tests for graph building, connected-ground filter and Delaunay TIN HAG."""
from __future__ import annotations

import numpy as np

from pipeline.config import PROFILE_1TO500
from pipeline.tin_hag import build_tile_graph, delaunay_tin_hag, filter_connected_ground


def test_build_graph_offset_subtracted(scene):
    xyz, _ = scene
    g = build_tile_graph(xyz, cfg=PROFILE_1TO500, keep_voxel_map=True)
    assert g is not None
    assert g["x"].shape[1] == 33 and g["edge_attr"].shape[1] == 8
    # local coords must be small (offset subtracted), never UTM magnitude
    assert float(g["sp_pos"].abs().max()) < 200.0
    assert g["edge_index"].max() < g["n_sp"]


def test_tin_hag_flat_and_sloped(scene, sloped_scene):
    for xyz, lab in (scene, sloped_scene):
        loc = (xyz - xyz.min(0)).astype(np.float32)
        is_g = lab == 0
        hag = delaunay_tin_hag(loc, np.ones(len(loc)), is_g, grid_m=2.0)
        assert np.median(hag[is_g]) < 0.15
        roof = (lab == 7) & (hag > 4)
        assert abs(np.median(hag[roof]) - 8.0) < 0.6  # roof stays 8m even on 22-deg slope


def test_connected_ground_drops_rooftop_island():
    # chain 0-1-2-3 ground (big), node 4 isolated tiny "ground" on a roof
    is_g = np.array([1, 1, 1, 1, 1], bool)
    ei = np.array([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
    area = np.array([100, 100, 100, 100, 1.0])
    clean = filter_connected_ground(is_g, ei, area)
    assert clean[:4].all() and not clean[4]
