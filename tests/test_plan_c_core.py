"""Unit tests for Plan C core modules: Stage 3.5 Wall-Snap Multi-Label & ONNX pillar packing."""
from __future__ import annotations

import numpy as np
from shapely.geometry import box

from pipeline.onnx_infer import scatter_pillars_to_dense
from pipeline.qc_and_height import Pillar2DFields
from pipeline.wall_snap_multilabel import (
    WallCloud,
    cluster_connected_blocks,
    refine_block_multilabel,
    snap_edge_to_vertical_walls,
)


class _DummyWallCache:
    def __init__(self, wc: WallCloud) -> None:
        self.wc = wc

    def get_walls_in_bbox(self, minx: float, miny: float, maxx: float, maxy: float) -> WallCloud:
        return self.wc


def test_snap_edge_to_vertical_walls_recovers_exact_shift() -> None:
    # Draft edge along y=0 from x=0..10 (CCW outward normal = (0, -1)); true wall is at y = +0.20 (inward by -0.20)
    xs = np.linspace(0.2, 9.8, 40)
    ys = np.full_like(xs, 0.20)
    zs = np.full_like(xs, 5.0, dtype=np.float32)
    nxy = np.tile(np.array([[0.0, -1.0]], dtype=np.float32), (len(xs), 1))
    area = np.full(len(xs), 0.25, dtype=np.float32)
    wc = WallCloud(xy=np.column_stack([xs, ys]), z=zs, nxy=nxy, area=area)

    ev = snap_edge_to_vertical_walls(np.array([0.0, 0.0]), np.array([10.0, 0.0]), wc, z_lo=1.0, z_hi=10.0)
    assert ev.evidence_source == "WALL_FIT"
    assert abs(ev.wall_shift_m - (-0.20)) < 0.02
    assert ev.wall_residual_cm < 1.0


def test_refine_block_multilabel_eliminates_party_wall_overlap() -> None:
    # Two adjacent buildings overlapping by 0.20m along x=10
    p1 = box(0.0, 0.0, 10.1, 8.0)
    p2 = box(9.9, 0.0, 20.0, 8.0)
    blocks = cluster_connected_blocks([p1, p2], touch_dist_m=1.0)
    assert len(blocks) == 1 and len(blocks[0]) == 2

    H, W = 60, 120
    fields = Pillar2DFields(
        x0=-2.0, y0=-2.0, res_m=0.20, H=H, W=W,
        valid=np.ones((H, W), dtype=bool),
        hag_top=np.full((H, W), 8.0, dtype=np.float32),
        hag_low=np.zeros((H, W), dtype=np.float32),
        planarity=np.ones((H, W), dtype=np.float32),
        scattering=np.zeros((H, W), dtype=np.float32),
        p_bldg=np.full((H, W), 0.9, dtype=np.float32),
        p_veg=np.zeros((H, W), dtype=np.float32),
    )
    empty_wc = WallCloud(np.zeros((0, 2)), np.zeros((0,), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.float32))
    out_polys, _ = refine_block_multilabel([p1, p2], _DummyWallCache(empty_wc), fields, enable_height_split=False)
    assert len(out_polys) == 2
    inter_area = out_polys[0]["geometry"].intersection(out_polys[1]["geometry"]).area
    assert inter_area < 1e-4


def test_scatter_pillars_to_dense_shapes() -> None:
    pf = np.ones((5, 6, 8), dtype=np.float32)
    pv = np.ones((5, 6), dtype=np.float32)
    occ = np.array([[0, 0], [1, 2], [3, 4], [5, 6], [7, 8]], dtype=np.int32)
    fd, vd = scatter_pillars_to_dense(pf, pv, occ, H=16, W=16)
    assert fd.shape == (1, 6, 8, 16, 16)
    assert vd.shape == (1, 6, 16, 16)
    assert float(vd[0, :, 1, 2].sum()) == 6.0
    assert float(vd[0, :, 0, 1].sum()) == 0.0
