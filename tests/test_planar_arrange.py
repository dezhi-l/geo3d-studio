"""Unit tests for First-Principles 2D Planar Line-Arrangement + Dinic Min-Cut CAD decoder."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from pipeline.planar_arrange import (
    decode_planar_arrangement_cad,
    heal_block_via_planar_arrangement,
    partition_block_by_straight_arrangement_cuts,
)


def test_planar_arrangement_heals_c_shaped_tree_bite_into_4v_rectangle():
    """A 10m x 8m rectangular roof with a 1.3m-deep C-shaped tree bite (8v) must heal to 4v,
    while a true 10m x 8m L-shaped house (missing a 5m x 4m corner quadrant) must remain 6v!
    """
    res_m = 0.10
    H = W = 140
    # 1. C-shaped tree bite on North wall: [2.0..12.0] x [2.0..10.0] with [5.5..8.0] x [8.7..10.0] bitten
    notched = Polygon(
        [
            (2.0, 2.0),
            (12.0, 2.0),
            (12.0, 10.0),
            (8.0, 10.0),
            (8.0, 8.7),
            (5.5, 8.7),
            (5.5, 10.0),
            (2.0, 10.0),
        ]
    )
    body = np.full((H, W), 0.02, dtype=np.float32)
    body[20:100, 20:120] = 0.92
    # Tree canopy suppresses roof prob inside the 1.3m x 2.5m bite to ~0.30 (below 0.45 threshold!)
    body[87:100, 55:80] = 0.30

    healed = heal_block_via_planar_arrangement(notched, body, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m)
    assert len(healed.exterior.coords) - 1 == 4
    assert abs(healed.area - 80.0) < 1.5

    # 2. True L-shaped building: [2.0..12.0] x [2.0..10.0] missing [7.0..12.0] x [6.0..10.0] (20 m^2 empty corner)
    l_shape = Polygon([(2.0, 2.0), (12.0, 2.0), (12.0, 6.0), (7.0, 6.0), (7.0, 10.0), (2.0, 10.0)])
    body_l = np.full((H, W), 0.02, dtype=np.float32)
    body_l[20:60, 20:120] = 0.94
    body_l[60:100, 20:70] = 0.94
    kept_l = heal_block_via_planar_arrangement(l_shape, body_l, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m)
    assert len(kept_l.exterior.coords) - 1 == 6
    assert abs(kept_l.area - 60.0) < 1.5


def test_straight_arrangement_cut_rescues_narrow_annex_and_rejects_paint_stripe():
    """1) Rejects false paint-stripe split on a flat factory when P_seam ~ 0;
    2) Splits a narrow 2.0m x 5.0m annex whose EDT failed to reach 0.50 when P_seam = 0.85,
       producing two exact 4v rectangles with zero gap and zero overlap!
    """
    res_m = 0.10
    H, W = 120, 180
    outer = Polygon([(2.0, 2.0), (16.0, 2.0), (16.0, 8.0), (2.0, 8.0)])
    im = np.zeros((H, W), dtype=np.uint8)
    im[20:80, 20:160] = 1
    body = im.astype(np.float32) * 0.95

    # Case A: False paint stripe dipping D_inner to 0.35 across x=9.0m, but P_seam == 0.02!
    dist_paint = np.zeros((H, W), dtype=np.float32)
    dist_paint[24:76, 24:156] = 0.90
    dist_paint[20:80, 88:92] = 0.35
    seam_paint = np.full((H, W), 0.02, dtype=np.float32)
    pcs_paint = partition_block_by_straight_arrangement_cuts(
        outer, im, body, dist_paint, seam_paint, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m
    )
    assert len(pcs_paint) == 1

    # Case B: True main house [2..13.8m] + narrow 2.2m annex [13.8..16.0m] where annex EDT < 0.50, P_seam = 0.88!
    dist_annex = np.zeros((H, W), dtype=np.float32)
    dist_annex[25:75, 25:132] = 0.92
    dist_annex[25:75, 141:156] = 0.42  # too narrow for EDT >= 0.50!
    seam_annex = np.full((H, W), 0.02, dtype=np.float32)
    seam_annex[20:80, 137:140] = 0.88  # crisp party-wall line at x ~ 13.85m

    pcs_annex = partition_block_by_straight_arrangement_cuts(
        outer, im, body, dist_annex, seam_annex, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m
    )
    assert len(pcs_annex) == 2
    for p in pcs_annex:
        assert len(p.exterior.coords) - 1 == 4
    # Exact partition: sum of areas == outer.area and intersection area == 0!
    assert abs(sum(p.area for p in pcs_annex) - outer.area) < 1e-3
    assert pcs_annex[0].intersection(pcs_annex[1]).area < 1e-6


def test_decode_planar_arrangement_cad_end_to_end():
    res_m = 0.10
    H = W = 120
    body = np.zeros((H, W), dtype=np.float32)
    dist = np.zeros((H, W), dtype=np.float32)
    seam = np.zeros((H, W), dtype=np.float32)
    body[20:90, 20:100] = 0.92
    dist[26:84, 26:56] = 0.90
    dist[26:84, 64:94] = 0.90
    seam[20:90, 59:62] = 0.85
    polys = decode_planar_arrangement_cad(body, dist, x0=100.0, y0=200.0, res_m=res_m, seam_prob=seam)
    assert len(polys) == 2
    assert all(len(p.exterior.coords) - 1 == 4 for p in polys)


def test_2x2_four_corner_checkerboard_compound_never_merges_diagonals():
    """Four houses meeting at a 4-way corner intersection must stay 4 distinct rectangles (never merge diagonals!)."""
    res_m = 0.10
    H = W = 160
    body = np.zeros((H, W), dtype=np.float32)
    dist = np.zeros((H, W), dtype=np.float32)
    seam = np.zeros((H, W), dtype=np.float32)
    body[20:140, 20:140] = 0.95
    for y0_i, y1_i in ((25, 75), (85, 135)):
        for x0_i, x1_i in ((25, 75), (85, 135)):
            dist[y0_i:y1_i, x0_i:x1_i] = 0.92
    seam[79:82, 20:140] = 0.85
    seam[20:140, 79:82] = 0.85
    polys = decode_planar_arrangement_cad(body, dist, x0=0.0, y0=0.0, res_m=res_m, seam_prob=seam)
    assert len(polys) == 4
    assert abs(sum(p.area for p in polys) - 144.0) < 3.0


def test_3d_roof_plane_continuity_vetoes_false_factory_split():
    """A large >= 400 m^2 coplanar industrial roof must NOT be split by a false P_seam stripe when 3D HAG & normal match."""
    res_m = 0.20
    H, W = 120, 220  # 24m x 44m canvas
    outer = Polygon([(2.0, 2.0), (42.0, 2.0), (42.0, 22.0), (2.0, 22.0)])  # 800 m^2 single factory
    im = np.zeros((H, W), dtype=np.uint8)
    im[10:110, 10:210] = 1
    body = im.astype(np.float32) * 0.95
    dist = np.zeros((H, W), dtype=np.float32)
    dist[14:106, 14:150] = 0.90  # ~500 m^2 main core
    dist[14:106, 156:206] = 0.90  # ~180 m^2 second core across false paint seam
    seam = np.zeros((H, W), dtype=np.float32)
    seam[10:110, 151:155] = 0.92  # false P_seam stripe on paint line!

    # Same 3D roof plane (HAG = 8.0m, normal = (0, 0, 1)) across the entire factory
    hag = np.where(im > 0, 8.0, 0.0).astype(np.float32)
    norm = np.zeros((3, H, W), dtype=np.float32)
    norm[2] = 1.0

    pcs_no_veto = partition_block_by_straight_arrangement_cuts(
        outer, im, body, dist, seam, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m
    )
    pcs_vetoed = partition_block_by_straight_arrangement_cuts(
        outer, im, body, dist, seam, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m,
        roof_hag_crop=hag, roof_norm_crop=norm,
    )
    assert len(pcs_no_veto) == 2
    assert len(pcs_vetoed) == 1
    assert abs(pcs_vetoed[0].area - 800.0) < 1.0
