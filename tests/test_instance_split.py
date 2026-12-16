"""Unit tests for upstream eave-1m foliage cleaning and joint building instance splitting."""
from __future__ import annotations

import numpy as np
from shapely.geometry import box

from pipeline.instance_split import (
    clean_eave_foliage_1m,
    split_by_roof_normal_orientation,
    split_connected_buildings,
    split_narrow_neck_2d,
)


def test_clean_eave_foliage_1m_protects_interior_roof():
    """High-scattering foliage in the outer 1.0m eave band must be removed while interior roof stays 100% intact."""
    rng = np.random.default_rng(0)
    # 12x12m flat roof [0,12] x [0,12] at z=6m
    roof = np.c_[rng.uniform(0, 12, 1600), rng.uniform(0, 12, 1600), 6.0 + rng.normal(0, 0.02, 1600)]
    # Add noisy interior bump at center [5,7] x [5,7] (simulates corrugated skylight/AC unit -> MUST STAY!)
    interior_noise = np.c_[rng.uniform(5, 7, 120), rng.uniform(5, 7, 120), rng.uniform(5.6, 6.8, 120)]
    # Add 3D tree crown blob touching outer eave x in [11.2, 13.0], y in [4, 8] -> MUST BE DROPPED!
    eave_tree = np.c_[rng.uniform(11.3, 12.8, 250), rng.uniform(4, 8, 250), rng.uniform(5.0, 9.0, 250)]

    pts = np.vstack([roof, interior_noise, eave_tree])
    fp = box(0.0, 0.0, 12.0, 12.0)
    cleaned = clean_eave_foliage_1m(pts, footprint=fp, eave_band_m=1.0)

    # Interior [4..8, 4..8] must keep 100% of its points!
    in_center_before = ((pts[:, 0] >= 4) & (pts[:, 0] <= 8) & (pts[:, 1] >= 4) & (pts[:, 1] <= 8)).sum()
    in_center_after = ((cleaned[:, 0] >= 4) & (cleaned[:, 0] <= 8) & (cleaned[:, 1] >= 4) & (cleaned[:, 1] <= 8)).sum()
    assert in_center_after == in_center_before

    # Outer eave tree (x > 12.0) must be substantially reduced
    tree_after = (cleaned[:, 0] > 12.0).sum()
    assert tree_after < 80


def test_split_narrow_neck_2d_breaks_touching_bridge():
    """Two 10x10m buildings connected by a 0.8m narrow bridge must split into 2 instances."""
    rng = np.random.default_rng(1)
    b1 = np.c_[rng.uniform(0, 10, 600), rng.uniform(0, 10, 600), np.full(600, 8.0)]
    b2 = np.c_[rng.uniform(12, 22, 600), rng.uniform(0, 10, 600), np.full(600, 8.0)]
    bridge = np.c_[rng.uniform(10, 12, 50), rng.uniform(4.6, 5.4, 50), np.full(50, 8.0)]
    parts = split_narrow_neck_2d(np.vstack([b1, b2, bridge]), neck_erode_m=0.75)
    assert len(parts) == 2


def test_split_by_roof_normal_keeps_single_gable_and_splits_perpendicular_neighbors():
    """A single double-pitched gable roof stays 1 piece; two touching perpendicular gables split into 2."""
    rng = np.random.default_rng(2)
    # Single gable house 1: x in [0, 12], y in [0, 8], ridge along x at y=4 (30-deg slopes)
    x1 = rng.uniform(0, 12, 800)
    y1 = rng.uniform(0, 8, 800)
    z1 = 6.0 + 0.55 * (4.0 - np.abs(y1 - 4.0))
    gable1 = np.c_[x1, y1, z1]
    assert len(split_by_roof_normal_orientation(gable1)) == 1

    # Touching equal-height gable house 2: x in [12, 20], y in [0, 12], ridge along y at x=16
    x2 = rng.uniform(12, 20, 800)
    y2 = rng.uniform(0, 12, 800)
    z2 = 6.0 + 0.55 * (4.0 - np.abs(x2 - 16.0))
    gable2 = np.c_[x2, y2, z2]

    parts = split_by_roof_normal_orientation(np.vstack([gable1, gable2]))
    assert len(parts) == 2


def test_split_connected_buildings_end_to_end():
    """Combined 3D height-tier + narrow-neck split separates a 2-tier tower+podium cleanly."""
    rng = np.random.default_rng(3)
    podium = np.c_[rng.uniform(0, 20, 500), rng.uniform(0, 20, 500), np.full(500, 10.0)]
    tower = np.c_[rng.uniform(5, 15, 400), rng.uniform(5, 15, 400), np.full(400, 32.0)]
    parts = split_connected_buildings(np.vstack([podium, tower]))
    assert len(parts) == 2


def test_filter_roof_surface_keeps_full_sloped_hillside_roof():
    """filter_roof_surface must NOT truncate the lower 15% of a long sloped hillside roof."""
    from pipeline.instance_split import filter_roof_surface
    rng = np.random.default_rng(4)
    # 60m long factory sloped along x (dz = 8m across length)
    x = rng.uniform(0, 60, 2000)
    y = rng.uniform(0, 15, 2000)
    z = 10.0 + 0.12 * x + rng.normal(0, 0.02, 2000)
    roof = np.c_[x, y, z]
    kept = filter_roof_surface(roof, nz_min=0.45)
    assert len(kept) >= 0.98 * len(roof)
    assert kept[:, 0].min() < 1.0  # downhill end preserved!


def test_split_by_roof_normal_never_shreds_flat_or_corrugated_roof():
    """A flat/gently-sloped commercial or corrugated factory roof with skylights/HVAC bumps must stay 1 intact piece."""
    rng = np.random.default_rng(5)
    # 60x20m gently-sloped corrugated metal factory + noisy skylight strips
    x = rng.uniform(0, 60, 2400)
    y = rng.uniform(0, 20, 2400)
    z = 10.0 + 0.08 * np.abs(y - 10.0) + 0.06 * np.sin(0.8 * x) + rng.normal(0, 0.04, 2400)
    # Add raised HVAC / skylight boxes along the roof
    for cx in (12.0, 28.0, 44.0):
        bx = rng.uniform(cx - 2, cx + 2, 80)
        by = rng.uniform(8, 12, 80)
        bz = 11.2 + rng.normal(0, 0.08, 80)
        x, y, z = np.concatenate([x, bx]), np.concatenate([y, by]), np.concatenate([z, bz])
    roof = np.c_[x, y, z]
    parts = split_by_roof_normal_orientation(roof)
    assert len(parts) == 1, f"Expected intact single roof, got {len(parts)} shredded pieces!"
