"""Unit tests for `pipeline/cgal_regularize.py` (CGAL Shape_regularization::Contours + micro-step absorber)."""
from __future__ import annotations

from shapely.geometry import Polygon

from pipeline.cgal_regularize import absorb_ortho_micro_steps, regularize_polygons_cgal


def test_absorb_ortho_micro_steps_cleans_staircase_and_keeps_real_wing():
    # 20m x 10m rectangle with two 0.4m micro-jogs along its east wall -> should collapse to 4 vertices!
    stair = Polygon([
        (0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (10.4, 6.0), (10.4, 12.0),
        (10.0, 12.0), (10.0, 20.0), (0.0, 20.0),
    ])
    cleaned = absorb_ortho_micro_steps(stair, max_step_m=0.65)
    assert len(cleaned.exterior.coords) - 1 == 4
    assert cleaned.intersection(stair).area / cleaned.union(stair).area >= 0.95

    # Real L-shaped building with a 4.0m setback -> must stay 6 vertices!
    l_shape = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 6.0), (6.0, 6.0), (6.0, 12.0), (0.0, 12.0)])
    kept = absorb_ortho_micro_steps(l_shape, max_step_m=0.65)
    assert len(kept.exterior.coords) - 1 == 6


def test_regularize_polygons_cgal_straightens_crooked_buildings():
    # Slightly crooked rectangle + small micro-step
    crooked = Polygon([
        (0.0, 0.0), (5.0, 0.2), (10.1, 0.05), (10.2, 4.0), (10.5, 4.1),
        (10.4, 8.0), (0.1, 8.1), (-0.1, 4.0),
    ])
    out = regularize_polygons_cgal([crooked], mode="multi", pre_simplify_m=0.35, max_offset_m=0.55, max_micro_step_m=0.65)
    assert len(out) == 1
    assert len(out[0].exterior.coords) - 1 <= 6
    assert out[0].intersection(crooked).area / out[0].union(crooked).area >= 0.90
