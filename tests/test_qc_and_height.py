"""Unit tests for pipeline.qc_and_height."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from pipeline.qc_and_height import (
    Pillar2DFields,
    inspect_polygon_geometry,
    run_qc_and_height_pipeline,
    try_autofix_odd_angles,
)


def _make_synthetic_fields(H: int = 150, W: int = 150, res: float = 0.20) -> Pillar2DFields:
    valid = np.ones((H, W), dtype=bool)
    hag_top = np.zeros((H, W), dtype=np.float32)
    hag_low = np.zeros((H, W), dtype=np.float32)
    planarity = np.full((H, W), 0.75, dtype=np.float32)
    scattering = np.full((H, W), 0.05, dtype=np.float32)
    p_bldg = np.zeros((H, W), dtype=np.float32)
    p_veg = np.zeros((H, W), dtype=np.float32)
    z_ground = np.full((H // 10, W // 10), 100.0, dtype=np.float32)
    return Pillar2DFields(
        x0=0.0, y0=0.0, res_m=res, H=H, W=W,
        valid=valid, hag_top=hag_top, hag_low=hag_low,
        planarity=planarity, scattering=scattering,
        p_bldg=p_bldg, p_veg=p_veg,
        z_ground=z_ground, z_ground_res=2.0,
    )


def test_geometry_angle_odd_and_autofix():
    # 10m x 10m building with a mild 1.2m slanted bevel at one corner
    poly = Polygon([(0, 0), (10, 0), (10, 8.8), (9.4, 10), (0, 10), (0, 0)])
    info = inspect_polygon_geometry(poly)
    assert "ANGLE_ODD" in info["flags"]
    assert info["n_odd_angles"] >= 1

    fixed, ok = try_autofix_odd_angles(poly)
    assert ok
    assert inspect_polygon_geometry(fixed)["n_odd_angles"] < info["n_odd_angles"]


def test_independent_building_height_and_floors():
    f = _make_synthetic_fields()
    # 10m x 10m building at x=[5,15], y=[5,15] -> cols [25,75], rows [25,75], height 9.1m (3 floors)
    f.hag_top[25:75, 25:75] = 9.1
    f.p_bldg[25:75, 25:75] = 0.92
    poly = Polygon([(5, 5), (15, 5), (15, 15), (5, 15), (5, 5)])

    _, recs = run_qc_and_height_pipeline([poly], f, floor_height_m=3.0)
    r = recs[0]
    assert r["qc_status"] == "PASS"
    assert r["ground_attached"] == 0
    assert abs(r["height_m"] - 9.1) < 0.2
    assert abs(r["z_eave"] - 109.1) < 0.2
    assert r["floors"] == 3
    assert r["attr_source"] == "LIDAR_HAG"


def test_ground_attached_slope_building_flags_image_floor():
    f = _make_synthetic_fields()
    # Building at [5,15]x[5,15], roof HAG = 6.0m
    f.hag_top[25:75, 25:75] = 6.0
    f.p_bldg[25:75, 25:75] = 0.90
    # North side [15,20] has elevated non-building hillside flush with roof (5.8m)
    f.hag_top[75:110, 20:80] = 5.8
    f.hag_low[75:110, 20:80] = 5.5
    poly = Polygon([(5, 5), (15, 5), (15, 15), (5, 15), (5, 5)])

    _, recs = run_qc_and_height_pipeline([poly], f, floor_height_m=3.0)
    r = recs[0]
    assert r["ground_attached"] == 1
    assert r["attr_source"] == "IMAGE_FLOOR_NEEDED"
    assert "GROUND_ATTACHED" in r["qc_flags"]
    assert r["qc_status"] == "MANUAL_REVIEW"


def test_water_pond_or_forest_rejected():
    f = _make_synthetic_fields()
    # Pond: no valid LiDAR points inside [5,15]x[5,15]
    f.valid[25:75, 25:75] = False
    poly_pond = Polygon([(5, 5), (15, 5), (15, 15), (5, 15), (5, 5)])
    _, recs = run_qc_and_height_pipeline([poly_pond], f)
    assert recs[0]["qc_status"] == "REJECTED"
    assert "LOW_OCCUPANCY" in recs[0]["qc_flags"]
