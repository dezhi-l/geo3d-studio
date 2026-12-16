"""Unit tests for S2Bench-inspired Phase 1 `pipeline/cad_validate.py`."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from pipeline.cad_validate import validate_cad_buildings


def test_validate_catches_all_four_gt_free_assertions():
    H, W = 160, 160
    res_m = 0.20
    hag = np.zeros((H, W), dtype=np.float32)

    # 1. Clean 10m x 8m building aligned with LiDAR roof (HAG = 6.0m) -> PASS
    hag[10:50, 10:60] = 6.0
    p_clean = Polygon([(2.0, 2.0), (12.0, 2.0), (12.0, 10.0), (2.0, 10.0)])

    # 2. Shifted building (+1.4m off LiDAR roof) -> EDGE_LIDAR_MISMATCH
    p_shift = Polygon([(3.4, 2.0), (13.4, 2.0), (13.4, 10.0), (3.4, 10.0)])

    # 3. Bimodal stepped roof (left half 4m, right half 10m) -> HAG_BIMODAL_MERGE
    hag[70:110, 10:40] = 4.0
    hag[70:110, 40:70] = 10.0
    p_bimodal = Polygon([(2.0, 14.0), (14.0, 14.0), (14.0, 22.0), (2.0, 22.0)])

    # 4. Acute spike + oblique non-ortho polygon + narrow 0.15m sliver neighbor
    hag[70:110, 90:130] = 5.0
    p_oblique = Polygon([(18.0, 14.0), (24.0, 16.0), (26.0, 22.0), (20.0, 20.0), (18.2, 14.2)])
    p_sliver = Polygon([(26.15, 14.0), (30.0, 14.0), (30.0, 22.0), (26.15, 22.0)])

    res_clean = validate_cad_buildings([p_clean], hag, x0=0.0, y0=0.0, res_m=res_m)
    assert res_clean[0]["val_status"] == "PASS"

    res_all = validate_cad_buildings([p_clean, p_shift, p_bimodal, p_oblique, p_sliver], hag, x0=0.0, y0=0.0, res_m=res_m)
    assert "EDGE_LIDAR_MISMATCH" in res_all[1]["fail_reasons"]
    assert "TOPO_OVERLAP" in res_all[1]["fail_reasons"]
    assert "HAG_BIMODAL_MERGE" in res_all[2]["fail_reasons"]
    assert "NON_ORTHO_EDGE" in res_all[3]["fail_reasons"]
    assert "TOPO_SLIVER_GAP" in res_all[4]["fail_reasons"]


def test_hillside_factory_and_eave_overhang_immune():
    H, W = 160, 160
    res_m = 0.20
    hag = np.zeros((H, W), dtype=np.float32)
    z_roof = np.full((H, W), np.nan, dtype=np.float32)

    # 1. Hillside factory (20m x 8m): HAG slopes 4m -> 9m, absolute Z_roof is a single flat plane
    xs = np.linspace(4.0, 9.0, 100, dtype=np.float32)[None, :]
    hag[10:50, 10:110] = xs
    z_roof[10:50, 10:110] = 2085.4
    p_factory = Polygon([(2.0, 2.0), (22.0, 2.0), (22.0, 10.0), (2.0, 10.0)])

    res_z = validate_cad_buildings([p_factory], hag, x0=0.0, y0=0.0, res_m=res_m, z_roof_map=z_roof)
    assert "HAG_BIMODAL_MERGE" not in res_z[0]["fail_reasons"]
    res_hag_only = validate_cad_buildings([p_factory], hag, x0=0.0, y0=0.0, res_m=res_m)
    assert "HAG_BIMODAL_MERGE" not in res_hag_only[0]["fail_reasons"]

    # 2. Overhanging eave (0.6m = 3px outer rim drops from 7m roof to 2m porch / 0m ground)
    hag[80:120, 20:80] = 2.0
    hag[83:117, 23:77] = 7.0
    z_roof[80:120, 20:80] = 2082.0
    z_roof[83:117, 23:77] = 2087.0
    p_eave = Polygon([(4.0, 16.0), (16.0, 16.0), (16.0, 24.0), (4.0, 24.0)])

    res_eave = validate_cad_buildings([p_eave], hag, x0=0.0, y0=0.0, res_m=res_m, z_roof_map=z_roof)
    assert "HAG_BIMODAL_MERGE" not in res_eave[0]["fail_reasons"]
    assert "EDGE_LIDAR_MISMATCH" not in res_eave[0]["fail_reasons"]

