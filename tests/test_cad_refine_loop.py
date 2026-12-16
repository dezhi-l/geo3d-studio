"""Unit tests for S2Bench-inspired Phase 2 `pipeline/cad_refine_loop.py`."""
from __future__ import annotations

import numpy as np
from shapely.geometry import Polygon

from pipeline.cad_refine_loop import refine_flagged_buildings_loop


def test_phase2_closed_loop_fixes_bimodal_merge_and_overlap():
    H, W = 160, 160
    res_m = 0.20
    hag = np.zeros((H, W), dtype=np.float32)

    # 1. Bimodal stepped merged roof (left 4m, right 10m) -> should split into 2!
    hag[20:70, 10:50] = 4.0
    hag[20:70, 50:90] = 10.0
    p_merged = Polygon([(2.0, 4.0), (18.0, 4.0), (18.0, 14.0), (2.0, 14.0)])

    # 2. Two overlapping buildings -> overlap should be resolved to 0!
    hag[90:130, 10:60] = 6.0
    hag[90:130, 55:100] = 6.0
    p_ov1 = Polygon([(2.0, 18.0), (12.0, 18.0), (12.0, 26.0), (2.0, 26.0)])
    p_ov2 = Polygon([(11.0, 18.0), (20.0, 18.0), (20.0, 26.0), (11.0, 26.0)])

    refined, st = refine_flagged_buildings_loop([p_merged, p_ov1, p_ov2], hag, x0=0.0, y0=0.0, res_m=res_m)
    assert st["n_bimodal_split"] == 1
    assert st["n_overlap_fixed"] >= 1
    assert st["after_bimodal"] == 0
    assert st["after_overlaps"] == 0
    assert st["after_risk_sum"] < st["before_risk_sum"]
    assert len(refined) == 4
