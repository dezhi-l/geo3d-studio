"""Unit tests for Native KIPPI Building Vectorizer (`pipeline/kippi_vectorize.py`)."""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import Polygon

from pipeline.kippi_vectorize import decode_hysteresis_kippi, kippi_vectorize_polygon


def test_kippi_preserves_true_roadside_chamfer_and_ortho_walls():
    """A 10m x 8m house with a true ~26 deg chamfered east wall must preserve its diagonal wall
    (never forced into a 90 deg box jutting into the road!) while keeping N/W/S walls strictly orthogonal.
    """
    res_m = 0.10
    H, W = 140, 160
    # True chamfered polygon: west x=2, south y=2..10, east slopes from (10, 2) to (13, 8), north y=10
    gt = Polygon([(2.0, 2.0), (10.0, 2.0), (13.0, 8.0), (13.0, 10.0), (2.0, 10.0)])
    body = np.zeros((H, W), dtype=np.float32)
    pts = np.round(np.asarray(gt.exterior.coords) / res_m).astype(np.int32)
    cv2.fillPoly(body, [pts.reshape(-1, 1, 2)], 0.95)

    out = kippi_vectorize_polygon(gt, body, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m)
    iou = out.intersection(gt).area / out.union(gt).area
    assert iou >= 0.94
    assert 4 <= len(out.exterior.coords) - 1 <= 6


def test_kippi_heals_jagged_rectangle_to_4v():
    """A slightly jagged 10m x 7m rectangle must be regularized cleanly to 4 vertices."""
    res_m = 0.10
    H, W = 120, 150
    gt = Polygon([(2.0, 2.0), (12.0, 2.0), (12.0, 9.0), (2.0, 9.0)])
    jagged = Polygon(
        [(2.0, 2.0), (6.0, 2.15), (12.0, 2.0), (11.85, 5.5), (12.0, 9.0), (7.0, 8.85), (2.0, 9.0)]
    )
    body = np.zeros((H, W), dtype=np.float32)
    body[20:90, 20:120] = 0.95
    out = kippi_vectorize_polygon(jagged, body, bx0=0, by0=0, x0=0.0, y0=0.0, res_m=res_m)
    assert len(out.exterior.coords) - 1 == 4
    assert out.intersection(gt).area / out.union(gt).area >= 0.95


def test_decode_hysteresis_kippi_splits_and_rescues_shed():
    """End-to-end decoder splits two touching houses and rescues a low-confidence forest shed with zero overlap."""
    res_m = 0.10
    H, W = 160, 180
    body = np.zeros((H, W), dtype=np.float32)
    dist = np.zeros((H, W), dtype=np.float32)

    # Two touching houses in [20..80] x [20..120]
    body[20:80, 20:120] = 0.92
    dist[26:74, 26:64] = 0.90
    dist[26:74, 76:114] = 0.90

    # Standalone low-confidence shed in [110..135] x [120..150] (prob=0.25 in [0.15, 0.45))
    body[110:135, 120:150] = 0.25
    dist[115:130, 125:145] = 0.70

    polys = decode_hysteresis_kippi(body, dist, x0=100.0, y0=200.0, res_m=res_m)
    assert len(polys) == 3
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area < 1e-3
