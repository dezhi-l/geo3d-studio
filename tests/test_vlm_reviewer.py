"""Unit tests for pipeline.vlm_reviewer and pipeline.obj_facade_renderer."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from shapely.geometry import Polygon

from pipeline.obj_facade_renderer import _score_facade_image_quality, select_top_facade_walls
from pipeline.qc_and_height import Pillar2DFields
from pipeline.vlm_reviewer import (
    VLMConfig,
    compute_basic_lidar_stats,
    parse_vlm_json,
    render_vlm_input_bytes,
    review_buildings_with_vlm,
)


def _synthetic_scene():
    H, W = 160, 160
    valid = np.ones((H, W), dtype=bool)
    hag_top = np.zeros((H, W), dtype=np.float32)
    hag_top[40:100, 40:100] = 12.2
    hag_low = np.zeros((H, W), dtype=np.float32)
    z_ground = np.full((H // 10, W // 10), 500.0, dtype=np.float32)
    fields = Pillar2DFields(
        x0=0.0, y0=0.0, res_m=0.20, H=H, W=W,
        valid=valid, hag_top=hag_top, hag_low=hag_low,
        planarity=np.full((H, W), 0.8, dtype=np.float32),
        scattering=np.full((H, W), 0.05, dtype=np.float32),
        p_bldg=np.full((H, W), 0.9, dtype=np.float32),
        p_veg=np.zeros((H, W), dtype=np.float32),
        z_ground=z_ground, z_ground_res=2.0,
    )
    rgb_su = np.full((H, W, 3), 140, dtype=np.uint8)
    poly = Polygon([(8, 8), (20, 8), (20, 20), (8, 20), (8, 8)])
    return poly, rgb_su, fields


def test_parse_vlm_json_handles_markdown_fences_and_qc_action():
    raw = '```json\n{"is_building": true, "building_type": "residential", "geometry_qc": "OK", "qc_action": "PASS", "ground_attached": false, "floors": 4, "confidence": 0.95, "reason": "清晰4层住宅"}\n```'
    d = parse_vlm_json(raw)
    assert d["is_building"] is True
    assert d["qc_action"] == "PASS"
    assert d["floors"] == 4


def test_dual_side_wall_selection_and_quality_scorer():
    rect = Polygon([(0, 0), (20, 0), (20, 8), (0, 8), (0, 0)])
    walls = select_top_facade_walls(rect, top_k=2)
    assert len(walls) == 2
    # Two longest walls are opposite facing (dot product ~ -1)
    assert float(np.dot(walls[0][2], walls[1][2])) < -0.5

    clean_wall = np.full((100, 100, 3), (180, 175, 170), dtype=np.uint8)
    tree_wall = np.full((100, 100, 3), (40, 110, 45), dtype=np.uint8)
    s_clean, _, _ = _score_facade_image_quality(clean_wall)
    s_tree, _, _ = _score_facade_image_quality(tree_wall)
    assert s_clean > s_tree


def test_render_vlm_input_bytes_valid_jpeg():
    poly, rgb_su, fields = _synthetic_scene()
    st = compute_basic_lidar_stats(poly, fields)
    jpg, has_fac = render_vlm_input_bytes(poly, [], rgb_su, fields, st, dom_res_m=0.20, tile_cache=None)
    assert jpg[:2] == b"\xff\xd8" and len(jpg) > 2000
    assert has_fac is False


def test_review_buildings_with_vlm_floor_height_and_checkpoint_resume(tmp_path: Path):
    poly, rgb_su, fields = _synthetic_scene()
    ckpt = tmp_path / "ckpt.jsonl"
    cfg = VLMConfig(base_url="https://api.example.com/v1", api_key="test-key", model="qwen3-vl-plus", workers=2)

    mock_resp = MagicMock()
    mock_resp.status_code = 200
    mock_resp.json.return_value = {
        "choices": [{
            "message": {
                "content": json.dumps({
                    "is_building": True,
                    "building_type": "residential",
                    "geometry_qc": "OK",
                    "qc_action": "PASS",
                    "ground_attached": False,
                    "floors": 4,
                    "confidence": 0.94,
                    "reason": "清晰4排住宅窗",
                }, ensure_ascii=False)
            }
        }]
    }

    with patch("pipeline.vlm_reviewer.requests.post", return_value=mock_resp) as m_post:
        recs1 = review_buildings_with_vlm([poly], rgb_su, fields, cfg, checkpoint_jsonl=ckpt, dom_res_m=0.20)
        assert m_post.call_count == 1
        assert recs1[0]["qc_action"] == "PASS"
        assert recs1[0]["floors"] == 4
        assert abs(recs1[0]["floor_height_m"] - 3.05) < 0.05
        assert abs(recs1[0]["z_eave"] - 512.2) < 0.2

        # Second run resumes 100% from JSONL checkpoint with 0 API calls
        recs2 = review_buildings_with_vlm([poly], rgb_su, fields, cfg, checkpoint_jsonl=ckpt, dom_res_m=0.20)
        assert m_post.call_count == 1
        assert recs2[0]["floor_height_m"] == recs1[0]["floor_height_m"]
