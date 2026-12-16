"""Unit tests for the one-click release entrypoint `run_v73_cad.py`."""
from __future__ import annotations

from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
from shapely.geometry import Polygon

from run_v73_cad import (
    build_arg_parser,
    export_v73_deliverables,
    load_pfn6d_maps,
    rasterize_z_roof_from_las,
)


def test_load_pfn6d_maps_decodes_hag_and_softprobs(tmp_path: Path):
    H, W = 16, 16
    x0, y0 = 100.0, 200.0
    grid_idx = np.full((H, W), -1, dtype=np.int32)
    has_pts = np.zeros((H, W), dtype=bool)
    grid_idx[4, 5] = 0
    has_pts[4, 5] = True

    hag_true = 6.5
    pil_feat = np.zeros((1, 4, 6), dtype=np.float32)
    pil_valid = np.zeros((1, 4), dtype=np.float32)
    pil_feat[0, 0] = [np.log1p(hag_true) / 4.0, 0.95, 0.9, 0.05, 0.85, 0.10]
    pil_feat[0, 1] = [np.log1p(2.0) / 4.0, 0.90, 0.8, 0.10, 0.75, 0.20]
    pil_valid[0, :2] = 1.0

    p = tmp_path / "pfn6d.npz"
    np.savez(p, H=H, W=W, x0=x0, y0=y0, pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx, has_pts=has_pts)

    out = load_pfn6d_maps(p)
    assert np.isclose(out["max_hag"][4, 5], hag_true, atol=1e-3)
    assert np.isclose(out["p_bldg_map"][4, 5], 0.80, atol=1e-4)
    assert np.isclose(out["p_veg_map"][4, 5], 0.15, atol=1e-4)
    assert out["max_hag"][0, 0] == 0.0


def test_rasterize_z_roof_from_las(tmp_path: Path):
    hdr = laspy.LasHeader(point_format=3, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001])
    hdr.offsets = np.array([100.0, 200.0, 0.0])
    las = laspy.LasData(hdr)
    las.x = np.array([100.3, 100.35, 101.1])
    las.y = np.array([200.5, 200.55, 200.9])
    las.z = np.array([2080.0, 2085.5, 2079.2])
    p_las = tmp_path / "tiny.las"
    las.write(str(p_las))

    z_map = rasterize_z_roof_from_las(p_las, H=10, W=10, x0=100.0, y0=200.0, res_m=0.20)
    assert np.isclose(z_map[2, 1], 2085.5, atol=1e-2)
    assert np.isclose(z_map[4, 5], 2079.2, atol=1e-2)
    assert np.isnan(z_map[0, 0])


def test_export_v73_deliverables_and_cli_parser(tmp_path: Path):
    poly = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)])
    val = [
        {
            "id": 0,
            "area_m2": 80.0,
            "n_verts": 4,
            "val_status": "PASS",
            "fail_reasons": "",
            "risk_score": 0.0,
            "edge_lidar_res_m": 0.12,
            "hag_bimodal_gap_m": 0.0,
            "topo_overlap_m2": 0.0,
            "non_ortho_deg": 0.0,
        }
    ]
    paths = export_v73_deliverables(
        [poly], val, out_dir=tmp_path, prefix="unit", crs="EPSG:4548", export_geojson=True, export_dxf=True
    )
    assert paths["gpkg"].exists()
    assert paths["validate_csv"].exists()
    assert paths["geojson"].exists()
    assert paths["dxf"].exists()
    gdf = gpd.read_file(paths["gpkg"])
    assert len(gdf) == 1 and gdf.iloc[0]["val_status"] == "PASS"

    args = build_arg_parser().parse_args(["--scene", "both", "--export-dxf", "--no-dom"])
    assert args.scene == "both"
    assert args.export_dxf is True
    assert args.no_dom is True
    assert args.phase2_mode == "topo"


def test_refine_topology_pure_geometry_eliminates_overlap():
    from pipeline.cad_refine_loop import refine_topology_pure_geometry

    p1 = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 8.0), (0.0, 8.0)])
    p2 = Polygon([(9.0, 0.0), (18.0, 0.0), (18.0, 8.0), (9.0, 8.0)])  # 8 m^2 overlap
    cleaned, st = refine_topology_pure_geometry([p1, p2])
    assert len(cleaned) == 2
    assert st["mode"] == "topo"
    assert st["n_overlap_fixed"] >= 1
    assert st["remaining_overlaps"] == 0
    assert cleaned[0].intersection(cleaned[1]).area < 1e-6


def test_dual_field_nodino_model_roundtrip(tmp_path: Path):
    import torch
    from pipeline.dual_field_fpn import DualFieldFPNNet, load_dual_field_model, save_dual_field_model

    m = DualFieldFPNNet(dino_dim=0)
    assert m.dino_proj is None
    f_bev = torch.randn(1, 64, 32, 32)
    rgb_hi = torch.rand(1, 3, 64, 64)
    out_rgb = m.forward_multimodal(f_bev, rgb_hi=rgb_hi, dino_lr=None, drop_dom=False)
    out_3d = m.forward_multimodal(f_bev, rgb_hi=None, dino_lr=None, drop_dom=True)
    assert out_rgb["body_logit"].shape == (1, 1, 32, 32)
    assert out_3d["dist_logit"].shape == (1, 1, 32, 32)

    p = tmp_path / "nodino.pt"
    save_dual_field_model(p, m, meta={"tag": "unit-nodino"})
    m2, meta = load_dual_field_model(p, device="cpu")
    assert m2.dino_dim == 0 and m2.dino_proj is None
    assert meta["tag"] == "unit-nodino"


