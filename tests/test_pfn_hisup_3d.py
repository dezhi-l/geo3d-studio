"""Unit tests for 11D 3D PointPillars PFN + Native HiSup (`pipeline/pfn_hisup_3d.py`)."""
from __future__ import annotations

import numpy as np
import torch

from pipeline.pfn_hisup_3d import (
    IN_DIM,
    PFNHisupNativeNet,
    build_11d_pillars,
    cornernet_focal_loss,
    decode_hisup_native,
    get_tile_pillars,
    load_pfn_hisup_model,
    predict_pfn_hisup_sliding_window,
    save_pfn_hisup_model,
)


def test_build_11d_pillars_geometry_walls_and_roof():
    """11D pillars must compute full-cloud PCA before stratification, preserving wall |nz|≈0 & roof |nz|≈1."""
    xs, ys = np.meshgrid(np.arange(0, 16, 0.25), np.arange(0, 16, 0.25))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 4) & (gx <= 10) & (gy >= 4) & (gy <= 10)
    z = np.where(in_b, 8.0, 0.0) + 100.0
    cls = np.where(in_b, 6, 2).astype(np.uint8)
    xyz = np.stack([gx + 611000.0, gy + 2569000.0, z], axis=1)

    # Add a dense vertical wall along x=4.0, y in [4..10], z in [101..107]
    wy, wz = np.meshgrid(np.arange(4.0, 10.0, 0.25), np.arange(101.0, 107.5, 0.25))
    wall = np.stack([np.full(wy.size, 611004.0), wy.ravel() + 2569000.0, wz.ravel()], axis=1)
    xyz_all = np.vstack([xyz, wall])
    cls_all = np.concatenate([cls, np.full(len(wall), 6, dtype=np.uint8)])

    pb = build_11d_pillars(xyz_all, cls_all, res_m=0.20, p_max=6)
    assert pb["pil_feat"].shape[1:] == (6, IN_DIM)
    assert np.isfinite(pb["pil_feat"]).all()

    # Check flat roof center pillar (611007, 2569007): |nz| ~ 1.0, log1p(HAG)/4 ~ log1p(8)/4 = 0.549, p_bldg=1
    cx = int((611007.0 - pb["x0"]) / 0.20)
    cy = int((2569007.0 - pb["y0"]) / 0.20)
    pid = pb["grid_idx"][cy, cx]
    assert pid >= 0
    v = pb["pil_valid"][pid] > 0.5
    f = pb["pil_feat"][pid, v]
    assert float(f[:, 5].mean()) > 0.90  # |nz|
    assert abs(float(f[:, 2].mean()) - np.log1p(8.0) / 4.0) < 0.08
    assert float(f[:, 10].mean()) == 1.0  # p_bldg


def test_flip_augmentation_normal_sign_consistency():
    """Flipping X must negate x_loc & nx (only); flipping Y must negate y_loc & ny (only); drop_bldg zeroes ch10."""
    pil_feat = np.zeros((2, 6, IN_DIM), dtype=np.float32)
    pil_feat[0, 0] = [0.25, -0.30, 0.5, 0.70, -0.40, 0.60, 0.8, 0.1, 0.0, 0.0, 1.0]
    pil_valid = np.zeros((2, 6), dtype=np.float32)
    pil_valid[0, 0] = 1.0
    grid_idx = np.full((16, 16), -1, dtype=np.int32)
    grid_idx[3, 5] = 0

    pf_fx, _, occ_fx = get_tile_pillars(pil_feat, pil_valid, grid_idx, 0, 0, 16, 16, flip_x=True)
    assert occ_fx[0, 0] == 3 and occ_fx[0, 1] == 10  # 15 - 5
    assert np.isclose(pf_fx[0, 0, 0], -0.25) and np.isclose(pf_fx[0, 0, 3], -0.70)
    assert np.isclose(pf_fx[0, 0, 1], -0.30) and np.isclose(pf_fx[0, 0, 4], -0.40)

    pf_fy, _, occ_fy = get_tile_pillars(pil_feat, pil_valid, grid_idx, 0, 0, 16, 16, flip_y=True, drop_bldg=True)
    assert occ_fy[0, 0] == 12 and occ_fy[0, 1] == 5  # 15 - 3
    assert np.isclose(pf_fy[0, 0, 1], 0.30) and np.isclose(pf_fy[0, 0, 4], 0.40)
    assert pf_fy[0, 0, 10] == 0.0  # p_bldg dropped!


def test_pfn_hisup_net_capacity_focal_loss_and_roundtrip(tmp_path):
    """Expanded PFNHisupNativeNet must be ~6-8M params, numerically stable on Focal loss, and round-trip cleanly."""
    torch.manual_seed(0)
    model = PFNHisupNativeNet(in_dim=11, pfn_dim=64, fpn_dim=128)
    n_params = sum(p.numel() for p in model.parameters())
    assert 5_000_000 <= n_params <= 9_000_000, f"Expected ~6-8M params, got {n_params/1e6:.2f}M"

    pf = torch.randn(40, 6, 11)
    pv = torch.ones(40, 6)
    occ = torch.stack([torch.randint(0, 64, (40,)), torch.randint(0, 64, (40,))], dim=1)
    bev = model.pfn(pf, pv, occ, 64, 64)
    out = model.forward_bev(bev)
    assert out["body"].shape == (1, 1, 64, 64)
    assert out["junc"].shape == (1, 1, 64, 64)
    assert out["afm"].shape == (1, 2, 64, 64)

    tgt = torch.zeros((1, 1, 64, 64))
    tgt[0, 0, 10, 10] = 1.0
    fl = cornernet_focal_loss(out["junc"], tgt)
    assert torch.isfinite(fl) and float(fl.detach()) > 0.0

    ckpt = tmp_path / "pfn_hisup.pt"
    model.eval()
    save_pfn_hisup_model(ckpt, model, meta={"res_m": 0.20})
    m2, meta = load_pfn_hisup_model(ckpt, device=torch.device("cpu"))
    assert meta["res_m"] == 0.20
    with torch.no_grad():
        assert torch.allclose(model.forward_bev(bev)["body"], m2.forward_bev(bev)["body"], atol=1e-6)


def test_decode_hisup_native_preserves_small_shed_and_splits_party_wall():
    """Native decoder (NO 35° fallback, NO 3x3 erosion) must keep <15m^2 sheds alive and split touching houses."""
    H, W = 120, 160  # 0.20m/px
    body = np.zeros((H, W), dtype=np.float32)
    party = np.zeros((H, W), dtype=np.float32)
    junc = np.zeros((H, W), dtype=np.float32)
    afm = np.zeros((2, H, W), dtype=np.float32)

    # Small 3.0m x 2.6m shed (7.8 m^2, 15x13 px) — must survive without 3x3 erosion!
    body[10:23, 10:25] = 0.95
    # Two touching 8m x 8m houses separated by a vertical party wall
    body[50:90, 50:130] = 0.95
    party[50:90, 88:92] = 0.85

    polys, _ = decode_hisup_native(body, party, junc, afm, x0=611000.0, y0=2569000.0, res_m=0.20)
    assert len(polys) == 3, f"Expected 1 small shed + 2 split houses = 3 polys, got {len(polys)}"
    areas = sorted(p.area for p in polys)
    assert 5.0 <= areas[0] <= 12.0  # small shed preserved!


def test_predict_pfn_hisup_sliding_window_end_to_end():
    model = PFNHisupNativeNet(in_dim=11, pfn_dim=32, fpn_dim=32).eval()
    xs, ys = np.meshgrid(np.arange(0, 16, 0.5), np.arange(0, 16, 0.5))
    xyz = np.stack([xs.ravel() + 611000.0, ys.ravel() + 2569000.0, np.full(xs.size, 100.0)], axis=1)
    cls = np.full(len(xyz), 2, dtype=np.uint8)
    pb_b = build_11d_pillars(xyz, cls, res_m=0.20)
    pb, pp, pj, pa = predict_pfn_hisup_sliding_window(pb_b, model, tile_px=64, stride=32, device=torch.device("cpu"))
    assert pb.shape == (pb_b["H"], pb_b["W"]) and pa.shape == (2, pb_b["H"], pb_b["W"])
    assert np.isfinite(pb).all() and np.isfinite(pa).all()


def test_run_hisup_cad_pfn_default_mode_end_to_end(tmp_path):
    """run_hisup_cad.py default mode='pfn' must load 11D PFN checkpoint and export GPKG/GeoJSON/DXF."""
    from pipeline.spt_model import write_las12
    from run_hisup_cad import run_hisup_on_las

    xs, ys = np.meshgrid(np.arange(0, 16, 0.5), np.arange(0, 16, 0.5))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 4) & (gx <= 12) & (gy >= 4) & (gy <= 12)
    z = np.where(in_b, 8.0, 0.0) + 100.0
    cls = np.where(in_b, 6, 2).astype(np.uint8)
    xyz = np.stack([gx + 611000.0, gy + 2569000.0, z], axis=1)
    las_p = tmp_path / "synth_pfn.las"
    write_las12(las_p, xyz, None, cls)

    ckpt_p = tmp_path / "dummy_pfn.pt"
    m = PFNHisupNativeNet(in_dim=11, pfn_dim=32, fpn_dim=32).eval()
    save_pfn_hisup_model(ckpt_p, m)

    p_gpkg, _, _ = run_hisup_on_las(las_p, tmp_path / "out", prefix="synth_pfn", ckpt_path=ckpt_p, mode="pfn", tile_size=64, stride=32)
    assert p_gpkg.exists() and (tmp_path / "out/synth_pfn.dxf").exists()


def test_multiplicative_junc_afm_no_straight_wall_beads():
    """||∇AFM|| must NEVER fabricate standalone corner peaks along straight walls when junc_prob=0."""
    from pipeline.pfn_hisup_3d import decode_hisup_native

    H, W = 128, 128
    body = np.zeros((H, W), dtype=np.float32)
    body[24:104, 24:104] = 0.95
    party = np.zeros((H, W), dtype=np.float32)
    junc = np.zeros((H, W), dtype=np.float32)
    # Place exactly 4 true corner peaks
    for r, c in [(24, 24), (24, 103), (103, 24), (103, 103)]:
        junc[r, c] = 0.85

    # Strong AFM step edge along ALL straight walls (would have produced dozens of wall beads under np.maximum)
    afm = np.zeros((2, H, W), dtype=np.float32)
    afm[0, 24:104, 24:64] = -1.0
    afm[0, 24:104, 64:104] = 1.0
    afm[1, 24:64, 24:104] = -1.0
    afm[1, 64:104, 24:104] = 1.0

    polys, junc_w = decode_hisup_native(body, party, junc, afm, x0=0.0, y0=0.0, res_m=0.20)
    assert len(polys) == 1
    assert len(junc_w) == 4, f"Expected exactly 4 corner peaks (zero wall beads), got {len(junc_w)}"
    assert len(polys[0].exterior.coords) - 1 == 4


def test_regularize_building_polygon_lshape_and_circle_guard():
    """L-shaped building snaps to crisp 6-vertex orthogonal CAD geometry; circular building safely keeps high IoU."""
    from shapely.geometry import Point, Polygon
    from pipeline.pfn_hisup_3d import regularize_building_polygon

    # Slightly noisy rotated L-shape (angle ~20 deg) with extra wall micro-bend
    pts = np.array([
        [0.0, 0.0],
        [10.0, 0.2],   # slight tilt
        [20.0, -0.1],
        [20.2, 8.0],
        [9.8, 8.1],
        [10.1, 18.0],
        [-0.2, 17.9],
    ], dtype=np.float64)
    th = np.deg2rad(20.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    poly_l = Polygon(pts @ rot.T)

    reg_l = regularize_building_polygon(poly_l)
    iou_l = poly_l.intersection(reg_l).area / poly_l.union(reg_l).area
    assert iou_l >= 0.94, f"L-shape regularization IoU too low: {iou_l:.3f}"
    assert len(reg_l.exterior.coords) - 1 == 6, f"Expected crisp 6-vertex L-shape, got {len(reg_l.exterior.coords) - 1}"

    # Circular building: fidelity guard must preserve roundness (IoU >= 0.90)
    circ = Point(0.0, 0.0).buffer(10.0, quad_segs=16)
    reg_c = regularize_building_polygon(circ)
    iou_c = circ.intersection(reg_c).area / circ.union(reg_c).area
    assert iou_c >= 0.90


def test_interior_party_cut_protects_outer_eave_and_splits_true_seam():
    """Non-splitting outer-eave PartyWall blob is discarded by topology check; true splitting seam is preserved."""
    from pipeline.pfn_hisup_3d import extract_interior_party_cut

    H, W = 100, 140
    body = np.zeros((H, W), dtype=bool)
    # Building 1 (cols 10..55): has a spurious outer-eave blob that does NOT split it
    body[20:80, 10:55] = True
    # Building 2 (cols 70..130): two touching houses split cleanly at col 99..102
    body[20:80, 70:130] = True

    party = np.zeros((H, W), dtype=np.float32)
    party[30:55, 50:55] = 0.70  # non-splitting outer-eave blob on Building 1
    party[20:80, 99:102] = 0.65  # true splitting seam on Building 2

    cut = extract_interior_party_cut(body, party, party_thresh=0.35, min_core_px=50)
    assert not np.any(cut[20:80, 10:55]), "Non-splitting outer-eave blob on Building 1 MUST be discarded!"
    assert np.all(cut[20:80, 100]), "True splitting seam on Building 2 MUST be preserved!"


def test_mdl_regularize_kills_staircase_and_spikes_preserves_oblique():
    """MDL regularizer collapses <0.45m raster jitter & <45° spikes, preserves >=0.8m real balcony bays & rural trapezoids."""
    from shapely.geometry import Polygon
    from pipeline.pfn_hisup_3d import regularize_building_polygon

    # 1. Rectangle with a 0.35m raster jitter jog AND a sharp 20° spike on its east wall -> clean 4-vert rect
    pts_bent = np.array([
        [0.0, 0.0],
        [20.0, 0.0],
        [20.0, 4.0],
        [19.65, 4.0],  # 0.35m raster jitter (< 0.45m)
        [19.65, 7.0],
        [20.0, 7.0],
        [20.0, 11.0],
        [21.5, 11.4],  # sharp needle spike (肩刺!)
        [20.0, 11.8],
        [20.0, 15.0],
        [0.0, 15.0],
    ], dtype=np.float64)
    p_bent = Polygon(pts_bent)
    reg_bent = regularize_building_polygon(p_bent)
    assert len(reg_bent.exterior.coords) - 1 == 4, f"Expected 4-vert clean rect, got {len(reg_bent.exterior.coords)-1}"

    # 2. Multi-bay residential building with a REAL 1.2m deep facade recess -> MUST preserve 8-vert recessed bay!
    pts_bay = np.array([
        [0.0, 0.0], [20.0, 0.0],
        [20.0, 4.0], [18.8, 4.0], [18.8, 10.0], [20.0, 10.0],  # 1.2m deep real balcony recess!
        [20.0, 15.0], [0.0, 15.0],
    ], dtype=np.float64)
    p_bay = Polygon(pts_bay)
    reg_bay = regularize_building_polygon(p_bay)
    assert len(reg_bay.exterior.coords) - 1 == 8, f"Real 1.2m balcony bay must be preserved (expected 8v, got {len(reg_bay.exterior.coords)-1})"

    # 3. Truly oblique rural trapezoid (slanted 35° east roof eave) -> MDL must preserve 4-vert trapezoid!
    p_trap = Polygon([[0.0, 0.0], [16.0, 0.0], [10.0, 10.0], [0.0, 10.0]])
    reg_trap = regularize_building_polygon(p_trap)
    iou_trap = p_trap.intersection(reg_trap).area / p_trap.union(reg_trap).area
    assert iou_trap >= 0.96, f"Oblique rural trapezoid distorted! IoU={iou_trap:.3f}"
    assert len(reg_trap.exterior.coords) - 1 == 4


def test_6d_hag_band_pillars_preserve_roof_under_tall_canopy_and_sem3_roundtrip(tmp_path):
    """6D fixed-HAG-band pillars must keep a 5m roof in Band 3 even under a 15m overhanging tree in Band 5,
    and `PFNHisupNativeNet(in_dim=6, use_sem3=True)` must save/load/infer cleanly."""
    import torch
    from pipeline.pfn_hisup_3d import (
        IN_DIM_6D,
        PFNHisupNativeNet,
        build_6d_hag_pillars,
        load_pfn_hisup_model,
        predict_pfn_hisup_sliding_window,
        save_pfn_hisup_model,
    )

    # Synthetic sloped hillside (z_gnd = 100 + 0.3 * x) + 5m roof + 15m overhanging tree above same pillar!
    xs, ys = np.meshgrid(np.arange(0, 12, 0.25), np.arange(0, 12, 0.25))
    gx, gy = xs.ravel(), ys.ravel()
    z_gnd = 100.0 + 0.3 * gx
    pts_gnd = np.stack([gx, gy, z_gnd], axis=1)
    cls_gnd = np.full(len(gx), 2, dtype=np.uint8)

    # Roof patch at HAG=5.0m (Band 3: 4..7m)
    in_r = (gx >= 4.0) & (gx <= 8.0) & (gy >= 4.0) & (gy <= 8.0)
    pts_roof = np.stack([gx[in_r], gy[in_r], z_gnd[in_r] + 5.0], axis=1)
    cls_roof = np.full(len(pts_roof), 6, dtype=np.uint8)

    # Tall overhanging canopy at HAG=15.0m (Band 5: >=12m) directly above the roof!
    pts_tree = np.stack([gx[in_r], gy[in_r], z_gnd[in_r] + 15.0], axis=1)
    cls_tree = np.full(len(pts_tree), 5, dtype=np.uint8)

    xyz = np.vstack([pts_gnd, pts_roof, pts_tree])
    cls = np.concatenate([cls_gnd, cls_roof, cls_tree])

    pb = build_6d_hag_pillars(xyz, cls, res_m=0.20)
    assert pb["pil_feat"].shape[1:] == (6, IN_DIM_6D)
    # Center roof pillar must have Band 0 (gnd), Band 3 (5m roof, p_bldg=1), AND Band 5 (15m tree, p_veg=1)!
    cy = int(round((6.0 - pb["y0"]) / 0.20))
    cx = int(round((6.0 - pb["x0"]) / 0.20))
    pid = pb["grid_idx"][cy, cx]
    assert pid >= 0
    assert pb["pil_valid"][pid, 3] == 1.0 and pb["pil_feat"][pid, 3, 4] == 1.0, "5m roof must stay intact in Band 3!"
    assert pb["pil_valid"][pid, 5] == 1.0 and pb["pil_feat"][pid, 5, 5] == 1.0, "15m tree must stay isolated in Band 5!"

    # Test 6D + 3-class softmax model save/load/sliding-window inference
    m = PFNHisupNativeNet(in_dim=IN_DIM_6D, pfn_dim=32, fpn_dim=32, use_sem3=True).eval()
    ckpt = tmp_path / "pfn6d_sem3.pt"
    save_pfn_hisup_model(ckpt, m)
    m2, _ = load_pfn_hisup_model(ckpt, device=torch.device("cpu"))
    assert m2.in_dim == IN_DIM_6D and m2.use_sem3 is True
    b_p, p_p, j_p, a_p = predict_pfn_hisup_sliding_window(pb, m2, tile_px=64, stride=32, device=torch.device("cpu"))
    assert b_p.shape == (pb["H"], pb["W"]) and p_p.shape == (pb["H"], pb["W"]) and a_p.shape == (2, pb["H"], pb["W"])


def test_3d_roof_hag_step_splits_touching_houses_even_without_party_prob():
    """Two touching houses with a 2.5m 3D roof-height step must split cleanly via `roof_hag_map` even when party_prob=0."""
    from pipeline.pfn_hisup_3d import decode_hisup_native

    H, W = 120, 160
    body = np.zeros((H, W), dtype=np.float32)
    body[20:100, 20:140] = 0.95  # 16m x 24m combined footprint
    party = np.zeros((H, W), dtype=np.float32)  # zero neural party wall!
    junc = np.zeros((H, W), dtype=np.float32)
    afm = np.zeros((2, H, W), dtype=np.float32)

    roof_hag = np.zeros((H, W), dtype=np.float32)
    roof_hag[20:100, 20:80] = 4.0   # Left house: 4.0m tall
    roof_hag[20:100, 80:140] = 6.5  # Right house: 6.5m tall (2.5m step!)

    polys, _ = decode_hisup_native(body, party, junc, afm, x0=0.0, y0=0.0, res_m=0.20, roof_hag_map=roof_hag)
    assert len(polys) == 2, f"Expected 2 split buildings from 2.5m 3D HAG step, got {len(polys)}"
    # Both split houses should have crisp 90-degree corners
    for p in polys:
        assert len(p.exterior.coords) - 1 == 4

