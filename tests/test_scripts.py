"""Smoke tests: evaluation scripts must import and expose their metric helpers."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np


def test_eval_refine_script_score():
    p = Path(__file__).resolve().parent.parent / "scripts" / "eval_refine_val_north.py"
    spec = importlib.util.spec_from_file_location("evr", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    gt = np.zeros((mod.PH, mod.PH), np.uint8); gt[100:300, 100:300] = 1
    xs, ys = np.meshgrid(np.arange(100, 300), np.arange(100, 300))
    world = np.c_[mod.RX0 + xs.ravel() * 0.1 + 0.05, mod.RY0 + ys.ravel() * 0.1 + 0.05, np.zeros(xs.size)]
    iou, P, R = mod.score(world, np.ones(len(world), bool), gt)
    assert iou > 0.98 and P > 0.98 and R > 0.98


def test_voxel_refiner_train_script_gt_helper():
    p = Path(__file__).resolve().parent.parent / "scripts" / "train_and_eval_voxel_refiner.py"
    spec = importlib.util.spec_from_file_location("trv", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    H, W = mod.M_GRID["H"], mod.M_GRID["W"]
    gb = np.zeros((H, W), np.uint8); gb[10:20, 10:20] = 1
    ge = np.zeros((H, W), np.uint8)
    # 3 synthetic voxels: ground outside, wall-foot inside, overhanging tree inside
    world = np.array([
        [mod.M_GRID["X0"] + 0.25, mod.M_GRID["Y0"] + 0.25, 0.0],
        [mod.M_GRID["X0"] + 1.5, mod.M_GRID["Y0"] + 1.5, 0.4],
        [mod.M_GRID["X0"] + 1.5, mod.M_GRID["Y0"] + 1.5, 4.0],
    ])
    vhag = np.array([0.1, 0.3, 4.0], np.float32)
    gf8 = np.zeros((3, 8), np.float32)
    gf8[0, 6] = 0.95  # flat ground
    gf8[1, 1], gf8[1, 3], gf8[1, 2] = 0.6, 0.9, 0.05  # wall-foot
    gf8[2, 2], gf8[2, 1] = 0.6, 0.1  # overhanging tree crown
    y3 = mod.make_voxel_gt(world, vhag, gf8, gb, ge)
    assert y3.tolist() == [0, 2, 1]


def test_diagnose_errors_buckets():
    p = Path(__file__).resolve().parent.parent / "scripts" / "diagnose_errors.py"
    spec = importlib.util.spec_from_file_location("dge", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    # 5 synthetic voxels: TP, eave FP, far low FP, FN wallfoot, FN veg planar
    pred = np.array([7, 7, 7, 0, 1])
    in_gt = np.array([True, False, False, True, True])
    near = np.array([True, True, False, True, True])
    vhag = np.array([5.0, 5.0, 0.5, 0.4, 4.0], np.float32)
    gf8 = np.zeros((5, 8), np.float32)
    gf8[3, 3] = 0.85  # vertical wall-foot
    gf8[4, 1] = 0.70  # planar roof wrongly called veg
    b = mod.classify_error_buckets(pred, in_gt, near, vhag, gf8)
    assert b["tp"] == 1 and b["fp_eave_1m"] == 1 and b["fp_far_low_terrain"] == 1
    assert b["fn_as_gnd_wallfoot"] == 1 and b["fn_as_veg_planar"] == 1


def test_train_stage2_hag_repart_imports():
    p = Path(__file__).resolve().parent.parent / "scripts" / "train_stage2_hag_repart.py"
    spec = importlib.util.spec_from_file_location("ts2", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert callable(mod.build_refined_tile) and callable(mod.score_2d)


def test_run_export_las_halo_cli_arg():
    import subprocess
    res = subprocess.run(
        ["/Users/daryl/city_dino_3d/.venv-spt/bin/python", str(Path(__file__).resolve().parent.parent / "run_export_las.py"), "--help"],
        capture_output=True, text=True, check=True,
    )
    assert "--halo" in res.stdout


def test_collect_las_files_prefers_las_over_duplicate_laz(tmp_path):
    p = Path(__file__).resolve().parent.parent / "run_export_las.py"
    spec = importlib.util.spec_from_file_location("rel", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    (tmp_path / "a.las").write_bytes(b"")
    (tmp_path / "a.copc.laz").write_bytes(b"")
    files = mod.collect_las_files(tmp_path)
    assert [f.name for f in files] == ["a.las"]


def test_forensic_worst_buildings_load_wf_obj(tmp_path):
    p = Path(__file__).resolve().parent.parent / "scripts" / "forensic_worst_buildings.py"
    spec = importlib.util.spec_from_file_location("fwb", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    obj = tmp_path / "t.obj"
    obj.write_text("v 1 2 3\nv 4 5 6\nl 1 2\n")
    v, e = mod.load_wf_obj(obj)
    assert v.shape == (2, 3) and e.tolist() == [[0, 1]]


def test_full_dataset_error_analysis_imports():
    p = Path(__file__).resolve().parent.parent / "scripts" / "full_dataset_error_analysis.py"
    spec = importlib.util.spec_from_file_location("fdea", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert callable(mod.analyze_full_scene)


def test_train_joint_v3_imports():
    p = Path(__file__).resolve().parent.parent / "scripts" / "train_joint_v3_9plus5.py"
    spec = importlib.util.spec_from_file_location("tj3", p)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert callable(mod.build_v3_tile)
