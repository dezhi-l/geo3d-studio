#!/usr/bin/env python3
"""Train Stage-2.5 VoxelRefinerMLP on 0825-1 Train tiles (X < 611550) & A/B evaluate on Blind Val North."""
from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

import cv2
import laspy
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import M_GRID, NODE_S2_BASE_COLS, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.refine import tin_dtm_vertices, voxel_hag
from pipeline.spt_model import adaptive_graphcut_building, load_modelA, slice_p1
from pipeline.tin_hag import build_tile_graph, delaunay_tin_hag, filter_connected_ground
from pipeline.voxel_refine import (
    build_voxel_features,
    predict_voxel_dales8,
    save_voxel_refiner,
    train_voxel_refiner,
)

SPLIT_X = 611550.0
RX0_VN, RY0_VN, PH_VN = 611620.0, 2569185.0, 1500
OUT_CKPT = WEIGHTS_DIR / "voxel_refiner_0825.pt"


def infer_sp_probs_and_vox_hag(g: dict, m1, mu1, sd1, m2, mu2, sd2, dev):
    """Run frozen Model A -> return (sp_probs_s2, pred_gc_sp, vox_hag)."""
    x1, ea = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
    hag_sp = delaunay_tin_hag(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
    x2 = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_sp))[:, None]], dim=1)
    with torch.inference_mode():
        p2 = m2(((x2 - mu2) / sd2).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    pred_gc = adaptive_graphcut_building(p2, g["edge_index"].numpy(), ea.numpy(), hag_sp)

    # Also compute per-voxel TIN HAG
    verts = tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
    vhag = voxel_hag(g["vox_pos"], verts)
    return p2, pred_gc, vhag


def make_voxel_gt(vox_world: np.ndarray, vhag: np.ndarray, gf8: np.ndarray, gt_body_mm, gt_bnd_mm) -> np.ndarray:
    """Construct clean per-voxel 3-class GT (0=gnd, 1=veg, 2=bldg, -1=ignore) targeting wall-foot & overhanging trees."""
    x0, y0, G, H, W = M_GRID["X0"], M_GRID["Y0"], M_GRID["G"], M_GRID["H"], M_GRID["W"]
    px = np.clip(((vox_world[:, 0] - x0) / G).astype(np.int32), 0, W - 1)
    py = np.clip(((vox_world[:, 1] - y0) / G).astype(np.int32), 0, H - 1)
    gb = gt_body_mm[py, px] > 0
    ge = gt_bnd_mm[py, px] > 0

    plan, scat, vert, nz = gf8[:, 1], gf8[:, 2], gf8[:, 3], gf8[:, 6]
    y3 = np.full(len(vox_world), -1, dtype=np.int64)

    # 0 = Ground (outside building footprint, low HAG, flat normal)
    m_gnd = (~gb) & (~ge) & (vhag <= 0.6) & (nz >= 0.60)
    y3[m_gnd] = 0

    # 1 = Vegetation (outside building & not ground, PLUS true 3D volumetric foliage above roofs)
    m_veg_out = (~gb) & (~ge) & (~m_gnd)
    m_veg_overhang = gb & (vhag >= 2.0) & (scat >= 0.45) & (plan <= 0.20)
    y3[m_veg_out | m_veg_overhang] = 1

    # 2 = Building: roof + vertical walls INCLUDING wall-foot down to 0.15m!
    m_roof = gb & (vhag >= 1.2) & (nz >= 0.45) & (plan >= 0.30)
    m_wall = (gb | ge) & (vhag >= 0.15) & (vert >= 0.65) & (plan >= 0.40) & (scat <= 0.22) & (~m_roof)
    y3[m_roof | m_wall] = 2
    return y3


def score_2d(vox_world: np.ndarray, is_b: np.ndarray, gt: np.ndarray):
    m = np.zeros((PH_VN, PH_VN), np.uint8)
    px = ((vox_world[:, 0] - RX0_VN) / 0.1).astype(int)
    py = ((vox_world[:, 1] - RY0_VN) / 0.1).astype(int)
    ok = (px >= 0) & (px < PH_VN) & (py >= 0) & (py < PH_VN) & is_b
    m[py[ok], px[ok]] = 1
    k5, k3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k3)
    tp = int((m & gt).sum())
    fp = int((m & (1 - gt)).sum())
    fn = int(((1 - m) & gt).sum())
    return tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def main():
    t0 = time.time()
    m1, mu1, sd1, m2, mu2, sd2, dev = load_modelA()
    gt_body_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_bnd_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")

    # 1. Collect 0825-1 Train tiles (strictly X < 611550.0)
    las_files = sorted(glob.glob("/Users/daryl/Downloads/0825-1/LAS_0.10m/*.las"))
    las_meta = []
    for f in las_files:
        with laspy.open(f) as fh:
            h = fh.header
            las_meta.append((f, float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])))

    def load_roi(x0_r, x1_r, y0_r, y1_r):
        chunks = []
        for f, mn_x, mx_x, mn_y, mx_y in las_meta:
            if mx_x < x0_r or mn_x > x1_r or mx_y < y0_r or mn_y > y1_r:
                continue
            las = laspy.read(f)
            lx, ly, lz = np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)
            m = (lx >= x0_r) & (lx < x1_r) & (ly >= y0_r) & (ly < y1_r)
            if m.any():
                chunks.append(np.stack([lx[m], ly[m], lz[m]], axis=1))
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float64)

    xs_tr = [610950.0, 611100.0, 611250.0, 611400.0]
    ys_tr = [2568800.0, 2568950.0, 2569100.0]
    feats_list, p3_list, y3_list = [], [], []
    n_tiles = 0
    print("[VoxelRefiner] Extracting voxel features from 0825-1 Train tiles (X < 611550)...", flush=True)
    for tx in xs_tr:
        for ty in ys_tr:
            pts = load_roi(tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            g = build_tile_graph(pts, None, tx, ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
            if g is None:
                continue
            p2, _, vhag = infer_sp_probs_and_vox_hag(g, m1, mu1, sd1, m2, mu2, sd2, dev)
            world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]])
            y3 = make_voxel_gt(world, vhag, g["vox_gf8"], gt_body_mm, gt_bnd_mm)
            feats, sp_p3 = build_voxel_features(vhag, g["vox_gf8"], p2, g["vox_sp"])
            feats_list.append(feats)
            p3_list.append(sp_p3)
            y3_list.append(y3)
            n_tiles += 1

    tot_v = sum(len(y) for y in y3_list)
    print(f"[VoxelRefiner] Collected {n_tiles} train tiles ({tot_v:,} voxels) in {time.time()-t0:.1f}s. Training...", flush=True)
    t1 = time.time()
    vmodel, vmu, vsd = train_voxel_refiner(feats_list, p3_list, y3_list, epochs=12, batch_size=16384, device=dev)
    save_voxel_refiner(OUT_CKPT, vmodel, vmu, vsd)
    print(f"[VoxelRefiner] Trained & saved -> {OUT_CKPT} in {time.time()-t1:.1f}s!", flush=True)

    # 2. Strict Blind Val North A/B Evaluation
    xyz_vn = np.load(WORKSPACE_ROOT / "roofer_0825_demo/val_north_raw_pts.npz")["xyz"].astype(np.float64)
    c0, r0 = int((RX0_VN - M_GRID["X0"]) / 0.1), int((RY0_VN - M_GRID["Y0"]) / 0.1)
    gt_vn = (gt_body_mm[r0:r0 + PH_VN, c0:c0 + PH_VN] > 0).astype(np.uint8)

    g_vn = build_tile_graph(xyz_vn, None, RX0_VN, RY0_VN, cfg=PROFILE_1TO500, keep_voxel_map=True)
    world_vn = g_vn["vox_pos"].astype(np.float64) + np.array([g_vn["rx0"], g_vn["ry0"], g_vn["z0"]])
    p2_vn, pred_gc_sp, vhag_vn = infer_sp_probs_and_vox_hag(g_vn, m1, mu1, sd1, m2, mu2, sd2, dev)

    pred_base = pred_gc_sp[g_vn["vox_sp"]]
    pred_ref = predict_voxel_dales8(vmodel, vmu, vsd, vhag_vn, g_vn["vox_gf8"], p2_vn, g_vn["vox_sp"], device=dev)

    iou_a, p_a, r_a = score_2d(world_vn, pred_base == 7, gt_vn)
    iou_b, p_b, r_b = score_2d(world_vn, pred_ref == 7, gt_vn)
    print("\n=== 0825-1 Blind Val North A/B ===")
    print(f"  A Baseline (SPT+GC)        : IoU={iou_a:.4f}  P={p_a:.4f}  R={r_a:.4f} | bldg_vox={(pred_base==7).sum():,}")
    print(f"  B + VoxelRefinerMLP (10-d) : IoU={iou_b:.4f}  P={p_b:.4f}  R={r_b:.4f} | bldg_vox={(pred_ref==7).sum():,}")
    changed = pred_base != pred_ref
    g2b = int(((pred_base == 0) & (pred_ref == 7)).sum())
    b2v = int(((pred_base == 7) & (pred_ref == 1)).sum())
    b2g = int(((pred_base == 7) & (pred_ref == 0)).sum())
    v2b = int(((pred_base == 1) & (pred_ref == 7)).sum())
    print(f"  Changed voxels: {changed.sum():,} ({100*changed.mean():.2f}%) | gnd->bldg={g2b:,}, veg->bldg={v2b:,}, bldg->veg={b2v:,}, bldg->gnd={b2g:,}")


if __name__ == "__main__":
    main()
