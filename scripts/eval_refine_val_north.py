#!/usr/bin/env python3
"""Real-data A/B on 0825-1 Val North: baseline Pass-2 vs Pass-1.5 refined partition (zero-shot, same checkpoint).

Metric: 2D building IoU/P/R vs GT footprint (0.1m raster), plus building-voxel counts.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import M_GRID, NODE_S2_BASE_COLS, PROFILE_1TO500, WORKSPACE_ROOT
from pipeline.refine import refine_graph
from pipeline.spt_model import adaptive_graphcut_building, load_modelA, slice_p1
from pipeline.tin_hag import build_tile_graph, delaunay_tin_hag, filter_connected_ground

RX0, RY0, PH = 611620.0, 2569185.0, 1500


def score(vox_world, is_b, gt):
    m = np.zeros((PH, PH), np.uint8)
    px = ((vox_world[:, 0] - RX0) / 0.1).astype(int); py = ((vox_world[:, 1] - RY0) / 0.1).astype(int)
    ok = (px >= 0) & (px < PH) & (py >= 0) & (py < PH) & is_b
    m[py[ok], px[ok]] = 1
    k5, k3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k3)
    tp = int((m & gt).sum()); fp = int((m & (1 - gt)).sum()); fn = int(((1 - m) & gt).sum())
    return tp / (tp + fp + fn), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def main():
    xyz = np.load(WORKSPACE_ROOT / "roofer_0825_demo/val_north_raw_pts.npz")["xyz"].astype(np.float64)
    c0, r0 = int((RX0 - M_GRID["X0"]) / 0.1), int((RY0 - M_GRID["Y0"]) / 0.1)
    gt = (np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")[r0:r0 + PH, c0:c0 + PH] > 0).astype(np.uint8)

    m1, mu1, sd1, m2, mu2, sd2, dev = load_modelA()
    g = build_tile_graph(xyz, None, RX0, RY0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]])

    x1, ea = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))

    # A: baseline
    hag = delaunay_tin_hag(g["sp_pos"].numpy(), p1[:, 0], gnd)
    x2 = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag))[:, None]], 1)
    with torch.inference_mode():
        p2 = m2(((x2 - mu2) / sd2).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    pa = adaptive_graphcut_building(p2, g["edge_index"].numpy(), ea.numpy(), hag)[g["vox_sp"]]

    # B: refined partition
    r = refine_graph(g, p1, gnd)
    with torch.inference_mode():
        x = torch.from_numpy(r["x9"]); e = torch.from_numpy(r["ea4"]); ei = torch.from_numpy(r["edge_index"])
        pr = m2(((x - mu2) / sd2).to(dev), ei.to(dev), e.to(dev)).softmax(-1).cpu().numpy()
    pb = adaptive_graphcut_building(pr, r["edge_index"], r["ea4"], r["hag_sp"])[r["sp"]]

    print(f"superpoints: A={g['n_sp']}  B={r['n_sp']}")
    for name, p in (("A baseline", pa), ("B refined ", pb)):
        iou, P, R = score(world, p == 7, gt)
        print(f"{name}: IoU={iou:.4f} P={P:.4f} R={R:.4f} | bldg_vox={(p==7).sum():,} gnd={(p==0).sum():,}")


if __name__ == "__main__":
    main()
