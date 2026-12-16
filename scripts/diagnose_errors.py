#!/usr/bin/env python3
"""Step-1 Diagnostic: Quantitative + Visual FP/FN Error Attribution on 0825-1 Blind Val North."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import M_GRID, NODE_S2_BASE_COLS, OUT_ROOT, PROFILE_1TO500, WORKSPACE_ROOT
from pipeline.refine import tin_dtm_vertices, voxel_hag
from pipeline.spt_model import adaptive_graphcut_building, load_modelA, slice_p1
from pipeline.tin_hag import build_tile_graph, delaunay_tin_hag, filter_connected_ground

RX0, RY0, PH = 611620.0, 2569185.0, 1500


def classify_error_buckets(
    pred_dales8: np.ndarray,
    in_gt: np.ndarray,
    near_gt_1m: np.ndarray,
    vhag: np.ndarray,
    gf8: np.ndarray,
) -> dict[str, int]:
    """Break down voxel-level FP and FN into actionable geometric failure buckets."""
    plan, scat, vert, nz = gf8[:, 1], gf8[:, 2], gf8[:, 3], gf8[:, 6]
    is_pred_b = pred_dales8 == 7

    fp = is_pred_b & (~in_gt)
    fn = (~is_pred_b) & in_gt

    return dict(
        tp=int((is_pred_b & in_gt).sum()),
        fp_total=int(fp.sum()),
        fp_eave_1m=int((fp & near_gt_1m).sum()),
        fp_far_overhang_tree=int((fp & (~near_gt_1m) & (scat >= 0.30) & (plan <= 0.25)).sum()),
        fp_far_low_terrain=int((fp & (~near_gt_1m) & (vhag < 1.5)).sum()),
        fp_far_other_high=int((fp & (~near_gt_1m) & (vhag >= 1.5) & ~((scat >= 0.30) & (plan <= 0.25))).sum()),
        fn_total=int(fn.sum()),
        fn_as_veg_tree_occl=int((fn & (pred_dales8 == 1) & (scat >= 0.30) & (plan <= 0.25)).sum()),
        fn_as_veg_planar=int((fn & (pred_dales8 == 1) & ~((scat >= 0.30) & (plan <= 0.25))).sum()),
        fn_as_gnd_wallfoot=int((fn & (pred_dales8 == 0) & (vhag < 1.5) & (vert >= 0.55)).sum()),
        fn_as_gnd_low_flat=int((fn & (pred_dales8 == 0) & (vhag < 2.0) & (nz >= 0.50) & (vert < 0.55)).sum()),
        fn_as_gnd_high=int((fn & (pred_dales8 == 0) & (vhag >= 2.0)).sum()),
    )


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    xyz = np.load(WORKSPACE_ROOT / "roofer_0825_demo/val_north_raw_pts.npz")["xyz"].astype(np.float64)
    c0, r0 = int((RX0 - M_GRID["X0"]) / 0.1), int((RY0 - M_GRID["Y0"]) / 0.1)
    gt = (np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")[r0:r0 + PH, c0:c0 + PH] > 0).astype(np.uint8)
    rgb = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")[r0:r0 + PH, c0:c0 + PH].copy()

    # 1.0m dilated GT (10px at 0.1m) to separate eave/boundary tolerance from true far FPs
    k21 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    gt_dil1m = cv2.dilate(gt, k21)

    m1, mu1, sd1, m2, mu2, sd2, dev = load_modelA()
    g = build_tile_graph(xyz, None, RX0, RY0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]])

    x1, ea = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
    hag_sp = delaunay_tin_hag(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
    x2 = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_sp))[:, None]], dim=1)
    with torch.inference_mode():
        p2 = m2(((x2 - mu2) / sd2).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    pred_sp = adaptive_graphcut_building(p2, g["edge_index"].numpy(), ea.numpy(), hag_sp)
    pred_vox = pred_sp[g["vox_sp"]]

    verts = tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
    vhag = voxel_hag(g["vox_pos"], verts)

    px = np.clip(((world[:, 0] - RX0) / 0.1).astype(np.int32), 0, PH - 1)
    py = np.clip(((world[:, 1] - RY0) / 0.1).astype(np.int32), 0, PH - 1)
    in_gt = gt[py, px] > 0
    near_gt_1m = gt_dil1m[py, px] > 0

    b = classify_error_buckets(pred_vox, in_gt, near_gt_1m, vhag, g["vox_gf8"])

    # 2D raster IoU
    m_pred = np.zeros((PH, PH), np.uint8)
    m_pred[py[pred_vox == 7], px[pred_vox == 7]] = 1
    k5, k3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
    m_pred = cv2.morphologyEx(cv2.morphologyEx(m_pred, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k3)
    tp2 = int((m_pred & gt).sum()); fp2 = int((m_pred & (1 - gt)).sum()); fn2 = int(((1 - m_pred) & gt).sum())
    iou2 = tp2 / max(tp2 + fp2 + fn2, 1)
    p2_sc = tp2 / max(tp2 + fp2, 1)
    r2_sc = tp2 / max(tp2 + fn2, 1)

    # 2D FP split: within 1m of GT vs far isolated FP
    fp2_eave = int((m_pred & (1 - gt) & gt_dil1m).sum())
    fp2_far = int((m_pred & (1 - gt_dil1m)).sum())

    print("=== 0825-1 Blind Val North Error Attribution ===")
    print(f"2D Raster: IoU={iou2:.4f}  P={p2_sc:.4f}  R={r2_sc:.4f} | FP_2D={fp2:,} (eave<=1m: {fp2_eave:,} [{100*fp2_eave/max(fp2,1):.1f}%], far>1m: {fp2_far:,} [{100*fp2_far/max(fp2,1):.1f}%]) | FN_2D={fn2:,}")
    print(f"\n3D Voxel TP={b['tp']:,}")
    fp_t = max(b["fp_total"], 1)
    print(f"3D Voxel FP={b['fp_total']:,}:")
    print(f"  - Eave/boundary (<=1m from GT) : {b['fp_eave_1m']:6,d} ({100*b['fp_eave_1m']/fp_t:4.1f}%)")
    print(f"  - Far (>1m) overhanging tree   : {b['fp_far_overhang_tree']:6,d} ({100*b['fp_far_overhang_tree']/fp_t:4.1f}%)")
    print(f"  - Far (>1m) low terrain (<1.5m): {b['fp_far_low_terrain']:6,d} ({100*b['fp_far_low_terrain']/fp_t:4.1f}%)")
    print(f"  - Far (>1m) high planar/other  : {b['fp_far_other_high']:6,d} ({100*b['fp_far_other_high']/fp_t:4.1f}%)")
    fn_t = max(b["fn_total"], 1)
    print(f"3D Voxel FN={b['fn_total']:,}:")
    print(f"  - Called Veg (true tree occl.) : {b['fn_as_veg_tree_occl']:6,d} ({100*b['fn_as_veg_tree_occl']/fn_t:4.1f}%)")
    print(f"  - Called Veg (planar roof/wall): {b['fn_as_veg_planar']:6,d} ({100*b['fn_as_veg_planar']/fn_t:4.1f}%)")
    print(f"  - Called Gnd (wall-foot <1.5m) : {b['fn_as_gnd_wallfoot']:6,d} ({100*b['fn_as_gnd_wallfoot']/fn_t:4.1f}%)")
    print(f"  - Called Gnd (low flat <2.0m)  : {b['fn_as_gnd_low_flat']:6,d} ({100*b['fn_as_gnd_low_flat']/fn_t:4.1f}%)")
    print(f"  - Called Gnd (high >=2.0m!)    : {b['fn_as_gnd_high']:6,d} ({100*b['fn_as_gnd_high']/fn_t:4.1f}%)")

    # Render 2-panel visual audit PNG
    vis = rgb.copy()
    ov = vis.copy()
    ov[(m_pred > 0) & (gt > 0)] = (40, 210, 80)          # Green = TP
    ov[(m_pred > 0) & (gt == 0) & (gt_dil1m > 0)] = (255, 165, 0)  # Orange = <=1m eave/boundary FP
    ov[(m_pred > 0) & (gt_dil1m == 0)] = (255, 35, 35)   # Bright Red = Far >1m FP
    ov[(m_pred == 0) & (gt > 0)] = (40, 120, 255)        # Blue = FN (missed)
    vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
    cnts_gt, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(vis, cnts_gt, -1, (255, 255, 0), 2)

    S = 750
    vis_s = cv2.resize(vis, (S, S), interpolation=cv2.INTER_AREA)

    # Panel 2: Voxel-level 3D error map (top-down highest z)
    order = np.argsort(world[:, 2])
    px_h = np.clip((px[order] * (S / PH)).astype(np.int32), 0, S - 1)
    py_h = np.clip((py[order] * (S / PH)).astype(np.int32), 0, S - 1)
    pr_o, ig_o, ng_o = pred_vox[order], in_gt[order], near_gt_1m[order]
    err_img = np.full((S, S, 3), 24, dtype=np.uint8)
    err_img[py_h[pr_o == 0], px_h[pr_o == 0]] = (65, 85, 115)     # ground
    err_img[py_h[pr_o == 1], px_h[pr_o == 1]] = (40, 95, 50)      # veg
    err_img[py_h[(pr_o == 7) & ig_o], px_h[(pr_o == 7) & ig_o]] = (50, 225, 95)   # TP
    err_img[py_h[(pr_o == 7) & (~ig_o) & ng_o], px_h[(pr_o == 7) & (~ig_o) & ng_o]] = (255, 165, 0)  # eave FP
    err_img[py_h[(pr_o == 7) & (~ng_o)], px_h[(pr_o == 7) & (~ng_o)]] = (255, 40, 40)  # far FP
    err_img[py_h[(pr_o != 7) & ig_o], px_h[(pr_o != 7) & ig_o]] = (60, 140, 255)  # FN

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor="#14161c")
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(vis_s)
    axes[0].set_title(
        f"0825-1 Val North 2D Error Audit (IoU={iou2:.4f}, P={p2_sc:.4f}, R={r2_sc:.4f})\n"
        f"Green=TP | Orange=<=1m Eave FP ({100*fp2_eave/max(fp2,1):.0f}%) | Red=Far>1m FP ({100*fp2_far/max(fp2,1):.0f}%) | Blue=FN",
        color="white",
        fontsize=10.5,
    )
    axes[1].imshow(err_img)
    axes[1].set_title(
        f"3D Voxel Error Map (Top-Down) | FP={b['fp_total']:,} | FN={b['fn_total']:,}\n"
        f"FN breakdown: Veg-Planar={100*b['fn_as_veg_planar']/fn_t:.0f}%, TreeOccl={100*b['fn_as_veg_tree_occl']/fn_t:.0f}%, "
        f"WallFoot={100*b['fn_as_gnd_wallfoot']/fn_t:.0f}%, LowFlat={100*b['fn_as_gnd_low_flat']/fn_t:.0f}%",
        color="white",
        fontsize=10.5,
    )
    plt.tight_layout(pad=0.6)
    out_png = OUT_ROOT / "error_audit_val_north.png"
    plt.savefig(out_png, dpi=150, facecolor="#14161c")
    plt.close()
    print(f"\nSaved visual error audit -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
