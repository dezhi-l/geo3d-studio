#!/usr/bin/env python3
"""Full-Dataset Error & Feature Separability Analysis across ALL of 0825-1 & City.

Quantifies:
  1. Per-size-bucket FN (5-12m2, 12-50m2, >=50m2) for both SPT and CAD across the ENTIRE scenes.
  2. Far-FP (>1.0m from GT) counts, areas, and physical/RGB profiles.
  3. Direct feature separability (HAG, ExG, planarity, scattering) between:
       - Missed roof voxels called Veg (`FN_veg`) vs True Vegetation (`TN_veg`)
       - Far-FP voxels called Bldg (`FP_far`) vs True Buildings (`TP_bldg`)
     to empirically test whether HAG refinement, RGB/ExG, or 2D-3D fusion solves the bottleneck.
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import geopandas as gpd
import laspy
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import CITY_GRID, M_GRID, OUT_ROOT, WORKSPACE_ROOT


def analyze_full_scene(
    name: str,
    las_path: Path,
    cad_path: Path,
    rgb_path: Path,
    gt_path: Path,
    grid_cfg: dict,
    split_x: float,
):
    x0, y0, G, H, W = grid_cfg["X0"], grid_cfg["Y0"], grid_cfg["G"], grid_cfg["H"], grid_cfg["W"]
    rgb_mm = np.load(rgb_path, mmap_mode="r")
    gt_mm = np.load(gt_path, mmap_mode="r")
    gt = (gt_mm > 0).astype(np.uint8)

    las = laspy.read(str(las_path))
    lx = np.asarray(las.x, dtype=np.float64)
    ly = np.asarray(las.y, dtype=np.float64)
    lz = np.asarray(las.z, dtype=np.float64)
    cls = np.asarray(las.classification, dtype=np.uint8)

    # Restrict analysis to valid LAS coverage bbox
    px = np.clip(((lx - x0) / G).astype(np.int32), 0, W - 1)
    py = np.clip(((ly - y0) / G).astype(np.int32), 0, H - 1)

    # Top-surface 3D class raster & Z raster (highest Z wins)
    order = np.argsort(lz)
    cls_grid = np.zeros((H, W), dtype=np.uint8)
    z_grid = np.full((H, W), np.nan, dtype=np.float32)
    cls_grid[py[order], px[order]] = cls[order]
    z_grid[py[order], px[order]] = lz[order].astype(np.float32)

    has_pts = cls_grid > 0
    b_spt = (cls_grid == 6).astype(np.uint8)
    b_spt = cv2.morphologyEx(cv2.morphologyEx(b_spt, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Rasterize CAD
    gdf = gpd.read_file(cad_path)
    b_cad = np.zeros((H, W), dtype=np.uint8)
    for p in gdf.geometry:
        if p is None or p.is_empty:
            continue
        ext = np.asarray(p.exterior.coords)
        pts = np.stack([np.round((ext[:, 0] - x0) / G), np.round((ext[:, 1] - y0) / G)], axis=1).astype(np.int32)
        cv2.fillPoly(b_cad, [pts], 1)

    # Ground KDTree (subsampled 1m) for fast HAG
    mg = cls == 2
    g_step = max(1, int(mg.sum() // 200_000))
    g_tree = cKDTree(np.stack([lx[mg][::g_step], ly[mg][::g_step]], axis=1))
    g_z = lz[mg][::g_step]

    # ── 1. Full-Scene Per-Building FN Audit by Size Bucket ──
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(gt, connectivity=8)
    buckets = {
        "small(5-12m2)": [0, 0, 0, 0],     # [tot, spt_full_miss, spt_partial(<0.8), cad_dropped]
        "med(12-50m2)": [0, 0, 0, 0],
        "large(>=50m2)": [0, 0, 0, 0],
    }
    fn_called_veg_pts, fn_called_gnd_pts = 0, 0
    tot_gt_bldgs = 0
    for cid in range(1, n_cc):
        a = st[cid, cv2.CC_STAT_AREA] * (G * G)
        if a < 5.0:
            continue
        xb, yb, wb, hb = st[cid, cv2.CC_STAT_LEFT], st[cid, cv2.CC_STAT_TOP], st[cid, cv2.CC_STAT_WIDTH], st[cid, cv2.CC_STAT_HEIGHT]
        m = cc[yb:yb+hb, xb:xb+wb] == cid
        # Skip GT polygons outside LAS point coverage
        if float((m & has_pts[yb:yb+hb, xb:xb+wb]).sum()) / max(m.sum(), 1) < 0.30:
            continue
        tot_gt_bldgs += 1
        r_spt = float((m & (b_spt[yb:yb+hb, xb:xb+wb] > 0)).sum()) / max(m.sum(), 1)
        r_cad = float((m & (b_cad[yb:yb+hb, xb:xb+wb] > 0)).sum()) / max(m.sum(), 1)
        bk = "small(5-12m2)" if a < 12.0 else ("med(12-50m2)" if a < 50.0 else "large(>=50m2)")
        buckets[bk][0] += 1
        if r_spt < 0.20:
            buckets[bk][1] += 1
        elif r_spt < 0.80:
            buckets[bk][2] += 1
        if r_spt >= 0.40 and r_cad < 0.20:
            buckets[bk][3] += 1
        if r_spt < 0.80:
            sc = cls_grid[yb:yb+hb, xb:xb+wb][m]
            fn_called_veg_pts += int((sc == 5).sum())
            fn_called_gnd_pts += int((sc == 2).sum())

    # ── 2. Full-Scene FP Audit (Eave <=1m vs Far >1m) ──
    gt_dil1m = cv2.dilate(gt, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))
    tp_2d = int(((b_spt > 0) & (gt > 0)).sum())
    fp_2d = int(((b_spt > 0) & (gt == 0)).sum())
    fn_2d = int(((b_spt == 0) & (gt > 0) & has_pts).sum())
    fp_eave = int(((b_spt > 0) & (gt == 0) & (gt_dil1m > 0)).sum())
    fp_far = int(((b_spt > 0) & (gt_dil1m == 0)).sum())

    # ── 3. Feature Separability (ExG & HAG) on 200k sampled LAS points ──
    step = max(1, len(lx) // 300_000)
    sx, sy, sz, sc = lx[::step], ly[::step], lz[::step], cls[::step]
    spx = np.clip(((sx - x0) / G).astype(np.int32), 0, W - 1)
    spy = np.clip(((sy - y0) / G).astype(np.int32), 0, H - 1)
    in_gt = gt[spy, spx] > 0
    in_dil = gt_dil1m[spy, spx] > 0

    srgb = rgb_mm[spy, spx].astype(np.float32) / 255.0
    exg = 2.0 * srgb[:, 1] - srgb[:, 0] - srgb[:, 2]
    _, gi = g_tree.query(np.stack([sx, sy], axis=1), k=4, workers=-1)
    shag = np.maximum(0.0, sz - np.median(g_z[gi], axis=1))

    m_tp = (sc == 6) & in_gt
    m_fn_veg = (sc == 5) & in_gt & (shag >= 1.2)
    m_tn_veg = (sc == 5) & (~in_dil) & (shag >= 1.2)
    m_fp_far = (sc == 6) & (~in_dil)

    print(f"\n==================== {name} FULL DATASET AUDIT ====================")
    print(f"2D SPT vs GT (all LAS-covered area): IoU={tp_2d/max(tp_2d+fp_2d+fn_2d,1):.4f}  P={tp_2d/max(tp_2d+fp_2d,1):.4f}  R={tp_2d/max(tp_2d+fn_2d,1):.4f}")
    print(f"  2D FP split: eave<=1m = {100*fp_eave/max(fp_2d,1):.1f}% | far>1m = {100*fp_far/max(fp_2d,1):.1f}% ({fp_far*G*G:,.0f} m2)")
    print(f"Per-Building FN Breakdown (total={tot_gt_bldgs} GT buildings >=5m2):")
    for bk, (tot, fmiss, part, cdrop) in buckets.items():
        print(f"  {bk:15s}: total={tot:4d} | SPT full-miss(<0.2)={fmiss:3d} ({100*fmiss/max(tot,1):4.1f}%) | partial(0.2-0.8)={part:3d} ({100*part/max(tot,1):4.1f}%) | CAD-dropped={cdrop:2d}")
    tot_fn_c = max(fn_called_veg_pts + fn_called_gnd_pts, 1)
    print(f"  Missed roof pixels class split: Called Veg(5)={100*fn_called_veg_pts/tot_fn_c:.1f}% | Called Gnd(2)={100*fn_called_gnd_pts/tot_fn_c:.1f}%")

    print("Feature Separability (ExG = 2G-R-B & HAG) on sampled 3D points:")
    for lbl, m in [
        ("TP Building (true roof)      ", m_tp),
        ("FN Roof called Veg (HAG>=1.2)", m_fn_veg),
        ("TN True Vegetation (HAG>=1.2)", m_tn_veg),
        ("FP Far (>1m outside GT)      ", m_fp_far),
    ]:
        if m.sum() < 20:
            continue
        eq = np.percentile(exg[m], [25, 50, 75])
        hq = np.percentile(shag[m], [25, 50, 75])
        pct_non_green = float((exg[m] <= 0.08).mean() * 100.0)
        print(f"  {lbl} (N={m.sum():6,d}): ExG[25/50/75]=[{eq[0]:+.2f}/{eq[1]:+.2f}/{eq[2]:+.2f}] (non-green<=0.08: {pct_non_green:4.1f}%) | HAG[25/50/75]=[{hq[0]:.1f}/{hq[1]:.1f}/{hq[2]:.1f}]m")


def main():
    analyze_full_scene(
        "0825-1_Mountain",
        OUT_ROOT / "0825_joint_v2/0825_joint_v2_0p25m.las",
        OUT_ROOT / "0825_joint_v2/0825_joint_v2_cad.gpkg",
        WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy",
        WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy",
        M_GRID,
        611550.0,
    )
    analyze_full_scene(
        "City_Urban",
        OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las",
        OUT_ROOT / "city_joint_v2/city_joint_v2_cad.gpkg",
        WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",
        WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy",
        CITY_GRID,
        549050.0,
    )


if __name__ == "__main__":
    main()
