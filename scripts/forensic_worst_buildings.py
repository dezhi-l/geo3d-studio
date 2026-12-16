#!/usr/bin/env python3
"""Per-Building Forensic Error Audit on 0825-1 & City Blind Validation Regions.

For each GT building instance in the blind validation split, measures:
  - 2D Footprint Recall & IoU of Joint v2 (Class 6) vs GT
  - Exact 3D point class breakdown inside GT: % Ground(2) / % Veg(5) / % Building(6) / % No-Points(occluded!)
  - Geometric & elevation profile (z_span, point density)
Ranks the worst-error GT buildings (misses / partial roofs) and worst far-FP detections,
and renders a high-res visual forensic sheet (RGB + GT + Joint v2 + BWFormer + 3D Class Map).
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import geopandas as gpd
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import CITY_GRID, M_GRID, OUT_ROOT, WORKSPACE_ROOT


def load_wf_obj(path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not path.exists():
        return np.zeros((0, 3)), np.zeros((0, 2), dtype=np.int64)
    v, e = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            v.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("l "):
            e.append([int(x) - 1 for x in line.split()[1:3]])
    return np.array(v, dtype=np.float64), np.array(e, dtype=np.int64)


def audit_scene(
    name: str,
    las_path: Path,
    cad_path: Path,
    wf_path: Path,
    rgb_path: Path,
    gt_path: Path,
    grid_cfg: dict,
    val_x_min: float,
    out_png: Path,
    art_png: Path,
    max_cases: int = 8,
) -> list[dict]:
    x0, y0, G, H, W = grid_cfg["X0"], grid_cfg["Y0"], grid_cfg["G"], grid_cfg["H"], grid_cfg["W"]
    rgb_mm = np.load(rgb_path, mmap_mode="r")
    gt_mm = np.load(gt_path, mmap_mode="r")

    # Restrict to Blind Val X >= val_x_min
    c_min = max(0, int(round((val_x_min - x0) / G)))
    gt_val = (gt_mm[:, c_min:] > 0).astype(np.uint8)
    n_cc, cc_map, stats, _ = cv2.connectedComponentsWithStats(gt_val, connectivity=8)

    # Load classified LAS (only X >= val_x_min - 5m)
    las = laspy.read(str(las_path))
    lx = np.asarray(las.x, dtype=np.float64)
    ly = np.asarray(las.y, dtype=np.float64)
    lz = np.asarray(las.z, dtype=np.float64)
    lcls = np.asarray(las.classification, dtype=np.uint8)
    m_x = lx >= val_x_min - 5.0
    lx, ly, lz, lcls = lx[m_x], ly[m_x], lz[m_x], lcls[m_x]

    # Rasterize 3D classes (highest Z wins) on Blind Val grid
    W_val = W - c_min
    px = np.clip(((lx - x0) / G).astype(np.int32) - c_min, 0, W_val - 1)
    py = np.clip(((ly - y0) / G).astype(np.int32), 0, H - 1)
    order = np.argsort(lz)
    cls_grid = np.zeros((H, W_val), dtype=np.uint8)
    cls_grid[py[order], px[order]] = lcls[order]

    # Build 2D Class-6 mask (with standard 5x5 close / 3x3 open)
    b_mask = (cls_grid == 6).astype(np.uint8)
    b_mask = cv2.morphologyEx(cv2.morphologyEx(b_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

    # Ground height KDTree for quick HAG estimation
    mg = lcls == 2
    g_tree = cKDTree(np.stack([lx[mg][::5], ly[mg][::5]], axis=1)) if mg.sum() > 20 else None
    g_z = lz[mg][::5] if mg.sum() > 20 else None

    # Spatial index for all LAS points in blind val
    pt_tree = cKDTree(np.stack([lx, ly], axis=1))
    wf_v, wf_e = load_wf_obj(wf_path)
    gdf_cad = gpd.read_file(cad_path)

    cases = []
    for cid in range(1, n_cc):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        area_m2 = area_px * (G * G)
        if area_m2 < 12.0:
            continue
        xb, yb, wb, hb = stats[cid, cv2.CC_STAT_LEFT], stats[cid, cv2.CC_STAT_TOP], stats[cid, cv2.CC_STAT_WIDTH], stats[cid, cv2.CC_STAT_HEIGHT]
        sub_gt = cc_map[yb : yb + hb, xb : xb + wb] == cid
        sub_b = b_mask[yb : yb + hb, xb : xb + wb] > 0
        sub_cls = cls_grid[yb : yb + hb, xb : xb + wb]

        rec_2d = float((sub_gt & sub_b).sum()) / max(area_px, 1)
        fn_m2 = float((sub_gt & (~sub_b)).sum()) * (G * G)

        # 3D point breakdown inside GT bbox
        wx0 = x0 + (c_min + xb) * G
        wy0 = y0 + yb * G
        wx1 = wx0 + wb * G
        wy1 = wy0 + hb * G
        cx, cy = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1)
        rad = 0.5 * np.hypot(wx1 - wx0, wy1 - wy0) + 1.0
        idxs = pt_tree.query_ball_point([cx, cy], rad)
        if not idxs:
            continue
        qx, qy, qz, qc = lx[idxs], ly[idxs], lz[idxs], lcls[idxs]
        qpx = np.clip(((qx - x0) / G).astype(np.int32) - c_min - xb, 0, wb - 1)
        qpy = np.clip(((qy - y0) / G).astype(np.int32) - yb, 0, hb - 1)
        in_poly = (qx >= wx0) & (qx < wx1) & (qy >= wy0) & (qy < wy1) & sub_gt[qpy, qpx]
        if int(in_poly.sum()) < 10:
            continue
        c_in = qc[in_poly]
        z_in = qz[in_poly]
        n_in = len(c_in)
        pct_gnd = float((c_in == 2).mean() * 100.0)
        pct_veg = float((c_in == 5).mean() * 100.0)
        pct_bldg = float((c_in == 6).mean() * 100.0)

        hag_med = 0.0
        if g_tree is not None:
            _, gi = g_tree.query([cx, cy], k=min(8, len(g_z)))
            hag_med = float(np.median(z_in) - np.median(g_z[gi]))

        # Dominant error cause tag
        if rec_2d >= 0.90:
            cause = "OK"
        elif hag_med < 1.3:
            cause = "LOW_HEIGHT/RUIN"
        elif pct_veg >= pct_gnd and pct_veg >= 30.0:
            cause = "CALLED_VEG(OCCL/ROOF)"
        elif pct_gnd > pct_veg and pct_gnd >= 30.0:
            cause = "CALLED_GND(SLOPE/LOW)"
        else:
            cause = "PARTIAL_EDGE"

        cases.append(dict(
            cid=cid, area_m2=round(area_m2, 1), rec_2d=round(rec_2d, 3), fn_m2=round(fn_m2, 1),
            n_pts=n_in, pct_gnd=round(pct_gnd, 1), pct_veg=round(pct_veg, 1), pct_bldg=round(pct_bldg, 1),
            hag_med=round(hag_med, 2), z_span=round(float(np.ptp(z_in)), 2), cause=cause,
            bbox_px=(c_min + xb, yb, wb, hb), bbox_w=(wx0, wy0, wx1, wy1),
        ))

    # Rank worst cases by missed area (fn_m2) weighted by (1 - rec_2d)
    bad = [c for c in cases if c["rec_2d"] < 0.88]
    bad.sort(key=lambda c: -(c["fn_m2"] * (1.2 - c["rec_2d"])))
    top = bad[:max_cases]

    print(f"\n================ {name} Blind Val Forensic Audit ================")
    print(f"Total GT buildings (>=12m2): {len(cases)} | Recall<0.88: {len(bad)} ({100*len(bad)/max(len(cases),1):.1f}%)")
    by_cause: dict[str, int] = {}
    for c in bad:
        by_cause[c["cause"]] = by_cause.get(c["cause"], 0) + 1
    print("Failure cause counts:", by_cause)
    for i, c in enumerate(top, 1):
        print(
            f"  #{i} GT={c['area_m2']:6.1f}m2 | R={c['rec_2d']:.2f} (FN={c['fn_m2']:5.1f}m2) | "
            f"3D[Gnd={c['pct_gnd']:4.1f}% Veg={c['pct_veg']:4.1f}% Bldg={c['pct_bldg']:4.1f}%] | "
            f"HAG={c['hag_med']:4.1f}m | {c['cause']}"
        )

    # Render visual forensic sheet (2 rows x 4 cols for top 8 worst cases; each cell shows RGB+GT+WF left & 3D Class right)
    if not top:
        return top
    ncols = min(4, len(top))
    nrows = int(np.ceil(len(top) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.3 * nrows), facecolor="#14161c")
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")

    for idx, c in enumerate(top):
        xb_g, yb_g, wb, hb = c["bbox_px"]
        pad = 60  # 6m context
        r0, r1 = max(0, yb_g - pad), min(H, yb_g + hb + pad)
        c0, c1 = max(c_min, xb_g - pad), min(W, xb_g + wb + pad)
        sub_rgb = rgb_mm[r0:r1, c0:c1].copy()
        sub_gt_all = (gt_mm[r0:r1, c0:c1] > 0).astype(np.uint8)
        sub_cls_g = cls_grid[r0:r1, c0 - c_min : c1 - c_min]

        # Left half: RGB + GT Yellow + BWFormer Cyan
        cnts, _ = cv2.findContours(sub_gt_all, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(sub_rgb, cnts, -1, (255, 255, 0), 2)
        wx_l, wy_l = x0 + c0 * G, y0 + r0 * G
        wx_r, wy_r = x0 + c1 * G, y0 + r1 * G
        for e0, e1 in wf_e:
            v0, v1 = wf_v[e0], wf_v[e1]
            if (wx_l <= v0[0] <= wx_r and wy_l <= v0[1] <= wy_r) or (wx_l <= v1[0] <= wx_r and wy_l <= v1[1] <= wy_r):
                p0 = (int(round((v0[0] - wx_l) / G)), int(round((v0[1] - wy_l) / G)))
                p1 = (int(round((v1[0] - wx_l) / G)), int(round((v1[1] - wy_l) / G)))
                cv2.line(sub_rgb, p0, p1, (0, 245, 255), 2)

        # Right half: 3D Class Map (Blue=Gnd, Green=Veg, Red=Bldg, Black=No points) + GT Yellow
        cmap = np.full((r1 - r0, c1 - c0, 3), 20, dtype=np.uint8)
        cmap[sub_cls_g == 2] = (80, 145, 235)
        cmap[sub_cls_g == 5] = (45, 190, 70)
        cmap[sub_cls_g == 6] = (235, 55, 55)
        cv2.drawContours(cmap, cnts, -1, (255, 255, 0), 2)

        sz_sq = 260
        l_im = cv2.resize(sub_rgb, (sz_sq, sz_sq), interpolation=cv2.INTER_AREA)
        r_im = cv2.resize(cmap, (sz_sq, sz_sq), interpolation=cv2.INTER_AREA)
        combo = np.hstack([l_im, np.full((sz_sq, 4, 3), 255, dtype=np.uint8), r_im])

        axes[idx].imshow(combo)
        axes[idx].set_title(
            f"#{idx+1} {c['cause']} | GT={c['area_m2']:.0f}m² R={c['rec_2d']:.2f} HAG={c['hag_med']:.1f}m\n"
            f"3D: Gnd={c['pct_gnd']:.0f}% Veg={c['pct_veg']:.0f}% Bldg={c['pct_bldg']:.0f}%",
            color="white",
            fontsize=8.8,
            pad=3,
        )

    fig.suptitle(
        f"{name} Blind Val Top-{len(top)} Worst Error Autopsy | Left: RGB+GT(Yellow)+BWFormer(Cyan) | Right: Joint v2 3D Class (Blue=Gnd, Green=Veg, Red=Bldg)",
        color="white",
        fontsize=11.5,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94], pad=0.5)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    art_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=150, facecolor="#14161c")
    plt.savefig(art_png, dpi=150, facecolor="#14161c")
    plt.close()
    print(f"Saved forensic sheet -> {out_png}", flush=True)
    return top


def main():
    art_dir = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_forensic")
    audit_scene(
        name="0825-1_Mountain",
        las_path=OUT_ROOT / "0825_joint_v2/0825_joint_v2_0p25m.las",
        cad_path=OUT_ROOT / "0825_joint_v2/0825_joint_v2_cad.gpkg",
        wf_path=OUT_ROOT / "0825_joint_v2_bwformer_full/wireframes_all_world.obj",
        rgb_path=WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy",
        gt_path=WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy",
        grid_cfg=M_GRID,
        val_x_min=611550.0,
        out_png=OUT_ROOT / "forensic_0825_worst8.png",
        art_png=art_dir / "forensic_0825_worst8.png",
        max_cases=8,
    )
    audit_scene(
        name="City_Urban",
        las_path=OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las",
        cad_path=OUT_ROOT / "city_joint_v2/city_joint_v2_cad.gpkg",
        wf_path=OUT_ROOT / "city_joint_v2_bwformer_full/wireframes_all_world.obj",
        rgb_path=WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",
        gt_path=WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy",
        grid_cfg=CITY_GRID,
        val_x_min=549050.0,
        out_png=OUT_ROOT / "forensic_city_worst8.png",
        art_png=art_dir / "forensic_city_worst8.png",
        max_cases=8,
    )


if __name__ == "__main__":
    main()
