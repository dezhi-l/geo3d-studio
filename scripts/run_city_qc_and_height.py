#!/usr/bin/env python3
"""Run and validate the AI QC + Ground-Attachment + Height/Floor module on City (EPSG:4548).

Validates zero-GT QC flags against City's complete surveyed GT, exports enriched GPKG with
all QC/height/floor/elevation attributes, renders a 2-panel QC & Height/Floor overview map,
and exports sample 3-panel VLM review packets.
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR
from pipeline.qc_and_height import (
    build_pillar_2d_fields,
    export_vlm_review_packets,
    run_qc_and_height_pipeline,
)
from scripts.train_v75_slim import eval_pb

STORE = REPO / "deliverables_v81"
DESK = Path("/Users/daryl/Desktop")
DESK_CITY = DESK / "v81_slim_kippi_deliverables/02_city"
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")


def mklink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def build_city_ground_dem(x0: float, y0: float, H: int, W: int, res_m: float = 0.20, dem_res: float = 2.0) -> np.ndarray:
    """Build a continuous 2.0m absolute ground elevation (DEM) grid from City's SPT ground superpoints."""
    gs = torch.load(CACHE_DIR / "graphs_city_1to500_0p25m.pt", weights_only=False)
    Hd = int(np.ceil(H * res_m / dem_res))
    Wd = int(np.ceil(W * res_m / dem_res))
    z_sum = np.zeros((Hd, Wd), dtype=np.float64)
    z_cnt = np.zeros((Hd, Wd), dtype=np.int32)
    for g in gs["train"] + gs["val"]:
        sp_pos = g["sp_pos"].numpy()
        y = g["y"].numpy()
        m_gnd = y == 0
        if not np.any(m_gnd):
            continue
        wx = sp_pos[m_gnd, 0] + float(g["rx0"])
        wy = sp_pos[m_gnd, 1] + float(g["ry0"])
        wz = sp_pos[m_gnd, 2] + float(g["z0"])
        cx = np.floor((wx - x0) / dem_res).astype(np.int32)
        cy = np.floor((wy - y0) / dem_res).astype(np.int32)
        ok = (cx >= 0) & (cx < Wd) & (cy >= 0) & (cy < Hd)
        np.add.at(z_sum, (cy[ok], cx[ok]), wz[ok])
        np.add.at(z_cnt, (cy[ok], cx[ok]), 1)

    dem = np.where(z_cnt > 0, z_sum / np.maximum(z_cnt, 1), np.nan).astype(np.float32)
    # Nearest-neighbor fill for footprints without direct ground points
    valid = np.isfinite(dem)
    if valid.any() and not valid.all():
        _, inds = distance_transform_edt(~valid, return_indices=True)
        dem = dem[inds[0], inds[1]]
    return dem


def main() -> None:
    t0 = time.time()
    z = np.load(CACHE_DIR / "pfn8d_signed_norm_city.npz")
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    print(f"[1/5] Loading City 8D SPT pillars ({H}x{W} @ 0.20m) & 2.0m Ground DEM...", flush=True)
    z_dem = build_city_ground_dem(x0, y0, H, W, res_m=0.20, dem_res=2.0)
    fields = build_pillar_2d_fields(
        z["pil_feat"], z["pil_valid"], z["grid_idx"],
        x0=x0, y0=y0, res_m=0.20, z_ground=z_dem, z_ground_res=2.0,
    )
    z.close()
    print(f"      Built 2D fields + DEM ({np.nanmin(z_dem):.1f}m..{np.nanmax(z_dem):.1f}m) in {time.time()-t0:.1f}s", flush=True)

    pred_gdf = gpd.read_file(DESK / "city_v81_joint_kippi.gpkg")
    gt_gdf = gpd.read_file(STORE / "city_gt.gpkg")
    pred_polys = [g for g in pred_gdf.geometry if g is not None and not g.is_empty and g.geom_type == "Polygon"]
    gt_polys = [
        p for g in gt_gdf.geometry if g is not None and not g.is_empty
        for p in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g])
        if p.geom_type == "Polygon" and p.area >= 4.0
    ]

    print(f"[2/5] Running QC + AutoFix + Ground-Attachment + Height/Floors on {len(pred_polys)} City buildings...", flush=True)
    t1 = time.time()
    out_polys, records = run_qc_and_height_pipeline(pred_polys, fields, floor_height_m=3.0, enable_autofix=True)
    print(f"      Done in {time.time()-t1:.2f}s!", flush=True)

    # Cross-validate zero-GT QC flags against City GT!
    gt_tree = STRtree(gt_polys)
    for p, rec in zip(out_polys, records):
        hits = gt_tree.query(p)
        best_iou = 0.0
        n_gt_overlap = 0
        for hi in hits:
            g = gt_polys[int(hi)]
            inter = p.intersection(g).area
            if inter / max(g.area, 1e-6) >= 0.30:
                n_gt_overlap += 1
            iou = inter / max(p.union(g).area, 1e-6)
            if iou > best_iou:
                best_iou = iou
        rec["gt_iou"] = round(best_iou, 3)
        rec["gt_n_overlap"] = n_gt_overlap
        if best_iou < 0.15:
            rec["gt_label"] = "FP"
        elif n_gt_overlap >= 2:
            rec["gt_label"] = "MERGED"
        elif best_iou >= 0.80:
            rec["gt_label"] = "GOOD_1TO1"
        else:
            rec["gt_label"] = "BOUNDARY_ERR"

    # Print comprehensive statistics
    st_cnt = Counter(r["qc_status"] for r in records)
    flag_cnt = Counter(f for r in records for f in r["qc_flags"].split(";") if f != "NONE")
    att_cnt = sum(r["ground_attached"] for r in records)
    heights = [r["height_m"] for r in records if np.isfinite(r["height_m"]) and r["qc_status"] != "REJECTED"]
    floors = [r["floors"] for r in records if r["floors"] > 0 and r["qc_status"] != "REJECTED"]

    print("\n=== City QC & Height/Floor Summary ===", flush=True)
    print(f"  Total buildings : {len(records)}", flush=True)
    print(f"  QC Status       : {dict(st_cnt)}", flush=True)
    print(f"  QC Flags        : {dict(flag_cnt.most_common())}", flush=True)
    print(f"  Ground-Attached : {att_cnt} ({100*att_cnt/len(records):.1f}%) -> attr_source=IMAGE_FLOOR_NEEDED", flush=True)
    print(f"  Height (m)      : median={np.median(heights):.2f}m, p10={np.percentile(heights,10):.2f}m, p90={np.percentile(heights,90):.2f}m, max={np.max(heights):.2f}m", flush=True)
    print(f"  Floors          : median={np.median(floors):.0f}F, dist={dict(sorted(Counter(floors).items()))}", flush=True)

    print("\n=== Zero-GT QC Accuracy vs Real City GT ===", flush=True)
    for st in ["PASS", "AUTO_FIXED", "MANUAL_REVIEW", "REJECTED"]:
        sub = [r for r in records if r["qc_status"] == st]
        if not sub:
            continue
        lbls = Counter(r["gt_label"] for r in sub)
        med_iou = float(np.median([r["gt_iou"] for r in sub]))
        print(f"  [{st:13s}] n={len(sub):4d} | med_GT_IoU={med_iou:.3f} | GT_breakdown={dict(lbls)}", flush=True)

    # Full eval before vs after dropping REJECTED + applying AUTO_FIXED
    cov = np.ones((H, W), dtype=bool)
    m_raw = eval_pb(gt_polys, pred_polys, x0, y0, H, W, 0, cov)
    kept_polys = [p for p, r in zip(out_polys, records) if r["qc_status"] != "REJECTED"]
    m_qc = eval_pb(gt_polys, kept_polys, x0, y0, H, W, 0, cov)
    print(
        f"\n  [Before QC] pred={len(pred_polys)} IoU={m_raw['pix_iou']:.4f} P={m_raw['pix_p']:.4f} R={m_raw['pix_r']:.4f} "
        f"1:1={m_raw['n_1to1']} FP={m_raw['n_fp']} Polis={m_raw['med_polis']:.3f}m",
        flush=True,
    )
    print(
        f"  [After  QC] pred={len(kept_polys)} IoU={m_qc['pix_iou']:.4f} P={m_qc['pix_p']:.4f} R={m_qc['pix_r']:.4f} "
        f"1:1={m_qc['n_1to1']} FP={m_qc['n_fp']} Polis={m_qc['med_polis']:.3f}m",
        flush=True,
    )

    # Export enriched GPKG
    out_gpkg = DESK / "city_v81_joint_kippi_qc_height.gpkg"
    gdf_out = gpd.GeoDataFrame(records, geometry=out_polys, crs="EPSG:4548")
    gdf_out.to_file(out_gpkg, driver="GPKG")
    mklink(out_gpkg, DESK_CITY / "06_pred_qc_height.gpkg")
    print(f"\n[3/5] Exported enriched GPKG: {out_gpkg}", flush=True)

    # Render visual QC + Height/Floor overview on dense City core + export VLM packets
    print("[4/5] Rendering City QC & Height/Floor visual report + VLM review packets...", flush=True)
    with Image.open("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif") as im:
        rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])

    # Pick a rich 320m x 320m urban block containing PASS, MANUAL_REVIEW, high-rises & low-rises
    cx, cy, half = 548420.0, 4937640.0, 160.0
    minx, maxx, miny, maxy = cx - half, cx + half, cy - half, cy + half
    res_d = 0.20
    Hd, Wd = rgb_su.shape[:2]
    c0, c1 = max(0, int(round((minx - x0) / res_d))), min(Wd, int(round((maxx - x0) / res_d)))
    r0, r1 = max(0, int(round((miny - y0) / res_d))), min(Hd, int(round((maxy - y0) / res_d)))
    img = np.asarray(rgb_su[r0:r1, c0:c1])
    ext = [x0 + c0 * res_d, x0 + c1 * res_d, y0 + r1 * res_d, y0 + r0 * res_d]
    roi = box(minx, miny, maxx, maxy)

    fig, axes = plt.subplots(1, 2, figsize=(18, 9.2), dpi=140)
    # Left panel: QC Triage Status
    axes[0].imshow(img, extent=ext)
    status_colors = {"PASS": "#00e676", "AUTO_FIXED": "#00e5ff", "MANUAL_REVIEW": "#ffab00", "REJECTED": "#ff1744"}
    for p, r in zip(out_polys, records):
        if not p.intersects(roi):
            continue
        xs, ys = p.exterior.xy
        col = status_colors[r["qc_status"]]
        axes[0].plot(xs, ys, color=col, lw=1.8)
        if r["qc_status"] in ("MANUAL_REVIEW", "REJECTED", "AUTO_FIXED"):
            axes[0].text(
                p.centroid.x, p.centroid.y, r["qc_flags"].split(";")[0][:10],
                color=col, fontsize=6.5, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.6, ec="none"),
            )
    axes[0].set_xlim(minx, maxx); axes[0].set_ylim(miny, maxy); axes[0].axis("off")
    axes[0].set_title("1. Zero-GT AI QC Triage\nGreen=PASS | Cyan=AUTO_FIXED | Amber=REVIEW | Red=REJECT", fontsize=11, fontweight="bold")

    # Right panel: Height & Floor Attribution + Ground-Attached Marker
    axes[1].imshow(img, extent=ext)
    cmap = plt.get_cmap("turbo")
    for p, r in zip(out_polys, records):
        if not p.intersects(roi) or r["qc_status"] == "REJECTED":
            continue
        h = float(r["height_m"]) if np.isfinite(r["height_m"]) else 0.0
        col = cmap(min(1.0, h / 25.0))
        xs, ys = p.exterior.xy
        axes[1].fill(xs, ys, facecolor=col, alpha=0.35, edgecolor=col, lw=1.8)
        lbl = f"{h:.1f}m/{r['floors']}F" + ("*" if r["ground_attached"] else "")
        axes[1].text(
            p.centroid.x, p.centroid.y, lbl,
            color="white", fontsize=6.5, fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.12", fc="black", alpha=0.65, ec="none"),
        )
    axes[1].set_xlim(minx, maxx); axes[1].set_ylim(miny, maxy); axes[1].axis("off")
    axes[1].set_title("2. LiDAR Height (m) & Floors (F)\n(* = Ground-Attached -> Image/VLM Floor Needed)", fontsize=11, fontweight="bold")

    qc_img = ART / "city_qc_and_height_overview.png"
    plt.suptitle("City AI QC Triage + Ground-Attachment + Height/Floor Validation (EPSG:4548)", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(qc_img, bbox_inches="tight"); plt.close(fig)
    mklink(qc_img, DESK_CITY / "07_qc_height_overview.png")

    pkt_dir = STORE / "city_vlm_review_packets"
    pkts = export_vlm_review_packets(out_polys, records, rgb_su, fields, pkt_dir, dom_res_m=0.20, max_packets=12)
    mklink(pkt_dir, DESK_CITY / "08_vlm_review_packets")
    print(f"[5/5] Saved {qc_img.name} + {len(pkts)} VLM review packets in {pkt_dir}", flush=True)


if __name__ == "__main__":
    main()
