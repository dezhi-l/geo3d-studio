#!/usr/bin/env python3
"""Evaluate & Visualize Full-Scene EZ-SP + v8.1 Slim-KIPPI + DeepSeek-V4-Pro QC on 0825-1 & City.

Outputs:
  1. Exact Before/After metrics (including City GT-ROI-masked metrics so unannotated outer buildings
     aren't falsely counted as FPs);
  2. Artifact board 1: `full_0825_city_ezsp_v81_deepseek_overview.png` (Full-scene QC status maps);
  3. Artifact board 2: `full_0825_city_deepseek_rejected_audit.png` (Audit of DeepSeek REJECT & MANUAL_FIX cases);
  4. Desktop deliverables folder `/Users/daryl/Desktop/ezsp_v81_deepseek_full_deliverables/`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "Hiragino Sans GB", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

REPO = Path("/Users/daryl/city_dino_3d/tin_spt_cad_3d")
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR
from pipeline.pfn_hisup_3d import RES_M
from pipeline.qc_and_height import build_pillar_2d_fields
from pipeline.vlm_reviewer import render_dom_hag_colorbar_bytes
from scripts.train_v75_slim import eval_pb

OUT_DIR = REPO / "outputs" / "full_ezsp_v81_deepseek"
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")
DESK = Path("/Users/daryl/Desktop/ezsp_v81_deepseek_full_deliverables")


def load_gt(path: Path) -> list:
    gdf = gpd.read_file(path)
    out = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        for p in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g]):
            if p.geom_type == "Polygon" and p.area >= 4.0:
                out.append(orient(p, sign=1.0))
    return out


def eval_in_gt_roi(gt: list, preds: list, x0: float, y0: float, H: int, W: int) -> dict:
    """Evaluate strictly inside the buffered convex/alpha GT survey ROI (25m buffer around GT union)."""
    roi_poly = unary_union([g.buffer(25.0) for g in gt])
    preds_in = [p for p in preds if p.centroid.within(roi_poly)]
    cov = np.ones((H, W), dtype=bool)
    m = eval_pb(gt, preds_in, x0, y0, H, W, 0, cov)
    nv = [len(p.exterior.coords) - 1 for p in preds_in] if preds_in else [0]
    return dict(
        gt=len(gt), pred=len(preds_in),
        iou=round(float(m["pix_iou"]), 4), p=round(float(m["pix_p"]), 4), r=round(float(m["pix_r"]), 4),
        n_1to1=int(m["n_1to1"]), n_merged=int(m["n_merged"]), n_split=int(m["n_split"]),
        n_fn=int(m["n_fn"]), n_fp=int(m["n_fp"]),
        med_polis=round(float(m["med_polis"]), 3), avg_v=round(float(np.mean(nv)), 2),
    )


def render_overview_panel(ax, rgb_su, gdf_all, x0, y0, dom_res, title):
    H_d, W_d = rgb_su.shape[:2]
    ds = max(1, max(H_d, W_d) // 1600)
    thumb = np.ascontiguousarray(rgb_su[::ds, ::ds][::-1])
    ext = [x0, x0 + W_d * dom_res, y0, y0 + H_d * dom_res]
    ax.imshow(thumb, extent=ext)

    colors = {"PASS": ("#00e676", 0.9), "MANUAL_FIX": ("#ffab00", 1.5), "REJECT": ("#ff1744", 1.5)}
    for act in ("PASS", "MANUAL_FIX", "REJECT"):
        sub = gdf_all[gdf_all["qc_action"] == act]
        col, lw = colors[act]
        for g in sub.geometry:
            if g is None or g.is_empty:
                continue
            xs, ys = g.exterior.xy
            ax.plot(xs, ys, color=col, lw=lw)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.axis("off")
    ax.set_title(title, fontsize=11, fontweight="bold")


def main() -> None:
    DESK.mkdir(parents=True, exist_ok=True)
    scene_meta = {
        "0825-1": dict(
            gt=Path("/Users/daryl/Desktop/0825-1_gt.gpkg"),
            dom=Path("/Users/daryl/city_dino_3d/universal_9ch_sat_v2/m0825/rgb_0p1m.npy"),
            dom_res=0.10,
        ),
        "city": dict(
            gt=REPO / "deliverables_v81" / "city_gt.gpkg",
            dom=Path("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif"),
            dom_res=0.20,
        ),
    }

    report = {}
    fig_ov, axes_ov = plt.subplots(1, 2, figsize=(18, 8.2), dpi=150)
    audit_rows = []

    for idx, sc in enumerate(["0825-1", "city"]):
        meta = scene_meta[sc]
        z = np.load(CACHE_DIR / f"ezsp_pfn8d_{sc}.npz")
        x0, y0 = float(z["x0"]), float(z["y0"])
        H, W = z["grid_idx"].shape
        fields = build_pillar_2d_fields(
            z["pil_feat"], z["pil_valid"], z["grid_idx"], x0, y0, RES_M,
            z_ground=z["z_ground"] if "z_ground" in z else None,
            z_ground_res=float(z["z_ground_res"]) if "z_ground_res" in z else 2.0,
        )
        z.close()

        if meta["dom"].suffix == ".npy":
            rgb_su = np.load(meta["dom"], mmap_mode="r")
        else:
            with Image.open(meta["dom"]) as im:
                rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])

        gdf_all = gpd.read_file(OUT_DIR / f"{sc}_ezsp_v81_deepseek_all.gpkg")
        gdf_clean = gpd.read_file(OUT_DIR / f"{sc}_ezsp_v81_deepseek_filtered.gpkg")
        gt = load_gt(meta["gt"])

        # ROI-masked evaluation (critical for City where GT only covers central survey zone)
        m_raw_roi = eval_in_gt_roi(gt, list(gdf_all.geometry), x0, y0, H, W)
        m_clean_roi = eval_in_gt_roi(gt, list(gdf_clean.geometry), x0, y0, H, W)

        n_pass = int((gdf_all["qc_action"] == "PASS").sum())
        n_fix = int((gdf_all["qc_action"] == "MANUAL_FIX").sum())
        n_rej = int((gdf_all["qc_action"] == "REJECT").sum())
        n_err = int((gdf_all["vlm_error"].fillna("") != "").sum())
        type_counts = gdf_clean["vlm_type"].value_counts().to_dict()
        med_fl_h = float(gdf_clean["floor_height_m"].dropna().median()) if len(gdf_clean) else float("nan")

        report[sc] = dict(
            total_raw=len(gdf_all),
            total_clean=len(gdf_clean),
            counts=dict(PASS=n_pass, MANUAL_FIX=n_fix, REJECT=n_rej, ERR=n_err),
            type_counts=type_counts,
            median_floor_height_m=round(med_fl_h, 2),
            roi_before_deepseek=m_raw_roi,
            roi_after_deepseek=m_clean_roi,
        )
        print(f"\n=== {sc.upper()} (GT-ROI Evaluation) ===")
        print(f"  DeepSeek Counts: PASS={n_pass} | MANUAL_FIX={n_fix} | REJECT={n_rej} | ERR={n_err}")
        print(f"  BEFORE QC (ROI): Pred={m_raw_roi['pred']} | IoU={m_raw_roi['iou']:.4f} P={m_raw_roi['p']:.4f} R={m_raw_roi['r']:.4f} | FP={m_raw_roi['n_fp']} FN={m_raw_roi['n_fn']} | Polis={m_raw_roi['med_polis']:.3f}m")
        print(f"  AFTER  QC (ROI): Pred={m_clean_roi['pred']} | IoU={m_clean_roi['iou']:.4f} P={m_clean_roi['p']:.4f} R={m_clean_roi['r']:.4f} | FP={m_clean_roi['n_fp']} FN={m_clean_roi['n_fn']} | Polis={m_clean_roi['med_polis']:.3f}m")
        print(f"  Types (Clean): {type_counts} | Median floor_height_m={med_fl_h:.2f}m")

        title = (
            f"{sc.upper()} Full Scene ({len(gdf_all)} bldgs)\n"
            f"Green=PASS({n_pass}) | Orange=FIX({n_fix}) | Red=REJECT({n_rej})\n"
            f"GT-ROI: IoU {m_raw_roi['iou']:.4f}->{m_clean_roi['iou']:.4f} | P {m_raw_roi['p']:.4f}->{m_clean_roi['p']:.4f} | FP {m_raw_roi['n_fp']}->{m_clean_roi['n_fp']}"
        )
        render_overview_panel(axes_ov[idx], rgb_su, gdf_all, x0, y0, meta["dom_res"], title)

        # Pick 3 representative REJECTs + 1 MANUAL_FIX per scene for visual audit
        polys_all = list(gdf_all.geometry)
        tree_all = STRtree(polys_all)
        gt_tree = STRtree(gt)
        rej_df = gdf_all[gdf_all["qc_action"] == "REJECT"].copy()
        if len(rej_df) > 0:
            # 2 true FP rejects (zero GT overlap) + 1 GT-overlapping reject (if any)
            gt_ov = []
            for r_idx, row in rej_df.iterrows():
                p = row.geometry
                ov = sum(p.intersection(gt[int(j)]).area for j in gt_tree.query(p)) / max(p.area, 1e-6)
                gt_ov.append(ov)
            rej_df["gt_ov"] = gt_ov
            fp_rejs = rej_df[rej_df["gt_ov"] < 0.15].sort_values("area_m2", ascending=False).head(2)
            gt_rejs = rej_df[rej_df["gt_ov"] >= 0.30].sort_values("area_m2", ascending=False).head(1)
            fix_rows = gdf_all[gdf_all["qc_action"] == "MANUAL_FIX"].sort_values("area_m2", ascending=False).head(1)
            picks = list(fp_rejs.index) + list(gt_rejs.index) + list(fix_rows.index)
            for p_idx in picks:
                row = gdf_all.iloc[p_idx]
                poly = row.geometry
                nbs = [polys_all[int(j)] for j in tree_all.query(poly.buffer(15.0)) if int(j) != p_idx]
                jpg = render_dom_hag_colorbar_bytes(poly, nbs, rgb_su, fields, dom_res_m=meta["dom_res"], panel_px=300)
                arr = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                tag = "TRUE FP REJECT" if (row["qc_action"] == "REJECT" and p_idx in fp_rejs.index) else (
                    "GT-OVERLAP REJECT" if row["qc_action"] == "REJECT" else "MANUAL_FIX"
                )
                audit_rows.append((
                    f"[{sc.upper()} #{int(row['id'])} | {tag}] {row['qc_action']} | {row['vlm_type']} | "
                    f"A={row['area_m2']:.0f}m² H={row['height_m']:.1f}m | {row['vlm_reason']}",
                    arr,
                    "#00695c" if "TRUE FP" in tag else ("#e65100" if "FIX" in tag else "#c62828"),
                ))

        # Symlink deliverables to Desktop
        for fn in [
            f"{sc}_ezsp_v81_raw.gpkg",
            f"{sc}_ezsp_v81_deepseek_all.gpkg",
            f"{sc}_ezsp_v81_deepseek_filtered.gpkg",
        ]:
            src = OUT_DIR / fn
            dst = DESK / fn
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(src, dst)

    ov_png = ART / "full_0825_city_ezsp_v81_deepseek_overview.png"
    plt.suptitle("Full-Scene Latest Weights (EZ-SP + v8.1 Slim-KIPPI) + DeepSeek-V4-Pro QC Overview", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(ov_png, bbox_inches="tight")
    plt.close(fig_ov)

    if audit_rows:
        fig_au, axes_au = plt.subplots(len(audit_rows), 1, figsize=(13.5, 3.4 * len(audit_rows)), dpi=125)
        if len(audit_rows) == 1:
            axes_au = [axes_au]
        for ax, (ttl, arr, col) in zip(axes_au, audit_rows):
            ax.imshow(arr)
            ax.set_title(ttl, fontsize=9.8, fontweight="bold", color=col)
            ax.axis("off")
        au_png = ART / "full_0825_city_deepseek_rejected_audit.png"
        plt.suptitle("DeepSeek-V4-Pro QC Audit Samples (0825-1 & City: REJECT & MANUAL_FIX)", fontsize=13, fontweight="bold", y=0.998)
        plt.tight_layout()
        plt.savefig(au_png, bbox_inches="tight")
        plt.close(fig_au)
        print(f"\n[Saved Audit Board] {au_png}", flush=True)

    for png_p in [ov_png, ART / "full_0825_city_deepseek_rejected_audit.png"]:
        if png_p.exists():
            dst = DESK / png_p.name
            if dst.is_symlink() or dst.exists():
                dst.unlink()
            os.symlink(png_p, dst)

    rep_path = OUT_DIR / "full_both_scenes_roi_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Saved Overview] {ov_png}", flush=True)
    print(f"[Saved Report]   {rep_path}", flush=True)
    print(f"[Desktop Symlinks] {DESK}", flush=True)


if __name__ == "__main__":
    main()
