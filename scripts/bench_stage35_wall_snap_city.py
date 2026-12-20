#!/usr/bin/env python3
"""Benchmark Stage 3.5 (Full-Res Vertical Wall Fitting + Block Multi-Label Arrangement + Height Tiers)
on City GT-ROI (`~1,035` draft buildings with full-resolution OBJ meshes).

Reports:
  1. Signed per-edge deviation (`med_signed`, `med_abs`, `<=5cm`, `<=10cm`, `<=25cm`) BEFORE vs AFTER;
  2. Inter-building overlap area (`m^2`) BEFORE vs AFTER;
  3. Edge evidence breakdown (`WALL_FIT` / `STEP_WALL_FIT` / `PARTY_WALL` / `EAVE_FALLBACK`);
  4. Saves refined GPKG + edges GPKG + 4-block zoom-in visual QC board!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from shapely.geometry import Point, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

REPO = Path("/Users/daryl/city_dino_3d/tin_spt_cad_3d")
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR
from pipeline.pfn_hisup_3d import RES_M
from pipeline.qc_and_height import build_pillar_2d_fields
from pipeline.wall_snap_multilabel import (
    ObjWallCache,
    cluster_connected_blocks,
    refine_block_multilabel,
)
from scripts.train_v75_slim import eval_pb

CITY_OBJ_DIR = Path("/Users/daryl/Downloads/split/city/obj")
CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ = 549281.9636, 4939145.014, 5.134319477
CITY_DOM_TIF = Path("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif")
OUT_DIR = REPO / "outputs" / "stage35_wall_snap_city"
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")


def compute_signed_edge_metrics(gt_polys: list, pr_polys: list) -> dict[str, dict]:
    pr_tree = STRtree(pr_polys)
    devs_main, devs_small = [], []
    for gp in gt_polys:
        cands = [pr_polys[int(j)] for j in pr_tree.query(gp) if gp.intersection(pr_polys[int(j)]).area / gp.area > 0.25]
        if not cands:
            continue
        up = unary_union(cands)
        coords = np.asarray(gp.exterior.coords)
        for i in range(len(coords) - 1):
            p0, p1 = coords[i], coords[i + 1]
            v = p1 - p0
            L = float(np.hypot(v[0], v[1]))
            if L < 1.5:
                continue
            n_out = np.array([v[1] / L, -v[0] / L])
            mid = 0.5 * (p0 + p1)
            q = Point(mid)
            pt_on_pr = up.boundary.interpolate(up.boundary.project(q))
            d_vec = np.array([pt_on_pr.x - mid[0], pt_on_pr.y - mid[1]])
            if float(np.hypot(d_vec[0], d_vec[1])) > 0.80:
                continue
            s_dev = float(np.dot(d_vec, n_out))
            if gp.area >= 20.0:
                devs_main.append(s_dev)
            else:
                devs_small.append(s_dev)

    out = {}
    for k, arr in [("main", np.asarray(devs_main)), ("small", np.asarray(devs_small))]:
        a = np.abs(arr)
        out[k] = dict(
            n=int(len(arr)),
            med_signed_cm=round(float(np.median(arr)) * 100.0, 2) if len(arr) else 0.0,
            med_abs_cm=round(float(np.median(a)) * 100.0, 2) if len(arr) else 0.0,
            pct_5cm=round(float((a <= 0.05).mean()) * 100.0, 1) if len(arr) else 0.0,
            pct_10cm=round(float((a <= 0.10).mean()) * 100.0, 1) if len(arr) else 0.0,
            pct_25cm=round(float((a <= 0.25).mean()) * 100.0, 1) if len(arr) else 0.0,
        )
    return out


def compute_overlap_area(polys: list) -> float:
    tree = STRtree(polys)
    tot = 0.0
    for i, p in enumerate(polys):
        for j in tree.query(p):
            ji = int(j)
            if ji > i:
                inter = p.intersection(polys[ji]).area
                if inter > 1e-4:
                    tot += inter
    return round(tot, 3)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    gt_gdf = gpd.read_file(REPO / "deliverables_v81" / "city_gt.gpkg")
    gt_polys = [
        orient(p, 1.0)
        for g in gt_gdf.geometry if g and not g.is_empty
        for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])
        if p.geom_type == "Polygon" and p.area >= 4.0
    ]
    roi = unary_union([g.buffer(25.0) for g in gt_polys])

    raw_gdf = gpd.read_file(REPO / "outputs/full_ezsp_v81_deepseek/city_ezsp_v81_raw.gpkg")
    draft_polys = [
        orient(g, 1.0)
        for g in raw_gdf.geometry
        if g and not g.is_empty and g.geom_type == "Polygon" and g.centroid.within(roi)
    ]
    print(f"[Input] City GT-ROI: {len(gt_polys)} GT bldgs | {len(draft_polys)} v8.1 draft bldgs", flush=True)

    z = np.load(CACHE_DIR / "ezsp_pfn8d_city.npz")
    x0, y0 = float(z["x0"]), float(z["y0"])
    H, W = z["grid_idx"].shape
    fields = build_pillar_2d_fields(
        z["pil_feat"], z["pil_valid"], z["grid_idx"], x0, y0, RES_M,
        z_ground=z["z_ground"] if "z_ground" in z else None,
        z_ground_res=float(z["z_ground_res"]) if "z_ground_res" in z else 2.0,
    )
    z.close()

    # Baseline metrics
    m_edge_before = compute_signed_edge_metrics(gt_polys, draft_polys)
    ov_before = compute_overlap_area(draft_polys)
    cov = np.ones((H, W), dtype=bool)
    pb_before = eval_pb(gt_polys, draft_polys, x0, y0, H, W, 0, cov)
    print(f"\n=== BEFORE Stage 3.5 (v8.1 Draft) ===", flush=True)
    print(f"  Main  (n={m_edge_before['main']['n']}): med_signed={m_edge_before['main']['med_signed_cm']:+.1f}cm | med_abs={m_edge_before['main']['med_abs_cm']:.1f}cm | <=5cm: {m_edge_before['main']['pct_5cm']}% | <=10cm: {m_edge_before['main']['pct_10cm']}% | <=25cm: {m_edge_before['main']['pct_25cm']}%", flush=True)
    print(f"  Small (n={m_edge_before['small']['n']}): med_signed={m_edge_before['small']['med_signed_cm']:+.1f}cm | med_abs={m_edge_before['small']['med_abs_cm']:.1f}cm | <=5cm: {m_edge_before['small']['pct_5cm']}% | <=10cm: {m_edge_before['small']['pct_10cm']}% | <=25cm: {m_edge_before['small']['pct_25cm']}%", flush=True)
    print(f"  IoU={pb_before['pix_iou']:.4f} | Polis={pb_before['med_polis']:.3f}m | Overlap={ov_before:.2f}m²", flush=True)

    # Run Stage 3.5 block-by-block
    t_s35 = time.time()
    blocks = cluster_connected_blocks(draft_polys, touch_dist_m=1.2)
    print(f"\n[Stage 3.5] Grouped {len(draft_polys)} buildings into {len(blocks)} connected blocks...", flush=True)
    wall_cache = ObjWallCache(CITY_OBJ_DIR, CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ, tile_size=200.0, max_tiles=16)

    all_poly_recs = []
    all_edge_recs = []
    n_tiered_bldgs = 0
    for bi, idxs in enumerate(blocks, 1):
        b_polys = [draft_polys[i] for i in idxs]
        p_recs, e_recs = refine_block_multilabel(b_polys, wall_cache, fields, enable_height_split=True, corridor_m=0.50, min_step_m=2.5)
        if any(r["height_tier"] > 0 for r in p_recs):
            n_tiered_bldgs += len({r["bldg_src_idx"] for r in p_recs if r["height_tier"] > 0})
        for r in p_recs:
            r["block_id"] = bi
        for r in e_recs:
            r["block_id"] = bi
        all_poly_recs.extend(p_recs)
        all_edge_recs.extend(e_recs)
        if bi % 50 == 0 or bi == len(blocks):
            print(f"    block {bi:3d}/{len(blocks)} | polys={len(all_poly_recs)} | edges={len(all_edge_recs)} | elapsed={time.time()-t_s35:.1f}s", flush=True)

    dt_s35 = time.time() - t_s35
    ref_polys = [r["geometry"] for r in all_poly_recs]

    m_edge_after = compute_signed_edge_metrics(gt_polys, ref_polys)
    ov_after = compute_overlap_area(ref_polys)
    pb_after = eval_pb(gt_polys, ref_polys, x0, y0, H, W, 0, cov)

    from collections import Counter
    ev_cnt = Counter(r["evidence_source"] for r in all_edge_recs)
    fit_res = [r["wall_residual_cm"] for r in all_edge_recs if r["evidence_source"] in ("WALL_FIT", "DIRECT_WALL", "STEP_WALL_FIT")]
    healed_bldgs = [r for r in all_poly_recs if r.get("healed_area_m2", 0.0) > 0.1]
    healed_tot = sum(r.get("healed_area_m2", 0.0) for r in healed_bldgs)
    print(f"\n=== AFTER Stage 3.5 v2 (Wall-First Direct 3D + Occlusion Healing + Height Tiers, {dt_s35:.1f}s) ===", flush=True)
    print(f"  Main  (n={m_edge_after['main']['n']}): med_signed={m_edge_after['main']['med_signed_cm']:+.1f}cm | med_abs={m_edge_after['main']['med_abs_cm']:.1f}cm | <=5cm: {m_edge_after['main']['pct_5cm']}% | <=10cm: {m_edge_after['main']['pct_10cm']}% | <=25cm: {m_edge_after['main']['pct_25cm']}%", flush=True)
    print(f"  Small (n={m_edge_after['small']['n']}): med_signed={m_edge_after['small']['med_signed_cm']:+.1f}cm | med_abs={m_edge_after['small']['med_abs_cm']:.1f}cm | <=5cm: {m_edge_after['small']['pct_5cm']}% | <=10cm: {m_edge_after['small']['pct_10cm']}% | <=25cm: {m_edge_after['small']['pct_25cm']}%", flush=True)
    print(f"  IoU={pb_after['pix_iou']:.4f} | Polis={pb_after['med_polis']:.3f}m | Overlap={ov_after:.2f}m² | Tiered bldgs={n_tiered_bldgs} | Healed bldgs={len(healed_bldgs)} (+{healed_tot:.1f}m²)", flush=True)
    print(f"  Edge Evidence: {dict(ev_cnt)} | Wall-Fit median residual={np.median(fit_res):.2f}cm", flush=True)

    # Save refined polygons & evidence-tagged edges
    gpd.GeoDataFrame(all_poly_recs, crs="EPSG:4548").to_file(OUT_DIR / "city_stage35_wall_snapped_polys.gpkg", driver="GPKG")
    gpd.GeoDataFrame(all_edge_recs, crs="EPSG:4548").to_file(OUT_DIR / "city_stage35_wall_snapped_edges.gpkg", driver="GPKG")

    # Visual zoom-in board on 4 dense multi-building / tiered blocks
    with Image.open(CITY_DOM_TIF) as im:
        rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])
    dom_x0, dom_y0, dom_res = 547900.0, 4937120.0, 0.20

    # Pick 4 dense multi-building blocks with high wall_fit_ratio
    block_scores = []
    for bi, idxs in enumerate(blocks, 1):
        if len(idxs) < 3:
            continue
        bp = [draft_polys[i] for i in idxs]
        area = sum(p.area for p in bp)
        block_scores.append((len(idxs) * 100 + area, bi, bp))
    block_scores.sort(reverse=True)
    picks = block_scores[:4]

    fig, axes = plt.subplots(len(picks), 2, figsize=(15, 4.4 * len(picks)), dpi=140)
    if len(picks) == 1:
        axes = [axes]
    gt_tree = STRtree(gt_polys)
    for row_i, (_, bi, bp) in enumerate(picks):
        bnds = unary_union(bp).bounds
        pad = 12.0
        wx0, wy0, wx1, wy1 = bnds[0] - pad, bnds[1] - pad, bnds[2] + pad, bnds[3] + pad
        c0 = max(0, int(round((wx0 - dom_x0) / dom_res)))
        c1 = min(rgb_su.shape[1], int(round((wx1 - dom_x0) / dom_res)))
        r0 = max(0, int(round((wy0 - dom_y0) / dom_res)))
        r1 = min(rgb_su.shape[0], int(round((wy1 - dom_y0) / dom_res)))
        crop = np.ascontiguousarray(rgb_su[r0:r1, c0:c1][::-1])
        ext = [dom_x0 + c0 * dom_res, dom_x0 + c1 * dom_res, dom_y0 + r0 * dom_res, dom_y0 + r1 * dom_res]

        roi_box = box(wx0, wy0, wx1, wy1)
        gt_sub = [gt_polys[int(j)] for j in gt_tree.query(roi_box)]
        ref_sub = [r for r in all_poly_recs if r["block_id"] == bi]
        edge_sub = [r for r in all_edge_recs if r["block_id"] == bi]

        # Left: Baseline Draft vs GT
        ax0 = axes[row_i][0]
        ax0.imshow(crop, extent=ext)
        for g in gt_sub:
            xs, ys = g.exterior.xy; ax0.plot(xs, ys, color="#ffe600", lw=1.4, ls="--")
        for p in bp:
            xs, ys = p.exterior.xy; ax0.plot(xs, ys, color="#00e5ff", lw=1.6)
        ax0.set_xlim(wx0, wx1); ax0.set_ylim(wy0, wy1); ax0.axis("off")
        ax0.set_title(f"Block #{bi} BEFORE: v8.1 Draft (Cyan) vs GT (Yellow Dash)", fontsize=10, fontweight="bold")

        # Right: Stage 3.5 Wall-Snapped Multi-Label (color-coded by evidence)
        ax1 = axes[row_i][1]
        ax1.imshow(crop, extent=ext)
        for g in gt_sub:
            xs, ys = g.exterior.xy; ax1.plot(xs, ys, color="#ffe600", lw=1.3, ls="--")
        for r in ref_sub:
            xs, ys = r["geometry"].exterior.xy
            ax1.fill(xs, ys, color="#00e676", alpha=0.14)
        ecol = {"WALL_FIT": "#00ff55", "DIRECT_WALL": "#00e5ff", "STEP_WALL_FIT": "#ff00ff", "PARTY_WALL": "#448aff", "EAVE_FALLBACK": "#ff9100"}
        for e in edge_sub:
            xs, ys = e["geometry"].xy
            ax1.plot(xs, ys, color=ecol.get(e["evidence_source"], "#ffffff"), lw=1.9)
        ax1.set_xlim(wx0, wx1); ax1.set_ylim(wy0, wy1); ax1.axis("off")
        ax1.set_title(f"Block #{bi} AFTER Stage 3.5: Green=WALL_FIT | Mag=STEP | Org=EAVE", fontsize=10, fontweight="bold")

    out_png = ART / "city_stage35_wall_snap_multilabel_qc.png"
    plt.suptitle(
        f"Stage 3.5 Full-Res OBJ Wall Fitting + Multi-Label Arrangement (City GT-ROI)\n"
        f"Main <=5cm: {m_edge_before['main']['pct_5cm']}% -> {m_edge_after['main']['pct_5cm']}% | "
        f"<=10cm: {m_edge_before['main']['pct_10cm']}% -> {m_edge_after['main']['pct_10cm']}% | "
        f"Overlap: {ov_before:.1f}m² -> {ov_after:.2f}m²",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"\n[Saved Visual QC] {out_png}", flush=True)


if __name__ == "__main__":
    main()
