#!/usr/bin/env python3
"""Direct Per-Building VLM QC + Dual-Side OBJ Facade Floor-Height CLI.

Examples:
  # City with dual-side OBJ textured facade + full LLM QC (qwen3-vl-plus):
  python scripts/run_vlm_review.py --scene city --roi-only --limit 50 --workers 10

  # Full City surveyed ROI (875 buildings, checkpoint-resumable via JSONL):
  python scripts/run_vlm_review.py --scene city --roi-only --workers 10
"""
from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import geopandas as gpd
import numpy as np
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from shapely.ops import unary_union
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR
from pipeline.obj_facade_renderer import ObjTileCache
from pipeline.qc_and_height import build_pillar_2d_fields
from pipeline.vlm_reviewer import VLMConfig, review_buildings_with_vlm
from scripts.run_city_qc_and_height import build_city_ground_dem

DESK = Path("/Users/daryl/Desktop")
STORE = REPO / "deliverables_v81"
CITY_OBJ_DIR = Path("/Users/daryl/Downloads/split/city/obj")
CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ = 549281.9636, 4939145.014, 5.134319477


def main() -> None:
    ap = argparse.ArgumentParser(description="Direct per-building VLM QC + OBJ facade window counting & floor height")
    ap.add_argument("--scene", choices=["city", "0825-1", "500-2"], default="city")
    ap.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (or env VLM_BASE_URL)")
    ap.add_argument("--api-key", default=None, help="API key (or env VLM_API_KEY / DASHSCOPE_API_KEY)")
    ap.add_argument("--model", default=None, help="Vision model name (or env VLM_MODEL, default qwen3-vl-plus)")
    ap.add_argument("--workers", type=int, default=10, help="Concurrent API workers")
    ap.add_argument("--limit", type=int, default=0, help="Only review first N buildings (0 = all)")
    ap.add_argument("--roi-only", action="store_true", help="For City, restrict to buildings inside surveyed GT ROI")
    ap.add_argument("--no-obj-facade", action="store_true", help="Disable OBJ facade rendering (DOM-only mode)")
    ap.add_argument("--dry-run", action="store_true", help="Render VLM input images locally without calling API")
    args = ap.parse_args()

    tile_cache = None
    if args.scene == "city":
        npz_p = CACHE_DIR / "pfn8d_signed_norm_city.npz"
        dom_p = Path("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif")
        dom_res = 0.20
        pred_p = DESK / "city_v81_joint_kippi.gpkg"
        gt_p = STORE / "city_gt.gpkg"
        crs = "EPSG:4548"
        out_gpkg = DESK / "city_v81_vlm_facade_reviewed.gpkg"
        ckpt = STORE / "vlm_facade_ckpt_city.jsonl"
        if (not args.no_obj_facade) and CITY_OBJ_DIR.exists():
            tile_cache = ObjTileCache(CITY_OBJ_DIR, CITY_OBJ_OX, CITY_OBJ_OY, CITY_OBJ_OZ, tile_size=200.0, max_tiles=10)
    elif args.scene == "0825-1":
        npz_p = CACHE_DIR / "pfn8d_signed_norm_0825-1.npz"
        dom_p = DESK / "0825-1_dom_0p1m.tif"
        dom_res = 0.10
        pred_p = DESK / "0825-1_v81_joint_kippi.gpkg"
        gt_p = DESK / "0825-1_gt.gpkg"
        crs = "EPSG:4543"
        out_gpkg = DESK / "0825-1_v81_vlm_reviewed.gpkg"
        ckpt = STORE / "vlm_facade_ckpt_0825.jsonl"
    else:
        npz_p = CACHE_DIR / "pfn8d_spt_5002_XWQ_027.npz"
        dom_p = Path("/Users/daryl/Downloads/500-2/DOM/XWQ_027.tif")
        dom_res = 0.20
        pred_p = DESK / "500-2_XWQ027_v81_finetuned_kippi.gpkg"
        gt_p = STORE / "500-2_XWQ027_gt.gpkg"
        crs = "EPSG:4548"
        out_gpkg = DESK / "500-2_XWQ027_v81_vlm_reviewed.gpkg"
        ckpt = STORE / "vlm_facade_ckpt_5002.jsonl"

    z = np.load(npz_p)
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    z_dem = build_city_ground_dem(x0, y0, H, W, res_m=0.20, dem_res=2.0) if args.scene == "city" else None
    fields = build_pillar_2d_fields(z["pil_feat"], z["pil_valid"], z["grid_idx"], x0=x0, y0=y0, res_m=0.20, z_ground=z_dem, z_ground_res=2.0)
    z.close()

    with Image.open(str(dom_p)) as im:
        rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])

    polys = [g for g in gpd.read_file(pred_p).geometry if g is not None and not g.is_empty and g.geom_type == "Polygon"]
    gt_polys = [
        p for g in gpd.read_file(gt_p).geometry if g is not None and not g.is_empty
        for p in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g])
        if p.geom_type == "Polygon" and p.area >= 4.0
    ]
    if args.roi_only and args.scene == "city":
        roi = unary_union(gt_polys).convex_hull.buffer(-5.0)
        polys = [p for p in polys if p.centroid.within(roi)]
    if args.limit > 0:
        polys = polys[: args.limit]

    cfg = VLMConfig.from_env(base_url=args.base_url, api_key=args.api_key, model=args.model, workers=args.workers)
    mode_str = "DOM+OBJ_FACADE(dual-side)" if tile_cache is not None else "DOM_ONLY"
    print(f"=== Direct VLM Review [{args.scene}] n={len(polys)} | mode={mode_str} | model={cfg.model} | dry_run={args.dry_run} ===", flush=True)

    dry_dir = (STORE / f"vlm_dryrun_{args.scene}") if args.dry_run else None
    records = review_buildings_with_vlm(
        polys, rgb_su, fields, cfg, checkpoint_jsonl=ckpt, dom_res_m=dom_res,
        tile_cache=tile_cache, dry_run_save_dir=dry_dir,
    )

    if args.dry_run:
        print(f"[Dry-Run Done] Rendered {len(polys)} inputs to {dry_dir}", flush=True)
        return

    gt_tree = STRtree(gt_polys)
    for p, rec in zip(polys, records):
        best_iou = 0.0
        for hi in gt_tree.query(p):
            g = gt_polys[int(hi)]
            iou = p.intersection(g).area / max(p.union(g).area, 1e-6)
            if iou > best_iou:
                best_iou = iou
        rec["gt_iou"] = round(best_iou, 3)

    gpd.GeoDataFrame(records, geometry=polys, crs=crs).to_file(out_gpkg, driver="GPKG")
    fh_vals = [r["floor_height_m"] for r in records if np.isfinite(r["floor_height_m"])]
    print(f"\n[Exported] {out_gpkg} ({len(records)} buildings, {crs})", flush=True)
    print("  qc_action   :", dict(Counter(r["qc_action"] for r in records)), flush=True)
    print("  geometry_qc :", dict(Counter(r["vlm_geom_qc"] for r in records)), flush=True)
    print("  is_building :", dict(Counter(r["vlm_is_building"] for r in records)), flush=True)
    print("  ground_att  :", dict(Counter(r["ground_attached"] for r in records)), flush=True)
    print("  attr_source :", dict(Counter(r["attr_source"] for r in records)), flush=True)
    print("  floors dist :", dict(sorted(Counter(r["floors"] for r in records).items())), flush=True)
    if fh_vals:
        print(f"  floor_height: median={np.median(fh_vals):.2f}m (p10={np.percentile(fh_vals,10):.2f}m, p90={np.percentile(fh_vals,90):.2f}m)", flush=True)


if __name__ == "__main__":
    main()
