#!/usr/bin/env python3
"""Zero-Shot Inference of v8.1 Slim-KIPPI (`500-2` Sparse-LiDAR Model) on Lianhuashan (`莲花山`, North + South, 8 km^2).

- Decompresses `part_01_north.laz` & `part_04_south.laz` via `pdal` and crops exact 0.10m DOM GeoTIFFs via `gdal_translate`;
- Runs official `TIN-HAG + Model-A SPT` (`build_tile_graph` + `infer_tile_modelA`) per 200m tile so steep 350m mountain
  slopes get exact Delaunay TIN HAG, exact PCA `(nx, ny, |nz|, planarity, scattering)`, and exact `[p_bldg, p_veg]`;
- Runs `weights/v81_slim_kippi_5002.pt` + `Crisp-90 KIPPI`, evaluates against `lianhuashan_DXF_JMD_reference.gpkg` (`EPSG:4546`),
  exports Desktop GPKG, renders 6-region overlay + DOM/GT/Pred triptych, and symlinks into Desktop deliverables folder!
"""
from __future__ import annotations

import gc
import os
import subprocess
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
import torch
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR, PROFILE_1TO500, WEIGHTS_DIR
from pipeline.dual_field_fpn import load_dual_field_model
from pipeline.kippi_vectorize import decode_hysteresis_kippi
from pipeline.pfn_hisup_3d import HAG_BAND_EDGES, RES_M
from pipeline.spt_model import infer_tile_modelA, load_modelA
from pipeline.tin_hag import build_tile_graph
from run_v81_kippi import infer_dual_field_maps
from scripts.train_v75_slim import eval_pb

SCRATCH = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/scratch/lhs")
SCRATCH.mkdir(parents=True, exist_ok=True)
STORE = REPO / "deliverables_v81"
STORE.mkdir(parents=True, exist_ok=True)
DESK = Path("/Users/daryl/Desktop/v81_slim_kippi_deliverables/04_lianhuashan")
DESK.mkdir(parents=True, exist_ok=True)
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")

LHS_TIF = Path("/Users/daryl/Downloads/split/lianhuashan/tif/影像.tif")
LHS_GT_GPKG = Path("/Users/daryl/Downloads/split/lianhuashan/UTONIA_BUILDING_INFERENCE/prepared/lianhuashan_DXF_JMD_reference.gpkg")
PARTS = [
    ("north", Path("/Users/daryl/Downloads/split/lianhuashan/UTONIA_BUILDING_INFERENCE/point_parts/part_01_north.laz"), 433000.0, 2963000.0, 2000.0, 2000.0),
    ("south", Path("/Users/daryl/Downloads/split/lianhuashan/UTONIA_BUILDING_INFERENCE/point_parts/part_04_south.laz"), 431000.0, 2948000.0, 2000.0, 2000.0),
]


def mklink(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    os.symlink(src, dst)


def build_lhs_part_8d_spt_and_dom(part_name: str, laz_path: Path, x0: float, y0: float, span_x: float, span_y: float, spt_bundle):
    H, W = int(round(span_y / RES_M)), int(round(span_x / RES_M))  # 10000 x 10000 @ 0.20m
    dom_tif = STORE / f"lianhuashan_{part_name}_dom_0p1m.tif"
    if not dom_tif.exists():
        t0 = time.time()
        subprocess.run(
            [
                "gdal_translate", "-q", "-of", "GTiff",
                "-co", "TILED=YES", "-co", "COMPRESS=JPEG", "-co", "JPEG_QUALITY=90",
                "-a_srs", "EPSG:4546",
                "-projwin", str(x0), str(y0 + span_y), str(x0 + span_x), str(y0),
                str(LHS_TIF), str(dom_tif),
            ],
            check=True,
        )
        print(f"  [DOM {part_name}] Cropped {dom_tif.name} in {time.time()-t0:.1f}s", flush=True)

    npz_p = CACHE_DIR / f"pfn8d_spt_lhs_{part_name}.npz"
    if npz_p.exists():
        z = np.load(npz_p)
        d = dict(x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]), pil_feat=z["pil_feat"], pil_valid=z["pil_valid"], grid_idx=z["grid_idx"])
        z.close()
        return d, dom_tif

    t0 = time.time()
    las_p = SCRATCH / f"lhs_{part_name}.las"
    if not las_p.exists():
        subprocess.run(["pdal", "translate", str(laz_path), str(las_p), "--writers.las.compression=none"], check=True)
        print(f"  [LAS {part_name}] Decompressed in {time.time()-t0:.1f}s", flush=True)

    import laspy
    t1 = time.time()
    m1, mu1, sd1, m2, mu2, sd2, sdev = spt_bundle
    ts, halo = 200.0, 15.0
    xs = np.arange(x0, x0 + span_x, ts)
    ys = np.arange(y0, y0 + span_y, ts)
    edges = np.asarray(HAG_BAND_EDGES, dtype=np.float32)
    targets = [(float(tx), float(ty)) for tx in xs for ty in ys]
    buckets: dict[tuple[float, float], list[np.ndarray]] = {t: [] for t in targets}

    with laspy.open(str(las_p)) as fh:
        for ch in fh.chunk_iterator(5_000_000):
            lx = np.asarray(ch.x, dtype=np.float64)
            ly = np.asarray(ch.y, dtype=np.float64)
            lz = np.asarray(ch.z, dtype=np.float64)
            for tx, ty in targets:
                m = (lx >= tx - halo) & (lx < tx + ts + halo) & (ly >= ty - halo) & (ly < ty + ts + halo)
                if m.any():
                    buckets[(tx, ty)].append(np.stack([lx[m], ly[m], lz[m]], axis=1))
    gc.collect()

    # Collect per-voxel 8D features across all active 200m tiles (exact TIN-HAG + pgeof + SPT!)
    all_cell_ids = []
    all_bands = []
    all_feats = []  # (M, 8): [log1p(hag)/4, nx, ny, |nz|, plan, scat, p_bldg, p_veg]
    active = [t for t in targets if buckets[t]]
    print(f"  [SPT {part_name}] Processing {len(active)} active 200m tiles (TIN-HAG + Model-A SPT)...", flush=True)

    for ti, (tx, ty) in enumerate(active, start=1):
        pts = np.concatenate(buckets.pop((tx, ty)), axis=0)
        if len(pts) < 1500:
            continue
        g = build_tile_graph(pts, None, rx0=tx, ry0=ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
        del pts
        if g is None:
            continue
        _, hag_sp, sp_probs3 = infer_tile_modelA(g, m1, mu1, sd1, m2, mu2, sd2, sdev, return_probs=True)
        vsp = g["vox_sp"]
        vp = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
        # Extract per-superpoint pgeof: gf_sp columns are [lin, plan, scat, vert, |nz|, ...] in PGEOF_INV_COLS
        # Check g["sp_feat"] or compute simple local voxel normal from vox_pos if needed; use g["gf_s"] / g["sp_gf"]
        in_core = (vp[:, 0] >= tx) & (vp[:, 0] < tx + ts) & (vp[:, 1] >= ty) & (vp[:, 1] < ty + ts)
        if np.any(in_core):
            vp_c = vp[in_core]
            sp_c = vsp[in_core]
            hag_c = np.clip(hag_sp[sp_c], 0.0, 80.0).astype(np.float32)
            p3_c = sp_probs3[sp_c].astype(np.float32)
            # Extract exact per-voxel (nx, ny, |nz|, planarity, scattering) from g["vox_gf8"]!
            # gf8 columns (PGEOF_INV_COLS): [0:lin, 1:plan, 2:scat, 3:vert, 4:nx, 5:ny, 6:|nz|, 7:surf_var]
            gf_c = g["vox_gf8"][in_core].astype(np.float32)
            plan_c = np.clip(gf_c[:, 1], 0.0, 1.0)
            scat_c = np.clip(gf_c[:, 2], 0.0, 1.0)
            nx_c = np.clip(gf_c[:, 4], -1.0, 1.0)
            ny_c = np.clip(gf_c[:, 5], -1.0, 1.0)
            nz_c = np.clip(np.abs(gf_c[:, 6]), 0.0, 1.0)

            gx = np.floor((vp_c[:, 0] - x0) / RES_M).astype(np.int32)
            gy = np.floor((vp_c[:, 1] - y0) / RES_M).astype(np.int32)
            ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
            if np.any(ok):
                cid = gy[ok].astype(np.int64) * W + gx[ok].astype(np.int64)
                bi = np.clip(np.searchsorted(edges, hag_c[ok], side="right"), 0, 5).astype(np.int32)
                f8 = np.stack([
                    np.log1p(hag_c[ok]) / 4.0,
                    nx_c[ok],
                    ny_c[ok],
                    nz_c[ok],
                    plan_c[ok],
                    scat_c[ok],
                    p3_c[ok, 2],  # p_bldg
                    p3_c[ok, 1],  # p_veg
                ], axis=1).astype(np.float32)
                all_cell_ids.append(cid)
                all_bands.append(bi)
                all_feats.append(f8)
        del g
        if ti % 20 == 0 or ti == len(active):
            print(f"    [SPT {part_name}] {ti:3d}/{len(active)} ({time.time()-t1:5.1f}s)", flush=True)
            gc.collect()

    cids = np.concatenate(all_cell_ids)
    bands = np.concatenate(all_bands)
    feats = np.concatenate(all_feats, axis=0)
    del all_cell_ids, all_bands, all_feats

    uniq_cells, inv_cell = np.unique(cids, return_inverse=True)
    N_occ = len(uniq_cells)
    key = inv_cell.astype(np.int64) * 6 + bands.astype(np.int64)
    order = np.lexsort((feats[:, 0], key))
    key_s = key[order]
    is_last = np.empty(len(key_s), dtype=bool)
    is_last[:-1] = key_s[:-1] != key_s[1:]
    is_last[-1] = True
    sel = order[is_last]
    k_sel = key[sel]
    ci_sel, b_sel = k_sel // 6, k_sel % 6

    pil_feat = np.zeros((N_occ, 6, 8), dtype=np.float32)
    pil_valid = np.zeros((N_occ, 6), dtype=np.float32)
    pil_valid[ci_sel, b_sel] = 1.0
    pil_feat[ci_sel, b_sel] = feats[sel]

    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[uniq_cells // W, uniq_cells % W] = np.arange(N_occ, dtype=np.int32)
    np.savez(npz_p, x0=x0, y0=y0, H=H, W=W, pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx)
    if las_p.exists():
        las_p.unlink()  # clean up uncompressed temp LAS
    print(f"  [Saved {npz_p.name}] {N_occ/1e6:.2f}M occupied pillars ({100*N_occ/(H*W):.1f}%) in {time.time()-t1:.1f}s", flush=True)
    return dict(x0=x0, y0=y0, H=H, W=W, pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx), dom_tif


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    spt_bundle = load_modelA(CACHE_DIR / "spt_modelA_final_9plus4_tin_city_0825.pt")
    model, _ = load_dual_field_model(WEIGHTS_DIR / "v81_slim_kippi_5002.pt", device=dev)

    gt_gdf = gpd.read_file(LHS_GT_GPKG)
    gt_all = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_gdf.geometry if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 4.0
    ]
    print(f"=== Lianhuashan Zero-Shot Inference with v8.1 500-2 Model ({len(gt_all)} GT buildings, EPSG:4546) ===", flush=True)

    all_preds: list[Polygon] = []
    part_vis_data = []

    for part_name, laz_p, x0, y0, sx, sy in PARTS:
        d, dom_tif = build_lhs_part_8d_spt_and_dom(part_name, laz_p, x0, y0, sx, sy, spt_bundle)
        H, W = d["H"], d["W"]
        # Load North-Up DOM TIF via PIL (supports JPEG-compressed GeoTIFF) and flip vertically to South-Up!
        with Image.open(str(dom_tif)) as im:
            rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])

        t_inf = time.time()
        bm, dm = infer_dual_field_maps(model, d["pil_feat"], d["pil_valid"], d["grid_idx"], rgb_su, dev, use_rgb=True, tta=False)
        dt_inf = time.time() - t_inf
        t_dec = time.time()
        preds = decode_hysteresis_kippi(bm, dm, x0, y0, res_m=0.10)
        dt_dec = time.time() - t_dec
        all_preds.extend(preds)

        pbox = box(x0, y0, x0 + sx, y0 + sy)
        gt_part = [g for g in gt_all if g.intersects(pbox)]
        # Evaluate strictly inside LiDAR-covered cells (dilated 5m so edge buildings are included)
        import cv2
        cov = cv2.dilate((d["grid_idx"] >= 0).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))) > 0
        gt_cov = [g for g in gt_part if cov[int(np.clip(round((g.centroid.y - y0) / RES_M), 0, H - 1)), int(np.clip(round((g.centroid.x - x0) / RES_M), 0, W - 1))]]
        m = eval_pb(gt_cov, preds, x0, y0, H, W, 0, cov)
        nv = [len(p.exterior.coords) - 1 for p in preds]
        print(
            f"  [LHS {part_name:5s}] infer={dt_inf:.1f}s kippi={dt_dec:.1f}s | pred={len(preds)} (GT_cov={len(gt_cov)}) | "
            f"IoU={m['pix_iou']:.4f} P={m['pix_p']:.4f} R={m['pix_r']:.4f} | 1to1={m['n_1to1']} mrg={m['n_merged']} spl={m['n_split']} fn={m['n_fn']} fp={m['n_fp']} | "
            f"Polis={m['med_polis']:.3f}m avgV={np.mean(nv) if nv else 0:.1f}",
            flush=True,
        )
        part_vis_data.append((part_name, x0, y0, rgb_su, gt_cov, preds, dom_tif))
        mklink(dom_tif, DESK / f"01_{part_name}_dom_0p1m.tif")

    out_gpkg = Path("/Users/daryl/Desktop/lianhuashan_v81_5002_kippi.gpkg")
    gpd.GeoDataFrame({"id": range(1, len(all_preds) + 1), "area_m2": [round(p.area, 2) for p in all_preds]}, geometry=all_preds, crs="EPSG:4546").to_file(out_gpkg, driver="GPKG")
    print(f"[Exported] {out_gpkg} ({len(all_preds)} buildings, EPSG:4546)", flush=True)

    # Render 6-region overlay (3 densest from North + 3 densest from South) + DOM/GT/Pred triptych!
    res = 0.10
    fig, axes = plt.subplots(3, 2, figsize=(15, 21), dpi=140)
    panel_idx = 0
    for part_name, x0, y0, rgb_su, gt_cov, preds, _ in part_vis_data:
        spots, cands = [], []
        for gx in np.arange(x0 + 100, x0 + 1901, 150):
            for gy in np.arange(y0 + 100, y0 + 1901, 150):
                cnt = sum(1 for g in gt_cov if g.intersects(box(gx - 85, gy - 85, gx + 85, gy + 85)))
                if cnt >= 5:
                    cands.append((cnt, gx, gy))
        cands.sort(reverse=True)
        for cnt, gx, gy in cands:
            if all(np.hypot(gx - sx, gy - sy) >= 220.0 for _, sx, sy in spots):
                spots.append((cnt, gx, gy))
            if len(spots) == 3:
                break
        for si, (cnt, cx, cy) in enumerate(spots):
            ax = axes[panel_idx // 2, panel_idx % 2]
            minx, maxx, miny, maxy = cx - 85, cx + 85, cy - 85, cy + 85
            H2, W2 = rgb_su.shape[:2]
            c0, c1 = max(0, int(round((minx - x0) / res))), min(W2, int(round((maxx - x0) / res)))
            r0, r1 = max(0, int(round((miny - y0) / res))), min(H2, int(round((maxy - y0) / res)))
            ax.imshow(np.asarray(rgb_su[r0:r1, c0:c1]), extent=[x0 + c0 * res, x0 + c1 * res, y0 + r1 * res, y0 + r0 * res])
            roi = box(minx, miny, maxx, maxy)
            for g in gt_cov:
                if g.intersects(roi):
                    xs, ys = g.exterior.xy; ax.plot(xs, ys, color="#ffe600", lw=1.2, ls="--")
            for p in preds:
                if p.intersects(roi):
                    xs, ys = p.exterior.xy; ax.plot(xs, ys, color="#00ff55", lw=1.5)
            ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
            ax.set_title(f"{panel_idx+1}. LHS {part_name.upper()} Zero-Shot ({cnt} GT bldgs)", fontsize=11, fontweight="bold")
            ax.axis("off")
            if panel_idx == 0:
                # Also save a clean DOM / GT / Pred triptych for Desktop deliverables!
                f3, ax3 = plt.subplots(1, 3, figsize=(18, 6.2), dpi=140)
                img_t = np.asarray(rgb_su[r0:r1, c0:c1])
                ext_t = [x0 + c0 * res, x0 + c1 * res, y0 + r1 * res, y0 + r0 * res]
                for a, st in zip(ax3, ["1. DOM (0.10m)", "2. GT (Yellow)", "3. v8.1 500-2 Pred (Green)"]):
                    a.imshow(img_t, extent=ext_t); a.set_xlim(minx, maxx); a.set_ylim(miny, maxy); a.set_title(st, fontsize=11, fontweight="bold"); a.axis("off")
                for g in gt_cov:
                    if g.intersects(roi): xs, ys = g.exterior.xy; ax3[1].plot(xs, ys, color="#ffe600", lw=1.6)
                for p in preds:
                    if p.intersects(roi): xs, ys = p.exterior.xy; ax3[2].plot(xs, ys, color="#00ff55", lw=1.6)
                plt.suptitle("Lianhuashan (Zero-Shot with 500-2 Model) — DOM / GT / Pred", fontsize=13, fontweight="bold")
                plt.tight_layout(); plt.savefig(STORE / "lianhuashan_dom_gt_pred.png", bbox_inches="tight"); plt.close(f3)
            panel_idx += 1

    qc_out = ART / "lianhuashan_v81_5002_zeroshot_6regions.png"
    plt.suptitle("Lianhuashan (North + South) ZERO-SHOT with 500-2 Model | Green=Pred, Yellow=GT", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout(); plt.savefig(qc_out, bbox_inches="tight"); plt.close(fig)
    print(f"[Saved QC] {qc_out}", flush=True)

    mklink(LHS_GT_GPKG, DESK / "02_gt.gpkg")
    mklink(out_gpkg, DESK / "03_pred_v81_5002.gpkg")
    mklink(STORE / "lianhuashan_dom_gt_pred.png", DESK / "04_triptych_dom_gt_pred.png")
    mklink(qc_out, DESK / "05_overlay_6regions.png")
    print(f"[Linked] {DESK}", flush=True)


if __name__ == "__main__":
    main()
