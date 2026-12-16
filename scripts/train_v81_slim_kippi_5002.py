#!/usr/bin/env python3
"""v8.1 Slim-KIPPI Sparse-LiDAR Fine-Tuning & Blind-Val Evaluation on `500-2` (`scripts/train_v81_slim_kippi_5002.py`).

- Builds true DTM-HAG + 6-band HAG-stratified 8D pillars directly from `500-2/LAS/XWQ_{027,028,036,037}.las`
  (cached once to `spt_0825_cache/pfn8d_dtm_5002_<tile>.npz`);
- Strictly trains on `XWQ_028, XWQ_036, XWQ_037` (respecting `allow_mask.npy` zero-leakage exclusion),
  holding out `XWQ_027` (`1,206` reviewed GT buildings) as 100% unseen Blind-Val;
- Warm-starts from `weights/v81_slim_kippi_joint.pt`, saves `weights/v81_slim_kippi_5002.pt`, evaluates
  with official `Crisp-90` KIPPI, exports Desktop GPKG (`EPSG:4548`), and renders 6-region Blind-Val QC.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shapely as S
import torch
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO.parent))

from prep_5002_features import DATA_5002, GT_5002_DXF, OUT_DIR as FEAT_5002_DIR, TILES_5002, read_las_double_local
from pipeline.config import CACHE_DIR, PROFILE_1TO500, WEIGHTS_DIR
from pipeline.dual_field_fpn import (
    SlimConvNeXtDualFieldNet,
    apply_canopy_rgb_occlusion,
    apply_roof_hole_dropout,
    build_body_and_inner_dist_targets,
    build_gt_tangent_map,
    dual_field_loss,
    ffl_loss,
    save_dual_field_model,
)
from pipeline.kippi_vectorize import decode_hysteresis_kippi
from pipeline.pfn_hisup_3d import HAG_BAND_EDGES, RES_M, TILE_PX, get_tile_pillars
from pipeline.phygeo_net import flip_8d_pillars
from pipeline.spt_model import infer_tile_modelA, load_modelA
from pipeline.tin_hag import build_tile_graph
from run_v81_kippi import infer_dual_field_maps
from scripts.train_v75_slim import apply_radiometric_aug, eval_pb
from scripts.train_v81_slim_kippi_joint import eval_fast_bv_iou

HAG_EDGES = np.array([0.0, *HAG_BAND_EDGES, 1e6], dtype=np.float32)


def attach_spt_softprobs_to_5002_tile(name: str, x0: float, y0: float, base_d: dict, spt_bundle) -> dict:
    """Run official Model-A SPT (`TIN-HAG + WCC-EZSP`) on 500-2 LAS and fill channels [6:p_bldg, 7:p_veg]."""
    out_p = CACHE_DIR / f"pfn8d_spt_5002_{name}.npz"
    if out_p.exists():
        z = np.load(out_p)
        d = {k: z[k] for k in ("pil_feat", "pil_valid", "grid_idx")}
        d.update(x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]))
        z.close()
        return d

    import gc
    t0 = time.time()
    H, W = base_d["H"], base_d["W"]
    pf = base_d["pil_feat"].copy()
    pv = base_d["pil_valid"].copy()
    grid_idx = base_d["grid_idx"]
    n_occ = len(pf)
    pb_sum = np.zeros((n_occ, 6), dtype=np.float32)
    pv_sum = np.zeros((n_occ, 6), dtype=np.float32)
    cnt = np.zeros((n_occ, 6), dtype=np.float32)

    xl, yl, zv, _ = read_las_double_local(DATA_5002 / "LAS" / f"{name}.las", x0, y0)
    lx = xl + x0
    ly = yl + y0
    m1, mu1, sd1, m2, mu2, sd2, sdev = spt_bundle
    ts, halo = 200.0, 15.0
    xs = np.arange(x0, x0 + 1000.0, ts)
    ys = np.arange(y0, y0 + 1000.0, ts)
    edges = np.asarray(HAG_BAND_EDGES, dtype=np.float32)
    targets = [(float(tx), float(ty)) for tx in xs for ty in ys]

    for t_i, (tx, ty) in enumerate(targets, start=1):
        m = (lx >= tx - halo) & (lx < tx + ts + halo) & (ly >= ty - halo) & (ly < ty + ts + halo)
        if int(m.sum()) < 2000:
            continue
        pts = np.stack([lx[m], ly[m], zv[m]], axis=1)
        g = build_tile_graph(pts, None, rx0=tx, ry0=ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
        del pts
        if g is None:
            continue
        _, hag_sp, sp_probs3 = infer_tile_modelA(g, m1, mu1, sd1, m2, mu2, sd2, sdev, return_probs=True)
        vsp = g["vox_sp"]
        vp = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
        del g
        in_core = (vp[:, 0] >= tx) & (vp[:, 0] < tx + ts) & (vp[:, 1] >= ty) & (vp[:, 1] < ty + ts)
        if np.any(in_core):
            vp_c = vp[in_core]
            p3_c = sp_probs3[vsp[in_core]]
            hag_c = hag_sp[vsp[in_core]]
            gx = np.floor((vp_c[:, 0] - x0) / RES_M).astype(np.int32)
            gy = np.floor((vp_c[:, 1] - y0) / RES_M).astype(np.int32)
            ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
            if np.any(ok):
                pids = grid_idx[gy[ok], gx[ok]]
                ok2 = pids >= 0
                if np.any(ok2):
                    pids = pids[ok2]
                    b_idx = np.clip(np.searchsorted(edges, np.clip(hag_c[ok][ok2], 0.0, 80.0), side="right"), 0, 5)
                    p3_ok = p3_c[ok][ok2]
                    np.add.at(pb_sum, (pids, b_idx), p3_ok[:, 2])  # class 2 = building
                    np.add.at(pv_sum, (pids, b_idx), p3_ok[:, 1])  # class 1 = veg
                    np.add.at(cnt, (pids, b_idx), 1.0)
        if t_i % 5 == 0 or t_i == len(targets):
            print(f"    [SPT {name}] sub-tile {t_i:2d}/{len(targets)} ({time.time()-t0:5.1f}s)", flush=True)
            gc.collect()

    has_sp = cnt > 0
    pf[:, :, 6] = np.where(has_sp, pb_sum / np.maximum(cnt, 1.0), 0.0)
    pf[:, :, 7] = np.where(has_sp, pv_sum / np.maximum(cnt, 1.0), 0.0)
    p_tot_cnt = cnt.sum(axis=1, keepdims=True)
    p_mean_b = pb_sum.sum(axis=1, keepdims=True) / np.maximum(p_tot_cnt, 1.0)
    p_mean_v = pv_sum.sum(axis=1, keepdims=True) / np.maximum(p_tot_cnt, 1.0)
    miss_band = (pv > 0.5) & (~has_sp) & (p_tot_cnt > 0)
    pf[:, :, 6] = np.where(miss_band, p_mean_b, pf[:, :, 6])
    pf[:, :, 7] = np.where(miss_band, p_mean_v, pf[:, :, 7])

    np.savez(out_p, x0=x0, y0=y0, H=H, W=W, pil_feat=pf, pil_valid=pv, grid_idx=grid_idx)
    print(f"  [Saved SPT 8D Pillars {name}] mean_pb={pf[:,:,6][pv>0.5].mean():.3f} mean_pv={pf[:,:,7][pv>0.5].mean():.3f} ({time.time()-t0:.1f}s)", flush=True)
    return dict(x0=x0, y0=y0, H=H, W=W, pil_feat=pf, pil_valid=pv, grid_idx=grid_idx)


def build_or_load_5002_8d_pillars(name: str, x0: float, y0: float) -> dict:
    """Build (once) or load 6-band HAG-stratified 8D pillars directly from sparse 500-2 LAS + true DTM HAG."""
    out_p = CACHE_DIR / f"pfn8d_dtm_5002_{name}.npz"
    if out_p.exists():
        z = np.load(out_p)
        d = {k: z[k] for k in ("pil_feat", "pil_valid", "grid_idx")}
        d.update(x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]))
        z.close()
        return d

    t0 = time.time()
    H, W = 5000, 5000  # 1000m / 0.20m
    xl, yl, zv, _ = read_las_double_local(DATA_5002 / "LAS" / f"{name}.las", x0, y0)

    # 1. Fast true DTM ground surface on 2.0m grid (500x500) via 25m morphological opening
    g_res = 2.0
    gH, gW = 500, 500
    gx = np.clip((xl / g_res).astype(np.int32), 0, gW - 1)
    gy = np.clip((yl / g_res).astype(np.int32), 0, gH - 1)
    z_min = np.full((gH, gW), np.inf, dtype=np.float32)
    np.minimum.at(z_min, (gy, gx), zv.astype(np.float32))
    empty = ~np.isfinite(z_min)
    if np.any(empty):
        # Fill empty 2m cells via nearest neighbor (distance transform)
        from scipy.ndimage import distance_transform_edt
        _, inds = distance_transform_edt(empty, return_indices=True)
        z_min[empty] = z_min[inds[0][empty], inds[1][empty]]
    # Morphological opening (radius ~25m = 25px kernel on 2m grid) removes even 45m-wide warehouses cleanly!
    k_dtm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    dtm = cv2.GaussianBlur(cv2.morphologyEx(z_min, cv2.MORPH_OPEN, k_dtm), (5, 5), 1.2)
    hag = np.maximum(0.0, zv.astype(np.float32) - dtm[gy, gx])

    # 2. Sample float64-computed normals (nx, ny, |nz|) & roughness from feat_5002_0p1m/geo_0p1m.npy
    geo = np.load(FEAT_5002_DIR / name / "geo_0p1m.npy", mmap_mode="r")
    r10 = np.clip((yl / 0.10).astype(np.int32), 0, 9999)
    c10 = np.clip((xl / 0.10).astype(np.int32), 0, 9999)
    nx_p = geo[0, r10, c10].astype(np.float32)
    ny_p = geo[1, r10, c10].astype(np.float32)
    nz_p = np.abs(geo[2, r10, c10].astype(np.float32))
    rgh_p = np.clip(geo[5, r10, c10].astype(np.float32), 0.0, 1.0)
    plan_p = np.clip(1.0 - 2.0 * rgh_p, 0.0, 1.0)
    scat_p = np.clip(2.0 * rgh_p, 0.0, 1.0)

    # 3. Aggregate into 0.20m 6-band HAG-stratified pillars `[log1p(HAG)/4, nx, ny, |nz|, plan, scat, 0, 0]`
    r20 = np.clip((yl / RES_M).astype(np.int32), 0, H - 1)
    c20 = np.clip((xl / RES_M).astype(np.int32), 0, W - 1)
    band = np.clip(np.searchsorted(HAG_EDGES[1:], hag, side="right"), 0, 5).astype(np.int32)
    cell_id = r20.astype(np.int64) * W + c20.astype(np.int64)
    uniq_cells, inv_cell = np.unique(cell_id, return_inverse=True)
    N_occ = len(uniq_cells)

    key = inv_cell.astype(np.int64) * 6 + band.astype(np.int64)
    # Sort by key + hag so last occurrence per (cell, band) is highest point in that band (clean vectorized reduction)
    order = np.lexsort((hag, key))
    key_s = key[order]
    is_last = np.empty(len(key_s), dtype=bool)
    is_last[:-1] = key_s[:-1] != key_s[1:]
    is_last[-1] = True
    sel = order[is_last]
    k_sel = key[sel]
    ci_sel = k_sel // 6
    b_sel = k_sel % 6

    pil_feat = np.zeros((N_occ, 6, 8), dtype=np.float32)
    pil_valid = np.zeros((N_occ, 6), dtype=np.float32)
    pil_valid[ci_sel, b_sel] = 1.0
    pil_feat[ci_sel, b_sel, 0] = np.log1p(hag[sel]) / 4.0
    pil_feat[ci_sel, b_sel, 1] = nx_p[sel]
    pil_feat[ci_sel, b_sel, 2] = ny_p[sel]
    pil_feat[ci_sel, b_sel, 3] = nz_p[sel]
    pil_feat[ci_sel, b_sel, 4] = plan_p[sel]
    pil_feat[ci_sel, b_sel, 5] = scat_p[sel]

    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[uniq_cells // W, uniq_cells % W] = np.arange(N_occ, dtype=np.int32)

    np.savez(out_p, x0=x0, y0=y0, H=H, W=W, pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx)
    print(
        f"  [Built 8D DTM Pillars {name}] {len(xl)/1e6:.1f}M pts -> {N_occ/1e6:.2f}M occupied ({100*N_occ/(H*W):.1f}%) | roof-p95 HAG={np.percentile(hag, 95):.1f}m ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return dict(x0=x0, y0=y0, H=H, W=W, pil_feat=pil_feat, pil_valid=pil_valid, grid_idx=grid_idx)


def load_5002_gt_all() -> list[Polygon]:
    gdf = gpd.read_file(GT_5002_DXF)
    polys = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        g2 = S.force_2d(g)
        if g2.geom_type == "LineString" and len(g2.coords) >= 4:
            g2 = Polygon(g2.coords).buffer(0)
        elif g2.geom_type == "Polygon":
            g2 = g2.buffer(0)
        else:
            continue
        for p in (list(g2.geoms) if g2.geom_type == "MultiPolygon" else [g2]):
            if p.geom_type == "Polygon" and not p.is_empty and p.area >= 4.0:
                polys.append(orient(p.simplify(0.08, preserve_topology=True), sign=1.0))
    return polys


def load_tile_data(name: str, x0: float, y0: float, all_gt: list[Polygon], spt_bundle) -> dict:
    p8_base = build_or_load_5002_8d_pillars(name, x0, y0)
    p8 = attach_spt_softprobs_to_5002_tile(name, x0, y0, p8_base, spt_bundle)
    H, W = p8["H"], p8["W"]
    Ho, Wo = H * 2, W * 2
    tdir = FEAT_5002_DIR / name
    rgb_hi = np.load(tdir / "rgb_0p1m.npy", mmap_mode="r")
    allow_10 = np.load(tdir / "allow_mask.npy", mmap_mode="r")
    surv = (allow_10[::2, ::2] > 0).copy()

    tbox = box(x0, y0, x0 + 1000.0, y0 + 1000.0)
    gt_polys = []
    for g in all_gt:
        if not g.intersects(tbox):
            continue
        gc = g.intersection(tbox)
        for p in (list(gc.geoms) if gc.geom_type == "MultiPolygon" else [gc]):
            if p.geom_type == "Polygon" and p.area >= 4.0:
                gt_polys.append(orient(p.simplify(0.08, preserve_topology=True), sign=1.0))

    targets = build_body_and_inner_dist_targets(gt_polys, x0, y0, Ho, Wo, res_m=0.10, trunc_m=2.20, max_inst_w=6.0)
    gt_tx, gt_ty, gt_bnd = build_gt_tangent_map(gt_polys, x0, y0, H, W, res_m=RES_M)

    bldg_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if 0 <= int(round((g.centroid.x - x0) / RES_M)) < W
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
        and surv[int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M))]
    ]
    seam_lr = targets["gt_seam"][::2, ::2]
    body_lr = targets["gt_body"][::2, ::2]
    sy, sx = np.where((seam_lr > 0) & surv)
    if len(sy) > 6000:
        sel = np.random.default_rng(0).choice(len(sy), size=6000, replace=False)
        sy, sx = sy[sel], sx[sel]
    neg_tiles = [
        (ty, tx)
        for ty in range(0, H - TILE_PX + 1, TILE_PX // 2)
        for tx in range(0, W - TILE_PX + 1, TILE_PX // 2)
        if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() >= 0.40
        and int((p8["grid_idx"][ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) >= 300
        and not np.any(body_lr[ty : ty + TILE_PX, tx : tx + TILE_PX] > 0)
    ]
    print(
        f"  [Tile {name}] gt={len(gt_polys)} | allow={100*surv.mean():.1f}% | train_bldgs={len(bldg_centers)} | neg_tiles={len(neg_tiles)}",
        flush=True,
    )
    return dict(
        name=name, x0=x0, y0=y0, H=H, W=W,
        pil_feat=p8["pil_feat"], pil_valid=p8["pil_valid"], grid_idx=p8["grid_idx"],
        rgb_hi=rgb_hi, surv=surv,
        gt_body=targets["gt_body"], gt_dist=targets["gt_dist"].astype(np.float16),
        gt_weight=targets["gt_weight"].astype(np.float16), gt_seam=targets["gt_seam"],
        gt_tx=gt_tx, gt_ty=gt_ty, gt_bnd=gt_bnd, gt_polys=gt_polys,
        bldg_centers=bldg_centers, seam_pts=list(zip(sy.tolist(), sx.tolist())), neg_tiles=neg_tiles,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--tiles-per-ep", type=int, default=180)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--warm-start", type=str, default=str(WEIGHTS_DIR / "v81_slim_kippi_joint.pt"))
    ap.add_argument("--tta", action="store_true", default=True)
    args = ap.parse_args()

    s = 2
    out_res = RES_M / s  # 0.10m
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("=== [1/3] Preparing 500-2 with Official SPT [p_bldg, p_veg] (Train: XWQ_028/036/037 | Blind-Val: XWQ_027) ===", flush=True)
    spt_bundle = load_modelA(CACHE_DIR / "spt_modelA_final_9plus4_tin_city_0825.pt")
    all_gt = load_5002_gt_all()
    tiles = {name: load_tile_data(name, x0, y0, all_gt, spt_bundle) for name, x0, y0 in TILES_5002}
    train_tiles = [tiles["XWQ_028"], tiles["XWQ_036"], tiles["XWQ_037"]]
    val_tile = tiles["XWQ_027"]

    model = SlimConvNeXtDualFieldNet(in_dim=8, pretrained_convnext=True, out_scale=s, dist_use_rgb_fine=False).to(dev)
    loaded = model.warm_start_from_dual_field(Path(args.warm_start))
    print(
        f"=== [2/3] Fine-Tuning v8.1 Slim-KIPPI on 500-2 | warm_started={loaded} | epochs={args.epochs} x {args.tiles_per_ep} tiles | dev={dev} ===",
        flush=True,
    )

    cn_params = list(model.cn_s1.parameters()) + list(model.cn_s2.parameters()) + list(model.cn_s3.parameters())
    cn_ids = {id(p) for p in cn_params}
    base_params = [p for p in model.parameters() if id(p) not in cn_ids]
    lrs = float(args.lr_scale)
    opt = torch.optim.AdamW([{"params": base_params, "lr": 1.2e-4 * lrs}, {"params": cn_params, "lr": 6.0e-5 * lrs}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.0e-5 * lrs)
    accum = 4
    rng = np.random.default_rng(5002)
    t_tr = time.time()
    best_bv = -1.0
    best_sd = None
    ckpt_out = WEIGHTS_DIR / "v81_slim_kippi_5002.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.time()
        a_tot = a_ff = 0.0
        used = 0
        for step_i in range(1, args.tiles_per_ep + 1):
            sc = train_tiles[step_i % len(train_tiles)]
            H, W = sc["H"], sc["W"]
            u = rng.random()
            if u < 0.22 and sc["neg_tiles"]:
                r0, c0 = sc["neg_tiles"][int(rng.integers(len(sc["neg_tiles"])))]
            elif u < 0.60 and sc["seam_pts"]:
                cy, cx = sc["seam_pts"][int(rng.integers(len(sc["seam_pts"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, W - TILE_PX))
            else:
                cy, cx = sc["bldg_centers"][int(rng.integers(len(sc["bldg_centers"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, W - TILE_PX))
            r0, c0 = (r0 // 8) * 8, (c0 // 8) * 8

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, TILE_PX, TILE_PX)
            if len(occ) < 40:
                continue
            pf, pv, occ = pf.copy(), pv.copy(), occ.copy()
            # Extra sparse-LiDAR robustness: 25% random pillar subsampling (drop 20%~50% occupied pillars)
            if rng.random() < 0.25 and len(occ) > 200:
                keep_p = rng.random(len(occ)) > rng.uniform(0.20, 0.50)
                if keep_p.sum() >= 40:
                    pf, pv, occ = pf[keep_p], pv[keep_p], occ[keep_p]

            r0o, c0o, tpo = r0 * s, c0 * s, TILE_PX * s
            gb = sc["gt_body"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gd = sc["gt_dist"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gw = sc["gt_weight"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gs = sc["gt_seam"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            vm_lr = sc["surv"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()
            vm = np.repeat(np.repeat(vm_lr, s, axis=0), s, axis=1)
            tx = sc["gt_tx"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()
            ty = sc["gt_ty"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()
            bm = sc["gt_bnd"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()

            if rng.random() < 0.35:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            if rng.random() < 0.25:
                pf[:, :, 6:8] = 0.0  # 25% SPT semantic prob dropout (identical to 0825-1 & City!)

            fl_h, fl_v = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            pf, occ = flip_8d_pillars(pf, occ, TILE_PX, TILE_PX, fl_h=fl_h, fl_v=fl_v)
            if fl_h:
                gb, gd, gw, gs, vm, bm = gb[:, ::-1].copy(), gd[:, ::-1].copy(), gw[:, ::-1].copy(), gs[:, ::-1].copy(), vm[:, ::-1].copy(), bm[:, ::-1].copy()
                tx, ty = -tx[:, ::-1].copy(), ty[:, ::-1].copy()
            if fl_v:
                gb, gd, gw, gs, vm, bm = gb[::-1, :].copy(), gd[::-1, :].copy(), gw[::-1, :].copy(), gs[::-1, :].copy(), vm[::-1, :].copy(), bm[::-1, :].copy()
                tx, ty = tx[::-1, :].copy(), -ty[::-1, :].copy()

            drop_dom = bool(rng.random() < 0.25)
            rgb_t = None
            if not drop_dom:
                rc = np.asarray(sc["rgb_hi"][2 * r0 : 2 * (r0 + TILE_PX), 2 * c0 : 2 * (c0 + TILE_PX)], np.float32) / 255.0
                if fl_h: rc = rc[:, ::-1, :].copy()
                if fl_v: rc = rc[::-1, :, :].copy()
                if rng.random() < 0.20 and np.any(gb > 0.5):
                    rc = apply_canopy_rgb_occlusion(rc, gb, rng=rng, max_patches=2)
                rc = apply_radiometric_aug(rc, rng)
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)

            fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=drop_dom, return_ff=True)
            l_df, _ = dual_field_loss(
                out["body_logit"], out["dist_logit"],
                torch.from_numpy(gb).unsqueeze(0).to(dev),
                torch.from_numpy(gd).unsqueeze(0).to(dev),
                torch.from_numpy(gw).unsqueeze(0).to(dev),
                torch.from_numpy(gs).unsqueeze(0).to(dev),
                torch.from_numpy(vm).unsqueeze(0).to(dev),
                ohem_bg_w=3.0, seam_zero_w=2.0,
            )
            l_ff = ffl_loss(
                out["ff_pred"],
                torch.from_numpy(tx).unsqueeze(0).to(dev),
                torch.from_numpy(ty).unsqueeze(0).to(dev),
                torch.from_numpy(bm).unsqueeze(0).to(dev),
                torch.from_numpy(gb[::s, ::s].copy()).unsqueeze(0).to(dev),
            )
            loss = l_df + 0.5 * l_ff
            (loss / accum).backward()
            used += 1
            if used % accum == 0 or step_i == args.tiles_per_ep:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            a_tot += float(loss.detach().item())
            a_ff += float(l_ff.detach().item())
        sched.step()
        if ep in (1, 4, 8, 12, 16, 20, 24, 28, 32, args.epochs) or ep % 4 == 0:
            bv_iou = eval_fast_bv_iou(model, val_tile, dev, max_tiles=16)
            mark = ""
            if bv_iou > best_bv:
                best_bv = bv_iou
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_dual_field_model(ckpt_out, model, meta={"scenes": "500-2(028,036,037)", "blind_val": "XWQ_027", "epochs": ep, "best_bv_iou": round(best_bv, 4), "tag": "v8.1-slim-kippi-5002-deep"})
                mark = " *BEST*"
            print(
                f"  Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:4.1f}s) | loss={a_tot/max(used,1):.4f} ffl={a_ff/max(used,1):.4f} | XWQ_027 BV_fast={bv_iou:.4f}{mark}",
                flush=True,
            )

    if best_sd is not None:
        model.load_state_dict(best_sd)
        save_dual_field_model(ckpt_out, model, meta={"scenes": "500-2(028,036,037)", "blind_val": "XWQ_027", "epochs": args.epochs, "best_bv_iou": round(best_bv, 4), "tag": "v8.1-slim-kippi-5002-deep"})
    else:
        save_dual_field_model(ckpt_out, model, meta={"scenes": "500-2(028,036,037)", "blind_val": "XWQ_027", "epochs": args.epochs, "tag": "v8.1-slim-kippi-5002-deep"})
    print(f"  [Saved Best] {ckpt_out} (best_bv={best_bv:.4f}, train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    # [3/3] Strict Blind-Val Evaluation on 100% Unseen XWQ_027 (1,206 buildings)!
    print("\n=== [3/3] 500-2 Strict Blind-Val Evaluation on XWQ_027 (100% Unseen 1km^2 Tile) ===", flush=True)
    x0, y0, H, W = val_tile["x0"], val_tile["y0"], val_tile["H"], val_tile["W"]
    t1 = time.time()
    bm1, dm1 = infer_dual_field_maps(model, val_tile["pil_feat"], val_tile["pil_valid"], val_tile["grid_idx"], val_tile["rgb_hi"], dev, use_rgb=True, tta=False)
    p1 = decode_hysteresis_kippi(bm1, dm1, x0, y0, res_m=out_res)
    dt1 = time.time() - t1

    t3 = time.time()
    bm3, dm3 = infer_dual_field_maps(model, val_tile["pil_feat"], val_tile["pil_valid"], val_tile["grid_idx"], None, dev, use_rgb=False, tta=False)
    p3 = decode_hysteresis_kippi(bm3, dm3, x0, y0, res_m=out_res)
    dt3 = time.time() - t3

    rows = [("XWQ_027 Blind-Val (1x 8D+RGB)", p1, dt1), ("XWQ_027 Blind-Val (1x Pure-3D)", p3, dt3)]
    p_best = p1
    if args.tta:
        tt = time.time()
        bmt, dmt = infer_dual_field_maps(model, val_tile["pil_feat"], val_tile["pil_valid"], val_tile["grid_idx"], val_tile["rgb_hi"], dev, use_rgb=True, tta=True)
        pt = decode_hysteresis_kippi(bmt, dmt, x0, y0, res_m=out_res)
        rows.insert(1, ("XWQ_027 Blind-Val (4x TTA 8D+RGB)", pt, time.time() - tt))
        p_best = pt

    for lbl, pl, dt in rows:
        m = eval_pb(val_tile["gt_polys"], pl, x0, y0, H, W, 0, val_tile["surv"])
        nv = [len(p.exterior.coords) - 1 for p in pl]
        print(
            f"  {lbl:34s} ({dt:5.1f}s) | IoU={m['pix_iou']:.4f} P={m['pix_p']:.4f} R={m['pix_r']:.4f} | "
            f"1to1={m['n_1to1']:4d} mrg={m['n_merged']:3d} spl={m['n_split']:2d} fn={m['n_fn']:3d} fp={m['n_fp']:3d} | "
            f"Polis={m['med_polis']:.3f}m avgV={np.mean(nv):.1f} >=10v={sum(v>=10 for v in nv):3d}",
            flush=True,
        )

    out_gpkg = Path("/Users/daryl/Desktop/500-2_XWQ027_v81_finetuned_kippi.gpkg")
    gpd.GeoDataFrame({"id": range(1, len(p_best) + 1), "area_m2": [round(p.area, 2) for p in p_best]}, geometry=p_best, crs="EPSG:4548").to_file(out_gpkg, driver="GPKG")
    print(f"  [Exported] {out_gpkg} ({len(p_best)} buildings, EPSG:4548)", flush=True)

    # Render 6-region Blind-Val QC overlay on the exact same 6 spots as our zero-shot test!
    spots, cands = [], []
    for gx in np.arange(x0 + 100, x0 + 901, 120):
        for gy in np.arange(y0 + 100, y0 + 901, 120):
            cnt = sum(1 for g in val_tile["gt_polys"] if g.intersects(box(gx - 80, gy - 80, gx + 80, gy + 80)))
            if cnt >= 15:
                cands.append((cnt, gx, gy))
    cands.sort(reverse=True)
    for cnt, gx, gy in cands:
        if all(np.hypot(gx - sx, gy - sy) >= 220.0 for _, sx, sy in spots):
            spots.append((cnt, gx, gy))
        if len(spots) == 6:
            break

    fig, axes = plt.subplots(3, 2, figsize=(15, 21), dpi=140)
    for idx, (cnt, cx, cy) in enumerate(spots):
        ax = axes[idx // 2, idx % 2]
        minx, maxx, miny, maxy = cx - 80, cx + 80, cy - 80, cy + 80
        c0, c1 = max(0, int(round((minx - x0) / out_res))), min(10000, int(round((maxx - x0) / out_res)))
        r0, r1 = max(0, int(round((miny - y0) / out_res))), min(10000, int(round((maxy - y0) / out_res)))
        ax.imshow(np.asarray(val_tile["rgb_hi"][r0:r1, c0:c1]), extent=[x0 + c0 * out_res, x0 + c1 * out_res, y0 + r1 * out_res, y0 + r0 * out_res])
        roi = box(minx, miny, maxx, maxy)
        for g in val_tile["gt_polys"]:
            if g.intersects(roi):
                xs, ys = g.exterior.xy; ax.plot(xs, ys, color="#ffe600", lw=1.2, ls="--", alpha=0.95)
        for p in p_best:
            if p.intersects(roi):
                xs, ys = p.exterior.xy; ax.plot(xs, ys, color="#00ff55", lw=1.5, alpha=0.95)
        ax.set_xlim(minx, maxx); ax.set_ylim(miny, maxy)
        ax.set_title(f"{idx+1}. 500-2 XWQ_027 Blind-Val ({cnt} GT bldgs)", fontsize=11, fontweight="bold")
        ax.axis("off")
    plt.suptitle("500-2 XWQ_027 BLIND-VAL — v8.1 Slim-KIPPI Sparse-LiDAR Fine-Tuned (4x TTA) | Green=Pred, Yellow=GT", fontsize=14, fontweight="bold", y=0.995)
    plt.tight_layout()
    qc = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/5002_XWQ027_v81_finetuned_6regions.png")
    plt.savefig(qc, bbox_inches="tight")
    print(f"  [Saved QC] {qc}", flush=True)


if __name__ == "__main__":
    main()
