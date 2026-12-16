#!/usr/bin/env python3
"""v6.2 End-to-End Soft-Prob + Physical HAG Filter Upgrade:
1. Generates & caches continuous Softmax `[p_bldg, p_veg]` from Pure-PyTorch `ezsp_partition_wcc`
   (`weights/spt_modelA_v5_ezsp_joint.pt`) into 6D Fixed-HAG-Band PointPillars for BOTH 0825-1 & City;
2. Warm-start fine-tunes `MultiModalV6Net` (20 ep, `ce_w=[1,1,4]`, 30% NoDOM + 10% RGB-only Dropout)
   -> `weights/multimodal_v62_softprob_joint.pt`;
3. Evaluates ALL 12 Blind-Val zones (M1..M6 + C1..C6) with physical `min_hag_m=1.8m` filter
   (zero business `min_area_m2` cutoff!).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.config import CACHE_DIR, CITY_GRID, CKPT_PATH, M_GRID, OUT_ROOT, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.multimodal_v6 import (
    MultiModalV6Net,
    load_multimodal_v6_model,
    save_multimodal_v6_model,
)
from pipeline.pfn_hisup_3d import (
    HAG_BAND_EDGES,
    IN_DIM_6D,
    RES_M,
    TILE_PX,
    cornernet_focal_loss,
    decode_hisup_native,
    filter_low_height_polygons,
    get_tile_pillars,
    rebin_11d_to_6d_hag_pillars,
)
from pipeline.spt_model import infer_tile_modelA, load_modelA
from pipeline.tin_hag import build_tile_graph

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_INIT = WEIGHTS_DIR / "multimodal_v6_joint.pt"
CKPT_OUT = WEIGHTS_DIR / "multimodal_v62_softprob_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_multimodal_v62")
ART_DIR.mkdir(parents=True, exist_ok=True)


def build_or_load_softprob_6d_pillars(name: str, las_path: Path, npz_11d: Path, spt_bundle) -> dict:
    """Attach continuous `ezsp_partition_wcc` Softmax `[p_bldg, p_veg]` onto 6D HAG-band pillars."""
    cache_p = CACHE_DIR / f"pfn6d_hag_softprob_{name}.npz"
    if cache_p.exists():
        t0 = time.time()
        z = np.load(cache_p)
        print(f"  [Cache] Loaded continuous soft-prob 6D HAG pillars for {name} in {time.time()-t0:.1f}s", flush=True)
        return dict(
            x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]),
            pil_feat=z["pil_feat"], pil_valid=z["pil_valid"], grid_idx=z["grid_idx"], has_pts=z["has_pts"],
        )

    t0 = time.time()
    z11 = np.load(npz_11d)
    x0, y0, H, W = float(z11["x0"]), float(z11["y0"]), int(z11["H"]), int(z11["W"])
    pf6, pv6 = rebin_11d_to_6d_hag_pillars(z11["pil_feat"], z11["pil_valid"])
    grid_idx = z11["grid_idx"].copy()
    has_pts = z11["has_pts"].copy()
    z11.close()
    del z11
    import gc
    gc.collect()
    print(f"  [SoftProb] Rebinned {name} ({len(pf6):,} pillars), running Pure-PyTorch WCC-EZSP tiles...", flush=True)

    m1, mu1, sd1, m2, mu2, sd2, sdev = spt_bundle
    ts, halo = 200.0, 15.0
    xs = np.arange(np.floor(x0), np.ceil(x0 + W * RES_M), ts)
    ys = np.arange(np.floor(y0), np.ceil(y0 + H * RES_M), ts)
    edges = np.asarray(HAG_BAND_EDGES, dtype=np.float32)

    # Pre-bucket LAS points per tile in chunks so full 61M-pt LAS is NEVER held in RAM during graph building
    targets = [(float(tx), float(ty)) for tx in xs for ty in ys]
    buckets: dict[tuple[float, float], list[np.ndarray]] = {t: [] for t in targets}
    with laspy.open(str(las_path)) as fh:
        for ch in fh.chunk_iterator(5_000_000):
            lx = np.asarray(ch.x, dtype=np.float64)
            ly = np.asarray(ch.y, dtype=np.float64)
            lz = np.asarray(ch.z, dtype=np.float64)
            for tx, ty in targets:
                m = (lx >= tx - halo) & (lx < tx + ts + halo) & (ly >= ty - halo) & (ly < ty + ts + halo)
                if m.any():
                    buckets[(tx, ty)].append(np.stack([lx[m], ly[m], lz[m]], axis=1))
    gc.collect()

    n_occ = len(pf6)
    pb_sum = np.zeros((n_occ, 6), dtype=np.float32)
    pv_sum = np.zeros((n_occ, 6), dtype=np.float32)
    cnt = np.zeros((n_occ, 6), dtype=np.float32)
    active_targets = [t for t in targets if buckets[t]]
    n_tiles = 0

    for t_i, (tx, ty) in enumerate(active_targets, start=1):
        chunks = buckets.pop((tx, ty))
        pts = np.concatenate(chunks, axis=0)
        del chunks
        if len(pts) < 2000:
            continue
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
                    b_idx = np.searchsorted(edges, np.clip(hag_c[ok][ok2], 0.0, 80.0), side="right")
                    p3_ok = p3_c[ok][ok2]
                    np.add.at(pb_sum, (pids, b_idx), p3_ok[:, 2])
                    np.add.at(pv_sum, (pids, b_idx), p3_ok[:, 1])
                    np.add.at(cnt, (pids, b_idx), 1.0)
                    n_tiles += 1
        if t_i % 5 == 0 or t_i == len(active_targets):
            print(f"    [{name}] tile {t_i:2d}/{len(active_targets)} ({time.time()-t0:5.1f}s)", flush=True)
            gc.collect()

    # Update occupied (pillar, band) slots where continuous soft probs arrived
    has_sp = cnt > 0
    pf6[:, :, 4] = np.where(has_sp, pb_sum / np.maximum(cnt, 1.0), pf6[:, :, 4])
    pf6[:, :, 5] = np.where(has_sp, pv_sum / np.maximum(cnt, 1.0), pf6[:, :, 5])
    # Also fill any occupied band whose exact voxel fell in an adjacent band using pillar-mean soft prob
    p_tot_cnt = cnt.sum(axis=1, keepdims=True)
    p_mean_b = pb_sum.sum(axis=1, keepdims=True) / np.maximum(p_tot_cnt, 1.0)
    p_mean_v = pv_sum.sum(axis=1, keepdims=True) / np.maximum(p_tot_cnt, 1.0)
    miss_band = (pv6 > 0.5) & (~has_sp) & (p_tot_cnt > 0)
    pf6[:, :, 4] = np.where(miss_band, p_mean_b, pf6[:, :, 4])
    pf6[:, :, 5] = np.where(miss_band, p_mean_v, pf6[:, :, 5])

    np.savez(cache_p, x0=x0, y0=y0, H=H, W=W, pil_feat=pf6, pil_valid=pv6, grid_idx=grid_idx, has_pts=has_pts)
    cov = 100.0 * float((has_sp | miss_band).sum()) / max(float((pv6 > 0.5).sum()), 1.0)
    print(f"  [SoftProb] Built & cached {name} ({n_tiles} tiles, soft-prob coverage={cov:.1f}%) in {time.time()-t0:.1f}s -> {cache_p.name}", flush=True)
    return dict(x0=x0, y0=y0, H=H, W=W, pil_feat=pf6, pil_valid=pv6, grid_idx=grid_idx, has_pts=has_pts)


def prepare_scene(name: str, pb: dict, rgb_0p1m_path: Path, dino_pca: np.ndarray, gt_polys: list[Polygon], split_x: float, is_city: bool) -> dict:
    x0, y0, H, W = pb["x0"], pb["y0"], pb["H"], pb["W"]
    clean_polys = []
    for p in gt_polys:
        if p is None or p.is_empty:
            continue
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p]):
            if g.geom_type == "Polygon" and g.area >= 4.0:
                g = orient(g.simplify(0.10, preserve_topology=True), sign=1.0)
                if g.geom_type == "Polygon" and not g.is_empty and len(g.exterior.coords) >= 4:
                    clean_polys.append(g)

    rgb_hi = np.load(rgb_0p1m_path, mmap_mode="r")
    if is_city:
        cd = WORKSPACE_ROOT / "run_obj01_a/cache"
        md = WORKSPACE_ROOT / "universal_9ch_sat_v1/maps_city"
        surv = cv2.resize(np.asarray(np.load(cd / "surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        gt_body = cv2.resize(np.asarray(np.load(cd / "gt_body.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        gt_party = cv2.resize(cv2.dilate(np.asarray(np.load(cd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        afm_r = np.load(md / "afm.npy", mmap_mode="r")
        gt_afm = np.stack([
            cv2.resize(np.asarray(afm_r[0], np.float32), (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(np.asarray(afm_r[1], np.float32), (W, H), interpolation=cv2.INTER_AREA),
        ], axis=0)
    else:
        gd = WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825"
        surv = np.ones((H, W), dtype=bool)
        gt_body = cv2.resize(np.asarray(np.load(gd / "gt_body.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        gt_party = cv2.resize(cv2.dilate(np.asarray(np.load(gd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        afm_r = np.asarray(np.load(gd / "gt_afm.npy", mmap_mode="r"), np.int8)
        gt_afm = np.stack([
            cv2.resize(afm_r[0].astype(np.float32) / 127.0, (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(afm_r[1].astype(np.float32) / 127.0, (W, H), interpolation=cv2.INTER_AREA),
        ], axis=0)

    gt_sem3 = np.zeros((H, W), dtype=np.int64)
    gt_sem3[gt_body] = 1
    gt_sem3[gt_body & gt_party] = 2

    gt_junc = np.zeros((H, W), dtype=np.float32)
    rr = np.arange(-5, 6, dtype=np.float32)
    gx_k, gy_k = np.meshgrid(rr, rr)
    g_kern = np.exp(-(gx_k ** 2 + gy_k ** 2) / (2.0 * 1.4 ** 2))
    for poly in clean_polys:
        coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
        px = np.round((coords[:, 0] - x0) / RES_M).astype(np.int32)
        py = np.round((coords[:, 1] - y0) / RES_M).astype(np.int32)
        for ix, iy in zip(px, py):
            if 0 <= ix < W and 0 <= iy < H:
                x0_k, x1_k = max(0, ix - 5), min(W, ix + 6)
                y0_k, y1_k = max(0, iy - 5), min(H, iy + 6)
                gt_junc[y0_k:y1_k, x0_k:x1_k] = np.maximum(
                    gt_junc[y0_k:y1_k, x0_k:x1_k],
                    g_kern[y0_k - (iy - 5) : y1_k - (iy - 5), x0_k - (ix - 5) : x1_k - (ix - 5)],
                )

    split_c = int(round((split_x - x0) / RES_M))
    pos_tiles, neg_tiles = [], []
    step = TILE_PX // 2
    grid_idx = pb["grid_idx"]
    for ty in range(0, H - TILE_PX + 1, step):
        for tx in range(0, split_c - TILE_PX + 1, step):
            if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() < 0.25:
                continue
            if int((grid_idx[ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) < 300:
                continue
            if (gt_body[ty : ty + TILE_PX, tx : tx + TILE_PX] & surv[ty : ty + TILE_PX, tx : tx + TILE_PX]).mean() >= 0.005:
                pos_tiles.append((name, ty, tx))
            else:
                neg_tiles.append((name, ty, tx))

    return dict(
        name=name, x0=x0, y0=y0, H=H, W=W, split_c=split_c,
        pil_feat=pb["pil_feat"], pil_valid=pb["pil_valid"], grid_idx=grid_idx, has_pts=pb["has_pts"],
        rgb_hi=rgb_hi, dino_pca=dino_pca, surv=surv, gt_body=gt_body, gt_sem3=gt_sem3,
        gt_junc=gt_junc, gt_afm=gt_afm, gt_polys=clean_polys,
        pos_tiles=pos_tiles, neg_tiles=neg_tiles,
    )


def infer_roi_mm(model, dev, sc, roi, use_rgb: bool = True, use_dino: bool = True):
    rx0, ry0, rx1, ry1 = roi
    c0 = (int(round((rx0 - sc["x0"]) / RES_M)) // 8) * 8
    r0 = (int(round((ry0 - sc["y0"]) / RES_M)) // 8) * 8
    c1 = int(round((rx1 - sc["x0"]) / RES_M))
    r1 = int(round((ry1 - sc["y0"]) / RES_M))
    Hr, Wr = r1 - r0, c1 - c0
    Hp = min(((Hr + 15) // 16) * 16, ((sc["H"] - r0) // 16) * 16)
    Wp = min(((Wr + 15) // 16) * 16, ((sc["W"] - c0) // 16) * 16)
    Hr, Wr = min(Hr, Hp), min(Wr, Wp)

    pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, Hp, Wp)
    # Build max_hag_map directly from the 6D HAG-band pillars for physical 1.8m HAG filter
    max_hag = np.zeros((Hr, Wr), dtype=np.float32)
    in_r = (occ[:, 0] < Hr) & (occ[:, 1] < Wr)
    if np.any(in_r):
        oy, ox = occ[in_r, 0], occ[in_r, 1]
        max_hag[oy, ox] = np.expm1((pf[in_r, :, 0] * (pv[in_r] > 0.5)).max(axis=1) * 4.0)

    rgb_t = None
    if use_rgb:
        rc = np.asarray(sc["rgb_hi"][2 * r0 : 2 * (r0 + Hp), 2 * c0 : 2 * (c0 + Wp)], dtype=np.float32) / 255.0
        rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)
    dino_t = None
    if use_dino:
        dc = np.asarray(sc["dino_pca"][:, r0 // 8 : (r0 + Hp) // 8, c0 // 8 : (c0 + Wp) // 8], dtype=np.float32)
        dino_t = torch.from_numpy(dc).unsqueeze(0).to(dev)

    with torch.inference_mode():
        f_bev = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), Hp, Wp)
        o = model.forward_multimodal(f_bev, rgb_hi=rgb_t, dino_lr=dino_t, drop_dom=(not use_rgb and not use_dino))
    p3 = torch.softmax(o["sem3"], dim=1)[0].cpu().numpy()[:, :Hr, :Wr]
    x0_r, y0_r = sc["x0"] + c0 * RES_M, sc["y0"] + r0 * RES_M
    return 1.0 - p3[0], p3[2], torch.sigmoid(o["junc"][0, 0]).cpu().numpy()[:Hr, :Wr], o["afm"][0].cpu().numpy()[:, :Hr, :Wr], max_hag, r0, r0 + Hr, c0, c0 + Wr, x0_r, y0_r


def eval_polys_zone(polys, gt_m, sv_m, x0_r, y0_r):
    H, W = gt_m.shape
    pm = np.zeros((H, W), dtype=np.uint8)
    for p in polys:
        c = np.asarray(p.exterior.coords)
        pts = np.round(np.stack([(c[:, 0] - x0_r) / RES_M, (c[:, 1] - y0_r) / RES_M], axis=1)).astype(np.int32)
        cv2.fillPoly(pm, [pts], 1)
    pm_b = (pm > 0) & sv_m
    gm = gt_m & sv_m
    tp = int((pm_b & gm).sum()); fp = int((pm_b & ~gm).sum()); fn = int((~pm_b & gm).sum())
    verts = [len(p.exterior.coords) - 1 for p in polys]
    return dict(
        tp=tp, fp=fp, fn=fn,
        iou=round(tp / max(tp + fp + fn, 1), 4),
        p=round(tp / max(tp + fp, 1), 4),
        r=round(tp / max(tp + fn, 1), 4),
        n=len(polys),
        avg_v=round(float(np.mean(verts)), 2) if verts else 0.0,
    )


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[v6.2] Building continuous WCC-EZSP soft-prob 6D pillars & fine-tuning on {dev}", flush=True)

    spt_bundle = load_modelA(CKPT_PATH, device=dev)
    pb_m = build_or_load_softprob_6d_pillars("0825-1", OUT_ROOT / "0825_joint_v3/0825_joint_v3_0p25m.las", CACHE_DIR / "pfn11d_0p20m_fullpca_0825-1.npz", spt_bundle)
    pb_c = build_or_load_softprob_6d_pillars("city",   OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las", CACHE_DIR / "pfn11d_0p20m_fullpca_city.npz",   spt_bundle)
    del spt_bundle

    dino_npz = np.load(CACHE_DIR / "dinov3_0p1m_pca24_joint.npz")
    gt_0825 = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_city, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))

    sc_m = prepare_scene("0825-1", pb_m, WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", np.asarray(dino_npz["pca_m"], np.float32), gt_0825, SPLIT_M, is_city=False)
    sc_c = prepare_scene("city",   pb_c, WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",               np.asarray(dino_npz["pca_c"], np.float32), gt_city, SPLIT_C, is_city=True)
    bundles = {"0825-1": sc_m, "city": sc_c}

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model, _ = load_multimodal_v6_model(CKPT_INIT, device=dev)
    print(f"[WarmStart] Loaded {CKPT_INIT.name} -> fine-tuning 20 ep on continuous WCC-EZSP soft probs", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    ce_w = torch.tensor([1.0, 1.0, 4.0], device=dev)
    t_tr = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        m_pos = [sc_m["pos_tiles"][i] for i in rng.choice(len(sc_m["pos_tiles"]), size=min(128, len(sc_m["pos_tiles"])), replace=len(sc_m["pos_tiles"]) < 128)]
        m_neg = [sc_m["neg_tiles"][i] for i in rng.choice(len(sc_m["neg_tiles"]), size=min(32, len(sc_m["neg_tiles"])), replace=len(sc_m["neg_tiles"]) < 32)]
        c_pos = [sc_c["pos_tiles"][i] for i in rng.choice(len(sc_c["pos_tiles"]), size=min(64, len(sc_c["pos_tiles"])), replace=len(sc_c["pos_tiles"]) < 64)]
        c_neg = [sc_c["neg_tiles"][i] for i in rng.choice(len(sc_c["neg_tiles"]), size=min(16, len(sc_c["neg_tiles"])), replace=len(sc_c["neg_tiles"]) < 16)]
        ep_tiles = m_pos + m_neg + c_pos + c_neg
        rng.shuffle(ep_tiles)

        opt.zero_grad()
        l_tot, l_sem_tot, n_st = 0.0, 0.0, 0
        accum = 4
        for step, (sname, ty, tx) in enumerate(ep_tiles, start=1):
            sc = bundles[sname]
            max_y = ((sc["H"] - TILE_PX) // 8) * 8
            max_x = ((sc["split_c"] - TILE_PX) // 8) * 8
            jy = int(np.clip(((ty + rng.integers(-24, 25)) // 8) * 8, 0, max_y))
            jx = int(np.clip(((tx + rng.integers(-24, 25)) // 8) * 8, 0, max_x))
            fx, fy = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            drop_b = bool(rng.random() < 0.15)

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], jy, jx, TILE_PX, TILE_PX, flip_x=fx, flip_y=fy, drop_bldg=drop_b)
            if len(occ) < 50:
                continue

            st = sc["gt_sem3"][jy : jy + TILE_PX, jx : jx + TILE_PX].copy()
            jt = sc["gt_junc"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            at = sc["gt_afm"][:, jy : jy + TILE_PX, jx : jx + TILE_PX].copy()
            vt = sc["surv"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)

            r_mod = float(rng.random())
            drop_dom = r_mod < 0.30
            use_dino = r_mod >= 0.40

            rgb_t, dino_t = None, None
            if not drop_dom:
                rc = np.asarray(sc["rgb_hi"][2 * jy : 2 * (jy + TILE_PX), 2 * jx : 2 * (jx + TILE_PX)], dtype=np.float32) / 255.0
                if fx: rc = rc[:, ::-1, :].copy()
                if fy: rc = rc[::-1, :, :].copy()
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)
                if use_dino:
                    dc = np.asarray(sc["dino_pca"][:, jy // 8 : (jy + TILE_PX) // 8, jx // 8 : (jx + TILE_PX) // 8], dtype=np.float32).copy()
                    if fx: dc = dc[:, :, ::-1].copy()
                    if fy: dc = dc[:, ::-1, :].copy()
                    dino_t = torch.from_numpy(dc).unsqueeze(0).to(dev)

            if fx:
                st, jt, at, vt = st[:, ::-1].copy(), jt[:, ::-1].copy(), at[:, :, ::-1].copy(), vt[:, ::-1].copy()
                at[0] = -at[0]
            if fy:
                st, jt, at, vt = st[::-1, :].copy(), jt[::-1, :].copy(), at[:, ::-1, :].copy(), vt[:, ::-1].copy()
                at[1] = -at[1]

            f_bev = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_multimodal(f_bev, rgb_hi=rgb_t, dino_lr=dino_t, drop_dom=drop_dom)

            s_t = torch.from_numpy(st).unsqueeze(0).to(dev)
            j_t = torch.from_numpy(jt).unsqueeze(0).unsqueeze(0).to(dev)
            a_t = torch.from_numpy(at).unsqueeze(0).to(dev)
            v_t = torch.from_numpy(vt).unsqueeze(0).unsqueeze(0).to(dev)

            ce_map = F.cross_entropy(out["sem3"], s_t, weight=ce_w, reduction="none").unsqueeze(1)
            l_ce = (ce_map * v_t).sum() / v_t.sum().clamp(min=1.0)
            p3 = torch.softmax(out["sem3"], dim=1)
            p_fg = (1.0 - p3[:, 0:1]) * v_t
            t_fg = (s_t > 0).float().unsqueeze(1) * v_t
            l_dice = 1.0 - (2.0 * (p_fg * t_fg).sum() + 1.0) / (p_fg.sum() + t_fg.sum() + 1.0)

            lj = cornernet_focal_loss(out["junc"] * v_t + (1.0 - v_t) * (-10.0), j_t * v_t)
            afm_m = ((t_fg > 0.5) | (j_t > 0.05)).float() * v_t
            la = (F.l1_loss(out["afm"], a_t, reduction="none") * afm_m).sum() / afm_m.sum().clamp(min=1.0)

            loss = ((l_ce + 0.6 * l_dice) + 0.5 * lj + 1.0 * la) / accum
            loss.backward()
            l_tot += float(loss.item() * accum); l_sem_tot += float((l_ce + 0.6 * l_dice).item()); n_st += 1

            if step % accum == 0 or step == len(ep_tiles):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad()

        sched.step()
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [v6.2 SoftProb] Ep {ep:2d}/{epochs} ({time.time()-t_tr:5.1f}s) | loss={l_tot/max(n_st,1):.3f} | sem3={l_sem_tot/max(n_st,1):.3f}", flush=True)

    save_multimodal_v6_model(
        CKPT_OUT, model,
        meta={"res_m": RES_M, "tile_px": TILE_PX, "in_dim": IN_DIM_6D, "soft_probs": True, "min_hag_m": 1.8, "epochs": epochs},
    )
    print(f"[Save] Persisted v6.2 SoftProb weights -> {CKPT_OUT} ({CKPT_OUT.stat().st_size/1e6:.1f} MB)", flush=True)

    # 12-Zone 3-Way Blind-Val Benchmark with Physical 1.8m HAG Filter
    model.eval()
    eval_specs = [
        (sc_m, [
            ("M1_far_south",     (611550.0, 2568650.0, 611750.0, 2568800.0)),
            ("M2_south",         (611550.0, 2568800.0, 611750.0, 2568950.0)),
            ("M3_mid_south",     (611550.0, 2568950.0, 611750.0, 2569080.0)),
            ("M4_mid_north",     (611550.0, 2569080.0, 611750.0, 2569200.0)),
            ("M5_north_factory", (611570.0, 2569180.0, 611730.0, 2569330.0)),
            ("M6_far_north",     (611620.0, 2569275.0, 611820.0, 2569415.0)),
        ]),
        (sc_c, [
            ("C1_sw_podium",  (549050.0, 4937500.0, 549250.0, 4937700.0)),
            ("C2_mid_west",   (549050.0, 4937700.0, 549250.0, 4937900.0)),
            ("C3_mid_east",   (549220.0, 4937700.0, 549420.0, 4937900.0)),
            ("C4_nw_blocks",  (549050.0, 4937900.0, 549250.0, 4938100.0)),
            ("C5_ne_blocks",  (549180.0, 4937900.0, 549380.0, 4938100.0)),
            ("C6_far_north",  (549050.0, 4938100.0, 549250.0, 4938280.0)),
        ]),
    ]

    summary = {}
    for sc, rois in eval_specs:
        sname = sc["name"]
        print(f"\n=== 12-Zone Blind-Val on {sname} (v6.2 SoftProb + 1.8m HAG Filter) ===", flush=True)
        summary[sname] = {}
        tots = {k: [0, 0, 0] for k in ("nodom", "rgb", "full")}
        for rname, roi in rois:
            res_zone = {}
            for mkey, ur, ud in [("nodom", False, False), ("rgb", True, False), ("full", True, True)]:
                pb, pp, pj, pa, max_hag, r0, r1, c0, c1, x0_r, y0_r = infer_roi_mm(model, dev, sc, roi, use_rgb=ur, use_dino=ud)
                polys, _ = decode_hisup_native(pb, pp, pj, pa, x0_r, y0_r, res_m=RES_M, min_area_m2=0.0)
                polys = filter_low_height_polygons(polys, max_hag, x0_r, y0_r, res_m=RES_M, min_hag_m=1.8)
                q = eval_polys_zone(polys, sc["gt_body"][r0:r1, c0:c1], sc["surv"][r0:r1, c0:c1], x0_r, y0_r)
                res_zone[mkey] = q
                for k in range(3):
                    tots[mkey][k] += [q["tp"], q["fp"], q["fn"]][k]
            summary[sname][rname] = res_zone
            print(
                f"  {rname:16s} | NoDOM={res_zone['nodom']['iou']:.4f} (P={res_zone['nodom']['p']:.3f} R={res_zone['nodom']['r']:.3f})"
                f" | RGB-only={res_zone['rgb']['iou']:.4f}"
                f" | RGB+DINO={res_zone['full']['iou']:.4f} (P={res_zone['full']['p']:.3f} R={res_zone['full']['r']:.3f} V={res_zone['full']['avg_v']:.1f})",
                flush=True,
            )
        agg = {k: round(tots[k][0] / max(sum(tots[k]), 1), 4) for k in ("nodom", "rgb", "full")}
        summary[sname]["_aggregate_6zones"] = agg
        print(f"  >>> {sname} 6-ZONE AGGREGATE IoU | NoDOM={agg['nodom']:.4f} | RGB-only={agg['rgb']:.4f} | RGB+DINOv3={agg['full']:.4f}", flush=True)

    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved summary -> {ART_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
