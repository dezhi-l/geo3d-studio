#!/usr/bin/env python3
"""v7.2 Warm-Start Joint Fine-Tuning (0825-1 + City) with Anti-Burr & Anti-Hole Training:
  - 40% Roof-Hole / Tree-Bite 3D Pillar Dropout (0.8m~2.4m random patches)
  - Interior Plateau Floor Loss (eliminates false InnerDist dips inside 90m factories & 20m towers)
  - Body Boundary TV Smoothness Loss (suppresses 1-2px eave burrs at the network output)
  - 30% SPT Semantic Dropout + 30% No-DOM Dropout + 10% RGB-only Dropout
  - Outer-First ∩ Watershed + Orthogonal Seam Regularization CAD export on both scenes.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.config import CACHE_DIR, OUT_ROOT, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import (
    apply_roof_hole_dropout,
    build_body_and_inner_dist_targets,
    decode_body_innerdist_watershed,
    dual_field_loss,
    load_dual_field_model,
    save_dual_field_model,
)
from pipeline.pfn_hisup_3d import RES_M, TILE_PX, filter_low_height_polygons, get_tile_pillars

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_IN = WEIGHTS_DIR / "v7_dual_field_joint.pt"
CKPT_OUT = WEIGHTS_DIR / "v7_dual_field_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_v72_anti_burr")
ART_DIR.mkdir(parents=True, exist_ok=True)


def eval_pb(gt_p, pr_p, x0, y0, H, W, split_c, surv):
    gm = np.zeros((H, W), np.uint8)
    pm = np.zeros((H, W), np.uint8)
    for p in gt_p:
        c = np.asarray(p.exterior.coords)
        cv2.fillPoly(gm, [np.stack([np.round((c[:, 0] - x0) / RES_M), np.round((c[:, 1] - y0) / RES_M)], 1).astype(np.int32).reshape(-1, 1, 2)], 1)
    for p in pr_p:
        c = np.asarray(p.exterior.coords)
        cv2.fillPoly(pm, [np.stack([np.round((c[:, 0] - x0) / RES_M), np.round((c[:, 1] - y0) / RES_M)], 1).astype(np.int32).reshape(-1, 1, 2)], 1)
    roi = surv[:, split_c:]
    g_r = (gm[:, split_c:] > 0) & roi
    p_r = (pm[:, split_c:] > 0) & roi
    inter = int((g_r & p_r).sum())
    union = int((g_r | p_r).sum())
    pix_iou = inter / max(union, 1)
    pix_p = inter / max(int(p_r.sum()), 1)
    pix_r = inter / max(int(g_r.sum()), 1)

    tree = STRtree(pr_p)
    gh = [[] for _ in range(len(gt_p))]
    ph = [[] for _ in range(len(pr_p))]
    for gi, g in enumerate(gt_p):
        for pi in tree.query(g):
            p = pr_p[int(pi)]
            if g.intersects(p) and g.intersection(p).area / max(min(g.area, p.area), 1e-6) >= 0.25:
                gh[gi].append(int(pi))
                ph[int(pi)].append(gi)
    n1 = nm = ns = nfn = 0
    ious, pols, nonos = [], [], []
    for gi, g in enumerate(gt_p):
        hs = gh[gi]
        if not hs:
            nfn += 1
            continue
        if len(hs) >= 2:
            ns += 1
        elif len(ph[hs[0]]) >= 2:
            nm += 1
        else:
            p = pr_p[hs[0]]
            iou = g.intersection(p).area / max(g.union(p).area, 1e-6)
            if iou < 0.25:
                nfn += 1
            else:
                n1 += 1
                ious.append(iou)
                c1 = np.asarray(g.exterior.coords)[:-1]
                c2 = np.asarray(p.exterior.coords)[:-1]
                p1 = float(np.mean([p.exterior.distance(Point(x, y)) for x, y in c1]))
                p2 = float(np.mean([g.exterior.distance(Point(x, y)) for x, y in c2]))
                pols.append(0.5 * (p1 + p2))
                errs = []
                for i in range(len(c2)):
                    v1, v2 = c2[i - 1] - c2[i], c2[(i + 1) % len(c2)] - c2[i]
                    a1, a2 = np.linalg.norm(v1), np.linalg.norm(v2)
                    if a1 > 1e-6 and a2 > 1e-6:
                        ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (a1 * a2), -1, 1))))
                        errs.append(min(abs(ang - 90), abs(ang - 180), abs(ang)))
                if errs:
                    nonos.append(float(np.median(errs)))
    nfp = sum(1 for h in ph if not h)
    return dict(
        pix_iou=round(pix_iou, 4), pix_p=round(pix_p, 4), pix_r=round(pix_r, 4),
        n_gt=len(gt_p), n_pred=len(pr_p), n_1to1=n1, n_merged=nm, n_split=ns, n_fn=nfn, n_fp=nfp,
        med_iou=round(float(np.median(ious)), 4) if ious else 0.0,
        med_polis=round(float(np.median(pols)), 3) if pols else 0.0,
        med_non_ortho_deg=round(float(np.median(nonos)), 2) if nonos else 0.0,
    )


def load_sc(name, rgb_p, dino_pca, gt_raw, split_x, is_city):
    z = np.load(CACHE_DIR / f"pfn6d_hag_softprob_{name}.npz")
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    pf, pv, gidx = z["pil_feat"], z["pil_valid"], z["grid_idx"]
    z.close()
    hag_raw = np.where(pv > 0.5, np.expm1(np.clip(pf[:, :, 0] * 4.0, 0.0, 5.0)), 0.0).max(axis=1).astype(np.float32)
    max_hag = np.zeros((H, W), np.float32)
    occ_m = gidx >= 0
    max_hag[occ_m] = hag_raw[gidx[occ_m]]
    del hag_raw, occ_m

    rgb_hi = np.load(rgb_p, mmap_mode="r")
    surv = (
        cv2.resize(np.asarray(np.load(WORKSPACE_ROOT / "run_obj01_a/cache/surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if is_city
        else np.ones((H, W), bool)
    )
    gt_polys = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_raw if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 2.0
    ]
    targets = build_body_and_inner_dist_targets(gt_polys, x0, y0, H, W, res_m=RES_M, trunc_m=2.20)
    split_c = (int(round((split_x - x0) / RES_M)) // 8) * 8

    bldg_centers = []
    for g in gt_polys:
        cx, cy = int(round((g.centroid.x - x0) / RES_M)), int(round((g.centroid.y - y0) / RES_M))
        if 0 <= cx < split_c - 24 and 0 <= cy < H and surv[cy, cx]:
            bldg_centers.append((cy, cx))
    sy, sx = np.where((targets["gt_seam"][:, : max(1, split_c - 24)] > 0) & surv[:, : max(1, split_c - 24)])
    if len(sy) > 5000:
        sel = np.random.default_rng(0).choice(len(sy), size=5000, replace=False)
        sy, sx = sy[sel], sx[sel]
    seam_pts = list(zip(sy.tolist(), sx.tolist()))
    neg_tiles = []
    for ty in range(0, H - TILE_PX + 1, TILE_PX // 2):
        for tx in range(0, split_c - TILE_PX + 1, TILE_PX // 2):
            if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() >= 0.35 and int((gidx[ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) >= 400:
                if not np.any(targets["gt_body"][ty : ty + TILE_PX, tx : tx + TILE_PX] > 0):
                    neg_tiles.append((ty, tx))
    return dict(
        name=name, x0=x0, y0=y0, H=H, W=W, split_x=split_x, split_c=split_c, is_city=is_city,
        pil_feat=pf, pil_valid=pv, grid_idx=gidx, max_hag=max_hag, rgb_hi=rgb_hi, dino_pca=dino_pca, surv=surv,
        gt_body=targets["gt_body"], gt_dist=targets["gt_dist"], gt_weight=targets["gt_weight"], gt_seam=targets["gt_seam"],
        gt_polys=gt_polys, bldg_centers=bldg_centers, seam_pts=seam_pts, neg_tiles=neg_tiles,
    )


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== v7.2 Anti-Burr / Anti-Hole Warm-Start Joint Fine-Tuning | dev={dev} ===", flush=True)

    dino_z = np.load(CACHE_DIR / "dinov3_0p1m_pca24_joint.npz")
    gt_m = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_c, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))
    sc_m = load_sc("0825-1", WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", np.asarray(dino_z["pca_m"], np.float32), gt_m, SPLIT_M, False)
    sc_c = load_sc("city",   WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",               np.asarray(dino_z["pca_c"], np.float32), gt_c, SPLIT_C, True)
    dino_z.close()
    print(f"  Loaded both scenes in {time.time()-t0:.1f}s", flush=True)

    model, _ = load_dual_field_model(CKPT_IN, device=dev)
    epochs = 14
    tiles_per_ep = 240
    accum = 4
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    rng = np.random.default_rng(123)

    t_tr = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        t_ep = time.time()
        acc = {"loss": 0.0, "body": 0.0, "dist": 0.0, "plateau": 0.0}
        opt.zero_grad(set_to_none=True)
        used = 0
        for step_i in range(1, tiles_per_ep + 1):
            sc = sc_m if (step_i % 2 == 1) else sc_c
            max_y, max_x = ((sc["H"] - TILE_PX) // 8) * 8, ((sc["split_c"] - TILE_PX) // 8) * 8
            r_pick = rng.random()
            if r_pick < 0.15 and sc["neg_tiles"]:
                ty, tx = sc["neg_tiles"][int(rng.integers(0, len(sc["neg_tiles"])))]
            elif r_pick < 0.45 and sc["seam_pts"]:
                cy, cx = sc["seam_pts"][int(rng.integers(0, len(sc["seam_pts"])))]
                ty, tx = cy - TILE_PX // 2 + int(rng.integers(-64, 65)), cx - TILE_PX // 2 + int(rng.integers(-64, 65))
            else:
                cy, cx = sc["bldg_centers"][int(rng.integers(0, len(sc["bldg_centers"])))]
                ty, tx = cy - TILE_PX // 2 + int(rng.integers(-80, 81)), cx - TILE_PX // 2 + int(rng.integers(-80, 81))
            ty, tx = int(np.clip((ty // 8) * 8, 0, max_y)), int(np.clip((tx // 8) * 8, 0, max_x))
            fx, fy = bool(rng.random() < 0.5), bool(rng.random() < 0.5)

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], ty, tx, TILE_PX, TILE_PX, flip_x=fx, flip_y=fy)
            if len(occ) < 40:
                continue
            # 40% Roof-Hole / Tree-Bite 3D Pillar Dropout!
            if rng.random() < 0.40:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            # 30% SPT Semantic Dropout
            if rng.random() < 0.30:
                pf = pf.copy()
                pf[:, :, 4:6] = 0.0

            gb = sc["gt_body"][ty : ty + TILE_PX, tx : tx + TILE_PX].copy()
            gd = sc["gt_dist"][ty : ty + TILE_PX, tx : tx + TILE_PX].copy()
            gw = sc["gt_weight"][ty : ty + TILE_PX, tx : tx + TILE_PX].copy()
            gs = sc["gt_seam"][ty : ty + TILE_PX, tx : tx + TILE_PX].copy()
            vm_np = sc["surv"][ty : ty + TILE_PX, tx : tx + TILE_PX].astype(np.float32).copy()
            if fx:
                gb, gd, gw, gs, vm_np = gb[:, ::-1].copy(), gd[:, ::-1].copy(), gw[:, ::-1].copy(), gs[:, ::-1].copy(), vm_np[:, ::-1].copy()
            if fy:
                gb, gd, gw, gs, vm_np = gb[::-1, :].copy(), gd[::-1, :].copy(), gw[::-1, :].copy(), gs[::-1, :].copy(), vm_np[::-1, :].copy()

            r_mod = rng.random()
            drop_dom = r_mod < 0.30
            use_dino = r_mod >= 0.40
            rgb_t, dino_t = None, None
            if not drop_dom:
                rc = np.asarray(sc["rgb_hi"][2 * ty : 2 * (ty + TILE_PX), 2 * tx : 2 * (tx + TILE_PX)], dtype=np.float32) / 255.0
                if fx: rc = rc[:, ::-1, :].copy()
                if fy: rc = rc[::-1, :, :].copy()
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)
                if use_dino:
                    dc = sc["dino_pca"][:, ty // 8 : (ty + TILE_PX) // 8, tx // 8 : (tx + TILE_PX) // 8].copy()
                    if fx: dc = dc[:, :, ::-1].copy()
                    if fy: dc = dc[:, ::-1, :].copy()
                    dino_t = torch.from_numpy(dc).unsqueeze(0).to(dev)

            fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_multimodal(fb, rgb_hi=rgb_t, dino_lr=dino_t, drop_dom=drop_dom)
            loss, st = dual_field_loss(
                out["body_logit"], out["dist_logit"],
                torch.from_numpy(gb).unsqueeze(0).to(dev),
                torch.from_numpy(gd).unsqueeze(0).to(dev),
                torch.from_numpy(gw).unsqueeze(0).to(dev),
                torch.from_numpy(gs).unsqueeze(0).to(dev),
                torch.from_numpy(vm_np).unsqueeze(0).to(dev),
            )
            (loss / accum).backward()
            used += 1
            if used % accum == 0 or step_i == tiles_per_ep:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            for k in acc:
                acc[k] += st[k]
        sched.step()
        if ep in (1, 4, 8, 11, epochs):
            dn = max(used, 1)
            print(
                f"  Ep {ep:02d}/{epochs} ({time.time()-t_ep:4.1f}s) | loss={acc['loss']/dn:.4f} "
                f"body={acc['body']/dn:.4f} dist={acc['dist']/dn:.4f} plateau={acc['plateau']/dn:.4f}",
                flush=True,
            )

    save_dual_field_model(CKPT_OUT, model, meta={"epochs": epochs, "tag": "v7.2-anti-burr-cad"})
    print(f"  [Saved] {CKPT_OUT} (train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    # Full-scene export & Blind-Val + Full-Scene GT comparison on BOTH scenes
    model.eval()
    win, stride = 512, 384
    wy = np.hanning(win).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)

    for sc, v62_p, v7_out_p in [
        (sc_c, OUT_ROOT / "city_v62_multimodal_cad/city_v62_multimodal_cad.gpkg", OUT_ROOT / "city_v7_dual_field_cad/city_v7_dual_field_cad.gpkg"),
        (sc_m, OUT_ROOT / "0825_v62_multimodal_cad/0825-1_v62_multimodal_cad.gpkg", OUT_ROOT / "0825_v7_dual_field_cad/0825-1_v7_dual_field_cad.gpkg"),
    ]:
        t_inf = time.time()
        H, W = sc["H"], sc["W"]
        acc_b = np.zeros((H, W), np.float32)
        acc_d = np.zeros((H, W), np.float32)
        acc_w = np.zeros((H, W), np.float32)
        ys = list(range(0, max(1, H - win + 1), stride))
        ly = ((H - win) // 8) * 8
        if ys[-1] != ly and ly >= 0: ys.append(ly)
        xs = list(range(0, max(1, W - win + 1), stride))
        lx = ((W - win) // 8) * 8
        if xs[-1] != lx and lx >= 0: xs.append(lx)
        with torch.inference_mode():
            for r0 in ys:
                for c0 in xs:
                    if int((sc["grid_idx"][r0 : r0 + win, c0 : c0 + win] >= 0).sum()) < 20:
                        continue
                    pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, win, win)
                    if len(occ) < 20:
                        continue
                    rc = np.asarray(sc["rgb_hi"][2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)], np.float32) / 255.0
                    dc = sc["dino_pca"][:, r0 // 8 : (r0 + win) // 8, c0 // 8 : (c0 + win) // 8]
                    fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), win, win)
                    o = model.forward_multimodal(fb, rgb_hi=torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev), dino_lr=torch.from_numpy(dc).unsqueeze(0).to(dev))
                    acc_b[r0 : r0 + win, c0 : c0 + win] += torch.sigmoid(o["body_logit"][0, 0]).cpu().numpy() * w2d
                    acc_d[r0 : r0 + win, c0 : c0 + win] += torch.sigmoid(o["dist_logit"][0, 0]).cpu().numpy() * w2d
                    acc_w[r0 : r0 + win, c0 : c0 + win] += w2d
        body_map = acc_b / np.maximum(acc_w, 1e-6)
        dist_map = acc_d / np.maximum(acc_w, 1e-6)

        v72_all = filter_low_height_polygons(decode_body_innerdist_watershed(body_map, dist_map, sc["x0"], sc["y0"], outer_first=True), sc["max_hag"], sc["x0"], sc["y0"], RES_M, 1.8)
        gdf62 = gpd.read_file(v62_p)
        v7_out_p.parent.mkdir(parents=True, exist_ok=True)
        gpd.GeoDataFrame({"id": range(len(v72_all))}, geometry=v72_all, crs=gdf62.crs).to_file(v7_out_p, driver="GPKG")

        def _in_bv(p):
            if p is None or p.is_empty or p.centroid.x < sc["split_x"]: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - sc["y0"]) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - sc["x0"]) / RES_M), 0, W - 1))])
        def _in_surv(p):
            if p is None or p.is_empty: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - sc["y0"]) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - sc["x0"]) / RES_M), 0, W - 1))])

        gt_bv = [g for g in sc["gt_polys"] if _in_bv(g)]
        m62_bv = eval_pb(gt_bv, [g for g in gdf62.geometry if _in_bv(g)], sc["x0"], sc["y0"], H, W, sc["split_c"], sc["surv"])
        m72_bv = eval_pb(gt_bv, [g for g in v72_all if _in_bv(g)],        sc["x0"], sc["y0"], H, W, sc["split_c"], sc["surv"])
        gt_fl = [g for g in sc["gt_polys"] if _in_surv(g)]
        m72_fl = eval_pb(gt_fl, [g for g in v72_all if _in_surv(g)],      sc["x0"], sc["y0"], H, W, 0, sc["surv"])

        print(f"\n=== {sc['name']} BLIND-VAL (GT={len(gt_bv)}) | infer={time.time()-t_inf:.1f}s ===", flush=True)
        print(f"  v6.2         : {m62_bv}", flush=True)
        print(f"  v7.2 AntiBurr: {m72_bv}", flush=True)
        print(f"  [FULL GT={len(gt_fl)}] v7.2={m72_fl['pix_iou']} (1to1={m72_fl['n_1to1']}, mrg={m72_fl['n_merged']}, spl={m72_fl['n_split']}, fn={m72_fl['n_fn']}, fp={m72_fl['n_fp']}, polis={m72_fl['med_polis']}, ang={m72_fl['med_non_ortho_deg']})", flush=True)

        ys_c = sorted([g.centroid.y for g in gt_bv])
        fig, axes = plt.subplots(2, 3, figsize=(16, 11), dpi=130)
        for row, q in enumerate([0.30, 0.80]):
            yc = ys_c[int(q * (len(ys_c) - 1))]
            sub_x = [g.centroid.x for g in gt_bv if abs(g.centroid.y - yc) < 80]
            xc = float(np.median(sub_x)) if sub_x else sc["split_x"] + 80.0
            rx0, ry0 = max(sc["split_x"], xc - 75.0), max(sc["y0"] + 1.0, yc - 75.0)
            rx1, ry1 = min(sc["x0"] + W * RES_M - 1.0, rx0 + 150.0), min(sc["y0"] + H * RES_M - 1.0, ry0 + 150.0)
            patch = np.asarray(sc["rgb_hi"][int((ry0 - sc["y0"]) / 0.1):int((ry1 - sc["y0"]) / 0.1), int((rx0 - sc["x0"]) / 0.1):int((rx1 - sc["x0"]) / 0.1)])
            rb = box(rx0, ry0, rx1, ry1)
            for col, (lbl, polys, color) in enumerate([
                (f"{sc['name']} BV-{row+1} | GT", gt_bv, "#ffe600"),
                ("v6.2 (Cyan)", [g for g in gdf62.geometry if _in_bv(g)], "#00f0ff"),
                ("v7.2 Anti-Burr + Ortho (Lime)", [g for g in v72_all if _in_bv(g)], "#39ff14"),
            ]):
                ax = axes[row, col]
                ax.imshow(patch, extent=[rx0, rx1, ry1, ry0])
                if col > 0:
                    for g in gt_bv:
                        if g.intersects(rb): ax.plot(*g.exterior.xy, color="#ffe600", lw=0.8, ls="--", alpha=0.7)
                n = 0
                for g in polys:
                    if g.intersects(rb): ax.plot(*g.exterior.xy, color=color, lw=1.5); n += 1
                ax.set_xlim(rx0, rx1); ax.set_ylim(ry1, ry0); ax.set_xticks([]); ax.set_yticks([])
                ax.set_title(f"{lbl} (n={n})", fontsize=10, fontweight="bold")
        plt.tight_layout()
        plt.savefig(ART_DIR / f"{sc['name']}_v72_anti_burr_qc.png", bbox_inches="tight")
        plt.close(fig)
        del body_map, dist_map
        gc.collect()

    print(f"\nALL DONE in {(time.time()-t0)/60.0:.1f} min -> {ART_DIR}", flush=True)


if __name__ == "__main__":
    main()
