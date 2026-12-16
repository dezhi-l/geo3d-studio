#!/usr/bin/env python3
"""v7.4 No-DINO Warm-Start Joint Fine-Tuning (0825-1 + City):
  - ZERO DINOv3 ViT / ZERO 1.60m PCA cache (`dino_dim=0`, full 32-ch 0.10m RGB PixelUnshuffle encoder)
  - Warm-starts all matching 3D PFN + Res-FPN + Dual-Field heads from `weights/v7_dual_field_joint.pt`
  - 40% Roof-Hole 3D Pillar Dropout + 30% SPT Semantic Dropout + 30% No-DOM Dropout
  - Evaluates Blind-Val + Full-Scene with v7.3.1 Slim Pure-Geometry Topo Phase 2 on BOTH scenes.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.cad_refine_loop import refine_topology_pure_geometry
from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import (
    DualFieldFPNNet,
    apply_roof_hole_dropout,
    build_body_and_inner_dist_targets,
    decode_body_innerdist_watershed,
    dual_field_loss,
    filter_tree_fp_polygons,
    save_dual_field_model,
)
from pipeline.pfn_hisup_3d import RES_M, TILE_PX, filter_low_height_polygons, get_tile_pillars

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_IN = WEIGHTS_DIR / "v7_dual_field_joint.pt"
CKPT_OUT = WEIGHTS_DIR / "v74_dual_field_nodino_joint.pt"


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
    nfp = sum(1 for h in ph if not h)
    return dict(
        pix_iou=round(pix_iou, 4), pix_p=round(pix_p, 4), pix_r=round(pix_r, 4),
        n_gt=len(gt_p), n_pred=len(pr_p), n_1to1=n1, n_merged=nm, n_split=ns, n_fn=nfn, n_fp=nfp,
    )


def load_sc(name, rgb_p, gt_raw, split_x, is_city):
    z = np.load(CACHE_DIR / f"pfn6d_hag_softprob_{name}.npz")
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    pf, pv, gidx = z["pil_feat"], z["pil_valid"], z["grid_idx"]
    z.close()
    valid_b = pv > 0.5
    hag_raw = np.where(valid_b, np.expm1(np.clip(pf[:, :, 0] * 4.0, 0.0, 5.0)), 0.0).max(axis=1).astype(np.float32)
    denom = np.maximum(valid_b.sum(axis=1).astype(np.float32), 1.0)
    pb_raw = ((pf[:, :, 4] * valid_b).sum(axis=1) / denom).astype(np.float32)
    pv_raw = ((pf[:, :, 5] * valid_b).sum(axis=1) / denom).astype(np.float32)

    max_hag = np.zeros((H, W), np.float32)
    p_bldg_map = np.zeros((H, W), np.float32)
    p_veg_map = np.zeros((H, W), np.float32)
    occ_m = gidx >= 0
    idx = gidx[occ_m]
    max_hag[occ_m] = hag_raw[idx]
    p_bldg_map[occ_m] = pb_raw[idx]
    p_veg_map[occ_m] = pv_raw[idx]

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
        pil_feat=pf, pil_valid=pv, grid_idx=gidx, max_hag=max_hag, p_bldg_map=p_bldg_map, p_veg_map=p_veg_map,
        rgb_hi=rgb_hi, surv=surv,
        gt_body=targets["gt_body"], gt_dist=targets["gt_dist"], gt_weight=targets["gt_weight"], gt_seam=targets["gt_seam"],
        gt_polys=gt_polys, bldg_centers=bldg_centers, seam_pts=seam_pts, neg_tiles=neg_tiles,
    )


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"=== v7.4 No-DINO Warm-Start Joint Fine-Tuning (3D + 0.10m RGB ONLY) | dev={dev} ===", flush=True)

    gt_m = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_c, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))
    sc_m = load_sc("0825-1", WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", gt_m, SPLIT_M, False)
    sc_c = load_sc("city",   WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",               gt_c, SPLIT_C, True)
    print(f"  Loaded both scenes (ZERO DINOv3!) in {time.time()-t0:.1f}s", flush=True)

    # Create dino_dim=0 DualFieldFPNNet and warm-start all matching shared weights from v7_dual_field_joint.pt
    model = DualFieldFPNNet(dino_dim=0).to(dev)
    ck = torch.load(CKPT_IN, map_location="cpu", weights_only=False)
    src = ck["state_dict"]
    dst = model.state_dict()
    loaded = 0
    for k, v in src.items():
        if k in dst and dst[k].shape == v.shape:
            dst[k] = v.to(dev)
            loaded += 1
    model.load_state_dict(dst, strict=False)
    print(f"  Warm-started {loaded}/{len(dst)} tensors from {CKPT_IN.name} (rgb_edge freshly expanded 16->32 ch)", flush=True)

    epochs = 14
    tiles_per_ep = 240
    accum = 4
    # Slightly higher LR for freshly expanded rgb_edge, gentle LR for warm-started backbone
    rgb_params = list(model.rgb_edge.parameters()) + list(model.gate_conv.parameters())
    rgb_ids = {id(p) for p in rgb_params}
    base_params = [p for p in model.parameters() if id(p) not in rgb_ids]
    opt = torch.optim.AdamW(
        [{"params": base_params, "lr": 1.5e-4}, {"params": rgb_params, "lr": 6.0e-4}],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-5)
    rng = np.random.default_rng(74)

    t_tr = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.time()
        acc = {"loss": 0.0, "body": 0.0, "dist": 0.0, "plateau": 0.0}
        used = 0
        for step_i in range(1, tiles_per_ep + 1):
            sc = sc_m if rng.random() < 0.50 else sc_c
            H, W, split_c = sc["H"], sc["W"], sc["split_c"]
            u = rng.random()
            if u < 0.35 and sc["seam_pts"]:
                cy, cx = sc["seam_pts"][int(rng.integers(len(sc["seam_pts"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, max(0, split_c - TILE_PX)))
            elif u < 0.85 and sc["bldg_centers"]:
                cy, cx = sc["bldg_centers"][int(rng.integers(len(sc["bldg_centers"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, max(0, split_c - TILE_PX)))
            elif sc["neg_tiles"]:
                r0, c0 = sc["neg_tiles"][int(rng.integers(len(sc["neg_tiles"])))]
            else:
                r0 = int(rng.integers(0, H - TILE_PX + 1))
                c0 = int(rng.integers(0, max(1, split_c - TILE_PX + 1)))
            r0 = (r0 // 8) * 8
            c0 = (c0 // 8) * 8

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, TILE_PX, TILE_PX)
            if len(occ) < 40:
                continue
            pf = pf.copy()
            pv = pv.copy()
            occ = occ.copy()
            gb = sc["gt_body"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()
            gd = sc["gt_dist"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()
            gw = sc["gt_weight"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()
            gs = sc["gt_seam"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()
            vm_np = sc["surv"][r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].astype(np.float32).copy()

            if rng.random() < 0.40:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            if rng.random() < 0.30:
                pf[:, :, 4:6] = 0.0

            fl_h = bool(rng.random() < 0.5)
            fl_v = bool(rng.random() < 0.5)
            if fl_h:
                occ[:, 1] = TILE_PX - 1 - occ[:, 1]
                gb, gd, gw, gs, vm_np = gb[:, ::-1].copy(), gd[:, ::-1].copy(), gw[:, ::-1].copy(), gs[:, ::-1].copy(), vm_np[:, ::-1].copy()
            if fl_v:
                occ[:, 0] = TILE_PX - 1 - occ[:, 0]
                gb, gd, gw, gs, vm_np = gb[::-1, :].copy(), gd[::-1, :].copy(), gw[::-1, :].copy(), gs[::-1, :].copy(), vm_np[::-1, :].copy()

            drop_dom = bool(rng.random() < 0.30)
            rgb_t = None
            if not drop_dom:
                rc = np.asarray(sc["rgb_hi"][2 * r0 : 2 * (r0 + TILE_PX), 2 * c0 : 2 * (c0 + TILE_PX)], np.float32) / 255.0
                if fl_h: rc = rc[:, ::-1, :].copy()
                if fl_v: rc = rc[::-1, :, :].copy()
                rc = np.clip(rc * float(rng.uniform(0.85, 1.15)) + float(rng.uniform(-0.04, 0.04)), 0.0, 1.0).astype(np.float32)
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)

            fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_multimodal(fb, rgb_hi=rgb_t, dino_lr=None, drop_dom=drop_dom)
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

    save_dual_field_model(CKPT_OUT, model, meta={"epochs": epochs, "tag": "v7.4-nodino-slim-release", "dino_dim": 0})
    print(f"  [Saved] {CKPT_OUT} (train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    # Evaluate on BOTH scenes (Blind-Val + Full-Scene)
    model.eval()
    win, stride = 512, 384
    wy = np.hanning(win).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)

    for sc in [sc_m, sc_c]:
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
                    fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), win, win)
                    o = model.forward_multimodal(fb, rgb_hi=torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev), dino_lr=None)
                    acc_b[r0 : r0 + win, c0 : c0 + win] += torch.sigmoid(o["body_logit"][0, 0]).cpu().numpy() * w2d
                    acc_d[r0 : r0 + win, c0 : c0 + win] += torch.sigmoid(o["dist_logit"][0, 0]).cpu().numpy() * w2d
                    acc_w[r0 : r0 + win, c0 : c0 + win] += w2d
        body_map = acc_b / np.maximum(acc_w, 1e-6)
        dist_map = acc_d / np.maximum(acc_w, 1e-6)

        raw = decode_body_innerdist_watershed(body_map, dist_map, sc["x0"], sc["y0"], res_m=RES_M, outer_first=True, saddle_thresh=0.35)
        dec = filter_low_height_polygons(raw, sc["max_hag"], sc["x0"], sc["y0"], res_m=RES_M, min_hag_m=1.8)
        dec = filter_tree_fp_polygons(dec, sc["p_bldg_map"], sc["p_veg_map"], sc["x0"], sc["y0"], res_m=RES_M, max_pb=0.18, min_pv=0.55)
        final_p, p2_st = refine_topology_pure_geometry(dec, res_m=RES_M)

        def _in_bv(p):
            if p is None or p.is_empty or p.centroid.x < sc["split_x"]: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - sc["y0"]) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - sc["x0"]) / RES_M), 0, W - 1))])
        def _in_surv(p):
            if p is None or p.is_empty: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - sc["y0"]) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - sc["x0"]) / RES_M), 0, W - 1))])

        gt_bv = [g for g in sc["gt_polys"] if _in_bv(g)]
        m_bv = eval_pb(gt_bv, [g for g in final_p if _in_bv(g)], sc["x0"], sc["y0"], H, W, sc["split_c"], sc["surv"])
        gt_fl = [g for g in sc["gt_polys"] if _in_surv(g)]
        m_fl = eval_pb(gt_fl, [g for g in final_p if _in_surv(g)], sc["x0"], sc["y0"], H, W, 0, sc["surv"])
        print(f"\n=== {sc['name']} v7.4 No-DINO | infer={time.time()-t_inf:.1f}s | p2={p2_st} ===", flush=True)
        print(f"  BLIND-VAL: {m_bv}", flush=True)
        print(f"  FULL-GT  : {m_fl}", flush=True)


if __name__ == "__main__":
    main()
