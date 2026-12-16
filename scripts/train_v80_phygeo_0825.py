#!/usr/bin/env python3
"""First-Principles v8.0 PhyGeo-Arrange Training & Verification on 0825-1 (`scripts/train_v80_phygeo_0825.py`).

Tests the 3 First-Principles upgrades end-to-end on `0825-1` (strictly holding out Blind-Val `x >= 611550`):
  1. Physics-Complete 8D HAG-Stratified 3D Pillars (`[log1p(HAG)/4, nx, ny, |nz|, plan, scat, p_bldg, p_veg]`);
  2. Scale-Invariant `0.10m` Party-Wall Line Field `P_seam` + 2D Boundary Attraction Field `AFM (Δx, Δy)`
     + Paint-Immune Decoupled `D_inner`;
  3. 2D Planar Line-Arrangement + Exact Dinic Max-Flow Min-Cut Vectorizer (`decode_planar_arrangement_cad`).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.cgal_regularize import decode_hysteresis_cgal
from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import (
    apply_canopy_rgb_occlusion,
    apply_roof_hole_dropout,
    build_gt_tangent_map,
    ffl_loss,
)
from pipeline.pfn_hisup_3d import RES_M, TILE_PX, get_tile_pillars
from pipeline.phygeo_net import (
    PhyGeoNet,
    build_or_load_8d_signed_normal_pillars,
    build_phygeo_targets,
    compute_tile_afm_targets,
    extract_roof_plane_maps_from_8d_pillars,
    flip_8d_pillars,
    phygeo_loss,
    save_phygeo_model,
)
from pipeline.planar_arrange import decode_planar_arrangement_cad
from scripts.train_v75_slim import SPLIT_M, apply_radiometric_aug, eval_pb


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--tiles-per-ep", type=int, default=180)
    ap.add_argument("--warm-start", type=str, default="")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--afm-w", type=float, default=0.0)
    ap.add_argument("--tta", action="store_true", default=True)
    ap.add_argument("--export-gpkg", type=str, default="/Users/daryl/Desktop/0825-1_v80_phygeo_arrange.gpkg")
    args = ap.parse_args()

    s = 2
    out_res = RES_M / s  # 0.10m/px
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    t0 = time.time()
    p8 = build_or_load_8d_signed_normal_pillars("0825-1", CACHE_DIR)
    x0, y0, H, W = float(p8["x0"]), float(p8["y0"]), int(p8["H"]), int(p8["W"])
    pil_feat, pil_valid, grid_idx = p8["pil_feat"], p8["pil_valid"], p8["grid_idx"]
    print(f"[1/4] 8D Signed-Normal Pillars ready in {time.time()-t0:.1f}s | shape={pil_feat.shape}", flush=True)

    rgb_hi = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")
    gt_raw = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_polys = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_raw if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 2.0
    ]

    Ho, Wo = H * s, W * s
    t1 = time.time()
    targets = build_phygeo_targets(gt_polys, x0, y0, Ho, Wo, res_m=out_res, trunc_m=2.20, max_inst_w=6.0)
    gt_tx, gt_ty, gt_bnd = build_gt_tangent_map(gt_polys, x0, y0, H, W, res_m=RES_M)
    surv = np.ones((H, W), dtype=bool)
    split_c = (int(round((SPLIT_M - x0) / RES_M)) // 8) * 8
    print(f"[2/4] 0.10m PhyGeo targets built in {time.time()-t1:.1f}s | seam_line_px={int(targets['gt_seam_line'].sum())}", flush=True)

    bldg_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if 0 <= int(round((g.centroid.x - x0) / RES_M)) < split_c - 24
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
    ]
    large_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if g.area >= 120.0
        and 0 <= int(round((g.centroid.x - x0) / RES_M)) < split_c - 24
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
    ]
    seam_lr = targets["gt_seam_line"][::s, ::s] | (targets["gt_seam_line"][1::s, 1::s])
    body_lr = targets["gt_body"][::s, ::s]
    sy, sx = np.where(seam_lr[:, : max(1, split_c - 24)] > 0)
    if len(sy) > 6000:
        sel = np.random.default_rng(0).choice(len(sy), size=6000, replace=False)
        sy, sx = sy[sel], sx[sel]
    seam_pts = list(zip(sy.tolist(), sx.tolist()))
    neg_tiles = [
        (ty, tx)
        for ty in range(0, H - TILE_PX + 1, TILE_PX // 2)
        for tx in range(0, split_c - TILE_PX + 1, TILE_PX // 2)
        if int((grid_idx[ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) >= 400
        and not np.any(body_lr[ty : ty + TILE_PX, tx : tx + TILE_PX] > 0)
    ]

    model = PhyGeoNet(pretrained_convnext=True, out_scale=s).to(dev)
    warm_p = Path(args.warm_start) if args.warm_start else (
        WEIGHTS_DIR / "v75_hr0p1m_convnext_0825.pt"
        if (WEIGHTS_DIR / "v75_hr0p1m_convnext_0825.pt").exists()
        else WEIGHTS_DIR / "v75_slim_convnext_0825.pt"
    )
    loaded = model.warm_start_from_v75(warm_p)
    print(
        f"[3/4] PhyGeoNet ({sum(p.numel() for p in model.parameters())/1e6:.2f}M) | warm_started={loaded} from {warm_p.name} | epochs={args.epochs} lr_scale={args.lr_scale} afm_w={args.afm_w} large_roofs={len(large_centers)}",
        flush=True,
    )

    cn_params = list(model.cn_s1.parameters()) + list(model.cn_s2.parameters()) + list(model.cn_s3.parameters())
    fast_params = (
        list(model.pfn.parameters())
        + list(model.hr_fuse_dist.parameters())
        + list(model.head_dist.parameters())
        + list(model.head_seam.parameters())
        + list(model.head_afm.parameters())
    )
    special_ids = {id(p) for p in cn_params} | {id(p) for p in fast_params}
    base_params = [p for p in model.parameters() if id(p) not in special_ids]

    lrs = float(args.lr_scale)
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.0e-4 * lrs},
            {"params": cn_params, "lr": 6.0e-5 * lrs},
            {"params": fast_params, "lr": 7.5e-4 * lrs},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)
    accum = 4
    rng = np.random.default_rng(80)
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.time()
        a_tot = a_seam = a_afm = 0.0
        used = 0
        for step_i in range(1, args.tiles_per_ep + 1):
            u = rng.random()
            if u < 0.22 and neg_tiles:
                r0, c0 = neg_tiles[int(rng.integers(len(neg_tiles)))]
            elif u < 0.37 and large_centers:
                # 15% Large single-roof buildings (>= 120 m^2) -> reinforces P_seam=0 & flat D_inner=1 on big roofs!
                cy, cx = large_centers[int(rng.integers(len(large_centers)))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, max(0, split_c - TILE_PX)))
            elif u < 0.68 and seam_pts:
                cy, cx = seam_pts[int(rng.integers(len(seam_pts)))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, max(0, split_c - TILE_PX)))
            else:
                cy, cx = bldg_centers[int(rng.integers(len(bldg_centers)))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, max(0, split_c - TILE_PX)))
            r0, c0 = (r0 // 8) * 8, (c0 // 8) * 8

            pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, r0, c0, TILE_PX, TILE_PX)
            if len(occ) < 40:
                continue
            pf, pv, occ = pf.copy(), pv.copy(), occ.copy()
            r0o, c0o, tpo = r0 * s, c0 * s, TILE_PX * s
            gb = targets["gt_body"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gd = targets["gt_dist"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gw = targets["gt_weight"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gs_band = targets["gt_seam"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            gs_line = targets["gt_seam_line"][r0o : r0o + tpo, c0o : c0o + tpo].astype(np.float32).copy()
            w1px = targets["gt_wall_1px"][r0o : r0o + tpo, c0o : c0o + tpo].copy()
            vm = np.ones((tpo, tpo), dtype=np.float32)
            tx = gt_tx[r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()
            ty = gt_ty[r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()
            bm = gt_bnd[r0 : r0 + TILE_PX, c0 : c0 + TILE_PX].copy()

            if rng.random() < 0.40:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            if rng.random() < 0.25:
                pf[:, :, 6:8] = 0.0  # SPT semantic prob dropout on 8D channels [6:p_bldg, 7:p_veg]

            fl_h, fl_v = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            pf, occ = flip_8d_pillars(pf, occ, TILE_PX, TILE_PX, fl_h=fl_h, fl_v=fl_v)
            if fl_h:
                gb, gd, gw = gb[:, ::-1].copy(), gd[:, ::-1].copy(), gw[:, ::-1].copy()
                gs_band, gs_line, w1px = gs_band[:, ::-1].copy(), gs_line[:, ::-1].copy(), w1px[:, ::-1].copy()
                bm = bm[:, ::-1].copy()
                tx, ty = -tx[:, ::-1].copy(), ty[:, ::-1].copy()
            if fl_v:
                gb, gd, gw = gb[::-1, :].copy(), gd[::-1, :].copy(), gw[::-1, :].copy()
                gs_band, gs_line, w1px = gs_band[::-1, :].copy(), gs_line[::-1, :].copy(), w1px[::-1, :].copy()
                bm = bm[::-1, :].copy()
                tx, ty = tx[::-1, :].copy(), -ty[::-1, :].copy()

            afm_gt, afm_band = compute_tile_afm_targets(w1px, res_m=out_res, trunc_m=0.80)

            drop_dom = bool(rng.random() < 0.25)
            rgb_t = None
            if not drop_dom:
                rc = np.asarray(rgb_hi[2 * r0 : 2 * (r0 + TILE_PX), 2 * c0 : 2 * (c0 + TILE_PX)], np.float32) / 255.0
                if fl_h:
                    rc = rc[:, ::-1, :].copy()
                if fl_v:
                    rc = rc[::-1, :, :].copy()
                if rng.random() < 0.25 and np.any(gb > 0.5):
                    rc = apply_canopy_rgb_occlusion(rc, gb, rng=rng, max_patches=2)
                rc = apply_radiometric_aug(rc, rng)
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)

            fb = model.encode_bev(
                torch.from_numpy(pf).to(dev),
                torch.from_numpy(pv).to(dev),
                torch.from_numpy(occ).to(dev),
                TILE_PX,
                TILE_PX,
            )
            out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=drop_dom, return_ff=True)
            l_pg, st = phygeo_loss(
                out,
                torch.from_numpy(gb).unsqueeze(0).to(dev),
                torch.from_numpy(gd).unsqueeze(0).to(dev),
                torch.from_numpy(gw).unsqueeze(0).to(dev),
                torch.from_numpy(gs_band).unsqueeze(0).to(dev),
                torch.from_numpy(gs_line).unsqueeze(0).to(dev),
                torch.from_numpy(afm_gt).unsqueeze(0).to(dev),
                torch.from_numpy(afm_band).unsqueeze(0).to(dev),
                torch.from_numpy(vm).unsqueeze(0).to(dev),
                ohem_bg_w=3.0,
                seam_zero_w=2.0,
                afm_w=args.afm_w,
            )
            l_ff = ffl_loss(
                out["ff_pred"],
                torch.from_numpy(tx).unsqueeze(0).to(dev),
                torch.from_numpy(ty).unsqueeze(0).to(dev),
                torch.from_numpy(bm).unsqueeze(0).to(dev),
                torch.from_numpy(gb[::s, ::s].copy()).unsqueeze(0).to(dev),
            )
            loss = l_pg + 0.5 * l_ff
            (loss / accum).backward()
            used += 1
            if used % accum == 0 or step_i == args.tiles_per_ep:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            a_tot += float(loss.detach().item())
            a_seam += st["seam"]
            a_afm += st["afm"]
        sched.step()
        if ep in (1, 4, 8, 12, args.epochs):
            print(
                f"  Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:4.1f}s) | loss={a_tot/max(used,1):.4f} seam={a_seam/max(used,1):.4f} afm={a_afm/max(used,1):.4f}",
                flush=True,
            )

    ckpt_out = WEIGHTS_DIR / "v80_phygeo_0825.pt"
    save_phygeo_model(ckpt_out, model, meta={"scenes": "0825-1", "epochs": args.epochs, "tag": "v8.0-phygeo-arrange"})
    print(f"  [Saved] {ckpt_out} (train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    # [4/4] Full-Scene & Blind-Val Evaluation (1x, 4x TTA, Pure-3D, Contours vs Planar Arrangement!)
    model.eval()
    win, stride = 512, 384
    wino = win * s
    wy = np.hanning(wino).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)
    ys = list(range(0, max(1, H - win + 1), stride))
    if ys[-1] != ((H - win) // 8) * 8:
        ys.append(((H - win) // 8) * 8)
    xs = list(range(0, max(1, W - win + 1), stride))
    if xs[-1] != ((W - win) // 8) * 8:
        xs.append(((W - win) // 8) * 8)

    def infer_phygeo(use_rgb: bool, tta: bool = False):
        t_i = time.time()
        flips = [(False, False), (True, False), (False, True), (True, True)] if tta else [(False, False)]
        acc_b = np.zeros((Ho, Wo), np.float32)
        acc_d = np.zeros((Ho, Wo), np.float32)
        acc_s = np.zeros((Ho, Wo), np.float32)
        acc_a = np.zeros((2, Ho, Wo), np.float32)
        acc_w = np.zeros((Ho, Wo), np.float32)
        with torch.inference_mode():
            for r0 in ys:
                for c0 in xs:
                    if int((grid_idx[r0 : r0 + win, c0 : c0 + win] >= 0).sum()) < 20:
                        continue
                    pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, r0, c0, win, win)
                    if len(occ) < 20:
                        continue
                    rc_base = (
                        np.asarray(rgb_hi[2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)], np.float32) / 255.0
                        if use_rgb
                        else None
                    )
                    bp_sum = np.zeros((wino, wino), np.float32)
                    dp_sum = np.zeros((wino, wino), np.float32)
                    sp_sum = np.zeros((wino, wino), np.float32)
                    ap_sum = np.zeros((2, wino, wino), np.float32)
                    for fl_h, fl_v in flips:
                        pf_f, occ_f = flip_8d_pillars(pf, occ, win, win, fl_h=fl_h, fl_v=fl_v)
                        rgb_t = None
                        if use_rgb and rc_base is not None:
                            rc_f = rc_base
                            if fl_h:
                                rc_f = rc_f[:, ::-1, :]
                            if fl_v:
                                rc_f = rc_f[::-1, :, :]
                            rgb_t = torch.from_numpy(rc_f.copy()).permute(2, 0, 1).unsqueeze(0).to(dev)
                        fb = model.encode_bev(
                            torch.from_numpy(pf_f).to(dev),
                            torch.from_numpy(pv).to(dev),
                            torch.from_numpy(occ_f).to(dev),
                            win,
                            win,
                        )
                        out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=not use_rgb, return_ff=False)
                        bp = torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy()
                        dp = torch.sigmoid(out["dist_logit"][0, 0]).cpu().numpy()
                        sp = torch.sigmoid(out["seam_logit"][0, 0]).cpu().numpy()
                        ap = out["afm_pred"][0].cpu().numpy()
                        if fl_v:
                            bp, dp, sp = bp[::-1, :], dp[::-1, :], sp[::-1, :]
                            ap = ap[:, ::-1, :].copy()
                            ap[1] = -ap[1]
                        if fl_h:
                            bp, dp, sp = bp[:, ::-1], dp[:, ::-1], sp[:, ::-1]
                            ap = ap[:, :, ::-1].copy()
                            ap[0] = -ap[0]
                        bp_sum += bp
                        dp_sum += dp
                        sp_sum += sp
                        ap_sum += ap
                    nf = float(len(flips))
                    r0o, c0o = r0 * s, c0 * s
                    acc_b[r0o : r0o + wino, c0o : c0o + wino] += (bp_sum / nf) * w2d
                    acc_d[r0o : r0o + wino, c0o : c0o + wino] += (dp_sum / nf) * w2d
                    acc_s[r0o : r0o + wino, c0o : c0o + wino] += (sp_sum / nf) * w2d
                    acc_a[:, r0o : r0o + wino, c0o : c0o + wino] += (ap_sum / nf) * w2d[None, :, :]
                    acc_w[r0o : r0o + wino, c0o : c0o + wino] += w2d
        denom = np.maximum(acc_w, 1e-6)
        return acc_b / denom, acc_d / denom, acc_s / denom, acc_a / denom[None, :, :], time.time() - t_i

    hag_map, norm_map = extract_roof_plane_maps_from_8d_pillars(pil_feat, pil_valid, grid_idx)
    bm1, dm1, sm1, am1, dt1 = infer_phygeo(True, tta=False)
    bm3d, dm3d, sm3d, am3d, dt3d = infer_phygeo(False, tta=False)

    p_1x_cgal = decode_hysteresis_cgal(bm1, dm1, x0, y0, res_m=out_res, hi_thresh=0.45, lo_thresh=0.15, dist_thresh=0.50, split_core_min_m2=1.0)
    p_1x_arr = decode_planar_arrangement_cad(bm1, dm1, x0, y0, res_m=out_res, seam_prob=sm1, afm_pred=None, roof_hag=hag_map, roof_norm=norm_map)
    p_3d_arr = decode_planar_arrangement_cad(bm3d, dm3d, x0, y0, res_m=out_res, seam_prob=sm3d, afm_pred=None, roof_hag=hag_map, roof_norm=norm_map)

    rows = [
        ("v8.0 PhyGeo + Old CGAL Contours (1x)", p_1x_cgal, dt1),
        ("v8.0 PhyGeo-Arrange (1x 8D+RGB)", p_1x_arr, dt1),
        ("v8.0 PhyGeo-Arrange (1x Pure-8D-3D)", p_3d_arr, dt3d),
    ]
    p_best = p_1x_arr
    if args.tta:
        bmt, dmt, smt, amt, dtt = infer_phygeo(True, tta=True)
        p_tta_arr = decode_planar_arrangement_cad(bmt, dmt, x0, y0, res_m=out_res, seam_prob=smt, afm_pred=None, roof_hag=hag_map, roof_norm=norm_map)
        rows.insert(2, ("v8.0 PhyGeo-Arrange (4x TTA 8D+RGB)", p_tta_arr, dtt))
        p_best = p_tta_arr

    gt_bv = [g for g in gt_polys if g.centroid.x >= SPLIT_M]
    print("\n=== [4/4] 0825-1 First-Principles v8.0 PhyGeo-Arrange Verification ===", flush=True)
    for lbl, pl, dt in rows:
        mbv = eval_pb(gt_bv, [p for p in pl if p.centroid.x >= SPLIT_M], x0, y0, H, W, split_c, surv)
        mfl = eval_pb(gt_polys, pl, x0, y0, H, W, 0, surv)
        nv = [len(p.exterior.coords) - 1 for p in pl]
        big = max(pl, key=lambda p: p.area)
        print(
            f"  {lbl:38s} ({dt:4.1f}s) | BV: iou={mbv['pix_iou']} 1to1={mbv['n_1to1']:3d} mrg={mbv['n_merged']:2d} spl={mbv['n_split']:2d} fn={mbv['n_fn']:2d} fp={mbv['n_fp']:2d} polis={mbv['med_polis']} | "
            f"FULL: iou={mfl['pix_iou']} P={mfl['pix_p']} R={mfl['pix_r']} 1to1={mfl['n_1to1']:3d} mrg={mfl['n_merged']:3d} spl={mfl['n_split']:2d} fn={mfl['n_fn']:2d} fp={mfl['n_fp']:2d} polis={mfl['med_polis']} | "
            f"4v={sum(v==4 for v in nv)} >=10v={sum(v>=10 for v in nv)} | 90m_fac={big.area:.1f}m2({len(big.exterior.coords)-1}v)",
            flush=True,
        )

    if args.export_gpkg:
        out_gpkg = Path(args.export_gpkg)
        gpd.GeoDataFrame(
            {"id": range(1, len(p_best) + 1), "area_m2": [round(p.area, 2) for p in p_best]},
            geometry=p_best,
            crs="EPSG:4543",
        ).to_file(out_gpkg, driver="GPKG")
        print(f"  [Exported] {out_gpkg} ({len(p_best)} buildings, EPSG:4543)", flush=True)


if __name__ == "__main__":
    main()
