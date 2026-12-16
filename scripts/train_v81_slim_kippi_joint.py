#!/usr/bin/env python3
"""v8.1 Slim-KIPPI Joint Dual-Scene Training & Verification (`0825-1` + `City`).

Trains the ultra-clean 2-head `SlimConvNeXtDualFieldNet(in_dim=8, out_scale=2, dist_use_rgb_fine=False)`
jointly on `0825-1` (rural villages + 90m factory, Blind-Val `x >= 611550`) and `City` (dense urban
high-rises + courtyards, Blind-Val `x >= 549050`), then evaluates BOTH scenes with `decode_hysteresis_kippi`!
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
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
from pipeline.pfn_hisup_3d import RES_M, TILE_PX, get_tile_pillars
from pipeline.phygeo_net import build_or_load_8d_signed_normal_pillars, flip_8d_pillars
from run_v81_kippi import infer_dual_field_maps
from scripts.train_v75_slim import SPLIT_C, SPLIT_M, apply_radiometric_aug, eval_pb


def load_8d_scene(name: str, rgb_p: Path, gt_raw, split_x: float, is_city: bool, crs: str) -> dict:
    t0 = time.time()
    p8 = build_or_load_8d_signed_normal_pillars(name, CACHE_DIR)
    x0, y0, H, W = float(p8["x0"]), float(p8["y0"]), int(p8["H"]), int(p8["W"])
    pf, pv, gidx = p8["pil_feat"], p8["pil_valid"], p8["grid_idx"]
    rgb_hi = np.load(rgb_p, mmap_mode="r")
    surv = (
        cv2.resize(
            np.asarray(np.load(WORKSPACE_ROOT / "run_obj01_a/cache/surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8),
            (W, H),
            interpolation=cv2.INTER_NEAREST,
        )
        > 0
        if is_city
        else np.ones((H, W), bool)
    )
    gt_polys = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_raw
        if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 2.0
    ]
    s = 2
    out_res = RES_M / s  # 0.10m
    Ho, Wo = H * s, W * s
    targets = build_body_and_inner_dist_targets(gt_polys, x0, y0, Ho, Wo, res_m=out_res, trunc_m=2.20, max_inst_w=6.0)
    # Keep float16 in RAM for large 13900x16000 City arrays
    gt_dist_f16 = targets["gt_dist"].astype(np.float16)
    gt_weight_f16 = targets["gt_weight"].astype(np.float16)
    gt_tx, gt_ty, gt_bnd = build_gt_tangent_map(gt_polys, x0, y0, H, W, res_m=RES_M)
    split_c = (int(round((split_x - x0) / RES_M)) // 8) * 8

    bldg_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if 0 <= int(round((g.centroid.x - x0) / RES_M)) < split_c - 24
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
        and surv[int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M))]
    ]
    large_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if g.area >= 120.0
        and 0 <= int(round((g.centroid.x - x0) / RES_M)) < split_c - 24
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
        and surv[int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M))]
    ]
    seam_lr = targets["gt_seam"][::s, ::s]
    body_lr = targets["gt_body"][::s, ::s]
    sy, sx = np.where((seam_lr[:, : max(1, split_c - 24)] > 0) & surv[:, : max(1, split_c - 24)])
    if len(sy) > 6000:
        sel = np.random.default_rng(0).choice(len(sy), size=6000, replace=False)
        sy, sx = sy[sel], sx[sel]
    neg_tiles = [
        (ty, tx)
        for ty in range(0, H - TILE_PX + 1, TILE_PX // 2)
        for tx in range(0, split_c - TILE_PX + 1, TILE_PX // 2)
        if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() >= 0.35
        and int((gidx[ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) >= 400
        and not np.any(body_lr[ty : ty + TILE_PX, tx : tx + TILE_PX] > 0)
    ]
    print(
        f"  [Loaded {name}] {H}x{W} (0.20m) -> {Ho}x{Wo} (0.10m) | gt={len(gt_polys)} | train_bldgs={len(bldg_centers)} | large={len(large_centers)} | neg_tiles={len(neg_tiles)} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return dict(
        name=name, crs=crs, x0=x0, y0=y0, H=H, W=W, split_x=split_x, split_c=split_c,
        pil_feat=pf, pil_valid=pv, grid_idx=gidx, rgb_hi=rgb_hi, surv=surv,
        gt_body=targets["gt_body"], gt_dist=gt_dist_f16, gt_weight=gt_weight_f16, gt_seam=targets["gt_seam"],
        gt_tx=gt_tx, gt_ty=gt_ty, gt_bnd=gt_bnd, gt_polys=gt_polys,
        bldg_centers=bldg_centers, large_centers=large_centers,
        seam_pts=list(zip(sy.tolist(), sx.tolist())), neg_tiles=neg_tiles,
    )


def eval_fast_bv_iou(model, sc: dict, dev: torch.device, max_tiles: int = 12) -> float:
    """Fast (~3s) Blind-Val 0.10m Body pixel IoU check for best-generalization checkpoint selection."""
    model.eval()
    H, W = sc["H"], sc["W"]
    split_c = sc.get("split_c", 0)
    win = 512
    inter = union = 0
    ys = list(range(0, max(1, H - win + 1), win))
    xs = list(range(split_c, max(split_c + 1, W - win + 1), win))
    if not xs:
        xs = [max(0, W - win)]
    pairs = [(r0, c0) for r0 in ys for c0 in xs][:max_tiles]
    with torch.inference_mode():
        for r0, c0 in pairs:
            if r0 + win > H or c0 + win > W:
                continue
            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, win, win)
            if len(occ) < 40:
                continue
            rc = np.asarray(sc["rgb_hi"][2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)], np.float32) / 255.0
            fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), win, win)
            out = model.forward_multimodal(fb, rgb_hi=torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev), drop_dom=False, return_ff=False)
            pred = torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy() >= 0.45
            gt = sc["gt_body"][2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)] > 0
            vm = np.repeat(np.repeat(sc["surv"][r0 : r0 + win, c0 : c0 + win], 2, axis=0), 2, axis=1)
            inter += int((pred & gt & vm).sum())
            union += int(((pred | gt) & vm).sum())
    return inter / max(union, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--tiles-per-ep", type=int, default=220)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--warm-start", type=str, default=str(WEIGHTS_DIR / "v81_slim_kippi_0825.pt"))
    ap.add_argument("--tta", action="store_true", default=True)
    ap.add_argument("--export-desktop", action="store_true", default=True)
    args = ap.parse_args()

    s = 2
    out_res = RES_M / s  # 0.10m
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("=== [1/3] Loading 0825-1 + City 8D Pillars & 0.10m Targets ===", flush=True)
    gt_m = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_c, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))
    scenes = [
        load_8d_scene("0825-1", WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", gt_m, SPLIT_M, False, "EPSG:4543"),
        load_8d_scene("city", WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", gt_c, SPLIT_C, True, "EPSG:4548"),
    ]

    model = SlimConvNeXtDualFieldNet(in_dim=8, pretrained_convnext=True, out_scale=s, dist_use_rgb_fine=False).to(dev)
    warm_p = Path(args.warm_start)
    loaded = model.warm_start_from_dual_field(warm_p)
    print(
        f"=== [2/3] v8.1 Slim-KIPPI Joint Training | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | warm_started={loaded} from {warm_p.name} | epochs={args.epochs} x {args.tiles_per_ep} tiles | dev={dev} ===",
        flush=True,
    )

    cn_params = list(model.cn_s1.parameters()) + list(model.cn_s2.parameters()) + list(model.cn_s3.parameters())
    cn_ids = {id(p) for p in cn_params}
    base_params = [p for p in model.parameters() if id(p) not in cn_ids]
    lrs = float(args.lr_scale)
    opt = torch.optim.AdamW(
        [
            {"params": base_params, "lr": 1.2e-4 * lrs},
            {"params": cn_params, "lr": 6.0e-5 * lrs},
        ],
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.0e-5 * lrs)
    accum = 4
    rng = np.random.default_rng(81)
    t_tr = time.time()
    best_bv = -1.0
    best_sd = None
    ckpt_out = WEIGHTS_DIR / "v81_slim_kippi_joint.pt"

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.time()
        a_tot = a_ff = 0.0
        used = 0
        for step_i in range(1, args.tiles_per_ep + 1):
            sc = scenes[step_i % 2]  # Strict 50/50 balanced 0825-1 + City sampling
            H, W, split_c = sc["H"], sc["W"], sc["split_c"]
            u = rng.random()
            if u < 0.22 and sc["neg_tiles"]:
                r0, c0 = sc["neg_tiles"][int(rng.integers(len(sc["neg_tiles"])))]
            elif u < 0.37 and sc["large_centers"]:
                cy, cx = sc["large_centers"][int(rng.integers(len(sc["large_centers"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, max(0, split_c - TILE_PX)))
            elif u < 0.67 and sc["seam_pts"]:
                cy, cx = sc["seam_pts"][int(rng.integers(len(sc["seam_pts"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-64, 65)), 0, max(0, split_c - TILE_PX)))
            else:
                cy, cx = sc["bldg_centers"][int(rng.integers(len(sc["bldg_centers"])))]
                r0 = int(np.clip(cy - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, H - TILE_PX))
                c0 = int(np.clip(cx - TILE_PX // 2 + int(rng.integers(-80, 81)), 0, max(0, split_c - TILE_PX)))
            r0, c0 = (r0 // 8) * 8, (c0 // 8) * 8

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, TILE_PX, TILE_PX)
            if len(occ) < 40:
                continue
            pf, pv, occ = pf.copy(), pv.copy(), occ.copy()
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

            if rng.random() < 0.40:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            if rng.random() < 0.25:
                pf[:, :, 6:8] = 0.0  # SPT semantic prob dropout on 8D channels [6:p_bldg, 7:p_veg]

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
            l_df, _ = dual_field_loss(
                out["body_logit"],
                out["dist_logit"],
                torch.from_numpy(gb).unsqueeze(0).to(dev),
                torch.from_numpy(gd).unsqueeze(0).to(dev),
                torch.from_numpy(gw).unsqueeze(0).to(dev),
                torch.from_numpy(gs).unsqueeze(0).to(dev),
                torch.from_numpy(vm).unsqueeze(0).to(dev),
                ohem_bg_w=3.0,
                seam_zero_w=2.0,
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
        if ep in (1, 5, 10, 15, 20, 25, args.epochs) or ep % 5 == 0:
            bv_m = eval_fast_bv_iou(model, scenes[0], dev)
            bv_c = eval_fast_bv_iou(model, scenes[1], dev)
            bv_avg = 0.5 * (bv_m + bv_c)
            mark = ""
            if bv_avg > best_bv:
                best_bv = bv_avg
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                save_dual_field_model(ckpt_out, model, meta={"scenes": "0825-1+city", "epochs": ep, "best_bv_iou": round(best_bv, 4), "tag": "v8.1-slim-kippi-joint-deep"})
                mark = " *BEST*"
            print(f"  Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:4.1f}s) | loss={a_tot/max(used,1):.4f} ffl={a_ff/max(used,1):.4f} | BV_fast: 0825={bv_m:.4f} city={bv_c:.4f} avg={bv_avg:.4f}{mark}", flush=True)

    if best_sd is not None:
        model.load_state_dict(best_sd)
        save_dual_field_model(ckpt_out, model, meta={"scenes": "0825-1+city", "epochs": args.epochs, "best_bv_iou": round(best_bv, 4), "tag": "v8.1-slim-kippi-joint-deep"})
    else:
        save_dual_field_model(ckpt_out, model, meta={"scenes": "0825-1+city", "epochs": args.epochs, "tag": "v8.1-slim-kippi-joint-deep"})
    print(f"  [Saved Best] {ckpt_out} (best_bv={best_bv:.4f}, train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    print("\n=== [3/3] Dual-Scene Blind-Val & Full-Scene KIPPI Verification ===", flush=True)
    for sc in scenes:
        H, W, x0, y0 = sc["H"], sc["W"], sc["x0"], sc["y0"]
        t_i = time.time()
        bm1, dm1 = infer_dual_field_maps(model, sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], sc["rgb_hi"], dev, use_rgb=True, tta=False)
        dt1 = time.time() - t_i
        p1 = decode_hysteresis_kippi(bm1, dm1, x0, y0, res_m=out_res)

        t_3 = time.time()
        bm3, dm3 = infer_dual_field_maps(model, sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], None, dev, use_rgb=False, tta=False)
        dt3 = time.time() - t_3
        p3 = decode_hysteresis_kippi(bm3, dm3, x0, y0, res_m=out_res)

        rows = [
            (f"{sc['name']} KIPPI (1x 8D+RGB)", p1, dt1),
            (f"{sc['name']} KIPPI (1x Pure-3D)", p3, dt3),
        ]
        p_best = p1
        if args.tta:
            t_t = time.time()
            bmt, dmt = infer_dual_field_maps(model, sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], sc["rgb_hi"], dev, use_rgb=True, tta=True)
            dtt = time.time() - t_t
            pt = decode_hysteresis_kippi(bmt, dmt, x0, y0, res_m=out_res)
            rows.insert(1, (f"{sc['name']} KIPPI (4x TTA 8D+RGB)", pt, dtt))
            p_best = pt

        def _in_bv(p):
            if p is None or p.is_empty or p.centroid.x < sc["split_x"]:
                return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - y0) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - x0) / RES_M), 0, W - 1))])

        def _in_surv(p):
            if p is None or p.is_empty:
                return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - y0) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - x0) / RES_M), 0, W - 1))])

        gt_bv = [g for g in sc["gt_polys"] if _in_bv(g)]
        gt_fl = [g for g in sc["gt_polys"] if _in_surv(g)]
        print(f"\n--- {sc['name']} ({len(gt_fl)} GT total, {len(gt_bv)} Blind-Val GT) ---", flush=True)
        for lbl, pl, dt in rows:
            mbv = eval_pb(gt_bv, [p for p in pl if _in_bv(p)], x0, y0, H, W, sc["split_c"], sc["surv"])
            mfl = eval_pb(gt_fl, [p for p in pl if _in_surv(p)], x0, y0, H, W, 0, sc["surv"])
            nv = [len(p.exterior.coords) - 1 for p in pl]
            print(
                f"  {lbl:32s} ({dt:5.1f}s) | BV: iou={mbv['pix_iou']:.4f} 1to1={mbv['n_1to1']:3d} mrg={mbv['n_merged']:2d} spl={mbv['n_split']:2d} fn={mbv['n_fn']:2d} fp={mbv['n_fp']:2d} polis={mbv['med_polis']:.3f} | "
                f"FULL: iou={mfl['pix_iou']:.4f} P={mfl['pix_p']:.4f} R={mfl['pix_r']:.4f} 1to1={mfl['n_1to1']:4d} mrg={mfl['n_merged']:3d} spl={mfl['n_split']:2d} fn={mfl['n_fn']:3d} fp={mfl['n_fp']:3d} polis={mfl['med_polis']:.3f} >=10v={sum(v>=10 for v in nv):3d}",
                flush=True,
            )

        if args.export_desktop:
            out_gpkg = Path(f"/Users/daryl/Desktop/{sc['name']}_v81_joint_kippi.gpkg")
            gpd.GeoDataFrame(
                {"id": range(1, len(p_best) + 1), "area_m2": [round(p.area, 2) for p in p_best]},
                geometry=p_best,
                crs=sc["crs"],
            ).to_file(out_gpkg, driver="GPKG")
            print(f"  [Exported] {out_gpkg} ({len(p_best)} buildings, {sc['crs']})", flush=True)


if __name__ == "__main__":
    main()
