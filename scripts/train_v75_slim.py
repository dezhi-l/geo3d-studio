#!/usr/bin/env python3
"""v7.5-Slim Training & Verification Script (Single-Point ConvNeXt-Tiny + PointPillars + FFL Aux Loss).

Key Upgrades:
  1. 4-Block Single-Point Fusion (`SlimConvNeXtDualFieldNet`): ZERO DINOv3, ZERO 4-scale gate spaghetti;
  2. 25% Pure Forest/Farmland Negative Tile Sampling + 3.0x OHEM Hard-Negative Background Loss;
  3. 15% Random Green-Canopy RGB Occlusion on Roofs (trains spatial gate g->0 under trees) + max_inst_w=6.0;
  4. Strong Radiometric Jitter + 10% Random Grayscale + 25% No-DOM Dropout + 40% Roof-Hole Dropout;
  5. Evaluates ZERO Hard Post-Filters (`min_hag` & `TreeGuard` removed), comparing `saddle=None` (pure 0.50/0.50!)
     vs `saddle=0.35` and `--no-dom` Pure-3D.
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
import torch
from shapely.geometry import Point
from shapely.geometry.polygon import orient
from shapely.strtree import STRtree

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.cad_refine_loop import refine_topology_pure_geometry
from pipeline.cgal_regularize import decode_hysteresis_cgal
from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import (
    SlimConvNeXtDualFieldNet,
    apply_canopy_rgb_occlusion,
    apply_roof_hole_dropout,
    build_body_and_inner_dist_targets,
    build_gt_tangent_map,
    decode_body_innerdist_watershed,
    dual_field_loss,
    ffl_loss,
    save_dual_field_model,
)
from pipeline.pfn_hisup_3d import RES_M, TILE_PX, get_tile_pillars

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_WARM = WEIGHTS_DIR / "v74_dual_field_nodino_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")


def eval_pb(gt_p, pr_p, x0, y0, H, W, split_c, surv):
    gm, pm = np.zeros((H, W), np.uint8), np.zeros((H, W), np.uint8)
    for p in gt_p:
        c = np.asarray(p.exterior.coords)
        cv2.fillPoly(gm, [np.stack([np.round((c[:, 0] - x0) / RES_M), np.round((c[:, 1] - y0) / RES_M)], 1).astype(np.int32).reshape(-1, 1, 2)], 1)
    for p in pr_p:
        c = np.asarray(p.exterior.coords)
        cv2.fillPoly(pm, [np.stack([np.round((c[:, 0] - x0) / RES_M), np.round((c[:, 1] - y0) / RES_M)], 1).astype(np.int32).reshape(-1, 1, 2)], 1)
    roi = surv[:, split_c:]
    g_r, p_r = (gm[:, split_c:] > 0) & roi, (pm[:, split_c:] > 0) & roi
    inter, union = int((g_r & p_r).sum()), int((g_r | p_r).sum())

    tree = STRtree(pr_p)
    gh, ph = [[] for _ in range(len(gt_p))], [[] for _ in range(len(pr_p))]
    for gi, g in enumerate(gt_p):
        for pi in tree.query(g):
            p = pr_p[int(pi)]
            if g.intersects(p) and g.intersection(p).area / max(min(g.area, p.area), 1e-6) >= 0.25:
                gh[gi].append(int(pi))
                ph[int(pi)].append(gi)
    n1 = nm = ns = nfn = 0
    pols = []
    for gi, g in enumerate(gt_p):
        hs = gh[gi]
        if not hs:
            nfn += 1
        elif len(hs) >= 2:
            ns += 1
        elif len(ph[hs[0]]) >= 2:
            nm += 1
        else:
            p = pr_p[hs[0]]
            if g.intersection(p).area / max(g.union(p).area, 1e-6) < 0.25:
                nfn += 1
            else:
                n1 += 1
                c1, c2 = np.asarray(g.exterior.coords)[:-1], np.asarray(p.exterior.coords)[:-1]
                pols.append(0.5 * (float(np.mean([p.exterior.distance(Point(x, y)) for x, y in c1])) + float(np.mean([g.exterior.distance(Point(x, y)) for x, y in c2]))))
    return dict(
        pix_iou=round(inter / max(union, 1), 4),
        pix_p=round(inter / max(int(p_r.sum()), 1), 4),
        pix_r=round(inter / max(int(g_r.sum()), 1), 4),
        n_pred=len(pr_p), n_1to1=n1, n_merged=nm, n_split=ns, n_fn=nfn, n_fp=sum(1 for h in ph if not h),
        med_polis=round(float(np.median(pols)), 3) if pols else 0.0,
    )


def load_scene(name: str, rgb_p: Path, gt_raw, split_x: float, is_city: bool, out_scale: int = 1):
    z = np.load(CACHE_DIR / f"pfn6d_hag_softprob_{name}.npz")
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    pf, pv, gidx = z["pil_feat"], z["pil_valid"], z["grid_idx"]
    z.close()
    rgb_hi = np.load(rgb_p, mmap_mode="r")
    surv = (
        cv2.resize(np.asarray(np.load(WORKSPACE_ROOT / "run_obj01_a/cache/surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        if is_city else np.ones((H, W), bool)
    )
    gt_polys = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_raw if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 2.0
    ]
    out_res = RES_M / out_scale
    Ho, Wo = H * out_scale, W * out_scale
    # Raised max_inst_w=6.0 so tiny 2~6 m^2 rural sheds receive strong Body supervision
    targets = build_body_and_inner_dist_targets(gt_polys, x0, y0, Ho, Wo, res_m=out_res, trunc_m=2.20, max_inst_w=6.0)
    gt_tx, gt_ty, gt_bnd = build_gt_tangent_map(gt_polys, x0, y0, H, W, res_m=RES_M)
    split_c = (int(round((split_x - x0) / RES_M)) // 8) * 8

    bldg_centers = [
        (int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M)))
        for g in gt_polys
        if 0 <= int(round((g.centroid.x - x0) / RES_M)) < split_c - 24
        and 0 <= int(round((g.centroid.y - y0) / RES_M)) < H
        and surv[int(round((g.centroid.y - y0) / RES_M)), int(round((g.centroid.x - x0) / RES_M))]
    ]
    seam_lr = targets["gt_seam"][::out_scale, ::out_scale] if out_scale > 1 else targets["gt_seam"]
    body_lr = targets["gt_body"][::out_scale, ::out_scale] if out_scale > 1 else targets["gt_body"]
    sy, sx = np.where((seam_lr[:, : max(1, split_c - 24)] > 0) & surv[:, : max(1, split_c - 24)])
    if len(sy) > 5000:
        sel = np.random.default_rng(0).choice(len(sy), size=5000, replace=False)
        sy, sx = sy[sel], sx[sel]
    neg_tiles = [
        (ty, tx)
        for ty in range(0, H - TILE_PX + 1, TILE_PX // 2)
        for tx in range(0, split_c - TILE_PX + 1, TILE_PX // 2)
        if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() >= 0.35
        and int((gidx[ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) >= 400
        and not np.any(body_lr[ty : ty + TILE_PX, tx : tx + TILE_PX] > 0)
    ]
    return dict(
        name=name, x0=x0, y0=y0, H=H, W=W, out_scale=out_scale, split_x=split_x, split_c=split_c,
        pil_feat=pf, pil_valid=pv, grid_idx=gidx, rgb_hi=rgb_hi, surv=surv,
        gt_body=targets["gt_body"], gt_dist=targets["gt_dist"], gt_weight=targets["gt_weight"], gt_seam=targets["gt_seam"],
        gt_tx=gt_tx, gt_ty=gt_ty, gt_bnd=gt_bnd, gt_polys=gt_polys,
        bldg_centers=bldg_centers, seam_pts=list(zip(sy.tolist(), sx.tolist())), neg_tiles=neg_tiles,
    )


def apply_radiometric_aug(rc: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Strong radiometric jitter + 10% grayscale to prevent ConvNeXt-Tiny scene-color overfitting."""
    # Per-channel gain & bias + gamma
    gain = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
    bias = rng.uniform(-0.04, 0.04, size=(1, 1, 3)).astype(np.float32)
    out = np.clip(rc * gain + bias, 0.0, 1.0)
    gamma = float(rng.uniform(0.85, 1.18))
    out = np.power(np.clip(out, 1e-4, 1.0), gamma).astype(np.float32)
    if rng.random() < 0.10:
        gray = (0.299 * out[:, :, 0] + 0.587 * out[:, :, 1] + 0.114 * out[:, :, 2])[:, :, None]
        out = np.repeat(gray, 3, axis=2).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", choices=("0825-1", "both"), default="0825-1")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--tiles-per-ep", type=int, default=180)
    ap.add_argument("--out-scale", type=int, choices=(1, 2), default=1)
    ap.add_argument("--seam-zero-w", type=float, default=2.0)
    ap.add_argument("--warm-start", type=str, default="")
    ap.add_argument("--tta", action="store_true", help="Also evaluate 4x Flip TTA.")
    ap.add_argument("--export-desktop", action="store_true", help="Export 0825-1 predictions to Desktop GPKG (EPSG:4543).")
    args = ap.parse_args()

    s = int(args.out_scale)
    out_res = RES_M / s
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    scenes = []
    gt_m = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    scenes.append(load_scene("0825-1", WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", gt_m, SPLIT_M, False, out_scale=s))
    if args.scenes == "both":
        gt_c, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))
        scenes.append(load_scene("city", WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", gt_c, SPLIT_C, True, out_scale=s))

    model = SlimConvNeXtDualFieldNet(pretrained_convnext=True, out_scale=s).to(dev)
    warm_p = Path(args.warm_start) if args.warm_start else (
        WEIGHTS_DIR / "v75_slim_convnext_0825.pt"
        if (s == 2 and (WEIGHTS_DIR / "v75_slim_convnext_0825.pt").exists())
        else CKPT_WARM
    )
    loaded = model.warm_start_from_dual_field(warm_p)
    print(f"=== v7.5-Slim Training ({args.scenes} | out_scale={s} [{out_res:.2f}m] | seam_zero_w={args.seam_zero_w}) | params={sum(p.numel() for p in model.parameters())/1e6:.2f}M | warm_started={loaded} from {warm_p.name} | dev={dev} ===", flush=True)

    cn_params = list(model.cn_s1.parameters()) + list(model.cn_s2.parameters()) + list(model.cn_s3.parameters())
    new_params = (
        list(model.r_l1.parameters()) + list(model.r_l2.parameters()) + list(model.r_l3.parameters())
        + list(model.r_out.parameters()) + list(model.gate_conv.parameters()) + list(model.head_ff.parameters())
    )
    if s == 2:
        new_params += (
            list(model.rgb_fine.parameters()) + list(model.hr_proj.parameters())
            + list(model.hr_fuse.parameters()) + list(model.head_body.parameters()) + list(model.head_dist.parameters())
        )
        if model.hr_fuse_dist is not None:
            new_params += list(model.hr_fuse_dist.parameters())
    special_ids = {id(p) for p in cn_params} | {id(p) for p in new_params}
    base_params = [p for p in model.parameters() if id(p) not in special_ids]
    opt = torch.optim.AdamW([
        {"params": base_params, "lr": 1.2e-4},
        {"params": cn_params, "lr": 8.0e-5},
        {"params": new_params, "lr": 8.0e-4},
    ], weight_decay=1e-4)

    accum = 4
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-5)
    rng = np.random.default_rng(75)
    t_tr = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        t_ep = time.time()
        a_tot = a_ff = 0.0
        used = 0
        for step_i in range(1, args.tiles_per_ep + 1):
            sc = scenes[int(rng.integers(len(scenes)))]
            H, W, split_c = sc["H"], sc["W"], sc["split_c"]
            u = rng.random()
            # 25% pure negative forest/farmland tiles (crushes tree-top & grass FPs!)
            if u < 0.25 and sc["neg_tiles"]:
                r0, c0 = sc["neg_tiles"][int(rng.integers(len(sc["neg_tiles"])))]
            elif u < 0.55 and sc["seam_pts"]:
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
            gb = sc["gt_body"][r0o:r0o+tpo, c0o:c0o+tpo].astype(np.float32).copy()
            gd = sc["gt_dist"][r0o:r0o+tpo, c0o:c0o+tpo].astype(np.float32).copy()
            gw = sc["gt_weight"][r0o:r0o+tpo, c0o:c0o+tpo].astype(np.float32).copy()
            gs = sc["gt_seam"][r0o:r0o+tpo, c0o:c0o+tpo].astype(np.float32).copy()
            vm_lr = sc["surv"][r0:r0+TILE_PX, c0:c0+TILE_PX].astype(np.float32).copy()
            vm = np.repeat(np.repeat(vm_lr, s, axis=0), s, axis=1) if s > 1 else vm_lr
            tx = sc["gt_tx"][r0:r0+TILE_PX, c0:c0+TILE_PX].copy()
            ty = sc["gt_ty"][r0:r0+TILE_PX, c0:c0+TILE_PX].copy()
            bm = sc["gt_bnd"][r0:r0+TILE_PX, c0:c0+TILE_PX].copy()

            if rng.random() < 0.40:
                pf, pv = apply_roof_hole_dropout(pf, pv, occ, TILE_PX, TILE_PX, rng)
            if rng.random() < 0.25:
                pf[:, :, 4:6] = 0.0

            fl_h, fl_v = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            if fl_h:
                occ[:, 1] = TILE_PX - 1 - occ[:, 1]
                gb, gd, gw, gs, vm, bm = gb[:, ::-1].copy(), gd[:, ::-1].copy(), gw[:, ::-1].copy(), gs[:, ::-1].copy(), vm[:, ::-1].copy(), bm[:, ::-1].copy()
                tx, ty = -tx[:, ::-1].copy(), ty[:, ::-1].copy()
            if fl_v:
                occ[:, 0] = TILE_PX - 1 - occ[:, 0]
                gb, gd, gw, gs, vm, bm = gb[::-1, :].copy(), gd[::-1, :].copy(), gw[::-1, :].copy(), gs[::-1, :].copy(), vm[::-1, :].copy(), bm[::-1, :].copy()
                tx, ty = tx[::-1, :].copy(), -ty[::-1, :].copy()

            drop_dom = bool(rng.random() < 0.25)
            rgb_t = None
            if not drop_dom:
                rc = np.asarray(sc["rgb_hi"][2*r0:2*(r0+TILE_PX), 2*c0:2*(c0+TILE_PX)], np.float32) / 255.0
                if fl_h: rc = rc[:, ::-1, :].copy()
                if fl_v: rc = rc[::-1, :, :].copy()
                # 25% Green-Canopy RGB Occlusion on roofs -> trains gate g->0 under overhanging trees!
                if rng.random() < 0.25 and np.any(gb > 0.5):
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
                ohem_bg_w=3.0,
                seam_zero_w=args.seam_zero_w,
            )
            gb_lr = gb[::s, ::s].copy() if s > 1 else gb
            l_ff = ffl_loss(
                out["ff_pred"],
                torch.from_numpy(tx).unsqueeze(0).to(dev),
                torch.from_numpy(ty).unsqueeze(0).to(dev),
                torch.from_numpy(bm).unsqueeze(0).to(dev),
                torch.from_numpy(gb_lr).unsqueeze(0).to(dev),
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
        if ep in (1, 4, 8, 12, 16, 20, args.epochs):
            print(f"  Ep {ep:02d}/{args.epochs} ({time.time()-t_ep:4.1f}s) | loss={a_tot/max(used,1):.4f} ffl={a_ff/max(used,1):.4f}", flush=True)

    prefix = "v75_hr0p1m_convnext" if s == 2 else "v75_slim_convnext"
    ckpt_name = f"{prefix}_0825.pt" if args.scenes == "0825-1" else f"{prefix}_joint.pt"
    ckpt_out = WEIGHTS_DIR / ckpt_name
    save_dual_field_model(ckpt_out, model, meta={"scenes": args.scenes, "epochs": args.epochs, "out_scale": s, "seam_zero_w": args.seam_zero_w, "tag": f"v7.5-{prefix}"})
    print(f"  [Saved] {ckpt_out} (train={(time.time()-t_tr)/60.0:.1f} min)", flush=True)

    # Full-scene verification with ZERO hard post-filters
    model.eval()
    win, stride = 512, 384
    wino = win * s
    wy = np.hanning(wino).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)

    for sc in scenes:
        H, W, x0, y0 = sc["H"], sc["W"], sc["x0"], sc["y0"]
        Ho, Wo = H * s, W * s
        ys = list(range(0, max(1, H - win + 1), stride))
        ly = ((H - win) // 8) * 8
        if ys[-1] != ly and ly >= 0: ys.append(ly)
        xs = list(range(0, max(1, W - win + 1), stride))
        lx = ((W - win) // 8) * 8
        if xs[-1] != lx and lx >= 0: xs.append(lx)

        def infer_maps(use_rgb: bool, tta: bool = False):
            t_i = time.time()
            flips = [(False, False), (True, False), (False, True), (True, True)] if tta else [(False, False)]
            acc_b, acc_d, acc_w = np.zeros((Ho, Wo), np.float32), np.zeros((Ho, Wo), np.float32), np.zeros((Ho, Wo), np.float32)
            with torch.inference_mode():
                for r0 in ys:
                    for c0 in xs:
                        if int((sc["grid_idx"][r0:r0+win, c0:c0+win] >= 0).sum()) < 20: continue
                        pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, win, win)
                        if len(occ) < 20: continue
                        rc_base = np.asarray(sc["rgb_hi"][2*r0:2*(r0+win), 2*c0:2*(c0+win)], np.float32) / 255.0 if use_rgb else None
                        bp_sum = np.zeros((wino, wino), np.float32)
                        dp_sum = np.zeros((wino, wino), np.float32)
                        for fl_h, fl_v in flips:
                            occ_f = occ.copy()
                            if fl_h: occ_f[:, 1] = win - 1 - occ_f[:, 1]
                            if fl_v: occ_f[:, 0] = win - 1 - occ_f[:, 0]
                            rgb_t = None
                            if use_rgb and rc_base is not None:
                                rc_f = rc_base
                                if fl_h: rc_f = rc_f[:, ::-1, :]
                                if fl_v: rc_f = rc_f[::-1, :, :]
                                rgb_t = torch.from_numpy(rc_f.copy()).permute(2, 0, 1).unsqueeze(0).to(dev)
                            fb = model.encode_bev(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ_f).to(dev), win, win)
                            out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=not use_rgb, return_ff=False)
                            bp = torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy()
                            dp = torch.sigmoid(out["dist_logit"][0, 0]).cpu().numpy()
                            if fl_v: bp, dp = bp[::-1, :], dp[::-1, :]
                            if fl_h: bp, dp = bp[:, ::-1], dp[:, ::-1]
                            bp_sum += bp
                            dp_sum += dp
                        r0o, c0o = r0 * s, c0 * s
                        acc_b[r0o:r0o+wino, c0o:c0o+wino] += (bp_sum / len(flips)) * w2d
                        acc_d[r0o:r0o+wino, c0o:c0o+wino] += (dp_sum / len(flips)) * w2d
                        acc_w[r0o:r0o+wino, c0o:c0o+wino] += w2d
            return acc_b / np.maximum(acc_w, 1e-6), acc_d / np.maximum(acc_w, 1e-6), time.time() - t_i

        bm_mm, dm_mm, dt_mm = infer_maps(True, tta=False)
        bm_3d, dm_3d, dt_3d = infer_maps(False, tta=False)

        def decode_cgal(bm, dm):
            return decode_hysteresis_cgal(
                bm, dm, x0, y0, res_m=out_res, hi_thresh=0.45, lo_thresh=0.15, dist_thresh=0.50, split_core_min_m2=1.0, saddle_thresh=None
            )

        p_cgal_mm = decode_cgal(bm_mm, dm_mm)
        p_cgal_3d = decode_cgal(bm_3d, dm_3d)
        eval_rows = [
            (f"v7.5 HR{s}x + CGAL (1x 3D+RGB)", p_cgal_mm, dt_mm),
            (f"v7.5 HR{s}x + CGAL (1x Pure-3D)", p_cgal_3d, dt_3d),
        ]
        p_best = p_cgal_mm
        if args.tta:
            bm_tta, dm_tta, dt_tta = infer_maps(True, tta=True)
            p_cgal_tta = decode_cgal(bm_tta, dm_tta)
            eval_rows.insert(1, (f"v7.5 HR{s}x + CGAL (4x TTA 3D+RGB)", p_cgal_tta, dt_tta))
            p_best = p_cgal_tta

        def _in_bv(p):
            if p is None or p.is_empty or p.centroid.x < sc["split_x"]: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - y0) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - x0) / RES_M), 0, W - 1))])
        def _in_surv(p):
            if p is None or p.is_empty: return False
            return bool(sc["surv"][int(np.clip(round((p.centroid.y - y0) / RES_M), 0, H - 1)), int(np.clip(round((p.centroid.x - x0) / RES_M), 0, W - 1))])

        gt_bv = [g for g in sc["gt_polys"] if _in_bv(g)]
        gt_fl = [g for g in sc["gt_polys"] if _in_surv(g)]
        print(f"\n=== {sc['name']} v7.5 (out_scale={s}, {out_res:.2f}m) + CGAL Verification ===", flush=True)
        for lbl, plist, dt in eval_rows:
            mbv = eval_pb(gt_bv, [p for p in plist if _in_bv(p)], x0, y0, H, W, sc["split_c"], sc["surv"])
            mfl = eval_pb(gt_fl, [p for p in plist if _in_surv(p)], x0, y0, H, W, 0, sc["surv"])
            nv = [len(p.exterior.coords) - 1 for p in plist]
            print(
                f"  {lbl:34s} ({dt:4.1f}s) | BV: iou={mbv['pix_iou']} 1to1={mbv['n_1to1']:3d} mrg={mbv['n_merged']:2d} spl={mbv['n_split']:2d} fn={mbv['n_fn']:2d} fp={mbv['n_fp']:2d} polis={mbv['med_polis']} | "
                f"FULL: iou={mfl['pix_iou']} P={mfl['pix_p']} R={mfl['pix_r']} 1to1={mfl['n_1to1']:3d} mrg={mfl['n_merged']:3d} spl={mfl['n_split']:2d} fn={mfl['n_fn']:3d} fp={mfl['n_fp']:3d} polis={mfl['med_polis']} verts={np.mean(nv):.2f} (>=10v:{sum(x>=10 for x in nv)})",
                flush=True,
            )

        if sc["name"] == "0825-1":
            big_f = max(p_best, key=lambda p: p.area)
            print(f"  [90m Red-Roof Factory Check] area={big_f.area:.1f}m2, verts={len(big_f.exterior.coords)-1}v", flush=True)
            if args.export_desktop:
                out_gpkg = Path("/Users/daryl/Desktop/0825-1_v75_hr0p1m_cgal.gpkg")
                gpd.GeoDataFrame(
                    {"id": range(1, len(p_best) + 1), "area_m2": [round(p.area, 2) for p in p_best]},
                    geometry=p_best,
                    crs="EPSG:4543",
                ).to_file(out_gpkg, driver="GPKG")
                print(f"  [Exported] {out_gpkg} ({len(p_best)} buildings, EPSG:4543)", flush=True)


if __name__ == "__main__":
    main()
