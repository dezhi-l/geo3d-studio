#!/usr/bin/env python3
"""Phase 2: Domain-Balanced Joint Training (0825-1 : City = 2 : 1) & 5-Zone Strict Blind-Val Gate
for 11D 0.20m 3D PointPillars PFN (Full-Cloud PCA BEFORE Stratification) + Expanded 6.3M Res-FPN
+ Native HiSup (Junc + ||∇AFM|| 1-to-1 Snapping, ZERO 35° Fallback, NO 3x3 Core Erosion).

Persists `weights/pfn_allpts_hisup_joint.pt` and renders all 5 Blind-Val QC zones.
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

from pipeline.cad_vectorize import geom_stats
from pipeline.config import CACHE_DIR, CITY_GRID, M_GRID, OUT_ROOT, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.hisup_3d import rasterize_polygons
from pipeline.pfn_hisup_3d import (
    IN_DIM,
    P_MAX,
    RES_M,
    TILE_PX,
    PFNHisupNativeNet,
    build_11d_pillars,
    cornernet_focal_loss,
    decode_hisup_native,
    get_tile_pillars,
    save_pfn_hisup_model,
)

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_OUT = WEIGHTS_DIR / "pfn_allpts_hisup_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_pfn_hisup_joint")
ART_DIR.mkdir(parents=True, exist_ok=True)


def attach_hisup_targets(sc: dict, is_city: bool):
    H, W = sc["H"], sc["W"]
    if not is_city:
        gd = WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825"
        gt_party = cv2.resize(
            cv2.dilate(np.asarray(np.load(gd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)),
            (W, H), interpolation=cv2.INTER_NEAREST,
        ) > 0
        afm_r = np.asarray(np.load(gd / "gt_afm.npy", mmap_mode="r"), np.int8)
        gt_afm = np.stack([
            cv2.resize(afm_r[0].astype(np.float32) / 127.0, (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(afm_r[1].astype(np.float32) / 127.0, (W, H), interpolation=cv2.INTER_AREA),
        ], axis=0)
    else:
        cd = WORKSPACE_ROOT / "run_obj01_a/cache"
        md = WORKSPACE_ROOT / "universal_9ch_sat_v1/maps_city"
        gt_party = cv2.resize(
            cv2.dilate(np.asarray(np.load(cd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)),
            (W, H), interpolation=cv2.INTER_NEAREST,
        ) > 0
        afm_r = np.load(md / "afm.npy", mmap_mode="r")
        gt_afm = np.stack([
            cv2.resize(np.asarray(afm_r[0], np.float32), (W, H), interpolation=cv2.INTER_AREA),
            cv2.resize(np.asarray(afm_r[1], np.float32), (W, H), interpolation=cv2.INTER_AREA),
        ], axis=0)

    # CornerNet Gaussian peaks stamped directly from GIS vector GT vertices
    gt_junc = np.zeros((H, W), dtype=np.float32)
    rr = np.arange(-5, 6, dtype=np.float32)
    gx_k, gy_k = np.meshgrid(rr, rr)
    g_kern = np.exp(-(gx_k ** 2 + gy_k ** 2) / (2.0 * 1.4 ** 2))
    for poly in sc["gt_polys"]:
        coords = np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]
        px = np.round((coords[:, 0] - sc["x0"]) / RES_M).astype(np.int32)
        py = np.round((coords[:, 1] - sc["y0"]) / RES_M).astype(np.int32)
        for ix, iy in zip(px, py):
            if 0 <= ix < W and 0 <= iy < H:
                x0_k, x1_k = max(0, ix - 5), min(W, ix + 6)
                y0_k, y1_k = max(0, iy - 5), min(H, iy + 6)
                gt_junc[y0_k:y1_k, x0_k:x1_k] = np.maximum(
                    gt_junc[y0_k:y1_k, x0_k:x1_k],
                    g_kern[y0_k - (iy - 5) : y1_k - (iy - 5), x0_k - (ix - 5) : x1_k - (ix - 5)],
                )
    sc["gt_party"] = gt_party
    sc["gt_junc"] = gt_junc
    sc["gt_afm"] = gt_afm


def load_scene_11d(name: str, las_path: Path, rgb_path: Path, gt_polys: list[Polygon], grid_cfg: dict, split_x: float, is_city: bool) -> dict:
    t0 = time.time()
    cache_p = CACHE_DIR / f"pfn11d_0p20m_fullpca_{name}.npz"
    if cache_p.exists():
        z = np.load(cache_p)
        pb = dict(
            x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]), res_m=RES_M, p_max=P_MAX,
            pil_feat=z["pil_feat"], pil_valid=z["pil_valid"], grid_idx=z["grid_idx"], has_pts=z["has_pts"],
        )
        print(f"  [Cache] Loaded full-cloud-PCA 0.20m 11D pillars for {name} in {time.time()-t0:.1f}s", flush=True)
    else:
        las = laspy.read(str(las_path))
        xyz = np.stack([np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)], axis=1)
        cls = np.asarray(las.classification, dtype=np.uint8)
        pb = build_11d_pillars(xyz, cls, grid_cfg=grid_cfg, res_m=RES_M, p_max=P_MAX)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_p,
            x0=pb["x0"], y0=pb["y0"], H=pb["H"], W=pb["W"],
            pil_feat=pb["pil_feat"], pil_valid=pb["pil_valid"], grid_idx=pb["grid_idx"], has_pts=pb["has_pts"],
        )
        print(f"  [Build] Full-cloud-PCA 0.20m 11D pillars for {name} ({len(pb['pil_feat']):,} pillars) in {time.time()-t0:.1f}s -> cached", flush=True)

    H, W = pb["H"], pb["W"]
    clean_polys = []
    for p in gt_polys:
        if p is None or p.is_empty:
            continue
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p]):
            if g.geom_type == "Polygon" and g.area >= 4.0:
                g = orient(g.simplify(0.10, preserve_topology=True), sign=1.0)
                if g.geom_type == "Polygon" and not g.is_empty and len(g.exterior.coords) >= 4:
                    clean_polys.append(g)

    rgb_r = cv2.resize(np.asarray(np.load(rgb_path, mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_AREA)
    if is_city:
        surv = cv2.resize(np.asarray(np.load(WORKSPACE_ROOT / "run_obj01_a/cache/surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        gt_body_r = cv2.resize(np.asarray(np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    else:
        surv = np.ones((H, W), dtype=bool)
        gt_body_r = cv2.resize(np.asarray(np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r"), np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0

    split_c = int(round((split_x - pb["x0"]) / RES_M))
    pos_tiles, neg_tiles = [], []
    step = TILE_PX // 2
    for ty in range(0, H - TILE_PX + 1, step):
        for tx in range(0, split_c - TILE_PX + 1, step):
            if surv[ty : ty + TILE_PX, tx : tx + TILE_PX].mean() < 0.25:
                continue
            if int((pb["grid_idx"][ty : ty + TILE_PX, tx : tx + TILE_PX] >= 0).sum()) < 300:
                continue
            if (gt_body_r[ty : ty + TILE_PX, tx : tx + TILE_PX] & surv[ty : ty + TILE_PX, tx : tx + TILE_PX]).mean() >= 0.005:
                pos_tiles.append((name, ty, tx))
            else:
                neg_tiles.append((name, ty, tx))

    print(f"  [Tiles] {name:6s}: {H}x{W} @ {RES_M}m | pos={len(pos_tiles)}, neg={len(neg_tiles)}", flush=True)
    sc = dict(
        name=name, x0=pb["x0"], y0=pb["y0"], H=H, W=W, split_c=split_c,
        pil_feat=pb["pil_feat"], pil_valid=pb["pil_valid"], grid_idx=pb["grid_idx"], has_pts=pb["has_pts"],
        gt_polys=clean_polys, rgb=rgb_r, surv=surv, gt_body=gt_body_r,
        pos_tiles=pos_tiles, neg_tiles=neg_tiles,
    )
    attach_hisup_targets(sc, is_city=is_city)
    return sc


@torch.inference_mode()
def infer_blind_val_region(model: PFNHisupNativeNet, sc: dict, dev: torch.device):
    model.eval()
    c_start = max(0, (sc["split_c"] // 16) * 16 - 16)
    H, ws = sc["H"], sc["W"] - c_start
    stride = TILE_PX // 2
    wy = (0.05 + 0.95 * np.hanning(TILE_PX)).astype(np.float32)
    win = np.outer(wy, wy).astype(np.float32)

    acc_b = np.zeros((H, ws), np.float32)
    acc_p = np.zeros((H, ws), np.float32)
    acc_j = np.zeros((H, ws), np.float32)
    acc_a = np.zeros((2, H, ws), np.float32)
    acc_w = np.zeros((H, ws), np.float32)

    ys = list(range(0, H - TILE_PX + 1, stride)) + ([H - TILE_PX] if (H - TILE_PX) % stride != 0 else [])
    xs = list(range(0, ws - TILE_PX + 1, stride)) + ([ws - TILE_PX] if (ws - TILE_PX) % stride != 0 else [])

    for y0 in ys:
        for x0_rel in xs:
            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], y0, c_start + x0_rel, TILE_PX, TILE_PX)
            if len(occ) == 0:
                acc_w[y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += win
                continue
            bev = model.pfn(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            o = model.forward_bev(bev)
            acc_b[y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += torch.sigmoid(o["body"])[0, 0].cpu().numpy() * win
            acc_p[y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += torch.sigmoid(o["party"])[0, 0].cpu().numpy() * win
            acc_j[y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += torch.sigmoid(o["junc"])[0, 0].cpu().numpy() * win
            acc_a[:, y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += o["afm"][0].cpu().numpy() * win[None, :, :]
            acc_w[y0 : y0 + TILE_PX, x0_rel : x0_rel + TILE_PX] += win

    w_safe = np.maximum(acc_w, 1e-6)
    pb, pp, pj, pa = acc_b / w_safe, acc_p / w_safe, acc_j / w_safe, acc_a / w_safe[None, :, :]
    hp = sc["has_pts"][:, c_start:]
    pb[~hp] = 0.0; pp[~hp] = 0.0; pj[~hp] = 0.0; pa[:, ~hp] = 0.0
    return c_start, pb, pp, pj, pa


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Phase 2] Device={dev} | RES_M={RES_M}m | TILE_PX={TILE_PX} ({TILE_PX*RES_M:.1f}m)", flush=True)

    gt_0825 = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
    from ap50_local import load_gt_regs
    gt_city, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))

    sc_m = load_scene_11d(
        "0825-1", OUT_ROOT / "0825_joint_v3/0825_joint_v3_0p25m.las",
        WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", gt_0825, M_GRID, SPLIT_M, is_city=False,
    )
    sc_c = load_scene_11d(
        "city", OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las",
        WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", gt_city, CITY_GRID, SPLIT_C, is_city=True,
    )
    bundles = {"0825-1": sc_m, "city": sc_c}

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = PFNHisupNativeNet(in_dim=IN_DIM, pfn_dim=64, fpn_dim=128).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Train] Expanded PFNHisupNativeNet ({n_params/1e6:.2f}M params) | 0825:City=2:1 | 40 ep | 15% p_bldg drop", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    t_tr = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        # Domain-balanced 2:1 (0825:City) with ~15% pure forest/orchard negative tiles
        m_pos = [sc_m["pos_tiles"][i] for i in rng.choice(len(sc_m["pos_tiles"]), size=min(136, len(sc_m["pos_tiles"])), replace=len(sc_m["pos_tiles"]) < 136)]
        m_neg = [sc_m["neg_tiles"][i] for i in rng.choice(len(sc_m["neg_tiles"]), size=min(24, len(sc_m["neg_tiles"])), replace=len(sc_m["neg_tiles"]) < 24)]
        c_pos = [sc_c["pos_tiles"][i] for i in rng.choice(len(sc_c["pos_tiles"]), size=min(68, len(sc_c["pos_tiles"])), replace=len(sc_c["pos_tiles"]) < 68)]
        c_neg = [sc_c["neg_tiles"][i] for i in rng.choice(len(sc_c["neg_tiles"]), size=min(12, len(sc_c["neg_tiles"])), replace=len(sc_c["neg_tiles"]) < 12)]
        ep_tiles = m_pos + m_neg + c_pos + c_neg
        rng.shuffle(ep_tiles)

        l_tot, l_b_tot, n_st = 0.0, 0.0, 0
        opt.zero_grad()
        accum = 4
        for step, (sname, ty, tx) in enumerate(ep_tiles, start=1):
            sc = bundles[sname]
            jy = int(np.clip(ty + rng.integers(-28, 29), 0, sc["H"] - TILE_PX))
            jx = int(np.clip(tx + rng.integers(-28, 29), 0, sc["split_c"] - TILE_PX))
            fx, fy = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            drop_b = bool(rng.random() < 0.15)

            pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], jy, jx, TILE_PX, TILE_PX, flip_x=fx, flip_y=fy, drop_bldg=drop_b)
            if len(occ) < 50:
                continue

            bt = sc["gt_body"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            pt = sc["gt_party"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            jt = sc["gt_junc"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            at = sc["gt_afm"][:, jy : jy + TILE_PX, jx : jx + TILE_PX].copy()
            vt = sc["surv"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            if fx:
                bt, pt, jt, at, vt = bt[:, ::-1].copy(), pt[:, ::-1].copy(), jt[:, ::-1].copy(), at[:, :, ::-1].copy(), vt[:, ::-1].copy()
                at[0] = -at[0]
            if fy:
                bt, pt, jt, at, vt = bt[::-1, :].copy(), pt[::-1, :].copy(), jt[::-1, :].copy(), at[:, ::-1, :].copy(), vt[::-1, :].copy()
                at[1] = -at[1]

            bev = model.pfn(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_bev(bev)

            b_t = torch.from_numpy(bt).unsqueeze(0).unsqueeze(0).to(dev)
            p_t = torch.from_numpy(pt).unsqueeze(0).unsqueeze(0).to(dev)
            j_t = torch.from_numpy(jt).unsqueeze(0).unsqueeze(0).to(dev)
            a_t = torch.from_numpy(at).unsqueeze(0).to(dev)
            v_t = torch.from_numpy(vt).unsqueeze(0).unsqueeze(0).to(dev)

            lb_bce = (F.binary_cross_entropy_with_logits(out["body"], b_t, reduction="none") * v_t).sum() / v_t.sum().clamp(min=1.0)
            pb = torch.sigmoid(out["body"]) * v_t
            lb_dice = 1.0 - (2.0 * (pb * b_t * v_t).sum() + 1.0) / (pb.sum() + (b_t * v_t).sum() + 1.0)

            pw = torch.tensor([8.0], device=dev)
            lp_bce = (F.binary_cross_entropy_with_logits(out["party"], p_t, pos_weight=pw, reduction="none") * v_t).sum() / v_t.sum().clamp(min=1.0)
            pp = torch.sigmoid(out["party"]) * v_t
            lp_dice = 1.0 - (2.0 * (pp * p_t * v_t).sum() + 1.0) / (pp.sum() + (p_t * v_t).sum() + 1.0)

            lj = cornernet_focal_loss(out["junc"] * v_t + (1.0 - v_t) * (-10.0), j_t * v_t)
            afm_m = ((b_t > 0.5) | (j_t > 0.05)).float() * v_t
            la = (F.l1_loss(out["afm"], a_t, reduction="none") * afm_m).sum() / afm_m.sum().clamp(min=1.0)

            loss = ((lb_bce + 0.5 * lb_dice) + 0.6 * (lp_bce + 0.5 * lp_dice) + 0.5 * lj + 1.0 * la) / accum
            loss.backward()
            l_tot += float(loss.item() * accum); l_b_tot += float((lb_bce + 0.5 * lb_dice).item()); n_st += 1

            if step % accum == 0 or step == len(ep_tiles):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step(); opt.zero_grad()

        sched.step()
        if ep in (1, 10, 20, 30, epochs):
            print(f"  [Joint 6.3M PFN] Ep {ep:2d}/{epochs} ({time.time()-t_tr:5.1f}s) | loss={l_tot/max(n_st,1):.3f} | body={l_b_tot/max(n_st,1):.3f}", flush=True)

    save_pfn_hisup_model(CKPT_OUT, model, meta={"res_m": RES_M, "tile_px": TILE_PX, "p_max": P_MAX, "ratio": "0825:city=2:1", "epochs": epochs})
    print(f"[Save] Persisted unified 11D PFN+HiSup weights -> {CKPT_OUT} ({CKPT_OUT.stat().st_size/1e6:.1f} MB)", flush=True)

    # 5-Zone Strict Blind-Val Evaluation & Visual QC
    eval_specs = [
        (sc_m, [("0825_north", (611570.0, 2569180.0, 611720.0, 2569330.0)),
                ("0825_mid",   (611550.0, 2569030.0, 611700.0, 2569180.0)),
                ("0825_south", (611550.0, 2568830.0, 611700.0, 2568980.0))]),
        (sc_c, [("city_roi1",  (549060.0, 4937500.0, 549260.0, 4937700.0)),
                ("city_roi2",  (549130.0, 4937700.0, 549330.0, 4937900.0))]),
    ]

    summary = {}
    for sc, rois in eval_specs:
        c_start, pb, pp, pj, pa = infer_blind_val_region(model, sc, dev)
        vm_all = sc["surv"][:, c_start:].copy()
        vm_all[:, : max(0, sc["split_c"] - c_start)] = False
        g_all = sc["gt_body"][:, c_start:] & vm_all
        p_all = (pb >= 0.5) & vm_all
        tp_a, fp_a, fn_a = int((p_all & g_all).sum()), int((p_all & ~g_all).sum()), int((~p_all & g_all).sum())
        full_body = dict(
            iou=round(tp_a / max(tp_a + fp_a + fn_a, 1), 4),
            prec=round(tp_a / max(tp_a + fp_a, 1), 4),
            rec=round(tp_a / max(tp_a + fn_a, 1), 4),
        )
        print(f"  [Full Blind Val Body] {sc['name']:6s} -> {full_body}", flush=True)

        n_rows = len(rois)
        fig, axes = plt.subplots(n_rows, 2, figsize=(15, 6.2 * n_rows), dpi=130)
        if n_rows == 1:
            axes = np.expand_dims(axes, axis=0)
        fig.suptitle(
            f"{sc['name']} Blind Val — 6.3M 11D 0.20m PFN (Full-PCA, 2:1 Balanced) + Native HiSup (Zero 35°)\n"
            f"Full Blind Val Body IoU={full_body['iou']:.4f} (P={full_body['prec']:.3f}, R={full_body['rec']:.3f})",
            fontsize=11.5, fontweight="bold", y=0.99,
        )
        sc_res = dict(full_body=full_body, rois={})
        for r_idx, (rname, roi) in enumerate(rois):
            rx0, ry0, rx1, ry1 = roi
            rc0 = int(round((rx0 - sc["x0"]) / RES_M)) - c_start
            rc1 = int(round((rx1 - sc["x0"]) / RES_M)) - c_start
            rr0 = int(round((ry0 - sc["y0"]) / RES_M))
            rr1 = int(round((ry1 - sc["y0"]) / RES_M))

            pb_r, pp_r, pj_r, pa_r = pb[rr0:rr1, rc0:rc1], pp[rr0:rr1, rc0:rc1], pj[rr0:rr1, rc0:rc1], pa[:, rr0:rr1, rc0:rc1]
            rgb_r = sc["rgb"][rr0:rr1, rc0 + c_start : rc1 + c_start]
            gt_r = sc["gt_body"][rr0:rr1, rc0 + c_start : rc1 + c_start]
            vm_r = sc["surv"][rr0:rr1, rc0 + c_start : rc1 + c_start]

            polys, _ = decode_hisup_native(pb_r, pp_r, pj_r, pa_r, rx0, ry0, res_m=RES_M, junc_thresh=0.25)
            pm = rasterize_polygons(polys, roi, res_m=RES_M) & vm_r
            gm = gt_r & vm_r
            tp, fp, fn = int((pm & gm).sum()), int((pm & ~gm).sum()), int((~pm & gm).sum())
            st = geom_stats(polys)
            n4 = sum(1 for p in polys if len(p.exterior.coords) - 1 == 4)
            met = dict(
                iou=round(tp / max(tp + fp + fn, 1), 4),
                prec=round(tp / max(tp + fp, 1), 4),
                rec=round(tp / max(tp + fn, 1), 4),
                n=st["n"],
                verts=round(st["mean_verts"], 2),
                rect4_pct=round(100.0 * n4 / max(len(polys), 1), 1),
            )
            sc_res["rois"][rname] = met
            print(f"    [{rname:10s}] {met}", flush=True)

            ax0 = axes[r_idx, 0]
            ov = rgb_r.astype(np.float32) * 0.55
            ov[pb_r >= 0.5, 1] = np.clip(ov[pb_r >= 0.5, 1] + 135, 0, 255)
            ov[pp_r >= 0.35, 0] = 255; ov[pp_r >= 0.35, 1] = 20; ov[pp_r >= 0.35, 2] = 220
            ax0.imshow(ov.astype(np.uint8), origin="lower", extent=[rx0, rx1, ry0, ry1])
            ax0.set_title(f"{rname} — 11D 0.20m PFN Cues (Body + PartyWall)", fontsize=10.0, fontweight="bold")

            ax1 = axes[r_idx, 1]
            ax1.imshow(rgb_r, origin="lower", extent=[rx0, rx1, ry0, ry1])
            tb = box(rx0, ry0, rx1, ry1)
            for gp in sc["gt_polys"]:
                if gp.intersects(tb):
                    gx, gy = gp.exterior.xy
                    ax1.plot(gx, gy, color="#FFE600", lw=1.1, alpha=0.85)
            for p in polys:
                gx, gy = p.exterior.xy
                ax1.plot(gx, gy, color="#00F5FF", lw=1.8, alpha=0.95)
            ax1.set_title(
                f"{rname} — 6.3M PFN + Native HiSup (Zero 35°)\nIoU={met['iou']:.4f} (P={met['prec']:.3f}, R={met['rec']:.3f}) | n={met['n']} | verts={met['verts']} | 4-vert={met['rect4_pct']}%",
                fontsize=10.0, fontweight="bold",
            )
            for ax in (ax0, ax1):
                ax.set_xlim(rx0, rx1); ax.set_ylim(ry0, ry1); ax.set_aspect("equal")
                ax.set_xticks([]); ax.set_yticks([])

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        out_png = ART_DIR / f"{sc['name']}_6p3M_pfn_hisup_qc.png"
        fig.savefig(out_png, dpi=130); plt.close(fig)
        sc_res["png"] = str(out_png)
        summary[sc["name"]] = sc_res

    summary["ckpt"] = str(CKPT_OUT)
    summary["elapsed_s"] = round(time.time() - t0, 1)
    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
