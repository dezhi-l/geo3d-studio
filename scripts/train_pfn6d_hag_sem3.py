#!/usr/bin/env python3
"""Step C: Joint Training of 6D Rotation-Invariant Fixed-HAG-Band PointPillars + 3-Class Softmax
(`0=Bg, 1=Body-Interior, 2=PartyWall`) + CornerNet Focal Junc + AFM on 0825-1 + City (2:1 balanced).

Persists `weights/pfn6d_hag_sem3_joint.pt` and runs 5-zone strict Blind-Val verification against 11D baseline.
"""
from __future__ import annotations

import json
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
import torch.nn.functional as F
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, "/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code")
from ap50_local import load_gt_regs

from pipeline.config import CACHE_DIR, CITY_GRID, M_GRID, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.pfn_hisup_3d import (
    IN_DIM_6D,
    RES_M,
    TILE_PX,
    PFNHisupNativeNet,
    cornernet_focal_loss,
    decode_hisup_native,
    get_tile_pillars,
    rebin_11d_to_6d_hag_pillars,
    save_pfn_hisup_model,
)

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_OUT = WEIGHTS_DIR / "pfn6d_hag_sem3_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_pfn6d_hag_sem3")
ART_DIR.mkdir(parents=True, exist_ok=True)


def load_scene_6d(name: str, npz_11d: Path, rgb_path: Path, gt_polys: list[Polygon], split_x: float, is_city: bool) -> dict:
    t0 = time.time()
    z = np.load(npz_11d)
    pf6, pv6 = rebin_11d_to_6d_hag_pillars(z["pil_feat"], z["pil_valid"])
    x0, y0, H, W = float(z["x0"]), float(z["y0"]), int(z["H"]), int(z["W"])
    print(f"  [6D-HAG] Rebinned {name:6s} ({len(pf6):,} pillars -> 6 HAG bands x 6D) in {time.time()-t0:.1f}s", flush=True)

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

    # 3-class semantic target: 0=Bg, 1=Building-Interior, 2=PartyWall (strictly inside gt_body)
    gt_sem3 = np.zeros((H, W), dtype=np.int64)
    gt_sem3[gt_body] = 1
    gt_sem3[gt_body & gt_party] = 2

    # CornerNet Gaussian junction target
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
    grid_idx = z["grid_idx"]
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

    print(f"  [Tiles] {name:6s}: {H}x{W} | pos={len(pos_tiles)}, neg={len(neg_tiles)}", flush=True)
    return dict(
        name=name, x0=x0, y0=y0, H=H, W=W, split_c=split_c,
        pil_feat=pf6, pil_valid=pv6, grid_idx=grid_idx, has_pts=z["has_pts"],
        rgb=rgb_r, surv=surv, gt_body=gt_body, gt_sem3=gt_sem3, gt_junc=gt_junc, gt_afm=gt_afm,
        pos_tiles=pos_tiles, neg_tiles=neg_tiles,
    )


def infer_roi(model, dev, sc, roi):
    rx0, ry0, rx1, ry1 = roi
    c0, c1 = int(round((rx0 - sc["x0"]) / RES_M)), int(round((rx1 - sc["x0"]) / RES_M))
    r0, r1 = int(round((ry0 - sc["y0"]) / RES_M)), int(round((ry1 - sc["y0"]) / RES_M))
    Hr, Wr = r1 - r0, c1 - c0
    Hp, Wp = ((Hr + 15) // 16) * 16, ((Wr + 15) // 16) * 16
    pf, pv, occ = get_tile_pillars(sc["pil_feat"], sc["pil_valid"], sc["grid_idx"], r0, c0, Hp, Wp)
    with torch.inference_mode():
        bev = model.pfn(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), Hp, Wp)
        o = model.forward_bev(bev)
    p3 = torch.softmax(o["sem3"], dim=1)[0].cpu().numpy()[:, :Hr, :Wr]
    pb = 1.0 - p3[0]
    pp = p3[2]
    pj = torch.sigmoid(o["junc"][0, 0]).cpu().numpy()[:Hr, :Wr]
    pa = o["afm"][0].cpu().numpy()[:, :Hr, :Wr]
    return pb, pp, pj, pa, r0, r1, c0, c1


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[Step C] Training 6D HAG-Band + 3-Class Softmax PFN-HiSup on {dev}", flush=True)

    gt_0825 = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_city, _ = load_gt_regs(Path("/Users/daryl/.grok-autodl-deploy/dino_city_lvd_fulltrain/post_lines/code"))

    sc_m = load_scene_6d("0825-1", CACHE_DIR / "pfn11d_0p20m_fullpca_0825-1.npz", WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", gt_0825, SPLIT_M, is_city=False)
    sc_c = load_scene_6d("city",   CACHE_DIR / "pfn11d_0p20m_fullpca_city.npz",   WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",               gt_city, SPLIT_C, is_city=True)
    bundles = {"0825-1": sc_m, "city": sc_c}

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = PFNHisupNativeNet(in_dim=IN_DIM_6D, pfn_dim=64, fpn_dim=128, use_sem3=True).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Model] PFNHisupNativeNet(6D HAG-band, use_sem3=True) | {n_params/1e6:.2f}M params", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 36
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    ce_w = torch.tensor([1.0, 2.0, 8.0], device=dev)
    t_tr = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        m_pos = [sc_m["pos_tiles"][i] for i in rng.choice(len(sc_m["pos_tiles"]), size=min(128, len(sc_m["pos_tiles"])), replace=len(sc_m["pos_tiles"]) < 128)]
        m_neg = [sc_m["neg_tiles"][i] for i in rng.choice(len(sc_m["neg_tiles"]), size=min(24, len(sc_m["neg_tiles"])), replace=len(sc_m["neg_tiles"]) < 24)]
        c_pos = [sc_c["pos_tiles"][i] for i in rng.choice(len(sc_c["pos_tiles"]), size=min(64, len(sc_c["pos_tiles"])), replace=len(sc_c["pos_tiles"]) < 64)]
        c_neg = [sc_c["neg_tiles"][i] for i in rng.choice(len(sc_c["neg_tiles"]), size=min(12, len(sc_c["neg_tiles"])), replace=len(sc_c["neg_tiles"]) < 12)]
        ep_tiles = m_pos + m_neg + c_pos + c_neg
        rng.shuffle(ep_tiles)

        opt.zero_grad()
        l_tot, l_sem_tot, n_st = 0.0, 0.0, 0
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

            st = sc["gt_sem3"][jy : jy + TILE_PX, jx : jx + TILE_PX].copy()
            jt = sc["gt_junc"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            at = sc["gt_afm"][:, jy : jy + TILE_PX, jx : jx + TILE_PX].copy()
            vt = sc["surv"][jy : jy + TILE_PX, jx : jx + TILE_PX].astype(np.float32)
            if fx:
                st, jt, at, vt = st[:, ::-1].copy(), jt[:, ::-1].copy(), at[:, :, ::-1].copy(), vt[:, ::-1].copy()
                at[0] = -at[0]
            if fy:
                st, jt, at, vt = st[::-1, :].copy(), jt[::-1, :].copy(), at[:, ::-1, :].copy(), vt[::-1, :].copy()
                at[1] = -at[1]

            bev = model.pfn(torch.from_numpy(pf).to(dev), torch.from_numpy(pv).to(dev), torch.from_numpy(occ).to(dev), TILE_PX, TILE_PX)
            out = model.forward_bev(bev)

            s_t = torch.from_numpy(st).unsqueeze(0).to(dev)
            j_t = torch.from_numpy(jt).unsqueeze(0).unsqueeze(0).to(dev)
            a_t = torch.from_numpy(at).unsqueeze(0).to(dev)
            v_t = torch.from_numpy(vt).unsqueeze(0).unsqueeze(0).to(dev)

            # 3-class CE + foreground Dice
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
        if ep in (1, 10, 20, 30, epochs):
            print(f"  [6D-HAG Sem3] Ep {ep:2d}/{epochs} ({time.time()-t_tr:5.1f}s) | loss={l_tot/max(n_st,1):.3f} | sem3={l_sem_tot/max(n_st,1):.3f}", flush=True)

    save_pfn_hisup_model(CKPT_OUT, model, meta={"res_m": RES_M, "tile_px": TILE_PX, "in_dim": IN_DIM_6D, "use_sem3": True, "epochs": epochs})
    print(f"[Save] Persisted 6D HAG-band Sem3 weights -> {CKPT_OUT} ({CKPT_OUT.stat().st_size/1e6:.1f} MB)", flush=True)

    # 5-Zone Strict Blind-Val Evaluation with Step A MDL Decoder
    model.eval()
    eval_specs = [
        (sc_m, [("0825_north", (611570.0, 2569180.0, 611720.0, 2569330.0)),
                ("0825_mid",   (611550.0, 2569030.0, 611700.0, 2569180.0)),
                ("0825_south", (611550.0, 2568830.0, 611700.0, 2568980.0))]),
        (sc_c, [("city_roi1",  (549060.0, 4937500.0, 549260.0, 4937700.0)),
                ("city_roi2",  (549130.0, 4937700.0, 549330.0, 4937900.0))]),
    ]
    summary = {}
    for sc, rois in eval_specs:
        for rname, roi in rois:
            rx0, ry0, rx1, ry1 = roi
            pb, pp, pj, pa, r0, r1, c0, c1 = infer_roi(model, dev, sc, roi)
            polys, _ = decode_hisup_native(pb, pp, pj, pa, rx0, ry0, res_m=RES_M)
            H_r, W_r = r1 - r0, c1 - c0
            pm = np.zeros((H_r, W_r), dtype=np.uint8)
            for p in polys:
                c = np.asarray(p.exterior.coords)
                pts = np.round(np.stack([(c[:, 0] - rx0) / RES_M, (c[:, 1] - ry0) / RES_M], axis=1)).astype(np.int32)
                cv2.fillPoly(pm, [pts], 1)
            sv_m = sc["surv"][r0:r1, c0:c1]
            gm = sc["gt_body"][r0:r1, c0:c1] & sv_m
            pm_b = (pm > 0) & sv_m
            tp = int((pm_b & gm).sum()); fp = int((pm_b & ~gm).sum()); fn = int((~pm_b & gm).sum())
            verts = [len(p.exterior.coords) - 1 for p in polys]
            res = dict(
                iou=round(tp / max(tp + fp + fn, 1), 4),
                prec=round(tp / max(tp + fp, 1), 4),
                rec=round(tp / max(tp + fn, 1), 4),
                n_poly=len(polys),
                avg_v=round(float(np.mean(verts)), 2) if verts else 0.0,
                p4=round(100.0 * sum(v == 4 for v in verts) / max(len(verts), 1), 1),
            )
            summary[rname] = res
            print(f"  [6D-HAG Blind Val] {rname:11s} -> IoU={res['iou']:.4f} (P={res['prec']:.3f} R={res['rec']:.3f}) N={res['n_poly']} V={res['avg_v']:.2f} 4v={res['p4']:.1f}%", flush=True)

    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Saved summary -> {ART_DIR / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
