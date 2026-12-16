#!/usr/bin/env python3
"""Train & Persist Unified 2-Ch Pure-3D HiSup (`weights/hisup_2ch_hag_joint.pt`) on 0825-1 + City,
then run full-scene `run_hisup_on_las` vectorization (GPKG/GeoJSON/DXF) & Blind Val visual QC.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import laspy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.cad_vectorize import geom_stats
from pipeline.config import CITY_GRID, M_GRID, OUT_ROOT, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.hisup_3d import (
    HiSup2ChHAGNet,
    build_2ch_hag_input,
    rasterize_polygons,
    save_hisup_model,
)
from run_hisup_cad import run_hisup_on_las

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_OUT = WEIGHTS_DIR / "hisup_2ch_hag_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_hisup_2ch_prod")
ART_DIR.mkdir(parents=True, exist_ok=True)


def load_train_scene(name: str, las_path: Path, rgb_path: Path, grid_cfg: dict, split_x: float, is_city: bool) -> dict:
    t0 = time.time()
    H, W = grid_cfg["H"], grid_cfg["W"]
    h2, w2 = H // 2, W // 2
    las = laspy.read(str(las_path))
    xyz = np.stack([np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)], axis=1)
    cls = np.asarray(las.classification, dtype=np.uint8)
    inp = build_2ch_hag_input(xyz, cls, grid_cfg=grid_cfg, res_m=0.2)

    rgb2 = cv2.resize(np.asarray(np.load(rgb_path, mmap_mode="r"), np.uint8), (w2, h2), interpolation=cv2.INTER_AREA)
    if not is_city:
        gd = WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825"
        gt_body = cv2.resize(np.asarray(np.load(gd / "gt_body.npy", mmap_mode="r"), np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
        gt_party = cv2.resize(cv2.dilate(np.asarray(np.load(gd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
        gt_junc = cv2.resize(cv2.dilate(np.asarray(np.load(gd / "gt_junc.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)), (w2, h2), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        afm_r = np.asarray(np.load(gd / "gt_afm.npy", mmap_mode="r"), np.int8)
        gt_afm = np.stack([
            cv2.resize(afm_r[0].astype(np.float32) / 127.0, (w2, h2), interpolation=cv2.INTER_AREA),
            cv2.resize(afm_r[1].astype(np.float32) / 127.0, (w2, h2), interpolation=cv2.INTER_AREA),
        ], axis=0)
        valid = inp["has_pts"]
    else:
        cd = WORKSPACE_ROOT / "run_obj01_a/cache"
        md = WORKSPACE_ROOT / "universal_9ch_sat_v1/maps_city"
        gt_body = cv2.resize(np.asarray(np.load(cd / "gt_body.npy", mmap_mode="r"), np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
        gt_party = cv2.resize(cv2.dilate(np.asarray(np.load(cd / "gt_party.npy", mmap_mode="r"), np.uint8), np.ones((3, 3), np.uint8)), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
        surv = cv2.resize(np.asarray(np.load(cd / "surveyed_diamond_mask.npy", mmap_mode="r"), np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
        j_r = np.asarray(np.load(md / "junc.npy", mmap_mode="r"), np.float32)
        gt_junc = cv2.resize(cv2.dilate(j_r, np.ones((3, 3), np.uint8)), (w2, h2), interpolation=cv2.INTER_AREA)
        afm_r = np.load(md / "afm.npy", mmap_mode="r")
        gt_afm = np.stack([
            cv2.resize(np.asarray(afm_r[0], np.float32), (w2, h2), interpolation=cv2.INTER_AREA),
            cv2.resize(np.asarray(afm_r[1], np.float32), (w2, h2), interpolation=cv2.INTER_AREA),
        ], axis=0)
        valid = inp["has_pts"] & surv

    split_c = int(round((split_x - grid_cfg["X0"]) / 0.2))
    T, S = 512, 256
    tiles = []
    for y0 in range(0, h2 - T + 1, S):
        for x0 in range(0, split_c - T + 1, S):
            vm = valid[y0 : y0 + T, x0 : x0 + T]
            if vm.mean() < 0.20 or (gt_body[y0 : y0 + T, x0 : x0 + T] & vm).mean() < 0.005:
                continue
            tiles.append((name, y0, x0))
    print(f"  [Load] {name:6s}: {len(tiles):3d} strict-train 512x512 tiles in {time.time()-t0:.1f}s", flush=True)
    return dict(
        name=name, las_path=las_path, grid=grid_cfg, rgb2=rgb2, x2=inp["x2"], has_pts=inp["has_pts"],
        gt_body=gt_body, gt_party=gt_party, gt_junc=gt_junc, gt_afm=gt_afm,
        valid=valid, split_c=split_c, tiles=tiles,
    )


def eval_and_render_full(sc: dict, out_dir: Path, prefix: str, roi: tuple[float, float, float, float]) -> dict:
    p_gpkg, gdf, aux = run_hisup_on_las(
        sc["las_path"], out_dir, prefix=prefix, ckpt_path=CKPT_OUT, res_m=0.2, grid_cfg=sc["grid"]
    )
    pb, pp, pj = aux["pb"], aux["pp"], aux["pj"]
    polys = list(gdf.geometry)

    # Full Blind Val Body pixel metrics (X >= split_x)
    vm_val = sc["valid"].copy()
    vm_val[:, : sc["split_c"]] = False
    p_val = (pb >= 0.5) & vm_val
    g_val = sc["gt_body"] & vm_val
    tp_a, fp_a, fn_a = int((p_val & g_val).sum()), int((p_val & ~g_val).sum()), int((~p_val & g_val).sum())
    full_px = dict(
        iou=round(tp_a / max(tp_a + fp_a + fn_a, 1), 4),
        prec=round(tp_a / max(tp_a + fp_a, 1), 4),
        rec=round(tp_a / max(tp_a + fn_a, 1), 4),
    )

    # ROI Vector Polygon metrics
    rx0, ry0, rx1, ry1 = roi
    rc0, rc1 = int(round((rx0 - sc["grid"]["X0"]) / 0.2)), int(round((rx1 - sc["grid"]["X0"]) / 0.2))
    rr0, rr1 = int(round((ry0 - sc["grid"]["Y0"]) / 0.2)), int(round((ry1 - sc["grid"]["Y0"]) / 0.2))
    roi_polys = [p for p in gdf.cx[rx0:rx1, ry0:ry1].geometry if p is not None and not p.is_empty]
    pm = rasterize_polygons(roi_polys, roi, res_m=0.2) & sc["valid"][rr0:rr1, rc0:rc1]
    gm = sc["gt_body"][rr0:rr1, rc0:rc1] & sc["valid"][rr0:rr1, rc0:rc1]
    tp, fp, fn = int((pm & gm).sum()), int((pm & ~gm).sum()), int((~pm & gm).sum())
    st = geom_stats(roi_polys)
    n_rect4 = sum(1 for p in roi_polys if len(p.exterior.coords) - 1 == 4)
    roi_res = dict(
        iou=round(tp / max(tp + fp + fn, 1), 4),
        prec=round(tp / max(tp + fp, 1), 4),
        rec=round(tp / max(tp + fn, 1), 4),
        n_polys=st["n"],
        mean_verts=round(st["mean_verts"], 2),
        oblique_pct=round(st["oblique_pct"], 1),
        rect4_pct=round(100.0 * n_rect4 / max(len(roi_polys), 1), 1),
    )

    # Render 3-panel QC figure (HAG_bldg | Learned Cues | Final Polygons vs GT)
    rgb_r = sc["rgb2"][rr0:rr1, rc0:rc1]
    gt_r = sc["gt_body"][rr0:rr1, rc0:rc1]
    pb_r, pp_r, pj_r = pb[rr0:rr1, rc0:rc1], pp[rr0:rr1, rc0:rc1], pj[rr0:rr1, rc0:rc1]
    gt_cnts, _ = cv2.findContours(gt_r.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    fig, axes = plt.subplots(1, 3, figsize=(21, 7.2), dpi=135)
    fig.suptitle(
        f"{sc['name']} Full-Scene Production 2-Ch HiSup (w/ Corner-Fallback Fix) | "
        f"Total={len(polys)} polys | Blind Val Body={full_px['iou']:.4f} | ROI Poly IoU={roi_res['iou']:.4f} (P={roi_res['prec']:.3f} R={roi_res['rec']:.3f}, verts={roi_res['mean_verts']})",
        fontsize=12.5, fontweight="bold", y=0.98,
    )
    def draw_gt(ax):
        for cnt in gt_cnts:
            if len(cnt) < 3: continue
            pt = cnt[:, 0, :].astype(np.float64)
            ax.plot(rx0 + np.append(pt[:, 0], pt[0, 0]) * 0.2, ry0 + np.append(pt[:, 1], pt[0, 1]) * 0.2, color="#FFE600", lw=1.2, alpha=0.85)

    hb_r = np.expm1(sc["x2"][0, rr0:rr1, rc0:rc1])
    axes[0].imshow(np.clip(hb_r, 0, 18), cmap="turbo", origin="lower", extent=[rx0, rx1, ry0, ry1]); draw_gt(axes[0])
    axes[0].set_title("1. Ch0 Input: Veg-Stripped HAG_bldg (0-18m)\n(Pure 3D LAS ONLY — ZERO RGB/DOM)", fontsize=10.5, fontweight="bold")

    hm = rgb_r.astype(np.float32) * 0.55
    hm[pb_r >= 0.5] = hm[pb_r >= 0.5] * 0.4 + np.array([40, 230, 90]) * 0.6
    hm[pp_r >= 0.35] = np.array([255, 0, 230])
    axes[1].imshow(np.clip(hm, 0, 255).astype(np.uint8), origin="lower", extent=[rx0, rx1, ry0, ry1])
    axes[1].set_title("2. Learned Body (Green) + Party Wall (Magenta)", fontsize=10.5, fontweight="bold")

    axes[2].imshow(rgb_r, origin="lower", extent=[rx0, rx1, ry0, ry1]); draw_gt(axes[2])
    for p in roi_polys:
        gx, gy = p.exterior.xy
        axes[2].plot(gx, gy, color="#00F5FF", lw=1.7, alpha=0.95)
        axes[2].scatter(gx[:-1], gy[:-1], s=14, color="#FF2266", zorder=5)
    axes[2].set_title(
        f"3. Final HiSup Polygons (Cyan) vs GT (Yellow)\n"
        f"IoU={roi_res['iou']:.4f} | n={roi_res['n_polys']} | verts={roi_res['mean_verts']} | 4-vert={roi_res['rect4_pct']}%",
        fontsize=10.5, fontweight="bold",
    )
    for ax in axes:
        ax.set_xlim(rx0, rx1); ax.set_ylim(ry0, ry1); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = ART_DIR / f"{sc['name']}_hisup_2ch_prod_qc.png"
    fig.savefig(out_png, dpi=135); plt.close(fig)

    full_st = geom_stats(polys)
    return dict(
        full_scene_polys=full_st,
        full_blind_val_body_px=full_px,
        roi_poly=roi_res,
        gpkg=str(p_gpkg),
        qc_png=str(out_png),
    )


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    print("[1/3] Loading 0825-1 (Joint v3 LAS) & City (Joint v2 LAS) 2-Ch HAG inputs...", flush=True)
    sc_m = load_train_scene(
        "0825-1", OUT_ROOT / "0825_joint_v3/0825_joint_v3_0p25m.las",
        WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", M_GRID, SPLIT_M, is_city=False,
    )
    sc_c = load_train_scene(
        "city", OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las",
        WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", CITY_GRID, SPLIT_C, is_city=True,
    )
    bundles = {"0825-1": sc_m, "city": sc_c}
    all_tiles = sc_m["tiles"] + sc_c["tiles"]

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = HiSup2ChHAGNet(fpn_dim=128, pretrained=True).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    epochs = 20
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    T, bs = 512, 4

    t_tr = time.time()
    print(f"[2/3] Training Joint 2-Ch HAG HiSup ({len(all_tiles)} tiles, {epochs} ep, 40% HAG_bldg drop) on {dev}...", flush=True)
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(all_tiles))
        l_tot, n_st = 0.0, 0
        for i in range(0, len(order), bs):
            bx_l, bb_l, bp_l, bj_l, ba_l, bv_l = [], [], [], [], [], []
            for idx in order[i : i + bs]:
                sname, y0, x0 = all_tiles[idx]
                sc = bundles[sname]
                h2, _ = sc["gt_body"].shape
                jy = int(np.clip(y0 + rng.integers(-32, 33), 0, h2 - T))
                jx = int(np.clip(x0 + rng.integers(-32, 33), 0, sc["split_c"] - T))
                xt = sc["x2"][:, jy : jy + T, jx : jx + T].copy()
                bt = sc["gt_body"][jy : jy + T, jx : jx + T].astype(np.float32)
                pt = sc["gt_party"][jy : jy + T, jx : jx + T].astype(np.float32)
                jt = sc["gt_junc"][jy : jy + T, jx : jx + T].astype(np.float32)
                at = sc["gt_afm"][:, jy : jy + T, jx : jx + T].copy()
                vt = sc["valid"][jy : jy + T, jx : jx + T].astype(np.float32)
                if rng.random() < 0.5:
                    xt = xt[:, :, ::-1].copy()
                    bt, pt, jt, at, vt = bt[:, ::-1].copy(), pt[:, ::-1].copy(), jt[:, ::-1].copy(), at[:, :, ::-1].copy(), vt[:, ::-1].copy()
                    at[0] = -at[0]
                if rng.random() < 0.5:
                    xt = xt[:, ::-1, :].copy()
                    bt, pt, jt, at, vt = bt[::-1, :].copy(), pt[::-1, :].copy(), jt[::-1, :].copy(), at[:, ::-1, :].copy(), vt[::-1, :].copy()
                    at[1] = -at[1]
                bx_l.append(xt); bb_l.append(bt); bp_l.append(pt); bj_l.append(jt); ba_l.append(at); bv_l.append(vt)

            x_t = torch.from_numpy(np.stack(bx_l)).to(dev)
            b_t = torch.from_numpy(np.stack(bb_l)).unsqueeze(1).to(dev)
            p_t = torch.from_numpy(np.stack(bp_l)).unsqueeze(1).to(dev)
            j_t = torch.from_numpy(np.stack(bj_l)).unsqueeze(1).to(dev)
            a_t = torch.from_numpy(np.stack(ba_l)).to(dev)
            v_t = torch.from_numpy(np.stack(bv_l)).unsqueeze(1).to(dev)

            opt.zero_grad()
            out = model(x_t, bldg_drop_p=0.40)
            lb_bce = (F.binary_cross_entropy_with_logits(out["body"], b_t, reduction="none") * v_t).sum() / v_t.sum().clamp(min=1.0)
            pb = torch.sigmoid(out["body"]) * v_t
            lb_dice = 1.0 - (2.0 * (pb * b_t * v_t).sum() + 1.0) / (pb.sum() + (b_t * v_t).sum() + 1.0)

            pw = torch.tensor([8.0], device=dev)
            lp_bce = (F.binary_cross_entropy_with_logits(out["party"], p_t, pos_weight=pw, reduction="none") * v_t).sum() / v_t.sum().clamp(min=1.0)
            pp = torch.sigmoid(out["party"]) * v_t
            lp_dice = 1.0 - (2.0 * (pp * p_t * v_t).sum() + 1.0) / (pp.sum() + (p_t * v_t).sum() + 1.0)

            j_w = (1.0 + 15.0 * j_t) * v_t
            lj = (F.binary_cross_entropy_with_logits(out["junc"], j_t, reduction="none") * j_w).sum() / j_w.sum().clamp(min=1.0)

            afm_m = ((b_t > 0.5) | (j_t > 0.05)).float() * v_t
            la = (F.l1_loss(out["afm"], a_t, reduction="none") * afm_m).sum() / afm_m.sum().clamp(min=1.0)

            loss = (lb_bce + 0.5 * lb_dice) + 0.6 * (lp_bce + 0.5 * lp_dice) + 2.0 * lj + 0.5 * la
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            l_tot += float(loss.detach()); n_st += 1
        sched.step()
        if ep in (1, 5, 10, 15, epochs):
            print(f"  [HiSup-2Ch] Ep {ep:2d}/{epochs} ({time.time()-t_tr:4.1f}s) | loss={l_tot/max(n_st,1):.4f}", flush=True)

    save_hisup_model(CKPT_OUT, model, meta={"res_m": 0.2, "channels": ["log1p(HAG_bldg)", "log1p(HAG_all)"], "bldg_drop_p": 0.40, "scenes": ["0825-1", "city"]})
    print(f"[Save] Persisted unified 2-ch HiSup weights -> {CKPT_OUT} ({CKPT_OUT.stat().st_size/1e6:.1f} MB)", flush=True)

    print("\n[3/3] Running Full-Scene Production Vectorization (run_hisup_on_las) & Blind Val QC...", flush=True)
    res_m = eval_and_render_full(sc_m, OUT_ROOT / "0825_hisup_2ch", "0825_hisup_2ch", (611570.0, 2569180.0, 611720.0, 2569330.0))
    res_c = eval_and_render_full(sc_c, OUT_ROOT / "city_hisup_2ch", "city_hisup_2ch", (549060.0, 4937500.0, 549260.0, 4937700.0))

    summary = {"0825-1": res_m, "city": res_c, "ckpt": str(CKPT_OUT)}
    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE in {time.time()-t0:.1f}s:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
