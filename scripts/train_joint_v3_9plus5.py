#!/usr/bin/env python3
"""Gate 3: Train Pure-3D Joint v3 (Minimal 9-d nodes + 5-d pure-geom edges |d_scat| + Gate-1 GT Hygiene).

Zero new fixed radii, zero RGB, zero manual post-processing!
Strict Train/Val split:
  - 0825-1 : Train X < 611550 (23 tiles) | Blind Val X >= 611550 (10 tiles + Val North)
  - City   : Train X < 549050 (20 tiles) | Blind Val X >= 549050 (4 tiles, strictly inside valid_gt_mask!)
"""
from __future__ import annotations

import glob
import sys
import time
from pathlib import Path

import laspy
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import CITY_GRID, CKPT_PATH, M_GRID, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.refine import build_valid_gt_mask, label_refined_superpoints, refine_graph
from pipeline.spt_model import SuperpointTransformerDALES8, adaptive_graphcut_building, load_modelA, slice_p1
from pipeline.tin_hag import build_tile_graph, filter_connected_ground
from scripts.train_stage2_hag_repart import PH, RX0, RY0, score_2d

OUT_SPT = WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt"


def build_v3_tile(pts: np.ndarray, rx0: float, ry0: float, grid_cfg: dict, m1, mu1, sd1, dev, gt_body_mm, gt_bnd_mm, valid_gt_mask):
    g = build_tile_graph(pts, None, rx0, ry0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    if g is None:
        return None
    x1, ea = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
    r = refine_graph(g, p1, gnd, cfg=PROFILE_1TO500)

    x0, y0, G, H, W = grid_cfg["X0"], grid_cfg["Y0"], grid_cfg["G"], grid_cfg["H"], grid_cfg["W"]
    world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]])
    px = np.clip(((world[:, 0] - x0) / G).astype(np.int32), 0, W - 1)
    py = np.clip(((world[:, 1] - y0) / G).astype(np.int32), 0, H - 1)
    gb = gt_body_mm[py, px] > 0
    ge = (gt_bnd_mm[py, px] > 0) if gt_bnd_mm is not None else np.zeros_like(gb)
    vg = valid_gt_mask[py, px] if valid_gt_mask is not None else None

    y = label_refined_superpoints(r["sp"], r["n_sp"], g["vox_gf8"], r["vox_hag"], gb, ge, vox_valid_gt=vg)
    return dict(
        x_s2=torch.from_numpy(r["x9"]),
        edge_index=torch.from_numpy(r["edge_index"]),
        ea_5d=torch.from_numpy(r["ea5"]),
        ea_4d=torch.from_numpy(r["ea4"]),
        sz=torch.from_numpy(r["sz"]),
        hag_sp=r["hag_sp"],
        y=torch.from_numpy(y),
    )


def main():
    t0 = time.time()
    m1, mu1, sd1, m2_v2, mu2_v2, sd2_v2, dev = load_modelA(CKPT_PATH)
    ck_v2 = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    # Gate-1 Valid GT Masks
    gt_m_body = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_m_bnd = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")
    gt_c_body = np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy", mmap_mode="r")
    vm_c = build_valid_gt_mask((gt_c_body > 0).astype(np.uint8))

    # 1. Build 0825-1 tiles
    las_m = sorted(glob.glob("/Users/daryl/Downloads/0825-1/LAS_0.10m/*.las"))
    meta_m = []
    for f in las_m:
        with laspy.open(f) as fh:
            h = fh.header
            meta_m.append((f, float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])))

    def load_m_roi(x0_r, x1_r, y0_r, y1_r):
        chunks = []
        for f, mn_x, mx_x, mn_y, mx_y in meta_m:
            if mx_x < x0_r or mn_x > x1_r or mx_y < y0_r or mn_y > y1_r:
                continue
            las = laspy.read(f)
            lx, ly, lz = np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)
            m = (lx >= x0_r) & (lx < x1_r) & (ly >= y0_r) & (ly < y1_r)
            if m.any():
                chunks.append(np.stack([lx[m], ly[m], lz[m]], axis=1))
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float64)

    tr_m, va_m = [], []
    print("[Gate3-v3] 1/2 Building 9+5 tiles for 0825-1...", flush=True)
    for tx in [610800.0, 610950.0, 611100.0, 611250.0, 611400.0, 611550.0, 611700.0]:
        for ty in [2568650.0, 2568800.0, 2568950.0, 2569100.0, 2569250.0]:
            pts = load_m_roi(tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            item = build_v3_tile(pts, tx, ty, M_GRID, m1, mu1, sd1, dev, gt_m_body, gt_m_bnd, None)
            if item is not None:
                (tr_m if tx < 611550.0 else va_m).append(item)
    print(f"  0825-1: {len(tr_m)} train + {len(va_m)} blind-val ({time.time()-t0:.1f}s)", flush=True)

    # 2. Build City tiles (with Gate-1 valid_gt_mask!)
    city_targets = [
        (tx, ty)
        for tx in [548100.0, 548300.0, 548500.0, 548700.0, 548900.0, 549100.0]
        for ty in [4937320.0, 4937520.0, 4937720.0, 4937920.0]
    ]
    buckets = {t: [] for t in city_targets}
    print(f"[Gate3-v3] 2/2 Streaming City LAS (with valid_gt_mask) into {len(city_targets)} tiles...", flush=True)
    for lf in sorted(glob.glob("/Users/daryl/Downloads/split/city/las_0.10m/*.las")):
        with laspy.open(lf) as fh:
            h = fh.header
            mn_x, mx_x, mn_y, mx_y = float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])
            active = [(tx, ty) for tx, ty in city_targets if not (mx_x < tx or mn_x > tx + 200.0 or mx_y < ty or mn_y > ty + 200.0)]
            if not active:
                continue
            for ch in fh.chunk_iterator(5_000_000):
                lx, ly, lz = np.asarray(ch.x, np.float64), np.asarray(ch.y, np.float64), np.asarray(ch.z, np.float64)
                for tx, ty in active:
                    m = (lx >= tx) & (lx < tx + 200.0) & (ly >= ty) & (ly < ty + 200.0)
                    if m.any():
                        buckets[(tx, ty)].append(np.stack([lx[m], ly[m], lz[m]], axis=1))

    tr_c, va_c = [], []
    n_ign_c, n_tot_c = 0, 0
    for tx, ty in city_targets:
        chunks = buckets[(tx, ty)]
        buckets[(tx, ty)] = []
        if not chunks:
            continue
        pts = np.concatenate(chunks, axis=0)
        if len(pts) < 30000:
            continue
        item = build_v3_tile(pts, tx, ty, CITY_GRID, m1, mu1, sd1, dev, gt_c_body, None, vm_c)
        if item is None:
            continue
        y_np = item["y"].numpy()
        n_tot_c += len(y_np)
        n_ign_c += int((y_np < 0).sum())
        if int((y_np >= 0).sum()) < 50:
            continue
        (tr_c if tx < 549050.0 else va_c).append(item)
    print(f"  City  : {len(tr_c)} train + {len(va_c)} blind-val | ignored {n_ign_c:,}/{n_tot_c:,} SPs ({100*n_ign_c/max(n_tot_c,1):.1f}%) ({time.time()-t0:.1f}s)", flush=True)

    # 3. Train Joint v3 (9-d nodes + 5-d pure-geom edges)
    train_bal = tr_m + tr_m + tr_c
    cnt_cls = np.zeros(8, dtype=np.float64)
    for g in train_bal:
        y, s = g["y"].numpy(), g["sz"].numpy()
        for c in (0, 1, 7):
            cnt_cls[c] += float(s[y == c].sum())
    w_auto = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_auto[c] = float(np.sqrt(cnt_cls[0] / max(cnt_cls[c], 1.0)))
    m_act = float(np.mean([w_auto[0], w_auto[1], w_auto[7]]))
    for c in (0, 1, 7):
        w_auto[c] /= m_act
    print(f"[Gate3-v3] Auto class weights: gnd={w_auto[0]:.2f}, veg={w_auto[1]:.2f}, bldg={w_auto[7]:.2f}", flush=True)

    all_x2 = torch.cat([g["x_s2"] for g in train_bal], dim=0)
    mu2 = all_x2.mean(0, keepdim=True)
    sd2 = all_x2.std(0, keepdim=True).clamp(min=1e-4)

    m2 = SuperpointTransformerDALES8(in_ch=9, edge_ch=5, hid=96, n_layers=4, n_cls=8).to(dev)
    cls_w = torch.tensor(w_auto, device=dev)

    def eval_sc(model, graphs, mu_v, sd_v, use_5d=True):
        model.eval()
        cm = np.zeros((8, 8), np.int64)
        with torch.inference_mode():
            for g in graphs:
                ea = g["ea_5d"] if use_5d else g["ea_4d"]
                pred = model(((g["x_s2"] - mu_v) / sd_v).to(dev), g["edge_index"].to(dev), ea.to(dev)).argmax(1).cpu().numpy()
                yt, s = g["y"].numpy(), g["sz"].numpy().astype(np.int64)
                m = yt >= 0
                for ct in (0, 1, 7):
                    for cp in (0, 1, 7):
                        cm[ct, cp] += int(s[m & (yt == ct) & (pred == cp)].sum())
        iou = lambda c: cm[c, c] / max(cm[c].sum() + cm[:, c].sum() - cm[c, c], 1)
        tp = cm[7, 7]; fp = cm[:, 7].sum() - tp; fn = cm[7].sum() - tp
        return iou(0), iou(1), tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)

    # First print v2 baseline on the EXACT SAME clean Gate-1 blind-val sets!
    rm_v2 = eval_sc(m2_v2, va_m, mu2_v2, sd2_v2, use_5d=False)
    rc_v2 = eval_sc(m2_v2, va_c, mu2_v2, sd2_v2, use_5d=False)
    print(f"[Gate3-v3] Joint v2 Baseline on Clean BlindVal | 0825(g={rm_v2[0]:.2f} b={rm_v2[2]:.3f} P={rm_v2[3]:.3f} R={rm_v2[4]:.3f}) | City(g={rc_v2[0]:.2f} b={rc_v2[2]:.3f} P={rc_v2[3]:.3f} R={rc_v2[4]:.3f})", flush=True)

    EP = 25
    opt = torch.optim.AdamW(m2.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP, eta_min=1e-4)
    rng = np.random.default_rng(42)
    best_sc, best_sd = -1.0, None
    t1 = time.time()
    print(f"[Gate3-v3] Training Pure-3D Joint v3 (9+5 + GT hygiene) for {EP} epochs...", flush=True)
    for ep in range(1, EP + 1):
        m2.train()
        ls = 0.0
        for idx_g in rng.permutation(len(train_bal)):
            g = train_bal[idx_g]
            x = ((g["x_s2"] - mu2) / sd2).to(dev)
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea_5d"].to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt.zero_grad()
            x_in = x + torch.randn_like(x) * 0.05
            x_in[torch.rand(x_in.shape[0], device=dev) < 0.25, 8] = 0.0
            lg = m2(x_in, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
            opt.step()
            ls += float(loss.detach())
        sched.step()
        if ep % 5 == 0 or ep == 1:
            rm = eval_sc(m2, va_m, mu2, sd2, use_5d=True)
            rc = eval_sc(m2, va_c, mu2, sd2, use_5d=True)
            sc = 0.15 * (rm[0] + rc[0]) + 0.35 * (rm[2] + rc[2])
            if sc > best_sc:
                best_sc, best_sd = sc, {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(
                f"  Ep {ep:2d}/{EP} ({time.time()-t1:3.0f}s) loss={ls/len(train_bal):.3f} | "
                f"0825(g={rm[0]:.2f} b={rm[2]:.3f} P={rm[3]:.3f} R={rm[4]:.3f}) | "
                f"City(g={rc[0]:.2f} b={rc[2]:.3f} P={rc[3]:.3f} R={rc[4]:.3f})",
                flush=True,
            )

    m2.load_state_dict(best_sd)
    m2.eval()
    torch.save({
        "name": "ModelA_v3_Pure3D_9plus5_GTHygiene_City_0825",
        "scenes": ["0825-1", "city"],
        "vox_s": 0.25, "in_ch": 9, "edge_ch_s1": 4, "edge_ch_s2": 5, "hag_repart": True,
        "stage1_state_dict": ck_v2["stage1_state_dict"], "mu1": mu1, "sd1": sd1,
        "stage2_state_dict": best_sd, "mu2": mu2, "sd2": sd2,
    }, OUT_SPT)
    print(f"[Gate3-v3] Saved Joint v3 -> {OUT_SPT}", flush=True)

    # Final Blind Val North 2D A/B (v2 vs v3)
    xyz_vn = np.load(WORKSPACE_ROOT / "roofer_0825_demo/val_north_raw_pts.npz")["xyz"].astype(np.float64)
    c0, r0 = int((RX0 - M_GRID["X0"]) / 0.1), int((RY0 - M_GRID["Y0"]) / 0.1)
    gt_vn = (gt_m_body[r0:r0 + PH, c0:c0 + PH] > 0).astype(np.uint8)
    g_vn = build_tile_graph(xyz_vn, None, RX0, RY0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    world_vn = g_vn["vox_pos"].astype(np.float64) + np.array([g_vn["rx0"], g_vn["ry0"], g_vn["z0"]])
    x1, ea = slice_p1(g_vn)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g_vn["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g_vn["edge_index"].numpy(), np.expm1(g_vn["x"][:, 28].numpy()))
    r_vn = refine_graph(g_vn, p1, gnd, cfg=PROFILE_1TO500)

    with torch.inference_mode():
        p2_v2 = m2_v2(((torch.from_numpy(r_vn["x9"]) - mu2_v2) / sd2_v2).to(dev), torch.from_numpy(r_vn["edge_index"]).to(dev), torch.from_numpy(r_vn["ea4"]).to(dev)).softmax(-1).cpu().numpy()
        p2_v3 = m2(((torch.from_numpy(r_vn["x9"]) - mu2) / sd2).to(dev), torch.from_numpy(r_vn["edge_index"]).to(dev), torch.from_numpy(r_vn["ea5"]).to(dev)).softmax(-1).cpu().numpy()
    pr_v2 = adaptive_graphcut_building(p2_v2, r_vn["edge_index"], r_vn["ea4"], r_vn["hag_sp"])[r_vn["sp"]]
    pr_v3 = adaptive_graphcut_building(p2_v3, r_vn["edge_index"], r_vn["ea4"], r_vn["hag_sp"])[r_vn["sp"]]

    print("\n=== Gate 3 Final A/B on 0825-1 Blind Val North ===")
    for name, pr in [("A Joint v2 (9+4)           ", pr_v2), ("B Joint v3 (9+5+GTHygiene) ", pr_v3)]:
        _, iou, P, R = score_2d(world_vn, pr == 7, gt_vn)
        print(f"  {name}: IoU={iou:.4f}  P={P:.4f}  R={R:.4f} | bldg_vox={(pr==7).sum():,}")


if __name__ == "__main__":
    main()
