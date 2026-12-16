#!/usr/bin/env python3
"""Step 2: Build HAG-Refined Pure-Geometry Superpoint Graphs (Zero RGB) & Retrain Stage-2 SPT on 0825-1.

Strictly separates Train (X < 611550) and Blind Val (X >= 611550 + Val North).
Outputs:
  - weights/spt_modelA_v2_hag_repart.pt  (unified Stage-1 + HAG-repartitioned Stage-2 checkpoint)
  - outputs/error_audit_val_north_v2.png (visual A/B comparison on Blind Val North)
"""
from __future__ import annotations

import glob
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pipeline.config import CKPT_PATH, M_GRID, NODE_S2_BASE_COLS, OUT_ROOT, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.refine import label_refined_superpoints, refine_graph, tin_dtm_vertices, voxel_hag
from pipeline.spt_model import SuperpointTransformerDALES8, adaptive_graphcut_building, load_modelA, slice_p1
from pipeline.tin_hag import build_tile_graph, delaunay_tin_hag, filter_connected_ground
from scripts.diagnose_errors import PH, RX0, RY0, classify_error_buckets

SPLIT_X = 611550.0
OUT_CKPT = WEIGHTS_DIR / "spt_modelA_v2_hag_repart.pt"


def build_refined_tile(pts: np.ndarray, rx0: float, ry0: float, m1, mu1, sd1, dev, gt_body_mm=None, gt_bnd_mm=None):
    """Pass-0 (zero RGB) -> Stage-1 -> Connected Ground -> Per-Voxel TIN HAG -> HAG-Aware Re-Partition -> 9+4 features."""
    g = build_tile_graph(pts, None, rx0, ry0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    if g is None:
        return None, None
    x1, ea = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
    r = refine_graph(g, p1, gnd, cfg=PROFILE_1TO500)

    item = dict(
        x_s2=torch.from_numpy(r["x9"]),
        edge_index=torch.from_numpy(r["edge_index"]),
        ea_4d=torch.from_numpy(r["ea4"]),
        sz=torch.from_numpy(r["sz"]),
        hag_sp=r["hag_sp"],
        sp=r["sp"],
        vox_hag=r["vox_hag"],
        vox_pos=g["vox_pos"],
        vox_gf8=g["vox_gf8"],
        rx0=g["rx0"],
        ry0=g["ry0"],
        z0=g["z0"],
    )
    if gt_body_mm is not None and gt_bnd_mm is not None:
        x0, y0, G, H, W = M_GRID["X0"], M_GRID["Y0"], M_GRID["G"], M_GRID["H"], M_GRID["W"]
        world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]])
        px = np.clip(((world[:, 0] - x0) / G).astype(np.int32), 0, W - 1)
        py = np.clip(((world[:, 1] - y0) / G).astype(np.int32), 0, H - 1)
        y = label_refined_superpoints(
            r["sp"], r["n_sp"], g["vox_gf8"], r["vox_hag"], gt_body_mm[py, px] > 0, gt_bnd_mm[py, px] > 0
        )
        item["y"] = torch.from_numpy(y)
    return g, item


def score_2d(vox_world: np.ndarray, is_b: np.ndarray, gt: np.ndarray):
    m = np.zeros((PH, PH), np.uint8)
    px = ((vox_world[:, 0] - RX0) / 0.1).astype(int)
    py = ((vox_world[:, 1] - RY0) / 0.1).astype(int)
    ok = (px >= 0) & (px < PH) & (py >= 0) & (py < PH) & is_b
    m[py[ok], px[ok]] = 1
    k5, k3 = np.ones((5, 5), np.uint8), np.ones((3, 3), np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_CLOSE, k5), cv2.MORPH_OPEN, k3)
    tp = int((m & gt).sum())
    fp = int((m & (1 - gt)).sum())
    fn = int(((1 - m) & gt).sum())
    return m, tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)


def main():
    t0 = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    m1, mu1, sd1, m2_old, mu2_old, sd2_old, dev = load_modelA(CKPT_PATH)
    ck_old = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)

    gt_body_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_bnd_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")

    las_files = sorted(glob.glob("/Users/daryl/Downloads/0825-1/LAS_0.10m/*.las"))
    las_meta = []
    for f in las_files:
        with laspy.open(f) as fh:
            h = fh.header
            las_meta.append((f, float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])))

    def load_roi(x0_r, x1_r, y0_r, y1_r):
        chunks = []
        for f, mn_x, mx_x, mn_y, mx_y in las_meta:
            if mx_x < x0_r or mn_x > x1_r or mx_y < y0_r or mn_y > y1_r:
                continue
            las = laspy.read(f)
            lx, ly, lz = np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)
            m = (lx >= x0_r) & (lx < x1_r) & (ly >= y0_r) & (ly < y1_r)
            if m.any():
                chunks.append(np.stack([lx[m], ly[m], lz[m]], axis=1))
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 3), dtype=np.float64)

    xs_all = [610800.0, 610950.0, 611100.0, 611250.0, 611400.0, 611550.0, 611700.0]
    ys_all = [2568650.0, 2568800.0, 2568950.0, 2569100.0, 2569250.0]
    tr_graphs, va_graphs = [], []
    print("[Step2] Building HAG-refined zero-RGB superpoint graphs for 0825-1 (Train X<611550 / Val X>=611550)...", flush=True)
    for tx in xs_all:
        for ty in ys_all:
            pts = load_roi(tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            _, item = build_refined_tile(pts, tx, ty, m1, mu1, sd1, dev, gt_body_mm, gt_bnd_mm)
            if item is None:
                continue
            # Drop heavy voxel arrays from cached train/val graphs to save RAM
            slim = {k: item[k] for k in ("x_s2", "edge_index", "ea_4d", "sz", "hag_sp", "y")}
            if tx < SPLIT_X:
                tr_graphs.append(slim)
            else:
                va_graphs.append(slim)
    print(f"[Step2] Built {len(tr_graphs)} train + {len(va_graphs)} blind-val HAG-refined tiles in {time.time()-t0:.1f}s!", flush=True)

    # Auto inverse-sqrt class weights
    cnt_cls = np.zeros(8, dtype=np.float64)
    for g in tr_graphs:
        y = g["y"].numpy()
        s = g["sz"].numpy()
        for c in (0, 1, 7):
            cnt_cls[c] += float(s[y == c].sum())
    w_auto = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_auto[c] = float(np.sqrt(cnt_cls[0] / max(cnt_cls[c], 1.0)))
    m_act = float(np.mean([w_auto[0], w_auto[1], w_auto[7]]))
    for c in (0, 1, 7):
        w_auto[c] /= m_act
    print(f"[Step2] Auto class weights: gnd={w_auto[0]:.2f}, veg={w_auto[1]:.2f}, bldg={w_auto[7]:.2f}", flush=True)

    all_x2 = torch.cat([g["x_s2"] for g in tr_graphs], dim=0)
    mu2 = all_x2.mean(0, keepdim=True)
    sd2 = all_x2.std(0, keepdim=True).clamp(min=1e-4)

    m2 = SuperpointTransformerDALES8(in_ch=9, edge_ch=4, hid=96, n_layers=4, n_cls=8).to(dev)
    cls_w = torch.tensor(w_auto, device=dev)

    def eval_val():
        m2.eval()
        cm = np.zeros((8, 8), np.int64)
        with torch.inference_mode():
            for g in va_graphs:
                pred = m2(((g["x_s2"] - mu2) / sd2).to(dev), g["edge_index"].to(dev), g["ea_4d"].to(dev)).argmax(1).cpu().numpy()
                yt = g["y"].numpy()
                s = g["sz"].numpy().astype(np.int64)
                m = yt >= 0
                for ct in (0, 1, 7):
                    for cp in (0, 1, 7):
                        cm[ct, cp] += int(s[m & (yt == ct) & (pred == cp)].sum())
        iou = lambda c: cm[c, c] / max(cm[c].sum() + cm[:, c].sum() - cm[c, c], 1)
        tp = cm[7, 7]; fp = cm[:, 7].sum() - tp; fn = cm[7].sum() - tp
        return iou(0), iou(1), tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)

    EP = 30
    opt = torch.optim.AdamW(m2.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EP, eta_min=1e-4)
    rng = np.random.default_rng(42)
    best_sc, best_sd = -1.0, None
    t1 = time.time()
    print(f"[Step2] Training Stage-2 SPT v2 on HAG-refined superpoints for {EP} epochs...", flush=True)
    for ep in range(1, EP + 1):
        m2.train()
        ls = 0.0
        for idx_g in rng.permutation(len(tr_graphs)):
            g = tr_graphs[idx_g]
            x = ((g["x_s2"] - mu2) / sd2).to(dev)
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea_4d"].to(dev), g["y"].to(dev), g["sz"].to(dev)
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
            g_i, v_i, b_i, b_p, b_r = eval_val()
            sc = 0.2 * g_i + 0.8 * b_i
            if sc > best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(f"  Ep {ep:2d}/{EP} ({time.time()-t1:3.0f}s) loss={ls/len(tr_graphs):.3f} | BlindVal g={g_i:.2f} v={v_i:.2f} b={b_i:.3f} (P={b_p:.3f} R={b_r:.3f})", flush=True)

    m2.load_state_dict(best_sd)
    m2.eval()
    torch.save({
        "name": "ModelA_v2_HAG_Repartitioned_Stage2_0825",
        "vox_s": 0.25, "in_ch": 9, "edge_ch": 4, "hag_repart": True,
        "stage1_state_dict": ck_old["stage1_state_dict"], "mu1": mu1, "sd1": sd1,
        "stage2_state_dict": best_sd, "mu2": mu2, "sd2": sd2,
    }, OUT_CKPT)
    print(f"[Step2] Saved v2 checkpoint -> {OUT_CKPT}", flush=True)

    # Strict Blind Val North A/B (Baseline v1 vs HAG-Repartitioned v2)
    xyz_vn = np.load(WORKSPACE_ROOT / "roofer_0825_demo/val_north_raw_pts.npz")["xyz"].astype(np.float64)
    c0, r0 = int((RX0 - M_GRID["X0"]) / 0.1), int((RY0 - M_GRID["Y0"]) / 0.1)
    gt_vn = (gt_body_mm[r0:r0 + PH, c0:c0 + PH] > 0).astype(np.uint8)
    rgb_vn = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")[r0:r0 + PH, c0:c0 + PH].copy()
    gt_dil1m = cv2.dilate(gt_vn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

    g_vn, item_vn = build_refined_tile(xyz_vn, RX0, RY0, m1, mu1, sd1, dev)
    world_vn = g_vn["vox_pos"].astype(np.float64) + np.array([g_vn["rx0"], g_vn["ry0"], g_vn["z0"]])

    # A: Baseline v1
    x1, ea = slice_p1(g_vn)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g_vn["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g_vn["edge_index"].numpy(), np.expm1(g_vn["x"][:, 28].numpy()))
    hag_old = delaunay_tin_hag(g_vn["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
    x2_old = torch.cat([g_vn["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_old))[:, None]], dim=1)
    with torch.inference_mode():
        p2_a = m2_old(((x2_old - mu2_old) / sd2_old).to(dev), g_vn["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
    pred_a = adaptive_graphcut_building(p2_a, g_vn["edge_index"].numpy(), ea.numpy(), hag_old)[g_vn["vox_sp"]]

    # B: HAG-Repartitioned Stage-2 v2
    with torch.inference_mode():
        p2_b = m2(((item_vn["x_s2"] - mu2) / sd2).to(dev), item_vn["edge_index"].to(dev), item_vn["ea_4d"].to(dev)).softmax(-1).cpu().numpy()
    pred_b = adaptive_graphcut_building(p2_b, item_vn["edge_index"].numpy(), item_vn["ea_4d"].numpy(), item_vn["hag_sp"])[item_vn["sp"]]

    m_a, iou_a, p_a, r_a = score_2d(world_vn, pred_a == 7, gt_vn)
    m_b, iou_b, p_b, r_b = score_2d(world_vn, pred_b == 7, gt_vn)

    px = np.clip(((world_vn[:, 0] - RX0) / 0.1).astype(np.int32), 0, PH - 1)
    py = np.clip(((world_vn[:, 1] - RY0) / 0.1).astype(np.int32), 0, PH - 1)
    in_gt = gt_vn[py, px] > 0
    near_1m = gt_dil1m[py, px] > 0
    ba = classify_error_buckets(pred_a, in_gt, near_1m, item_vn["vox_hag"], g_vn["vox_gf8"])
    bb = classify_error_buckets(pred_b, in_gt, near_1m, item_vn["vox_hag"], g_vn["vox_gf8"])

    print("\n=== 0825-1 Blind Val North A/B (v1 Baseline vs v2 HAG-Repartitioned Stage-2) ===")
    print(f"  A Baseline v1       : 2D IoU={iou_a:.4f} P={p_a:.4f} R={r_a:.4f} | 3D TP={ba['tp']:,} FP={ba['fp_total']:,} FN={ba['fn_total']:,} (VegPlanar={ba['fn_as_veg_planar']:,}, LowFlat={ba['fn_as_gnd_low_flat']:,})")
    print(f"  B HAG-Repart v2     : 2D IoU={iou_b:.4f} P={p_b:.4f} R={r_b:.4f} | 3D TP={bb['tp']:,} FP={bb['fp_total']:,} FN={bb['fn_total']:,} (VegPlanar={bb['fn_as_veg_planar']:,}, LowFlat={bb['fn_as_gnd_low_flat']:,})")

    # Visual side-by-side comparison PNG
    S = 750
    def make_ov(m_pred):
        vis = rgb_vn.copy(); ov = vis.copy()
        ov[(m_pred > 0) & (gt_vn > 0)] = (40, 210, 80)
        ov[(m_pred > 0) & (gt_vn == 0) & (gt_dil1m > 0)] = (255, 165, 0)
        ov[(m_pred > 0) & (gt_dil1m == 0)] = (255, 35, 35)
        ov[(m_pred == 0) & (gt_vn > 0)] = (40, 120, 255)
        vis = cv2.addWeighted(vis, 0.55, ov, 0.45, 0)
        cnts_gt, _ = cv2.findContours(gt_vn, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts_gt, -1, (255, 255, 0), 2)
        return cv2.resize(vis, (S, S), interpolation=cv2.INTER_AREA)

    fig, axes = plt.subplots(1, 2, figsize=(16, 8), facecolor="#14161c")
    for ax in axes:
        ax.axis("off")
    axes[0].imshow(make_ov(m_a))
    axes[0].set_title(f"A: Baseline v1 (IoU={iou_a:.4f}, P={p_a:.4f}, R={r_a:.4f})\n3D FN={ba['fn_total']:,} (VegPlanar={ba['fn_as_veg_planar']:,})", color="white", fontsize=11)
    axes[1].imshow(make_ov(m_b))
    axes[1].set_title(f"B: HAG-Repart Stage-2 v2 (IoU={iou_b:.4f}, P={p_b:.4f}, R={r_b:.4f})\n3D FN={bb['fn_total']:,} (VegPlanar={bb['fn_as_veg_planar']:,})", color="white", fontsize=11)
    plt.tight_layout(pad=0.6)
    out_png = OUT_ROOT / "error_audit_val_north_v2.png"
    plt.savefig(out_png, dpi=150, facecolor="#14161c")
    plt.close()
    print(f"Saved A/B visual comparison -> {out_png}", flush=True)


if __name__ == "__main__":
    main()
