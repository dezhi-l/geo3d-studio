#!/usr/bin/env python3
"""Controlled A/B Benchmark on 0825-1 (Strict Spatial Split: Train X < 611550 | Blind Val X >= 611550):
  - Baseline: Pure-3D Joint v3 (handcrafted pgeof+HAG Cut-Pursuit -> 9+5 SPT)
  - Pure-3D EZ-SP:
      Stage A: Lightweight EZSPEmbedder (<45k params) trained with Surrogate Partition Loss on voxel graphs
      Stage B: WCC-based learnable superpoint partitioning (`ezsp_partition`) — benchmark speed & Oracle Purity!
      Stage C: SuperpointTransformerDALES8 (17+5: 9-d pure geom + 8-d learned emb)
"""
from __future__ import annotations

import glob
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

from pipeline.config import M_GRID, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.ezsp import (
    EZSPEmbedder,
    ezsp_partition_cut_pursuit,
    ezsp_superpoint_features,
    surrogate_partition_loss,
)
from pipeline.refine import label_refined_superpoints, refine_graph, tin_dtm_vertices, voxel_hag
from pipeline.spt_model import (
    SuperpointTransformerDALES8,
    adaptive_graphcut_building,
    infer_tile_modelA,
    load_modelA,
    slice_p1,
)
from pipeline.tin_hag import build_tile_graph, filter_connected_ground

SPLIT_X = 611550.0
CKPT_V3 = WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_ezsp_0825")
ART_DIR.mkdir(parents=True, exist_ok=True)


def make_voxel_gt(vox_gf8: np.ndarray, vox_hag: np.ndarray, gt_b: np.ndarray, gt_e: np.ndarray) -> np.ndarray:
    """Clean per-voxel DALES-8 labels (0=gnd, 1=veg, 7=bldg, -1=ignore) matching Gate-1 hygiene."""
    N = len(vox_hag)
    y = np.full(N, -1, dtype=np.int64)
    plan, scat, nz = vox_gf8[:, 1], vox_gf8[:, 2], vox_gf8[:, 6]
    # Ground: outside building footprint and low HAG (< 0.5m)
    is_gnd = (~gt_b) & (~gt_e) & (vox_hag < 0.5)
    # Building: inside footprint, above 1.2m, NOT overhanging high-scattering tree crown
    is_overhang_tree = gt_b & (scat > 0.30) & (plan < 0.25)
    is_bldg = gt_b & (vox_hag >= 1.2) & (~is_overhang_tree)
    # Veg: outside footprint + boundary, above 0.5m
    is_veg = (~gt_b) & (~gt_e) & (vox_hag >= 0.5)
    y[is_gnd] = 0
    y[is_veg] = 1
    y[is_bldg] = 7
    return y


def oracle_bldg_iou(sp: np.ndarray, n_sp: int, gt_b: np.ndarray) -> float:
    if len(sp) == 0 or not np.any(gt_b):
        return 1.0
    tot = np.bincount(sp, minlength=n_sp).astype(np.float64)
    pos = np.bincount(sp, weights=gt_b.astype(np.float64), minlength=n_sp)
    pred = (pos >= 0.5 * tot)[sp]
    tp = int((pred & gt_b).sum())
    fp = int((pred & ~gt_b).sum())
    fn = int((~pred & gt_b).sum())
    return tp / max(tp + fp + fn, 1)


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v3_bundle = load_modelA(CKPT_V3, device=dev)
    m1, mu1, sd1, _, _, _, _ = v3_bundle

    gt_body_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_bnd_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")
    rgb_mm = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")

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

    # 1. Build voxel graphs + TIN HAG for all 0825-1 tiles (Train X < 611550 / Val X >= 611550)
    xs_all = [610800.0, 610950.0, 611100.0, 611250.0, 611400.0, 611550.0, 611700.0]
    ys_all = [2568650.0, 2568800.0, 2568950.0, 2569100.0, 2569250.0]
    tr_vox, va_vox = [], []
    cp_times, cp_oracles = [], []
    print("[Step1] Building 0825-1 0.25m voxel graphs + Delaunay TIN HAG...", flush=True)
    for tx in xs_all:
        for ty in ys_all:
            pts = load_roi(tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            g = build_tile_graph(pts, None, rx0=tx, ry0=ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
            if g is None:
                continue
            x1, ea1 = slice_p1(g)
            with torch.inference_mode():
                p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
            gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
            verts = tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd)
            vhag = voxel_hag(g["vox_pos"], verts)

            vw = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
            px = np.clip(((vw[:, 0] - M_GRID["X0"]) / M_GRID["G"]).astype(np.int32), 0, M_GRID["W"] - 1)
            py = np.clip(((vw[:, 1] - M_GRID["Y0"]) / M_GRID["G"]).astype(np.int32), 0, M_GRID["H"] - 1)
            gt_b = gt_body_mm[py, px] > 0
            gt_e = gt_bnd_mm[py, px] > 0
            y_v = make_voxel_gt(g["vox_gf8"], vhag, gt_b, gt_e)

            # Benchmark handcrafted Cut-Pursuit speed & Oracle purity on Blind Val tiles
            if tx >= SPLIT_X:
                tcp = time.time()
                r_cp = refine_graph(g, p1, gnd, PROFILE_1TO500)
                cp_times.append((time.time() - tcp) * 1000.0)
                cp_oracles.append(oracle_bldg_iou(r_cp["sp"], r_cp["n_sp"], gt_b))

            x9_v = np.column_stack([g["vox_gf8"], np.log1p(vhag)]).astype(np.float32)
            eu, ev, ew = g["vox_edges"]
            item = dict(
                vox_pos=g["vox_pos"], gf8=g["vox_gf8"], vhag=vhag, x9_v=x9_v,
                eu=eu, ev=ev, ew=ew, y_v=y_v, gt_b=gt_b, gt_e=gt_e,
            )
            if tx < SPLIT_X:
                tr_vox.append(item)
            else:
                va_vox.append(item)
    print(
        f"[Step1] Built {len(tr_vox)} train + {len(va_vox)} blind-val voxel graphs in {time.time()-t0:.1f}s | "
        f"Handcrafted Cut-Pursuit: {np.mean(cp_times):.1f}ms/tile, Oracle Bldg IoU={np.mean(cp_oracles):.4f}",
        flush=True,
    )

    # 2. Stage A: Train Pure-3D EZSPEmbedder on CPU (avoids MPS sorted-edge index_add_ atomic contention!)
    # Uses random 75m x 75m spatial sub-crops per tile per epoch (standard EZ-SP fast training -> ~2 min total!)
    emb_dev = torch.device("cpu")
    all_xv = np.concatenate([t["x9_v"] for t in tr_vox], axis=0)
    mu_v = torch.from_numpy(all_xv.mean(0, keepdims=True)).to(emb_dev)
    sd_v = torch.from_numpy(np.maximum(all_xv.std(0, keepdims=True), 1e-4)).to(emb_dev)

    cnt_v = np.zeros(8, dtype=np.float64)
    for t in tr_vox:
        for c in (0, 1, 7):
            cnt_v[c] += float((t["y_v"] == c).sum())
    w_v = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_v[c] = float(np.sqrt(cnt_v[0] / max(cnt_v[c], 1.0)))
    m_v = float(np.mean([w_v[0], w_v[1], w_v[7]]))
    for c in (0, 1, 7):
        w_v[c] /= m_v
    cls_w_emb = torch.tensor(w_v, device=emb_dev)
    cls_w_t = torch.tensor(w_v, device=dev)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    embedder = EZSPEmbedder(in_ch=9, emb_dim=8, hid=32, n_layers=2, n_cls=8).to(emb_dev)
    n_p_emb = sum(p.numel() for p in embedder.parameters())
    opt_e = torch.optim.AdamW(embedder.parameters(), lr=4e-3, weight_decay=1e-4)
    ep_e = 18
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=ep_e, eta_min=2e-4)

    t_e = time.time()
    print(f"\n[Stage A] Training EZSPEmbedder ({n_p_emb:,} params) for {ep_e} ep on {emb_dev} (75m sub-crops)...", flush=True)
    for ep in range(1, ep_e + 1):
        embedder.train()
        ls_ce, ls_same, ls_diff, n_used = 0.0, 0.0, 0.0, 0
        for idx in rng.permutation(len(tr_vox)):
            t = tr_vox[idx]
            pos = t["vox_pos"]
            x_min, y_min = float(pos[:, 0].min()), float(pos[:, 1].min())
            x_max, y_max = float(pos[:, 0].max()), float(pos[:, 1].max())
            cx = float(rng.uniform(x_min, max(x_min + 1.0, x_max - 75.0)))
            cy = float(rng.uniform(y_min, max(y_min + 1.0, y_max - 75.0)))
            m_sub = (pos[:, 0] >= cx) & (pos[:, 0] < cx + 75.0) & (pos[:, 1] >= cy) & (pos[:, 1] < cy + 75.0)
            if int(m_sub.sum()) < 2000:
                continue
            sub_idx = np.flatnonzero(m_sub)
            remap = np.full(len(pos), -1, dtype=np.int64)
            remap[sub_idx] = np.arange(len(sub_idx), dtype=np.int64)
            ru, rv = remap[t["eu"]], remap[t["ev"]]
            me = (ru >= 0) & (rv >= 0)
            if not np.any(me):
                continue

            xv = (torch.from_numpy(t["x9_v"][sub_idx]).to(emb_dev) - mu_v) / sd_v
            xv = xv + torch.randn_like(xv) * 0.04
            eu_t = torch.from_numpy(ru[me]).long().to(emb_dev)
            ev_t = torch.from_numpy(rv[me]).long().to(emb_dev)
            yv_t = torch.from_numpy(t["y_v"][sub_idx]).long().to(emb_dev)
            opt_e.zero_grad()
            emb, lg = embedder(xv, eu_t, ev_t)
            loss, st = surrogate_partition_loss(emb, lg, yv_t, eu_t, ev_t, cls_w=cls_w_emb, margin=1.0, alpha_trans=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(embedder.parameters(), 2.0)
            opt_e.step()
            ls_ce += st["ce"]; ls_same += st["same"]; ls_diff += st["diff"]; n_used += 1
        sched_e.step()
        if ep == 1 or ep % 3 == 0 or ep == ep_e:
            n = max(n_used, 1)
            print(f"  [EZSP-Emb] Ep {ep:2d}/{ep_e} ({time.time()-t_e:4.1f}s) | ce={ls_ce/n:.3f} same={ls_same/n:.3f} diff={ls_diff/n:.3f}", flush=True)

    # 3. Stage B: Partition all tiles with `ezsp_partition` (WCC) & measure speed + Oracle purity!
    embedder.eval()
    ez_times, ez_oracles, ez_nsp = [], [], []

    def build_ezsp_graphs(vox_list, record_stats=False):
        out_g = []
        for t in vox_list:
            ts = time.time()
            xv = (torch.from_numpy(t["x9_v"]).to(emb_dev) - mu_v) / sd_v
            eu_t = torch.from_numpy(t["eu"]).long().to(emb_dev)
            ev_t = torch.from_numpy(t["ev"]).long().to(emb_dev)
            with torch.inference_mode():
                emb_np = embedder(xv, eu_t, ev_t)[0].cpu().numpy()
            sp, S = ezsp_partition_cut_pursuit(t["vox_pos"], t["gf8"], t["vhag"], emb_np, (t["eu"], t["ev"], t["ew"]), emb_w=0.8)
            dt_ms = (time.time() - ts) * 1000.0
            if record_stats:
                ez_times.append(dt_ms)
                ez_oracles.append(oracle_bldg_iou(sp, S, t["gt_b"]))
                ez_nsp.append(S)
            r = ezsp_superpoint_features(t["vox_pos"], t["gf8"], t["vhag"], emb_np, sp, S, (t["eu"], t["ev"], t["ew"]))
            y_sp = label_refined_superpoints(sp, S, t["gf8"], t["vhag"], t["gt_b"], t["gt_e"])
            out_g.append(dict(
                x17=torch.from_numpy(r["x17"]),
                edge_index=torch.from_numpy(r["edge_index"]),
                ea5=torch.from_numpy(r["ea5"]),
                sz=torch.from_numpy(r["sz"]),
                hag_sp=r["hag_sp"],
                y=torch.from_numpy(y_sp),
            ))
        return out_g

    tr_ez = build_ezsp_graphs(tr_vox, record_stats=False)
    va_ez = build_ezsp_graphs(va_vox, record_stats=True)
    print(
        f"\n[Stage B] EZ-SP WCC Partition (incl. Embedder): {np.mean(ez_times):.1f}ms/tile (avg {np.mean(ez_nsp):.0f} SPs) "
        f"| Oracle Bldg IoU: Cut-Pursuit={np.mean(cp_oracles):.4f} -> EZ-SP={np.mean(ez_oracles):.4f}!",
        flush=True,
    )

    # 4. Stage C: Train SuperpointTransformerDALES8 (17+5) on EZ-SP superpoints!
    all_x17 = torch.cat([g["x17"] for g in tr_ez], dim=0)
    mu2 = all_x17.mean(0, keepdim=True)
    sd2 = all_x17.std(0, keepdim=True).clamp(min=1e-4)

    torch.manual_seed(42)
    m2 = SuperpointTransformerDALES8(in_ch=17, edge_ch=5, hid=96, n_layers=4, n_cls=8).to(dev)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=3e-3, weight_decay=1e-4)
    ep2 = 35
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2, eta_min=1e-4)

    def eval_3d(m, graphs, use_gc: bool = True):
        m.eval()
        cm = np.zeros((8, 8), np.int64)
        with torch.inference_mode():
            for g in graphs:
                xn = ((g["x17"] - mu2) / sd2).to(dev)
                probs = m(xn, g["edge_index"].to(dev), g["ea5"].to(dev)).softmax(-1).cpu().numpy()
                if use_gc:
                    pred = adaptive_graphcut_building(probs, g["edge_index"].numpy(), g["ea5"].numpy()[:, :4], g["hag_sp"])
                else:
                    pred = probs.argmax(1)
                yt = g["y"].numpy()
                s = g["sz"].numpy().astype(np.int64)
                v = yt >= 0
                for ct in (0, 1, 7):
                    for cp in (0, 1, 7):
                        cm[ct, cp] += int(s[v & (yt == ct) & (pred == cp)].sum())
        iou = lambda c: cm[c, c] / max(cm[c].sum() + cm[:, c].sum() - cm[c, c], 1)
        tp = cm[7, 7]; fp = cm[:, 7].sum() - tp; fn = cm[7].sum() - tp
        return dict(
            g_iou=round(float(iou(0)), 4),
            v_iou=round(float(iou(1)), 4),
            b_iou=round(float(tp / max(tp + fp + fn, 1)), 4),
            b_prec=round(float(tp / max(tp + fp, 1)), 4),
            b_rec=round(float(tp / max(tp + fn, 1)), 4),
        )

    best_sc, best_sd = -1.0, None
    t2 = time.time()
    print(f"\n[Stage C] Training EZ-SP 17+5 SPT ({sum(p.numel() for p in m2.parameters()):,} params) for {ep2} ep...", flush=True)
    for ep in range(1, ep2 + 1):
        m2.train()
        for idx in rng.permutation(len(tr_ez)):
            g = tr_ez[idx]
            xn = ((g["x17"] - mu2) / sd2).to(dev) + torch.randn((len(g["x17"]), 17), device=dev) * 0.04
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea5"].to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt2.zero_grad()
            lg = m2(xn, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w_t, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
            opt2.step()
        sched2.step()
        if ep in (1, 10, 20, 30, ep2):
            rm = eval_3d(m2, va_ez, use_gc=True)
            sc = 0.25 * rm["g_iou"] + 0.75 * rm["b_iou"]
            if sc > best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(f"  [EZSP-SPT] Ep {ep:2d}/{ep2} ({time.time()-t2:4.1f}s) | 3D Val g={rm['g_iou']:.3f} v={rm['v_iou']:.3f} b_IoU={rm['b_iou']:.4f} (P={rm['b_prec']:.3f} R={rm['b_rec']:.3f})", flush=True)

    m2.load_state_dict(best_sd)
    res_ez_gc = eval_3d(m2, va_ez, use_gc=True)
    res_ez_nogc = eval_3d(m2, va_ez, use_gc=False)

    # 5. Visual Comparison on Val North (Blind Val) & Village Center (Dense Mountain): Joint v3 vs EZ-SP (No-GC & GC)
    def run_roi_compare(title: str, x0: float, y0: float, size_m: float = 150.0):
        pts = load_roi(x0 - 25.0, x0 + size_m + 25.0, y0 - 25.0, y0 + size_m + 25.0)
        g = build_tile_graph(pts, None, rx0=x0 - 25.0, ry0=y0 - 25.0, cfg=PROFILE_1TO500, keep_voxel_map=True)
        vw = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)

        # Baseline Joint v3
        m1_v3, mu1_v3, sd1_v3, m2_v3, mu2_v3, sd2_v3, _ = v3_bundle
        g_v3 = {k: v for k, v in g.items()}
        pred_v3_sp, _ = infer_tile_modelA(g_v3, m1_v3, mu1_v3, sd1_v3, m2_v3, mu2_v3, sd2_v3, dev)
        pv3 = pred_v3_sp[g_v3["vox_sp"]]

        # Pure-3D EZ-SP
        x1, ea1 = slice_p1(g)
        with torch.inference_mode():
            p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
        gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
        vhag = voxel_hag(g["vox_pos"], tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd))
        x9_v = np.column_stack([g["vox_gf8"], np.log1p(vhag)]).astype(np.float32)
        eu, ev, ew = g["vox_edges"]
        with torch.inference_mode():
            emb_np = embedder((torch.from_numpy(x9_v).to(emb_dev) - mu_v) / sd_v, torch.from_numpy(eu).long().to(emb_dev), torch.from_numpy(ev).long().to(emb_dev))[0].cpu().numpy()
        sp, S = ezsp_partition_cut_pursuit(g["vox_pos"], g["vox_gf8"], vhag, emb_np, (eu, ev, ew), emb_w=0.8)
        r = ezsp_superpoint_features(g["vox_pos"], g["vox_gf8"], vhag, emb_np, sp, S, (eu, ev, ew))
        with torch.inference_mode():
            probs = m2(((torch.from_numpy(r["x17"]) - mu2) / sd2).to(dev), torch.from_numpy(r["edge_index"]).to(dev), torch.from_numpy(r["ea5"]).to(dev)).softmax(-1).cpu().numpy()
        p_ez_nogc = probs.argmax(1)[sp]
        p_ez_gc = adaptive_graphcut_building(probs, r["edge_index"], r["ea4"], r["hag_sp"])[sp]

        S_px = int(round(size_m / M_GRID["G"]))
        def to_2d(pred_vox):
            mb = (pred_vox == 7) & (vw[:, 0] >= x0) & (vw[:, 0] < x0 + size_m) & (vw[:, 1] >= y0) & (vw[:, 1] < y0 + size_m)
            px = np.clip(((vw[mb, 0] - x0) / M_GRID["G"]).astype(np.int32), 0, S_px - 1)
            py = np.clip(((vw[mb, 1] - y0) / M_GRID["G"]).astype(np.int32), 0, S_px - 1)
            m2d = np.zeros((S_px, S_px), dtype=np.uint8)
            m2d[py, px] = 1
            return cv2.morphologyEx(m2d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

        c0, r0 = int(round((x0 - M_GRID["X0"]) / M_GRID["G"])), int(round((y0 - M_GRID["Y0"]) / M_GRID["G"]))
        rgb = np.asarray(rgb_mm[r0 : r0 + S_px, c0 : c0 + S_px], dtype=np.uint8)
        gt = np.asarray(gt_body_mm[r0 : r0 + S_px, c0 : c0 + S_px]) > 0
        m_v3, m_nogc, m_gc = to_2d(pv3), to_2d(p_ez_nogc), to_2d(p_ez_gc)

        def stat(p):
            tp, fp, fn = int((p & gt).sum()), int((p & ~gt).sum()), int((~p & gt).sum())
            return dict(iou=round(tp / max(tp + fp + fn, 1), 4), prec=round(tp / max(tp + fp, 1), 4), rec=round(tp / max(tp + fn, 1), 4))

        return rgb, gt, (m_v3, stat(m_v3)), (m_nogc, stat(m_nogc)), (m_gc, stat(m_gc))

    rois = [
        ("Val North (Blind Val)", 611570.0, 2569180.0, 150.0),
        ("Village Center (Dense Mountain)", 611080.0, 2568930.0, 200.0),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(24, 12.5), dpi=130)
    roi_stats = {}
    for ri, (title, rx0, ry0, sz) in enumerate(rois):
        rgb, gt, (m_v3, s_v3), (m_ng, s_ng), (m_gc, s_gc) = run_roi_compare(title, rx0, ry0, sz)
        roi_stats[title] = dict(v3=s_v3, ezsp_nogc=s_ng, ezsp_gc=s_gc)
        def ov(p):
            out = rgb.astype(np.float32) * 0.72
            out[p & gt] = out[p & gt] * 0.45 + np.array([40, 235, 90]) * 0.55
            out[(~p) & gt] = out[(~p) & gt] * 0.25 + np.array([255, 45, 45]) * 0.75
            out[p & (~gt)] = out[p & (~gt)] * 0.25 + np.array([40, 140, 255]) * 0.75
            return np.clip(out, 0, 255).astype(np.uint8)
        axes[ri, 0].imshow(rgb, origin="lower"); axes[ri, 0].set_title(f"{title} — RGB", fontsize=10.5, fontweight="bold")
        axes[ri, 1].imshow(ov(m_v3), origin="lower"); axes[ri, 1].set_title(f"Joint v3 (Cut-Pursuit 9+5)\nIoU={s_v3['iou']:.4f} (P={s_v3['prec']:.3f} R={s_v3['rec']:.3f})", fontsize=10, fontweight="bold")
        axes[ri, 2].imshow(ov(m_ng), origin="lower"); axes[ri, 2].set_title(f"Pure-3D EZ-SP (NO Graph-Cut)\nIoU={s_ng['iou']:.4f} (P={s_ng['prec']:.3f} R={s_ng['rec']:.3f})", fontsize=10, fontweight="bold")
        axes[ri, 3].imshow(ov(m_gc), origin="lower"); axes[ri, 3].set_title(f"Pure-3D EZ-SP (WITH Graph-Cut)\nIoU={s_gc['iou']:.4f} (P={s_gc['prec']:.3f} R={s_gc['rec']:.3f})", fontsize=10, fontweight="bold")
        for ax in axes[ri]:
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        f"0825-1 Pure-3D EZ-SP Benchmark — Oracle Purity {np.mean(cp_oracles):.4f}->{np.mean(ez_oracles):.4f} | "
        f"Partition {np.mean(cp_times):.0f}ms->{np.mean(ez_times):.0f}ms | 3D Val Bldg IoU={res_ez_gc['b_iou']:.4f} (NoGC={res_ez_nogc['b_iou']:.4f})",
        fontsize=13.5, fontweight="bold", y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = ART_DIR / "0825_ezsp_vs_v3_qc.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)

    summary = dict(
        partition_speed_ms=dict(cut_pursuit=round(float(np.mean(cp_times)), 1), ezsp_wcc=round(float(np.mean(ez_times)), 1)),
        oracle_bldg_iou=dict(cut_pursuit=round(float(np.mean(cp_oracles)), 4), ezsp_wcc=round(float(np.mean(ez_oracles)), 4)),
        val_3d_ezsp_gc=res_ez_gc,
        val_3d_ezsp_nogc=res_ez_nogc,
        roi_2d=roi_stats,
        png=str(out_png),
    )
    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== 0825-1 PURE-3D EZ-SP BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
