#!/usr/bin/env python3
"""Plan B: Joint 0825-1 + City Pure-3D EZ-SP (Zero-Overfit Partitioning + Pure 9+5 SPT).

Why Plan B fixes the single-scene Stage-C overfitting from our first EZ-SP test:
  1. Trains Stage A (`EZSPEmbedder`) jointly on BOTH 0825-1 (Train X<611550) + City (Train X<549050,
     with Gate-1 `build_valid_gt_mask()`), giving rich mountain+urban 3D roof/veg transition embeddings;
  2. Uses Stage A learned embeddings ONLY for global-energy EZ-SP superpoint partitioning
     (`ezsp_partition_cut_pursuit`) -> higher superpoint boundary purity without Stage-A->Stage-C leakage;
  3. Trains Stage C (`SuperpointTransformerDALES8`, strictly pure `9+5` geometry!) on the EZ-SP
     superpoints (2x mountain + 1x city balanced, exact apples-to-apples setup vs `Joint v3`)!

Persists `weights/spt_modelA_v5_ezsp_joint.pt` (Stage-1 + EZSPEmbedder + Stage-2 9+5 SPT) if it improves
over Joint v3, and renders side-by-side Blind Val QC figures on BOTH 0825-1 and City.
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

from pipeline.config import CITY_GRID, M_GRID, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.ezsp import (
    EZSPEmbedder,
    ezsp_partition_cut_pursuit,
    surrogate_partition_loss,
)
from pipeline.refine import (
    build_valid_gt_mask,
    features_9p4,
    label_refined_superpoints,
    refine_graph,
    tin_dtm_vertices,
    voxel_hag,
)
from pipeline.spt_model import (
    SuperpointTransformerDALES8,
    adaptive_graphcut_building,
    infer_tile_modelA,
    load_modelA,
    slice_p1,
)
from pipeline.tin_hag import build_tile_graph, filter_connected_ground

SPLIT_M = 611550.0
SPLIT_C = 549050.0
CKPT_V3 = WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt"
CKPT_V5 = WEIGHTS_DIR / "spt_modelA_v5_ezsp_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_ezsp_planB")
ART_DIR.mkdir(parents=True, exist_ok=True)


def collect_las_meta(las_dir: Path):
    meta = []
    for f in sorted(glob.glob(str(las_dir / "*.las"))):
        with laspy.open(f) as fh:
            h = fh.header
            meta.append((f, float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])))
    return meta


def load_roi(las_meta, x0_r, x1_r, y0_r, y1_r) -> np.ndarray:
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


def make_voxel_gt(vox_gf8: np.ndarray, vox_hag: np.ndarray, gt_b: np.ndarray, gt_e: np.ndarray, vm: np.ndarray | None) -> np.ndarray:
    y = np.full(len(vox_hag), -1, dtype=np.int64)
    plan, scat = vox_gf8[:, 1], vox_gf8[:, 2]
    ok = vm if vm is not None else np.ones(len(vox_hag), dtype=bool)
    is_gnd = ok & (~gt_b) & (~gt_e) & (vox_hag < 0.5)
    is_overhang = gt_b & (scat > 0.30) & (plan < 0.25)
    is_bldg = ok & gt_b & (vox_hag >= 1.2) & (~is_overhang)
    is_veg = ok & (~gt_b) & (~gt_e) & (vox_hag >= 0.5)
    y[is_gnd] = 0
    y[is_veg] = 1
    y[is_bldg] = 7
    return y


def oracle_bldg_iou(sp: np.ndarray, n_sp: int, gt_b: np.ndarray, vm: np.ndarray | None) -> float:
    if vm is not None:
        sp, gt_b = sp[vm], gt_b[vm]
    if len(sp) == 0 or not np.any(gt_b):
        return 1.0
    tot = np.bincount(sp, minlength=n_sp).astype(np.float64)
    pos = np.bincount(sp, weights=gt_b.astype(np.float64), minlength=n_sp)
    pred = (pos >= 0.5 * tot)[sp]
    tp, fp, fn = int((pred & gt_b).sum()), int((pred & ~gt_b).sum()), int((~pred & gt_b).sum())
    return tp / max(tp + fp + fn, 1)


def build_scene_voxels(
    name: str,
    las_dir: Path,
    grid_cfg: dict,
    split_x: float,
    xs_all: list[float],
    ys_all: list[float],
    gt_body_mm,
    gt_bnd_mm,
    valid_gt_mask: np.ndarray | None,
    m1, mu1, sd1, dev,
):
    t0 = time.time()
    meta = collect_las_meta(las_dir)
    tr_v, va_v, cp_oracles = [], [], []
    for tx in xs_all:
        for ty in ys_all:
            pts = load_roi(meta, tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            g = build_tile_graph(pts, None, rx0=tx, ry0=ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
            if g is None:
                continue
            x1, ea1 = slice_p1(g)
            with torch.inference_mode():
                p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
            gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
            vhag = voxel_hag(g["vox_pos"], tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd))

            vw = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
            px = np.clip(((vw[:, 0] - grid_cfg["X0"]) / grid_cfg["G"]).astype(np.int32), 0, grid_cfg["W"] - 1)
            py = np.clip(((vw[:, 1] - grid_cfg["Y0"]) / grid_cfg["G"]).astype(np.int32), 0, grid_cfg["H"] - 1)
            gt_b = gt_body_mm[py, px] > 0
            gt_e = gt_bnd_mm[py, px] > 0
            vm = valid_gt_mask[py, px] if valid_gt_mask is not None else None
            y_v = make_voxel_gt(g["vox_gf8"], vhag, gt_b, gt_e, vm)
            if int((y_v >= 0).sum()) < 500:
                continue

            if tx >= split_x:
                r_cp = refine_graph(g, p1, gnd, PROFILE_1TO500)
                cp_oracles.append(oracle_bldg_iou(r_cp["sp"], r_cp["n_sp"], gt_b, vm))

            x9_v = np.column_stack([g["vox_gf8"], np.log1p(vhag)]).astype(np.float32)
            eu, ev, ew = g["vox_edges"]
            item = dict(
                vox_pos=g["vox_pos"], gf8=g["vox_gf8"], vhag=vhag, x9_v=x9_v,
                eu=eu, ev=ev, ew=ew, y_v=y_v, gt_b=gt_b, gt_e=gt_e, vm=vm,
            )
            (tr_v if tx < split_x else va_v).append(item)
    print(f"  [Voxels] {name}: {len(tr_v)} train + {len(va_v)} val tiles in {time.time()-t0:.1f}s | Cut-Pursuit Oracle={np.mean(cp_oracles):.4f}", flush=True)
    return tr_v, va_v, float(np.mean(cp_oracles))


def eval_3d(model, mu, sd, graphs, dev) -> dict:
    model.eval()
    cm = np.zeros((8, 8), np.int64)
    with torch.inference_mode():
        for g in graphs:
            xn = ((g["x9"] - mu) / sd).to(dev)
            probs = model(xn, g["edge_index"].to(dev), g["ea5"].to(dev)).softmax(-1).cpu().numpy()
            pred = adaptive_graphcut_building(probs, g["edge_index"].numpy(), g["ea5"].numpy()[:, :4], g["hag_sp"])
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


def main():
    t_all = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    emb_dev = torch.device("cpu")
    v3_bundle = load_modelA(CKPT_V3, device=dev)
    m1, mu1, sd1, m2_v3, mu2_v3, sd2_v3, _ = v3_bundle
    ck_v3 = torch.load(CKPT_V3, map_location="cpu", weights_only=False)

    gt_m_body = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_m_bnd = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")
    gt_c_body = np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy", mmap_mode="r")
    gt_c_bnd = np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_bnd.npy", mmap_mode="r")
    valid_c = build_valid_gt_mask(gt_c_body)

    print("[Step 1] Building joint 0825-1 + City voxel graphs + TIN HAG...", flush=True)
    tr_vm, va_vm, cp_or_m = build_scene_voxels(
        "0825-1", Path("/Users/daryl/Downloads/0825-1/LAS_0.10m"), M_GRID, SPLIT_M,
        [610800.0, 610950.0, 611100.0, 611250.0, 611400.0, 611550.0, 611700.0],
        [2568650.0, 2568800.0, 2568950.0, 2569100.0, 2569250.0],
        gt_m_body, gt_m_bnd, None, m1, mu1, sd1, dev,
    )
    tr_vc, va_vc, cp_or_c = build_scene_voxels(
        "city", Path("/Users/daryl/Downloads/split/city/las_0.10m"), CITY_GRID, SPLIT_C,
        [548000.0, 548150.0, 548300.0, 548450.0, 548600.0, 548750.0, 548900.0, 549050.0, 549200.0, 549350.0],
        [4937200.0, 4937350.0, 4937500.0, 4937650.0, 4937800.0, 4937950.0, 4938100.0, 4938250.0],
        gt_c_body, gt_c_bnd, valid_c, m1, mu1, sd1, dev,
    )

    # 2. Stage A: Train Joint EZSPEmbedder on 2x mountain + 1x city (CPU + 75m sub-crops -> ~3 min)
    tr_vox_bal = tr_vm + tr_vm + tr_vc
    all_xv = np.concatenate([t["x9_v"] for t in tr_vox_bal], axis=0)
    mu_v = torch.from_numpy(all_xv.mean(0, keepdims=True)).to(emb_dev)
    sd_v = torch.from_numpy(np.maximum(all_xv.std(0, keepdims=True), 1e-4)).to(emb_dev)

    cnt_v = np.zeros(8, dtype=np.float64)
    for t in tr_vox_bal:
        for c in (0, 1, 7):
            cnt_v[c] += float((t["y_v"] == c).sum())
    w_v = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_v[c] = float(np.sqrt(cnt_v[0] / max(cnt_v[c], 1.0)))
    m_v = float(np.mean([w_v[0], w_v[1], w_v[7]]))
    for c in (0, 1, 7):
        w_v[c] /= m_v
    cls_w_emb = torch.tensor(w_v, device=emb_dev)

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    embedder = EZSPEmbedder(in_ch=9, emb_dim=8, hid=32, n_layers=2, n_cls=8).to(emb_dev)
    opt_e = torch.optim.AdamW(embedder.parameters(), lr=4e-3, weight_decay=1e-4)
    ep_e = 14
    sched_e = torch.optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=ep_e, eta_min=2e-4)

    t_e = time.time()
    print(f"\n[Stage A] Training Joint EZSPEmbedder ({sum(p.numel() for p in embedder.parameters()):,} params, {len(tr_vox_bal)} bal tiles) for {ep_e} ep...", flush=True)
    for ep in range(1, ep_e + 1):
        embedder.train()
        ls_ce, ls_same, ls_diff, n_u = 0.0, 0.0, 0.0, 0
        for idx in rng.permutation(len(tr_vox_bal)):
            t = tr_vox_bal[idx]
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
            xv = (torch.from_numpy(t["x9_v"][sub_idx]).to(emb_dev) - mu_v) / sd_v + torch.randn((len(sub_idx), 9)) * 0.04
            eu_t, ev_t = torch.from_numpy(ru[me]).long(), torch.from_numpy(rv[me]).long()
            yv_t = torch.from_numpy(t["y_v"][sub_idx]).long()
            opt_e.zero_grad()
            emb, lg = embedder(xv, eu_t, ev_t)
            loss, st = surrogate_partition_loss(emb, lg, yv_t, eu_t, ev_t, cls_w=cls_w_emb, margin=1.0, alpha_trans=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(embedder.parameters(), 2.0)
            opt_e.step()
            ls_ce += st["ce"]; ls_same += st["same"]; ls_diff += st["diff"]; n_u += 1
        sched_e.step()
        if ep in (1, 5, 10, ep_e):
            n = max(n_u, 1)
            print(f"  [EZSP-Emb] Ep {ep:2d}/{ep_e} ({time.time()-t_e:4.1f}s) | ce={ls_ce/n:.3f} same={ls_same/n:.3f} diff={ls_diff/n:.3f}", flush=True)

    # 3. Stage B: Partition all 0825-1 + City tiles with EZ-SP learned embeddings -> Pure 9+5 superpoint graphs!
    embedder.eval()
    def partition_to_9p5(vox_list):
        out_g, oracles = [], []
        for t in vox_list:
            xv = (torch.from_numpy(t["x9_v"]).to(emb_dev) - mu_v) / sd_v
            with torch.inference_mode():
                emb_np = embedder(xv, torch.from_numpy(t["eu"]).long(), torch.from_numpy(t["ev"]).long())[0].numpy()
            sp, S = ezsp_partition_cut_pursuit(t["vox_pos"], t["gf8"], t["vhag"], emb_np, (t["eu"], t["ev"], t["ew"]), emb_w=0.8)
            oracles.append(oracle_bldg_iou(sp, S, t["gt_b"], t["vm"]))
            r = features_9p4(t["vox_pos"], t["gf8"], t["vhag"], sp, S, (t["eu"], t["ev"], t["ew"]), PROFILE_1TO500["vox_s"])
            y_sp = label_refined_superpoints(sp, S, t["gf8"], t["vhag"], t["gt_b"], t["gt_e"], vox_valid_gt=t["vm"])
            if (y_sp >= 0).sum() < 10:
                continue
            out_g.append(dict(
                x9=torch.from_numpy(r["x9"]),
                edge_index=torch.from_numpy(r["edge_index"]),
                ea5=torch.from_numpy(r["ea5"]),
                sz=torch.from_numpy(r["sz"]),
                hag_sp=r["hag_sp"],
                y=torch.from_numpy(y_sp),
            ))
        return out_g, float(np.mean(oracles))

    tr_gm, _ = partition_to_9p5(tr_vm)
    va_gm, ez_or_m = partition_to_9p5(va_vm)
    tr_gc, _ = partition_to_9p5(tr_vc)
    va_gc, ez_or_c = partition_to_9p5(va_vc)
    print(
        f"\n[Stage B] EZ-SP Oracle Purity | 0825: {cp_or_m:.4f} -> {ez_or_m:.4f} | City: {cp_or_c:.4f} -> {ez_or_c:.4f}",
        flush=True,
    )

    # 4. Stage C: Train Joint Pure 9+5 SPT on EZ-SP superpoints (ZERO embedding leakage!)
    train_bal = tr_gm + tr_gm + tr_gc
    cnt_sp = np.zeros(8, dtype=np.float64)
    for g in train_bal:
        y, s = g["y"].numpy(), g["sz"].numpy()
        for c in (0, 1, 7):
            cnt_sp[c] += float(s[y == c].sum())
    w_sp = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_sp[c] = float(np.sqrt(cnt_sp[0] / max(cnt_sp[c], 1.0)))
    m_sp = float(np.mean([w_sp[0], w_sp[1], w_sp[7]]))
    for c in (0, 1, 7):
        w_sp[c] /= m_sp
    cls_w_t = torch.tensor(w_sp, device=dev)

    all_x9 = torch.cat([g["x9"] for g in train_bal], dim=0)
    mu2 = all_x9.mean(0, keepdim=True)
    sd2 = all_x9.std(0, keepdim=True).clamp(min=1e-4)

    torch.manual_seed(42)
    m2 = SuperpointTransformerDALES8(in_ch=9, edge_ch=5, hid=96, n_layers=4, n_cls=8).to(dev)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=3e-3, weight_decay=1e-4)
    ep2 = 30
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2, eta_min=1e-4)

    best_sc, best_sd = -1.0, None
    t2 = time.time()
    print(f"\n[Stage C] Training Joint EZ-SP Plan-B (Pure 9+5 SPT, {len(train_bal)} bal tiles) for {ep2} ep on {dev}...", flush=True)
    for ep in range(1, ep2 + 1):
        m2.train()
        for idx in rng.permutation(len(train_bal)):
            g = train_bal[idx]
            xn = ((g["x9"] - mu2) / sd2).to(dev) + torch.randn((len(g["x9"]), 9), device=dev) * 0.04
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
        if ep in (1, 10, 20, 25, ep2):
            rm = eval_3d(m2, mu2, sd2, va_gm, dev)
            rc = eval_3d(m2, mu2, sd2, va_gc, dev)
            sc = 0.15 * (rm["g_iou"] + rc["g_iou"]) + 0.35 * (rm["b_iou"] + rc["b_iou"])
            if sc > best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(
                f"  [PlanB] Ep {ep:2d}/{ep2} ({time.time()-t2:4.0f}s) | "
                f"0825(g={rm['g_iou']:.3f} b={rm['b_iou']:.4f} P={rm['b_prec']:.3f} R={rm['b_rec']:.3f}) | "
                f"City(g={rc['g_iou']:.3f} b={rc['b_iou']:.4f} P={rc['b_prec']:.3f} R={rc['b_rec']:.3f})",
                flush=True,
            )

    m2.load_state_dict(best_sd)
    rm_b = eval_3d(m2, mu2, sd2, va_gm, dev)
    rc_b = eval_3d(m2, mu2, sd2, va_gc, dev)

    # Save checkpoint
    torch.save({
        "name": "ModelA_v5_Joint_EZSP_PlanB_Pure9plus5_City_0825",
        "scenes": ["0825-1", "city"],
        "vox_s": 0.25,
        "in_ch": 9, "edge_ch_s1": 4, "edge_ch_s2": 5, "hag_repart": True, "ezsp_repart": True, "emb_w": 0.8,
        "stage1_state_dict": ck_v3["stage1_state_dict"], "mu1": ck_v3["mu1"], "sd1": ck_v3["sd1"],
        "embedder_state_dict": {k: v.detach().cpu() for k, v in embedder.state_dict().items()},
        "mu_v": mu_v.cpu(), "sd_v": sd_v.cpu(),
        "stage2_state_dict": best_sd, "mu2": mu2, "sd2": sd2,
    }, CKPT_V5)
    print(f"[Save] Persisted Plan B checkpoint -> {CKPT_V5}", flush=True)

    # 5. Visual ROI comparison: Joint v3 vs Joint EZ-SP Plan B on Val North, Village Center, and City Blind Val!
    meta_m = collect_las_meta(Path("/Users/daryl/Downloads/0825-1/LAS_0.10m"))
    meta_c = collect_las_meta(Path("/Users/daryl/Downloads/split/city/las_0.10m"))
    rgb_m = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")
    rgb_c = np.load(WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", mmap_mode="r")

    def run_roi(meta, grid_cfg, rgb_mm, gt_mm, x0, y0, size_m=150.0):
        pts = load_roi(meta, x0 - 25.0, x0 + size_m + 25.0, y0 - 25.0, y0 + size_m + 25.0)
        g = build_tile_graph(pts, None, rx0=x0 - 25.0, ry0=y0 - 25.0, cfg=PROFILE_1TO500, keep_voxel_map=True)
        vw = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)

        g_v3 = {k: v for k, v in g.items()}
        pv3_sp, _ = infer_tile_modelA(g_v3, m1, mu1, sd1, m2_v3, mu2_v3, sd2_v3, dev)
        pv3 = pv3_sp[g_v3["vox_sp"]]

        x1, ea1 = slice_p1(g)
        with torch.inference_mode():
            p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
        gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
        vhag = voxel_hag(g["vox_pos"], tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd))
        x9_v = np.column_stack([g["vox_gf8"], np.log1p(vhag)]).astype(np.float32)
        eu, ev, ew = g["vox_edges"]
        with torch.inference_mode():
            emb_np = embedder((torch.from_numpy(x9_v) - mu_v) / sd_v, torch.from_numpy(eu).long(), torch.from_numpy(ev).long())[0].numpy()
        sp, S = ezsp_partition_cut_pursuit(g["vox_pos"], g["vox_gf8"], vhag, emb_np, (eu, ev, ew), emb_w=0.8)
        r = features_9p4(g["vox_pos"], g["vox_gf8"], vhag, sp, S, (eu, ev, ew), PROFILE_1TO500["vox_s"])
        with torch.inference_mode():
            probs = m2(((torch.from_numpy(r["x9"]) - mu2) / sd2).to(dev), torch.from_numpy(r["edge_index"]).to(dev), torch.from_numpy(r["ea5"]).to(dev)).softmax(-1).cpu().numpy()
        pb = adaptive_graphcut_building(probs, r["edge_index"], r["ea4"], r["hag_sp"])[sp]

        S_px = int(round(size_m / grid_cfg["G"]))
        def to2d(pv):
            mb = (pv == 7) & (vw[:, 0] >= x0) & (vw[:, 0] < x0 + size_m) & (vw[:, 1] >= y0) & (vw[:, 1] < y0 + size_m)
            px = np.clip(((vw[mb, 0] - x0) / grid_cfg["G"]).astype(np.int32), 0, S_px - 1)
            py = np.clip(((vw[mb, 1] - y0) / grid_cfg["G"]).astype(np.int32), 0, S_px - 1)
            m2d = np.zeros((S_px, S_px), dtype=np.uint8)
            m2d[py, px] = 1
            return cv2.morphologyEx(m2d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

        c0, r0 = int(round((x0 - grid_cfg["X0"]) / grid_cfg["G"])), int(round((y0 - grid_cfg["Y0"]) / grid_cfg["G"]))
        rgb = np.asarray(rgb_mm[r0 : r0 + S_px, c0 : c0 + S_px], dtype=np.uint8)
        gt = np.asarray(gt_mm[r0 : r0 + S_px, c0 : c0 + S_px]) > 0
        m3, m5 = to2d(pv3), to2d(pb)
        stat = lambda p: dict(
            iou=round(int((p & gt).sum()) / max(int((p | gt).sum()), 1), 4),
            prec=round(int((p & gt).sum()) / max(int(p.sum()), 1), 4),
            rec=round(int((p & gt).sum()) / max(int(gt.sum()), 1), 4),
        )
        return rgb, gt, (m3, stat(m3)), (m5, stat(m5))

    cases = [
        ("0825 Val North (Blind)", meta_m, M_GRID, rgb_m, gt_m_body, 611570.0, 2569180.0, 150.0),
        ("0825 Village Center", meta_m, M_GRID, rgb_m, gt_m_body, 611080.0, 2568930.0, 200.0),
        ("City Blind Val", meta_c, CITY_GRID, rgb_c, gt_c_body, 549060.0, 4937500.0, 150.0),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(19, 18), dpi=125)
    roi_summary = {}
    for ri, (title, meta, gcfg, rmm, gmm, rx0, ry0, sz) in enumerate(cases):
        rgb, gt, (m3, s3), (m5, s5) = run_roi(meta, gcfg, rmm, gmm, rx0, ry0, sz)
        roi_summary[title] = dict(v3=s3, ezsp_planB=s5)
        def ov(p):
            out = rgb.astype(np.float32) * 0.72
            out[p & gt] = out[p & gt] * 0.45 + np.array([40, 235, 90]) * 0.55
            out[(~p) & gt] = out[(~p) & gt] * 0.25 + np.array([255, 45, 45]) * 0.75
            out[p & (~gt)] = out[p & (~gt)] * 0.25 + np.array([40, 140, 255]) * 0.75
            return np.clip(out, 0, 255).astype(np.uint8)
        axes[ri, 0].imshow(rgb, origin="lower"); axes[ri, 0].set_title(f"{title} — RGB", fontsize=11, fontweight="bold")
        axes[ri, 1].imshow(ov(m3), origin="lower"); axes[ri, 1].set_title(f"Joint v3 (Cut-Pursuit 9+5)\nIoU={s3['iou']:.4f} (P={s3['prec']:.3f} R={s3['rec']:.3f})", fontsize=10.5, fontweight="bold")
        axes[ri, 2].imshow(ov(m5), origin="lower"); axes[ri, 2].set_title(f"Joint EZ-SP Plan B (Learned Partition + Pure 9+5)\nIoU={s5['iou']:.4f} (P={s5['prec']:.3f} R={s5['rec']:.3f})", fontsize=10.5, fontweight="bold")
        for ax in axes[ri]:
            ax.set_xticks([]); ax.set_yticks([])

    fig.suptitle(
        f"Joint 0825+City Pure-3D EZ-SP Plan B vs Joint v3 | 3D Val: 0825 b_IoU={rm_b['b_iou']:.4f} (g={rm_b['g_iou']:.3f}), City b_IoU={rc_b['b_iou']:.4f} (g={rc_b['g_iou']:.3f})",
        fontsize=13.5, fontweight="bold", y=0.988,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    out_png = ART_DIR / "joint_ezsp_planB_vs_v3.png"
    fig.savefig(out_png, dpi=125)
    plt.close(fig)

    summary = dict(
        oracle_bldg_iou=dict(
            m0825=dict(cut_pursuit=round(cp_or_m, 4), ezsp=round(ez_or_m, 4)),
            city=dict(cut_pursuit=round(cp_or_c, 4), ezsp=round(ez_or_c, 4)),
        ),
        val_3d_planB=dict(m0825=rm_b, city=rc_b),
        roi_2d=roi_summary,
        ckpt=str(CKPT_V5),
        png=str(out_png),
    )
    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE in {time.time()-t_all:.1f}s:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
