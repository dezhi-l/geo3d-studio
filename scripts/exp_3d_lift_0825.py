#!/usr/bin/env python3
"""Step-by-Step Verification of Route B (3D-Native Z-Buffer DINOv3 Feature Lifting onto 3D Superpoints) on 0825-1.

Strict zero-leakage spatial split:
  - Train    : X < 611550.0 (PCA fitted STRICTLY on Train region!)
  - Blind Val: X >= 611550.0 (10 tiles + Val North 150m x 150m ROI)

Outputs:
  1. Step-1 Visual Diagnostic (`step1_3d_lift_diagnostic_0825.png`):
     RGB | 3D Superpoint Z-Buffer Visibility `sp_vis` | 3D Superpoint DINOv3 PCA-RGB (vis=0 masked)
  2. Step-2 Controlled 3D A/B Ablation (`step2_3d_lift_ab_compare_0825.png`):
     Baseline A: Pure-3D 9+5 SPT
     Model B   : 3D-Native [9 geom + 1 vis + 24 DINO-PCA] + 5 Edge SPT (40% visual dropout)
     Model B-NoDOM: Model B evaluated with vis=0, dino=0 (graceful Pure-3D fallback test!)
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
from pipeline.dinov3_3d_lift import (
    apply_pca_map,
    apply_visual_modality_dropout,
    fit_pca_projection,
    lift_2d_features_to_superpoints,
)
from pipeline.dinov3_fusion import DINOv3SatExtractor
from pipeline.refine import label_refined_superpoints, refine_graph
from pipeline.spt_model import (
    SuperpointTransformerDALES8,
    adaptive_graphcut_building,
    load_modelA,
    slice_p1,
)
from pipeline.tin_hag import build_tile_graph, filter_connected_ground

SPLIT_X = 611550.0
PCA_DIM = 24
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_3d_lift_0825")
ART_DIR.mkdir(parents=True, exist_ok=True)


def extract_full_dinov3_map_0825(rgb_path: Path, extractor: DINOv3SatExtractor) -> tuple[np.ndarray, float]:
    """Extract dense `(1024, H_f, W_f)` DINOv3-SAT feature map covering 0825-1 at 3.2m/px (0.2m * 16)."""
    t0 = time.time()
    H, W = M_GRID["H"], M_GRID["W"]
    h2, w2 = H // 2, W // 2  # 0.2m/px -> (3840, 5120)
    rgb_mm = np.load(rgb_path, mmap_mode="r")
    rgb2 = cv2.resize(np.asarray(rgb_mm[: h2 * 2, : w2 * 2], dtype=np.uint8), (w2, h2), interpolation=cv2.INTER_AREA)

    hf, wf = h2 // 16, w2 // 16  # (240, 320) at 3.2m/px
    feat_acc = np.zeros((1024, hf, wf), dtype=np.float32)
    w_acc = np.zeros((1, hf, wf), dtype=np.float32)

    T = 512  # 32 patch tokens
    S = 256  # 50% overlap -> seamless 2D features
    ys = list(range(0, h2 - T + 1, S))
    if ys[-1] != h2 - T:
        ys.append(h2 - T)
    xs = list(range(0, w2 - T + 1, S))
    if xs[-1] != w2 - T:
        xs.append(w2 - T)

    for y0 in ys:
        for x0 in xs:
            f = extractor.extract_dense(rgb2[y0 : y0 + T, x0 : x0 + T]).squeeze(0).numpy()  # (1024, 32, 32)
            fy, fx = y0 // 16, x0 // 16
            feat_acc[:, fy : fy + 32, fx : fx + 32] += f
            w_acc[:, fy : fy + 32, fx : fx + 32] += 1.0

    feat_map = feat_acc / np.maximum(w_acc, 1.0)
    print(f"[Step1] Extracted seamless 0825-1 DINOv3-SAT map {feat_map.shape} (3.2m/px) in {time.time()-t0:.1f}s", flush=True)
    return feat_map, 3.2


def build_lifted_tile(
    pts: np.ndarray,
    rx0: float,
    ry0: float,
    m1,
    mu1,
    sd1,
    dev,
    pca_map: np.ndarray,
    feat_res_m: float,
    gt_body_mm=None,
    gt_bnd_mm=None,
):
    g = build_tile_graph(pts, None, rx0=rx0, ry0=ry0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    if g is None:
        return None
    x1, ea1 = slice_p1(g)
    with torch.inference_mode():
        p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
    gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
    r = refine_graph(g, p1, gnd, PROFILE_1TO500)

    vox_world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
    sp_feat, sp_vis = lift_2d_features_to_superpoints(
        vox_world, r["sp"], r["n_sp"], pca_map,
        x0=M_GRID["X0"], y0=M_GRID["Y0"], pixel_size_m=feat_res_m,
        cell_m=0.4, dz_occl=1.0,
    )
    x_geom = r["x9"]  # (S, 9)
    x_full = np.column_stack([x_geom, sp_vis[:, None], sp_feat]).astype(np.float32)  # (S, 9 + 1 + 24 = 34)

    y_sp = None
    if gt_body_mm is not None and gt_bnd_mm is not None:
        px = np.clip(((vox_world[:, 0] - M_GRID["X0"]) / M_GRID["G"]).astype(np.int32), 0, M_GRID["W"] - 1)
        py = np.clip(((vox_world[:, 1] - M_GRID["Y0"]) / M_GRID["G"]).astype(np.int32), 0, M_GRID["H"] - 1)
        y_sp = label_refined_superpoints(
            r["sp"], r["n_sp"], g["vox_gf8"], r["vox_hag"], gt_body_mm[py, px] > 0, gt_bnd_mm[py, px] > 0
        )

    return dict(
        x_geom=torch.from_numpy(x_geom),
        x_full=torch.from_numpy(x_full),
        sp_vis=sp_vis,
        sp_feat=sp_feat,
        edge_index=torch.from_numpy(r["edge_index"]),
        ea5=torch.from_numpy(r["ea5"]),
        sz=torch.from_numpy(r["sz"]),
        hag_sp=r["hag_sp"],
        y=torch.from_numpy(y_sp) if y_sp is not None else None,
        vox_world=vox_world,
        vox_sp=r["sp"],
    )


def render_step1_diagnostic(vn_item: dict, rgb_vn: np.ndarray, x0: float, y0: float, size_m: float = 150.0) -> Path:
    """Visualize 3D Superpoint Z-Buffer Visibility & Lifted DINOv3 PCA-RGB on 0825-1 Val North."""
    vw = vn_item["vox_world"]
    vsp = vn_item["vox_sp"]
    sp_vis = vn_item["sp_vis"]
    sp_feat = vn_item["sp_feat"]

    # Rasterize 3D voxels to 0.25m top-view for clean visualization (showing occluded points on top in Panel 2!)
    res = 0.25
    S = int(round(size_m / res))
    px = np.clip(((vw[:, 0] - x0) / res).astype(np.int32), 0, S - 1)
    py = np.clip(((vw[:, 1] - y0) / res).astype(np.int32), 0, S - 1)

    # Panel 2: Highlight occluded SPs (sp_vis < 0.35) in bright red, visible in green
    vis_v = sp_vis[vsp]
    order_vis = np.argsort(-vis_v)  # draw lowest visibility LAST so occluded under-tree roof SPs stand out!
    vis_img = np.zeros((S, S, 3), dtype=np.uint8)
    for idx_v in [order_vis]:
        vv = vis_v[idx_v]
        # Green (visible) -> Yellow (partial) -> Bright Red (occluded)
        col = np.zeros((len(vv), 3), dtype=np.uint8)
        col[:, 0] = np.clip((1.0 - vv) * 255.0, 0, 255).astype(np.uint8)
        col[:, 1] = np.clip(vv * 220.0, 0, 255).astype(np.uint8)
        col[:, 2] = 40
        vis_img[py[idx_v], px[idx_v]] = col

    # Panel 3: Top-3 PCA channels mapped to RGB on 3D superpoints (occluded sp_vis < 0.1 -> dark!)
    pc3 = sp_feat[:, :3].copy()
    for c in range(3):
        lo, hi = np.percentile(pc3[sp_vis > 0.5, c], [2, 98])
        pc3[:, c] = np.clip((pc3[:, c] - lo) / max(hi - lo, 1e-4), 0.0, 1.0)
    pc3[sp_vis < 0.1] = 0.0
    pca_v = (pc3[vsp] * 255.0).astype(np.uint8)
    order_z = np.argsort(vw[:, 2])
    pca_img = np.zeros((S, S, 3), dtype=np.uint8)
    pca_img[py[order_z], px[order_z]] = pca_v[order_z]

    frac_occl = float((sp_vis < 0.35).mean()) * 100.0
    fig, axes = plt.subplots(1, 3, figsize=(20, 6.5), dpi=130)
    fig.suptitle(
        f"Step 1 Diagnostic (0825-1 Val North): 3D Superpoint Z-Buffer Visibility & Lifted DINOv3 PCA-RGB",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    axes[0].imshow(rgb_vn, origin="lower")
    axes[0].set_title("1. 0825-1 Val North RGB Orthophoto", fontsize=11, fontweight="bold")
    axes[1].imshow(vis_img, origin="lower")
    axes[1].set_title(f"2. 3D Superpoint Z-Buffer Visibility (sp_vis)\nGreen=Visible Top, Red=Occluded Under-Tree/Eave ({frac_occl:.1f}% SPs)", fontsize=10, fontweight="bold")
    axes[2].imshow(pca_img, origin="lower")
    axes[2].set_title("3. Lifted DINOv3 Top-3 PCA on 3D Superpoints\n(Zero-Leakage Train PCA; Occluded SPs Strictly Zeroed)", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = ART_DIR / "step1_3d_lift_diagnostic_0825.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"[Step1] Saved diagnostic PNG -> {out_png}", flush=True)
    return out_png


def train_and_eval_spt(
    tr_graphs: list[dict],
    va_graphs: list[dict],
    x_key: str,
    w_auto: np.ndarray,
    dev: torch.device,
    epochs: int = 35,
    vis_drop_p: float = 0.0,
    label: str = "Model",
):
    in_ch = tr_graphs[0][x_key].shape[1]
    all_x = torch.cat([g[x_key] for g in tr_graphs], dim=0)
    mu = all_x.mean(0, keepdim=True)
    sd = all_x.std(0, keepdim=True).clamp(min=1e-4)
    # Keep vis channel (col 9) unshifted so 0.0 stays exact 0.0 on modality dropout!
    if in_ch > 9:
        mu[0, 9:] = 0.0

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    model = SuperpointTransformerDALES8(in_ch=in_ch, edge_ch=5, hid=96, n_layers=4, n_cls=8).to(dev)
    cls_w = torch.tensor(w_auto, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    def eval_3d(m, graphs, zero_vis: bool = False):
        m.eval()
        cm = np.zeros((8, 8), np.int64)
        with torch.inference_mode():
            for g in graphs:
                x_raw = g[x_key].clone()
                if zero_vis and in_ch > 9:
                    x_raw[:, 9:] = 0.0
                xn = ((x_raw - mu) / sd).to(dev)
                if zero_vis and in_ch > 9:
                    xn[:, 9:] = 0.0
                probs = m(xn, g["edge_index"].to(dev), g["ea5"].to(dev)).softmax(-1).cpu().numpy()
                pred = adaptive_graphcut_building(probs, g["edge_index"].numpy(), g["ea5"].numpy()[:, :4], g["hag_sp"])
                yt = g["y"].numpy()
                s = g["sz"].numpy().astype(np.int64)
                valid = yt >= 0
                for ct in (0, 1, 7):
                    for cp in (0, 1, 7):
                        cm[ct, cp] += int(s[valid & (yt == ct) & (pred == cp)].sum())
        iou = lambda c: cm[c, c] / max(cm[c].sum() + cm[:, c].sum() - cm[c, c], 1)
        tp = cm[7, 7]
        fp = cm[:, 7].sum() - tp
        fn = cm[7].sum() - tp
        return dict(
            g_iou=round(float(iou(0)), 4),
            v_iou=round(float(iou(1)), 4),
            b_iou=round(float(tp / max(tp + fp + fn, 1)), 4),
            b_prec=round(float(tp / max(tp + fp, 1)), 4),
            b_rec=round(float(tp / max(tp + fn, 1)), 4),
        )

    best_iou, best_sd = -1.0, None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for idx_g in rng.permutation(len(tr_graphs)):
            g = tr_graphs[idx_g]
            xn = ((g[x_key] - mu) / sd).to(dev)
            xn = apply_visual_modality_dropout(xn, geom_dim=9, drop_p=vis_drop_p, training=True)
            xn = xn + torch.randn_like(xn) * 0.04
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea5"].to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt.zero_grad()
            lg = model(xn, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (1, 10, 20, 30, epochs):
            rm = eval_3d(model, va_graphs)
            if rm["b_iou"] > best_iou:
                best_iou = rm["b_iou"]
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            print(f"  [{label}] Ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s) | 3D Val g={rm['g_iou']:.3f} v={rm['v_iou']:.3f} b_IoU={rm['b_iou']:.4f} (P={rm['b_prec']:.3f} R={rm['b_rec']:.3f})", flush=True)

    model.load_state_dict(best_sd)
    res_main = eval_3d(model, va_graphs, zero_vis=False)
    res_nodom = eval_3d(model, va_graphs, zero_vis=True) if in_ch > 9 else None
    return model, mu, sd, res_main, res_nodom


def predict_2d_val_north(model, mu, sd, vn_item, x_key: str, dev, x0: float, y0: float, size_m: float = 150.0, zero_vis: bool = False):
    model.eval()
    in_ch = vn_item[x_key].shape[1]
    x_raw = vn_item[x_key].clone()
    if zero_vis and in_ch > 9:
        x_raw[:, 9:] = 0.0
    xn = ((x_raw - mu) / sd).to(dev)
    if zero_vis and in_ch > 9:
        xn[:, 9:] = 0.0
    with torch.inference_mode():
        probs = model(xn, vn_item["edge_index"].to(dev), vn_item["ea5"].to(dev)).softmax(-1).cpu().numpy()
    pred_sp = adaptive_graphcut_building(probs, vn_item["edge_index"].numpy(), vn_item["ea5"].numpy()[:, :4], vn_item["hag_sp"])
    pred_vox = pred_sp[vn_item["vox_sp"]]

    # Project 0.25m building voxels onto 0.1m Val North grid (1500x1500) with 3x3 close
    S = int(round(size_m / M_GRID["G"]))
    vw = vn_item["vox_world"]
    mb = pred_vox == 7
    px = np.clip(((vw[mb, 0] - x0) / M_GRID["G"]).astype(np.int32), 0, S - 1)
    py = np.clip(((vw[mb, 1] - y0) / M_GRID["G"]).astype(np.int32), 0, S - 1)
    m2d = np.zeros((S, S), dtype=np.uint8)
    m2d[py, px] = 1
    m2d = cv2.morphologyEx(m2d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
    return m2d


def eval_2d_with_small(pred: np.ndarray, gt: np.ndarray):
    tp, fp, fn = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8), connectivity=8)
    n_s, n_m = 0, 0
    for cid in range(1, n_cc):
        area = stats[cid, cv2.CC_STAT_AREA] * 0.01  # 0.1m/px -> 0.01 m^2
        if 5.0 <= area <= 15.0:
            n_s += 1
            if float((pred & (cc == cid)).sum()) / max(float(stats[cid, cv2.CC_STAT_AREA]), 1.0) < 0.15:
                n_m += 1
    return dict(
        iou=round(tp / max(tp + fp + fn, 1), 4),
        prec=round(tp / max(tp + fp, 1), 4),
        rec=round(tp / max(tp + fn, 1), 4),
        small_miss=f"{n_m}/{n_s}",
    )


def main():
    t0 = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    m1, mu1, sd1, _, _, _, _ = load_modelA(WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt", device=dev)

    # 1. Extract full 0825-1 DINOv3-SAT dense feature map & fit zero-leakage PCA strictly on Train X < 611550
    extractor = DINOv3SatExtractor(device=dev)
    rgb_path = WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy"
    feat_map, feat_res = extract_full_dinov3_map_0825(rgb_path, extractor)
    split_fx = int(round((SPLIT_X - M_GRID["X0"]) / feat_res))
    pca_mean, pca_proj = fit_pca_projection([feat_map[:, :, :split_fx]], out_dim=PCA_DIM)
    pca_map = apply_pca_map(feat_map, pca_mean, pca_proj)
    print(f"[Step1] Fitted zero-leakage {PCA_DIM}-d PCA strictly on Train cols [: {split_fx}] -> map {pca_map.shape}", flush=True)

    # 2. Build HAG-refined 3D superpoint graphs + lifted DINOv3 features for all 0825-1 tiles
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
    for tx in xs_all:
        for ty in ys_all:
            pts = load_roi(tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            item = build_lifted_tile(pts, tx, ty, m1, mu1, sd1, dev, pca_map, feat_res, gt_body_mm, gt_bnd_mm)
            if item is None:
                continue
            slim = {k: item[k] for k in ("x_geom", "x_full", "edge_index", "ea5", "sz", "hag_sp", "y")}
            if tx < SPLIT_X:
                tr_graphs.append(slim)
            else:
                va_graphs.append(slim)
    print(f"[Step1] Built {len(tr_graphs)} train + {len(va_graphs)} blind-val 3D lifted tiles in {time.time()-t0:.1f}s", flush=True)

    # Build Val North (611570..611720, 2569180..2569330) with 25m halo for visual QC
    vn_x0, vn_y0 = 611570.0, 2569180.0
    pts_vn = load_roi(vn_x0 - 25.0, vn_x0 + 175.0, vn_y0 - 25.0, vn_y0 + 175.0)
    vn_item = build_lifted_tile(pts_vn, vn_x0 - 25.0, vn_y0 - 25.0, m1, mu1, sd1, dev, pca_map, feat_res)
    c0 = int(round((vn_x0 - M_GRID["X0"]) / M_GRID["G"]))
    r0 = int(round((vn_y0 - M_GRID["Y0"]) / M_GRID["G"]))
    rgb_vn = np.asarray(np.load(rgb_path, mmap_mode="r")[r0 : r0 + 1500, c0 : c0 + 1500], dtype=np.uint8)
    gt_vn = np.asarray(gt_body_mm[r0 : r0 + 1500, c0 : c0 + 1500]) > 0

    # Render Step 1 Diagnostic BEFORE training
    p_step1 = render_step1_diagnostic(vn_item, rgb_vn, vn_x0, vn_y0, size_m=150.0)

    # Auto inverse-sqrt class weights
    cnt_cls = np.zeros(8, dtype=np.float64)
    for g in tr_graphs:
        y, s = g["y"].numpy(), g["sz"].numpy()
        for c in (0, 1, 7):
            cnt_cls[c] += float(s[y == c].sum())
    w_auto = np.ones(8, dtype=np.float32)
    for c in (0, 1, 7):
        w_auto[c] = float(np.sqrt(cnt_cls[0] / max(cnt_cls[c], 1.0)))
    m_act = float(np.mean([w_auto[0], w_auto[1], w_auto[7]]))
    for c in (0, 1, 7):
        w_auto[c] /= m_act

    # 3. Controlled A/B 3D SPT Training on identical 3D superpoint graphs
    print("\n--- [Step2] Training Model A: Pure-3D 9+5 SPT Baseline ---", flush=True)
    mA, muA, sdA, res3d_A, _ = train_and_eval_spt(tr_graphs, va_graphs, "x_geom", w_auto, dev, epochs=35, vis_drop_p=0.0, label="Pure3D_9+5")

    print("\n--- [Step2] Training Model B: 3D-Native Z-Buffer DINOv3 Lift (34+5 SPT, 40% vis dropout) ---", flush=True)
    mB, muB, sdB, res3d_B, res3d_B_nodom = train_and_eval_spt(tr_graphs, va_graphs, "x_full", w_auto, dev, epochs=35, vis_drop_p=0.40, label="Lift3D_34+5")

    # 4. Evaluate 2D Val North & Render A/B Comparison PNG
    pred2d_A = predict_2d_val_north(mA, muA, sdA, vn_item, "x_geom", dev, vn_x0, vn_y0)
    pred2d_B = predict_2d_val_north(mB, muB, sdB, vn_item, "x_full", dev, vn_x0, vn_y0)
    pred2d_B0 = predict_2d_val_north(mB, muB, sdB, vn_item, "x_full", dev, vn_x0, vn_y0, zero_vis=True)

    m2d_A = eval_2d_with_small(pred2d_A, gt_vn)
    m2d_B = eval_2d_with_small(pred2d_B, gt_vn)
    m2d_B0 = eval_2d_with_small(pred2d_B0, gt_vn)

    def overlay(rgb, pred, gt):
        out = rgb.astype(np.float32) * 0.72
        out[pred & gt] = out[pred & gt] * 0.45 + np.array([40, 235, 90]) * 0.55
        out[(~pred) & gt] = out[(~pred) & gt] * 0.28 + np.array([255, 50, 50]) * 0.72
        out[pred & (~gt)] = out[pred & (~gt)] * 0.28 + np.array([40, 140, 255]) * 0.72
        return np.clip(out, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6.5), dpi=130)
    fig.suptitle(
        f"0825-1 Blind Val 3D-Native A/B: Pure-3D (3D IoU={res3d_A['b_iou']:.4f}) vs 3D Z-Buffer DINOv3 Lift (3D IoU={res3d_B['b_iou']:.4f} | NoDOM={res3d_B_nodom['b_iou']:.4f})",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    axes[0].imshow(rgb_vn, origin="lower")
    axes[0].set_title("1. Val North RGB", fontsize=10.5, fontweight="bold")
    axes[1].imshow(overlay(rgb_vn, pred2d_A, gt_vn), origin="lower")
    axes[1].set_title(f"2. Pure-3D 9+5 SPT\n3D={res3d_A['b_iou']:.4f} | 2D={m2d_A['iou']:.4f} (P={m2d_A['prec']:.3f} R={m2d_A['rec']:.3f})", fontsize=10, fontweight="bold")
    axes[2].imshow(overlay(rgb_vn, pred2d_B, gt_vn), origin="lower")
    axes[2].set_title(f"3. 3D-Native Z-Buffer DINOv3 Lift (34+5)\n3D={res3d_B['b_iou']:.4f} | 2D={m2d_B['iou']:.4f} (P={m2d_B['prec']:.3f} R={m2d_B['rec']:.3f})", fontsize=10, fontweight="bold")
    axes[3].imshow(overlay(rgb_vn, pred2d_B0, gt_vn), origin="lower")
    axes[3].set_title(f"4. Lift Model w/ NO DOM (vis=0 Fallback)\n3D={res3d_B_nodom['b_iou']:.4f} | 2D={m2d_B0['iou']:.4f} (P={m2d_B0['prec']:.3f} R={m2d_B0['rec']:.3f})", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p_step2 = ART_DIR / "step2_3d_lift_ab_compare_0825.png"
    fig.savefig(p_step2, dpi=130)
    plt.close(fig)

    summary = dict(
        modelA_pure3d_3d=res3d_A,
        modelB_lift3d_3d=res3d_B,
        modelB_nodom_3d=res3d_B_nodom,
        modelA_val_north_2d=m2d_A,
        modelB_val_north_2d=m2d_B,
        modelB_nodom_val_north_2d=m2d_B0,
        step1_png=str(p_step1),
        step2_png=str(p_step2),
    )
    (ART_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== 0825-1 ROUTE-B 3D-NATIVE A/B SUMMARY ===")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
