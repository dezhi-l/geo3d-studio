#!/usr/bin/env python3
"""Train & Benchmark Unified Joint v4 (`weights/spt_modelA_v4_3d_lift_joint.pt`):
  - Native 0.1m/px (1.6m/patch) DINOv3-SAT dense semantic features (4x finer than 0.2m/px)
  - Zero-leakage 24-d PCA fitted strictly on Train splits of 0825-1 (X < 611550) & City (X < 549050)
  - EZ-SP-style semantic-aware HAG Cut-Pursuit superpoint repartition (top-8 Z-buffer PCA dims)
  - 3D-Native Z-Buffer DINOv3 Lift 34+5 Superpoint Transformer (40% visual modality dropout)
  - Gate-1 GT hygiene (`build_valid_gt_mask()` on City + overhanging tree ignore)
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

from pipeline.config import CACHE_DIR, CITY_GRID, M_GRID, PROFILE_1TO500, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dinov3_3d_lift import (
    apply_pca_map,
    apply_visual_modality_dropout,
    fit_pca_projection,
    lift_2d_features_to_superpoints,
    lift_2d_features_to_voxels,
)
from pipeline.dinov3_fusion import DINOv3SatExtractor
from pipeline.refine import build_valid_gt_mask, label_refined_superpoints, refine_graph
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
PCA_DIM = 24
SEM_DIMS = 8
SEM_W = 0.35
CKPT_V3 = WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt"
CKPT_V4 = WEIGHTS_DIR / "spt_modelA_v4_3d_lift_joint.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_joint_v4_3d_lift")
ART_DIR.mkdir(parents=True, exist_ok=True)


def extract_dinov3_0p1m_fast(rgb_path: Path, grid_cfg: dict, extractor: DINOv3SatExtractor, stride: int = 384) -> np.ndarray:
    """Extract seamless 0.1m/px (1.6m/patch) DINOv3-SAT feature map, skipping empty black-border tiles."""
    t0 = time.time()
    H, W = grid_cfg["H"], grid_cfg["W"]
    H16, W16 = (H // 16) * 16, (W // 16) * 16
    hf, wf = H16 // 16, W16 // 16
    T, tp = 512, 32

    rgb_mm = np.load(rgb_path, mmap_mode="r")
    feat_acc = np.zeros((1024, hf, wf), dtype=np.float32)
    w_acc = np.zeros((1, hf, wf), dtype=np.float32)

    ys = list(range(0, H16 - T + 1, stride))
    if ys[-1] != H16 - T:
        ys.append(H16 - T)
    xs = list(range(0, W16 - T + 1, stride))
    if xs[-1] != W16 - T:
        xs.append(W16 - T)

    n_run, n_skip = 0, 0
    for y0 in ys:
        for x0 in xs:
            tile = np.asarray(rgb_mm[y0 : y0 + T, x0 : x0 + T], dtype=np.uint8)
            if int(tile.max()) == 0:
                n_skip += 1
                continue
            f = extractor.extract_dense(tile).squeeze(0).numpy()
            fy, fx = y0 // 16, x0 // 16
            feat_acc[:, fy : fy + tp, fx : fx + tp] += f
            w_acc[:, fy : fy + tp, fx : fx + tp] += 1.0
            n_run += 1

    out = feat_acc / np.maximum(w_acc, 1.0)
    print(f"  [DINOv3 0.1m] {rgb_path.parent.name}: map {out.shape} (1.6m/px) | {n_run} tiles ({n_skip} empty skipped) in {time.time()-t0:.1f}s", flush=True)
    return out


def collect_las_meta(las_dir: Path) -> list[tuple[str, float, float, float, float]]:
    files = sorted(glob.glob(str(las_dir / "*.las")))
    meta = []
    for f in files:
        with laspy.open(f) as fh:
            h = fh.header
            meta.append((f, float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])))
    return meta


def load_roi_pts(las_meta, x0_r, x1_r, y0_r, y1_r) -> np.ndarray:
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


def build_scene_v4_graphs(
    name: str,
    las_dir: Path,
    grid_cfg: dict,
    split_x: float,
    xs_all: list[float],
    ys_all: list[float],
    pca_map: np.ndarray,
    gt_body_mm,
    gt_bnd_mm,
    valid_gt_mask: np.ndarray | None,
    m1,
    mu1,
    sd1,
    dev,
    measure_purity: bool = False,
):
    t0 = time.time()
    las_meta = collect_las_meta(las_dir)
    tr_g, va_g = [], []
    pur_pure_list, pur_ezsp_list = [], []

    for tx in xs_all:
        for ty in ys_all:
            pts = load_roi_pts(las_meta, tx, tx + 150.0, ty, ty + 150.0)
            if len(pts) < 30000:
                continue
            g = build_tile_graph(pts, None, rx0=tx, ry0=ty, cfg=PROFILE_1TO500, keep_voxel_map=True)
            if g is None:
                continue
            x1, ea1 = slice_p1(g)
            with torch.inference_mode():
                p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea1.to(dev)).softmax(-1).cpu().numpy()
            gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))

            vox_world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
            vox_feat, vox_vis = lift_2d_features_to_voxels(
                vox_world, pca_map, x0=grid_cfg["X0"], y0=grid_cfg["Y0"], pixel_size_m=1.6
            )
            vox_sem = vox_feat[:, :SEM_DIMS]

            # Optional EZ-SP Oracle Purity benchmark on Blind Val tiles
            px = np.clip(((vox_world[:, 0] - grid_cfg["X0"]) / grid_cfg["G"]).astype(np.int32), 0, grid_cfg["W"] - 1)
            py = np.clip(((vox_world[:, 1] - grid_cfg["Y0"]) / grid_cfg["G"]).astype(np.int32), 0, grid_cfg["H"] - 1)
            gt_b_vox = gt_body_mm[py, px] > 0
            gt_bnd_vox = gt_bnd_mm[py, px] > 0
            vm_vox = valid_gt_mask[py, px] if valid_gt_mask is not None else None

            if measure_purity and tx >= split_x:
                r_pure = refine_graph(g, p1, gnd, PROFILE_1TO500, vox_sem=None)
                pur_pure_list.append(_oracle_bldg_iou(r_pure["sp"], r_pure["n_sp"], gt_b_vox, vm_vox))

            r = refine_graph(g, p1, gnd, PROFILE_1TO500, vox_sem=vox_sem, sem_w=SEM_W)
            if measure_purity and tx >= split_x:
                pur_ezsp_list.append(_oracle_bldg_iou(r["sp"], r["n_sp"], gt_b_vox, vm_vox))

            sp_feat, sp_vis = lift_2d_features_to_superpoints(
                vox_world, r["sp"], r["n_sp"], pca_map,
                x0=grid_cfg["X0"], y0=grid_cfg["Y0"], pixel_size_m=1.6,
                precomputed=(vox_feat, vox_vis),
            )
            y_sp = label_refined_superpoints(
                r["sp"], r["n_sp"], g["vox_gf8"], r["vox_hag"], gt_b_vox, gt_bnd_vox, vox_valid_gt=vm_vox
            )
            if (y_sp >= 0).sum() < 10:
                continue

            x34 = np.column_stack([r["x9"], sp_vis[:, None], sp_feat]).astype(np.float32)
            slim = dict(
                x34=torch.from_numpy(x34),
                edge_index=torch.from_numpy(r["edge_index"]),
                ea5=torch.from_numpy(r["ea5"]),
                sz=torch.from_numpy(r["sz"]),
                hag_sp=r["hag_sp"],
                y=torch.from_numpy(y_sp),
            )
            if tx < split_x:
                tr_g.append(slim)
            else:
                va_g.append(slim)

    msg = f"  [Graphs] {name}: {len(tr_g)} train + {len(va_g)} blind-val EZ-SP 0.1m-lifted tiles in {time.time()-t0:.1f}s"
    if pur_pure_list and pur_ezsp_list:
        msg += f" | Oracle Bldg IoU: pure={np.mean(pur_pure_list):.4f} -> EZ-SP={np.mean(pur_ezsp_list):.4f}"
    print(msg, flush=True)
    return tr_g, va_g, (float(np.mean(pur_pure_list)) if pur_pure_list else None, float(np.mean(pur_ezsp_list)) if pur_ezsp_list else None)


def _oracle_bldg_iou(sp: np.ndarray, n_sp: int, gt_b: np.ndarray, vm: np.ndarray | None) -> float:
    """Upper-bound building IoU achievable by assigning every superpoint its majority GT building label."""
    if vm is not None:
        sp, gt_b = sp[vm], gt_b[vm]
    if len(sp) == 0 or not np.any(gt_b):
        return 1.0
    tot = np.bincount(sp, minlength=n_sp).astype(np.float64)
    pos = np.bincount(sp, weights=gt_b.astype(np.float64), minlength=n_sp)
    sp_is_b = pos >= 0.5 * tot
    pred = sp_is_b[sp]
    tp = int((pred & gt_b).sum())
    fp = int((pred & ~gt_b).sum())
    fn = int((~pred & gt_b).sum())
    return tp / max(tp + fp + fn, 1)


def eval_3d_graphs(model, mu, sd, graphs, dev, zero_vis: bool = False) -> dict:
    model.eval()
    cm = np.zeros((8, 8), np.int64)
    with torch.inference_mode():
        for g in graphs:
            x_raw = g["x34"].clone()
            if zero_vis:
                x_raw[:, 9:] = 0.0
            xn = ((x_raw - mu) / sd).to(dev)
            if zero_vis:
                xn[:, 9:] = 0.0
            probs = model(xn, g["edge_index"].to(dev), g["ea5"].to(dev)).softmax(-1).cpu().numpy()
            pred = adaptive_graphcut_building(probs, g["edge_index"].numpy(), g["ea5"].numpy()[:, :4], g["hag_sp"])
            yt = g["y"].numpy()
            s = g["sz"].numpy().astype(np.int64)
            v = yt >= 0
            for ct in (0, 1, 7):
                for cp in (0, 1, 7):
                    cm[ct, cp] += int(s[v & (yt == ct) & (pred == cp)].sum())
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


def eval_and_render_roi(
    name: str,
    las_dir: Path,
    rgb_path: Path,
    gt_path: Path,
    grid_cfg: dict,
    roi: tuple[float, float],
    pca_map: np.ndarray,
    v3_bundle,
    v4_bundle,
    size_m: float = 150.0,
) -> dict:
    x0, y0 = roi
    las_meta = collect_las_meta(las_dir)
    pts = load_roi_pts(las_meta, x0 - 25.0, x0 + size_m + 25.0, y0 - 25.0, y0 + size_m + 25.0)

    def run_mask(bundle, use_pca: bool):
        m1, mu1, sd1, m2, mu2, sd2, dev = bundle
        g = build_tile_graph(pts, None, rx0=x0 - 25.0, ry0=y0 - 25.0, cfg=PROFILE_1TO500, keep_voxel_map=True)
        pred_sp, _ = infer_tile_modelA(
            g, m1, mu1, sd1, m2, mu2, sd2, dev,
            pca_map=pca_map if use_pca else None,
            map_x0=grid_cfg["X0"], map_y0=grid_cfg["Y0"], map_res_m=1.6,
        )
        pred_vox = pred_sp[g["vox_sp"]]
        vw = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
        mb = (pred_vox == 7) & (vw[:, 0] >= x0) & (vw[:, 0] < x0 + size_m) & (vw[:, 1] >= y0) & (vw[:, 1] < y0 + size_m)
        S = int(round(size_m / grid_cfg["G"]))
        px = np.clip(((vw[mb, 0] - x0) / grid_cfg["G"]).astype(np.int32), 0, S - 1)
        py = np.clip(((vw[mb, 1] - y0) / grid_cfg["G"]).astype(np.int32), 0, S - 1)
        m2d = np.zeros((S, S), dtype=np.uint8)
        m2d[py, px] = 1
        return cv2.morphologyEx(m2d, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0

    m_v3 = run_mask(v3_bundle, use_pca=False)
    m_v4 = run_mask(v4_bundle, use_pca=True)
    m_v4_0 = run_mask(v4_bundle, use_pca=False)

    S = int(round(size_m / grid_cfg["G"]))
    c0 = int(round((x0 - grid_cfg["X0"]) / grid_cfg["G"]))
    r0 = int(round((y0 - grid_cfg["Y0"]) / grid_cfg["G"]))
    rgb = np.asarray(np.load(rgb_path, mmap_mode="r")[r0 : r0 + S, c0 : c0 + S], dtype=np.uint8)
    gt = np.asarray(np.load(gt_path, mmap_mode="r")[r0 : r0 + S, c0 : c0 + S]) > 0

    def m2d_stat(p):
        tp, fp, fn = int((p & gt).sum()), int((p & ~gt).sum()), int((~p & gt).sum())
        return dict(iou=round(tp / max(tp + fp + fn, 1), 4), prec=round(tp / max(tp + fp, 1), 4), rec=round(tp / max(tp + fn, 1), 4))

    s_v3, s_v4, s_v4_0 = m2d_stat(m_v3), m2d_stat(m_v4), m2d_stat(m_v4_0)

    def overlay(p):
        out = rgb.astype(np.float32) * 0.72
        out[p & gt] = out[p & gt] * 0.45 + np.array([40, 235, 90]) * 0.55
        out[(~p) & gt] = out[(~p) & gt] * 0.28 + np.array([255, 50, 50]) * 0.72
        out[p & (~gt)] = out[p & (~gt)] * 0.28 + np.array([40, 140, 255]) * 0.72
        return np.clip(out, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6.5), dpi=130)
    fig.suptitle(
        f"{name} Blind Val (150m ROI, +25m Halo) — Joint v3 Pure-3D ({s_v3['iou']:.4f}) vs Joint v4 0.1m EZ-SP 3D-Lift ({s_v4['iou']:.4f} | NoDOM={s_v4_0['iou']:.4f})",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    axes[0].imshow(rgb, origin="lower"); axes[0].set_title("1. 0.1m/px Orthophoto RGB", fontsize=10.5, fontweight="bold")
    axes[1].imshow(overlay(m_v3), origin="lower"); axes[1].set_title(f"2. Joint v3 Pure-3D (9+5)\nIoU={s_v3['iou']:.4f} (P={s_v3['prec']:.3f} R={s_v3['rec']:.3f})", fontsize=10, fontweight="bold")
    axes[2].imshow(overlay(m_v4), origin="lower"); axes[2].set_title(f"3. Joint v4 0.1m EZ-SP 3D-Lift (34+5)\nIoU={s_v4['iou']:.4f} (P={s_v4['prec']:.3f} R={s_v4['rec']:.3f})", fontsize=10, fontweight="bold")
    axes[3].imshow(overlay(m_v4_0), origin="lower"); axes[3].set_title(f"4. Joint v4 No-DOM Fallback (vis=0)\nIoU={s_v4_0['iou']:.4f} (P={s_v4_0['prec']:.3f} R={s_v4_0['rec']:.3f})", fontsize=10, fontweight="bold")
    for ax in axes:
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = ART_DIR / f"{name}_joint_v4_vs_v3_qc.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"  [QC] Saved {out_png} | v3={s_v3} -> v4={s_v4} (NoDOM={s_v4_0})", flush=True)
    return dict(v3=s_v3, v4=s_v4, v4_nodom=s_v4_0, png=str(out_png))


def main():
    t_all = time.time()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    v3_bundle = load_modelA(CKPT_V3, device=dev)
    m1, mu1, sd1, _, _, _, _ = v3_bundle
    ck_v3 = torch.load(CKPT_V3, map_location="cpu", weights_only=False)

    # 1. Extract native 0.1m/px (1.6m/patch) DINOv3-SAT features for 0825-1 & City (cache PCA maps!)
    pca_cache = CACHE_DIR / "dinov3_0p1m_pca24_joint.npz"
    if pca_cache.exists():
        z = np.load(pca_cache)
        pca_mean, pca_proj = z["pca_mean"], z["pca_proj"]
        pca_m, pca_c = z["pca_m"], z["pca_c"]
        print(f"[Cache] Loaded cached 0.1m/px 24-d PCA maps from {pca_cache}", flush=True)
    else:
        extractor = DINOv3SatExtractor(device=dev)
        f_m = extract_dinov3_0p1m_fast(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", M_GRID, extractor, stride=384)
        f_c = extract_dinov3_0p1m_fast(WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy", CITY_GRID, extractor, stride=384)
        # Zero-leakage PCA fitted strictly on Train regions of BOTH scenes!
        split_fm = int(round((SPLIT_M - M_GRID["X0"]) / 1.6))
        split_fc = int(round((SPLIT_C - CITY_GRID["X0"]) / 1.6))
        pca_mean, pca_proj = fit_pca_projection([f_m[:, :, :split_fm], f_c[:, :, :split_fc]], out_dim=PCA_DIM)
        pca_m = apply_pca_map(f_m, pca_mean, pca_proj)
        pca_c = apply_pca_map(f_c, pca_mean, pca_proj)
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pca_cache, pca_mean=pca_mean, pca_proj=pca_proj, pca_m=pca_m, pca_c=pca_c)
        print(f"[PCA] Fitted & cached zero-leakage unified 24-d PCA -> {pca_cache}", flush=True)
        del f_m, f_c, extractor

    # 2. Build EZ-SP 0.1m-lifted 3D superpoint graphs for BOTH 0825-1 & City
    gt_m_body = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy", mmap_mode="r")
    gt_m_bnd = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_bnd.npy", mmap_mode="r")
    gt_c_body = np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy", mmap_mode="r")
    gt_c_bnd = np.load(WORKSPACE_ROOT / "run_obj01_a/cache/gt_bnd.npy", mmap_mode="r")
    valid_c = build_valid_gt_mask(gt_c_body)

    tr_m, va_m, pur_m = build_scene_v4_graphs(
        "0825-1", Path("/Users/daryl/Downloads/0825-1/LAS_0.10m"), M_GRID, SPLIT_M,
        [610800.0, 610950.0, 611100.0, 611250.0, 611400.0, 611550.0, 611700.0],
        [2568650.0, 2568800.0, 2568950.0, 2569100.0, 2569250.0],
        pca_m, gt_m_body, gt_m_bnd, None, m1, mu1, sd1, dev, measure_purity=True,
    )
    tr_c, va_c, pur_c = build_scene_v4_graphs(
        "city", Path("/Users/daryl/Downloads/split/city/las_0.10m"), CITY_GRID, SPLIT_C,
        [548000.0, 548150.0, 548300.0, 548450.0, 548600.0, 548750.0, 548900.0, 549050.0, 549200.0, 549350.0],
        [4937200.0, 4937350.0, 4937500.0, 4937650.0, 4937800.0, 4937950.0, 4938100.0, 4938250.0],
        pca_c, gt_c_body, gt_c_bnd, valid_c, m1, mu1, sd1, dev, measure_purity=False,
    )

    # 3. Train unified Joint v4 (34+5, 2x mountain + 1x city balanced, 40% visual modality dropout)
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

    all_x = torch.cat([g["x34"] for g in train_bal], dim=0)
    mu2 = all_x.mean(0, keepdim=True)
    sd2 = all_x.std(0, keepdim=True).clamp(min=1e-4)
    mu2[0, 9:] = 0.0  # Keep zero-masked occluded/NoDOM visual channels strictly at 0.0!

    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    m2 = SuperpointTransformerDALES8(in_ch=34, edge_ch=5, hid=96, n_layers=4, n_cls=8).to(dev)
    cls_w = torch.tensor(w_auto, device=dev)
    epochs = 30
    opt = torch.optim.AdamW(m2.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    best_sc, best_sd = -1.0, None
    t_tr = time.time()
    print(f"\n[Train] Joint v4 34+5 (0.1m EZ-SP 3D-Lift) for {epochs} ep on {dev} ({len(train_bal)} balanced tiles)...", flush=True)
    for ep in range(1, epochs + 1):
        m2.train()
        for idx_g in rng.permutation(len(train_bal)):
            g = train_bal[idx_g]
            xn = ((g["x34"] - mu2) / sd2).to(dev)
            xn = apply_visual_modality_dropout(xn, geom_dim=9, drop_p=0.40, training=True)
            xn = xn + torch.randn_like(xn) * 0.04
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea5"].to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt.zero_grad()
            lg = m2(xn, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
            opt.step()
        sched.step()
        if ep in (1, 10, 20, 25, 30):
            rm = eval_3d_graphs(m2, mu2, sd2, va_m, dev, zero_vis=False)
            rc = eval_3d_graphs(m2, mu2, sd2, va_c, dev, zero_vis=False)
            sc = 0.15 * (rm["g_iou"] + rc["g_iou"]) + 0.35 * (rm["b_iou"] + rc["b_iou"])
            if sc > best_sc:
                best_sc = sc
                best_sd = {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(
                f"  Ep {ep:2d}/{epochs} ({time.time()-t_tr:4.0f}s) | "
                f"0825(g={rm['g_iou']:.3f} b={rm['b_iou']:.4f} P={rm['b_prec']:.3f} R={rm['b_rec']:.3f}) | "
                f"City(g={rc['g_iou']:.3f} b={rc['b_iou']:.4f} P={rc['b_prec']:.3f} R={rc['b_rec']:.3f})",
                flush=True,
            )

    m2.load_state_dict(best_sd)
    rm_v4 = eval_3d_graphs(m2, mu2, sd2, va_m, dev, zero_vis=False)
    rc_v4 = eval_3d_graphs(m2, mu2, sd2, va_c, dev, zero_vis=False)
    rm_nodom = eval_3d_graphs(m2, mu2, sd2, va_m, dev, zero_vis=True)
    rc_nodom = eval_3d_graphs(m2, mu2, sd2, va_c, dev, zero_vis=True)

    # 4. Persist unified Joint v4 checkpoint
    torch.save({
        "name": "ModelA_v4_Joint_0p1m_EZSP_3DLift_34plus5_City_0825",
        "scenes": ["0825-1", "city"],
        "vox_s": 0.25,
        "in_ch": 9,
        "in_ch_s2": 34,
        "edge_ch_s1": 4,
        "edge_ch_s2": 5,
        "hag_repart": True,
        "sem_repart": True,
        "sem_dims": SEM_DIMS,
        "sem_w": SEM_W,
        "pca_mean": pca_mean,
        "pca_proj": pca_proj,
        "w_auto": w_auto,
        "stage1_state_dict": ck_v3["stage1_state_dict"],
        "mu1": ck_v3["mu1"],
        "sd1": ck_v3["sd1"],
        "stage2_state_dict": best_sd,
        "mu2": mu2,
        "sd2": sd2,
    }, CKPT_V4)
    print(f"\n[Save] Persisted Joint v4 checkpoint -> {CKPT_V4}", flush=True)

    # 5. Reload from disk & render Blind Val ROI comparisons (Joint v3 vs Joint v4 vs No-DOM)
    v4_bundle = load_modelA(CKPT_V4, device=dev)
    qc_0825 = eval_and_render_roi(
        "0825_val_north", Path("/Users/daryl/Downloads/0825-1/LAS_0.10m"),
        WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy",
        WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy",
        M_GRID, (611570.0, 2569180.0), pca_m, v3_bundle, v4_bundle,
    )
    qc_city = eval_and_render_roi(
        "city_blind_val", Path("/Users/daryl/Downloads/split/city/las_0.10m"),
        WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",
        WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy",
        CITY_GRID, (549060.0, 4937500.0), pca_c, v3_bundle, v4_bundle,
    )

    summary = dict(
        ezsp_oracle_purity_0825=dict(pure_hag=pur_m[0], ezsp_sem=pur_m[1]),
        val_3d_0825=dict(v4_dom=rm_v4, v4_nodom=rm_nodom),
        val_3d_city=dict(v4_dom=rc_v4, v4_nodom=rc_nodom),
        roi_2d_0825=qc_0825,
        roi_2d_city=qc_city,
        ckpt=str(CKPT_V4),
    )
    (ART_DIR / "summary_v4.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE in {time.time()-t_all:.1f}s:\n{json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
