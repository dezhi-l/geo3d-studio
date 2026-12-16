#!/usr/bin/env python3
"""Production Joint Training, 0.2m/px Overlap Sliding-Window Inference, 3D LAS Refinement & CAD Export
for DINOv3-SAT + Delaunay TIN HAG + SPT Fusion on 0825-1 (Mountain) & City (Urban).

Strict zero-leakage spatial splits:
  - 0825-1: Train X < 611550.0 | Blind Val X >= 611550.0
  - City  : Train X < 549050.0 | Blind Val X >= 549050.0 (masked by build_valid_gt_mask)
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

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.cad_vectorize import geom_stats, vectorize_las_to_cad
from pipeline.config import CITY_GRID, M_GRID, OUT_ROOT, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dinov3_fusion import (
    DINOv3SatExtractor,
    DINOv3TinSptFusionHead,
    load_fusion_head,
    predict_scene_sliding_window,
    rasterize_las_geo_0p2m,
    refine_las_with_fusion_mask,
    save_fusion_head,
)
from pipeline.refine import build_valid_gt_mask
from pipeline.spt_model import write_las12

CKPT_OUT = WEIGHTS_DIR / "dinov3_tin_spt_fusion.pt"
ART_DIR = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/qc_dinov3_fusion")
ART_DIR.mkdir(parents=True, exist_ok=True)


def load_rgb_0p2m(rgb_path: Path, grid_cfg: dict) -> np.ndarray:
    H, W = grid_cfg["H"], grid_cfg["W"]
    h2, w2 = H // 2, W // 2
    mm = np.load(rgb_path, mmap_mode="r")
    # Downsample 0.1m -> 0.2m by exact 2x2 block mean (fast & low memory)
    arr = np.asarray(mm[: h2 * 2, : w2 * 2], dtype=np.uint8)
    return cv2.resize(arr, (w2, h2), interpolation=cv2.INTER_AREA)


def load_gt_and_valid_0p2m(gt_path: Path, grid_cfg: dict, has_pts: np.ndarray, use_valid_hull: bool) -> tuple[np.ndarray, np.ndarray]:
    H, W = grid_cfg["H"], grid_cfg["W"]
    h2, w2 = H // 2, W // 2
    gt_mm = np.load(gt_path, mmap_mode="r")
    gt2 = cv2.resize((gt_mm > 0).astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    if use_valid_hull:
        vfull = build_valid_gt_mask(gt_mm)
        v2 = cv2.resize(vfull.astype(np.uint8), (w2, h2), interpolation=cv2.INTER_NEAREST) > 0
    else:
        v2 = np.ones((h2, w2), dtype=bool)
    return gt2, v2 & has_pts


def extract_train_tiles(
    name: str,
    rgb2: np.ndarray,
    geo2: np.ndarray,
    gt2: np.ndarray,
    valid2: np.ndarray,
    grid_cfg: dict,
    split_x: float,
    extractor: DINOv3SatExtractor,
    tile_size: int = 512,
    stride: int = 384,
) -> list[dict]:
    t0 = time.time()
    h2, w2 = gt2.shape
    split_px2 = int(round((split_x - grid_cfg["X0"]) / 0.2))
    tiles = []
    for y0 in range(0, h2 - tile_size + 1, stride):
        for x0 in range(0, min(split_px2, w2) - tile_size + 1, stride):
            vp = valid2[y0 : y0 + tile_size, x0 : x0 + tile_size]
            if vp.mean() < 0.15:
                continue
            dino = extractor.extract_dense(rgb2[y0 : y0 + tile_size, x0 : x0 + tile_size]).squeeze(0).half()
            tiles.append(dict(
                scene=name,
                dino=dino,
                geo=torch.from_numpy(geo2[:, y0 : y0 + tile_size, x0 : x0 + tile_size].copy()).half(),
                gt=torch.from_numpy(gt2[y0 : y0 + tile_size, x0 : x0 + tile_size].astype(np.float32)),
                valid=torch.from_numpy(vp.astype(np.float32)),
            ))
    print(f"  [TrainTiles] {name}: extracted {len(tiles)} strict-train 0.2m tiles (512x512) in {time.time()-t0:.1f}s", flush=True)
    return tiles


def train_joint_fusion_head(train_tiles: list[dict], epochs: int = 12, spt_drop_p: float = 0.40) -> DINOv3TinSptFusionHead:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    head = DINOv3TinSptFusionHead(dino_dim=1024, geo_dim=4, hid=128).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)

    t0 = time.time()
    bs = 8
    print(f"[Train] Joint 0.2m DINOv3+TIN-HAG+SPT Head on {dev} ({len(train_tiles)} tiles, {epochs} ep, spt_drop={spt_drop_p})...", flush=True)
    for ep in range(1, epochs + 1):
        head.train()
        order = rng.permutation(len(train_tiles))
        tot_loss, n_steps = 0.0, 0
        for i in range(0, len(order), bs):
            batch = [train_tiles[idx] for idx in order[i : i + bs]]
            dino = torch.stack([b["dino"] for b in batch]).float().to(dev)
            geo = torch.stack([b["geo"] for b in batch]).float().to(dev)
            gt = torch.stack([b["gt"] for b in batch]).unsqueeze(1).to(dev)
            vm = torch.stack([b["valid"] for b in batch]).unsqueeze(1).to(dev)

            # Random D4 flip augmentation (strictly aligned across dino & geo/gt!)
            if rng.random() < 0.5:
                dino, geo, gt, vm = dino.flip(-1), geo.flip(-1), gt.flip(-1), vm.flip(-1)
            if rng.random() < 0.5:
                dino, geo, gt, vm = dino.flip(-2), geo.flip(-2), gt.flip(-2), vm.flip(-2)

            opt.zero_grad()
            logits = head(dino, geo, spt_drop_p=spt_drop_p)
            bce = (F.binary_cross_entropy_with_logits(logits, gt, reduction="none") * vm).sum() / vm.sum().clamp(min=1.0)
            probs = torch.sigmoid(logits) * vm
            gt_m = gt * vm
            dice = 1.0 - (2.0 * (probs * gt_m).sum() + 1.0) / (probs.sum() + gt_m.sum() + 1.0)
            loss = bce + 0.5 * dice
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 2.0)
            opt.step()
            tot_loss += float(loss.detach())
            n_steps += 1
        sched.step()
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(f"  Ep {ep:2d}/{epochs} ({time.time()-t0:4.1f}s) | loss={tot_loss/max(n_steps,1):.4f}", flush=True)
    head.eval()
    return head


def eval_mask_metrics(pred: np.ndarray, gt: np.ndarray, valid: np.ndarray, res_m: float = 0.2) -> dict:
    m = valid
    p = pred & m
    g = gt & m
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    iou = tp / max(tp + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)

    # Small building (5-12 m^2) full-miss rate (IoU < 0.10 or recall < 0.15)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(g.astype(np.uint8), connectivity=8)
    n_small, n_small_miss = 0, 0
    px_area = res_m * res_m
    for cid in range(1, n_cc):
        area = stats[cid, cv2.CC_STAT_AREA] * px_area
        if 5.0 <= area <= 12.0:
            n_small += 1
            hit = float((p & (cc == cid)).sum()) / max(float(stats[cid, cv2.CC_STAT_AREA]), 1.0)
            if hit < 0.15:
                n_small_miss += 1
    return dict(
        iou=round(iou, 4),
        prec=round(prec, 4),
        rec=round(rec, 4),
        small_total=n_small,
        small_miss=n_small_miss,
        small_miss_pct=round(100.0 * n_small_miss / max(n_small, 1), 1) if n_small > 0 else 0.0,
    )


def rasterize_gdf_0p2m(gdf: gpd.GeoDataFrame, grid_cfg: dict, shape_hw: tuple[int, int]) -> np.ndarray:
    h2, w2 = shape_hw
    x0, y0 = grid_cfg["X0"], grid_cfg["Y0"]
    mask = np.zeros((h2, w2), dtype=np.uint8)
    for geom in gdf.geometry:
        if geom is None or geom.is_empty:
            continue
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for poly in polys:
            ext = np.asarray(poly.exterior.coords, dtype=np.float64)
            pts = np.stack([(ext[:, 0] - x0) / 0.2, (ext[:, 1] - y0) / 0.2], axis=1)
            cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)
            for hole in poly.interiors:
                hc = np.asarray(hole.coords, dtype=np.float64)
                hpts = np.stack([(hc[:, 0] - x0) / 0.2, (hc[:, 1] - y0) / 0.2], axis=1)
                cv2.fillPoly(mask, [np.round(hpts).astype(np.int32)], 0)
    return mask > 0


def render_qc(
    name: str,
    rgb2: np.ndarray,
    gt2: np.ndarray,
    spt2: np.ndarray,
    fused2: np.ndarray,
    gdf_cad: gpd.GeoDataFrame,
    grid_cfg: dict,
    roi_world: tuple[float, float, float, float],
    m_spt: dict,
    m_fus: dict,
    m_cad: dict,
) -> Path:
    x0, y0, x1, y1 = roi_world
    c0, c1 = int(round((x0 - grid_cfg["X0"]) / 0.2)), int(round((x1 - grid_cfg["X0"]) / 0.2))
    r0, r1 = int(round((y0 - grid_cfg["Y0"]) / 0.2)), int(round((y1 - grid_cfg["Y0"]) / 0.2))
    rgb_c = rgb2[r0:r1, c0:c1]
    gt_c = gt2[r0:r1, c0:c1]
    spt_c = spt2[r0:r1, c0:c1]
    fus_c = fused2[r0:r1, c0:c1]

    def overlay_err(base_rgb, pred_m, gt_m):
        out = base_rgb.astype(np.float32) * 0.72
        tp = pred_m & gt_m
        fn = (~pred_m) & gt_m
        fp = pred_m & (~gt_m)
        out[tp] = out[tp] * 0.45 + np.array([40, 235, 90]) * 0.55
        out[fn] = out[fn] * 0.30 + np.array([255, 50, 50]) * 0.70
        out[fp] = out[fp] * 0.30 + np.array([40, 140, 255]) * 0.70
        return np.clip(out, 0, 255).astype(np.uint8)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6.5), dpi=130)
    fig.suptitle(
        f"{name} Blind Val (0.2m/px) — SPT IoU={m_spt['iou']:.4f} -> DINOv3+TIN+SPT IoU={m_fus['iou']:.4f} -> CAD IoU={m_cad['iou']:.4f}",
        fontsize=14, fontweight="bold", y=0.98,
    )
    axes[0].imshow(rgb_c, origin="lower", extent=[x0, x1, y0, y1])
    axes[0].set_title("1. 0.2m/px Orthophoto RGB", fontsize=11, fontweight="bold")

    axes[1].imshow(overlay_err(rgb_c, spt_c, gt_c), origin="lower", extent=[x0, x1, y0, y1])
    axes[1].set_title(f"2. Pure-3D SPT (IoU={m_spt['iou']:.4f}, P={m_spt['prec']:.3f}, R={m_spt['rec']:.3f})\nGreen=TP, Red=FN, Blue=FP", fontsize=10, fontweight="bold")

    axes[2].imshow(overlay_err(rgb_c, fus_c, gt_c), origin="lower", extent=[x0, x1, y0, y1])
    axes[2].set_title(f"3. 0.2m Overlap DINOv3+TIN+SPT (IoU={m_fus['iou']:.4f}, P={m_fus['prec']:.3f}, R={m_fus['rec']:.3f})\nGreen=TP, Red=FN, Blue=FP", fontsize=10, fontweight="bold")

    axes[3].imshow(rgb_c, origin="lower", extent=[x0, x1, y0, y1])
    gt_cnts, _ = cv2.findContours(gt_c.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in gt_cnts:
        if len(cnt) < 3:
            continue
        p = cnt[:, 0, :].astype(np.float64)
        axes[3].plot(x0 + np.append(p[:, 0], p[0, 0]) * 0.2, y0 + np.append(p[:, 1], p[0, 1]) * 0.2, color="#FFE600", lw=1.1, alpha=0.85)
    for geom in gdf_cad.cx[x0:x1, y0:y1].geometry:
        if geom is None or geom.is_empty:
            continue
        polys = [geom] if geom.geom_type == "Polygon" else list(geom.geoms)
        for poly in polys:
            gx, gy = poly.exterior.xy
            axes[3].plot(gx, gy, color="#00F5FF", lw=1.5, alpha=0.95)
    axes[3].set_xlim(x0, x1)
    axes[3].set_ylim(y0, y1)
    axes[3].set_title(f"4. Refined CAD (Cyan) vs GT (Yellow)\nCAD IoU={m_cad['iou']:.4f}", fontsize=10, fontweight="bold")

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = ART_DIR / f"{name}_dinov3_0p2m_cad_qc.png"
    fig.savefig(out_png, dpi=130)
    plt.close(fig)
    print(f"  Saved QC PNG -> {out_png}", flush=True)
    return out_png


def main():
    t_all = time.time()
    extractor = DINOv3SatExtractor()

    scenes = [
        dict(
            name="0825-1",
            las_in=OUT_ROOT / "0825_joint_v2/0825_joint_v2_0p25m.las",
            rgb_npy=WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy",
            gt_npy=WORKSPACE_ROOT / "universal_9ch_sat_v1/m0825/gt_body.npy",
            grid=M_GRID,
            split_x=611550.0,
            use_valid_hull=False,
            crs="EPSG:4548",
            out_dir=OUT_ROOT / "0825_dinov3_fusion",
            qc_roi=(611560.0, 2569100.0, 611800.0, 2569340.0),
        ),
        dict(
            name="city",
            las_in=OUT_ROOT / "city_joint_v2/city_joint_v2_0p25m.las",
            rgb_npy=WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",
            gt_npy=WORKSPACE_ROOT / "run_obj01_a/cache/gt_body.npy",
            grid=CITY_GRID,
            split_x=549050.0,
            use_valid_hull=True,
            crs="EPSG:4548",
            out_dir=OUT_ROOT / "city_dinov3_fusion",
            qc_roi=(549060.0, 4937500.0, 549300.0, 4937740.0),
        ),
    ]

    # 1. Load & rasterize both scenes at 0.2m/px (with true Delaunay TIN HAG & pinhole fill)
    cache = {}
    all_train_tiles = []
    for sc in scenes:
        print(f"\n[Load] {sc['name']}: reading LAS & RGB -> 0.2m/px TIN-HAG grid...", flush=True)
        las = laspy.read(str(sc["las_in"]))
        xyz = np.stack([np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)], axis=1)
        cls = np.asarray(las.classification, dtype=np.uint8)
        rgb2 = load_rgb_0p2m(sc["rgb_npy"], sc["grid"])
        ras = rasterize_las_geo_0p2m(xyz, cls, sc["grid"], res_m=0.2)
        gt2, valid2 = load_gt_and_valid_0p2m(sc["gt_npy"], sc["grid"], ras["has_pts"], sc["use_valid_hull"])
        tiles = extract_train_tiles(sc["name"], rgb2, ras["geo"], gt2, valid2, sc["grid"], sc["split_x"], extractor)
        all_train_tiles.extend(tiles)
        cache[sc["name"]] = dict(xyz=xyz, cls=cls, rgb2=rgb2, ras=ras, gt2=gt2, valid2=valid2)

    # 2. Train joint 0.2m fusion head & persist checkpoint
    head = train_joint_fusion_head(all_train_tiles, epochs=12, spt_drop_p=0.40)
    save_fusion_head(CKPT_OUT, head, meta={"res_m": 0.2, "tile_size": 512, "stride": 256, "spt_drop_p": 0.40, "scenes": ["0825-1", "city"]})
    print(f"[Save] Persisted joint fusion weights -> {CKPT_OUT}", flush=True)

    # Reload from disk to verify persistence end-to-end
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    head, _ = load_fusion_head(CKPT_OUT, device=dev)

    # 3. Full-scene 0.2m/px 50%-overlap sliding-window inference -> 3D LAS refinement -> CAD -> Blind Val Eval
    summary = {}
    for sc in scenes:
        name = sc["name"]
        d = cache[name]
        t_inf = time.time()
        print(f"\n[Infer] {name}: full-scene 0.2m/px 50%-overlap Hann sliding-window...", flush=True)
        prob2 = predict_scene_sliding_window(
            d["rgb2"], d["ras"]["geo"], head, feat_fn=extractor.extract_dense, tile_size=512, stride=256, device=dev
        )
        prob2[~d["ras"]["has_pts"]] = 0.0
        fused2 = prob2 >= 0.5
        print(f"  Full-scene sliding-window done in {time.time()-t_inf:.1f}s", flush=True)

        # Refine 3D LAS with physical ground & canopy-overhang guards
        sc["out_dir"].mkdir(parents=True, exist_ok=True)
        cls_ref = refine_las_with_fusion_mask(
            d["xyz"], d["cls"], prob2, sc["grid"], dtm_verts=d["ras"]["dtm_verts"], res_m=0.2
        )
        n_rescued = int(((d["cls"] == 5) & (cls_ref == 6)).sum())
        n_pruned = int(((d["cls"] == 6) & (cls_ref == 5)).sum())
        print(f"  [LAS-Refine] Rescued Veg->Bldg: {n_rescued:,} pts | Pruned Bldg->Veg: {n_pruned:,} pts", flush=True)

        las_out = sc["out_dir"] / f"{name}_dinov3_fusion_0p25m.las"
        write_las12(las_out, d["xyz"], None, cls_ref)

        # CAD orthogonal GIS vectorization
        p_gpkg, gdf_cad = vectorize_las_to_cad(
            las_out, sc["out_dir"], prefix=f"{name}_dinov3_fusion_cad", grid_res=0.1, min_area_m2=5.0, crs=sc["crs"]
        )
        cad2 = rasterize_gdf_0p2m(gdf_cad, sc["grid"], d["gt2"].shape)
        cad_st = geom_stats(list(gdf_cad.geometry))

        # Strict Blind Val mask (X >= split_x)
        split_px2 = int(round((sc["split_x"] - sc["grid"]["X0"]) / 0.2))
        val_mask = d["valid2"].copy()
        val_mask[:, :split_px2] = False

        m_spt = eval_mask_metrics(d["ras"]["spt_bldg"], d["gt2"], val_mask, res_m=0.2)
        m_fus = eval_mask_metrics(fused2, d["gt2"], val_mask, res_m=0.2)
        m_cad = eval_mask_metrics(cad2, d["gt2"], val_mask, res_m=0.2)

        png_path = render_qc(name, d["rgb2"], d["gt2"], d["ras"]["spt_bldg"], fused2, gdf_cad, sc["grid"], sc["qc_roi"], m_spt, m_fus, m_cad)
        summary[name] = dict(
            spt_blind_val=m_spt,
            fusion_0p2m_blind_val=m_fus,
            cad_blind_val=m_cad,
            cad_geom_stats=cad_st,
            las_rescued_pts=n_rescued,
            las_pruned_pts=n_pruned,
            las_out=str(las_out),
            cad_gpkg=str(p_gpkg),
            qc_png=str(png_path),
        )
        print(f"  [{name} BLIND VAL SUMMARY]", json.dumps(summary[name], indent=2), flush=True)

    (ART_DIR / "benchmark_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nALL DONE in {time.time()-t_all:.1f}s -> {ART_DIR / 'benchmark_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
