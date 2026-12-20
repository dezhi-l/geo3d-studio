#!/usr/bin/env python3
"""Full-Scene End-to-End Pipeline:
  Stage 1: Official EZ-SP (`weights/ezsp_partition_dales.ckpt` + `weights/ezsp_dales_joint_city_0825.pt`)
           Tiled 200m x 200m (+20m overlap, core-cropped) -> Ground/Veg/Bldg probs + TIN-HAG + 8D Pillars
  Stage 2: v8.1 Slim-KIPPI (`weights/v81_slim_kippi_joint.pt`, MPS, 4x TTA) -> 0.10m Body & InnerDist
  Stage 3: Native Crisp-90 KIPPI Vectorization -> Raw CAD Polygons
  Stage 4: DeepSeek-V4-Pro Full-Scene QC (`[Top-Down DOM | DOM+RedPoly | Colorbar HAG]`, QC only)
           -> Annotated Full GPKG + Filtered Clean GPKG + Before/After GT Metrics!
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
import sys
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
import pgeof
import psutil
import torch
from PIL import Image
Image.MAX_IMAGE_PIXELS = None
from scipy.spatial import cKDTree
from shapely.geometry.polygon import orient

REPO = Path("/Users/daryl/city_dino_3d/tin_spt_cad_3d")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import eval_ezsp_dales_zeroshot as _ez_shims  # noqa: F401
sys.modules.pop("IPython", None)

import hydra
from torch_geometric.transforms import Compose
from src.data import Data
from src.transforms import PretrainedCNN, instantiate_transform, instantiate_transforms
from src.utils.hydra import init_config

from pipeline.config import CACHE_DIR, CITY_GRID, M_GRID, WEIGHTS_DIR
from pipeline.device_utils import select_safe_device
from pipeline.dinov3_fusion import build_tin_dtm_from_ground_pts, eval_tin_dtm
from pipeline.dual_field_fpn import load_dual_field_model
from pipeline.kippi_vectorize import decode_hysteresis_kippi
from pipeline.pfn_hisup_3d import HAG_BAND_EDGES, RES_M
from pipeline.qc_and_height import build_pillar_2d_fields
from pipeline.vlm_reviewer import VLMConfig, review_buildings_with_vlm
from run_v81_kippi import infer_dual_field_maps
from scripts.train_v75_slim import eval_pb

CKPT_PART = WEIGHTS_DIR / "ezsp_partition_dales.ckpt"
CKPT_EZSP = WEIGHTS_DIR / "ezsp_dales_joint_city_0825.pt"
CKPT_V81 = WEIGHTS_DIR / "v81_slim_kippi_joint.pt"
OUT_DIR = REPO / "outputs" / "full_ezsp_v81_deepseek"

SCENE_CFG = {
    "0825-1": dict(
        las=Path("/Users/daryl/city_dino_3d/deliverables_modelA_1to500/0825-1/0825_full_modelA_0p25m.las"),
        rgb_v81=Path("/Users/daryl/city_dino_3d/universal_9ch_sat_v2/m0825/rgb_0p1m.npy"),
        use_rgb_v81=True,
        dom_vlm=Path("/Users/daryl/city_dino_3d/universal_9ch_sat_v2/m0825/rgb_0p1m.npy"),
        dom_vlm_res=0.10,
        gt=Path("/Users/daryl/Desktop/0825-1_gt.gpkg"),
        crs="EPSG:4543",
        x0=M_GRID["X0"],
        y0=M_GRID["Y0"],
        H=M_GRID["H"] // 2,  # 3840 @ 0.20m
        W=M_GRID["W"] // 2,  # 5120 @ 0.20m
    ),
    "city": dict(
        las=Path("/Users/daryl/city_dino_3d/deliverables_modelA_1to500/city/city_full_modelA_0p25m.las"),
        rgb_v81=None,
        use_rgb_v81=False,
        dom_vlm=Path("/Users/daryl/city_dino_3d/city_topdown_0p2m.tif"),
        dom_vlm_res=0.20,
        gt=REPO / "deliverables_v81" / "city_gt.gpkg",
        crs="EPSG:4548",
        x0=CITY_GRID["X0"],
        y0=CITY_GRID["Y0"],
        H=CITY_GRID["H"] // 2,  # 6950 @ 0.20m
        W=CITY_GRID["W"] // 2,  # 8000 @ 0.20m
    ),
}


def load_ezsp_pipeline():
    cwd_bak = os.getcwd()
    try:
        os.chdir("/Users/daryl/city_dino_3d/tools/superpoint_transformer")
        cfg = init_config(overrides=[
            "experiment=semantic/dales_ezsp",
            f"datamodule.pretrained_cnn_ckpt_path={CKPT_PART}",
            "datamodule.voxel=0.30",
        ])
        tfs = []
        for t_cfg in cfg.datamodule.pre_transform:
            if t_cfg.get("transform") == "PretrainedCNN":
                p = t_cfg.params
                fs = hydra.utils.instantiate(p.first_stage)
                tfs.append(
                    PretrainedCNN(
                        first_stage=fs,
                        ckpt_path=p.ckpt_path,
                        partition_hf=list(p.partition_hf),
                        norm_mode=p.get("norm_mode", "graph"),
                        device="cpu",
                    )
                )
            else:
                tr = instantiate_transform(t_cfg)
                if hasattr(tr, "device"):
                    tr.device = "cpu"
                tfs.append(tr)
        pre_tf = Compose(tfs)
        on_dev_tf = instantiate_transforms(cfg.datamodule.on_device_test_transform)
        for t in on_dev_tf.transforms:
            if hasattr(t, "device"):
                t.device = "cpu"
        model = hydra.utils.instantiate(cfg.model)
        sd = torch.load(CKPT_EZSP, map_location="cpu", weights_only=False)["state_dict"]
        model.load_state_dict(sd, strict=False)
        model.eval()
        return pre_tf, on_dev_tf, model
    finally:
        os.chdir(cwd_bak)


_EZSP_WORKER_PIPE = None


def _init_ezsp_worker(threads_per_worker: int) -> None:
    global _EZSP_WORKER_PIPE
    torch.set_num_threads(max(1, int(threads_per_worker)))
    _EZSP_WORKER_PIPE = load_ezsp_pipeline()


def _process_ezsp_tile_worker(args: tuple) -> tuple[int, str | None, int, float]:
    """Process one overlapping tile in an isolated worker and stream core voxels to disk to bound RAM."""
    ti, tx0, tx1, ty0, ty1, in_npz, out_npz = args
    ts = time.time()
    sub = np.load(in_npz)["xyz"]
    os.unlink(in_npz)
    pre_tf, on_dev_tf, ezsp_model = _EZSP_WORKER_PIPE
    orig = sub.min(0, keepdims=True)
    data = Data(
        pos=torch.from_numpy((sub - orig).astype(np.float32)),
        intensity=torch.zeros(len(sub), dtype=torch.float32),
    )
    nag = on_dev_tf(pre_tf(data))
    with torch.inference_mode():
        out = ezsp_model(nag)
    logits = out.logits[0] if isinstance(out.logits, (list, tuple)) else out.logits
    probs_l1 = torch.softmax(logits, dim=-1).cpu().numpy()
    sp1 = nag[0].super_index.cpu().numpy()
    p_gnd = probs_l1[sp1, 0].astype(np.float32)
    p_veg = probs_l1[sp1, 1].astype(np.float32)
    p_bldg = probs_l1[sp1, 7].astype(np.float32)
    vox_pos = nag[0].pos.cpu().numpy().astype(np.float64) + orig

    vp_loc = np.ascontiguousarray((vox_pos - orig).astype(np.float32))
    tree = cKDTree(vp_loc)
    dists, nn = tree.query(vp_loc, k=15, workers=2)
    keep = dists <= 1.5
    keep[:, :5] = True
    counts = keep.sum(axis=1).astype(np.uint32)
    nn_ptr = np.zeros(len(vp_loc) + 1, dtype=np.uint32)
    np.cumsum(counts, out=nn_ptr[1:])
    gf = np.nan_to_num(
        pgeof.compute_features(vp_loc, np.ascontiguousarray(nn[keep].astype(np.uint32)), nn_ptr, k_min=5, verbose=False),
        0.0,
    ).astype(np.float32)
    pca5 = np.stack([
        np.clip(gf[:, 4], -1.0, 1.0),
        np.clip(gf[:, 5], -1.0, 1.0),
        np.clip(np.abs(gf[:, 6]), 0.0, 1.0),
        np.clip(gf[:, 1], 0.0, 1.0),
        np.clip(gf[:, 2], 0.0, 1.0),
    ], axis=1)

    core = (vox_pos[:, 0] >= tx0) & (vox_pos[:, 0] < tx1) & (vox_pos[:, 1] >= ty0) & (vox_pos[:, 1] < ty1)
    n_core = int(core.sum())
    if n_core > 0:
        np.savez(
            out_npz,
            pos=vox_pos[core],
            pb=p_bldg[core],
            pv=p_veg[core],
            pg=p_gnd[core],
            pca5=pca5[core],
        )
        return ti, out_npz, n_core, time.time() - ts
    return ti, None, 0, time.time() - ts


def choose_ram_safe_workers(requested: int = 0, per_worker_gb: float = 3.2, reserve_gb: float = 5.0, max_cap: int = 4) -> int:
    """Compute RAM-bounded EZ-SP worker count so total memory stays strictly safe."""
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    ram_cap = max(1, int((avail_gb - reserve_gb) // per_worker_gb))
    cpu_cap = max(1, (os.cpu_count() or 4) // 3)
    auto_w = min(max_cap, ram_cap, cpu_cap)
    return auto_w if requested <= 0 else min(requested, ram_cap, max_cap)


def build_or_load_ezsp_pillars(scene: str, tile_m: float = 200.0, overlap_m: float = 20.0, ezsp_workers: int = 0) -> Path:
    cache_npz = CACHE_DIR / f"ezsp_pfn8d_{scene}.npz"
    if cache_npz.exists():
        print(f"[Stage 1] Using cached EZ-SP 8D pillars: {cache_npz}", flush=True)
        return cache_npz

    sc = SCENE_CFG[scene]
    x0, y0, H, W = float(sc["x0"]), float(sc["y0"]), int(sc["H"]), int(sc["W"])
    t0 = time.time()
    print(f"\n[Stage 1] Reading LAS {sc['las'].name} ...", flush=True)
    las = laspy.read(sc["las"])
    xyz = np.column_stack([np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)])
    del las
    gc.collect()
    xmin, ymin = float(xyz[:, 0].min()), float(xyz[:, 1].min())
    xmax, ymax = float(xyz[:, 0].max()), float(xyz[:, 1].max())
    print(f"  Loaded {len(xyz):,} pts | X=[{xmin:.1f},{xmax:.1f}] Y=[{ymin:.1f},{ymax:.1f}] ({time.time()-t0:.1f}s)", flush=True)

    xs = np.arange(x0, x0 + W * RES_M, tile_m)
    ys = np.arange(y0, y0 + H * RES_M, tile_m)
    tiles = [(tx, min(tx + tile_m, x0 + W * RES_M), ty, min(ty + tile_m, y0 + H * RES_M)) for ty in ys for tx in xs]

    n_workers = choose_ram_safe_workers(ezsp_workers)
    avail_gb = psutil.virtual_memory().available / (1024 ** 3)
    print(f"  Running tiled EZ-SP ({len(tiles)} tiles of {tile_m:.0f}m + {overlap_m:.0f}m overlap | workers={n_workers}, avail_RAM={avail_gb:.1f}GB)...", flush=True)

    all_pos: list[np.ndarray] = []
    all_pb: list[np.ndarray] = []
    all_pv: list[np.ndarray] = []
    all_pg: list[np.ndarray] = []
    all_pca: list[np.ndarray] = []  # [nx, ny, nz, plan, scat]

    t_ez = time.time()
    if n_workers > 1:
        with tempfile.TemporaryDirectory(prefix=f"ezsp_{scene}_") as tmp_dir:
            tmp_p = Path(tmp_dir)
            tasks = []
            for ti, (tx0, tx1, ty0, ty1) in enumerate(tiles, 1):
                m = (
                    (xyz[:, 0] >= tx0 - overlap_m) & (xyz[:, 0] < tx1 + overlap_m)
                    & (xyz[:, 1] >= ty0 - overlap_m) & (xyz[:, 1] < ty1 + overlap_m)
                )
                sub = xyz[m]
                if len(sub) < 500:
                    continue
                in_f = str(tmp_p / f"in_{ti:03d}.npz")
                out_f = str(tmp_p / f"out_{ti:03d}.npz")
                np.savez(in_f, xyz=sub)
                tasks.append((ti, tx0, tx1, ty0, ty1, in_f, out_f))
            # Free giant full LAS array BEFORE spawning workers so total RAM stays low!
            del xyz
            gc.collect()
            threads_per = max(1, (os.cpu_count() or 4) // n_workers)
            ctx = mp.get_context("spawn")
            done_tiles = 0
            out_files: list[str] = []
            with ctx.Pool(processes=n_workers, initializer=_init_ezsp_worker, initargs=(threads_per,)) as pool:
                for ti, out_f, n_core, dt in pool.imap_unordered(_process_ezsp_tile_worker, tasks):
                    done_tiles += 1
                    if out_f is not None:
                        out_files.append(out_f)
                    if done_tiles % 4 == 0 or done_tiles == len(tasks):
                        print(f"    tile {done_tiles:2d}/{len(tasks)} | vox_core={n_core:,} | dt={dt:.1f}s | elapsed={(time.time()-t_ez)/60:.1f}m", flush=True)
            for out_f in sorted(out_files):
                d = np.load(out_f)
                all_pos.append(d["pos"]); all_pb.append(d["pb"]); all_pv.append(d["pv"]); all_pg.append(d["pg"]); all_pca.append(d["pca5"])
                d.close()
    else:
        pre_tf, on_dev_tf, ezsp_model = load_ezsp_pipeline()
        done_tiles = 0
        for ti, (tx0, tx1, ty0, ty1) in enumerate(tiles, 1):
            m = (
                (xyz[:, 0] >= tx0 - overlap_m) & (xyz[:, 0] < tx1 + overlap_m)
                & (xyz[:, 1] >= ty0 - overlap_m) & (xyz[:, 1] < ty1 + overlap_m)
            )
            sub = xyz[m]
            if len(sub) < 500:
                continue
            ts = time.time()
            orig = sub.min(0, keepdims=True)
            data = Data(
                pos=torch.from_numpy((sub - orig).astype(np.float32)),
                intensity=torch.zeros(len(sub), dtype=torch.float32),
            )
            nag = on_dev_tf(pre_tf(data))
            with torch.inference_mode():
                out = ezsp_model(nag)
            logits = out.logits[0] if isinstance(out.logits, (list, tuple)) else out.logits
            probs_l1 = torch.softmax(logits, dim=-1).cpu().numpy()
            sp1 = nag[0].super_index.cpu().numpy()
            p_gnd = probs_l1[sp1, 0].astype(np.float32)
            p_veg = probs_l1[sp1, 1].astype(np.float32)
            p_bldg = probs_l1[sp1, 7].astype(np.float32)
            vox_pos = nag[0].pos.cpu().numpy().astype(np.float64) + orig

            vp_loc = np.ascontiguousarray((vox_pos - orig).astype(np.float32))
            tree = cKDTree(vp_loc)
            dists, nn = tree.query(vp_loc, k=15, workers=-1)
            keep = dists <= 1.5
            keep[:, :5] = True
            counts = keep.sum(axis=1).astype(np.uint32)
            nn_ptr = np.zeros(len(vp_loc) + 1, dtype=np.uint32)
            np.cumsum(counts, out=nn_ptr[1:])
            gf = np.nan_to_num(
                pgeof.compute_features(vp_loc, np.ascontiguousarray(nn[keep].astype(np.uint32)), nn_ptr, k_min=5, verbose=False),
                0.0,
            ).astype(np.float32)
            pca5 = np.stack([
                np.clip(gf[:, 4], -1.0, 1.0),
                np.clip(gf[:, 5], -1.0, 1.0),
                np.clip(np.abs(gf[:, 6]), 0.0, 1.0),
                np.clip(gf[:, 1], 0.0, 1.0),
                np.clip(gf[:, 2], 0.0, 1.0),
            ], axis=1)

            core = (vox_pos[:, 0] >= tx0) & (vox_pos[:, 0] < tx1) & (vox_pos[:, 1] >= ty0) & (vox_pos[:, 1] < ty1)
            if core.any():
                all_pos.append(vox_pos[core])
                all_pb.append(p_bldg[core])
                all_pv.append(p_veg[core])
                all_pg.append(p_gnd[core])
                all_pca.append(pca5[core])
            done_tiles += 1
            del data, nag, out, logits, vp_loc, tree, dists, nn, gf
            if done_tiles % 4 == 0 or ti == len(tiles):
                el = time.time() - t_ez
                print(f"    tile {ti:2d}/{len(tiles)} | vox_core={int(core.sum()):,} | dt={time.time()-ts:.1f}s | elapsed={el/60:.1f}m", flush=True)
        del xyz, pre_tf, on_dev_tf, ezsp_model
        gc.collect()

    vox_pos = np.concatenate(all_pos, axis=0)
    p_bldg = np.concatenate(all_pb, axis=0)
    p_veg = np.concatenate(all_pv, axis=0)
    p_gnd = np.concatenate(all_pg, axis=0)
    pca5 = np.concatenate(all_pca, axis=0)
    del all_pos, all_pb, all_pv, all_pg, all_pca
    gc.collect()
    print(f"  [Stage 1A/B Done] Total core voxels={len(vox_pos):,} | EZ-SP time={(time.time()-t_ez)/60:.2f} min", flush=True)

    # Global Delaunay TIN-HAG from 2.0m-binned EZ-SP ground points
    t_tin = time.time()
    gnd_mask = (p_gnd >= 0.50) & (p_bldg < 0.30)
    gpts = vox_pos[gnd_mask]
    bin_res = 2.0
    bx = np.floor((gpts[:, 0] - x0) / bin_res).astype(np.int32)
    by = np.floor((gpts[:, 1] - y0) / bin_res).astype(np.int32)
    bw = int(np.ceil(W * RES_M / bin_res)) + 2
    bh = int(np.ceil(H * RES_M / bin_res)) + 2
    ok_b = (bx >= 0) & (bx < bw) & (by >= 0) & (by < bh)
    bid = by[ok_b].astype(np.int64) * bw + bx[ok_b].astype(np.int64)
    ord_b = np.lexsort((gpts[ok_b, 2], bid))
    bs = bid[ord_b]
    _, first_idx, cnts = np.unique(bs, return_index=True, return_counts=True)
    # 25th percentile Z per 2m ground cell for clean, outlier-free DTM nodes
    pick = ord_b[first_idx + (cnts // 4)]
    g_nodes = gpts[ok_b][pick]
    dtm = build_tin_dtm_from_ground_pts(g_nodes[:, :2], g_nodes[:, 2])
    z_gnd = eval_tin_dtm(vox_pos[:, :2], dtm)
    hag = np.clip(vox_pos[:, 2] - z_gnd, 0.0, 80.0).astype(np.float32)

    # Precompute 2.0m z_ground raster for absolute elevation attributes
    zg_h = int(np.ceil(H * RES_M / 2.0))
    zg_w = int(np.ceil(W * RES_M / 2.0))
    gx_r = x0 + (np.arange(zg_w, dtype=np.float64) + 0.5) * 2.0
    gy_r = y0 + (np.arange(zg_h, dtype=np.float64) + 0.5) * 2.0
    xx, yy = np.meshgrid(gx_r, gy_r)
    z_ground_grid = eval_tin_dtm(np.column_stack([xx.ravel(), yy.ravel()]), dtm).reshape(zg_h, zg_w).astype(np.float32)

    # Pack exact 8D Pillars: [log1p(hag)/4, nx, ny, |nz|, plan, scat, p_bldg, p_veg]
    gx = np.floor((vox_pos[:, 0] - x0) / RES_M).astype(np.int32)
    gy = np.floor((vox_pos[:, 1] - y0) / RES_M).astype(np.int32)
    ok = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    cid = gy[ok].astype(np.int64) * W + gx[ok].astype(np.int64)
    edges = np.asarray(HAG_BAND_EDGES, dtype=np.float32)
    bi = np.clip(np.searchsorted(edges, hag[ok], side="right"), 0, 5).astype(np.int32)
    f8 = np.stack([
        np.log1p(hag[ok]) / 4.0,
        pca5[ok, 0], pca5[ok, 1], pca5[ok, 2], pca5[ok, 3], pca5[ok, 4],
        p_bldg[ok], p_veg[ok],
    ], axis=1).astype(np.float32)

    uniq_c, inv_c = np.unique(cid, return_inverse=True)
    n_occ = len(uniq_c)
    key = inv_c.astype(np.int64) * 6 + bi.astype(np.int64)
    order = np.lexsort((f8[:, 0], key))
    ks = key[order]
    is_last = np.empty(len(ks), dtype=bool)
    is_last[:-1] = ks[:-1] != ks[1:]
    is_last[-1] = True
    sel = order[is_last]
    k_sel = key[sel]

    pil_feat = np.zeros((n_occ, 6, 8), dtype=np.float32)
    pil_valid = np.zeros((n_occ, 6), dtype=np.float32)
    pil_valid[k_sel // 6, k_sel % 6] = 1.0
    pil_feat[k_sel // 6, k_sel % 6] = f8[sel]
    grid_idx = np.full((H, W), -1, dtype=np.int32)
    grid_idx[uniq_c // W, uniq_c % W] = np.arange(n_occ, dtype=np.int32)

    cache_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_npz,
        pil_feat=pil_feat,
        pil_valid=pil_valid,
        grid_idx=grid_idx,
        z_ground=z_ground_grid,
        z_ground_res=np.float32(2.0),
        x0=np.float64(x0),
        y0=np.float64(y0),
    )
    print(f"  [Stage 1C Done] TIN-HAG + 8D Pillars ({n_occ:,} occ cells) saved to {cache_npz.name} ({time.time()-t_tin:.1f}s)", flush=True)
    return cache_npz


def load_gt_polys(path: Path) -> list:
    gdf = gpd.read_file(path)
    out = []
    for g in gdf.geometry:
        if g is None or g.is_empty:
            continue
        for p in (list(g.geoms) if g.geom_type == "MultiPolygon" else [g]):
            if p.geom_type == "Polygon" and p.area >= 4.0:
                out.append(orient(p, sign=1.0))
    return out


def eval_scene_vs_gt(scene: str, preds: list, pil_grid_idx: np.ndarray, x0: float, y0: float, label: str) -> dict:
    gt = load_gt_polys(SCENE_CFG[scene]["gt"])
    H, W = pil_grid_idx.shape
    cov = np.ones((H, W), dtype=bool)
    m = eval_pb(gt, preds, x0, y0, H, W, 0, cov)
    nv = [len(p.exterior.coords) - 1 for p in preds] if preds else [0]
    print(
        f"  [{scene:6s} | {label:18s}] GT={len(gt):4d} Pred={len(preds):4d} | "
        f"IoU={m['pix_iou']:.4f} P={m['pix_p']:.4f} R={m['pix_r']:.4f} | "
        f"1:1={m['n_1to1']} Mrg={m['n_merged']} Spl={m['n_split']} FN={m['n_fn']} FP={m['n_fp']} | "
        f"Polis={m['med_polis']:.3f}m avgV={np.mean(nv):.1f}",
        flush=True,
    )
    return {
        "gt": len(gt), "pred": len(preds),
        "iou": round(float(m["pix_iou"]), 4), "p": round(float(m["pix_p"]), 4), "r": round(float(m["pix_r"]), 4),
        "n_1to1": int(m["n_1to1"]), "n_merged": int(m["n_merged"]), "n_split": int(m["n_split"]),
        "n_fn": int(m["n_fn"]), "n_fp": int(m["n_fp"]),
        "med_polis": round(float(m["med_polis"]), 3), "avg_v": round(float(np.mean(nv)), 2),
    }


def run_scene(scene: str, run_vlm: bool, vlm_model: str, vlm_workers: int, tta: bool) -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sc = SCENE_CFG[scene]
    cache_npz = build_or_load_ezsp_pillars(scene)

    z = np.load(cache_npz)
    pil_feat = z["pil_feat"]
    pil_valid = z["pil_valid"]
    grid_idx = z["grid_idx"]
    z_ground = z["z_ground"] if "z_ground" in z else None
    z_ground_res = float(z["z_ground_res"]) if "z_ground_res" in z else 2.0
    x0, y0 = float(z["x0"]), float(z["y0"])
    z.close()

    raw_gpkg = OUT_DIR / f"{scene}_ezsp_v81_raw.gpkg"
    if raw_gpkg.exists():
        print(f"[Stage 2/3] Loading existing raw predictions: {raw_gpkg}", flush=True)
        gdf_raw = gpd.read_file(raw_gpkg)
        polys = [g for g in gdf_raw.geometry if g is not None and not g.is_empty and g.geom_type == "Polygon"]
    else:
        dev, _ = select_safe_device("auto", verbose=True)
        t2 = time.time()
        v81_model, _ = load_dual_field_model(CKPT_V81, device=dev)
        rgb_hi = np.load(sc["rgb_v81"], mmap_mode="r") if (sc["use_rgb_v81"] and sc["rgb_v81"] is not None) else None
        bm, dm = infer_dual_field_maps(
            v81_model, pil_feat, pil_valid, grid_idx, rgb_hi, dev,
            use_rgb=bool(sc["use_rgb_v81"]), tta=tta,
        )
        t_v81 = time.time() - t2
        t3 = time.time()
        polys = decode_hysteresis_kippi(bm, dm, x0, y0, res_m=0.10)
        t_kippi = time.time() - t3
        print(f"[Stage 2/3] {scene}: v8.1({dev}, tta={tta})={t_v81:.1f}s | KIPPI={t_kippi:.1f}s | bldgs={len(polys)}", flush=True)
        gpd.GeoDataFrame(
            {"id": range(1, len(polys) + 1), "area_m2": [round(p.area, 2) for p in polys]},
            geometry=polys,
            crs=sc["crs"],
        ).to_file(raw_gpkg, driver="GPKG")
        del v81_model, bm, dm
        gc.collect()

    m_raw = eval_scene_vs_gt(scene, polys, grid_idx, x0, y0, "BEFORE DeepSeek QC")
    summary = {"scene": scene, "raw_metrics": m_raw, "raw_gpkg": str(raw_gpkg)}

    if not run_vlm:
        return summary

    # Stage 4: Full-Scene DeepSeek QC (Top-Down DOM + Colorbar HAG)
    cfg = VLMConfig.from_env(model=vlm_model, workers=vlm_workers)
    cfg.use_hag_colorbar = True
    if not cfg.api_key:
        raise RuntimeError("Missing VLM_API_KEY env var.")

    print(f"\n[Stage 4] DeepSeek QC ({cfg.model}, workers={cfg.workers}) on {scene} ({len(polys)} bldgs)...", flush=True)
    fields = build_pillar_2d_fields(pil_feat, pil_valid, grid_idx, x0, y0, RES_M, z_ground=z_ground, z_ground_res=z_ground_res)
    if sc["dom_vlm"].suffix == ".npy":
        rgb_su = np.load(sc["dom_vlm"], mmap_mode="r")
    else:
        with Image.open(sc["dom_vlm"]) as im:
            rgb_su = np.ascontiguousarray(np.asarray(im.convert("RGB"))[::-1])

    ckpt_jsonl = OUT_DIR / f"{scene}_{vlm_model.replace('/', '_')}_qc.jsonl"
    t4 = time.time()
    records = review_buildings_with_vlm(
        polys=polys,
        rgb_su=rgb_su,
        fields=fields,
        cfg=cfg,
        checkpoint_jsonl=ckpt_jsonl,
        dom_res_m=float(sc["dom_vlm_res"]),
        tile_cache=None,
    )
    dt_vlm = time.time() - t4

    gdf_all = gpd.GeoDataFrame(records, geometry=polys, crs=sc["crs"])
    all_gpkg = OUT_DIR / f"{scene}_ezsp_v81_deepseek_all.gpkg"
    gdf_all.to_file(all_gpkg, driver="GPKG")

    keep_mask = (gdf_all["vlm_is_building"] == 1) & (gdf_all["qc_action"] != "REJECT")
    gdf_clean = gdf_all[keep_mask].copy().reset_index(drop=True)
    clean_gpkg = OUT_DIR / f"{scene}_ezsp_v81_deepseek_filtered.gpkg"
    gdf_clean.to_file(clean_gpkg, driver="GPKG")

    n_pass = int((gdf_all["qc_action"] == "PASS").sum())
    n_fix = int((gdf_all["qc_action"] == "MANUAL_FIX").sum())
    n_rej = int((gdf_all["qc_action"] == "REJECT").sum())
    n_err = int((gdf_all["vlm_error"] != "").sum())
    print(
        f"  [DeepSeek QC Done] {scene} ({dt_vlm/60:.1f} min): PASS={n_pass} | MANUAL_FIX={n_fix} | REJECT={n_rej} | ERR={n_err}",
        flush=True,
    )
    m_clean = eval_scene_vs_gt(scene, list(gdf_clean.geometry), grid_idx, x0, y0, "AFTER DeepSeek QC")
    summary.update({
        "vlm_model": cfg.model,
        "vlm_time_s": round(dt_vlm, 1),
        "counts": {"pass": n_pass, "manual_fix": n_fix, "reject": n_rej, "error": n_err},
        "clean_metrics": m_clean,
        "all_gpkg": str(all_gpkg),
        "clean_gpkg": str(clean_gpkg),
    })
    (OUT_DIR / f"{scene}_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", choices=["0825-1", "city", "both"], default="both")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--no-tta", dest="tta", action="store_false", default=True)
    args = ap.parse_args()

    scenes = ["0825-1", "city"] if args.scene == "both" else [args.scene]
    results = {}
    for sc in scenes:
        results[sc] = run_scene(sc, run_vlm=not args.skip_vlm, vlm_model=args.model, vlm_workers=args.workers, tta=args.tta)
    print("\n=== FULL PIPELINE SUMMARY ===")
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
