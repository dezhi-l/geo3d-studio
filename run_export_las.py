#!/usr/bin/env python3
"""Entry 2: One-Click Pure-3D Inference (Delaunay TIN HAG + Minimal 9+4 SPT) -> Classified ASPRS LAS 1.2."""
from __future__ import annotations

import argparse
import glob
import time
from pathlib import Path

import laspy
import numpy as np

from pipeline.config import CKPT_PATH, OUT_ROOT, PROFILE_1TO500, WEIGHTS_DIR
from pipeline.refine import tin_dtm_vertices, voxel_hag
from pipeline.spt_model import adaptive_graphcut_probs, dales8_to_asprs, infer_tile_modelA, load_modelA, slice_p1, write_las12
from pipeline.tin_hag import build_tile_graph, filter_connected_ground
from pipeline.voxel_refine import boundary_voxel_mask, load_voxel_refiner, predict_voxel_dales8


def collect_las_files(inp: Path) -> list[Path]:
    if inp.is_file():
        return [inp]
    las = [Path(p) for p in sorted(glob.glob(str(inp / "*.las")))]
    if las:
        return las
    return [Path(p) for p in sorted(glob.glob(str(inp / "*.laz")))]


def main():
    ap = argparse.ArgumentParser(description="Run Minimal 9+4 Pure-3D SPT + Delaunay TIN HAG on LAS point cloud(s)")
    ap.add_argument("--input", type=Path, required=True, help="Input .las/.laz file or directory of LAS tiles")
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT, help="Output directory")
    ap.add_argument("--prefix", type=str, default="scene_modelA", help="Output filename prefix")
    ap.add_argument("--ckpt", type=Path, default=CKPT_PATH, help="Unified Model A checkpoint path")
    ap.add_argument("--tile-size", type=float, default=200.0, help="Spatial tiling core window size in meters")
    ap.add_argument("--halo", type=float, default=25.0, help="Context halo overlap around each tile in meters (eliminates seam artifacts)")
    ap.add_argument("--full-res", action="store_true", help="Map predictions back to every raw point instead of 0.25m voxels")
    ap.add_argument("--voxel-refine", action="store_true", help="Enable Stage-2.5 VoxelRefinerMLP fine classification")
    ap.add_argument("--voxel-ckpt", type=Path, default=WEIGHTS_DIR / "voxel_refiner_0825.pt", help="VoxelRefinerMLP checkpoint")
    args = ap.parse_args()

    t0 = time.time()
    las_files = collect_las_files(args.input)
    if not las_files:
        raise FileNotFoundError(f"No .las/.laz files found under {args.input}")

    m1, mu1, sd1, m2, mu2, sd2, dev = load_modelA(args.ckpt)
    vref = load_voxel_refiner(args.voxel_ckpt, device=dev) if args.voxel_refine else None
    print(f"[Infer] Loaded {args.ckpt.name} on {dev} | voxel_refine={args.voxel_refine} | {len(las_files)} input file(s)", flush=True)

    # Scan global bounds
    meta = []
    gx0, gy0, gx1, gy1 = 1e18, 1e18, -1e18, -1e18
    for f in las_files:
        with laspy.open(str(f)) as fh:
            h = fh.header
            mn_x, mx_x, mn_y, mx_y = float(h.mins[0]), float(h.maxs[0]), float(h.mins[1]), float(h.maxs[1])
            meta.append((f, mn_x, mx_x, mn_y, mx_y))
            gx0, gy0 = min(gx0, mn_x), min(gy0, mn_y)
            gx1, gy1 = max(gx1, mx_x), max(gy1, mx_y)

    ts = args.tile_size
    halo = max(0.0, float(args.halo))
    xs = np.arange(np.floor(gx0), np.ceil(gx1), ts)
    ys = np.arange(np.floor(gy0), np.ceil(gy1), ts)
    targets = [(float(tx), float(ty)) for tx in xs for ty in ys]
    buckets: dict[tuple[float, float], list[tuple[np.ndarray, np.ndarray | None]]] = {t: [] for t in targets}

    for f, mn_x, mx_x, mn_y, mx_y in meta:
        active = [
            (tx, ty)
            for tx, ty in targets
            if not (mx_x < tx - halo or mn_x > tx + ts + halo or mx_y < ty - halo or mn_y > ty + ts + halo)
        ]
        if not active:
            continue
        with laspy.open(str(f)) as fh:
            has_rgb = hasattr(fh.header.point_format, "dimension_names") and "red" in list(fh.header.point_format.dimension_names)
            for ch in fh.chunk_iterator(5_000_000):
                lx = np.asarray(ch.x, dtype=np.float64)
                ly = np.asarray(ch.y, dtype=np.float64)
                lz = np.asarray(ch.z, dtype=np.float64)
                rgb_ch = None
                if has_rgb:
                    r = np.asarray(ch.red, dtype=np.float32)
                    g = np.asarray(ch.green, dtype=np.float32)
                    b = np.asarray(ch.blue, dtype=np.float32)
                    scale = 65535.0 if max(float(r.max()), 1.0) > 255.0 else 255.0
                    rgb_ch = np.stack([r, g, b], axis=1) / scale
                for tx, ty in active:
                    m = (lx >= tx - halo) & (lx < tx + ts + halo) & (ly >= ty - halo) & (ly < ty + ts + halo)
                    if m.any():
                        buckets[(tx, ty)].append((np.stack([lx[m], ly[m], lz[m]], axis=1), rgb_ch[m] if rgb_ch is not None else None))

    all_xyz, all_rgb, all_cls = [], [], []
    n_done = 0
    for tx, ty in targets:
        chunks = buckets[(tx, ty)]
        buckets[(tx, ty)] = []
        if not chunks:
            continue
        pts = np.concatenate([c[0] for c in chunks], axis=0)
        if len(pts) < 2000:
            continue
        rgb_f = np.concatenate([c[1] for c in chunks], axis=0) if chunks[0][1] is not None else None
        g = build_tile_graph(
            pts,
            rgb_f,
            rx0=tx,
            ry0=ty,
            cfg=PROFILE_1TO500,
            keep_raw_map=args.full_res,
            keep_voxel_map=True,
        )
        if g is None:
            continue
        if vref is not None:
            import torch
            from pipeline.config import NODE_S2_BASE_COLS
            from pipeline.tin_hag import delaunay_tin_hag
            vmodel, vmu, vsd, _ = vref
            x1, ea = slice_p1(g)
            with torch.inference_mode():
                p1 = m1(((x1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
            gnd = filter_connected_ground(p1.argmax(1) == 0, g["edge_index"].numpy(), np.expm1(g["x"][:, 28].numpy()))
            hag_sp = delaunay_tin_hag(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0)
            x2 = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_sp))[:, None]], dim=1)
            with torch.inference_mode():
                p2 = m2(((x2 - mu2) / sd2).to(dev), g["edge_index"].to(dev), ea.to(dev)).softmax(-1).cpu().numpy()
            p2_gc = adaptive_graphcut_probs(p2, g["edge_index"].numpy(), ea.numpy(), hag_sp)
            vhag = voxel_hag(g["vox_pos"], tin_dtm_vertices(g["sp_pos"].numpy(), p1[:, 0], gnd, grid_m=2.0))
            bmask = boundary_voxel_mask(g["vox_sp"], g["vox_edges"])
            pred_vox = predict_voxel_dales8(
                vmodel, vmu, vsd, vhag, g["vox_gf8"], p2_gc, g["vox_sp"], device=dev, boundary_mask=bmask
            )
        else:
            pred_sp, _ = infer_tile_modelA(g, m1, mu1, sd1, m2, mu2, sd2, dev)
            pred_vox = pred_sp[g["vox_sp"]]

        if args.full_res:
            core = (pts[:, 0] >= tx) & (pts[:, 0] < tx + ts) & (pts[:, 1] >= ty) & (pts[:, 1] < ty + ts)
            if core.any():
                all_xyz.append(pts[core])
                all_rgb.append(
                    np.clip(rgb_f[core] * 255.0, 0, 255).astype(np.uint8)
                    if rgb_f is not None
                    else np.full((int(core.sum()), 3), 140, dtype=np.uint8)
                )
                all_cls.append(dales8_to_asprs(pred_vox[g["vox_inv"]][core]))
        else:
            vworld = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
            core = (vworld[:, 0] >= tx) & (vworld[:, 0] < tx + ts) & (vworld[:, 1] >= ty) & (vworld[:, 1] < ty + ts)
            if core.any():
                all_xyz.append(vworld[core])
                all_rgb.append(g["vox_rgb"][core])
                all_cls.append(dales8_to_asprs(pred_vox[core]))
        n_done += 1

    xyz_f = np.concatenate(all_xyz, axis=0)
    rgb_f = np.concatenate(all_rgb, axis=0)
    cls_f = np.concatenate(all_cls, axis=0)
    print(
        f"[Infer] Done {n_done} tiles in {time.time()-t0:.1f}s | Total={len(xyz_f):,} | "
        f"Gnd(2)={(cls_f==2).sum():,} | Veg(5)={(cls_f==5).sum():,} | Bldg(6)={(cls_f==6).sum():,}",
        flush=True,
    )
    out_las = args.out_dir / f"{args.prefix}.las"
    write_las12(out_las, xyz_f, rgb_f, cls_f)
    mb = cls_f == 6
    if mb.any():
        write_las12(args.out_dir / f"{args.prefix}_buildings.las", xyz_f[mb], rgb_f[mb], cls_f[mb])


if __name__ == "__main__":
    main()
