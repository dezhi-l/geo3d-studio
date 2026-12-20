#!/usr/bin/env python3
"""Benchmark Stage 3.5 v2 (Wall-First OSGB Vertical Wall Extraction + Occlusion Healing + Multi-Label)
on 0825-1's densest mountainous village zone ([611100,611350] x [2568750,2568950], 284 GT bldgs!).

Converts L21 OSGB leaves to geometry-only OBJ in parallel via `osgconv`, extracts vertical wall
triangles (`|nz| < 0.30`) with exact outward normals, and compares BEFORE vs AFTER:
  - Signed per-edge deviation (`<=5cm`, `<=10cm`, `<=25cm`, `med_abs`, `med_signed`);
  - IoU, Polis, Inter-building overlap, Occlusion-healed corners;
  - Visual 4-block zoom-in QC board + Desktop symlinks.
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Point, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union
from shapely.strtree import STRtree

REPO = Path("/Users/daryl/city_dino_3d/tin_spt_cad_3d")
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from bench_stage35_wall_snap_city import compute_overlap_area, compute_signed_edge_metrics
from pipeline.config import CACHE_DIR
from pipeline.pfn_hisup_3d import RES_M
from pipeline.qc_and_height import build_pillar_2d_fields
from pipeline.wall_snap_multilabel import (
    WallCloud,
    cluster_connected_blocks,
    refine_block_multilabel,
)
from scripts.train_v75_slim import eval_pb

OSGB_DATA_DIR = Path("/Users/daryl/Downloads/0825-1/OSGB/Data")
OSGB_OX, OSGB_OY, OSGB_OZ = 610000.0, 2560000.0, 0.0
DOM_NPY = Path("/Users/daryl/city_dino_3d/universal_9ch_sat_v2/m0825/rgb_0p1m.npy")
DOM_X0, DOM_Y0, DOM_RES = 610800.0, 2568650.0, 0.10

OUT_DIR = REPO / "outputs" / "stage35_wall_snap_0825"
ART = Path("/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2")
SCRATCH_WALLS = ART / "scratch" / "0825_osgb_walls_l21"
DESK = Path("/Users/daryl/Desktop/ezsp_v81_deepseek_full_deliverables")


def _parse_obj_vertical_walls(obj_path: Path, ox: float, oy: float, oz: float, max_abs_nz: float = 0.30) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    verts_l, faces_l = [], []
    with obj_path.open("r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts_l.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                vi = [int(tk.split("/", 1)[0]) - 1 for tk in toks]
                for k in range(1, len(vi) - 1):
                    faces_l.append((vi[0], vi[k], vi[k + 1]))
    if not verts_l or not faces_l:
        return None
    v = np.asarray(verts_l, dtype=np.float64)
    f = np.asarray(faces_l, dtype=np.int32)
    v0, v1, v2 = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    norm = np.linalg.norm(cross, axis=1)
    area = 0.5 * norm
    valid = area >= 0.002
    if not np.any(valid):
        return None
    cross, norm, area = cross[valid], norm[valid], area[valid]
    n = cross / norm[:, None]
    is_wall = np.abs(n[:, 2]) <= max_abs_nz
    if not np.any(is_wall):
        return None
    c = (v0[valid][is_wall] + v1[valid][is_wall] + v2[valid][is_wall]) / 3.0
    nxy = n[is_wall, :2]
    nxy = (nxy / np.maximum(np.linalg.norm(nxy, axis=1, keepdims=True), 1e-6)).astype(np.float32)
    xy = np.column_stack([c[:, 0] + ox, c[:, 1] + oy])
    z = (c[:, 2] + oz).astype(np.float32)
    return xy, z, nxy, area[is_wall].astype(np.float32)


def _convert_leaf_to_walls(args: tuple[Path, Path]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    lf, tmp_obj = args
    try:
        subprocess.run(
            ["osgconv", "-O", "noTexturesInIVEFile", str(lf), str(tmp_obj)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        res = _parse_obj_vertical_walls(tmp_obj, OSGB_OX, OSGB_OY, OSGB_OZ)
        if tmp_obj.exists():
            tmp_obj.unlink()
        mtl = tmp_obj.with_suffix(".mtl")
        if mtl.exists():
            mtl.unlink()
        return res
    except Exception:
        return None


class OsgbWallCache:
    """Builds & caches per-50m-tile vertical wall `.npz` directly from OSGB L21 leaves."""

    def __init__(self, osgb_dir: Path, cache_dir: Path, ox: float, oy: float, oz: float, tile_size: float = 50.0):
        self.osgb_dir = osgb_dir
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.ox, self.oy, self.oz = ox, oy, oz
        self.tile_size = tile_size
        self._mem: dict[tuple[int, int], WallCloud | None] = {}

    def prefetch_bbox(self, minx: float, miny: float, maxx: float, maxy: float, workers: int = 12) -> None:
        tx0, tx1 = int(math.floor((minx - self.ox) / self.tile_size)), int(math.floor((maxx - self.ox) / self.tile_size))
        ty0, ty1 = int(math.floor((miny - self.oy) / self.tile_size)), int(math.floor((maxy - self.oy) / self.tile_size))
        missing_tiles = []
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                npz_p = self.cache_dir / f"Tile_{tx:+04d}_{ty:+04d}_walls.npz"
                if not npz_p.exists():
                    missing_tiles.append((tx, ty, npz_p))
        if not missing_tiles:
            print(f"[OSGB Walls] All {(tx1-tx0+1)*(ty1-ty0+1)} tiles already cached.", flush=True)
            return
        t0 = time.time()
        print(f"[OSGB Walls] Extracting L21 vertical walls for {len(missing_tiles)} tiles ({workers} workers)...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for ti, (tx, ty, npz_p) in enumerate(missing_tiles, 1):
                tdir = self.osgb_dir / f"Tile_{tx:+04d}_{ty:+04d}"
                if not tdir.exists():
                    np.savez_compressed(npz_p, xy=np.zeros((0, 2)), z=np.zeros((0,), np.float32), nxy=np.zeros((0, 2), np.float32), area=np.zeros((0,), np.float32))
                    continue
                leaves = sorted(tdir.glob("*_L21_*.osgb")) or sorted(tdir.glob("*_L20_*.osgb"))
                tasks = [(lf, self.cache_dir / f"_tmp_{tx}_{ty}_{lf.stem}.obj") for lf in leaves]
                parts = [r for r in ex.map(_convert_leaf_to_walls, tasks) if r is not None]
                if parts:
                    np.savez_compressed(
                        npz_p,
                        xy=np.concatenate([p[0] for p in parts], axis=0),
                        z=np.concatenate([p[1] for p in parts], axis=0),
                        nxy=np.concatenate([p[2] for p in parts], axis=0),
                        area=np.concatenate([p[3] for p in parts], axis=0),
                    )
                else:
                    np.savez_compressed(npz_p, xy=np.zeros((0, 2)), z=np.zeros((0,), np.float32), nxy=np.zeros((0, 2), np.float32), area=np.zeros((0,), np.float32))
                if ti % 5 == 0 or ti == len(missing_tiles):
                    print(f"    tile {ti:2d}/{len(missing_tiles)} done ({time.time()-t0:.1f}s)", flush=True)

    def get_walls_in_bbox(self, minx: float, miny: float, maxx: float, maxy: float) -> WallCloud:
        tx0, tx1 = int(math.floor((minx - self.ox) / self.tile_size)), int(math.floor((maxx - self.ox) / self.tile_size))
        ty0, ty1 = int(math.floor((miny - self.oy) / self.tile_size)), int(math.floor((maxy - self.oy) / self.tile_size))
        xys, zs, nxys, areas = [], [], [], []
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                key = (tx, ty)
                if key not in self._mem:
                    npz_p = self.cache_dir / f"Tile_{tx:+04d}_{ty:+04d}_walls.npz"
                    if npz_p.exists():
                        d = np.load(npz_p)
                        self._mem[key] = WallCloud(d["xy"], d["z"], d["nxy"], d["area"]) if len(d["xy"]) else None
                        d.close()
                    else:
                        self._mem[key] = None
                wc = self._mem[key]
                if wc is None:
                    continue
                m = (wc.xy[:, 0] >= minx) & (wc.xy[:, 0] <= maxx) & (wc.xy[:, 1] >= miny) & (wc.xy[:, 1] <= maxy)
                if np.any(m):
                    xys.append(wc.xy[m]); zs.append(wc.z[m]); nxys.append(wc.nxy[m]); areas.append(wc.area[m])
        if not xys:
            return WallCloud(np.zeros((0, 2)), np.zeros((0,), np.float32), np.zeros((0, 2), np.float32), np.zeros((0,), np.float32))
        return WallCloud(np.concatenate(xys), np.concatenate(zs), np.concatenate(nxys), np.concatenate(areas))


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    roi = box(611100.0, 2568750.0, 611350.0, 2568950.0)

    gt_gdf = gpd.read_file("/Users/daryl/Desktop/0825-1_gt.gpkg")
    gt_polys = [
        orient(p, 1.0)
        for g in gt_gdf.geometry if g and not g.is_empty
        for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])
        if p.geom_type == "Polygon" and p.area >= 4.0 and p.centroid.within(roi)
    ]
    raw_gdf = gpd.read_file(REPO / "outputs/full_ezsp_v81_deepseek/0825-1_ezsp_v81_deepseek_filtered.gpkg")
    draft_polys = [
        orient(g, 1.0)
        for g in raw_gdf.geometry
        if g and not g.is_empty and g.geom_type == "Polygon" and g.centroid.within(roi)
    ]
    print(f"[Input] 0825-1 Dense Mountain Village (250x200m): GT={len(gt_polys)} | Draft(DeepSeek-clean)={len(draft_polys)}", flush=True)

    z = np.load(CACHE_DIR / "ezsp_pfn8d_0825-1.npz")
    x0, y0 = float(z["x0"]), float(z["y0"])
    H, W = z["grid_idx"].shape
    fields = build_pillar_2d_fields(
        z["pil_feat"], z["pil_valid"], z["grid_idx"], x0, y0, RES_M,
        z_ground=z["z_ground"] if "z_ground" in z else None,
        z_ground_res=float(z["z_ground_res"]) if "z_ground_res" in z else 2.0,
    )
    z.close()

    # Prefetch OSGB L21 vertical walls
    wall_cache = OsgbWallCache(OSGB_DATA_DIR, SCRATCH_WALLS, OSGB_OX, OSGB_OY, OSGB_OZ, tile_size=50.0)
    wall_cache.prefetch_bbox(611095.0, 2568745.0, 611355.0, 2568955.0, workers=12)

    # Baseline metrics
    m_before = compute_signed_edge_metrics(gt_polys, draft_polys)
    ov_before = compute_overlap_area(draft_polys)
    cov = np.ones((H, W), dtype=bool)
    pb_before = eval_pb(gt_polys, draft_polys, x0, y0, H, W, 0, cov)
    print(f"\n=== BEFORE Stage 3.5 v2 (0825-1 v8.1 + DeepSeek Clean) ===", flush=True)
    print(f"  Main  (n={m_before['main']['n']}): med_signed={m_before['main']['med_signed_cm']:+.1f}cm | med_abs={m_before['main']['med_abs_cm']:.1f}cm | <=5cm: {m_before['main']['pct_5cm']}% | <=10cm: {m_before['main']['pct_10cm']}% | <=25cm: {m_before['main']['pct_25cm']}%", flush=True)
    print(f"  Small (n={m_before['small']['n']}): med_signed={m_before['small']['med_signed_cm']:+.1f}cm | med_abs={m_before['small']['med_abs_cm']:.1f}cm | <=5cm: {m_before['small']['pct_5cm']}% | <=10cm: {m_before['small']['pct_10cm']}% | <=25cm: {m_before['small']['pct_25cm']}%", flush=True)
    print(f"  IoU={pb_before['pix_iou']:.4f} | Polis={pb_before['med_polis']:.3f}m | Overlap={ov_before:.2f}m²", flush=True)

    # Run Stage 3.5 v2 (Wall-First)
    t_s = time.time()
    blocks = cluster_connected_blocks(draft_polys, touch_dist_m=1.2)
    all_poly_recs, all_edge_recs = [], []
    n_tiered = 0
    for bi, idxs in enumerate(blocks, 1):
        b_polys = [draft_polys[i] for i in idxs]
        p_recs, e_recs = refine_block_multilabel(
            b_polys, wall_cache, fields, enable_height_split=True, enable_occlusion_heal=True, corridor_m=0.50, min_step_m=2.5
        )
        if any(r["height_tier"] > 0 for r in p_recs):
            n_tiered += len({r["bldg_src_idx"] for r in p_recs if r["height_tier"] > 0})
        for r in p_recs:
            r["block_id"] = bi
        for r in e_recs:
            r["block_id"] = bi
        all_poly_recs.extend(p_recs)
        all_edge_recs.extend(e_recs)
    dt_s = time.time() - t_s

    ref_polys = [r["geometry"] for r in all_poly_recs]
    m_after = compute_signed_edge_metrics(gt_polys, ref_polys)
    ov_after = compute_overlap_area(ref_polys)
    pb_after = eval_pb(gt_polys, ref_polys, x0, y0, H, W, 0, cov)
    ev_cnt = Counter(r["evidence_source"] for r in all_edge_recs)
    fit_res = [r["wall_residual_cm"] for r in all_edge_recs if r["evidence_source"] in ("WALL_FIT", "DIRECT_WALL", "STEP_WALL_FIT")]
    healed = [r for r in all_poly_recs if r.get("healed_area_m2", 0.0) > 0.1]
    healed_tot = sum(r.get("healed_area_m2", 0.0) for r in healed)

    print(f"\n=== AFTER Stage 3.5 v2 (0825-1 OSGB Wall-First + Occlusion Healing, {dt_s:.1f}s) ===", flush=True)
    print(f"  Main  (n={m_after['main']['n']}): med_signed={m_after['main']['med_signed_cm']:+.1f}cm | med_abs={m_after['main']['med_abs_cm']:.1f}cm | <=5cm: {m_after['main']['pct_5cm']}% | <=10cm: {m_after['main']['pct_10cm']}% | <=25cm: {m_after['main']['pct_25cm']}%", flush=True)
    print(f"  Small (n={m_after['small']['n']}): med_signed={m_after['small']['med_signed_cm']:+.1f}cm | med_abs={m_after['small']['med_abs_cm']:.1f}cm | <=5cm: {m_after['small']['pct_5cm']}% | <=10cm: {m_after['small']['pct_10cm']}% | <=25cm: {m_after['small']['pct_25cm']}%", flush=True)
    print(f"  IoU={pb_after['pix_iou']:.4f} | Polis={pb_after['med_polis']:.3f}m | Overlap={ov_after:.2f}m² | Tiered={n_tiered} | Healed={len(healed)} (+{healed_tot:.1f}m²)", flush=True)
    print(f"  Edge Evidence: {dict(ev_cnt)} | Wall-Fit median residual={np.median(fit_res):.2f}cm", flush=True)

    poly_gpkg = OUT_DIR / "0825-1_stage35_osgb_polys.gpkg"
    edge_gpkg = OUT_DIR / "0825-1_stage35_osgb_edges.gpkg"
    gpd.GeoDataFrame(all_poly_recs, crs="EPSG:4543").to_file(poly_gpkg, driver="GPKG")
    gpd.GeoDataFrame(all_edge_recs, crs="EPSG:4543").to_file(edge_gpkg, driver="GPKG")

    # Visual 4-block zoom-in board (top healed + densest village clusters)
    rgb_su = np.load(DOM_NPY, mmap_mode="r")
    b_scores = []
    for bi, idxs in enumerate(blocks, 1):
        sub_p = [r for r in all_poly_recs if r["block_id"] == bi]
        h_sum = sum(r.get("healed_area_m2", 0.0) for r in sub_p)
        b_scores.append((h_sum * 10 + len(idxs) * 20, bi, [draft_polys[i] for i in idxs], h_sum))
    b_scores.sort(reverse=True)
    picks = b_scores[:4]

    fig, axes = plt.subplots(len(picks), 2, figsize=(15, 4.2 * len(picks)), dpi=140)
    if len(picks) == 1:
        axes = [axes]
    gt_tree = STRtree(gt_polys)
    ecol = {"WALL_FIT": "#00ff55", "DIRECT_WALL": "#00e5ff", "STEP_WALL_FIT": "#ff00ff", "PARTY_WALL": "#448aff", "EAVE_FALLBACK": "#ff9100"}
    for ri, (_, bi, bp, h_sum) in enumerate(picks):
        bnds = unary_union(bp).bounds
        pad = 10.0
        wx0, wy0, wx1, wy1 = bnds[0] - pad, bnds[1] - pad, bnds[2] + pad, bnds[3] + pad
        c0 = max(0, int(round((wx0 - DOM_X0) / DOM_RES)))
        c1 = min(rgb_su.shape[1], int(round((wx1 - DOM_X0) / DOM_RES)))
        r0 = max(0, int(round((wy0 - DOM_Y0) / DOM_RES)))
        r1 = min(rgb_su.shape[0], int(round((wy1 - DOM_Y0) / DOM_RES)))
        crop = np.ascontiguousarray(rgb_su[r0:r1, c0:c1][::-1])
        ext = [DOM_X0 + c0 * DOM_RES, DOM_X0 + c1 * DOM_RES, DOM_Y0 + r0 * DOM_RES, DOM_Y0 + r1 * DOM_RES]
        gt_sub = [gt_polys[int(j)] for j in gt_tree.query(box(wx0, wy0, wx1, wy1))]
        ref_sub = [r for r in all_poly_recs if r["block_id"] == bi]
        edge_sub = [r for r in all_edge_recs if r["block_id"] == bi]

        ax0, ax1 = axes[ri][0], axes[ri][1]
        ax0.imshow(crop, extent=ext)
        for g in gt_sub:
            xs, ys = g.exterior.xy; ax0.plot(xs, ys, color="#ffe600", lw=1.4, ls="--")
        for p in bp:
            xs, ys = p.exterior.xy; ax0.plot(xs, ys, color="#00e5ff", lw=1.6)
        ax0.set_xlim(wx0, wx1); ax0.set_ylim(wy0, wy1); ax0.axis("off")
        ax0.set_title(f"0825-1 Block #{bi} BEFORE (Cyan Draft vs Yellow GT)", fontsize=10, fontweight="bold")

        ax1.imshow(crop, extent=ext)
        for g in gt_sub:
            xs, ys = g.exterior.xy; ax1.plot(xs, ys, color="#ffe600", lw=1.3, ls="--")
        for r in ref_sub:
            xs, ys = r["geometry"].exterior.xy; ax1.fill(xs, ys, color="#00e676", alpha=0.16)
        for e in edge_sub:
            xs, ys = e["geometry"].xy; ax1.plot(xs, ys, color=ecol.get(e["evidence_source"], "#fff"), lw=1.9)
        ax1.set_xlim(wx0, wx1); ax1.set_ylim(wy0, wy1); ax1.axis("off")
        ax1.set_title(f"0825-1 Block #{bi} AFTER OSGB Wall-First (Healed +{h_sum:.1f}m2)", fontsize=10, fontweight="bold", color="#00695c")

    out_png = ART / "0825_stage35_osgb_wall_snap_qc.png"
    plt.suptitle(
        f"0825-1 Mountain Village OSGB Wall-First Verification (284 GT bldgs)\n"
        f"Main <=5cm: {m_before['main']['pct_5cm']}%->{m_after['main']['pct_5cm']}% | "
        f"<=10cm: {m_before['main']['pct_10cm']}%->{m_after['main']['pct_10cm']}% | "
        f"Overlap: {ov_before:.1f}m2->{ov_after:.2f}m2",
        fontsize=12.5, fontweight="bold",
    )
    plt.tight_layout(); plt.savefig(out_png, bbox_inches="tight"); plt.close(fig)

    for src in (poly_gpkg, edge_gpkg, out_png):
        dst = DESK / src.name
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(src, dst)
    print(f"\n[Saved Visual QC] {out_png}", flush=True)


if __name__ == "__main__":
    main()
