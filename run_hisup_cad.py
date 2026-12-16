#!/usr/bin/env python3
"""Entry 4: One-Click Pure-3D HiSup Building Vectorization (Classified LAS -> .gpkg / .geojson / .dxf).

Inputs ONLY a classified ASPRS LAS (2=Ground, 5=Veg, 6=Building) — ZERO RGB, ZERO DOM, ZERO DINOv3!
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import laspy
import numpy as np

from pipeline.config import OUT_ROOT, WEIGHTS_DIR
from pipeline.hisup_3d import (
    build_2ch_hag_input,
    decode_hisup_polygons,
    export_hisup_cad,
    load_hisup_model,
    predict_hisup_sliding_window,
)
from pipeline.pfn_hisup_3d import (
    IN_DIM_6D as PFN_IN_DIM_6D,
    P_MAX as PFN_P_MAX,
    RES_M as PFN_RES_M,
    TILE_PX as PFN_TILE_PX,
    build_11d_pillars,
    build_6d_hag_pillars,
    build_tin_dtm_from_ground_pts,
    decode_hisup_native,
    load_pfn_hisup_model,
    predict_pfn_hisup_sliding_window,
    rebin_11d_to_6d_hag_pillars,
)

DEFAULT_PFN_CKPT = WEIGHTS_DIR / "pfn_allpts_hisup_joint.pt"
DEFAULT_HISUP_CKPT = WEIGHTS_DIR / "hisup_2ch_hag_joint.pt"


def run_hisup_on_las(
    las_path: Path,
    out_dir: Path,
    prefix: str,
    ckpt_path: Path | None = None,
    mode: str = "pfn",
    res_m: float = PFN_RES_M,
    tile_size: int = PFN_TILE_PX,
    stride: int | None = None,
    min_area_m2: float = 0.0,
    crs: str = "EPSG:4548",
    grid_cfg: dict | None = None,
    pillar_cache: Path | None = None,
):
    t0 = time.time()
    las = laspy.read(str(las_path))
    xyz = np.stack(
        [np.asarray(las.x, np.float64), np.asarray(las.y, np.float64), np.asarray(las.z, np.float64)],
        axis=1,
    )
    cls = np.asarray(las.classification, dtype=np.uint8)
    print(f"[HiSup-CAD:{mode}] Loaded {las_path.name} ({len(xyz):,} pts, Class-6={int((cls == 6).sum()):,})", flush=True)

    if mode == "pfn":
        ckpt = ckpt_path or DEFAULT_PFN_CKPT
        model, _ = load_pfn_hisup_model(ckpt)
        if pillar_cache is not None and Path(pillar_cache).exists():
            z = np.load(pillar_cache)
            mg = cls == 2
            dtm_verts = build_tin_dtm_from_ground_pts(xyz[mg, :2], xyz[mg, 2], grid_m=2.0)
            pf_c, pv_c = z["pil_feat"], z["pil_valid"]
            if model.in_dim == PFN_IN_DIM_6D and pf_c.shape[2] == 11:
                pf_c, pv_c = rebin_11d_to_6d_hag_pillars(pf_c, pv_c)
            pb_b = dict(
                x0=float(z["x0"]), y0=float(z["y0"]), H=int(z["H"]), W=int(z["W"]),
                res_m=res_m, p_max=pf_c.shape[1],
                pil_feat=pf_c, pil_valid=pv_c,
                grid_idx=z["grid_idx"], has_pts=z["has_pts"],
                dtm_verts=dtm_verts,
            )
            print(f"[HiSup-CAD:pfn] Loaded cached {model.in_dim}D pillars ({len(pb_b['pil_feat']):,} pillars) from {Path(pillar_cache).name}", flush=True)
        elif model.in_dim == PFN_IN_DIM_6D:
            pb_b = build_6d_hag_pillars(xyz, cls, grid_cfg=grid_cfg, res_m=res_m)
        else:
            pb_b = build_11d_pillars(xyz, cls, grid_cfg=grid_cfg, res_m=res_m)
        pb, pp, pj, pa = predict_pfn_hisup_sliding_window(pb_b, model, tile_px=tile_size, stride=stride)
        polys, _ = decode_hisup_native(
            pb, pp, pj, pa,
            x0=pb_b["x0"], y0=pb_b["y0"], res_m=res_m, min_area_m2=min_area_m2,
        )
        p_gpkg, gdf = export_hisup_cad(polys, xyz, cls, pb_b["dtm_verts"], out_dir, prefix=prefix, crs=crs)
        print(f"[HiSup-CAD:pfn] ALL DONE in {time.time()-t0:.1f}s -> {p_gpkg}", flush=True)
        return p_gpkg, gdf, dict(pb=pb, pp=pp, pj=pj, pa=pa, inp=pb_b)

    ckpt = ckpt_path or DEFAULT_HISUP_CKPT
    inp = build_2ch_hag_input(xyz, cls, grid_cfg=grid_cfg, res_m=res_m)
    model, _ = load_hisup_model(ckpt)
    pb, pp, pj = predict_hisup_sliding_window(
        inp["x2"], inp["has_pts"], model, tile_size=tile_size, stride=stride or (tile_size // 2)
    )
    polys, _ = decode_hisup_polygons(
        pb, pp, pj,
        x0=inp["grid_cfg"]["X0"],
        y0=inp["grid_cfg"]["Y0"],
        res_m=res_m,
        min_area_m2=min_area_m2,
    )
    p_gpkg, gdf = export_hisup_cad(polys, xyz, cls, inp["dtm_verts"], out_dir, prefix=prefix, crs=crs)
    print(f"[HiSup-CAD:2ch] ALL DONE in {time.time()-t0:.1f}s -> {p_gpkg}", flush=True)
    return p_gpkg, gdf, dict(pb=pb, pp=pp, pj=pj, inp=inp)


def main():
    ap = argparse.ArgumentParser(description="Pure-3D PFN + Native HiSup Vectorization (Classified LAS -> GPKG/GeoJSON/DXF)")
    ap.add_argument("--las", type=Path, required=True, help="Classified ASPRS LAS (2=Ground, 5=Veg, 6=Building)")
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT / "hisup_cad", help="Output directory")
    ap.add_argument("--prefix", type=str, default="hisup_cad", help="Output filename prefix")
    ap.add_argument("--mode", choices=("pfn", "2ch"), default="pfn", help="Vectorization backbone (default: pfn = 11D 3D PointPillars + Native HiSup)")
    ap.add_argument("--ckpt", type=Path, default=None, help="Model checkpoint path (defaults per --mode)")
    ap.add_argument("--res-m", type=float, default=PFN_RES_M, help="Pillar/grid resolution in meters (default 0.20)")
    ap.add_argument("--tile-size", type=int, default=PFN_TILE_PX, help="Sliding-window tile size in pixels (default 320)")
    ap.add_argument("--stride", type=int, default=None, help="Sliding-window stride in pixels (default: 50% overlap)")
    ap.add_argument("--min-area-m2", type=float, default=0.0, help="Optional minimum building polygon area in m^2 (default 0 = no business cutoff)")
    ap.add_argument("--crs", type=str, default="EPSG:4548", help="Output GIS CRS")
    ap.add_argument("--pillar-cache", type=Path, default=None, help="Optional cached 11D pillars .npz to skip full-cloud PCA rebuild")
    args = ap.parse_args()

    run_hisup_on_las(
        las_path=args.las,
        out_dir=args.out_dir,
        prefix=args.prefix,
        ckpt_path=args.ckpt,
        mode=args.mode,
        res_m=args.res_m,
        tile_size=args.tile_size,
        stride=args.stride,
        min_area_m2=args.min_area_m2,
        crs=args.crs,
        pillar_cache=args.pillar_cache,
    )


if __name__ == "__main__":
    main()
