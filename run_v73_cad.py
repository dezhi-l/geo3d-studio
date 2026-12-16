#!/usr/bin/env python3
"""One-Click Production Entrypoint: v7.3 Dual-Field CAD + S2Bench Phase 2 (Z_roof + Eave).

Pipeline:
  1. 3D PointPillars (6D HAG bands + SPT softprobs) + optional 0.10m DOM RGB & DINOv3 PCA
  2. DualFieldFPNNet sliding-window inference -> (Body, InnerDist)
  3. v7.3 Outer-First Watershed + Saddle-Merge (0.35) + Low-Height (1.8m) + Tree-FP Guard
  4. S2Bench Phase 2 Closed-Loop Validate + Surgical Refine (Z_roof single-plane/step + 1.0m eave erosion)
  5. Export CAD Deliverables (.gpkg, optional .geojson/.dxf, per-building validate .csv & summary .json)

Examples:
  # Run both benchmark scenes (0825-1 + City) with default release weights:
  python run_v73_cad.py --scene both

  # Run a single preset scene with DXF export:
  python run_v73_cad.py --scene 0825-1 --export-dxf

  # Run on any custom scene:
  python run_v73_cad.py --pfn-npz /path/pfn6d.npz --las /path/cloud.las --out-dir /path/out --prefix my_site
"""
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import geopandas as gpd
import laspy
import numpy as np
import torch
from shapely.geometry import Polygon

from pipeline.cad_refine_loop import refine_flagged_buildings_loop, refine_topology_pure_geometry
from pipeline.cad_validate import validate_cad_buildings
from pipeline.cgal_regularize import decode_hysteresis_cgal
from pipeline.config import CACHE_DIR, OUT_ROOT, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import (
    decode_body_innerdist_watershed,
    filter_tree_fp_polygons,
    load_dual_field_model,
)
from pipeline.pfn_hisup_3d import RES_M, filter_low_height_polygons, get_tile_pillars

DEFAULT_V73_CKPT = WEIGHTS_DIR / "v75_slim_convnext_joint.pt"
DEFAULT_RELEASE_OUT = OUT_ROOT / "v75_convnext_cgal_release"

SCENE_PRESETS: dict[str, dict[str, Any]] = {
    "0825-1": {
        "pfn_npz": CACHE_DIR / "pfn6d_hag_softprob_0825-1.npz",
        "rgb_npy": WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy",
        "las": WORKSPACE_ROOT / "deliverables_modelA_1to500/0825-1/0825_full_modelA_0p25m.las",
        "crs": "EPSG:4543",
    },
    "city": {
        "pfn_npz": CACHE_DIR / "pfn6d_hag_softprob_city.npz",
        "rgb_npy": WORKSPACE_ROOT / "obj_feat_0p1m/rgb_0p1m.npy",
        "las": WORKSPACE_ROOT / "deliverables_modelA_1to500/city/city_full_modelA_0p25m.las",
        "crs": "EPSG:4548",
    },
}


def select_device(device_arg: str = "auto") -> torch.device:
    if device_arg != "auto":
        return torch.device(device_arg)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_pfn6d_maps(npz_path: Path | str) -> dict[str, Any]:
    """Load cached 6D HAG PointPillars archive and derive `(max_hag, p_bldg_map, p_veg_map)`."""
    z = np.load(npz_path)
    H, W = int(z["H"]), int(z["W"])
    x0, y0 = float(z["x0"]), float(z["y0"])
    pil_feat = np.asarray(z["pil_feat"], dtype=np.float32)    # (N_p, K, 6)
    pil_valid = np.asarray(z["pil_valid"], dtype=np.float32)  # (N_p, K)
    grid_idx = np.asarray(z["grid_idx"], dtype=np.int32)      # (H, W)
    has_pts = np.asarray(z["has_pts"], dtype=bool)            # (H, W)
    z.close()

    # 6D channel layout: [log1p(HAG)/4, |nz|, planarity, scattering, p_bldg, p_veg]
    valid_b = pil_valid > 0
    hag_pts = np.where(valid_b, np.expm1(np.clip(pil_feat[:, :, 0], 0.0, 4.0) * 4.0), -1.0)
    p_max_hag = np.maximum(hag_pts.max(axis=1), 0.0).astype(np.float32)

    denom = np.maximum(valid_b.sum(axis=1).astype(np.float32), 1.0)
    p_pb = ((pil_feat[:, :, 4] * valid_b).sum(axis=1) / denom).astype(np.float32)
    p_pv = ((pil_feat[:, :, 5] * valid_b).sum(axis=1) / denom).astype(np.float32)

    max_hag = np.zeros((H, W), dtype=np.float32)
    p_bldg_map = np.zeros((H, W), dtype=np.float32)
    p_veg_map = np.zeros((H, W), dtype=np.float32)
    m = has_pts & (grid_idx >= 0)
    idx = grid_idx[m]
    max_hag[m] = p_max_hag[idx]
    p_bldg_map[m] = p_pb[idx]
    p_veg_map[m] = p_pv[idx]

    return {
        "H": H,
        "W": W,
        "x0": x0,
        "y0": y0,
        "pil_feat": pil_feat,
        "pil_valid": pil_valid,
        "grid_idx": grid_idx,
        "has_pts": has_pts,
        "max_hag": max_hag,
        "p_bldg_map": p_bldg_map,
        "p_veg_map": p_veg_map,
    }


def rasterize_z_roof_from_las(
    las_path: Path | str,
    H: int,
    W: int,
    x0: float,
    y0: float,
    res_m: float = RES_M,
) -> np.ndarray:
    """Rasterize per-pixel maximum absolute elevation `Z_roof` from a LAS/LAZ point cloud."""
    las = laspy.read(str(las_path))
    xs = np.asarray(las.x, dtype=np.float64)
    ys = np.asarray(las.y, dtype=np.float64)
    zs = np.asarray(las.z, dtype=np.float32)
    gx = np.floor((xs - x0) / res_m).astype(np.int32)
    gy = np.floor((ys - y0) / res_m).astype(np.int32)
    m = (gx >= 0) & (gx < W) & (gy >= 0) & (gy < H)
    z_map = np.full((H, W), -1e9, dtype=np.float32)
    np.maximum.at(z_map, (gy[m], gx[m]), zs[m])
    z_map[z_map < -1e8] = np.nan
    return z_map


def predict_dual_field_sliding_window(
    model: torch.nn.Module,
    pfn_data: dict[str, Any],
    rgb_hi: np.ndarray | None = None,
    dino_pca: np.ndarray | None = None,
    win: int = 512,
    stride: int = 384,
    device: torch.device | str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Run Hanning-blended sliding-window DualFieldFPNNet inference over the full scene."""
    dev = torch.device(device)
    H, W = int(pfn_data["H"]), int(pfn_data["W"])
    win_h = min(win, (H // 8) * 8)
    win_w = min(win, (W // 8) * 8)
    if win_h < 8 or win_w < 8:
        return np.zeros((H, W), np.float32), np.zeros((H, W), np.float32)

    wy = np.hanning(win_h).astype(np.float32) + 0.05
    wx = np.hanning(win_w).astype(np.float32) + 0.05
    w2d = np.outer(wy, wx)

    ys = list(range(0, max(1, H - win_h + 1), stride))
    ly = ((H - win_h) // 8) * 8
    if ys[-1] != ly and ly >= 0:
        ys.append(ly)
    xs = list(range(0, max(1, W - win_w + 1), stride))
    lx = ((W - win_w) // 8) * 8
    if xs[-1] != lx and lx >= 0:
        xs.append(lx)

    acc_b = np.zeros((H, W), dtype=np.float32)
    acc_d = np.zeros((H, W), dtype=np.float32)
    acc_w = np.zeros((H, W), dtype=np.float32)

    use_rgb = rgb_hi is not None
    use_dino = dino_pca is not None and getattr(model, "dino_proj", None) is not None
    model.eval()
    with torch.inference_mode():
        for r0 in ys:
            for c0 in xs:
                if int((pfn_data["grid_idx"][r0 : r0 + win_h, c0 : c0 + win_w] >= 0).sum()) < 20:
                    continue
                pf, pv, occ = get_tile_pillars(
                    pfn_data["pil_feat"], pfn_data["pil_valid"], pfn_data["grid_idx"], r0, c0, win_h, win_w
                )
                if len(occ) < 20:
                    continue
                fb = model.encode_bev(
                    torch.from_numpy(pf).to(dev),
                    torch.from_numpy(pv).to(dev),
                    torch.from_numpy(occ).to(dev),
                    win_h,
                    win_w,
                )
                rgb_t = None
                dino_t = None
                if use_rgb:
                    rc = np.asarray(
                        rgb_hi[2 * r0 : 2 * (r0 + win_h), 2 * c0 : 2 * (c0 + win_w)], dtype=np.float32
                    ) / 255.0
                    rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(dev)
                if use_dino:
                    dc = np.asarray(
                        dino_pca[:, r0 // 8 : (r0 + win_h) // 8, c0 // 8 : (c0 + win_w) // 8], dtype=np.float32
                    )
                    dino_t = torch.from_numpy(dc).unsqueeze(0).to(dev)
                out = model.forward_multimodal(
                    fb, rgb_hi=rgb_t, dino_lr=dino_t, drop_dom=(rgb_t is None and dino_t is None)
                )

                acc_b[r0 : r0 + win_h, c0 : c0 + win_w] += torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy() * w2d
                acc_d[r0 : r0 + win_h, c0 : c0 + win_w] += torch.sigmoid(out["dist_logit"][0, 0]).cpu().numpy() * w2d
                acc_w[r0 : r0 + win_h, c0 : c0 + win_w] += w2d

    body_prob = acc_b / np.maximum(acc_w, 1e-6)
    dist_prob = acc_d / np.maximum(acc_w, 1e-6)
    return body_prob, dist_prob


def export_v73_deliverables(
    polys: list[Polygon],
    val_rows: list[dict[str, Any]],
    out_dir: Path,
    prefix: str,
    crs: str = "EPSG:4548",
    export_geojson: bool = False,
    export_dxf: bool = False,
) -> dict[str, Path]:
    """Export final `.gpkg` (with per-building QC attributes), validate `.csv`, and optional `.geojson`/`.dxf`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for i, poly in enumerate(polys):
        vr = val_rows[i] if i < len(val_rows) else {}
        records.append(
            {
                "id": i,
                "area_m2": round(float(poly.area), 2),
                "n_verts": int(vr.get("n_verts", max(0, len(poly.exterior.coords) - 1))),
                "val_status": str(vr.get("val_status", "PASS")),
                "fail_reasons": str(vr.get("fail_reasons", "")),
                "risk_score": round(float(vr.get("risk_score", 0.0)), 3),
                "edge_lidar_res_m": round(float(vr.get("edge_lidar_res_m", 0.0)), 3),
                "hag_bimodal_gap_m": round(float(vr.get("hag_bimodal_gap_m", 0.0)), 3),
                "topo_overlap_m2": round(float(vr.get("topo_overlap_m2", 0.0)), 3),
                "non_ortho_deg": round(float(vr.get("non_ortho_deg", 0.0)), 2),
            }
        )

    gdf = gpd.GeoDataFrame(records, geometry=polys, crs=crs)
    p_gpkg = out_dir / f"{prefix}_v73_cad.gpkg"
    gdf.to_file(p_gpkg, driver="GPKG")
    paths: dict[str, Path] = {"gpkg": p_gpkg}

    p_csv = out_dir / f"{prefix}_v73_validate_report.csv"
    if records:
        with p_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
            writer.writeheader()
            writer.writerows(records)
    paths["validate_csv"] = p_csv

    if export_geojson:
        p_gj = out_dir / f"{prefix}_v73_cad.geojson"
        gdf.to_file(p_gj, driver="GeoJSON")
        paths["geojson"] = p_gj

    if export_dxf:
        import ezdxf

        doc = ezdxf.new("R2010")
        msp = doc.modelspace()
        doc.layers.add("BUILDING_OUTLINE", color=3)
        for poly in polys:
            pts = list(poly.exterior.coords)
            if len(pts) >= 4:
                msp.add_lwpolyline(pts, close=True, dxfattribs={"layer": "BUILDING_OUTLINE"})
            for hole in poly.interiors:
                hpts = list(hole.coords)
                if len(hpts) >= 4:
                    msp.add_lwpolyline(hpts, close=True, dxfattribs={"layer": "BUILDING_OUTLINE"})
        p_dxf = out_dir / f"{prefix}_v73_cad.dxf"
        doc.saveas(str(p_dxf))
        paths["dxf"] = p_dxf

    return paths


def run_v73_cad_inference(
    pfn_npz: Path,
    out_dir: Path,
    prefix: str,
    ckpt_path: Path = DEFAULT_V73_CKPT,
    rgb_npy: Path | None = None,
    dino_npz: Path | None = None,
    dino_key: str | None = None,
    las_path: Path | None = None,
    res_m: float = RES_M,
    crs: str = "EPSG:4548",
    use_dom: bool = True,
    phase2_mode: str = "topo",
    saddle_thresh: float | None = None,
    enable_legacy_guards: bool = False,
    use_cgal: bool = True,
    export_geojson: bool = False,
    export_dxf: bool = False,
    device: str = "auto",
) -> tuple[dict[str, Path], dict[str, Any]]:
    """Run the v7.3 Dual-Field CAD + Slim Pure-Geometry Phase 2 pipeline on one scene."""
    t_total = time.time()
    dev = select_device(device)
    print(f"[v7.3-CAD] Scene={prefix} | dev={dev} | ckpt={ckpt_path.name}", flush=True)

    pfn_data = load_pfn6d_maps(pfn_npz)
    H, W, x0, y0 = pfn_data["H"], pfn_data["W"], pfn_data["x0"], pfn_data["y0"]

    model, _ = load_dual_field_model(ckpt_path, device=dev)
    needs_dino = getattr(model, "dino_proj", None) is not None

    rgb_hi = None
    dino_pca = None
    if use_dom and rgb_npy is not None and Path(rgb_npy).exists():
        rgb_hi = np.load(rgb_npy, mmap_mode="r")
        if needs_dino and dino_npz is not None and Path(dino_npz).exists():
            dz = np.load(dino_npz)
            k = dino_key if dino_key and dino_key in dz.files else dz.files[0]
            dino_pca = np.asarray(dz[k], dtype=np.float32)
            dz.close()
            print(f"  [Inputs] 3D PFN6D ({H}x{W}) + 0.10m RGB {rgb_hi.shape} + legacy DINOv3 {dino_pca.shape}", flush=True)
        else:
            print(f"  [Inputs] 3D PFN6D ({H}x{W}) + 0.10m RGB {rgb_hi.shape} (ZERO DINOv3!)", flush=True)
    else:
        print(f"  [Inputs] Pure-3D mode: PFN6D ({H}x{W})", flush=True)

    t_inf = time.time()
    body_prob, dist_prob = predict_dual_field_sliding_window(
        model, pfn_data, rgb_hi=rgb_hi, dino_pca=dino_pca, device=dev
    )
    dt_inf = time.time() - t_inf

    # Decode: v7.5 Hysteresis + Official CGAL Shape_regularization::Contours + Micro-Step Absorber + Zero-Overlap
    t_dec = time.time()
    if use_cgal:
        polys_v73 = decode_hysteresis_cgal(
            body_prob, dist_prob, x0=x0, y0=y0, res_m=res_m,
            hi_thresh=0.45, lo_thresh=0.15, dist_thresh=0.50, saddle_thresh=saddle_thresh,
        )
    else:
        polys_v73 = decode_body_innerdist_watershed(
            body_prob, dist_prob, x0=x0, y0=y0, res_m=res_m, outer_first=True, saddle_thresh=saddle_thresh
        )
    if enable_legacy_guards:
        polys_v73 = filter_low_height_polygons(polys_v73, pfn_data["max_hag"], x0, y0, res_m=res_m, min_hag_m=1.8)
        polys_v73 = filter_tree_fp_polygons(
            polys_v73, pfn_data["p_bldg_map"], pfn_data["p_veg_map"], x0, y0, res_m=res_m, max_pb=0.18, min_pv=0.55
        )
    dt_dec = time.time() - t_dec

    z_roof = None
    if phase2_mode == "full" and las_path is not None and Path(las_path).exists():
        t_las = time.time()
        z_roof = rasterize_z_roof_from_las(las_path, H, W, x0, y0, res_m=res_m)
        print(f"  [Z_roof] Rasterized from {Path(las_path).name} in {time.time()-t_las:.2f}s", flush=True)

    t_p2 = time.time()
    if use_cgal and phase2_mode == "topo":
        final_polys = polys_v73
        p2_stats = {"mode": "cgal_topo", "n_out": len(final_polys)}
    elif phase2_mode == "topo":
        final_polys, p2_stats = refine_topology_pure_geometry(polys_v73, res_m=res_m)
    elif phase2_mode == "full":
        final_polys, p2_stats = refine_flagged_buildings_loop(
            polys_v73, pfn_data["max_hag"], x0, y0, res_m=res_m, z_roof_map=z_roof
        )
    else:
        final_polys = polys_v73
        p2_stats = {"mode": "none", "skipped": True}
    val_rows = validate_cad_buildings(final_polys, pfn_data["max_hag"], x0, y0, res_m=res_m, z_roof_map=z_roof)
    dt_p2 = time.time() - t_p2

    paths = export_v73_deliverables(
        final_polys,
        val_rows,
        out_dir=out_dir,
        prefix=prefix,
        crs=crs,
        export_geojson=export_geojson,
        export_dxf=export_dxf,
    )

    summary = {
        "release": "v7.5-convnext-cgal-release",
        "scene": prefix,
        "phase2_mode": phase2_mode,
        "n_v73_decoded": len(polys_v73),
        "n_final": len(final_polys),
        "n_flagged": sum(1 for r in val_rows if r["val_status"] == "FLAG"),
        "n_overlaps": sum(1 for r in val_rows if "TOPO_OVERLAP" in r["fail_reasons"]),
        "n_bimodal": sum(1 for r in val_rows if "HAG_BIMODAL_MERGE" in r["fail_reasons"]),
        "risk_score_sum": round(sum(float(r["risk_score"]) for r in val_rows), 2),
        "use_rgb": bool(rgb_hi is not None),
        "use_dino": bool(dino_pca is not None),
        "use_z_roof": bool(z_roof is not None),
        "phase2_stats": p2_stats,
        "timing_sec": {
            "infer": round(dt_inf, 2),
            "decode_v73": round(dt_dec, 2),
            "phase2_refine_validate": round(dt_p2, 2),
            "total": round(time.time() - t_total, 2),
        },
        "outputs": {k: str(v) for k, v in paths.items()},
    }
    p_json = out_dir / f"{prefix}_v73_summary.json"
    p_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["summary_json"] = p_json

    print(
        f"[v7.3-CAD] DONE {prefix} in {summary['timing_sec']['total']:.1f}s | "
        f"polys={summary['n_final']} overlaps={summary['n_overlaps']} "
        f"bimodal={summary['n_bimodal']} risk={summary['risk_score_sum']} -> {paths['gpkg']}",
        flush=True,
    )
    return paths, summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="One-Click v7.3 Dual-Field CAD + S2Bench Phase 2 (Z_roof + Eave) Inference"
    )
    ap.add_argument("--scene", choices=("0825-1", "city", "both"), default=None, help="Built-in benchmark scene preset")
    ap.add_argument("--pfn-npz", type=Path, default=None, help="Custom 6D HAG PointPillars .npz archive")
    ap.add_argument("--rgb-npy", type=Path, default=None, help="Optional 0.10m DOM RGB .npy")
    ap.add_argument("--dino-npz", type=Path, default=None, help="Optional DINOv3 PCA .npz")
    ap.add_argument("--dino-key", type=str, default=None, help="Array key inside --dino-npz")
    ap.add_argument("--las", type=Path, default=None, help="Optional LAS/LAZ cloud for absolute Z_roof plane-step guard")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_V73_CKPT, help="DualFieldFPNNet checkpoint path")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_RELEASE_OUT, help="Output directory")
    ap.add_argument("--prefix", type=str, default=None, help="Output filename prefix (defaults to scene name)")
    ap.add_argument("--crs", type=str, default="EPSG:4548", help="Output GIS CRS")
    ap.add_argument("--no-dom", action="store_true", help="Run in pure-3D mode (skip RGB/DINOv3 fusion)")
    ap.add_argument(
        "--phase2-mode",
        choices=("topo", "full", "none"),
        default="topo",
        help="Phase 2 cleanup mode: topo (default, pure-geometry despike+zero-overlap, 0 physical thresholds), full (legacy Z_roof+bimodal), or none",
    )
    ap.add_argument(
        "--saddle-thresh",
        type=float,
        default=-1.0,
        help="Optional watershed saddle-merge threshold (default -1 = disabled for pure 0.50/0.50)",
    )
    ap.add_argument(
        "--enable-legacy-guards",
        action="store_true",
        help="Enable legacy HAG>=1.8m and TreeGuard post-filters (disabled by default in v7.5-Slim)",
    )
    ap.add_argument("--export-geojson", action="store_true", help="Also export .geojson")
    ap.add_argument("--export-dxf", action="store_true", help="Also export CAD .dxf")
    ap.add_argument("--device", type=str, default="auto", help="Compute device: auto / mps / cuda / cpu")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    sad = None if args.saddle_thresh is not None and args.saddle_thresh < 0 else args.saddle_thresh
    if args.scene is not None:
        targets = ["0825-1", "city"] if args.scene == "both" else [args.scene]
        for sc_name in targets:
            cfg = SCENE_PRESETS[sc_name]
            run_v73_cad_inference(
                pfn_npz=cfg["pfn_npz"],
                out_dir=args.out_dir / sc_name,
                prefix=args.prefix or sc_name,
                ckpt_path=args.ckpt,
                rgb_npy=None if args.no_dom else cfg["rgb_npy"],
                dino_npz=args.dino_npz,
                dino_key=args.dino_key,
                las_path=args.las or (cfg["las"] if args.phase2_mode == "full" else None),
                crs=args.crs if args.crs != "EPSG:4548" else cfg["crs"],
                use_dom=not args.no_dom,
                phase2_mode=args.phase2_mode,
                saddle_thresh=sad,
                enable_legacy_guards=args.enable_legacy_guards,
                export_geojson=args.export_geojson,
                export_dxf=args.export_dxf,
                device=args.device,
            )
        return 0

    if args.pfn_npz is None:
        raise SystemExit("Error: specify either --scene {0825-1,city,both} or --pfn-npz <path>.")

    run_v73_cad_inference(
        pfn_npz=args.pfn_npz,
        out_dir=args.out_dir,
        prefix=args.prefix or args.pfn_npz.stem,
        ckpt_path=args.ckpt,
        rgb_npy=None if args.no_dom else args.rgb_npy,
        dino_npz=None if args.no_dom else args.dino_npz,
        dino_key=args.dino_key,
        las_path=args.las,
        crs=args.crs,
        use_dom=not args.no_dom,
        phase2_mode=args.phase2_mode,
        saddle_thresh=sad,
        enable_legacy_guards=args.enable_legacy_guards,
        export_geojson=args.export_geojson,
        export_dxf=args.export_dxf,
        device=args.device,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
