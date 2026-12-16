#!/usr/bin/env python3
"""Reusable v8.0 PhyGeo-Arrange Evaluation & Stage-by-Stage Diagnostic Script (`scripts/eval_v80_phygeo_0825.py`).

Supports:
  - Running 1x or 4x Flip TTA inference on `0825-1` (with optional `.npz` probability cache for instant decoder tuning);
  - Stage-by-stage audit (`S4_raw` -> `S4_afm` -> `S5_split` -> `S6_cgal` -> `S7_mincut` -> `S8_final`);
  - Side-by-side comparison vs `decode_hysteresis_cgal` on the exact same probability maps;
  - Detailed 90m Red-Roof Factory integrity check + optional Desktop GPKG export (`EPSG:4543`).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from pipeline.cad_refine_loop import tool_resolve_overlaps
from pipeline.cgal_regularize import decode_hysteresis_cgal, regularize_polygons_cgal
from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.dual_field_fpn import _extract_outer_block_polygon
from pipeline.pfn_hisup_3d import RES_M, filter_nested_polygons_p2, get_tile_pillars
from pipeline.phygeo_net import build_or_load_8d_signed_normal_pillars, flip_8d_pillars, load_phygeo_model
from pipeline.planar_arrange import (
    _clean_poly,
    decode_planar_arrangement_cad,
    heal_block_via_planar_arrangement,
    partition_block_by_straight_arrangement_cuts,
)
from scripts.train_v75_slim import SPLIT_M, eval_pb


def infer_or_load_maps(
    ckpt_path: Path,
    p8: dict,
    rgb_hi: np.ndarray,
    tta: bool = True,
    cache_npz: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    if cache_npz is not None and cache_npz.exists():
        t0 = time.time()
        z = np.load(cache_npz)
        bm = z["bm"].astype(np.float32)
        dm = z["dm"].astype(np.float32)
        sm = z["sm"].astype(np.float32)
        am = z["am"].astype(np.float32)
        z.close()
        return bm, dm, sm, am, time.time() - t0

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model, _ = load_phygeo_model(ckpt_path, device=dev)
    H, W = int(p8["H"]), int(p8["W"])
    pil_feat, pil_valid, grid_idx = p8["pil_feat"], p8["pil_valid"], p8["grid_idx"]
    s = int(model.out_scale)
    Ho, Wo = H * s, W * s
    win, stride = 512, 384
    wino = win * s
    wy = np.hanning(wino).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)
    ys = list(range(0, max(1, H - win + 1), stride))
    if ys[-1] != ((H - win) // 8) * 8:
        ys.append(((H - win) // 8) * 8)
    xs = list(range(0, max(1, W - win + 1), stride))
    if xs[-1] != ((W - win) // 8) * 8:
        xs.append(((W - win) // 8) * 8)

    t0 = time.time()
    flips = [(False, False), (True, False), (False, True), (True, True)] if tta else [(False, False)]
    acc_b = np.zeros((Ho, Wo), np.float32)
    acc_d = np.zeros((Ho, Wo), np.float32)
    acc_s = np.zeros((Ho, Wo), np.float32)
    acc_a = np.zeros((2, Ho, Wo), np.float32)
    acc_w = np.zeros((Ho, Wo), np.float32)
    with torch.inference_mode():
        for r0 in ys:
            for c0 in xs:
                if int((grid_idx[r0 : r0 + win, c0 : c0 + win] >= 0).sum()) < 20:
                    continue
                pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, r0, c0, win, win)
                if len(occ) < 20:
                    continue
                rc_base = np.asarray(rgb_hi[2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)], np.float32) / 255.0
                bp_sum = np.zeros((wino, wino), np.float32)
                dp_sum = np.zeros((wino, wino), np.float32)
                sp_sum = np.zeros((wino, wino), np.float32)
                ap_sum = np.zeros((2, wino, wino), np.float32)
                for fl_h, fl_v in flips:
                    pf_f, occ_f = flip_8d_pillars(pf, occ, win, win, fl_h=fl_h, fl_v=fl_v)
                    rc_f = rc_base
                    if fl_h:
                        rc_f = rc_f[:, ::-1, :]
                    if fl_v:
                        rc_f = rc_f[::-1, :, :]
                    rgb_t = torch.from_numpy(rc_f.copy()).permute(2, 0, 1).unsqueeze(0).to(dev)
                    fb = model.encode_bev(
                        torch.from_numpy(pf_f).to(dev),
                        torch.from_numpy(pv).to(dev),
                        torch.from_numpy(occ_f).to(dev),
                        win,
                        win,
                    )
                    out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=False, return_ff=False)
                    bp = torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy()
                    dp = torch.sigmoid(out["dist_logit"][0, 0]).cpu().numpy()
                    sp = torch.sigmoid(out["seam_logit"][0, 0]).cpu().numpy()
                    ap = out["afm_pred"][0].cpu().numpy()
                    if fl_v:
                        bp, dp, sp = bp[::-1, :], dp[::-1, :], sp[::-1, :]
                        ap = ap[:, ::-1, :].copy()
                        ap[1] = -ap[1]
                    if fl_h:
                        bp, dp, sp = bp[:, ::-1], dp[:, ::-1], sp[:, ::-1]
                        ap = ap[:, :, ::-1].copy()
                        ap[0] = -ap[0]
                    bp_sum += bp
                    dp_sum += dp
                    sp_sum += sp
                    ap_sum += ap
                nf = float(len(flips))
                r0o, c0o = r0 * s, c0 * s
                acc_b[r0o : r0o + wino, c0o : c0o + wino] += (bp_sum / nf) * w2d
                acc_d[r0o : r0o + wino, c0o : c0o + wino] += (dp_sum / nf) * w2d
                acc_s[r0o : r0o + wino, c0o : c0o + wino] += (sp_sum / nf) * w2d
                acc_a[:, r0o : r0o + wino, c0o : c0o + wino] += (ap_sum / nf) * w2d[None, :, :]
                acc_w[r0o : r0o + wino, c0o : c0o + wino] += w2d
    denom = np.maximum(acc_w, 1e-6)
    bm, dm, sm, am = acc_b / denom, acc_d / denom, acc_s / denom, acc_a / denom[None, :, :]
    dt = time.time() - t0
    if cache_npz is not None:
        cache_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_npz,
            bm=bm.astype(np.float16),
            dm=dm.astype(np.float16),
            sm=sm.astype(np.float16),
            am=am.astype(np.float16),
        )
    return bm, dm, sm, am, dt


def report_stage(label: str, plist: list[Polygon], gt_polys: list[Polygon], gt_bv: list[Polygon], fac_gt: Polygon, x0: float, y0: float, H: int, W: int, split_c: int, surv: np.ndarray) -> None:
    mbv = eval_pb(gt_bv, [p for p in plist if p.centroid.x >= SPLIT_M], x0, y0, H, W, split_c, surv)
    mfl = eval_pb(gt_polys, plist, x0, y0, H, W, 0, surv)
    area_tot = sum(p.area for p in plist)
    nv = [len(p.exterior.coords) - 1 for p in plist]
    fac_pcs = [p for p in plist if p.intersects(fac_gt) and p.intersection(fac_gt).area > 10.0]
    fac_str = (
        f"{len(fac_pcs)}pcs(" + "+".join(f"{p.area:.0f}" for p in sorted(fac_pcs, key=lambda g: -g.area)) + ")"
        if fac_pcs
        else "0pcs"
    )
    print(
        f"  {label:28s} | Area={area_tot:7.0f}m2 | BV: iou={mbv['pix_iou']:.4f} P={mbv['pix_p']:.4f} R={mbv['pix_r']:.4f} 1to1={mbv['n_1to1']:3d} mrg={mbv['n_merged']:2d} fn={mbv['n_fn']:2d} polis={mbv['med_polis']:.3f} | "
        f"FULL: iou={mfl['pix_iou']:.4f} P={mfl['pix_p']:.4f} R={mfl['pix_r']:.4f} 1to1={mfl['n_1to1']:3d} mrg={mfl['n_merged']:3d} spl={mfl['n_split']:2d} fn={mfl['n_fn']:2d} fp={mfl['n_fp']:2d} polis={mfl['med_polis']:.3f} >=10v={sum(v>=10 for v in nv):2d} | Fac={fac_str}",
        flush=True,
    )


def run_stage_audit(
    bm: np.ndarray,
    dm: np.ndarray,
    sm: np.ndarray,
    am: np.ndarray | None,
    x0: float,
    y0: float,
    res_m: float,
    gt_polys: list[Polygon],
    gt_bv: list[Polygon],
    fac_gt: Polygon,
    H: int,
    W: int,
    split_c: int,
    surv: np.ndarray,
    hi_thresh: float = 0.45,
    lo_thresh: float = 0.15,
    use_afm: bool = True,
) -> list[Polygon]:
    Ho, Wo = bm.shape
    min_fg_px = max(4, int(round(0.25 / (res_m * res_m))))
    min_rescue_px = max(4, int(round(0.48 / (res_m * res_m))))
    fg_hi = bm >= hi_thresh
    work_prob = bm
    if lo_thresh is not None and lo_thresh < hi_thresh:
        fg_lo = bm >= lo_thresh
        n_lo, cc_lo, st_lo, _ = cv2.connectedComponentsWithStats(fg_lo.astype(np.uint8), connectivity=8)
        rescued = np.zeros((Ho, Wo), dtype=bool)
        for cid in range(1, n_lo):
            if int(st_lo[cid, cv2.CC_STAT_AREA]) < min_rescue_px:
                continue
            bx, by = int(st_lo[cid, cv2.CC_STAT_LEFT]), int(st_lo[cid, cv2.CC_STAT_TOP])
            bw, bh = int(st_lo[cid, cv2.CC_STAT_WIDTH]), int(st_lo[cid, cv2.CC_STAT_HEIGHT])
            sub_c = cc_lo[by : by + bh, bx : bx + bw] == cid
            if not np.any(fg_hi[by : by + bh, bx : bx + bw] & sub_c):
                rescued[by : by + bh, bx : bx + bw] |= sub_c
        if np.any(rescued):
            fg = fg_hi | rescued
            work_prob = np.where(rescued, np.maximum(bm, hi_thresh + 0.10), bm)
        else:
            fg = fg_hi
    else:
        fg = fg_hi

    n_fg, fg_cc, fg_stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    kern = np.ones((3, 3), np.uint8)
    pad_px = max(6, int(round(1.00 / res_m)))

    s4_raw: list[Polygon] = []
    block_records = []
    for fid in range(1, n_fg):
        if int(fg_stats[fid, cv2.CC_STAT_AREA]) < min_fg_px:
            continue
        bx0 = max(0, int(fg_stats[fid, cv2.CC_STAT_LEFT]) - pad_px)
        by0 = max(0, int(fg_stats[fid, cv2.CC_STAT_TOP]) - pad_px)
        bx1 = min(Wo, int(fg_stats[fid, cv2.CC_STAT_LEFT] + fg_stats[fid, cv2.CC_STAT_WIDTH]) + pad_px)
        by1 = min(Ho, int(fg_stats[fid, cv2.CC_STAT_TOP] + fg_stats[fid, cv2.CC_STAT_HEIGHT]) + pad_px)
        im = (fg_cc[by0:by1, bx0:bx1] == fid).astype(np.uint8)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kern)
        poly_init = _extract_outer_block_polygon(im, bx0, by0, x0, y0, res_m, dp_eps_px=1.4, regularize_ortho=False, keep_holes=True)
        if poly_init is None or poly_init.area < 0.5:
            continue
        s4_raw.append(poly_init)
        p_work = poly_init
        if use_afm and am is not None:
            c = np.asarray(poly_init.exterior.coords, dtype=np.float64)
            px = np.clip(np.round((c[:, 0] - x0) / res_m).astype(np.int32), 0, Wo - 1)
            py = np.clip(np.round((c[:, 1] - y0) / res_m).astype(np.int32), 0, Ho - 1)
            dx_m = am[0, py, px] * 0.80 * 0.45
            dy_m = am[1, py, px] * 0.80 * 0.45
            c_s = np.stack([c[:, 0] + dx_m, c[:, 1] + dy_m], axis=1)
            c_s[-1] = c_s[0]
            p_afm = _clean_poly(Polygon(c_s, [list(h.coords) for h in poly_init.interiors]), min_area=0.5)
            if p_afm is not None:
                p_work = p_afm
        block_records.append((p_work, im, bx0, by0, bx1, by1))

    report_stage("S4a_outer_raw", s4_raw, gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)
    if use_afm and am is not None:
        report_stage("S4b_outer_afm", [r[0] for r in block_records], gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)

    split_candidates = []
    for poly_init, im, bx0, by0, bx1, by1 in block_records:
        pieces = partition_block_by_straight_arrangement_cuts(
            poly_init, im, work_prob[by0:by1, bx0:bx1], dm[by0:by1, bx0:bx1], sm[by0:by1, bx0:bx1],
            bx0, by0, x0, y0, res_m=res_m,
        )
        for pc in pieces:
            split_candidates.append((pc, bx0, by0, bx1, by1))
    report_stage("S5_straight_split", [r[0] for r in split_candidates], gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)

    raw_indiv = [r[0] for r in split_candidates]
    cgal_indiv = regularize_polygons_cgal(raw_indiv, mode="multi", pre_simplify_m=0.40, max_offset_m=0.55, max_micro_step_m=0.65)
    if len(cgal_indiv) != len(split_candidates):
        cgal_indiv = [(regularize_polygons_cgal([r[0]], mode="multi", pre_simplify_m=0.40, max_offset_m=0.55, max_micro_step_m=0.65) or [r[0]])[0] for r in split_candidates]
    report_stage("S6_cgal_regularize", cgal_indiv, gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)

    out_polys = []
    for (pc_init, bx0, by0, bx1, by1), p_cg in zip(split_candidates, cgal_indiv):
        if pc_init.interiors and not p_cg.interiors:
            holes = [Polygon(h.coords) for h in pc_init.interiors if Polygon(h.coords).area >= 3.0]
            if holes:
                p_with_h = _clean_poly(p_cg.difference(unary_union(holes)), min_area=0.5)
                if p_with_h is not None:
                    p_cg = p_with_h
        sub_b = work_prob[by0:by1, bx0:bx1].copy()
        sub_fg = fg[by0:by1, bx0:bx1]
        own_m = np.zeros_like(sub_fg, dtype=np.uint8)
        ext_c = np.asarray(p_cg.exterior.coords, dtype=np.float64)
        pts_c = np.stack([np.round((ext_c[:, 0] - x0) / res_m) - bx0, np.round((ext_c[:, 1] - y0) / res_m) - by0], axis=1).astype(np.int32)
        cv2.fillPoly(own_m, [pts_c.reshape(-1, 1, 2)], 1)
        own_dil = cv2.dilate(own_m, kern) > 0
        sub_b[sub_fg & (~own_dil)] = 0.0
        out_polys.append(heal_block_via_planar_arrangement(p_cg, sub_b, bx0, by0, x0, y0, res_m=res_m))
    report_stage("S7_mincut_healed", out_polys, gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)

    out_polys = filter_nested_polygons_p2(out_polys, overlap_thresh=0.50)
    cleaned, _ = tool_resolve_overlaps(out_polys)
    report_stage("S8_final_no_overlap", cleaned, gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)
    return cleaned


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=str(WEIGHTS_DIR / "v80_phygeo_0825.pt"))
    ap.add_argument("--tta", action="store_true", default=True)
    ap.add_argument("--no-tta", dest="tta", action="store_false")
    ap.add_argument("--cache-npz", type=str, default="/Users/daryl/.gemini/antigravity/brain/373e4a36-7644-4c5a-9eaa-289cdc65d3a2/scratch/v80_0825_tta_maps.npz")
    ap.add_argument("--stage-audit", action="store_true", default=True)
    ap.add_argument("--export-gpkg", type=str, default="")
    args = ap.parse_args()

    p8 = build_or_load_8d_signed_normal_pillars("0825-1", CACHE_DIR)
    x0, y0, H, W = float(p8["x0"]), float(p8["y0"]), int(p8["H"]), int(p8["W"])
    rgb_hi = np.load(WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy", mmap_mode="r")
    gt_raw = list(gpd.read_file("/Users/daryl/hrnet_v1/run38/vec/0825_gt.gpkg").geometry)
    gt_polys = [
        orient(g.simplify(0.08, preserve_topology=True), sign=1.0)
        for p in gt_raw if p is not None and not p.is_empty
        for g in (list(p.geoms) if p.geom_type == "MultiPolygon" else [p])
        if g.geom_type == "Polygon" and g.area >= 2.0
    ]
    gt_bv = [g for g in gt_polys if g.centroid.x >= SPLIT_M]
    fac_gt = max(gt_polys, key=lambda g: g.area)
    surv = np.ones((H, W), dtype=bool)
    split_c = (int(round((SPLIT_M - x0) / RES_M)) // 8) * 8

    cache_p = Path(args.cache_npz) if args.cache_npz else None
    bm, dm, sm, am, dt = infer_or_load_maps(Path(args.ckpt), p8, rgb_hi, tta=args.tta, cache_npz=cache_p)
    print(f"=== v8.0 PhyGeo-Arrange Diagnostic ({'4x TTA' if args.tta else '1x'}, maps ready in {dt:.1f}s) | GT Area={sum(g.area for g in gt_polys):.0f}m2 ===", flush=True)

    out_res = 0.10
    # Raw probability threshold sweep (pure pixel ceiling check)
    for th in (0.45, 0.40, 0.35, 0.30):
        fg_m = bm >= th
        print(f"  [Raw Body >= {th:.2f}] raster area = {fg_m.sum() * out_res * out_res:7.0f} m2", flush=True)

    # Compare v7.5 CGAL decoder on exact same v8.0 probability maps
    p_cgal_only = decode_hysteresis_cgal(bm, dm, x0, y0, res_m=out_res, hi_thresh=0.45, lo_thresh=0.15, dist_thresh=0.50, split_core_min_m2=1.0)
    report_stage("Ref_v75_CGAL_on_v80_maps", p_cgal_only, gt_polys, gt_bv, fac_gt, x0, y0, H, W, split_c, surv)

    if args.stage_audit:
        print("\n--- Stage-by-Stage Audit (WITH AFM) ---", flush=True)
        run_stage_audit(bm, dm, sm, am, x0, y0, out_res, gt_polys, gt_bv, fac_gt, H, W, split_c, surv, use_afm=True)
        print("\n--- Stage-by-Stage Audit (NO AFM) ---", flush=True)
        cleaned_no_afm = run_stage_audit(bm, dm, sm, None, x0, y0, out_res, gt_polys, gt_bv, fac_gt, H, W, split_c, surv, use_afm=False)
        if args.export_gpkg:
            out_p = Path(args.export_gpkg)
            gpd.GeoDataFrame(
                {"id": range(1, len(cleaned_no_afm) + 1), "area_m2": [round(p.area, 2) for p in cleaned_no_afm]},
                geometry=cleaned_no_afm,
                crs="EPSG:4543",
            ).to_file(out_p, driver="GPKG")
            print(f"[Exported] {out_p} ({len(cleaned_no_afm)} buildings, EPSG:4543)", flush=True)


if __name__ == "__main__":
    main()
