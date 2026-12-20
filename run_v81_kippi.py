#!/usr/bin/env python3
"""v8.1 Slim-KIPPI One-Click Building Extraction & CAD Vectorization CLI (`run_v81_kippi.py`).

Ultra-clean 3-stage pipeline (ZERO unused heads, ZERO C++ CGAL dependency, ZERO hard post-filters):
  1. Single Dual-Field Network (`SlimConvNeXtDualFieldNet`, 8D PointPillars + ConvNeXt-Tiny) -> 0.10m `(Body, InnerDist)`;
  2. Hysteresis Watershed (`Body >= 0.45 / 0.15`, `InnerDist >= 0.50`, `core >= 1.0 m^2`) -> individual building contours;
  3. Native KIPPI (`decode_hysteresis_kippi`: 0.10m LSD + 3-stage SegReg + GEOS Arrangement + Dinic Min-Cut) -> `.gpkg`.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import torch
from shapely.geometry import Polygon

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from pipeline.config import CACHE_DIR, WEIGHTS_DIR, WORKSPACE_ROOT
from pipeline.device_utils import select_safe_device
from pipeline.dual_field_fpn import SlimConvNeXtDualFieldNet, load_dual_field_model, save_dual_field_model
from pipeline.kippi_vectorize import decode_hysteresis_kippi
from pipeline.pfn_hisup_3d import RES_M, get_tile_pillars
from pipeline.phygeo_net import build_or_load_8d_signed_normal_pillars, flip_8d_pillars


def export_slim_checkpoint_from_v80(src_v80_ckpt: Path | str, dst_slim_ckpt: Path | str) -> int:
    """Strip unused `head_seam.*` & `head_afm.*` heads from a v8.0 PhyGeoNet checkpoint into a pure 2-head v8.1 checkpoint."""
    ck = torch.load(src_v80_ckpt, map_location="cpu", weights_only=False)
    src_sd = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    model = SlimConvNeXtDualFieldNet(
        in_dim=int(ck.get("in_dim", 8)),
        pfn_dim=int(ck.get("pfn_dim", 64)),
        dom_dim=int(ck.get("dom_dim", 32)),
        fpn_dim=int(ck.get("fpn_dim", 128)),
        pretrained_convnext=False,
        out_scale=int(ck.get("out_scale", 2)),
        dist_use_rgb_fine=False,
    )
    slim_sd = {k: v for k, v in src_sd.items() if not k.startswith(("head_seam.", "head_afm."))}
    model.load_state_dict(slim_sd, strict=True)
    meta = dict(ck.get("meta", {}))
    meta["tag"] = "v8.1-slim-kippi"
    save_dual_field_model(dst_slim_ckpt, model, meta=meta)
    return len(slim_sd)


def infer_dual_field_maps(
    model: SlimConvNeXtDualFieldNet,
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    grid_idx: np.ndarray,
    rgb_hi: np.ndarray | None,
    device: torch.device,
    use_rgb: bool = True,
    tta: bool = True,
    win: int = 512,
    stride: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Run sliding-window 1x or 4x Flip-TTA inference returning `(body_prob, dist_prob)` at `0.20m / out_scale`."""
    H, W = grid_idx.shape
    s = int(getattr(model, "out_scale", 1))
    Ho, Wo = H * s, W * s
    wino = win * s
    wy = np.hanning(wino).astype(np.float32) + 0.05
    w2d = np.outer(wy, wy)

    ys = list(range(0, max(1, H - win + 1), stride))
    ly = ((H - win) // 8) * 8
    if ly >= 0 and ys[-1] != ly:
        ys.append(ly)
    xs = list(range(0, max(1, W - win + 1), stride))
    lx = ((W - win) // 8) * 8
    if lx >= 0 and xs[-1] != lx:
        xs.append(lx)

    flips = [(False, False), (True, False), (False, True), (True, True)] if tta else [(False, False)]
    acc_b = np.zeros((Ho, Wo), dtype=np.float32)
    acc_d = np.zeros((Ho, Wo), dtype=np.float32)
    acc_w = np.zeros((Ho, Wo), dtype=np.float32)

    model.eval()
    with torch.inference_mode():
        for r0 in ys:
            for c0 in xs:
                if int((grid_idx[r0 : r0 + win, c0 : c0 + win] >= 0).sum()) < 20:
                    continue
                pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, r0, c0, win, win)
                if len(occ) < 20:
                    continue
                rc_base = (
                    np.asarray(rgb_hi[2 * r0 : 2 * (r0 + win), 2 * c0 : 2 * (c0 + win)], np.float32) / 255.0
                    if (use_rgb and rgb_hi is not None)
                    else None
                )
                bp_sum = np.zeros((wino, wino), dtype=np.float32)
                dp_sum = np.zeros((wino, wino), dtype=np.float32)
                for fl_h, fl_v in flips:
                    pf_f, occ_f = flip_8d_pillars(pf, occ, win, win, fl_h=fl_h, fl_v=fl_v)
                    rgb_t = None
                    if rc_base is not None:
                        rc_f = rc_base
                        if fl_h:
                            rc_f = rc_f[:, ::-1, :]
                        if fl_v:
                            rc_f = rc_f[::-1, :, :]
                        rgb_t = torch.from_numpy(rc_f.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
                    fb = model.encode_bev(
                        torch.from_numpy(pf_f).to(device),
                        torch.from_numpy(pv).to(device),
                        torch.from_numpy(occ_f).to(device),
                        win,
                        win,
                    )
                    out = model.forward_multimodal(fb, rgb_hi=rgb_t, drop_dom=(rc_base is None), return_ff=False)
                    bp = torch.sigmoid(out["body_logit"][0, 0]).cpu().numpy()
                    dp = torch.sigmoid(out["dist_logit"][0, 0]).cpu().numpy()
                    if fl_v:
                        bp, dp = bp[::-1, :], dp[::-1, :]
                    if fl_h:
                        bp, dp = bp[:, ::-1], dp[:, ::-1]
                    bp_sum += bp
                    dp_sum += dp
                nf = float(len(flips))
                r0o, c0o = r0 * s, c0 * s
                acc_b[r0o : r0o + wino, c0o : c0o + wino] += (bp_sum / nf) * w2d
                acc_d[r0o : r0o + wino, c0o : c0o + wino] += (dp_sum / nf) * w2d
                acc_w[r0o : r0o + wino, c0o : c0o + wino] += w2d

    denom = np.maximum(acc_w, 1e-6)
    return acc_b / denom, acc_d / denom


def run_v81_pipeline(
    scene: str,
    ckpt: Path,
    out_gpkg: Path,
    rgb_path: Path | None = None,
    crs: str = "EPSG:4543",
    use_rgb: bool = True,
    tta: bool = True,
) -> list[Polygon]:
    dev, _ = select_safe_device("auto", verbose=True)
    t0 = time.time()
    p8 = build_or_load_8d_signed_normal_pillars(scene, CACHE_DIR)
    x0, y0 = float(p8["x0"]), float(p8["y0"])
    rgb_hi = np.load(rgb_path, mmap_mode="r") if (use_rgb and rgb_path is not None and rgb_path.exists()) else None
    model, _ = load_dual_field_model(ckpt, device=dev)
    out_res = RES_M / int(getattr(model, "out_scale", 1))

    t1 = time.time()
    bm, dm = infer_dual_field_maps(model, p8["pil_feat"], p8["pil_valid"], p8["grid_idx"], rgb_hi, dev, use_rgb=use_rgb, tta=tta)
    t_inf = time.time() - t1

    t2 = time.time()
    polys = decode_hysteresis_kippi(bm, dm, x0, y0, res_m=out_res)
    t_dec = time.time() - t2

    out_gpkg.parent.mkdir(parents=True, exist_ok=True)
    gpd.GeoDataFrame(
        {"id": range(1, len(polys) + 1), "area_m2": [round(p.area, 2) for p in polys]},
        geometry=polys,
        crs=crs,
    ).to_file(out_gpkg, driver="GPKG")
    print(
        f"[v8.1 Slim-KIPPI] scene={scene} | bldgs={len(polys)} | infer={t_inf:.1f}s | kippi={t_dec:.1f}s | total={time.time()-t0:.1f}s -> {out_gpkg}",
        flush=True,
    )
    return polys


def main() -> None:
    ap = argparse.ArgumentParser(description="v8.1 Slim-KIPPI One-Click CAD Building Extractor")
    ap.add_argument("--scene", type=str, default="0825-1")
    ap.add_argument("--ckpt", type=Path, default=WEIGHTS_DIR / "v81_slim_kippi_joint.pt")
    ap.add_argument("--rgb", type=Path, default=WORKSPACE_ROOT / "universal_9ch_sat_v2/m0825/rgb_0p1m.npy")
    ap.add_argument("--out", type=Path, default=Path("/Users/daryl/Desktop/0825-1_v81_slim_kippi.gpkg"))
    ap.add_argument("--crs", type=str, default="EPSG:4543")
    ap.add_argument("--no-dom", action="store_true", help="Pure-3D mode (disable 0.10m DOM RGB).")
    ap.add_argument("--no-tta", dest="tta", action="store_false", default=True, help="Single-pass 1x inference.")
    args = ap.parse_args()
    run_v81_pipeline(args.scene, args.ckpt, args.out, rgb_path=args.rgb, crs=args.crs, use_rgb=not args.no_dom, tta=args.tta)


if __name__ == "__main__":
    main()
