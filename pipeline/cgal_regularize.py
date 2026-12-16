"""CGAL Official `Shape_regularization::Contours` + Orthogonal Micro-Step Absorber.

Requires CGAL headers/libraries installed on the system (e.g., `brew install cgal` on macOS).
Automatically compiles `pipeline/cgal_reg_contours.cpp` into `pipeline/_cgal_reg_contours` once.
"""
from __future__ import annotations

import math
import subprocess
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon

_PIPE_DIR = Path(__file__).resolve().parent
_CPP_SRC = _PIPE_DIR / "cgal_reg_contours.cpp"
_BIN_PATH = _PIPE_DIR / "_cgal_reg_contours"


def ensure_cgal_binary() -> Path:
    """Ensure the CGAL contour-regularization binary is compiled and up to date."""
    if _BIN_PATH.exists() and _BIN_PATH.stat().st_mtime >= _CPP_SRC.stat().st_mtime:
        return _BIN_PATH

    cmd = [
        "clang++",
        "-O3",
        "-std=c++17",
        "-I/opt/homebrew/include",
        "-I/usr/local/include",
        str(_CPP_SRC),
        "-o",
        str(_BIN_PATH),
        "-L/opt/homebrew/lib",
        "-L/usr/local/lib",
        "-lgmp",
        "-lmpfr",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to compile CGAL contour regularizer ({_CPP_SRC}). "
            f"Ensure CGAL is installed (`brew install cgal`). stderr:\n{res.stderr}"
        )
    return _BIN_PATH


def absorb_ortho_micro_steps(poly: Polygon, max_step_m: float = 0.65) -> Polygon:
    """Absorb tiny Z/U-shaped orthogonal micro-jogs (`< max_step_m`) left by tree-bitten walls,
    turning 20-36 vertex micro-staircases into crisp straight CAD walls while preserving real setbacks.
    """
    if poly is None or poly.is_empty:
        return poly
    pts = [tuple(p) for p in np.asarray(poly.exterior.coords, dtype=np.float64)[:-1]]
    if len(pts) <= 4:
        return poly

    for _ in range(8):
        n = len(pts)
        if n <= 4:
            break
        changed = False
        i = 0
        while i < len(pts) and len(pts) > 4:
            n = len(pts)
            p_prev = np.asarray(pts[(i - 1) % n])
            p0 = np.asarray(pts[i])
            p1 = np.asarray(pts[(i + 1) % n])
            p_next = np.asarray(pts[(i + 2) % n])

            e_prev = p0 - p_prev
            e_cur = p1 - p0
            e_next = p_next - p1
            l_prev = math.hypot(e_prev[0], e_prev[1])
            l_cur = math.hypot(e_cur[0], e_cur[1])
            l_next = math.hypot(e_next[0], e_next[1])

            if l_cur < max_step_m and l_prev > 1e-4 and l_next > 1e-4:
                # Check if e_prev and e_next are nearly parallel (Z-step) or anti-parallel (U-notch)
                cos_pn = float(np.clip(np.dot(e_prev, e_next) / (l_prev * l_next), -1.0, 1.0))
                if abs(cos_pn) >= 0.965:  # within ~15 deg of parallel/anti-parallel
                    # Project the shorter flanking wall onto the longer flanking wall's line
                    if l_prev >= l_next:
                        u = e_prev / l_prev
                        proj = p_prev + np.dot(p_next - p_prev, u) * u
                        pts[(i + 1) % n] = (float(proj[0]), float(proj[1]))
                        pts.pop(i)
                    else:
                        u = e_next / l_next
                        proj = p_next + np.dot(p_prev - p_next, u) * u
                        pts[i] = (float(proj[0]), float(proj[1]))
                        pts.pop((i + 1) % n)
                    changed = True
                    continue
            i += 1
        if not changed:
            break

    cand = Polygon(pts).buffer(0)
    if cand.geom_type == "MultiPolygon":
        cand = max(cand.geoms, key=lambda g: g.area)
    if not isinstance(cand, Polygon) or cand.is_empty or cand.area <= 0.0:
        return poly
    cand = cand.simplify(0.05, preserve_topology=True)
    if cand.geom_type == "MultiPolygon":
        cand = max(cand.geoms, key=lambda g: g.area)
    if not isinstance(cand, Polygon) or cand.is_empty:
        return poly
    iou = cand.intersection(poly).area / max(cand.union(poly).area, 1e-6)
    return cand if iou >= 0.90 else poly


def regularize_polygons_cgal(
    polys: list[Polygon],
    mode: str = "multi",
    pre_simplify_m: float = 0.40,
    max_offset_m: float = 0.55,
    max_micro_step_m: float = 0.65,
) -> list[Polygon]:
    """Regularize a batch of building polygons via official CGAL `Shape_regularization::Contours`
    followed by pure-geometry orthogonal micro-step absorption.
    """
    if not polys:
        return []
    bin_path = ensure_cgal_binary()

    simp: list[Polygon] = []
    for p in polys:
        if p is None or p.is_empty:
            continue
        ps = p.simplify(pre_simplify_m, preserve_topology=True)
        if ps.geom_type == "MultiPolygon":
            ps = max(ps.geoms, key=lambda g: g.area)
        if isinstance(ps, Polygon) and not ps.is_empty and len(ps.exterior.coords) >= 4:
            simp.append(ps)
        else:
            simp.append(p)

    if not simp:
        return []

    lines = []
    for p in simp:
        c = np.asarray(p.exterior.coords, dtype=np.float64)[:-1]
        lines.append(f"{len(c)} " + " ".join(f"{x:.4f} {y:.4f}" for x, y in c))

    res = subprocess.run(
        [str(bin_path), mode, f"{max_offset_m:.3f}"],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )

    out: list[Polygon] = []
    for orig, ln in zip(simp, res.stdout.strip().splitlines()):
        parts = ln.split()
        n = int(parts[0])
        pts = [(float(parts[1 + 2 * k]), float(parts[2 + 2 * k])) for k in range(n)]
        p = Polygon(pts).buffer(0)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        if not isinstance(p, Polygon) or p.is_empty or p.area < 0.5:
            p = orig
        p = p.simplify(0.05, preserve_topology=True)
        if p.geom_type == "MultiPolygon":
            p = max(p.geoms, key=lambda g: g.area)
        if max_micro_step_m > 0.0:
            p = absorb_ortho_micro_steps(p, max_step_m=max_micro_step_m)
        if isinstance(p, Polygon) and not p.is_empty and p.area >= 0.5:
            out.append(p)
    return out


def decode_hysteresis_cgal(
    body_prob: np.ndarray,
    dist_prob: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = 0.20,
    hi_thresh: float = 0.45,
    lo_thresh: float = 0.15,
    dist_thresh: float = 0.50,
    split_core_min_m2: float = 1.0,
    saddle_thresh: float | None = None,
    cgal_mode: str = "multi",
    max_micro_step_m: float = 0.65,
) -> list[Polygon]:
    """Unified v7.5 CAD decoder:
      1. Sharp boundaries at `hi_thresh` (zero bloat, zero neighbor bridging) + rescue standalone
         low-confidence forest/shadow sheds in `[lo_thresh, hi_thresh)` via hysteresis;
      2. Official CGAL `Shape_regularization::Contours` (`Multiple_directions_2`, `max_offset=0.55m`);
      3. Pure-geometry orthogonal micro-step absorber (`<0.65m`) + zero-overlap resolution.
    """
    import cv2
    from pipeline.cad_refine_loop import tool_resolve_overlaps
    from pipeline.dual_field_fpn import decode_body_innerdist_watershed

    H, W = body_prob.shape
    p_hi = decode_body_innerdist_watershed(
        body_prob, dist_prob, x0, y0, res_m=res_m,
        body_thresh=hi_thresh, dist_thresh=dist_thresh,
        split_core_min_m2=split_core_min_m2,
        outer_first=True, saddle_thresh=saddle_thresh, regularize_ortho=False,
    )
    raw = list(p_hi)
    if lo_thresh is not None and lo_thresh < hi_thresh:
        fg_hi = body_prob >= hi_thresh
        fg_lo = body_prob >= lo_thresh
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(fg_lo.astype(np.uint8), connectivity=8)
        min_rescue_px = max(4, int(round(0.48 / (res_m * res_m))))
        rescue_mask = np.zeros((H, W), dtype=np.float32)
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < min_rescue_px:
                continue
            bx0 = int(stats[cid, cv2.CC_STAT_LEFT])
            by0 = int(stats[cid, cv2.CC_STAT_TOP])
            bw = int(stats[cid, cv2.CC_STAT_WIDTH])
            bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
            sub_c = cc[by0 : by0 + bh, bx0 : bx0 + bw] == cid
            if np.any(fg_hi[by0 : by0 + bh, bx0 : bx0 + bw] & sub_c):
                continue
            rescue_mask[by0 : by0 + bh, bx0 : bx0 + bw][sub_c] = 1.0
        if np.any(rescue_mask > 0):
            p_lo = decode_body_innerdist_watershed(
                rescue_mask, dist_prob, x0, y0, res_m=res_m,
                body_thresh=0.50, dist_thresh=dist_thresh,
                split_core_min_m2=split_core_min_m2,
                outer_first=True, saddle_thresh=saddle_thresh, regularize_ortho=False,
            )
            raw.extend(p_lo)

    reg = regularize_polygons_cgal(
        raw, mode=cgal_mode, pre_simplify_m=0.40, max_offset_m=0.55, max_micro_step_m=max_micro_step_m
    )
    cleaned, _ = tool_resolve_overlaps(reg)
    return cleaned

