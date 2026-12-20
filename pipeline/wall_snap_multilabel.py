"""Stage 3.5 v2 (Wall-First): Direct 3D Wall-Line Extraction + Occlusion Healing + Block Multi-Label Arrangement.

First-principles wall-first architecture:
  1. Direct 3D Wall Extraction (`extract_direct_wall_lines`):
     Directly extracts dominant vertical wall planes (`|nz| < 0.30`, above ground) from full-resolution
     OBJ meshes inside each block's `bbox + 2.5m` search zone — capturing exterior walls hidden under
     shrubs/trees AND internal height-step walls (`ΔH >= 2.5m`) at ~2cm geometric accuracy;
  2. Corridor Wall Snapping (`snap_edge_to_vertical_walls`):
     Snaps every draft polygon edge to its matching vertical wall plane in `±0.50m`, tagging
     `WALL_FIT` vs `EAVE_FALLBACK` with residual cm & confidence;
  3. Unified Block Planar Arrangement (`polygonize`):
     Combines directly-extracted wall lines + corridor-snapped walls + fallback edges into ONE
     gap-free, overlap-free planar graph per connected city block;
  4. Occlusion-Aware Multi-Label Solver:
     - Assigns each atomic face to `(building_id, height_tier)` via draft overlap + roof HAG;
     - Heals tree/shrub-occluded notches & corners: faces bounded by >=2 `WALL_FIT` walls adjacent
       to a building with vegetation/canopy occlusion (`p_veg >= 0.18` or `HAG >= 2.2m`) and NO
       open-ground veto (`open_ground_frac < 0.35`) are absorbed back into the building!
     - Splits multi-height buildings cleanly along directly extracted 3D vertical step walls (`ΔH >= 2.5m`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree

from pipeline.qc_and_height import Pillar2DFields


@dataclass
class WallCloud:
    """Compact array of full-resolution vertical wall triangle samples in world coordinates."""
    xy: np.ndarray      # (N, 2) float64 world XY centroids
    z: np.ndarray       # (N,) float32 world Z centroids
    nxy: np.ndarray     # (N, 2) float32 unit horizontal outward normals (nx, ny)
    area: np.ndarray    # (N,) float32 triangle area (m^2)


@dataclass
class EdgeEvidence:
    line: LineString
    evidence_source: str    # "WALL_FIT" | "DIRECT_WALL" | "STEP_WALL_FIT" | "PARTY_WALL" | "EAVE_FALLBACK"
    wall_shift_m: float
    wall_support_ratio: float
    wall_residual_cm: float
    edge_conf: float
    bldg_idx: int = -1


class ObjWallCache:
    """Fast geometry-only OBJ loader caching ONLY vertical wall triangles (`|nz| < 0.30`)."""

    def __init__(
        self,
        obj_dir: Path,
        ox: float,
        oy: float,
        oz: float,
        tile_size: float = 200.0,
        max_tiles: int = 16,
        max_abs_nz: float = 0.30,
        min_tri_area: float = 0.002,
    ) -> None:
        self.obj_dir = Path(obj_dir)
        self.ox = float(ox)
        self.oy = float(oy)
        self.oz = float(oz)
        self.tile_size = float(tile_size)
        self.max_tiles = int(max_tiles)
        self.max_abs_nz = float(max_abs_nz)
        self.min_tri_area = float(min_tri_area)
        self._cache: dict[tuple[int, int], WallCloud | None] = {}
        self._order: list[tuple[int, int]] = []

    def _tile_path(self, tx: int, ty: int) -> Path:
        return self.obj_dir / f"merged_Tile_{tx:+04d}_{ty:+04d}.obj"

    def _load_tile_walls(self, path: Path) -> WallCloud | None:
        if not path.exists():
            return None
        verts_l: list[tuple[float, float, float]] = []
        faces_l: list[tuple[int, int, int]] = []
        with path.open("r", errors="ignore") as fh:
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
        valid = area >= self.min_tri_area
        if not np.any(valid):
            return None

        cross = cross[valid]
        norm = norm[valid]
        area = area[valid]
        n = cross / norm[:, None]
        is_wall = np.abs(n[:, 2]) <= self.max_abs_nz
        if not np.any(is_wall):
            return None

        c = (v0[valid][is_wall] + v1[valid][is_wall] + v2[valid][is_wall]) / 3.0
        nxy = n[is_wall, :2]
        nh = np.maximum(np.linalg.norm(nxy, axis=1, keepdims=True), 1e-6)
        nxy = (nxy / nh).astype(np.float32)

        xy_w = np.column_stack([c[:, 0] + self.ox, c[:, 1] + self.oy])
        z_w = (c[:, 2] + self.oz).astype(np.float32)
        return WallCloud(xy=xy_w, z=z_w, nxy=nxy, area=area[is_wall].astype(np.float32))

    def get_walls_in_bbox(self, minx: float, miny: float, maxx: float, maxy: float) -> WallCloud:
        tx0 = int(math.floor((minx - self.ox) / self.tile_size))
        tx1 = int(math.floor((maxx - self.ox) / self.tile_size))
        ty0 = int(math.floor((miny - self.oy) / self.tile_size))
        ty1 = int(math.floor((maxy - self.oy) / self.tile_size))

        xys, zs, nxys, areas = [], [], [], []
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                key = (tx, ty)
                if key not in self._cache:
                    wc = self._load_tile_walls(self._tile_path(tx, ty))
                    self._cache[key] = wc
                    self._order.append(key)
                    if len(self._order) > self.max_tiles:
                        old = self._order.pop(0)
                        self._cache.pop(old, None)
                wc = self._cache[key]
                if wc is None:
                    continue
                m = (
                    (wc.xy[:, 0] >= minx) & (wc.xy[:, 0] <= maxx)
                    & (wc.xy[:, 1] >= miny) & (wc.xy[:, 1] <= maxy)
                )
                if np.any(m):
                    xys.append(wc.xy[m])
                    zs.append(wc.z[m])
                    nxys.append(wc.nxy[m])
                    areas.append(wc.area[m])

        if not xys:
            return WallCloud(
                xy=np.zeros((0, 2), dtype=np.float64),
                z=np.zeros((0,), dtype=np.float32),
                nxy=np.zeros((0, 2), dtype=np.float32),
                area=np.zeros((0,), dtype=np.float32),
            )
        return WallCloud(
            xy=np.concatenate(xys, axis=0),
            z=np.concatenate(zs, axis=0),
            nxy=np.concatenate(nxys, axis=0),
            area=np.concatenate(areas, axis=0),
        )


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v[min(idx, len(v) - 1)])


def _sample_z_ground(x: float, y: float, fields: Pillar2DFields) -> float:
    if fields.z_ground is None:
        return 0.0
    gr = int(np.clip(round((y - fields.y0) / fields.z_ground_res), 0, fields.z_ground.shape[0] - 1))
    gc = int(np.clip(round((x - fields.x0) / fields.z_ground_res), 0, fields.z_ground.shape[1] - 1))
    zv = float(fields.z_ground[gr, gc])
    return zv if np.isfinite(zv) else 0.0


def _sample_face_stats(face: Polygon, fields: Pillar2DFields) -> dict[str, float]:
    """Sample HAG, p_veg, and open-ground fraction inside an arrangement face."""
    minx, miny, maxx, maxy = face.bounds
    c0 = max(0, int(math.floor((minx - fields.x0) / fields.res_m)))
    c1 = min(fields.W, int(math.ceil((maxx - fields.x0) / fields.res_m)))
    r0 = max(0, int(math.floor((miny - fields.y0) / fields.res_m)))
    r1 = min(fields.H, int(math.ceil((maxy - fields.y0) / fields.res_m)))
    lh, lw = r1 - r0, c1 - c0
    if lh < 1 or lw < 1:
        return dict(med_hag=0.0, mean_p_veg=0.0, mean_p_bldg=0.0, open_gnd_frac=1.0, valid_frac=0.0)

    pts = np.asarray(face.exterior.coords, dtype=np.float64)
    px = np.round((pts[:, 0] - fields.x0) / fields.res_m).astype(np.int32) - c0
    py = np.round((pts[:, 1] - fields.y0) / fields.res_m).astype(np.int32) - r0
    mask = np.zeros((lh, lw), dtype=np.uint8)
    cv2.fillPoly(mask, [np.stack([px, py], axis=1)], 1)
    in_m = mask > 0
    n_in = int(in_m.sum())
    if n_in == 0:
        return dict(med_hag=0.0, mean_p_veg=0.0, mean_p_bldg=0.0, open_gnd_frac=1.0, valid_frac=0.0)

    val = in_m & fields.valid[r0:r1, c0:c1]
    n_val = int(val.sum())
    if n_val < 2:
        return dict(med_hag=0.0, mean_p_veg=0.0, mean_p_bldg=0.0, open_gnd_frac=0.0, valid_frac=0.0)

    hv = fields.hag_top[r0:r1, c0:c1][val]
    pv = fields.p_veg[r0:r1, c0:c1][val]
    pb = fields.p_bldg[r0:r1, c0:c1][val]
    open_gnd = float(((hv < 1.5) & (pv < 0.25) & (pb < 0.25)).mean())
    return dict(
        med_hag=float(np.median(hv)),
        mean_p_veg=float(pv.mean()),
        mean_p_bldg=float(pb.mean()),
        open_gnd_frac=open_gnd,
        valid_frac=float(n_val) / float(n_in),
    )


def extract_direct_wall_lines(
    block_polys: list[Polygon],
    walls: WallCloud,
    fields: Pillar2DFields,
    min_wall_len_m: float = 2.5,
    min_wall_area_m2: float = 4.0,
    min_wall_height_m: float = 2.2,
) -> list[EdgeEvidence]:
    """Wall-First Direct 3D Wall-Line Extraction from full-resolution vertical wall faces.

    Finds dominant building orientations of the block, projects all high-above-ground vertical
    wall triangles onto the block's principal orthogonal axes, clusters 1D wall-plane offsets
    at 0.04m precision, and splits each plane into contiguous wall segments.
    Captures:
      - Exterior walls occluded by overhanging shrubs/trees (outside shrunken draft masks);
      - Internal height-step vertical walls (`ΔH >= 2.5m`) directly in 3D!
    """
    if len(walls.xy) < 30 or not block_polys:
        return []

    u_block = unary_union(block_polys)
    cx, cy = u_block.centroid.x, u_block.centroid.y
    zg = _sample_z_ground(cx, cy, fields)

    # Filter walls to above-ground (>1.4m) to reject curbs, cars, and low fences
    m_z = walls.z >= (zg + 1.4)
    if int(m_z.sum()) < 30:
        return []
    xy = walls.xy[m_z]
    z = walls.z[m_z]
    nxy = walls.nxy[m_z]
    ar = walls.area[m_z]

    # Collect dominant block orientations (mod 90 deg) from draft polygon edges
    ang_w: list[tuple[float, float]] = []
    for p in block_polys:
        cc = np.asarray(p.exterior.coords, dtype=np.float64)
        for k in range(len(cc) - 1):
            v = cc[k + 1] - cc[k]
            L = float(np.hypot(v[0], v[1]))
            if L >= 2.0:
                ang = math.atan2(v[1], v[0]) % (0.5 * math.pi)
                ang_w.append((ang, L))
    if not ang_w:
        return []

    # Find up to 2 dominant orthogonal angle families (mod 90 deg)
    angs = np.array([a for a, _ in ang_w])
    wts = np.array([w for _, w in ang_w])
    hist_a, edges_a = np.histogram(angs, bins=45, range=(0.0, 0.5 * math.pi), weights=wts)
    main_bin = int(np.argmax(hist_a))
    theta0 = 0.5 * (edges_a[main_bin] + edges_a[main_bin + 1])
    # Circular-weighted mean within ±6 deg of main_bin
    d_a = np.abs(((angs - theta0 + 0.25 * math.pi) % (0.5 * math.pi)) - 0.25 * math.pi)
    m_a = d_a <= math.radians(6.0)
    if np.any(m_a):
        theta0 = float(np.average(angs[m_a], weights=wts[m_a]))

    # 4 cardinal directions for this block: theta0, theta0+90, theta0+180, theta0+270
    out_lines: list[EdgeEvidence] = []
    search_zone = u_block.buffer(2.2)

    for k_dir in range(4):
        th = theta0 + k_dir * (0.5 * math.pi)
        t_dir = np.array([math.cos(th), math.sin(th)], dtype=np.float64)
        n_dir = np.array([math.sin(th), -math.cos(th)], dtype=np.float64)

        dot_n = nxy[:, 0] * n_dir[0] + nxy[:, 1] * n_dir[1]
        m_dir = dot_n >= 0.94  # within ~20 deg of exact outward normal
        if int(m_dir.sum()) < 20:
            continue

        xy_d = xy[m_dir]
        z_d = z[m_dir]
        w_d = ar[m_dir]
        s_d = xy_d[:, 0] * n_dir[0] + xy_d[:, 1] * n_dir[1]
        u_d = xy_d[:, 0] * t_dir[0] + xy_d[:, 1] * t_dir[1]

        s_lo, s_hi = float(s_d.min()), float(s_d.max())
        nb = max(4, int(math.ceil((s_hi - s_lo) / 0.04)))
        if nb > 2500:
            continue
        hist_s, ed_s = np.histogram(s_d, bins=nb, range=(s_lo, s_hi), weights=w_d)
        sm = np.convolve(hist_s, [0.25, 0.5, 0.25], mode="same")
        sp = np.pad(sm, (1, 1), mode="constant", constant_values=0.0)
        pks = [i for i in range(len(sm)) if sp[i + 1] >= sp[i] and sp[i + 1] >= sp[i + 2] and sm[i] >= min_wall_area_m2 * 0.45]

        for pk in pks:
            s_pk = 0.5 * (ed_s[pk] + ed_s[pk + 1])
            inl = np.abs(s_d - s_pk) <= 0.08
            if int(inl.sum()) < 10 or float(w_d[inl].sum()) < min_wall_area_m2:
                continue
            # Split along u_d into contiguous segments (gap > 1.2m starts a new wall segment)
            u_in = u_d[inl]
            s_in = s_d[inl]
            z_in = z_d[inl]
            w_in = w_d[inl]
            ord_u = np.argsort(u_in)
            u_s, s_s, z_s, w_s = u_in[ord_u], s_in[ord_u], z_in[ord_u], w_in[ord_u]
            splits = np.where(np.diff(u_s) > 1.2)[0] + 1
            for seg_idx in np.split(np.arange(len(u_s)), splits):
                if len(seg_idx) < 8:
                    continue
                seg_len = float(u_s[seg_idx[-1]] - u_s[seg_idx[0]])
                seg_area = float(w_s[seg_idx].sum())
                seg_zspan = float(np.percentile(z_s[seg_idx], 95) - np.percentile(z_s[seg_idx], 5))
                if seg_len < min_wall_len_m or seg_area < min_wall_area_m2 or seg_zspan < min_wall_height_m:
                    continue
                s_med = _weighted_median(s_s[seg_idx], w_s[seg_idx])
                res_cm = float(_weighted_median(np.abs(s_s[seg_idx] - s_med), w_s[seg_idx])) * 100.0
                p0 = s_med * n_dir + u_s[seg_idx[0]] * t_dir
                p1 = s_med * n_dir + u_s[seg_idx[-1]] * t_dir
                ln = LineString([tuple(p0), tuple(p1)])
                if not ln.intersects(search_zone):
                    continue
                # Distinguish internal height-step wall vs exterior wall
                is_internal = ln.intersection(u_block.buffer(-0.6)).length >= 0.55 * seg_len
                src_tag = "STEP_WALL_FIT" if is_internal else "DIRECT_WALL"
                conf = float(np.clip(0.55 + 0.30 * min(1.0, seg_area / 20.0) + 0.14 * max(0.0, 1.0 - res_cm / 6.0), 0.0, 0.99))
                out_lines.append(
                    EdgeEvidence(
                        line=ln,
                        evidence_source=src_tag,
                        wall_shift_m=0.0,
                        wall_support_ratio=1.0,
                        wall_residual_cm=round(res_cm, 2),
                        edge_conf=round(conf, 3),
                        bldg_idx=-1,
                    )
                )
    return out_lines


def snap_edge_to_vertical_walls(
    p0: np.ndarray,
    p1: np.ndarray,
    walls: WallCloud,
    z_lo: float,
    z_hi: float,
    corridor_m: float = 0.50,
    cos_ang_min: float = 0.92,
    min_support_ratio: float = 0.22,
    min_wall_area: float = 0.60,
    max_shift_m: float = 0.48,
    bldg_idx: int = -1,
    source_tag: str = "WALL_FIT",
) -> EdgeEvidence:
    """Snap a single CCW polygon edge `p0 -> p1` to the dominant vertical wall plane in `±corridor_m`."""
    vec = p1 - p0
    L = float(np.hypot(vec[0], vec[1]))
    raw_line = LineString([tuple(p0), tuple(p1)])
    if L < 0.6 or len(walls.xy) == 0:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    t_dir = vec / L
    n_out = np.array([t_dir[1], -t_dir[0]], dtype=np.float64)

    pad = corridor_m + 0.1
    xmin, xmax = min(p0[0], p1[0]) - pad, max(p0[0], p1[0]) + pad
    ymin, ymax = min(p0[1], p1[1]) - pad, max(p0[1], p1[1]) + pad
    m_box = (
        (walls.xy[:, 0] >= xmin) & (walls.xy[:, 0] <= xmax)
        & (walls.xy[:, 1] >= ymin) & (walls.xy[:, 1] <= ymax)
        & (walls.z >= z_lo) & (walls.z <= z_hi)
    )
    if not np.any(m_box):
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    xy, nxy, ar = walls.xy[m_box], walls.nxy[m_box], walls.area[m_box]
    dot_n = nxy[:, 0] * n_out[0] + nxy[:, 1] * n_out[1]
    m_ang = (np.abs(dot_n) >= cos_ang_min) if source_tag == "STEP_WALL_FIT" else (dot_n >= cos_ang_min)
    if not np.any(m_ang):
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    dxy = xy[m_ang] - p0[None, :]
    u = dxy[:, 0] * t_dir[0] + dxy[:, 1] * t_dir[1]
    s = dxy[:, 0] * n_out[0] + dxy[:, 1] * n_out[1]
    w = ar[m_ang]

    m_cor = (u >= -0.10) & (u <= L + 0.10) & (np.abs(s) <= corridor_m)
    if int(m_cor.sum()) < 5:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    u, s, w = u[m_cor], s[m_cor], w[m_cor]
    if float(w.sum()) < min_wall_area:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    nb = int(round(2.0 * corridor_m / 0.025))
    hist, edges = np.histogram(s, bins=nb, range=(-corridor_m, corridor_m), weights=w)
    smooth = np.convolve(hist, [0.25, 0.50, 0.25], mode="same")
    best_bin = int(np.argmax(smooth))
    s_mode = 0.5 * (edges[best_bin] + edges[best_bin + 1])

    inlier = np.abs(s - s_mode) <= 0.08
    if int(inlier.sum()) < 4 or float(w[inlier].sum()) < min_wall_area:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    s_fit = _weighted_median(s[inlier], w[inlier])
    if abs(s_fit) > max_shift_m:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, 0.0, 99.0, 0.25, bldg_idx)

    n_ubins = max(2, int(math.ceil(L / 0.25)))
    u_bins = np.clip((u[inlier] / max(L, 1e-6) * n_ubins).astype(np.int32), 0, n_ubins - 1)
    supp_ratio = float(len(np.unique(u_bins))) / float(n_ubins)
    if supp_ratio < min_support_ratio:
        return EdgeEvidence(raw_line, "EAVE_FALLBACK", 0.0, round(supp_ratio, 3), 99.0, 0.30, bldg_idx)

    res_cm = float(_weighted_median(np.abs(s[inlier] - s_fit), w[inlier])) * 100.0
    conf = float(np.clip(0.45 + 0.40 * supp_ratio + 0.15 * max(0.0, 1.0 - res_cm / 6.0), 0.0, 0.99))

    return EdgeEvidence(
        line=LineString([tuple(p0 + s_fit * n_out), tuple(p1 + s_fit * n_out)]),
        evidence_source=source_tag,
        wall_shift_m=round(s_fit, 4),
        wall_support_ratio=round(supp_ratio, 3),
        wall_residual_cm=round(res_cm, 2),
        edge_conf=round(conf, 3),
        bldg_idx=bldg_idx,
    )


def _extend_segment(line: LineString, ext_m: float = 1.50) -> LineString:
    coords = np.asarray(line.coords, dtype=np.float64)
    p0, p1 = coords[0], coords[-1]
    v = p1 - p0
    L = float(np.hypot(v[0], v[1]))
    if L < 1e-6:
        return line
    u = v / L
    return LineString([tuple(p0 - ext_m * u), tuple(p1 + ext_m * u)])


def _dedup_parallel_lines(edges: list[EdgeEvidence], dist_tol: float = 0.35, cos_tol: float = 0.96) -> list[EdgeEvidence]:
    """Merge near-collinear parallel lines within `dist_tol`, prioritizing WALL_FIT / DIRECT_WALL."""
    def _rank(e: EdgeEvidence) -> tuple[int, float, float]:
        prio = 2 if e.evidence_source in ("WALL_FIT", "STEP_WALL_FIT", "DIRECT_WALL") else 0
        return (prio, e.edge_conf, e.line.length)

    ranked = sorted(edges, key=_rank, reverse=True)
    kept: list[EdgeEvidence] = []
    for e in ranked:
        c = np.asarray(e.line.coords, dtype=np.float64)
        v = c[-1] - c[0]
        L = float(np.hypot(v[0], v[1]))
        if L < 0.5:
            continue
        t = v / L
        mid = 0.5 * (c[0] + c[-1])
        merged = False
        for k in kept:
            ck = np.asarray(k.line.coords, dtype=np.float64)
            vk = ck[-1] - ck[0]
            Lk = float(np.hypot(vk[0], vk[1]))
            tk = vk / max(Lk, 1e-6)
            if abs(float(np.dot(t, tk))) < cos_tol:
                continue
            nk = np.array([tk[1], -tk[0]])
            perp = abs(float(np.dot(mid - ck[0], nk)))
            if perp <= dist_tol and e.line.distance(k.line) <= dist_tol + 1.0:
                proj = [float(np.dot(pt - ck[0], tk)) for pt in (ck[0], ck[-1], c[0], c[-1])]
                if max(min(proj[0], proj[1]), min(proj[2], proj[3])) <= min(max(proj[0], proj[1]), max(proj[2], proj[3])) + 1.2:
                    p_lo = ck[0] + min(proj) * tk
                    p_hi = ck[0] + max(proj) * tk
                    k.line = LineString([tuple(p_lo), tuple(p_hi)])
                    if e.bldg_idx != k.bldg_idx and k.bldg_idx >= 0 and e.bldg_idx >= 0:
                        if k.evidence_source == "EAVE_FALLBACK":
                            k.evidence_source = "PARTY_WALL"
                    merged = True
                    break
        if not merged:
            kept.append(e)
    return kept


def refine_block_multilabel(
    block_polys: list[Polygon],
    wall_cache: ObjWallCache,
    fields: Pillar2DFields,
    enable_height_split: bool = True,
    enable_occlusion_heal: bool = True,
    corridor_m: float = 0.50,
    min_step_m: float = 2.5,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Wall-First block refinement: Direct 3D wall lines + corridor snapping + occlusion healing + height tiers."""
    if not block_polys:
        return [], []

    bounds = unary_union(block_polys).bounds
    walls = wall_cache.get_walls_in_bbox(bounds[0] - 3.0, bounds[1] - 3.0, bounds[2] + 3.0, bounds[3] + 3.0)

    # 1. Corridor-snapped edges for every draft polygon
    all_edges: list[EdgeEvidence] = []
    for bi, poly in enumerate(block_polys):
        p_ccw = orient(poly, 1.0)
        zg = _sample_z_ground(p_ccw.centroid.x, p_ccw.centroid.y, fields)
        st = _sample_face_stats(p_ccw, fields)
        z_lo = zg + 0.8
        z_hi = zg + max(2.8, st["med_hag"] + 3.0)

        coords = np.asarray(p_ccw.exterior.coords, dtype=np.float64)
        for k in range(len(coords) - 1):
            ev = snap_edge_to_vertical_walls(
                coords[k], coords[k + 1], walls, z_lo, z_hi,
                corridor_m=corridor_m, bldg_idx=bi, source_tag="WALL_FIT",
            )
            all_edges.append(ev)

    # 2. Direct 3D Wall-Line Extraction (wall-first: catches tree-occluded exterior walls & internal 3D step walls!)
    direct_walls = extract_direct_wall_lines(block_polys, walls, fields)
    all_edges.extend(direct_walls)

    # 3. Deduplicate & build unified block planar arrangement (longer extension closes tree-bitten corners!)
    dedup_edges = _dedup_parallel_lines(all_edges, dist_tol=0.35)
    ext_lines = [_extend_segment(e.line, ext_m=1.60) for e in dedup_edges]
    noded = unary_union(ext_lines)
    faces = list(polygonize(noded))
    if not faces:
        return (
            [dict(geometry=p, bldg_src_idx=i, height_tier=0, height_m=0.0, area_m2=round(p.area, 2), wall_fit_ratio=0.0, healed_area_m2=0.0) for i, p in enumerate(block_polys)],
            [],
        )

    wall_lines_only = [e.line for e in dedup_edges if e.evidence_source in ("WALL_FIT", "DIRECT_WALL", "STEP_WALL_FIT")]

    # 4. Initial face assignment to draft buildings + per-face physical stats
    face_lbl: list[int] = [-1] * len(faces)
    face_stats: list[dict[str, float]] = [{} for _ in faces]
    for fi, f in enumerate(faces):
        if f.area < 0.25:
            continue
        best_bi, best_ov = -1, 0.0
        for bi, bp in enumerate(block_polys):
            if not f.intersects(bp):
                continue
            ov = f.intersection(bp).area / f.area
            if ov > best_ov:
                best_ov = ov
                best_bi = bi
        if best_bi >= 0 and best_ov >= 0.45:
            face_lbl[fi] = best_bi
            face_stats[fi] = _sample_face_stats(f, fields)

    # 5. Wall-Driven Occlusion Healing: absorb tree/shrub-occluded corner/notch faces enclosed by WALL_FIT lines!
    healed_area_by_bldg: dict[int, float] = {}
    if enable_occlusion_heal and wall_lines_only:
        bldg_unions: dict[int, Polygon] = {}
        for bi in range(len(block_polys)):
            fl = [faces[fi] for fi, lbl in enumerate(face_lbl) if lbl == bi]
            if fl:
                bldg_unions[bi] = unary_union(fl)

        for fi, f in enumerate(faces):
            if face_lbl[fi] != -1 or f.area < 0.5 or f.area > 60.0:
                continue
            # Must share a meaningful boundary (>= 1.2m) with an already-assigned building
            best_bi, best_shared = -1, 0.0
            for bi, bu in bldg_unions.items():
                if not f.intersects(bu.buffer(0.05)):
                    continue
                sh = f.boundary.intersection(bu.boundary).length
                if sh > best_shared:
                    best_shared = sh
                    best_bi = bi
            if best_bi < 0 or best_shared < 1.2:
                continue

            # Check how much of f's non-shared exterior boundary is backed by true 3D WALL_FIT/DIRECT_WALL lines
            ec = np.asarray(f.exterior.coords, dtype=np.float64)
            ext_len, wall_len = 0.0, 0.0
            bu = bldg_unions[best_bi]
            for k in range(len(ec) - 1):
                seg = LineString([tuple(ec[k]), tuple(ec[k + 1])])
                if seg.length < 0.15:
                    continue
                mid = seg.interpolate(0.5, normalized=True)
                if bu.boundary.distance(mid) <= 0.06:
                    continue  # shared internal edge
                ext_len += seg.length
                for wl in wall_lines_only:
                    if wl.distance(mid) <= 0.10:
                        wall_len += seg.length
                        break
            if ext_len < 0.5 or (wall_len / ext_len) < 0.65:
                continue

            # Physical occlusion check + open-ground veto + courtyard-depth veto
            st = _sample_face_stats(f, fields)
            if st["open_gnd_frac"] >= 0.35:
                continue  # VETO: open ground, never expand!
            bldg_hags = [face_stats[k_fi].get("med_hag", 0.0) for k_fi, k_lbl in enumerate(face_lbl) if k_lbl == best_bi]
            bldg_med_h = float(np.median(bldg_hags)) if bldg_hags else 4.0
            if st["med_hag"] < bldg_med_h - 3.0 and st["mean_p_veg"] < 0.25:
                continue  # VETO: recessed interior courtyard (much lower than surrounding roof & not tree canopy)
            if st["mean_p_veg"] >= 0.18 or st["med_hag"] >= 2.2 or st["mean_p_bldg"] >= 0.35:
                face_lbl[fi] = best_bi
                face_stats[fi] = st
                healed_area_by_bldg[best_bi] = healed_area_by_bldg.get(best_bi, 0.0) + f.area

    # 6. Height-Step Stratification (`ΔH >= min_step_m`) directly on arrangement faces separated by 3D step walls!
    label_faces: dict[tuple[int, int], list[Polygon]] = {}
    label_hag: dict[tuple[int, int], float] = {}
    for bi in range(len(block_polys)):
        my_fidx = [fi for fi, lbl in enumerate(face_lbl) if lbl == bi]
        if not my_fidx:
            continue
        if enable_height_split and len(my_fidx) >= 2:
            # Sort faces by median HAG and cluster into tiers separated by >= min_step_m
            f_hags = [(fi, face_stats[fi].get("med_hag", 0.0), faces[fi].area) for fi in my_fidx]
            f_hags.sort(key=lambda x: x[1])
            tiers: list[list[tuple[int, float, float]]] = [[f_hags[0]]]
            for item in f_hags[1:]:
                prev_h = float(np.average([x[1] for x in tiers[-1]], weights=[x[2] for x in tiers[-1]]))
                if abs(item[1] - prev_h) >= min_step_m:
                    tiers.append([item])
                else:
                    tiers[-1].append(item)
            # Only keep multi-tier split if >=2 tiers each have area >= 16 m²
            valid_tiers = [t for t in tiers if sum(x[2] for x in t) >= 16.0]
            if len(valid_tiers) >= 2:
                # Assign small leftover faces to nearest valid tier by HAG
                tier_means = [float(np.average([x[1] for x in t], weights=[x[2] for x in t])) for t in valid_tiers]
                for fi, h_val, _ in f_hags:
                    ti = int(np.argmin([abs(h_val - tm) for tm in tier_means]))
                    label_faces.setdefault((bi, ti), []).append(faces[fi])
                    label_hag[(bi, ti)] = tier_means[ti]
                continue

        # Single tier
        tot_a = sum(faces[fi].area for fi in my_fidx)
        avg_h = sum(face_stats[fi].get("med_hag", 0.0) * faces[fi].area for fi in my_fidx) / max(tot_a, 1e-6)
        label_faces[(bi, 0)] = [faces[fi] for fi in my_fidx]
        label_hag[(bi, 0)] = avg_h

    # 7. Merge faces per `(bldg_id, height_tier)` + zero-drop non-overlapping fallback
    out_polys: list[dict[str, Any]] = []
    placed_geoms: list[Polygon] = []

    def _emit_poly(p: Polygon, bi: int, ti: int, h_val: float) -> None:
        p_c = orient(p.simplify(0.02, preserve_topology=True), 1.0)
        ec = np.asarray(p_c.exterior.coords, dtype=np.float64)
        tot_len, fit_len = 0.0, 0.0
        for k in range(len(ec) - 1):
            seg = LineString([tuple(ec[k]), tuple(ec[k + 1])])
            L = seg.length
            tot_len += L
            mid = seg.interpolate(0.5, normalized=True)
            for wl in wall_lines_only:
                if wl.distance(mid) <= 0.08:
                    fit_len += L
                    break
        placed_geoms.append(p_c)
        out_polys.append(
            dict(
                geometry=p_c,
                bldg_src_idx=bi,
                height_tier=ti,
                height_m=round(h_val, 2),
                area_m2=round(p_c.area, 2),
                wall_fit_ratio=round(fit_len / max(tot_len, 1e-6), 3),
                healed_area_m2=round(healed_area_by_bldg.get(bi, 0.0), 2),
            )
        )

    recovered_by_bldg: dict[int, float] = {}
    for (bi, ti), flist in sorted(label_faces.items()):
        merged = unary_union(flist).buffer(0)
        parts = list(merged.geoms) if merged.geom_type == "MultiPolygon" else [merged]
        for p in parts:
            if p.geom_type != "Polygon" or p.area < 4.0:
                continue
            _emit_poly(p, bi, ti, label_hag.get((bi, ti), 0.0))
            recovered_by_bldg[bi] = recovered_by_bldg.get(bi, 0.0) + p.area

    for bi, bp in enumerate(block_polys):
        if recovered_by_bldg.get(bi, 0.0) < 0.55 * bp.area:
            rem = bp.difference(unary_union(placed_geoms)).buffer(0) if placed_geoms else bp
            parts = list(rem.geoms) if rem.geom_type == "MultiPolygon" else [rem]
            st = _sample_face_stats(bp, fields)
            for p in parts:
                if p.geom_type == "Polygon" and p.area >= 4.0:
                    _emit_poly(p, bi, 0, st["med_hag"])

    out_edges = [
        dict(
            geometry=e.line,
            evidence_source=e.evidence_source,
            wall_shift_m=e.wall_shift_m,
            wall_support_ratio=e.wall_support_ratio,
            wall_residual_cm=e.wall_residual_cm,
            edge_conf=e.edge_conf,
        )
        for e in dedup_edges
    ]
    return out_polys, out_edges


def cluster_connected_blocks(polys: list[Polygon], touch_dist_m: float = 1.2) -> list[list[int]]:
    """Group polygons within `touch_dist_m` into connected city blocks via Union-Find."""
    n = len(polys)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    tree = STRtree(polys)
    for i, p in enumerate(polys):
        for j in tree.query(p.buffer(touch_dist_m)):
            ji = int(j)
            if ji > i and p.distance(polys[ji]) <= touch_dist_m:
                ra, rb = find(i), find(ji)
                if ra != rb:
                    parent[ra] = rb

    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    return list(groups.values())
