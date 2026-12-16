"""Fast Orthographic Textured Facade Renderer for City 3D OBJ Models.

Given a building footprint polygon (world XY) + elevation range [z_ground, z_ridge] and a
directory of tiled textured OBJ files (e.g. `merged_Tile_+000_-006.obj` + `.mtl` + `.jpg`),
this module:
  1. Loads & caches OBJ tile vertices/UVs/faces/textures on demand;
  2. Selects the best unobstructed exterior wall of the building (preferring long walls that
     face open space rather than an adjacent building);
  3. Renders a photorealistic, completely upright 4cm/px orthographic facade image via a
     vectorized NumPy textured Z-buffer (no OpenGL/display server required!), showing crisp
     window rows, balconies, and ground-floor entrances for VLM floor & floor-height estimation.
"""
from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.strtree import STRtree


@dataclass
class LoadedObjTile:
    path: Path
    verts: np.ndarray        # (Nv, 3) float32
    uvs: np.ndarray          # (Nt, 2) float32
    faces_v: np.ndarray      # (Nf, 3) int32
    faces_vt: np.ndarray     # (Nf, 3) int32
    faces_mat: np.ndarray    # (Nf,) int32
    textures: list[np.ndarray]  # list of (Ht, Wt, 3) uint8 RGB


def load_obj_tile(obj_path: Path) -> LoadedObjTile:
    """Fast streaming parser for standard textured triangulated OBJ + MTL."""
    mtl_map: dict[str, int] = {}
    textures: list[np.ndarray] = []

    mtl_path = obj_path.with_suffix(".mtl")
    if mtl_path.exists():
        cur_mat: str | None = None
        for line in mtl_path.read_text(errors="ignore").splitlines():
            s = line.strip()
            if s.startswith("newmtl "):
                cur_mat = s.split(None, 1)[1].strip()
            elif s.startswith("map_Kd ") and cur_mat is not None:
                tex_name = s.split(None, 1)[1].strip()
                tex_p = obj_path.parent / tex_name
                if tex_p.exists():
                    bgr = cv2.imread(str(tex_p), cv2.IMREAD_COLOR)
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB) if bgr is not None else np.full((4, 4, 3), 180, dtype=np.uint8)
                else:
                    rgb = np.full((4, 4, 3), 180, dtype=np.uint8)
                mtl_map[cur_mat] = len(textures)
                textures.append(rgb)

    if not textures:
        textures.append(np.full((4, 4, 3), 180, dtype=np.uint8))

    verts_l: list[tuple[float, float, float]] = []
    uvs_l: list[tuple[float, float]] = []
    fv_l: list[tuple[int, int, int]] = []
    fvt_l: list[tuple[int, int, int]] = []
    fmat_l: list[int] = []
    cur_mid = 0

    with obj_path.open("r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("v "):
                p = line.split()
                verts_l.append((float(p[1]), float(p[2]), float(p[3])))
            elif line.startswith("vt "):
                p = line.split()
                uvs_l.append((float(p[1]), float(p[2])))
            elif line.startswith("usemtl "):
                mname = line.split(None, 1)[1].strip()
                cur_mid = mtl_map.get(mname, 0)
            elif line.startswith("f "):
                toks = line.split()[1:]
                if len(toks) < 3:
                    continue
                vi, vti = [], []
                for tk in toks:
                    sp = tk.split("/")
                    vi.append(int(sp[0]) - 1)
                    vti.append((int(sp[1]) - 1) if len(sp) > 1 and sp[1] else 0)
                # Fan triangulate if polygon has >3 verts
                for k in range(1, len(vi) - 1):
                    fv_l.append((vi[0], vi[k], vi[k + 1]))
                    fvt_l.append((vti[0], vti[k], vti[k + 1]))
                    fmat_l.append(cur_mid)

    verts = np.asarray(verts_l, dtype=np.float32)
    uvs = np.asarray(uvs_l, dtype=np.float32) if uvs_l else np.zeros((1, 2), dtype=np.float32)
    faces_v = np.asarray(fv_l, dtype=np.int32)
    faces_vt = np.asarray(fvt_l, dtype=np.int32)
    faces_mat = np.asarray(fmat_l, dtype=np.int32)
    return LoadedObjTile(obj_path, verts, uvs, faces_v, faces_vt, faces_mat, textures)


class ObjTileCache:
    """LRU-style cache of tiled `merged_Tile_tx_ty.obj` meshes."""

    def __init__(self, obj_dir: Path, ox: float, oy: float, oz: float, tile_size: float = 200.0, max_tiles: int = 8):
        self.obj_dir = obj_dir
        self.ox = float(ox)
        self.oy = float(oy)
        self.oz = float(oz)
        self.tile_size = float(tile_size)
        self.max_tiles = int(max_tiles)
        self._cache: dict[tuple[int, int], LoadedObjTile | None] = {}
        self._order: list[tuple[int, int]] = []
        self._lock = threading.Lock()

    def get_tiles_for_bbox(self, minx: float, miny: float, maxx: float, maxy: float) -> list[LoadedObjTile]:
        tx0 = int(math.floor((minx - self.ox) / self.tile_size))
        tx1 = int(math.floor((maxx - self.ox) / self.tile_size))
        ty0 = int(math.floor((miny - self.oy) / self.tile_size))
        ty1 = int(math.floor((maxy - self.oy) / self.tile_size))
        out: list[LoadedObjTile] = []
        with self._lock:
            for tx in range(tx0, tx1 + 1):
                for ty in range(ty0, ty1 + 1):
                    key = (tx, ty)
                    if key not in self._cache:
                        fname = f"merged_Tile_{tx:+04d}_{ty:+04d}.obj"
                        p = self.obj_dir / fname
                        if p.exists():
                            if len(self._order) >= self.max_tiles:
                                old = self._order.pop(0)
                                self._cache.pop(old, None)
                            self._cache[key] = load_obj_tile(p)
                            self._order.append(key)
                        else:
                            self._cache[key] = None
                    tile = self._cache[key]
                    if tile is not None:
                        out.append(tile)
        return out


def select_top_facade_walls(
    poly: Polygon,
    neighbor_tree: STRtree | None = None,
    all_polys: list[Polygon] | None = None,
    self_idx: int = -1,
    top_k: int = 2,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """Select top-k unobstructed exterior walls of `poly` with diverse facing directions."""
    from shapely.geometry.polygon import orient
    p_ccw = orient(poly, sign=1.0)
    coords = np.asarray(p_ccw.exterior.coords[:-1], dtype=np.float64)
    n = len(coords)
    cands: list[tuple[float, np.ndarray, np.ndarray, np.ndarray, float]] = []

    for i in range(n):
        p0 = coords[i]
        p1 = coords[(i + 1) % n]
        dv = p1 - p0
        L = float(np.hypot(dv[0], dv[1]))
        if L < 2.0:
            continue
        out_n = np.array([dv[1] / L, -dv[0] / L], dtype=np.float64)
        mid = 0.5 * (p0 + p1)
        clearance = 18.0
        if neighbor_tree is not None and all_polys is not None:
            ray = LineString([mid + out_n * 0.5, mid + out_n * 18.0])
            for ni in neighbor_tree.query(ray):
                if int(ni) == self_idx:
                    continue
                if all_polys[int(ni)].intersects(ray):
                    d = float(Point(mid).distance(all_polys[int(ni)]))
                    clearance = min(clearance, d)
        score = min(L, 40.0) * (0.3 + 0.7 * min(clearance / 12.0, 1.0))
        cands.append((score, p0, p1, out_n, L))

    if not cands:
        return [(coords[0], coords[1], np.array([1.0, 0.0]), 1.0)]

    cands.sort(key=lambda x: x[0], reverse=True)
    picked: list[tuple[np.ndarray, np.ndarray, np.ndarray, float]] = [cands[0][1:]]
    for _, p0, p1, out_n, L in cands[1:]:
        if len(picked) >= top_k:
            break
        # Prefer a different facing side (e.g. opposite wall or perpendicular wall, dot < 0.5)
        if all(float(np.dot(out_n, prev[2])) < 0.5 for prev in picked):
            picked.append((p0, p1, out_n, L))
    return picked


def select_best_facade_wall(
    poly: Polygon,
    neighbor_tree: STRtree | None = None,
    all_polys: list[Polygon] | None = None,
    self_idx: int = -1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Select the single longest unobstructed exterior wall of `poly`."""
    return select_top_facade_walls(poly, neighbor_tree, all_polys, self_idx, top_k=1)[0]


def _score_facade_image_quality(img: np.ndarray, bg_val: int = 235) -> tuple[float, float, float]:
    """Score rendered facade cleanliness: high non-background fill & low green-tree occlusion."""
    # Focus on central 80% width and middle/lower 80% height where windows live
    h, w = img.shape[:2]
    sub = img[int(0.10 * h) : int(0.92 * h), int(0.08 * w) : int(0.92 * w)]
    if sub.size == 0:
        return 0.0, 0.0, 1.0
    is_bg = (sub[:, :, 0] == bg_val) & (sub[:, :, 1] == bg_val) & (sub[:, :, 2] == bg_val)
    fill_ratio = float((~is_bg).mean())
    r = sub[:, :, 0].astype(np.int16)
    g = sub[:, :, 1].astype(np.int16)
    b = sub[:, :, 2].astype(np.int16)
    is_tree = (~is_bg) & (g > r + 10) & (g > b + 10) & (g < 165)
    tree_ratio = float(is_tree.mean())
    score = fill_ratio - 0.85 * tree_ratio
    return score, fill_ratio, tree_ratio


def _render_single_wall_from_obj(
    p0_w: np.ndarray,
    p1_w: np.ndarray,
    out_n: np.ndarray,
    wall_len: float,
    z_ground: float,
    z_ridge: float,
    tile_cache: ObjTileCache,
    px_res_m: float = 0.05,
    max_w: int = 640,
    max_h: int = 420,
) -> np.ndarray | None:
    """Render one specific wall `(p0_w -> p1_w, outward normal out_n)` from OBJ tiles."""

    # Local OBJ coordinates for wall start, unit tangent `u_dir`, outward normal `out_n`
    p0_loc = np.array([p0_w[0] - tile_cache.ox, p0_w[1] - tile_cache.oy], dtype=np.float64)
    p1_loc = np.array([p1_w[0] - tile_cache.ox, p1_w[1] - tile_cache.oy], dtype=np.float64)
    u_dir = (p1_loc - p0_loc) / max(wall_len, 1e-6)

    z_lo_loc = (z_ground - tile_cache.oz) - 1.5
    z_hi_loc = (z_ridge - tile_cache.oz) + 2.5
    # Cap wall span if ultra-long (>45m) around the center of the wall so windows stay large & crisp
    if wall_len > 42.0:
        c_u = 0.5 * wall_len
        u_min, u_max = c_u - 21.0, c_u + 21.0
    else:
        pad_u = min(3.0, 0.12 * wall_len)
        u_min, u_max = -pad_u, wall_len + pad_u

    span_u = u_max - u_min
    span_z = max(z_hi_loc - z_lo_loc, 4.0)

    # Adaptive pixel resolution fitting cleanly inside max_w x max_h
    res = max(px_res_m, span_u / max_w, span_z / max_h)
    img_w = max(64, int(round(span_u / res)))
    img_h = max(64, int(round(span_z / res)))

    # Fetch overlapping OBJ tiles in the narrow wall slab (d in [-3.5m, +6.5m])
    slab_pts = [
        p0_w + u_dir * u_min - out_n * 3.5,
        p0_w + u_dir * u_max - out_n * 3.5,
        p0_w + u_dir * u_min + out_n * 6.5,
        p0_w + u_dir * u_max + out_n * 6.5,
    ]
    xs_s = [pt[0] for pt in slab_pts]
    ys_s = [pt[1] for pt in slab_pts]
    tiles = tile_cache.get_tiles_for_bbox(min(xs_s), min(ys_s), max(xs_s), max(ys_s))
    if not tiles:
        return None

    img = np.full((img_h, img_w, 3), 235, dtype=np.uint8)  # light sky-grey background
    zbuf = np.full((img_h, img_w), -1e9, dtype=np.float32)  # larger `d` (closer to camera) wins!
    rendered_any = False

    u_dir_f = u_dir.astype(np.float32)
    out_n_f = out_n.astype(np.float32)
    p0_f = p0_loc.astype(np.float32)

    for tile in tiles:
        V = tile.verts  # (Nv, 3)
        rel_xy = V[:, :2] - p0_f[None, :]
        u_all = rel_xy[:, 0] * u_dir_f[0] + rel_xy[:, 1] * u_dir_f[1]
        d_all = rel_xy[:, 0] * out_n_f[0] + rel_xy[:, 1] * out_n_f[1]
        z_all = V[:, 2]

        # Fast vertex/triangle culling to wall slab
        fv = tile.faces_v
        tri_u = u_all[fv]  # (Nf, 3)
        tri_d = d_all[fv]
        tri_z = z_all[fv]

        keep = (
            (tri_u.max(axis=1) >= u_min)
            & (tri_u.min(axis=1) <= u_max)
            & (tri_d.max(axis=1) >= -3.5)
            & (tri_d.min(axis=1) <= 6.5)
            & (tri_z.max(axis=1) >= z_lo_loc)
            & (tri_z.min(axis=1) <= z_hi_loc)
        )
        f_idx = np.nonzero(keep)[0]
        if len(f_idx) == 0:
            continue

        # Project kept triangles to screen pixel coordinates (sx, sy, depth=d)
        tu = tri_u[f_idx]
        tz = tri_z[f_idx]
        td = tri_d[f_idx]
        sx = (tu - u_min) / res
        sy = (z_hi_loc - tz) / res  # top of image = z_hi_loc (upright!)

        fvt = tile.faces_vt[f_idx]
        tuv = tile.uvs[fvt]  # (K, 3, 2)
        fmat = tile.faces_mat[f_idx]

        # Rasterize kept triangles (typically only 1,500..8,000 tiny triangles -> ~0.08s in NumPy!)
        for k in range(len(f_idx)):
            x0, x1, x2 = float(sx[k, 0]), float(sx[k, 1]), float(sx[k, 2])
            y0, y1, y2 = float(sy[k, 0]), float(sy[k, 1]), float(sy[k, 2])
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 0.25:
                continue

            ix0 = max(0, int(math.floor(min(x0, x1, x2))))
            ix1 = min(img_w - 1, int(math.ceil(max(x0, x1, x2))))
            iy0 = max(0, int(math.floor(min(y0, y1, y2))))
            iy1 = min(img_h - 1, int(math.ceil(max(y0, y1, y2))))
            if ix1 < ix0 or iy1 < iy0:
                continue

            gx = np.arange(ix0, ix1 + 1, dtype=np.float32) + 0.5
            gy = np.arange(iy0, iy1 + 1, dtype=np.float32) + 0.5
            px, py = np.meshgrid(gx, gy)

            inv_a = 1.0 / area
            w0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv_a
            w1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv_a
            w2 = 1.0 - w0 - w1
            inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
            if not np.any(inside):
                continue

            d_val = w0 * td[k, 0] + w1 * td[k, 1] + w2 * td[k, 2]
            zb_sub = zbuf[iy0 : iy1 + 1, ix0 : ix1 + 1]
            vis = inside & (d_val > zb_sub)
            if not np.any(vis):
                continue

            zb_sub[vis] = d_val[vis]
            tex = tile.textures[int(fmat[k])]
            th, tw = tex.shape[:2]
            uv_u = w0[vis] * tuv[k, 0, 0] + w1[vis] * tuv[k, 1, 0] + w2[vis] * tuv[k, 2, 0]
            uv_v = w0[vis] * tuv[k, 0, 1] + w1[vis] * tuv[k, 1, 1] + w2[vis] * tuv[k, 2, 1]
            tx_i = np.clip((uv_u * (tw - 1)).astype(np.int32), 0, tw - 1)
            ty_i = np.clip(((1.0 - uv_v) * (th - 1)).astype(np.int32), 0, th - 1)
            img[iy0 : iy1 + 1, ix0 : ix1 + 1][vis] = tex[ty_i, tx_i]
            rendered_any = True

    return img if rendered_any else None


def render_building_facade_from_obj(
    poly: Polygon,
    z_ground: float,
    z_ridge: float,
    tile_cache: ObjTileCache,
    neighbor_tree: STRtree | None = None,
    all_polys: list[Polygon] | None = None,
    self_idx: int = -1,
    px_res_m: float = 0.05,
    max_w: int = 640,
    max_h: int = 420,
    dual_side: bool = True,
) -> np.ndarray | None:
    """Render an upright orthographic textured facade with automatic dual-side occlusion fallback."""
    walls = select_top_facade_walls(poly, neighbor_tree, all_polys, self_idx, top_k=(2 if dual_side else 1))
    best_img: np.ndarray | None = None
    best_score = -1e9

    for wi, (p0_w, p1_w, out_n, wall_len) in enumerate(walls):
        img = _render_single_wall_from_obj(
            p0_w, p1_w, out_n, wall_len, z_ground, z_ridge, tile_cache,
            px_res_m=px_res_m, max_w=max_w, max_h=max_h,
        )
        if img is None:
            continue
        score, fill_r, tree_r = _score_facade_image_quality(img)
        if score > best_score:
            best_score = score
            best_img = img
        # Fast exit: if primary wall is already crisp & unobstructed, skip rendering wall 2!
        if wi == 0 and fill_r >= 0.72 and tree_r <= 0.12:
            break

    return best_img
