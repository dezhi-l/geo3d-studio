"""Minimal 2-Channel Pure-3D HiSup Building Vectorization (`[log1p(HAG_bldg), log1p(HAG_all)]`).

Zero RGB, Zero DOM, Zero DINOv3, Zero handcrafted Sobel/dHAG gradients (~85 MB ResNet34-FPN):
  - Ch0: `log1p(HAG_bldg)` — Class-6 roof TIN-HAG ONLY (Class-5 vegetation strictly stripped);
  - Ch1: `log1p(HAG_all)`  — full Delaunay TIN HAG (building-priority; always kept to rescue SPT misses).
  - 4 HiSup heads: `body`, `party` (shared wall between touching houses), `junc` (roof corners), `afm`.
  - Polygon decoder (`decode_hisup_polygons`): splits adjacent buildings via `Body - Party Wall` + Voronoi,
    snaps learned junctions to contours, and injects salient contour corners (> 35 deg) whenever no
    junction peak lands within 1.5m — preventing diagonal corner clipping when a single corner is missed.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from shapely.geometry import Polygon
from torchvision.models import ResNet34_Weights, resnet34

from .cad_vectorize import export_dxf, geom_stats
from .dinov3_fusion import eval_tin_dtm, rasterize_las_geo_0p2m


class HiSup2ChHAGNet(nn.Module):
    """Minimal 2-channel Pure-3D ResNet34-FPN + FineConv -> 4 HiSup heads (`body, party, junc, afm`)."""

    def __init__(self, fpn_dim: int = 128, pretrained: bool = True):
        super().__init__()
        self.fpn_dim = int(fpn_dim)
        weights = ResNet34_Weights.DEFAULT if pretrained else None
        enc = resnet34(weights=weights)
        old_w = enc.conv1.weight.data
        new_conv1 = nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
        if pretrained:
            with torch.no_grad():
                mean_w = old_w.mean(dim=1, keepdim=True)
                new_conv1.weight[:] = mean_w.repeat(1, 2, 1, 1) * 1.5
        enc.conv1 = new_conv1

        self.stem = nn.Sequential(enc.conv1, enc.bn1, enc.relu)
        self.pool = enc.maxpool
        self.layer1 = enc.layer1
        self.layer2 = enc.layer2
        self.layer3 = enc.layer3
        self.layer4 = enc.layer4

        self.fine_conv = nn.Sequential(
            nn.Conv2d(2, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.lat4 = nn.Conv2d(512, fpn_dim, 1)
        self.lat3 = nn.Conv2d(256, fpn_dim, 1)
        self.lat2 = nn.Conv2d(128, fpn_dim, 1)
        self.lat1 = nn.Conv2d(64, fpn_dim, 1)

        self.fuse = nn.Sequential(
            nn.Conv2d(fpn_dim + 32, 96, 3, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.GELU(),
            nn.Conv2d(96, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
        )
        self.head_body = nn.Conv2d(64, 1, 1)
        self.head_party = nn.Conv2d(64, 1, 1)
        self.head_junc = nn.Conv2d(64, 1, 1)
        self.head_afm = nn.Conv2d(64, 2, 1)

    def forward(self, x: torch.Tensor, bldg_drop_p: float = 0.0) -> dict[str, torch.Tensor]:
        if self.training and bldg_drop_p > 0.0:
            # Drop ch0 (HAG_bldg) while ALWAYS keeping ch1 (HAG_all) to teach missed-roof rescue
            keep = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) >= bldg_drop_p).float()
            x = torch.cat([x[:, :1] * keep, x[:, 1:]], dim=1)

        f0 = self.fine_conv(x)
        c1 = self.stem(x)
        c2 = self.layer1(self.pool(c1))
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.lat4(c5)
        p4 = self.lat3(c4) + F.interpolate(p5, size=c4.shape[-2:], mode="bilinear", align_corners=False)
        p3 = self.lat2(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.lat1(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)

        p_up = F.interpolate(p2, size=x.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(torch.cat([p_up, f0], dim=1))
        return dict(
            body=self.head_body(feat),
            party=self.head_party(feat),
            junc=self.head_junc(feat),
            afm=torch.tanh(self.head_afm(feat)),
        )


def save_hisup_model(path: Path, model: HiSup2ChHAGNet, meta: dict | None = None) -> Path:
    """Persist HiSup2ChHAGNet weights & metadata."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "name": "HiSup2ChHAGNet_0p2m",
        "fpn_dim": int(model.fpn_dim),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }, path)
    return path


def load_hisup_model(path: Path, device: torch.device | None = None) -> tuple[HiSup2ChHAGNet, dict]:
    """Load persisted HiSup2ChHAGNet checkpoint (offline, pretrained=False)."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = HiSup2ChHAGNet(fpn_dim=int(ck.get("fpn_dim", 128)), pretrained=False).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck.get("meta", {})


def build_2ch_hag_input(
    xyz: np.ndarray,
    cls: np.ndarray,
    grid_cfg: dict | None = None,
    res_m: float = 0.2,
    pad_m: float = 2.0,
) -> dict:
    """Build 2-channel physical input `[log1p(HAG_bldg), log1p(HAG_all)]` at `res_m` (default 0.2m/px).

    If `grid_cfg is None`, automatically constructs a tight 16px-aligned grid around `xyz`.
    """
    if grid_cfg is None:
        x0 = float(np.floor(xyz[:, 0].min() - pad_m))
        y0 = float(np.floor(xyz[:, 1].min() - pad_m))
        x1 = float(np.ceil(xyz[:, 0].max() + pad_m))
        y1 = float(np.ceil(xyz[:, 1].max() + pad_m))
        w2 = max(32, int(np.ceil((x1 - x0) / res_m / 16.0)) * 16)
        h2 = max(32, int(np.ceil((y1 - y0) / res_m / 16.0)) * 16)
        grid_cfg = dict(X0=x0, Y0=y0, G=res_m / 2.0, H=h2 * 2, W=w2 * 2)

    ras = rasterize_las_geo_0p2m(xyz, cls, grid_cfg, res_m=res_m, building_priority=True)
    hag_all = ras["geo"][0]
    hag_bldg = np.where(ras["spt_bldg"], hag_all, 0.0).astype(np.float32)
    x2 = np.stack([hag_bldg, hag_all], axis=0).astype(np.float32)
    return dict(
        x2=x2,
        has_pts=ras["has_pts"],
        hag=ras["hag"],
        spt_bldg=ras["spt_bldg"],
        dtm_verts=ras["dtm_verts"],
        grid_cfg=grid_cfg,
        res_m=res_m,
    )


@torch.inference_mode()
def predict_hisup_sliding_window(
    x2: np.ndarray,
    has_pts: np.ndarray,
    model: HiSup2ChHAGNet,
    tile_size: int = 512,
    stride: int = 256,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """50%-overlap Hann-blended sliding-window inference -> `(body_prob, party_prob, junc_prob)`."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    _, H, W = x2.shape

    # Pad small inputs cleanly to at least `min_tile` (multiple of 32 for ResNet34 FPN)
    th = min(tile_size, max(64, int(np.ceil(H / 32.0)) * 32))
    tw = min(tile_size, max(64, int(np.ceil(W / 32.0)) * 32))
    pad_h = max(0, th - H)
    pad_w = max(0, tw - W)
    if pad_h > 0 or pad_w > 0:
        x_in = np.pad(x2, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
    else:
        x_in = x2
    Hp, Wp = x_in.shape[1], x_in.shape[2]

    ys = list(range(0, Hp - th + 1, stride))
    if not ys or ys[-1] != Hp - th:
        ys.append(Hp - th)
    xs = list(range(0, Wp - tw + 1, stride))
    if not xs or xs[-1] != Wp - tw:
        xs.append(Wp - tw)

    wy = (0.05 + 0.95 * np.hanning(th)).astype(np.float32)
    wx = (0.05 + 0.95 * np.hanning(tw)).astype(np.float32)
    win = np.outer(wy, wx).astype(np.float32)

    acc_b = np.zeros((Hp, Wp), dtype=np.float32)
    acc_p = np.zeros((Hp, Wp), dtype=np.float32)
    acc_j = np.zeros((Hp, Wp), dtype=np.float32)
    acc_w = np.zeros((Hp, Wp), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            xt = torch.from_numpy(x_in[:, y0 : y0 + th, x0 : x0 + tw]).unsqueeze(0).to(device)
            o = model(xt)
            acc_b[y0 : y0 + th, x0 : x0 + tw] += torch.sigmoid(o["body"])[0, 0].cpu().numpy() * win
            acc_p[y0 : y0 + th, x0 : x0 + tw] += torch.sigmoid(o["party"])[0, 0].cpu().numpy() * win
            acc_j[y0 : y0 + th, x0 : x0 + tw] += torch.sigmoid(o["junc"])[0, 0].cpu().numpy() * win
            acc_w[y0 : y0 + th, x0 : x0 + tw] += win

    w_safe = np.maximum(acc_w[:H, :W], 1e-6)
    pb = (acc_b[:H, :W] / w_safe).astype(np.float32)
    pp = (acc_p[:H, :W] / w_safe).astype(np.float32)
    pj = (acc_j[:H, :W] / w_safe).astype(np.float32)
    pb[~has_pts] = 0.0
    pp[~has_pts] = 0.0
    pj[~has_pts] = 0.0
    return pb, pp, pj


def _salient_contour_corners(cnt: np.ndarray, res_m: float, angle_deg: float = 35.0) -> np.ndarray:
    """Extract salient turning corners (> `angle_deg`) from a 2D building contour via approxPolyDP."""
    dp = cv2.approxPolyDP(cnt.astype(np.float32), 0.55 / res_m, True)[:, 0, :].astype(np.float64)
    n = len(dp)
    if n < 3:
        return np.zeros((0, 2), dtype=np.float64)
    cos_thr = float(np.cos(np.radians(angle_deg)))
    salient = []
    for i in range(n):
        v1 = dp[i] - dp[(i - 1) % n]
        v2 = dp[(i + 1) % n] - dp[i]
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 > 1e-3 and l2 > 1e-3 and float(np.dot(v1, v2) / (l1 * l2)) < cos_thr:
            salient.append(dp[i])
    return np.asarray(salient, dtype=np.float64).reshape(-1, 2)


def decode_hisup_polygons(
    body_prob: np.ndarray,
    party_prob: np.ndarray,
    junc_prob: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = 0.2,
    body_thresh: float = 0.50,
    party_thresh: float = 0.35,
    junc_thresh: float = 0.25,
    min_area_m2: float = 5.0,
    corner_fallback_angle_deg: float = 35.0,
    corner_fallback_dist_m: float = 1.5,
) -> tuple[list[Polygon], np.ndarray]:
    """Decode HiSup `(body, party, junc)` into crisp zero-gap building polygons with salient-corner fallback.

    Corner-fallback fix:
      Any salient `approxPolyDP` contour corner (turning angle > `corner_fallback_angle_deg`) that has no
      predicted junction peak within `corner_fallback_dist_m` is automatically injected, eliminating diagonal
      corner clipping when a single roof corner peak is missed.
    """
    H, W = body_prob.shape
    body = body_prob >= body_thresh
    if not np.any(body):
        return [], np.zeros((0, 2), dtype=np.float64)

    j_max = maximum_filter(junc_prob, size=5)
    is_pk = (junc_prob == j_max) & (junc_prob >= junc_thresh)
    py_j, px_j = np.where(is_pk)
    junc_px = np.stack([px_j.astype(np.float64), py_j.astype(np.float64)], axis=1) if len(px_j) > 0 else np.zeros((0, 2))
    junc_world = (
        np.stack([x0 + (junc_px[:, 0] + 0.5) * res_m, y0 + (junc_px[:, 1] + 0.5) * res_m], axis=1)
        if len(junc_px) > 0
        else np.zeros((0, 2))
    )

    party_cut = party_prob >= party_thresh
    cores = body & (~party_cut)
    cores = cv2.morphologyEx(cores.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)

    min_core_px = max(12, int(round(3.0 / (res_m * res_m))))
    valid_cids = [c for c in range(1, n_cc) if stats[c, cv2.CC_STAT_AREA] >= min_core_px]

    inst_map = np.zeros((H, W), dtype=np.int32)
    if valid_cids:
        cy_all, cx_all = np.where(np.isin(cc, valid_cids))
        c_lbls = cc[cy_all, cx_all]
        core_tree = cKDTree(np.stack([cx_all, cy_all], axis=1).astype(np.float32))
        by, bx = np.where(body)
        dists, ni = core_tree.query(np.stack([bx, by], axis=1).astype(np.float32), workers=-1)
        ok = dists <= (2.5 / res_m)
        inst_map[by[ok], bx[ok]] = c_lbls[ni[ok]]

    polys: list[Polygon] = []
    snap_r_px = 1.6 / res_m
    fallback_r_px = corner_fallback_dist_m / res_m

    for cid in valid_cids:
        im = (inst_map == cid).astype(np.uint8)
        if float(im.sum()) * (res_m * res_m) < min_area_m2:
            continue
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(im, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
        if len(cnt) < 8:
            continue

        poly = None
        cnt_tree = cKDTree(cnt)

        # Gather predicted junctions snapped within `snap_r_px` of this building's contour
        snapped_j = np.zeros((0, 2), dtype=np.float64)
        if len(junc_px) > 0:
            x_mn, y_mn = cnt.min(axis=0) - snap_r_px
            x_mx, y_mx = cnt.max(axis=0) + snap_r_px
            m_box = (
                (junc_px[:, 0] >= x_mn) & (junc_px[:, 0] <= x_mx)
                & (junc_px[:, 1] >= y_mn) & (junc_px[:, 1] <= y_mx)
            )
            cand_j = junc_px[m_box]
            if len(cand_j) > 0:
                d_c, _ = cnt_tree.query(cand_j)
                snapped_j = cand_j[d_c <= snap_r_px]

        # Corner-fallback fix: inject salient contour corners (> 35 deg) missing a junction within 1.5m
        salient = _salient_contour_corners(cnt, res_m=res_m, angle_deg=corner_fallback_angle_deg)
        if len(snapped_j) > 0 and len(salient) > 0:
            sj_tree = cKDTree(snapped_j)
            d_s, _ = sj_tree.query(salient)
            missing = salient[d_s > fallback_r_px]
            combined = np.vstack([snapped_j, missing]) if len(missing) > 0 else snapped_j
        elif len(snapped_j) > 0:
            combined = snapped_j
        else:
            combined = salient

        if len(combined) >= 3:
            _, idx_c = cnt_tree.query(combined)
            ordered = combined[np.argsort(idx_c)]
            clean = []
            for pt in ordered:
                if not clean or float(np.linalg.norm(pt - clean[-1])) >= (0.6 / res_m):
                    clean.append(pt)
            if len(clean) >= 2 and float(np.linalg.norm(clean[0] - clean[-1])) < (0.6 / res_m):
                clean.pop()
            if len(clean) >= 3:
                pts_arr = np.asarray(clean, dtype=np.float64)
                kept = []
                n = len(pts_arr)
                for i in range(n):
                    v1 = pts_arr[i] - pts_arr[(i - 1) % n]
                    v2 = pts_arr[(i + 1) % n] - pts_arr[i]
                    l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                    if l1 > 1e-3 and l2 > 1e-3 and float(np.dot(v1, v2) / (l1 * l2)) < 0.96:
                        kept.append(pts_arr[i])
                if len(kept) >= 3:
                    w_pts = np.stack(
                        [x0 + (np.array(kept)[:, 0] + 0.5) * res_m, y0 + (np.array(kept)[:, 1] + 0.5) * res_m],
                        axis=1,
                    )
                    p_cand = Polygon(w_pts).buffer(0)
                    if isinstance(p_cand, Polygon) and not p_cand.is_empty and p_cand.area >= min_area_m2:
                        pm = np.zeros_like(im)
                        cv2.fillPoly(pm, [np.round(np.array(kept)).astype(np.int32)], 1)
                        inter = int(((pm > 0) & (im > 0)).sum())
                        union = int(((pm > 0) | (im > 0)).sum())
                        if union > 0 and (inter / union) >= 0.72:
                            poly = p_cand

        if poly is None:
            rect = cv2.minAreaRect(cnt.astype(np.float32))
            box_p = cv2.boxPoints(rect)
            bm = np.zeros_like(im)
            cv2.fillPoly(bm, [np.round(box_p).astype(np.int32)], 1)
            inter = int(((bm > 0) & (im > 0)).sum())
            union = int(((bm > 0) | (im > 0)).sum())
            if union > 0 and (inter / union) >= 0.78:
                w_pts = np.stack([x0 + (box_p[:, 0] + 0.5) * res_m, y0 + (box_p[:, 1] + 0.5) * res_m], axis=1)
                poly = Polygon(w_pts).buffer(0)
            else:
                dp = cv2.approxPolyDP(cnt.astype(np.float32), 0.7 / res_m, True)[:, 0, :]
                if len(dp) >= 3:
                    w_pts = np.stack([x0 + (dp[:, 0] + 0.5) * res_m, y0 + (dp[:, 1] + 0.5) * res_m], axis=1)
                    poly = Polygon(w_pts).buffer(0)

        if poly is not None and not poly.is_empty:
            for gp in ([poly] if poly.geom_type == "Polygon" else list(poly.geoms)):
                if gp.area >= min_area_m2:
                    polys.append(gp)

    return polys, junc_world


def rasterize_polygons(polys: list[Polygon], roi: tuple[float, float, float, float], res_m: float = 0.2) -> np.ndarray:
    """Rasterize world-coordinate polygons onto a `(H, W)` boolean mask covering `roi=(x0, y0, x1, y1)`."""
    rx0, ry0, rx1, ry1 = roi
    W = int(round((rx1 - rx0) / res_m))
    H = int(round((ry1 - ry0) / res_m))
    m = np.zeros((H, W), dtype=np.uint8)
    for p in polys:
        if p is None or p.is_empty:
            continue
        ext = np.asarray(p.exterior.coords, dtype=np.float64)
        pts = np.stack([(ext[:, 0] - rx0) / res_m, (ext[:, 1] - ry0) / res_m], axis=1)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
    return m > 0


def export_hisup_cad(
    polys: list[Polygon],
    xyz: np.ndarray,
    cls: np.ndarray,
    dtm_verts: tuple[np.ndarray, np.ndarray] | None,
    out_dir: Path,
    prefix: str,
    crs: str = "EPSG:4548",
    min_hag_m: float = 1.8,
) -> tuple[Path, gpd.GeoDataFrame]:
    """Attach 3D roof/ground elevation attributes (`h_roof_m, h_gnd_m, hag_m, area_m2`) and export GPKG/GeoJSON/DXF."""
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Prefer Class-6 roof points for h_roof_m (strided to <=300k pts for <2s full-scene export)
    mb = cls == 6
    m_ng = cls != 2
    roof_xyz = xyz[mb] if np.any(mb) else xyz[m_ng]
    if len(roof_xyz) > 300_000:
        roof_xyz = roof_xyz[:: max(1, len(roof_xyz) // 300_000)]
    roof_tree = cKDTree(roof_xyz[:, :2]) if len(roof_xyz) > 0 else None
    ng_xyz = xyz[m_ng]
    if len(ng_xyz) > 300_000:
        ng_xyz = ng_xyz[:: max(1, len(ng_xyz) // 300_000)]
    ng_tree = cKDTree(ng_xyz[:, :2]) if len(ng_xyz) > 0 else None

    valid_polys = [p for p in polys if p is not None and not p.is_empty]
    if valid_polys and dtm_verts is not None:
        cents = np.array([[p.centroid.x, p.centroid.y] for p in valid_polys], dtype=np.float64)
        h_gnds = eval_tin_dtm(cents, dtm_verts)
    else:
        h_gnds = np.zeros(len(valid_polys), dtype=np.float64)

    rows = []
    for p, h_gnd_v in zip(valid_polys, h_gnds):
        cx, cy = p.centroid.x, p.centroid.y
        h_gnd = float(h_gnd_v)
        x0p, y0p, x1p, y1p = p.bounds
        rad = max(1.0, 0.5 * float(np.hypot(x1p - x0p, y1p - y0p)))

        h_roof = h_gnd + 3.0
        if roof_tree is not None:
            idxs = roof_tree.query_ball_point([cx, cy], rad)
            if idxs:
                h_roof = float(np.percentile(roof_xyz[idxs, 2], 75))
            elif ng_tree is not None:
                idxs_ng = ng_tree.query_ball_point([cx, cy], rad)
                if idxs_ng:
                    h_roof = float(np.percentile(ng_xyz[idxs_ng, 2], 75))

        hag_val = h_roof - h_gnd
        if min_hag_m > 0.0 and hag_val < min_hag_m:
            continue
        rows.append(dict(
            geometry=p,
            area_m2=round(float(p.area), 2),
            h_roof_m=round(h_roof, 2),
            h_gnd_m=round(h_gnd, 2),
            hag_m=round(max(1.5, hag_val), 2),
            n_verts=len(p.exterior.coords) - 1,
        ))

    gdf = gpd.GeoDataFrame(rows, crs=crs)
    gdf.insert(0, "bldg_id", np.arange(1, len(gdf) + 1))

    p_gpkg = out_dir / f"{prefix}.gpkg"
    gdf.to_file(p_gpkg, driver="GPKG")
    gdf.to_file(out_dir / f"{prefix}.geojson", driver="GeoJSON")
    export_dxf(out_dir / f"{prefix}.dxf", gdf)
    st = geom_stats(list(gdf.geometry))
    print(
        f"[HiSup-CAD] Exported {st['n']} polys in {time.time()-t0:.1f}s "
        f"(mean_verts={st['mean_verts']:.2f}, oblique={st['oblique_pct']:.1f}%) -> {p_gpkg}",
        flush=True,
    )
    return p_gpkg, gdf
