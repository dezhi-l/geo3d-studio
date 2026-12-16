"""Experimental Stage (branch exp/dinov3-tin-hag):
Frozen DINOv3-SAT-493M (ViT-L/16) + Delaunay TIN HAG + SPT 3-Class Soft Fusion Head.

Why:
  - Keeps 100% of the full orthophoto intact for DINOv3-SAT (never pre-deletes SPT vegetation,
    so DINOv3 can rescue the 94.5% of missed roofs that pure-3D SPT misclassified as vegetation).
  - Fuses DINOv3 dense semantic patch tokens with 3D `log1p(TIN-HAG)` and SPT 3-class priors
    in a lightweight 2D decoder with 3D-channel modality dropout (zero hard thresholds).
"""
from __future__ import annotations

import glob
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file
from scipy.interpolate import LinearNDInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.spatial import cKDTree
from transformers import DINOv3ViTConfig, DINOv3ViTModel

SAT493M_MEAN = (0.430, 0.411, 0.296)
SAT493M_STD = (0.213, 0.156, 0.143)
DEFAULT_DINOV3_SAT_GLOB = (
    "/Users/daryl/.cache/huggingface/hub/models--facebook--dinov3-vitl16-pretrain-sat493m/snapshots/*/model.safetensors"
)


def find_local_dinov3_sat() -> Path:
    matches = sorted(glob.glob(DEFAULT_DINOV3_SAT_GLOB))
    if not matches:
        raise FileNotFoundError(f"Local DINOv3-SAT safetensors not found at {DEFAULT_DINOV3_SAT_GLOB}")
    return Path(matches[0])


class DINOv3SatExtractor(nn.Module):
    """Frozen Meta DINOv3-ViT-L/16 pretrained on SAT-493M satellite imagery."""

    def __init__(self, weights_path: Path | None = None, device: torch.device | None = None):
        super().__init__()
        if weights_path is None:
            weights_path = find_local_dinov3_sat()
        if device is None:
            device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device
        cfg = DINOv3ViTConfig(
            hidden_size=1024,
            intermediate_size=4096,
            num_hidden_layers=24,
            num_attention_heads=16,
            patch_size=16,
            num_register_tokens=4,
            hidden_act="gelu",
        )
        self.backbone = DINOv3ViTModel(cfg)
        sd = load_file(str(weights_path))
        self.backbone.load_state_dict(sd, strict=True)
        self.backbone.eval().to(device)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor(SAT493M_MEAN, device=device).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(SAT493M_STD, device=device).view(1, 3, 1, 1))

    @torch.inference_mode()
    def extract_dense(self, rgb_u8: np.ndarray) -> torch.Tensor:
        """Extract dense patch feature map `(1, 1024, H//16, W//16)` on CPU float32 from RGB uint8 `(H, W, 3)`."""
        H, W, _ = rgb_u8.shape
        assert H % 16 == 0 and W % 16 == 0, f"Input H,W must be multiples of 16, got {(H, W)}"
        x = torch.from_numpy(rgb_u8).permute(2, 0, 1).unsqueeze(0).float().to(self.device) / 255.0
        x = (x - self.mean) / self.std
        hs = self.backbone(pixel_values=x).last_hidden_state  # (1, 1 + 4 + (H/16)*(W/16), 1024)
        patches = hs[:, 5:, :]
        gh, gw = H // 16, W // 16
        return patches.transpose(1, 2).reshape(1, 1024, gh, gw).cpu()


class DINOv3TinSptFusionHead(nn.Module):
    """Lightweight multi-modal 2D decoder fusing DINOv3-SAT dense features + TIN-HAG + SPT priors.

    Inputs:
      - dino_feat: `(B, 1024, h, w)` (stride 16 relative to RGB)
      - geo_3d   : `(B, 4, 4*h, 4*w)` = `[log1p(TIN-HAG), spt_gnd, spt_veg, spt_bldg]` (stride 4)
    Output:
      - logits   : `(B, 1, 4*h, 4*w)` building foreground logits
    """

    def __init__(self, dino_dim: int = 1024, geo_dim: int = 4, hid: int = 128):
        super().__init__()
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim, hid, kernel_size=1),
            nn.BatchNorm2d(hid),
            nn.GELU(),
        )
        self.geo_enc = nn.Sequential(
            nn.Conv2d(geo_dim, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(hid + 32, hid, kernel_size=3, padding=1),
            nn.BatchNorm2d(hid),
            nn.GELU(),
            nn.Dropout2d(0.1),
            nn.Conv2d(hid, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(self, dino_feat: torch.Tensor, geo_3d: torch.Tensor, spt_drop_p: float = 0.0) -> torch.Tensor:
        d = self.dino_proj(dino_feat)
        d_up = F.interpolate(d, size=geo_3d.shape[-2:], mode="bilinear", align_corners=False)
        g_in = geo_3d
        if self.training and spt_drop_p > 0.0:
            # Randomly drop SPT 3-class channels (channels 1..3) while keeping TIN-HAG (channel 0)
            # so the head learns to trust DINOv3 + TIN-HAG when SPT misclassifies a roof as Veg!
            keep = (torch.rand((g_in.shape[0], 1, 1, 1), device=g_in.device) >= spt_drop_p).float()
            g_in = torch.cat([g_in[:, :1], g_in[:, 1:] * keep], dim=1)
        g = self.geo_enc(g_in)
        return self.fuse(torch.cat([d_up, g], dim=1))


def save_fusion_head(path: Path, head: DINOv3TinSptFusionHead, meta: dict | None = None) -> Path:
    """Persist DINOv3TinSptFusionHead weights & architecture config."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dino_dim = head.dino_proj[0].in_channels
    hid = head.dino_proj[0].out_channels
    geo_dim = head.geo_enc[0].in_channels
    payload = {
        "name": "DINOv3TinSptFusionHead_0p2m",
        "dino_dim": int(dino_dim),
        "geo_dim": int(geo_dim),
        "hid": int(hid),
        "state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()},
        "meta": meta or {},
    }
    torch.save(payload, path)
    return path


def load_fusion_head(path: Path, device: torch.device | None = None) -> tuple[DINOv3TinSptFusionHead, dict]:
    """Load persisted DINOv3TinSptFusionHead checkpoint."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    head = DINOv3TinSptFusionHead(
        dino_dim=int(ck["dino_dim"]),
        geo_dim=int(ck["geo_dim"]),
        hid=int(ck["hid"]),
    ).to(device)
    head.load_state_dict(ck["state_dict"], strict=True)
    head.eval()
    return head, ck.get("meta", {})


def build_tin_dtm_from_ground_pts(
    gxy: np.ndarray, gz: np.ndarray, grid_m: float = 2.0
) -> tuple[np.ndarray, np.ndarray] | None:
    """Aggregate ground points (Class 2) on a 2.0m grid -> Delaunay TIN DTM control vertices."""
    if len(gxy) < 4:
        return None
    origin = gxy.min(axis=0)
    gx = np.floor((gxy[:, 0] - origin[0]) / grid_m).astype(np.int64)
    gy = np.floor((gxy[:, 1] - origin[1]) / grid_m).astype(np.int64)
    key = gx * 1_000_000 + gy
    _, inv = np.unique(key, return_inverse=True)
    M = int(inv.max()) + 1
    if M < 4:
        return None
    cnt = np.bincount(inv, minlength=M).astype(np.float64)
    ux = np.bincount(inv, weights=gxy[:, 0] - origin[0], minlength=M) / cnt + origin[0]
    uy = np.bincount(inv, weights=gxy[:, 1] - origin[1], minlength=M) / cnt + origin[1]
    uz = np.bincount(inv, weights=gz, minlength=M) / cnt
    return np.stack([ux, uy], axis=1), uz


def eval_tin_dtm(xy: np.ndarray, verts: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
    """Evaluate Delaunay TIN DTM at arbitrary 2D coordinates (nearest-vertex fallback outside hull)."""
    if verts is None or len(xy) == 0:
        return np.zeros(len(xy), dtype=np.float32)
    vxy, vz = verts
    dtm = LinearNDInterpolator(vxy, vz)(xy)
    bad = ~np.isfinite(dtm)
    if bad.any():
        _, ni = cKDTree(vxy).query(xy[bad], workers=-1)
        dtm[bad] = vz[ni]
    return dtm.astype(np.float32)


def rasterize_las_geo_0p2m(
    xyz: np.ndarray,
    cls: np.ndarray,
    grid_cfg: dict,
    res_m: float = 0.2,
    building_priority: bool = True,
) -> dict:
    """Rasterize ASPRS LAS (cls 2=gnd, 5=veg, 6=bldg) onto a 0.2m/px grid with true Delaunay TIN HAG.

    When `building_priority=True` (default), Class-6 roof points (highest Z among Class-6 in each cell)
    override overhanging Class-5 tree canopy points above them — penetrating canopy occlusion without
    exposing lower wall feet or ground. Also closes 1-pixel voxel-spacing pinholes (0.25m -> 0.20m)
    strictly inside the point coverage mask.
    """
    x0, y0, G, H, W = grid_cfg["X0"], grid_cfg["Y0"], grid_cfg["G"], grid_cfg["H"], grid_cfg["W"]
    scale = int(round(res_m / G))
    h2, w2 = H // scale, W // scale

    mg = cls == 2
    verts = build_tin_dtm_from_ground_pts(xyz[mg, :2], xyz[mg, 2], grid_m=2.0)

    px = np.clip(((xyz[:, 0] - x0) / res_m).astype(np.int32), 0, w2 - 1)
    py = np.clip(((xyz[:, 1] - y0) / res_m).astype(np.int32), 0, h2 - 1)

    order = np.argsort(xyz[:, 2])
    cls_grid = np.zeros((h2, w2), dtype=np.uint8)
    z_grid = np.full((h2, w2), np.nan, dtype=np.float32)
    cls_grid[py[order], px[order]] = cls[order]
    z_grid[py[order], px[order]] = xyz[order, 2].astype(np.float32)

    if building_priority:
        mb = cls == 6
        if np.any(mb):
            idx_b = np.flatnonzero(mb)
            ob = idx_b[np.argsort(xyz[idx_b, 2])]
            cls_grid[py[ob], px[ob]] = 6
            z_grid[py[ob], px[ob]] = xyz[ob, 2].astype(np.float32)

    has_pts = cls_grid > 0
    has_closed = cv2.morphologyEx(has_pts.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
    pinholes = has_closed & (~has_pts)
    if pinholes.any() and has_pts.any():
        _, (iy, ix) = distance_transform_edt(~has_pts, return_indices=True)
        cls_grid[pinholes] = cls_grid[iy[pinholes], ix[pinholes]]
        z_grid[pinholes] = z_grid[iy[pinholes], ix[pinholes]]

    hag_grid = np.zeros((h2, w2), dtype=np.float32)
    vy, vx = np.where(has_closed)
    if len(vy) > 0:
        wx = x0 + (vx + 0.5) * res_m
        wy = y0 + (vy + 0.5) * res_m
        dtm = eval_tin_dtm(np.stack([wx, wy], axis=1), verts)
        hag_grid[vy, vx] = np.maximum(0.0, z_grid[vy, vx] - dtm)

    geo = np.zeros((4, h2, w2), dtype=np.float32)
    geo[0] = np.log1p(hag_grid)
    geo[1] = (cls_grid == 2).astype(np.float32)
    geo[2] = (cls_grid == 5).astype(np.float32)
    geo[3] = (cls_grid == 6).astype(np.float32)
    return dict(geo=geo, hag=hag_grid, has_pts=has_closed, spt_bldg=(cls_grid == 6), dtm_verts=verts)


def _tile_starts(length: int, tile_size: int, stride: int) -> list[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, stride))
    if starts[-1] != length - tile_size:
        starts.append(length - tile_size)
    return starts


def _hann_window_2d(size: int) -> np.ndarray:
    w1 = np.hanning(size).astype(np.float32)
    return (0.05 + 0.95 * np.outer(w1, w1)).astype(np.float32)


@torch.inference_mode()
def predict_scene_sliding_window(
    rgb_0p2m: np.ndarray,
    geo_0p2m: np.ndarray,
    head: DINOv3TinSptFusionHead,
    feat_fn: Callable[[np.ndarray], torch.Tensor],
    tile_size: int = 512,
    stride: int = 256,
    device: torch.device | None = None,
) -> np.ndarray:
    """Overlapping 0.2m/px sliding-window inference with 2D Hann blending (eliminates tile seams).

    Args:
      rgb_0p2m : `(H, W, 3)` uint8 orthophoto at 0.2m/px
      geo_0p2m : `(4, H, W)` float32 `[log1p(TIN-HAG), spt_gnd, spt_veg, spt_bldg]` at 0.2m/px
      head     : trained `DINOv3TinSptFusionHead`
      feat_fn  : callable mapping `(tile_h, tile_w, 3)` uint8 -> `(1, dino_dim, tile_h//16, tile_w//16)` tensor
    Returns:
      prob_map : `(H, W)` float32 building probability in `[0, 1]`
    """
    H, W, _ = rgb_0p2m.shape
    assert geo_0p2m.shape == (4, H, W), f"geo_0p2m shape {geo_0p2m.shape} != (4, {H}, {W})"
    if device is None:
        device = next(head.parameters()).device
    head.eval()

    th = min(tile_size, (H // 16) * 16)
    tw = min(tile_size, (W // 16) * 16)
    assert th >= 16 and tw >= 16, f"Scene too small for 16px patch stride: {(H, W)}"

    ys = _tile_starts(H, th, stride)
    xs = _tile_starts(W, tw, stride)
    wy = (0.05 + 0.95 * np.hanning(th)).astype(np.float32)
    wx = (0.05 + 0.95 * np.hanning(tw)).astype(np.float32)
    win = np.outer(wy, wx).astype(np.float32)

    prob_acc = np.zeros((H, W), dtype=np.float32)
    w_acc = np.zeros((H, W), dtype=np.float32)
    for y0 in ys:
        for x0 in xs:
            rgb_t = rgb_0p2m[y0 : y0 + th, x0 : x0 + tw]
            geo_t = torch.from_numpy(geo_0p2m[:, y0 : y0 + th, x0 : x0 + tw]).unsqueeze(0).to(device)
            dino_t = feat_fn(rgb_t).float().to(device)
            logits = head(dino_t, geo_t)
            probs = torch.sigmoid(logits)[0, 0].cpu().numpy()
            prob_acc[y0 : y0 + th, x0 : x0 + tw] += probs * win
            w_acc[y0 : y0 + th, x0 : x0 + tw] += win

    return (prob_acc / np.maximum(w_acc, 1e-6)).astype(np.float32)


def refine_las_with_fusion_mask(
    xyz: np.ndarray,
    cls: np.ndarray,
    prob_map: np.ndarray,
    grid_cfg: dict,
    dtm_verts: tuple[np.ndarray, np.ndarray] | None = None,
    res_m: float = 0.2,
    prob_thresh: float = 0.5,
    min_hag_m: float = 1.5,
    canopy_overhang_dz_m: float = 3.5,
) -> np.ndarray:
    """Back-project 0.2m/px 2D fusion building mask onto 3D ASPRS LAS labels with physical 3D guards.

    Rules:
      1. Ground (`cls == 2`) and low points (`HAG < min_hag_m`) are NEVER converted to Building;
      2. Non-ground `Veg (5)` inside `prob_map >= prob_thresh` with `HAG >= min_hag_m` is rescued to
         `Building (6)`, EXCEPT tall overhanging tree canopy floating `> canopy_overhang_dz_m` above
         the lowest non-ground surface in the same `(x, y)` cell;
      3. `Building (6)` outside `prob_map >= prob_thresh` is pruned back to `Veg (5)`.
    """
    x0, y0 = grid_cfg["X0"], grid_cfg["Y0"]
    h2, w2 = prob_map.shape
    px = np.clip(((xyz[:, 0] - x0) / res_m).astype(np.int32), 0, w2 - 1)
    py = np.clip(((xyz[:, 1] - y0) / res_m).astype(np.int32), 0, h2 - 1)
    in_bldg = prob_map[py, px] >= prob_thresh

    if dtm_verts is None:
        mg = cls == 2
        dtm_verts = build_tin_dtm_from_ground_pts(xyz[mg, :2], xyz[mg, 2], grid_m=2.0)
    dtm = eval_tin_dtm(xyz[:, :2], dtm_verts)
    pt_hag = np.maximum(0.0, xyz[:, 2].astype(np.float32) - dtm)

    out_cls = cls.copy()
    # Prune false-positive building points outside fusion mask -> Veg (5)
    out_cls[(cls == 6) & (~in_bldg)] = 5

    # Rescue missed roof points (cls == 5 inside fusion mask & above min_hag_m)
    cand = (cls == 5) & in_bldg & (pt_hag >= min_hag_m)
    if np.any(cand):
        # Guard against tall tree crowns overhanging a lower roof at the same (x, y) cell:
        # compute per-cell minimum non-ground Z above min_hag_m (i.e. roof surface height)
        ng = (cls != 2) & (pt_hag >= min_hag_m) & in_bldg
        z_floor = np.full((h2, w2), np.inf, dtype=np.float32)
        np.minimum.at(z_floor, (py[ng], px[ng]), xyz[ng, 2].astype(np.float32))
        not_overhang = (xyz[cand, 2].astype(np.float32) - z_floor[py[cand], px[cand]]) <= canopy_overhang_dz_m
        cand_idx = np.flatnonzero(cand)
        out_cls[cand_idx[not_overhang]] = 6

    return out_cls
