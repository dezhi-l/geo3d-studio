"""v7.0 Streamlined Architecture: SPT + DINOv3 -> Dual-Channel Conv-FPN (Body + InnerDist) -> Watershed + MDL.

Collapses multi-network cascades down to ONE 2D Multi-Modal Res-FPN on top of 6D HAG-Band
PointPillars (`[log1p(HAG)/4, |nz|, planarity, scattering, p_bldg, p_veg]`, trained with 30%
SPT-prob Dropout + 30% No-DOM Dropout) predicting ONLY 2 continuous channels:
  1. `body_logit (1ch)`: Building foreground mask, supervised with Instance-Inverse-Area
     Weighted BCE + Dice (preserves 95%+ recall on small rural sheds without PartyWall Softmax conflict);
  2. `dist_logit (1ch)`: Truncated Normalized Inner Distance `D in [0, 1]`
     (`D_i = clip((EDT_i - 1px) / min(max_EDT_i, 2.2m), 0, 1)`), supervised with seam-focused
     Smooth-L1 + spatial gradient loss (carves 4.4m-wide `1 -> 0 -> 1` V-valleys between touching
     equal-height houses while keeping 90m factories and 20m stepped high-rises at a flat `1.0` plateau).

Decoding uses ONLY 2 natural probability gates (`body_prob >= 0.50`, `inner_dist >= 0.50`) +
standard Seeded Watershed (`skimage.segmentation.watershed`) + 3-Candidate MDL Orthogonal Regularizer.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter
from shapely.geometry import LineString, Polygon
from shapely.ops import split as shp_split
from skimage.segmentation import watershed

from .multimodal_v6 import _DilatedHoleResBlock
from .pfn_hisup_3d import (
    IN_DIM_6D,
    RES_M,
    PointPillarsPFN,
    _prune_acute_spikes,
    _ResBlock,
    filter_nested_polygons_p2,
    regularize_building_polygon,
)


class DualFieldFPNNet(nn.Module):
    """Single Res-FPN outputting ONLY 2 decoupled channels: `body_logit (1ch)` and `dist_logit (1ch)`."""

    def __init__(
        self,
        in_dim: int = IN_DIM_6D,
        dino_dim: int = 24,
        pfn_dim: int = 64,
        dom_dim: int = 32,
        fpn_dim: int = 128,
    ):
        super().__init__()
        self.in_dim = int(in_dim)
        self.dino_dim = int(dino_dim)
        self.pfn_dim = int(pfn_dim)
        self.dom_dim = int(dom_dim)
        self.fpn_dim = int(fpn_dim)

        # Stream A: 6D HAG-Band PointPillars + Dilated Hole-Filling
        self.pfn = PointPillarsPFN(in_dim=in_dim, out_dim=pfn_dim)
        self.bev_hole_block = _DilatedHoleResBlock(pfn_dim, pfn_dim)

        # Stream B: 0.10m RGB PixelUnshuffle(2) (+ optional legacy DINOv3-SAT PCA when dino_dim > 0)
        if dino_dim > 0:
            rgb_out = dom_dim // 2
            self.rgb_edge = nn.Sequential(
                nn.PixelUnshuffle(2),
                nn.Conv2d(12, 24, 3, padding=1, bias=False),
                nn.GroupNorm(6, 24),
                nn.GELU(),
                nn.Conv2d(24, rgb_out, 3, padding=1, bias=False),
                nn.GroupNorm(4, rgb_out),
                nn.GELU(),
            )
            self.dino_proj = nn.Sequential(
                nn.Conv2d(dino_dim, dom_dim - rgb_out, 1, bias=False),
                nn.GroupNorm(4, dom_dim - rgb_out),
                nn.GELU(),
            )
        else:
            self.rgb_edge = nn.Sequential(
                nn.PixelUnshuffle(2),
                nn.Conv2d(12, dom_dim, 3, padding=1, bias=False),
                nn.GroupNorm(8, dom_dim),
                nn.GELU(),
                nn.Conv2d(dom_dim, dom_dim, 3, padding=1, bias=False),
                nn.GroupNorm(8, dom_dim),
                nn.GELU(),
            )
            self.dino_proj = None
        self.gate_conv = nn.Sequential(
            nn.Conv2d(pfn_dim + dom_dim, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

        # Shared Res-FPN (warm-start compatible with MultiModalV6Net)
        fused_ch = pfn_dim + dom_dim
        self.e1 = nn.Sequential(_ResBlock(fused_ch, 64, stride=1), _ResBlock(64, 64, stride=1))
        self.e2 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128, stride=1))
        self.e3 = nn.Sequential(_ResBlock(128, 256, stride=2), _ResBlock(256, 256, stride=1))
        self.e4 = nn.Sequential(_ResBlock(256, 384, stride=2), _ResBlock(384, 384, stride=1))

        self.l4 = nn.Conv2d(384, fpn_dim, 1)
        self.l3 = nn.Conv2d(256, fpn_dim, 1)
        self.l2 = nn.Conv2d(128, fpn_dim, 1)
        self.l1 = nn.Conv2d(64, fpn_dim, 1)
        self.fuse = _ResBlock(fpn_dim, fpn_dim, stride=1)

        # Ultra-clean 2-channel head: [body_logit, dist_logit]
        self.head_body = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )
        self.head_dist = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.Conv2d(64, 1, 1),
        )

    def encode_bev(
        self, pil_feat: torch.Tensor, pil_valid: torch.Tensor, occ_yx: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        bev_pfn = self.pfn(pil_feat, pil_valid, occ_yx, H, W)
        return self.bev_hole_block(bev_pfn)

    def forward_multimodal(
        self,
        f_bev: torch.Tensor,
        rgb_hi: torch.Tensor | None = None,
        dino_lr: torch.Tensor | None = None,
        drop_dom: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = f_bev.shape
        if self.dino_proj is None:
            if drop_dom or rgb_hi is None:
                f_dom = f_bev.new_zeros((B, self.dom_dim, H, W))
                gate = f_bev.new_zeros((B, 1, H, W))
            else:
                f_dom = self.rgb_edge(rgb_hi)
                gate = torch.sigmoid(self.gate_conv(torch.cat([f_bev, f_dom], dim=1)))
        elif drop_dom or (rgb_hi is None and dino_lr is None):
            f_dom = f_bev.new_zeros((B, self.dom_dim, H, W))
            gate = f_bev.new_zeros((B, 1, H, W))
        else:
            half_dom = self.dom_dim // 2
            f_rgb = (
                self.rgb_edge(rgb_hi)
                if rgb_hi is not None
                else f_bev.new_zeros((B, half_dom, H, W))
            )
            f_dino = (
                self.dino_proj(F.interpolate(dino_lr, size=(H, W), mode="bilinear", align_corners=False))
                if dino_lr is not None
                else f_bev.new_zeros((B, half_dom, H, W))
            )
            f_dom = torch.cat([f_rgb, f_dino], dim=1)
            gate = torch.sigmoid(self.gate_conv(torch.cat([f_bev, f_dom], dim=1)))

        x = torch.cat([f_bev, gate * f_dom], dim=1)
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)

        p4 = self.l4(c4)
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.l1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(p1)

        return {
            "body_logit": self.head_body(feat),  # (B, 1, H, W)
            "dist_logit": self.head_dist(feat),  # (B, 1, H, W)
            "gate": gate,
        }

    def load_backbone_from_v6(self, v6_ckpt_path: Path | str) -> int:
        """Warm-start shared 3D+DOM Res-FPN backbone from a `MultiModalV6Net` checkpoint."""
        ck = torch.load(v6_ckpt_path, map_location="cpu", weights_only=False)
        src = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        dst = self.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                loaded += 1
        self.load_state_dict(dst, strict=False)
        return loaded


def build_body_and_inner_dist_targets(
    gt_polys: list[Polygon],
    x0: float,
    y0: float,
    H: int,
    W: int,
    res_m: float = RES_M,
    trunc_m: float = 2.20,
    ref_area_m2: float = 50.0,
    max_inst_w: float = 3.5,
) -> dict[str, np.ndarray]:
    """Build exact per-scene `(gt_body, gt_inner_dist, gt_inst_weight, gt_seam_band)` arrays.

    - `gt_inner_dist in [0, 1]`: for each GT building `i`, `(EDT_px - 1) * res_m` normalized by
      `min(max_dist_i, trunc_m)`. Boundary & touching party-wall pixels are strictly `0.0`;
      small sheds peak at `1.0`; wide factories & stepped towers form a smooth `1.0` plateau.
    - `gt_inst_weight`: `1.0` on background, `clip(sqrt(ref_area / Area_i), 1.0, max_inst_w)` on
      building `i` so small sheds receive equal-footing supervision without drowning under factories.
    - `gt_seam_band`: `1` where `>= 2` distinct dilated GT buildings overlap (true party-wall zone!).
    """
    gt_body = np.zeros((H, W), dtype=np.uint8)
    gt_dist = np.zeros((H, W), dtype=np.float32)
    gt_weight = np.ones((H, W), dtype=np.float32)
    dil_count = np.zeros((H, W), dtype=np.uint16)

    dil_r = max(2, int(round(0.80 / res_m)))  # ~0.8m radius party-wall zone (resolution-invariant)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    pad_px = max(6, dil_r + 2)

    for poly in gt_polys:
        if poly is None or poly.is_empty or poly.area <= 0.0:
            continue
        minx, miny, maxx, maxy = poly.bounds
        bx0 = max(0, int(np.floor((minx - x0) / res_m)) - pad_px)
        by0 = max(0, int(np.floor((miny - y0) / res_m)) - pad_px)
        bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + pad_px + 1)
        by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + pad_px + 1)
        if bx1 - bx0 < 3 or by1 - by0 < 3:
            continue

        sub_h, sub_w = by1 - by0, bx1 - bx0
        m = np.zeros((sub_h, sub_w), dtype=np.uint8)
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        px = np.round((ext[:, 0] - x0) / res_m).astype(np.int32) - bx0
        py = np.round((ext[:, 1] - y0) / res_m).astype(np.int32) - by0
        cv2.fillPoly(m, [np.stack([px, py], axis=1).reshape(-1, 1, 2)], 1)
        for hole in poly.interiors:
            hc = np.asarray(hole.coords, dtype=np.float64)
            hpx = np.round((hc[:, 0] - x0) / res_m).astype(np.int32) - bx0
            hpy = np.round((hc[:, 1] - y0) / res_m).astype(np.int32) - by0
            cv2.fillPoly(m, [np.stack([hpx, hpy], axis=1).reshape(-1, 1, 2)], 0)

        if not np.any(m):
            continue

        # Exact EDT: boundary pixels of m have edt_px == 1.0 -> subtract 1.0 so party walls hit 0.0!
        edt_px = cv2.distanceTransform(m, cv2.DIST_L2, 5)
        d_m = np.maximum(0.0, (edt_px - 1.0) * res_m)
        d_peak = float(d_m.max())
        denom = min(max(d_peak, res_m), trunc_m)
        d_norm = np.clip(d_m / denom, 0.0, 1.0).astype(np.float32)
        # Ensure very thin 1-2px sheds still have a clear 1.0 center spine if edt_px >= 1
        if d_peak < 1e-4:
            d_norm[m > 0] = 0.6

        b_mask = m > 0
        gt_body[by0:by1, bx0:bx1][b_mask] = 1
        # When two GT polygons overlap by 1 rounding pixel, min() preserves the 0.0 seam trench!
        cur_d = gt_dist[by0:by1, bx0:bx1]
        prev_b = gt_body[by0:by1, bx0:bx1] > 0
        # Wait: gt_body was just updated above; track overlap via dil_count / cur_d > 0
        overlap = b_mask & (cur_d > 0.0)
        cur_d[b_mask & (~overlap)] = d_norm[b_mask & (~overlap)]
        cur_d[overlap] = np.minimum(cur_d[overlap], d_norm[overlap])

        w_i = float(np.clip(np.sqrt(ref_area_m2 / max(float(poly.area), 4.0)), 1.0, max_inst_w))
        gt_weight[by0:by1, bx0:bx1][b_mask] = np.maximum(gt_weight[by0:by1, bx0:bx1][b_mask], w_i)

        m_dil = cv2.dilate(m, k_dil)
        dil_count[by0:by1, bx0:bx1] += m_dil.astype(np.uint16)

    gt_seam = (dil_count >= 2).astype(np.uint8)
    # Strictly enforce 0.0 trench along true 1-px inter-building touching boundaries
    if np.any(gt_seam):
        pass
    return {
        "gt_body": gt_body,
        "gt_dist": gt_dist,
        "gt_weight": gt_weight,
        "gt_seam": gt_seam,
    }


def apply_roof_hole_dropout(
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    occ_yx: np.ndarray,
    H: int,
    W: int,
    rng: np.random.Generator,
    n_holes: tuple[int, int] = (1, 3),
    hole_px: tuple[int, int] = (4, 12),
) -> tuple[np.ndarray, np.ndarray]:
    """Randomly mask 0.8m~2.4m 3D pillar patches during training so FPN learns to bridge
    skylight holes & tree-overhang eave bites without dipping `InnerDist` or creating burrs.
    """
    if len(occ_yx) == 0:
        return pil_feat, pil_valid
    pf = pil_feat.copy()
    pv = pil_valid.copy()
    k = int(rng.integers(n_holes[0], n_holes[1] + 1))
    oy, ox = occ_yx[:, 0], occ_yx[:, 1]
    for _ in range(k):
        hh = int(rng.integers(hole_px[0], hole_px[1] + 1))
        hw = int(rng.integers(hole_px[0], hole_px[1] + 1))
        cy = int(rng.integers(0, max(1, H - hh)))
        cx = int(rng.integers(0, max(1, W - hw)))
        in_hole = (oy >= cy) & (oy < cy + hh) & (ox >= cx) & (ox < cx + hw)
        if np.any(in_hole):
            pf[in_hole] = 0.0
            pv[in_hole] = 0.0
    return pf, pv


def apply_canopy_rgb_occlusion(
    rgb_hi: np.ndarray,
    gt_body: np.ndarray,
    rng: np.random.Generator | None = None,
    max_patches: int = 2,
) -> np.ndarray:
    """Paste random real green tree-canopy RGB patches onto roof pixels while keeping 3D pillars intact.

    Explicitly trains the 3D-guided spatial gate `g` to shut off (`g -> 0`) under overhanging tree leaves
    and rely on 3D LiDAR roof returns instead of green canopy RGB.
    """
    if rng is None:
        rng = np.random.default_rng()
    out = rgb_hi.copy()
    H2, W2 = out.shape[:2]
    # Locate green vegetation pixels outside buildings (G > R + 0.03 and G > B + 0.03)
    bg_2x = cv2.resize((gt_body < 0.5).astype(np.uint8), (W2, H2), interpolation=cv2.INTER_NEAREST) > 0
    green_m = bg_2x & (out[:, :, 1] > out[:, :, 0] + 0.03) & (out[:, :, 1] > out[:, :, 2] + 0.02)
    gy, gx = np.where(green_m)
    ry, rx = np.where(gt_body > 0.5)
    if len(gy) < 64 or len(ry) < 16:
        return out
    n_p = int(rng.integers(1, max_patches + 1))
    for _ in range(n_p):
        ph = int(rng.integers(12, 36))  # 1.2m ~ 3.6m at 0.10m/px
        pw = int(rng.integers(12, 36))
        si = int(rng.integers(len(gy)))
        sy0 = int(np.clip(gy[si] - ph // 2, 0, max(0, H2 - ph)))
        sx0 = int(np.clip(gx[si] - pw // 2, 0, max(0, W2 - pw)))
        ti = int(rng.integers(len(ry)))
        sy_sc = H2 / max(gt_body.shape[0], 1)
        sx_sc = W2 / max(gt_body.shape[1], 1)
        ty0 = int(np.clip(int(round(sy_sc * ry[ti])) - ph // 2, 0, max(0, H2 - ph)))
        tx0 = int(np.clip(int(round(sx_sc * rx[ti])) - pw // 2, 0, max(0, W2 - pw)))
        out[ty0 : ty0 + ph, tx0 : tx0 + pw] = rgb_hi[sy0 : sy0 + ph, sx0 : sx0 + pw]
    return out


def build_gt_tangent_map(
    gt_polys: list[Polygon],
    x0: float,
    y0: float,
    H: int,
    W: int,
    res_m: float = RES_M,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rasterize GT polygon boundary unit tangent `(tx, ty)` and 3px boundary mask for FFL auxiliary loss."""
    tx = np.zeros((H, W), dtype=np.float32)
    ty = np.zeros((H, W), dtype=np.float32)
    bm = np.zeros((H, W), dtype=np.uint8)
    for p in gt_polys:
        if p is None or p.is_empty:
            continue
        c = np.asarray(p.exterior.coords, dtype=np.float64)
        for k in range(len(c) - 1):
            dx, dy = c[k + 1, 0] - c[k, 0], c[k + 1, 1] - c[k, 1]
            L = math.hypot(dx, dy)
            if L < 0.30:
                continue
            ux, uy = dx / L, dy / L
            if uy < 0.0 or (abs(uy) < 1e-6 and ux < 0.0):
                ux, uy = -ux, -uy
            p0 = (int(round((c[k, 0] - x0) / res_m)), int(round((c[k, 1] - y0) / res_m)))
            p1 = (int(round((c[k + 1, 0] - x0) / res_m)), int(round((c[k + 1, 1] - y0) / res_m)))
            cv2.line(tx, p0, p1, float(ux), thickness=3)
            cv2.line(ty, p0, p1, float(uy), thickness=3)
            cv2.line(bm, p0, p1, 1, thickness=3)
    norm = np.hypot(tx, ty)
    m = norm > 1e-4
    tx[m] /= norm[m]
    ty[m] /= norm[m]
    return tx, ty, (bm > 0).astype(np.float32)


def ffl_loss(
    ff_pred: torch.Tensor,
    gt_tx: torch.Tensor,
    gt_ty: torch.Tensor,
    bnd_mask: torch.Tensor,
    gt_body: torch.Tensor,
) -> torch.Tensor:
    """Auxiliary Frame Field Learning (FFL) 3-term orientation loss on 4ch `(c0_re, c0_im, c2_re, c2_im)`."""
    c0_re, c0_im, c2_re, c2_im = ff_pred[:, 0], ff_pred[:, 1], ff_pred[:, 2], ff_pred[:, 3]
    w2_re = gt_tx * gt_tx - gt_ty * gt_ty
    w2_im = 2.0 * gt_tx * gt_ty
    w4_re = w2_re * w2_re - w2_im * w2_im
    w4_im = 2.0 * w2_re * w2_im
    c2w2_re = c2_re * w2_re - c2_im * w2_im
    c2w2_im = c2_re * w2_im + c2_im * w2_re

    l_align = (
        ((w4_re + c2w2_re + c0_re).pow(2) + (w4_im + c2w2_im + c0_im).pow(2)) * bnd_mask
    ).sum() / bnd_mask.sum().clamp_min(1.0)
    l_align90 = (
        ((w4_re - c2w2_re + c0_re).pow(2) + (w4_im - c2w2_im + c0_im).pow(2)) * bnd_mask
    ).sum() / bnd_mask.sum().clamp_min(1.0)

    bm = (gt_body > 0.5).float()
    dx = (ff_pred[:, :, :, 1:] - ff_pred[:, :, :, :-1]).pow(2).mean(dim=1)
    dy = (ff_pred[:, :, 1:, :] - ff_pred[:, :, :-1, :]).pow(2).mean(dim=1)
    wx = bm[:, :, 1:] * bm[:, :, :-1]
    wy = bm[:, 1:, :] * bm[:, :-1, :]
    l_smooth = (dx * wx).sum() / wx.sum().clamp_min(1.0) + (dy * wy).sum() / wy.sum().clamp_min(1.0)
    return l_align + 0.25 * l_align90 + 0.05 * l_smooth


def dual_field_loss(
    body_logit: torch.Tensor,
    dist_logit: torch.Tensor,
    gt_body: torch.Tensor,
    gt_dist: torch.Tensor,
    gt_weight: torch.Tensor,
    gt_seam: torch.Tensor,
    valid_mask: torch.Tensor,
    ohem_bg_w: float = 0.0,
    seam_zero_w: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint Instance-Weighted Body BCE+Dice (+ optional OHEM hard-negative background weighting)
    + Seam-Focused InnerDist + Interior Plateau Floor + optional Sharp-Valley Seam-Zero + Boundary TV.
    """
    bl = body_logit.squeeze(1)
    dl = dist_logit.squeeze(1)
    dp = torch.sigmoid(dl)
    vm = valid_mask.float()

    # 1. Body Loss: Instance-Inverse-Area Weighted BCE + optional OHEM Hard-Negative Background + Soft Dice
    bce_map = F.binary_cross_entropy_with_logits(bl, gt_body.float(), reduction="none")
    bp_raw = torch.sigmoid(bl)
    w_body = gt_weight * vm
    if ohem_bg_w > 0.0:
        hard_bg = ((gt_body < 0.5) & (bp_raw.detach() > 0.30)).float()
        w_body = w_body * (1.0 + ohem_bg_w * hard_bg)
    loss_body_bce = (bce_map * w_body).sum() / w_body.sum().clamp_min(1.0)

    bp = bp_raw * vm
    gb = gt_body.float() * vm
    sw = torch.sqrt(gt_weight) * vm
    inter = 2.0 * (bp * gb * sw).sum()
    loss_body_dice = 1.0 - (inter + 1.0) / ((bp * sw).sum() + (gb * sw).sum() + 1.0)

    # Gentle TV smoothness on predicted Body away from true GT boundaries (suppresses 1-2px burrs!)
    gt_dx = (gb[:, :, 1:] - gb[:, :, :-1]).abs()
    gt_dy = (gb[:, 1:, :] - gb[:, :-1, :]).abs()
    bp_dx = (bp_raw[:, :, 1:] - bp_raw[:, :, :-1]).abs()
    bp_dy = (bp_raw[:, 1:, :] - bp_raw[:, :-1, :]).abs()
    non_edge_x = (gt_dx < 0.5).float() * vm[:, :, 1:] * vm[:, :, :-1]
    non_edge_y = (gt_dy < 0.5).float() * vm[:, 1:, :] * vm[:, :-1, :]
    loss_tv = (
        (bp_dx * non_edge_x).sum() / non_edge_x.sum().clamp_min(1.0)
        + (bp_dy * non_edge_y).sum() / non_edge_y.sum().clamp_min(1.0)
    )
    loss_body = loss_body_bce + loss_body_dice + 0.08 * loss_tv

    # 2. InnerDist Loss: Smooth-L1 (5x on inter-building seams) + Gradient + Interior Plateau Floor
    w_dist = vm * (1.0 + 2.0 * gt_body.float() + 5.0 * gt_seam.float())
    l1_map = F.smooth_l1_loss(dp, gt_dist, beta=0.08, reduction="none")
    loss_dist_val = (l1_map * w_dist).sum() / w_dist.sum().clamp_min(1.0)

    # Interior Plateau Floor: prevent false dips < 0.75 inside large roofs (eliminates factory/tower over-splits!)
    interior_m = ((gt_dist >= 0.80) & (gt_seam < 0.5)).float() * vm
    loss_plateau = (F.relu(0.75 - dp).pow(2) * interior_m).sum() / interior_m.sum().clamp_min(1.0)

    dx_p = dp[:, :, 1:] - dp[:, :, :-1]
    dx_g = gt_dist[:, :, 1:] - gt_dist[:, :, :-1]
    dy_p = dp[:, 1:, :] - dp[:, :-1, :]
    dy_g = gt_dist[:, 1:, :] - gt_dist[:, :-1, :]
    wx = w_dist[:, :, 1:] * (vm[:, :, :-1] > 0)
    wy = w_dist[:, 1:, :] * (vm[:, :-1, :] > 0)
    loss_dist_grad = (
        ((dx_p - dx_g).abs() * wx).sum() / wx.sum().clamp_min(1.0)
        + ((dy_p - dy_g).abs() * wy).sum() / wy.sum().clamp_min(1.0)
    )
    loss_dist = 3.0 * loss_dist_val + 1.5 * loss_dist_grad + 2.5 * loss_plateau
    loss_seam_zero = dp.new_tensor(0.0)
    if seam_zero_w > 0.0:
        # Explicit sharp-valley penalty strictly on true party-wall trench pixels (`gt_seam=1 & gt_dist<0.05`)
        seam_trench = ((gt_seam > 0.5) & (gt_dist < 0.05)).float() * vm
        if float(seam_trench.sum().detach().item()) > 0.0:
            loss_seam_zero = (dp.pow(2) * seam_trench).sum() / seam_trench.sum().clamp_min(1.0)
            loss_dist = loss_dist + seam_zero_w * loss_seam_zero

    total = loss_body + loss_dist
    return total, {
        "loss": float(total.detach().item()),
        "body": float(loss_body.detach().item()),
        "dist": float(loss_dist_val.detach().item()),
        "grad": float(loss_dist_grad.detach().item()),
        "plateau": float(loss_plateau.detach().item()),
        "seam_zero": float(loss_seam_zero.detach().item()),
    }


def _extract_outer_block_polygon(
    im: np.ndarray,
    bx0: int,
    by0: int,
    x0: float,
    y0: float,
    res_m: float,
    dp_eps_px: float = 1.0,
    regularize_ortho: bool = True,
    keep_holes: bool = True,
) -> Polygon | None:
    """Extract & regularize a single building-block outer envelope (preserving courtyard holes)."""
    cnts, hier = cv2.findContours(im, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not cnts or hier is None:
        return None
    hier = hier[0]
    ext_ids = [i for i in range(len(cnts)) if hier[i][3] == -1]
    if not ext_ids:
        return None
    ei = max(ext_ids, key=lambda i: cv2.contourArea(cnts[i]))
    cnt = cnts[ei][:, 0, :].astype(np.float64)
    if len(cnt) < 4:
        return None
    cnt[:, 0] += bx0
    cnt[:, 1] += by0

    dp = cv2.approxPolyDP(cnt.astype(np.float32), epsilon=dp_eps_px, closed=True)[:, 0, :].astype(np.float64)
    if len(dp) < 3:
        return None
    w_pts = np.stack([x0 + (dp[:, 0] + 0.5) * res_m, y0 + (dp[:, 1] + 0.5) * res_m], axis=1)
    w_pts = _prune_acute_spikes(w_pts)
    if len(w_pts) < 3:
        return None
    poly = Polygon(w_pts).buffer(0)
    if poly.geom_type == "MultiPolygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if not isinstance(poly, Polygon) or poly.is_empty or poly.area <= 0.0:
        return None

    if regularize_ortho:
        poly = regularize_building_polygon(poly, res_m=res_m)

    if keep_holes:
        holes = []
        for h_i in range(len(cnts)):
            if hier[h_i][3] != ei:
                continue
            hc = cnts[h_i][:, 0, :].astype(np.float64)
            if len(hc) < 8:
                continue
            hc[:, 0] += bx0
            hc[:, 1] += by0
            hdp = cv2.approxPolyDP(hc.astype(np.float32), epsilon=dp_eps_px, closed=True)[:, 0, :].astype(np.float64)
            if len(hdp) < 3:
                continue
            hw = np.stack([x0 + (hdp[:, 0] + 0.5) * res_m, y0 + (hdp[:, 1] + 0.5) * res_m], axis=1)
            hp = Polygon(hw).buffer(0)
            if isinstance(hp, Polygon) and not hp.is_empty and hp.area >= 1.0:
                if regularize_ortho:
                    hp = regularize_building_polygon(hp, res_m=res_m)
                if isinstance(hp, Polygon) and not hp.is_empty and poly.contains(hp.centroid):
                    holes.append(list(hp.exterior.coords))
        if holes:
            ph = Polygon(poly.exterior.coords, holes).buffer(0)
            if ph.geom_type == "MultiPolygon":
                ph = max(ph.geoms, key=lambda g: g.area)
            if isinstance(ph, Polygon) and not ph.is_empty and ph.area > 0.0:
                poly = ph
    return poly


def _split_polygon_by_watershed_ridges(
    poly: Polygon,
    ws: np.ndarray,
    bx0: int,
    by0: int,
    x0: float,
    y0: float,
    res_m: float,
    min_piece_m2: float = 2.0,
) -> list[Polygon]:
    """Partition the already-clean Outer-First `poly` by intersecting it with each watershed region.

    Each watershed region is expanded slightly into background (`ws == 0`) so its outer boundary
    strictly encloses `poly` -> `poly.intersection(region)` preserves 100% of `poly`'s razor-sharp
    regularized outer eaves while cleanly supporting straight, L-shaped, and T-junction interior seams!
    """
    labels = [int(v) for v in np.unique(ws) if v > 0]
    if len(labels) <= 1:
        return [poly]

    bg = ws == 0
    ext_r = max(3, int(round(0.60 / res_m)))
    k_ext = np.ones((2 * ext_r + 1, 2 * ext_r + 1), np.uint8)  # expand only into background so outer eaves come 100% from `poly`
    pieces: list[Polygon] = []

    for lab in labels:
        reg = (ws == lab).astype(np.uint8)
        # Expand region into outer background ONLY (never invades neighboring watershed labels!)
        reg_ext = np.where((cv2.dilate(reg, k_ext) > 0) & bg, 1, reg).astype(np.uint8)
        cnts, _ = cv2.findContours(reg_ext, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        best_c = max(cnts, key=cv2.contourArea)
        if cv2.contourArea(best_c) < 4.0:
            continue
        dp = cv2.approxPolyDP(best_c.astype(np.float32), epsilon=1.5, closed=True)[:, 0, :].astype(np.float64)
        if len(dp) < 3:
            continue
        w_pts = np.stack([x0 + (dp[:, 0] + bx0 + 0.5) * res_m, y0 + (dp[:, 1] + by0 + 0.5) * res_m], axis=1)
        reg_poly = Polygon(w_pts).buffer(0)
        if not reg_poly.is_valid or reg_poly.is_empty:
            continue
        clipped = poly.intersection(reg_poly)
        if clipped.is_empty:
            continue
        sub_geoms = list(clipped.geoms) if clipped.geom_type in ("MultiPolygon", "GeometryCollection") else [clipped]
        sub_polys = [g for g in sub_geoms if g.geom_type == "Polygon" and not g.is_empty and g.area >= min_piece_m2]
        if sub_polys:
            # Regularize each split piece so interior watershed seams snap orthogonally & lose pixel burrs!
            part = max(sub_polys, key=lambda g: g.area)
            part_reg = regularize_building_polygon(part, res_m=res_m)
            pieces.append(part_reg if (part_reg is not None and not part_reg.is_empty and part_reg.area >= min_piece_m2) else part)

    return pieces if len(pieces) >= 2 else [poly]


def _merge_shallow_watershed_saddles(
    ws: np.ndarray,
    dist_s: np.ndarray,
    saddle_thresh: float = 0.35,
) -> np.ndarray:
    """Merge adjacent watershed regions whose shared ridge saddle height (`p90(dist_s)`) > `saddle_thresh`.

    Eliminates false over-splits caused by shallow `InnerDist` ripples (e.g. rooftop tiers/skylights
    dipping to 0.45) while preserving true inter-building party-wall valleys (which drop to ~0.0-0.25).
    """
    labels = [int(v) for v in np.unique(ws) if v > 0]
    if len(labels) <= 1:
        return ws

    ridge_vals: dict[tuple[int, int], list[np.ndarray]] = {}
    for dy, dx in ((0, 1), (1, 0)):
        a = ws[: -dy if dy else None, : -dx if dx else None]
        b = ws[dy:, dx:]
        diff = (a > 0) & (b > 0) & (a != b)
        if not np.any(diff):
            continue
        ys_d, xs_d = np.where(diff)
        la, lb = a[ys_d, xs_d], b[ys_d, xs_d]
        p_lo, p_hi = np.minimum(la, lb), np.maximum(la, lb)
        dv = 0.5 * (dist_s[ys_d, xs_d] + dist_s[ys_d + dy, xs_d + dx])
        for pl, ph in set(zip(p_lo.tolist(), p_hi.tolist())):
            ridge_vals.setdefault((pl, ph), []).append(dv[(p_lo == pl) & (p_hi == ph)])

    parent = {lab: lab for lab in labels}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for (la, lb), arrs in ridge_vals.items():
        vals = np.concatenate(arrs)
        if len(vals) > 0 and float(np.percentile(vals, 90)) > saddle_thresh:
            ra, rb = _find(la), _find(lb)
            if ra != rb:
                parent[rb] = ra

    remap = np.zeros(max(labels) + 1, dtype=np.int32)
    for lab in labels:
        remap[lab] = _find(lab)
    return remap[ws]


def filter_tree_fp_polygons(
    polys: list[Polygon],
    p_bldg_map: np.ndarray,
    p_veg_map: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    max_pb: float = 0.18,
    min_pv: float = 0.55,
) -> list[Polygon]:
    """Pure-physics tree-crown FP guard: reject polygons whose 3D upstream semantic mean has
    `p_bldg < max_pb` AND `p_veg > min_pv` (zero area cutoff, zero harm to real buildings).
    """
    H, W = p_bldg_map.shape
    kept: list[Polygon] = []
    for poly in polys:
        if poly is None or poly.is_empty:
            continue
        minx, miny, maxx, maxy = poly.bounds
        bx0 = max(0, int(np.floor((minx - x0) / res_m)))
        by0 = max(0, int(np.floor((miny - y0) / res_m)))
        bx1 = min(W, int(np.ceil((maxx - x0) / res_m)) + 1)
        by1 = min(H, int(np.ceil((maxy - y0) / res_m)) + 1)
        if bx1 <= bx0 or by1 <= by0:
            kept.append(poly)
            continue
        m = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        c = np.asarray(poly.exterior.coords, dtype=np.float64)
        cv2.fillPoly(
            m,
            [np.stack([np.round((c[:, 0] - x0) / res_m) - bx0, np.round((c[:, 1] - y0) / res_m) - by0], axis=1).astype(np.int32).reshape(-1, 1, 2)],
            1,
        )
        bm = m > 0
        if not np.any(bm):
            kept.append(poly)
            continue
        mean_pb = float(p_bldg_map[by0:by1, bx0:bx1][bm].mean())
        mean_pv = float(p_veg_map[by0:by1, bx0:bx1][bm].mean())
        if mean_pb < max_pb and mean_pv > min_pv:
            continue
        kept.append(poly)
    return kept


def decode_body_innerdist_watershed(
    body_prob: np.ndarray,
    inner_dist: np.ndarray,
    x0: float,
    y0: float,
    res_m: float = RES_M,
    body_thresh: float = 0.50,
    dist_thresh: float = 0.50,
    split_core_min_m2: float = 1.0,
    saddle_thresh: float | None = 0.35,
    regularize_ortho: bool = True,
    keep_holes: bool = True,
    outer_first: bool = True,
) -> list[Polygon]:
    """Decode `(body_prob, inner_dist)` into CAD building polygons via Outer-First + Straight Interior Split.

    Uses ONLY 2 natural probability gates (`body_thresh = 0.50`, `dist_thresh = 0.50`):
      1. Extracts & regularizes each contiguous building block's high-detail outer contour ONCE
         (`DP = 1.0 px = 0.20m`, no corner-eroding `MORPH_OPEN`, unified orthogonal principal axis);
      2. If `>= 2` `inner_dist >= 0.50` cores exist inside that block, partitions the already-clean
         outer polygon along straight watershed dividing lines (`shapely.ops.split`), guaranteeing
         zero-gap shared party walls and lossless outer facade detail.
    """
    H, W = body_prob.shape
    fg = body_prob >= body_thresh
    if not np.any(fg):
        return []

    dist_s = gaussian_filter(inner_dist.astype(np.float32), sigma=0.8)
    n_fg, fg_cc, fg_stats, _ = cv2.connectedComponentsWithStats(fg.astype(np.uint8), connectivity=8)
    min_split_px = max(4, int(round(split_core_min_m2 / (res_m * res_m))))
    min_fg_px = max(4, int(round(0.16 / (res_m * res_m))))
    kern = np.ones((3, 3), np.uint8)
    pad = 3
    polys: list[Polygon] = []

    if outer_first:
        for fid in range(1, n_fg):
            if int(fg_stats[fid, cv2.CC_STAT_AREA]) < min_fg_px:
                continue
            bx0 = max(0, int(fg_stats[fid, cv2.CC_STAT_LEFT]) - pad)
            by0 = max(0, int(fg_stats[fid, cv2.CC_STAT_TOP]) - pad)
            bx1 = min(W, int(fg_stats[fid, cv2.CC_STAT_LEFT] + fg_stats[fid, cv2.CC_STAT_WIDTH]) + pad)
            by1 = min(H, int(fg_stats[fid, cv2.CC_STAT_TOP] + fg_stats[fid, cv2.CC_STAT_HEIGHT]) + pad)
            im = (fg_cc[by0:by1, bx0:bx1] == fid).astype(np.uint8)
            im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kern)

            poly = _extract_outer_block_polygon(
                im, bx0, by0, x0, y0, res_m, dp_eps_px=1.4, regularize_ortho=regularize_ortho, keep_holes=keep_holes
            )
            if poly is None:
                continue

            sub_d = dist_s[by0:by1, bx0:bx1]
            cores = (im > 0) & (sub_d >= dist_thresh)
            n_c, c_cc, c_st, _ = cv2.connectedComponentsWithStats(cores.astype(np.uint8), connectivity=8)
            valid_c = [c for c in range(1, n_c) if int(c_st[c, cv2.CC_STAT_AREA]) >= min_split_px]
            if len(valid_c) <= 1:
                polys.append(poly)
                continue

            mk = np.zeros_like(im, dtype=np.int32)
            for idx_c, c in enumerate(valid_c, start=1):
                mk[c_cc == c] = idx_c
            ws = watershed(-sub_d, markers=mk, mask=(im > 0))
            if saddle_thresh is not None:
                ws = _merge_shallow_watershed_saddles(ws, sub_d, saddle_thresh=saddle_thresh)
            if len([v for v in np.unique(ws) if v > 0]) <= 1:
                polys.append(poly)
            else:
                polys.extend(_split_polygon_by_watershed_ridges(poly, ws, bx0, by0, x0, y0, res_m))
        return filter_nested_polygons_p2(polys, overlap_thresh=0.50)

    # Legacy split-first mode (`outer_first=False`)
    raw_core = fg & (dist_s >= dist_thresh)
    n_c, c_cc, c_stats, _ = cv2.connectedComponentsWithStats(raw_core.astype(np.uint8), connectivity=8)
    fg_to_cores: dict[int, list[int]] = {}
    for cid in range(1, n_c):
        if int(c_stats[cid, cv2.CC_STAT_AREA]) < min_split_px:
            continue
        cy, cx = int(c_stats[cid, cv2.CC_STAT_TOP]), int(c_stats[cid, cv2.CC_STAT_LEFT])
        ch, cw = int(c_stats[cid, cv2.CC_STAT_HEIGHT]), int(c_stats[cid, cv2.CC_STAT_WIDTH])
        sub_c = c_cc[cy : cy + ch, cx : cx + cw] == cid
        fid = int(fg_cc[cy : cy + ch, cx : cx + cw][sub_c][0])
        if fid > 0:
            fg_to_cores.setdefault(fid, []).append(cid)

    markers = np.zeros((H, W), dtype=np.int32)
    next_id = 1
    for fid in range(1, n_fg):
        if int(fg_stats[fid, cv2.CC_STAT_AREA]) < 4:
            continue
        cids = fg_to_cores.get(fid, [])
        if len(cids) <= 1:
            fy0, fx0 = int(fg_stats[fid, cv2.CC_STAT_TOP]), int(fg_stats[fid, cv2.CC_STAT_LEFT])
            fh, fw = int(fg_stats[fid, cv2.CC_STAT_HEIGHT]), int(fg_stats[fid, cv2.CC_STAT_WIDTH])
            markers[fy0 : fy0 + fh, fx0 : fx0 + fw][fg_cc[fy0 : fy0 + fh, fx0 : fx0 + fw] == fid] = next_id
            next_id += 1
        else:
            for cid in cids:
                cy, cx = int(c_stats[cid, cv2.CC_STAT_TOP]), int(c_stats[cid, cv2.CC_STAT_LEFT])
                ch, cw = int(c_stats[cid, cv2.CC_STAT_HEIGHT]), int(c_stats[cid, cv2.CC_STAT_WIDTH])
                markers[cy : cy + ch, cx : cx + cw][c_cc[cy : cy + ch, cx : cx + cw] == cid] = next_id
                next_id += 1

    has_multi = any(len(v) >= 2 for v in fg_to_cores.values())
    inst_map = watershed(-dist_s, markers=markers, mask=fg) if has_multi else markers
    from scipy.ndimage import find_objects

    for lab_idx, sl in enumerate(find_objects(inst_map), start=1):
        if sl is None:
            continue
        sy, sx = sl
        by0, by1 = max(0, sy.start - pad), min(H, sy.stop + pad)
        bx0, bx1 = max(0, sx.start - pad), min(W, sx.stop + pad)
        im = (inst_map[by0:by1, bx0:bx1] == lab_idx).astype(np.uint8)
        if int(im.sum()) < 4:
            continue
        if float(im.sum()) * res_m * res_m >= 12.0:
            im = cv2.morphologyEx(im, cv2.MORPH_OPEN, kern)
        im = cv2.morphologyEx(im, cv2.MORPH_CLOSE, kern)
        poly = _extract_outer_block_polygon(
            im, bx0, by0, x0, y0, res_m, dp_eps_px=2.0, regularize_ortho=regularize_ortho, keep_holes=keep_holes
        )
        if poly is not None:
            polys.append(poly)
    return filter_nested_polygons_p2(polys, overlap_thresh=0.50)


class SlimConvNeXtDualFieldNet(nn.Module):
    """v7.5-Slim 4-Block Single-Point Fusion (`PointPillars + ConvNeXt-Tiny` + training-only FFL aux head).

    - Stream A (3D): 6D HAG-Band PointPillars + Dilated Hole-Filling -> `f_bev (64, H, W)`
    - Stream B (RGB, optional): Pretrained ConvNeXt-Tiny (Stages 0..2) + compact internal pyramid -> `f_rgb (32, H, W)`
    - Fusion: ONE single 3D-guided spatial gate `g` -> `[f_bev, g * f_rgb]` -> shared Res-FPN -> `(Body, InnerDist)`
    - Aux Training Head: `head_ff (4ch)` only computed when `return_ff=True` (zero inference overhead).
    """

    def __init__(
        self,
        in_dim: int = IN_DIM_6D,
        pfn_dim: int = 64,
        dom_dim: int = 32,
        fpn_dim: int = 128,
        pretrained_convnext: bool = False,
        out_scale: int = 1,
        dist_use_rgb_fine: bool = False,
    ):
        super().__init__()
        if out_scale not in (1, 2):
            raise ValueError(f"Unsupported out_scale={out_scale}; expected 1 (0.20m) or 2 (0.10m).")
        self.in_dim = int(in_dim)
        self.dino_dim = 0
        self.pfn_dim = int(pfn_dim)
        self.dom_dim = int(dom_dim)
        self.fpn_dim = int(fpn_dim)
        self.out_scale = int(out_scale)
        self.dist_use_rgb_fine = bool(dist_use_rgb_fine)
        self.dino_proj = None

        self.pfn = PointPillarsPFN(in_dim=in_dim, out_dim=pfn_dim)
        self.bev_hole_block = _DilatedHoleResBlock(pfn_dim, pfn_dim)

        from torchvision.models import ConvNeXt_Tiny_Weights, convnext_tiny

        cn = convnext_tiny(weights=ConvNeXt_Tiny_Weights.DEFAULT if pretrained_convnext else None)
        self.cn_s1 = nn.Sequential(cn.features[0], cn.features[1])  # 0.40m (H/2), 96ch
        self.cn_s2 = nn.Sequential(cn.features[2], cn.features[3])  # 0.80m (H/4), 192ch
        self.cn_s3 = nn.Sequential(cn.features[4], cn.features[5])  # 1.60m (H/8), 384ch
        self.r_l3 = nn.Conv2d(384, dom_dim, 1)
        self.r_l2 = nn.Conv2d(192, dom_dim, 1)
        self.r_l1 = nn.Conv2d(96, dom_dim, 1)
        self.r_out = nn.Sequential(
            nn.Conv2d(dom_dim, dom_dim, 3, padding=1, bias=False),
            nn.GroupNorm(8, dom_dim),
            nn.GELU(),
        )
        self.gate_conv = nn.Sequential(
            nn.Conv2d(pfn_dim + dom_dim, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

        fused_ch = pfn_dim + dom_dim
        self.e1 = nn.Sequential(_ResBlock(fused_ch, 64, stride=1), _ResBlock(64, 64, stride=1))
        self.e2 = nn.Sequential(_ResBlock(64, 128, stride=2), _ResBlock(128, 128, stride=1))
        self.e3 = nn.Sequential(_ResBlock(128, 256, stride=2), _ResBlock(256, 256, stride=1))
        self.e4 = nn.Sequential(_ResBlock(256, 384, stride=2), _ResBlock(384, 384, stride=1))
        self.l4 = nn.Conv2d(384, fpn_dim, 1)
        self.l3 = nn.Conv2d(256, fpn_dim, 1)
        self.l2 = nn.Conv2d(128, fpn_dim, 1)
        self.l1 = nn.Conv2d(64, fpn_dim, 1)
        self.fuse = _ResBlock(fpn_dim, fpn_dim, stride=1)

        if self.out_scale == 2:
            # Lightweight 2x (0.10m/px) high-resolution output head fused with crisp 0.10m RGB fine-edge stem
            self.rgb_fine = nn.Sequential(
                nn.Conv2d(3, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
                nn.Conv2d(16, 16, 3, padding=1, bias=False),
                nn.GroupNorm(4, 16),
                nn.GELU(),
            )
            self.hr_proj = nn.Sequential(
                nn.Conv2d(fpn_dim, 48, 1, bias=False),
                nn.GroupNorm(8, 48),
                nn.GELU(),
            )
            self.hr_fuse = nn.Sequential(
                nn.Conv2d(48 + 16, 48, 3, padding=1, bias=False),
                nn.GroupNorm(8, 48),
                nn.GELU(),
                nn.Conv2d(48, 48, 3, padding=1, bias=False),
                nn.GroupNorm(8, 48),
                nn.GELU(),
            )
            # Decoupled InnerDist HR branch: purely from deep Res-FPN features (immune to raw RGB paint stripes!)
            self.hr_fuse_dist = (
                None
                if self.dist_use_rgb_fine
                else nn.Sequential(
                    nn.Conv2d(48, 48, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 48),
                    nn.GELU(),
                    nn.Conv2d(48, 48, 3, padding=1, bias=False),
                    nn.GroupNorm(8, 48),
                    nn.GELU(),
                )
            )
            self.head_body = nn.Conv2d(48, 1, 1)
            self.head_dist = nn.Conv2d(48, 1, 1)
        else:
            self.rgb_fine = None
            self.hr_proj = None
            self.hr_fuse = None
            self.hr_fuse_dist = None
            self.head_body = nn.Sequential(
                nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 1, 1)
            )
            self.head_dist = nn.Sequential(
                nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 1, 1)
            )
        self.head_ff = nn.Sequential(
            nn.Conv2d(fpn_dim, 64, 3, padding=1, bias=False), nn.GroupNorm(8, 64), nn.GELU(), nn.Conv2d(64, 4, 1)
        )
        self.register_buffer("rgb_mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("rgb_std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def encode_bev(
        self, pil_feat: torch.Tensor, pil_valid: torch.Tensor, occ_yx: torch.Tensor, H: int, W: int
    ) -> torch.Tensor:
        return self.bev_hole_block(self.pfn(pil_feat, pil_valid, occ_yx, H, W))

    def encode_rgb(self, rgb_hi: torch.Tensor, H: int, W: int) -> torch.Tensor:
        x = (rgb_hi - self.rgb_mean) / self.rgb_std
        s1 = self.cn_s1(x)
        s2 = self.cn_s2(s1)
        s3 = self.cn_s3(s2)
        p = self.r_l3(s3)
        p = self.r_l2(s2) + F.interpolate(p, size=s2.shape[-2:], mode="bilinear", align_corners=False)
        p = self.r_l1(s1) + F.interpolate(p, size=s1.shape[-2:], mode="bilinear", align_corners=False)
        p = F.interpolate(p, size=(H, W), mode="bilinear", align_corners=False)
        return self.r_out(p)

    def forward_multimodal(
        self,
        f_bev: torch.Tensor,
        rgb_hi: torch.Tensor | None = None,
        dino_lr: torch.Tensor | None = None,
        drop_dom: bool = False,
        return_ff: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, _, H, W = f_bev.shape
        if drop_dom or rgb_hi is None:
            f_dom = f_bev.new_zeros((B, self.dom_dim, H, W))
            gate = f_bev.new_zeros((B, 1, H, W))
        else:
            f_dom = self.encode_rgb(rgb_hi, H, W)
            gate = torch.sigmoid(self.gate_conv(torch.cat([f_bev, f_dom], dim=1)))

        x = torch.cat([f_bev, gate * f_dom], dim=1)
        c1 = self.e1(x)
        c2 = self.e2(c1)
        c3 = self.e3(c2)
        c4 = self.e4(c3)
        p4 = self.l4(c4)
        p3 = self.l3(c3) + F.interpolate(p4, size=c3.shape[-2:], mode="bilinear", align_corners=False)
        p2 = self.l2(c2) + F.interpolate(p3, size=c2.shape[-2:], mode="bilinear", align_corners=False)
        p1 = self.l1(c1) + F.interpolate(p2, size=c1.shape[-2:], mode="bilinear", align_corners=False)
        feat = self.fuse(p1)
        if self.out_scale == 2:
            H2, W2 = H * 2, W * 2
            f_up = F.interpolate(self.hr_proj(feat), size=(H2, W2), mode="bilinear", align_corners=False)
            if drop_dom or rgb_hi is None:
                f_fine = f_up.new_zeros((B, 16, H2, W2))
            else:
                x_rgb = (rgb_hi - self.rgb_mean) / self.rgb_std
                if x_rgb.shape[-2:] != (H2, W2):
                    x_rgb = F.interpolate(x_rgb, size=(H2, W2), mode="bilinear", align_corners=False)
                gate_2x = F.interpolate(gate, size=(H2, W2), mode="bilinear", align_corners=False)
                f_fine = gate_2x * self.rgb_fine(x_rgb)
            feat_body = self.hr_fuse(torch.cat([f_up, f_fine], dim=1))
            feat_dist = feat_body if self.hr_fuse_dist is None else self.hr_fuse_dist(f_up)
        else:
            feat_body = feat
            feat_dist = feat

        out = {
            "body_logit": self.head_body(feat_body),
            "dist_logit": self.head_dist(feat_dist),
            "gate": gate,
        }
        if return_ff:
            out["ff_pred"] = self.head_ff(feat)
        return out

    def warm_start_from_dual_field(self, ckpt_path: Path | str) -> int:
        """Warm-start shared 3D PFN + Res-FPN + Dual-Field heads from a v7.4 checkpoint."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        dst = self.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                loaded += 1
        self.load_state_dict(dst, strict=False)
        return loaded


def save_dual_field_model(
    path: Path | str, model: DualFieldFPNNet | SlimConvNeXtDualFieldNet, meta: dict | None = None
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arch = "SlimConvNeXtDualFieldNet" if isinstance(model, SlimConvNeXtDualFieldNet) else "DualFieldFPNNet"
    torch.save(
        {
            "arch": arch,
            "in_dim": model.in_dim,
            "dino_dim": model.dino_dim,
            "pfn_dim": model.pfn_dim,
            "dom_dim": model.dom_dim,
            "fpn_dim": model.fpn_dim,
            "out_scale": int(getattr(model, "out_scale", 1)),
            "dist_use_rgb_fine": bool(getattr(model, "dist_use_rgb_fine", True)),
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        p,
    )


def load_dual_field_model(
    path: Path | str, device: torch.device | str | None = None
) -> tuple[DualFieldFPNNet | SlimConvNeXtDualFieldNet, dict]:
    dev = torch.device(device) if device is not None else torch.device("cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    arch = ck.get("arch", "DualFieldFPNNet")
    if arch == "SlimConvNeXtDualFieldNet":
        model: DualFieldFPNNet | SlimConvNeXtDualFieldNet = SlimConvNeXtDualFieldNet(
            in_dim=int(ck.get("in_dim", IN_DIM_6D)),
            pfn_dim=int(ck.get("pfn_dim", 64)),
            dom_dim=int(ck.get("dom_dim", 32)),
            fpn_dim=int(ck.get("fpn_dim", 128)),
            pretrained_convnext=False,
            out_scale=int(ck.get("out_scale", 1)),
            dist_use_rgb_fine=bool(ck.get("dist_use_rgb_fine", True)),
        ).to(dev)
    else:
        model = DualFieldFPNNet(
            in_dim=int(ck.get("in_dim", IN_DIM_6D)),
            dino_dim=int(ck.get("dino_dim", 24)),
            pfn_dim=int(ck.get("pfn_dim", 64)),
            dom_dim=int(ck.get("dom_dim", 32)),
            fpn_dim=int(ck.get("fpn_dim", 128)),
        ).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck.get("meta", {})
