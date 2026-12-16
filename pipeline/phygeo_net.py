"""First-Principles PhyGeo-Arrange Network (`pipeline/phygeo_net.py`).

Upgrades `SlimConvNeXtDualFieldNet` along three physical & geometric axes:
  1. 8D Physics-Complete HAG-Stratified 3D Pillars (`IN_DIM_8D = 8`):
     `[log1p(HAG)/4, nx, ny, |nz|, planarity, scattering, p_bldg, p_veg]` — preserves signed horizontal
     roof normals `(nx, ny)` to separate touching equal-height gable/sloped roofs while keeping 6 vertical
     HAG bands to separate sub-canopy roofs from overhanging tree branches;
  2. Scale-Invariant Party-Wall Line Field `P_seam ∈ [0, 1]` at `0.10m/px` (routed through paint-immune
     `hr_fuse_dist` structural features so narrow `2m` annexes light up with the same `1.0` strength as
     large rowhouses, while flat painted factories stay `0.0`);
  3. HiSup-style 2D Sub-Pixel Boundary & Seam Attraction Vector Field `AFM = (Δx, Δy) ∈ [-1, 1]^2` at `0.10m/px`.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from shapely.geometry import Polygon

from .config import CACHE_DIR
from .dual_field_fpn import (
    SlimConvNeXtDualFieldNet,
    build_body_and_inner_dist_targets,
    dual_field_loss,
)
from .pfn_hisup_3d import RES_M

IN_DIM_8D = 8


def build_or_load_8d_signed_normal_pillars(name: str, cache_dir: Path = CACHE_DIR) -> dict[str, np.ndarray | float | int]:
    """Build (once) or load 8D HAG-stratified pillars `[log1p(HAG)/4, nx, ny, |nz|, plan, scat, p_bldg, p_veg]`."""
    out_p = cache_dir / f"pfn8d_signed_norm_{name}.npz"
    if out_p.exists():
        z = np.load(out_p)
        data = {
            "x0": float(z["x0"]),
            "y0": float(z["y0"]),
            "H": int(z["H"]),
            "W": int(z["W"]),
            "pil_feat": z["pil_feat"],
            "pil_valid": z["pil_valid"],
            "grid_idx": z["grid_idx"],
        }
        z.close()
        return data

    z6 = np.load(cache_dir / f"pfn6d_hag_softprob_{name}.npz")
    x0, y0, H, W = float(z6["x0"]), float(z6["y0"]), int(z6["H"]), int(z6["W"])
    f6 = z6["pil_feat"]
    v6 = z6["pil_valid"]
    gidx = z6["grid_idx"]
    z6.close()

    p11 = cache_dir / f"pfn11d_0p20m_fullpca_{name}.npz"
    N = len(f6)
    f8 = np.zeros((N, f6.shape[1], IN_DIM_8D), dtype=np.float32)
    f8[:, :, 0] = f6[:, :, 0]     # log1p(HAG)/4
    f8[:, :, 3:8] = f6[:, :, 1:6]  # |nz|, planarity, scattering, p_bldg, p_veg

    if p11.exists():
        z11 = np.load(p11, mmap_mode="r")
        f11_mm = z11["pil_feat"]
        v11_mm = z11["pil_valid"]
        chunk = 500_000
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            c6 = f6[s:e]
            cv6 = v6[s:e]
            c11 = np.asarray(f11_mm[s:e], dtype=np.float32)
            cv11 = np.asarray(v11_mm[s:e], dtype=np.float32)
            diff = np.abs(c6[:, :, None, 0] - c11[:, None, :, 2]) + 0.5 * np.abs(c6[:, :, None, 1] - c11[:, None, :, 5])
            diff = np.where(cv11[:, None, :] > 0.5, diff, 1e6)
            best_k = diff.argmin(axis=2)
            ni = np.arange(e - s)[:, None]
            f8[s:e, :, 1] = c11[ni, best_k, 3] * cv6  # signed nx
            f8[s:e, :, 2] = c11[ni, best_k, 4] * cv6  # signed ny

    np.savez(
        out_p,
        x0=x0,
        y0=y0,
        H=H,
        W=W,
        pil_feat=f8,
        pil_valid=v6,
        grid_idx=gidx,
    )
    return {"x0": x0, "y0": y0, "H": H, "W": W, "pil_feat": f8, "pil_valid": v6, "grid_idx": gidx}


def extract_roof_plane_maps_from_8d_pillars(
    pil_feat: np.ndarray,
    pil_valid: np.ndarray,
    grid_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract 0.20m top-roof `(hag_map [H, W], norm_map [3, H, W])` from 8D HAG-stratified pillars.

    Prefers building-dominant bands (`p_bldg >= p_veg`) so overhanging tree leaves do not pollute roof plane checks.
    """
    H, W = grid_idx.shape
    hag_map = np.zeros((H, W), dtype=np.float32)
    norm_map = np.zeros((3, H, W), dtype=np.float32)
    ys_v, xs_v = np.where(grid_idx >= 0)
    if len(ys_v) == 0:
        return hag_map, norm_map
    idx_v = grid_idx[ys_v, xs_v]
    f_v = pil_feat[idx_v]  # (M, K, 8)
    v_v = pil_valid[idx_v]  # (M, K)
    h_raw = np.where(v_v > 0.5, f_v[:, :, 0], -1.0)
    if f_v.shape[-1] >= 8:
        is_b = (v_v > 0.5) & (f_v[:, :, 6] >= f_v[:, :, 7])
        h_pref = np.where(is_b, f_v[:, :, 0], -1.0)
        best_k = np.where(h_pref.max(axis=1) > 0.0, h_pref.argmax(axis=1), h_raw.argmax(axis=1))
        ni = np.arange(len(idx_v))
        hag_map[ys_v, xs_v] = np.expm1(4.0 * np.maximum(0.0, f_v[ni, best_k, 0]))
        norm_map[0, ys_v, xs_v] = f_v[ni, best_k, 1]
        norm_map[1, ys_v, xs_v] = f_v[ni, best_k, 2]
        norm_map[2, ys_v, xs_v] = f_v[ni, best_k, 3]
    else:
        best_k = h_raw.argmax(axis=1)
        ni = np.arange(len(idx_v))
        hag_map[ys_v, xs_v] = np.expm1(4.0 * np.maximum(0.0, f_v[ni, best_k, 0]))
        norm_map[2, ys_v, xs_v] = f_v[ni, best_k, 1]
    return hag_map, norm_map


def flip_8d_pillars(
    pil_feat: np.ndarray,
    occ_yx: np.ndarray,
    H: int,
    W: int,
    fl_h: bool,
    fl_v: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Flip occupied pillar coordinates AND invert signed horizontal normal components `(nx, ny)` consistently."""
    pf = pil_feat.copy()
    occ = occ_yx.copy()
    if fl_h:
        occ[:, 1] = W - 1 - occ[:, 1]
        if pf.shape[-1] == IN_DIM_8D:
            pf[:, :, 1] = -pf[:, :, 1]
    if fl_v:
        occ[:, 0] = H - 1 - occ[:, 0]
        if pf.shape[-1] == IN_DIM_8D:
            pf[:, :, 2] = -pf[:, :, 2]
    return pf, occ


def build_phygeo_targets(
    gt_polys: list[Polygon],
    x0: float,
    y0: float,
    H: int,
    W: int,
    res_m: float = 0.10,
    trunc_m: float = 2.20,
    max_inst_w: float = 6.0,
) -> dict[str, np.ndarray]:
    """Build `(gt_body, gt_dist, gt_weight, gt_seam_band, gt_seam_line, gt_wall_1px)` at `res_m` (e.g. `0.10m`).

    - `gt_seam_line (uint8)`: Scale-invariant crisp party-wall target (`~0.35m` tight inter-building overlap band),
      100% independent of building size (`3 m^2` annex == `1000 m^2` hall) and strictly `0` inside single roofs!
    - `gt_wall_1px (uint8)`: 1-pixel raster of all GT outer eaves + interior party walls, used to compute exact
      per-tile 2D attraction vectors `AFM (Δx, Δy)` on the fly in `<2ms` with zero RAM bloat.
    """
    base = build_body_and_inner_dist_targets(
        gt_polys, x0, y0, H, W, res_m=res_m, trunc_m=trunc_m, max_inst_w=max_inst_w
    )
    tight_r = max(2, int(round(0.28 / res_m)))  # ~0.28m radius -> ~0.35-0.45m crisp party-wall line!
    k_tight = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tight_r + 1, 2 * tight_r + 1))
    tight_cnt = np.zeros((H, W), dtype=np.uint16)
    wall_1px = np.zeros((H, W), dtype=np.uint8)
    pad_px = tight_r + 3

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

        m = np.zeros((by1 - by0, bx1 - bx0), dtype=np.uint8)
        ext = np.asarray(poly.exterior.coords, dtype=np.float64)
        px = np.round((ext[:, 0] - x0) / res_m).astype(np.int32) - bx0
        py = np.round((ext[:, 1] - y0) / res_m).astype(np.int32) - by0
        pts = np.stack([px, py], axis=1).reshape(-1, 1, 2)
        cv2.fillPoly(m, [pts], 1)
        cv2.polylines(wall_1px[by0:by1, bx0:bx1], [pts], isClosed=True, color=1, thickness=1)
        for hole in poly.interiors:
            hc = np.asarray(hole.coords, dtype=np.float64)
            hpts = np.stack(
                [np.round((hc[:, 0] - x0) / res_m).astype(np.int32) - bx0, np.round((hc[:, 1] - y0) / res_m).astype(np.int32) - by0],
                axis=1,
            ).reshape(-1, 1, 2)
            cv2.fillPoly(m, [hpts], 0)
            cv2.polylines(wall_1px[by0:by1, bx0:bx1], [hpts], isClosed=True, color=1, thickness=1)

        if np.any(m):
            tight_cnt[by0:by1, bx0:bx1] += cv2.dilate(m, k_tight).astype(np.uint16)

    base["gt_seam_line"] = (tight_cnt >= 2).astype(np.uint8)
    base["gt_wall_1px"] = wall_1px
    return base


def compute_tile_afm_targets(
    wall_1px_tile: np.ndarray,
    res_m: float = 0.10,
    trunc_m: float = 0.80,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact 2D boundary attraction field `(2, H, W)` in `[-1, 1]` and band mask `(H, W)` on a crop."""
    H, W = wall_1px_tile.shape
    if not np.any(wall_1px_tile > 0):
        return np.zeros((2, H, W), dtype=np.float32), np.zeros((H, W), dtype=np.float32)
    edt_px, inds = distance_transform_edt(wall_1px_tile == 0, return_indices=True)
    dist_m = edt_px * res_m
    band = (dist_m <= trunc_m).astype(np.float32)
    yy, xx = np.indices((H, W), dtype=np.float32)
    dx = np.clip(((inds[1].astype(np.float32) - xx) * res_m) / trunc_m, -1.0, 1.0) * band
    dy = np.clip(((inds[0].astype(np.float32) - yy) * res_m) / trunc_m, -1.0, 1.0) * band
    return np.stack([dx, dy], axis=0).astype(np.float32), band


class PhyGeoNet(SlimConvNeXtDualFieldNet):
    """First-Principles Multimodal Geometric Field Network (`0.10m` `Body + Decoupled Dist + Seam + 2D AFM`)."""

    def __init__(
        self,
        in_dim: int = IN_DIM_8D,
        pfn_dim: int = 64,
        dom_dim: int = 32,
        fpn_dim: int = 128,
        pretrained_convnext: bool = False,
        out_scale: int = 2,
    ):
        super().__init__(
            in_dim=in_dim,
            pfn_dim=pfn_dim,
            dom_dim=dom_dim,
            fpn_dim=fpn_dim,
            pretrained_convnext=pretrained_convnext,
            out_scale=out_scale,
            dist_use_rgb_fine=False,
        )
        head_ch = 48 if out_scale == 2 else fpn_dim
        # Scale-invariant party-wall line head (on paint-immune structural branch!)
        self.head_seam = nn.Sequential(
            nn.Conv2d(head_ch, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )
        # HiSup 2D sub-pixel boundary & seam attraction vector head (Δx, Δy) in [-1, 1]
        self.head_afm = nn.Sequential(
            nn.Conv2d(head_ch, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 2, 1),
        )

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
            feat_edge = self.hr_fuse(torch.cat([f_up, f_fine], dim=1))
            feat_struct = self.hr_fuse_dist(f_up) if self.hr_fuse_dist is not None else feat_edge
        else:
            feat_edge = feat
            feat_struct = feat

        out = {
            "body_logit": self.head_body(feat_edge),
            "dist_logit": self.head_dist(feat_struct),
            "seam_logit": self.head_seam(feat_struct),
            "afm_pred": torch.tanh(self.head_afm(feat_edge)),
            "gate": gate,
        }
        if return_ff:
            out["ff_pred"] = self.head_ff(feat)
        return out

    def warm_start_from_v75(self, ckpt_path: Path | str) -> int:
        """Warm-start all shared 6D/8D PFN + ConvNeXt + Res-FPN + HR heads without losing pretrained step-0 accuracy."""
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        dst = self.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in dst and dst[k].shape == v.shape:
                dst[k] = v
                loaded += 1
            elif k == "pfn.mlp.0.weight" and k in dst and v.shape[1] == 6 and dst[k].shape[1] == 8 and dst[k].shape[0] == v.shape[0]:
                # Exact channel alignment: [0:hag] -> [0], [1..5:|nz|..p_veg] -> [3..7], zero-init [1:nx, 2:ny]!
                w_new = torch.zeros_like(dst[k])
                w_new[:, 0] = v[:, 0]
                w_new[:, 3:8] = v[:, 1:6]
                dst[k] = w_new
                loaded += 1
        # Also initialize decoupled hr_fuse_dist from hr_fuse[:, :48] if checkpoint was coupled!
        if "hr_fuse_dist.0.weight" in dst and "hr_fuse_dist.0.weight" not in src and "hr_fuse.0.weight" in src:
            dst["hr_fuse_dist.0.weight"] = src["hr_fuse.0.weight"][:, :48, :, :].clone()
            for sub_k in ("1.weight", "1.bias", "3.weight", "4.weight", "4.bias"):
                if f"hr_fuse.{sub_k}" in src and f"hr_fuse_dist.{sub_k}" in dst:
                    dst[f"hr_fuse_dist.{sub_k}"] = src[f"hr_fuse.{sub_k}"].clone()
            loaded += 1
        self.load_state_dict(dst, strict=False)
        return loaded


def phygeo_loss(
    out: dict[str, torch.Tensor],
    gt_body: torch.Tensor,
    gt_dist: torch.Tensor,
    gt_weight: torch.Tensor,
    gt_seam_band: torch.Tensor,
    gt_seam_line: torch.Tensor,
    gt_afm: torch.Tensor,
    gt_afm_mask: torch.Tensor,
    valid_mask: torch.Tensor,
    ohem_bg_w: float = 3.0,
    seam_zero_w: float = 2.0,
    afm_w: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combined First-Principles Loss: Dual-Field + Scale-Invariant Seam Line (OHEM + Roof-Interior Neg) + optional AFM."""
    l_df, stats = dual_field_loss(
        out["body_logit"],
        out["dist_logit"],
        gt_body,
        gt_dist,
        gt_weight,
        gt_seam_band,
        valid_mask,
        ohem_bg_w=ohem_bg_w,
        seam_zero_w=seam_zero_w,
    )

    vm = valid_mask.float()
    sl = out["seam_logit"].squeeze(1)
    sp = torch.sigmoid(sl)
    gs = gt_seam_line.float()

    # Balanced pos_w=5.0 + strong single-roof negative weight (4x) + OHEM hard-negative mining on false P_seam!
    pos_w = sl.new_tensor(5.0)
    bce_s = F.binary_cross_entropy_with_logits(sl, gs, pos_weight=pos_w, reduction="none")
    single_roof_neg = ((gt_body > 0.5) & (gt_seam_band < 0.5)).float()
    hard_seam_fp = ((gs < 0.5) & (sp.detach() > 0.30)).float()
    w_s = vm * (1.0 + 3.0 * single_roof_neg) * (1.0 + 4.0 * hard_seam_fp)
    loss_seam_bce = (bce_s * w_s).sum() / w_s.sum().clamp_min(1.0)

    inter_s = 2.0 * (sp * gs * vm).sum()
    loss_seam_dice = 1.0 - (inter_s + 1.0) / ((sp * vm).sum() + (gs * vm).sum() + 1.0)
    loss_seam = 0.65 * loss_seam_bce + 0.65 * loss_seam_dice

    loss_afm = sl.new_tensor(0.0)
    if afm_w > 0.0:
        am = (gt_afm_mask * vm).unsqueeze(1)
        l1_afm = F.smooth_l1_loss(out["afm_pred"], gt_afm, beta=0.08, reduction="none")
        loss_afm = (l1_afm * am).sum() / am.sum().clamp_min(1.0)

    total = l_df + loss_seam + afm_w * loss_afm
    stats["loss"] = float(total.detach().item())
    stats["seam"] = float(loss_seam.detach().item())
    stats["afm"] = float(loss_afm.detach().item())
    return total, stats


def save_phygeo_model(path: Path | str, model: PhyGeoNet, meta: dict | None = None) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "arch": "PhyGeoNet",
            "in_dim": model.in_dim,
            "pfn_dim": model.pfn_dim,
            "dom_dim": model.dom_dim,
            "fpn_dim": model.fpn_dim,
            "out_scale": model.out_scale,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "meta": meta or {},
        },
        p,
    )


def load_phygeo_model(path: Path | str, device: torch.device | str | None = None) -> tuple[PhyGeoNet, dict]:
    dev = torch.device(device) if device is not None else torch.device("cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = PhyGeoNet(
        in_dim=int(ck.get("in_dim", IN_DIM_8D)),
        pfn_dim=int(ck.get("pfn_dim", 64)),
        dom_dim=int(ck.get("dom_dim", 32)),
        fpn_dim=int(ck.get("fpn_dim", 128)),
        pretrained_convnext=False,
        out_scale=int(ck.get("out_scale", 2)),
    ).to(dev)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck.get("meta", {})
