"""v6.1 Streamlined Multi-Modal Building Footprint Network (anchored on `release/v6.0-pure3d-cad`).

Architecture:
  - Stream A (3D Base): 6D Rotation-Invariant Fixed-HAG-Band PointPillars (`64ch`)
    + Dilated Residual Hole-Filling Block (`dilation=2`, `64->64ch`) -> `F_bev (64ch)`
    (Zero hand-crafted 4D HAG summary features — PFN learns directly from the 6 physical HAG strata.)
  - Stream B (Independently Optional Vision, 2D BEV only — NEVER projected onto Stage-1 3D points):
    - `0.10m/px` RGB via lossless `PixelUnshuffle(2)` -> `16ch` sharp eave edge stream
    - Frozen `DINOv3-SAT` PCA24 (`1.6m/px`) -> `16ch` semantic stream
    Both streams are independently optional (`RGB+DINOv3`, `RGB-only`, `DINOv3-only`, or `NoDOM Pure-3D`).
  - Spatial Gated Cross-Modal Fusion (`W(x,y) = sigmoid(Conv([F_bev, F_dom]))`) + 30% Modality Dropout
    -> `8.2M` Lightweight Res-FPN -> 3-Class Softmax (`Bg / Interior / PartyWall`) + CornerNet `Junc` + `AFM`.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pfn_hisup_3d import (
    IN_DIM_6D,
    TILE_PX,
    PointPillarsPFN,
    _ResBlock,
    decode_hisup_native,
    filter_nested_polygons_p2,
    get_tile_pillars,
)


class _DilatedHoleResBlock(nn.Module):
    """Dilation=2 residual block to bridge local 0.20m LiDAR scan holes in BEV."""

    def __init__(self, ci: int, co: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ci, co, 3, padding=2, dilation=2, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.GELU(),
            nn.Conv2d(co, co, 3, padding=1, bias=False),
            nn.GroupNorm(min(8, co), co),
            nn.GELU(),
        )
        self.skip = nn.Conv2d(ci, co, 1, bias=False) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class MultiModalV6Net(nn.Module):
    """v6.1 Streamlined Multi-Modal Network:
    6D HAG-Band PFN (64ch) + Dilated Hole Block -> `F_bev (64ch)`
    + Independently optional 0.10m RGB `PixelUnshuffle(2)` (16ch) & Frozen DINOv3 PCA24 (16ch) -> `F_dom (32ch)`
    -> Spatial Gated Cross-Modal Fusion (96ch) -> Lightweight Res-FPN -> `sem3 + junc + afm`.
    """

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

        # Stream A: 6D HAG-Band PointPillars + Dilated Hole-Filling (zero hand-crafted 4D stats)
        self.pfn = PointPillarsPFN(in_dim=in_dim, out_dim=pfn_dim)
        self.bev_hole_block = _DilatedHoleResBlock(pfn_dim, pfn_dim)

        # Stream B: Independently optional 0.10m RGB PixelUnshuffle(2) & DINOv3-SAT Semantic Stream
        half_dom = dom_dim // 2
        self.rgb_edge = nn.Sequential(
            nn.PixelUnshuffle(2),  # (B, 3, 2H, 2W) -> (B, 12, H, W) lossless!
            nn.Conv2d(12, 24, 3, padding=1, bias=False),
            nn.GroupNorm(6, 24),
            nn.GELU(),
            nn.Conv2d(24, half_dom, 3, padding=1, bias=False),
            nn.GroupNorm(4, half_dom),
            nn.GELU(),
        )
        self.dino_proj = nn.Sequential(
            nn.Conv2d(dino_dim, half_dom, 1, bias=False),
            nn.GroupNorm(4, half_dom),
            nn.GELU(),
        )

        # Spatial Gated Cross-Modal Fusion
        self.gate_conv = nn.Sequential(
            nn.Conv2d(pfn_dim + dom_dim, 32, 3, padding=1, bias=False),
            nn.GroupNorm(4, 32),
            nn.GELU(),
            nn.Conv2d(32, 1, 1),
        )

        # Lightweight ~8.2M Res-FPN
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

        self.head_sem3 = nn.Conv2d(fpn_dim, 3, 1)
        self.head_junc = nn.Conv2d(fpn_dim, 1, 1)
        nn.init.constant_(self.head_junc.bias, -2.19)
        self.head_afm = nn.Conv2d(fpn_dim, 2, 1)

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
        half_dom = self.dom_dim // 2
        if drop_dom or (rgb_hi is None and dino_lr is None):
            f_dom = f_bev.new_zeros((B, self.dom_dim, H, W))
            gate = f_bev.new_zeros((B, 1, H, W))
        else:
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
        return dict(
            sem3=self.head_sem3(feat),
            junc=self.head_junc(feat),
            afm=torch.tanh(self.head_afm(feat)),
            gate=gate,
        )


def save_multimodal_v6_model(path: Path, model: MultiModalV6Net, meta: dict | None = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "name": "MultiModalV6Net_6D_HAG_RGB_DINOv3",
        "in_dim": int(model.in_dim),
        "dino_dim": int(model.dino_dim),
        "pfn_dim": int(model.pfn_dim),
        "dom_dim": int(model.dom_dim),
        "fpn_dim": int(model.fpn_dim),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "meta": meta or {},
    }, path)
    return path


def load_multimodal_v6_model(path: Path, device: torch.device | None = None) -> tuple[MultiModalV6Net, dict]:
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = MultiModalV6Net(
        in_dim=int(ck.get("in_dim", IN_DIM_6D)),
        dino_dim=int(ck.get("dino_dim", 24)),
        pfn_dim=int(ck.get("pfn_dim", 64)),
        dom_dim=int(ck.get("dom_dim", 32)),
        fpn_dim=int(ck.get("fpn_dim", 128)),
    ).to(device)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    return model, ck.get("meta", {})


@torch.inference_mode()
def predict_multimodal_v6_sliding_window(
    pillar_bundle: dict,
    model: MultiModalV6Net,
    rgb_0p1m: np.ndarray | None = None,
    dino_1p6m: np.ndarray | None = None,
    tile_px: int = TILE_PX,
    stride: int | None = None,
    device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """50%-overlap Hann-blended BEV inference -> `(body_prob, party_prob, junc_prob, afm, gate_map)`.

    `rgb_0p1m` shape `(2H, 2W, 3)` uint8 (optional); `dino_1p6m` shape `(H//8, W//8, C)` float32 (optional).
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    H, W = int(pillar_bundle["H"]), int(pillar_bundle["W"])
    pil_feat = pillar_bundle["pil_feat"]
    pil_valid = pillar_bundle["pil_valid"]
    grid_idx = pillar_bundle["grid_idx"]
    has_pts = pillar_bundle["has_pts"]

    th = min(tile_px, max(32, (H // 16) * 16))
    tw = min(tile_px, max(32, (W // 16) * 16))
    if stride is None:
        stride = max(16, min(th, tw) // 2)

    ys = list(range(0, max(H - th, 0) + 1, stride))
    if not ys or ys[-1] != max(H - th, 0):
        ys.append(max(H - th, 0))
    xs = list(range(0, max(W - tw, 0) + 1, stride))
    if not xs or xs[-1] != max(W - tw, 0):
        xs.append(max(W - tw, 0))

    wy = (0.05 + 0.95 * np.hanning(th)).astype(np.float32)
    wx = (0.05 + 0.95 * np.hanning(tw)).astype(np.float32)
    win = np.outer(wy, wx).astype(np.float32)

    acc_b = np.zeros((H, W), dtype=np.float32)
    acc_p = np.zeros((H, W), dtype=np.float32)
    acc_j = np.zeros((H, W), dtype=np.float32)
    acc_a = np.zeros((2, H, W), dtype=np.float32)
    acc_g = np.zeros((H, W), dtype=np.float32)
    acc_w = np.zeros((H, W), dtype=np.float32)

    for y0 in ys:
        for x0 in xs:
            pf, pv, occ = get_tile_pillars(pil_feat, pil_valid, grid_idx, y0, x0, tile_h=th, tile_w=tw)
            if len(occ) == 0:
                acc_w[y0 : y0 + th, x0 : x0 + tw] += win
                continue
            f_bev = model.encode_bev(
                torch.from_numpy(pf).to(device),
                torch.from_numpy(pv).to(device),
                torch.from_numpy(occ).to(device),
                th, tw,
            )
            rgb_t = None
            if rgb_0p1m is not None:
                rc = np.asarray(rgb_0p1m[2 * y0 : 2 * (y0 + th), 2 * x0 : 2 * (x0 + tw)], dtype=np.float32) / 255.0
                rgb_t = torch.from_numpy(rc).permute(2, 0, 1).unsqueeze(0).to(device)
            dino_t = None
            if dino_1p6m is not None:
                dy0, dy1 = y0 // 8, max(y0 // 8 + 1, (y0 + th) // 8)
                dx0, dx1 = x0 // 8, max(x0 // 8 + 1, (x0 + tw) // 8)
                dc = np.asarray(dino_1p6m[dy0:dy1, dx0:dx1], dtype=np.float32)
                dino_t = torch.from_numpy(dc).permute(2, 0, 1).unsqueeze(0).to(device)

            o = model.forward_multimodal(f_bev, rgb_hi=rgb_t, dino_lr=dino_t, drop_dom=False)
            p3 = torch.softmax(o["sem3"], dim=1)[0].cpu().numpy()
            acc_b[y0 : y0 + th, x0 : x0 + tw] += (1.0 - p3[0]) * win
            acc_p[y0 : y0 + th, x0 : x0 + tw] += p3[2] * win
            acc_j[y0 : y0 + th, x0 : x0 + tw] += torch.sigmoid(o["junc"])[0, 0].cpu().numpy() * win
            acc_a[:, y0 : y0 + th, x0 : x0 + tw] += o["afm"][0].cpu().numpy() * win[None, :, :]
            acc_g[y0 : y0 + th, x0 : x0 + tw] += o["gate"][0, 0].cpu().numpy() * win
            acc_w[y0 : y0 + th, x0 : x0 + tw] += win

    w_safe = np.maximum(acc_w, 1e-6)
    pb = (acc_b / w_safe).astype(np.float32)
    pp = (acc_p / w_safe).astype(np.float32)
    pj = (acc_j / w_safe).astype(np.float32)
    pa = (acc_a / w_safe[None, :, :]).astype(np.float32)
    pg = (acc_g / w_safe).astype(np.float32)
    pb[~has_pts] = 0.0
    pp[~has_pts] = 0.0
    pj[~has_pts] = 0.0
    pa[:, ~has_pts] = 0.0
    pg[~has_pts] = 0.0
    return pb, pp, pj, pa, pg


__all__ = [
    "MultiModalV6Net",
    "_DilatedHoleResBlock",
    "decode_hisup_native",
    "filter_nested_polygons_p2",
    "load_multimodal_v6_model",
    "predict_multimodal_v6_sliding_window",
    "save_multimodal_v6_model",
]
