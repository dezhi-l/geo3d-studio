#!/usr/bin/env python3
"""Export `weights/v81_slim_kippi_joint.pt` to a self-contained static-graph ONNX model
(`weights/v81_slim_kippi_joint.onnx`) and verify numerical parity against PyTorch!
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO = Path("/Users/daryl/city_dino_3d/tin_spt_cad_3d")
sys.path.insert(0, str(REPO))

from pipeline.config import WEIGHTS_DIR
from pipeline.dual_field_fpn import SlimConvNeXtDualFieldNet, load_dual_field_model
from pipeline.onnx_infer import select_onnx_session


class DenseV81OnnxWrapper(nn.Module):
    """Wraps `SlimConvNeXtDualFieldNet` with dense `(1, 6, 8, H, W)` pillar inputs (zero scatter ops)."""

    def __init__(self, model: SlimConvNeXtDualFieldNet) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        pil_feat: torch.Tensor,   # (1, 6, 8, H, W)
        pil_valid: torch.Tensor,  # (1, 6, H, W)
        rgb_hi: torch.Tensor,     # (1, 3, 2H, 2W)
        has_rgb: torch.Tensor,    # (1,) 1.0 or 0.0
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, K, C, H, W = pil_feat.shape
        # Exact bit-identical PointPillarsPFN on dense grid
        # pil_feat -> (B*H*W, K, C)
        x = pil_feat.permute(0, 3, 4, 1, 2).reshape(B * H * W, K, C)
        v = pil_valid.permute(0, 2, 3, 1).reshape(B * H * W, K, 1)
        h = self.model.pfn.mlp(x) * v
        h_max = (h + (1.0 - v) * (-1e4)).max(dim=1).values
        h_mean = h.sum(dim=1) / v.sum(dim=1).clamp(min=1.0)
        any_v = (v.sum(dim=1) > 0.5).to(h.dtype)
        pooled = torch.cat([h_max, h_mean], dim=-1) * any_v
        bev_pfn = pooled.reshape(B, H, W, -1).permute(0, 3, 1, 2).contiguous()
        f_bev = self.model.bev_hole_block(bev_pfn)

        # Run RGB stream gated by `has_rgb` scalar so one single ONNX graph supports BOTH RGB & Pure-3D!
        out_rgb = self.model.forward_multimodal(f_bev, rgb_hi=rgb_hi, drop_dom=False, return_ff=False)
        out_3d = self.model.forward_multimodal(f_bev, rgb_hi=None, drop_dom=True, return_ff=False)
        g = has_rgb.reshape(1, 1, 1, 1)
        body_logit = g * out_rgb["body_logit"] + (1.0 - g) * out_3d["body_logit"]
        dist_logit = g * out_rgb["dist_logit"] + (1.0 - g) * out_3d["dist_logit"]
        return torch.sigmoid(body_logit), torch.sigmoid(dist_logit)


def main() -> None:
    src_pt = WEIGHTS_DIR / "v81_slim_kippi_joint.pt"
    dst_onnx = WEIGHTS_DIR / "v81_slim_kippi_joint.onnx"
    model, _ = load_dual_field_model(src_pt, device=torch.device("cpu"))
    model.eval()
    wrapper = DenseV81OnnxWrapper(model).eval()

    # Export with dynamic H, W (tested on 128x128 for fast export & 512x512 for production)
    H, W = 128, 128
    pf = torch.randn(1, 6, 8, H, W, dtype=torch.float32)
    pv = (torch.rand(1, 6, H, W) > 0.3).to(torch.float32)
    rgb = torch.rand(1, 3, H * 2, W * 2, dtype=torch.float32)
    has_rgb = torch.tensor([1.0], dtype=torch.float32)

    t0 = time.time()
    torch.onnx.export(
        wrapper,
        (pf, pv, rgb, has_rgb),
        str(dst_onnx),
        input_names=["pil_feat", "pil_valid", "rgb_hi", "has_rgb"],
        output_names=["body_prob", "dist_prob"],
        dynamic_axes={
            "pil_feat": {3: "H", 4: "W"},
            "pil_valid": {2: "H", 3: "W"},
            "rgb_hi": {2: "H2", 3: "W2"},
            "body_prob": {2: "H2", 3: "W2"},
            "dist_prob": {2: "H2", 3: "W2"},
        },
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    sz_mb = dst_onnx.stat().st_size / 1e6
    print(f"[Exported ONNX] {dst_onnx} ({sz_mb:.1f} MB) in {time.time()-t0:.1f}s", flush=True)

    # Verify numerical parity vs PyTorch on BOTH RGB (1.0) and Pure-3D (0.0) modes!
    sess, info = select_onnx_session(dst_onnx, verbose=True)
    for flag, name in [(1.0, "RGB+3D"), (0.0, "Pure-3D")]:
        hr = torch.tensor([flag], dtype=torch.float32)
        with torch.inference_mode():
            pt_b, pt_d = wrapper(pf, pv, rgb, hr)
        ort_b, ort_d = sess.run(
            ["body_prob", "dist_prob"],
            {"pil_feat": pf.numpy(), "pil_valid": pv.numpy(), "rgb_hi": rgb.numpy(), "has_rgb": hr.numpy()},
        )
        db = float(np.max(np.abs(pt_b.numpy() - ort_b)))
        dd = float(np.max(np.abs(pt_d.numpy() - ort_d)))
        print(f"  [Parity {name:7s}] max_abs_diff(body)={db:.2e} | max_abs_diff(dist)={dd:.2e}", flush=True)
        assert db < 1e-3 and dd < 1e-3, f"Parity mismatch: {db}, {dd}"
    print("[ONNX Parity PASSED!]", flush=True)


if __name__ == "__main__":
    main()
