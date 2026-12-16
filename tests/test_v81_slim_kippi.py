"""Unit tests for v8.1 Slim-KIPPI checkpoint slimming and bit-exact equivalence."""
from __future__ import annotations

from pathlib import Path

import torch

from pipeline.dual_field_fpn import SlimConvNeXtDualFieldNet, load_dual_field_model
from pipeline.phygeo_net import PhyGeoNet, save_phygeo_model
from run_v81_kippi import export_slim_checkpoint_from_v80


def test_export_slim_v81_checkpoint_is_bit_exact(tmp_path: Path):
    """Stripping unused `head_seam`/`head_afm` from PhyGeoNet produces a pure 2-head SlimConvNeXtDualFieldNet
    with bit-exact identical `(body_logit, dist_logit)` outputs!
    """
    m80 = PhyGeoNet(in_dim=8, pretrained_convnext=False, out_scale=2).eval()
    ck80 = tmp_path / "v80.pt"
    ck81 = tmp_path / "v81_slim.pt"
    save_phygeo_model(ck80, m80, meta={"tag": "v8.0-test"})

    n_kept = export_slim_checkpoint_from_v80(ck80, ck81)
    assert n_kept > 100

    m81, meta = load_dual_field_model(ck81, device="cpu")
    assert isinstance(m81, SlimConvNeXtDualFieldNet)
    assert m81.in_dim == 8 and m81.out_scale == 2 and m81.dist_use_rgb_fine is False
    assert meta["tag"] == "v8.1-slim-kippi"
    assert not hasattr(m81, "head_seam") and not hasattr(m81, "head_afm")

    f_bev = torch.randn(1, 64, 32, 32)
    rgb = torch.rand(1, 3, 64, 64)
    with torch.inference_mode():
        o80 = m80.forward_multimodal(f_bev, rgb_hi=rgb, drop_dom=False, return_ff=False)
        o81 = m81.forward_multimodal(f_bev, rgb_hi=rgb, drop_dom=False, return_ff=False)
    assert float((o80["body_logit"] - o81["body_logit"]).abs().max().item()) == 0.0
    assert float((o80["dist_logit"] - o81["dist_logit"]).abs().max().item()) == 0.0
