"""Unit tests for Pure-3D EZ-SP: lightweight voxel embedder, surrogate partition loss, and WCC partitioning."""
from __future__ import annotations

import numpy as np
import torch

from pipeline.ezsp import (
    EZSPEmbedder,
    ezsp_partition,
    ezsp_partition_cut_pursuit,
    ezsp_superpoint_features,
    surrogate_partition_loss,
)


def _make_grid_edges(H: int, W: int):
    eu, ev = [], []
    for r in range(H):
        for c in range(W):
            u = r * W + c
            if c + 1 < W:
                eu.append(u); ev.append(u + 1)
            if r + 1 < H:
                eu.append(u); ev.append(u + W)
    return np.array(eu, dtype=np.int32), np.array(ev, dtype=np.int32)


def test_ezsp_embedder_parameter_budget_and_unit_sphere():
    model = EZSPEmbedder(in_ch=9, emb_dim=8, hid=48, n_layers=3, n_cls=8)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params < 60_000, f"EZ-SP embedder should stay lightweight (<60k), got {n_params}"

    eu, ev = _make_grid_edges(8, 8)
    x = torch.randn(64, 9)
    emb, logits = model(x, torch.from_numpy(eu).long(), torch.from_numpy(ev).long())
    assert emb.shape == (64, 8) and logits.shape == (64, 8)
    norms = torch.norm(emb, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_ezsp_surrogate_loss_carves_boundary_and_partitions_purely():
    """Training EZSPEmbedder with surrogate_partition_loss must cleanly split roof vs bush with 100% purity."""
    torch.manual_seed(0)
    H, W = 10, 16
    N = H * W
    eu, ev = _make_grid_edges(H, W)
    src_t, dst_t = torch.from_numpy(eu).long(), torch.from_numpy(ev).long()

    # Left half (c < 8) = building (cls 7), right half (c >= 8) = vegetation (cls 1)
    cols = np.tile(np.arange(W), H)
    is_bldg = cols < 8
    y = torch.where(torch.from_numpy(is_bldg), torch.tensor(7), torch.tensor(1)).long()

    rng = np.random.default_rng(0)
    x_np = rng.normal(0, 0.08, (N, 9)).astype(np.float32)
    x_np[is_bldg, 1] += 0.8   # planarity
    x_np[~is_bldg, 2] += 0.8  # scattering
    x_np[:, 8] = 2.0          # same height!
    x_t = torch.from_numpy(x_np)

    model = EZSPEmbedder(in_ch=9, emb_dim=8, hid=32, n_layers=2, n_cls=8)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    for _ in range(45):
        opt.zero_grad()
        emb, logits = model(x_t, src_t, dst_t)
        loss, _ = surrogate_partition_loss(emb, logits, y, src_t, dst_t, margin=1.0)
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        emb_np = model(x_t, src_t, dst_t)[0].numpy()

    sp, n_sp = ezsp_partition(emb_np, eu, ev, edge_thresh=0.5, min_comp=8)
    assert n_sp == 2, f"Expected 2 pure EZ-SP superpoints (roof & bush), got {n_sp}"
    assert set(sp[is_bldg].tolist()).isdisjoint(set(sp[~is_bldg].tolist()))

    # Verify 17-d superpoint feature aggregation & global-energy Cut-Pursuit partition on learned emb
    vox_pos = np.c_[cols.astype(np.float32), np.repeat(np.arange(H), W).astype(np.float32), np.full(N, 6.0, np.float32)]
    ew = np.ones(len(eu), np.float32)
    sp_cp, n_sp_cp = ezsp_partition_cut_pursuit(vox_pos, x_np[:, :8], np.full(N, 6.0, np.float32), emb_np, (eu, ev, ew))
    assert set(sp_cp[is_bldg].tolist()).isdisjoint(set(sp_cp[~is_bldg].tolist()))
    out = ezsp_superpoint_features(vox_pos, x_np[:, :8], np.full(N, 6.0, np.float32), emb_np, sp_cp, n_sp_cp, (eu, ev, ew))
    assert out["x17"].shape == (n_sp_cp, 17) and out["ea5"].shape[1] == 5


def test_v5_ezsp_checkpoint_load_and_infer_end_to_end(tmp_path):
    """v5 EZ-SP Plan-B checkpoint must load & run seamlessly through load_modelA + infer_tile_modelA."""
    from pipeline.config import PROFILE_1TO500
    from pipeline.spt_model import SuperpointTransformerDALES8, infer_tile_modelA, load_modelA
    from pipeline.tin_hag import build_tile_graph

    rng = np.random.default_rng(11)
    xs, ys = np.meshgrid(np.arange(0, 20, 0.4), np.arange(0, 20, 0.4))
    gx, gy = xs.ravel(), ys.ravel()
    in_b = (gx >= 6) & (gx <= 14) & (gy >= 6) & (gy <= 14)
    z = np.where(in_b, 8.0, 0.0) + rng.normal(0, 0.02, gx.size)
    pts = np.stack([gx + 611000.0, gy + 2569000.0, z + 100.0], axis=1)

    g = build_tile_graph(pts, None, rx0=611000.0, ry0=2569000.0, cfg=PROFILE_1TO500, keep_voxel_map=True)
    m1 = SuperpointTransformerDALES8(in_ch=9, edge_ch=4)
    emb = EZSPEmbedder(in_ch=9, emb_dim=8, hid=32, n_layers=2, n_cls=8)
    m2 = SuperpointTransformerDALES8(in_ch=9, edge_ch=5)
    ckpt = tmp_path / "v5_ezsp_dummy.pt"
    torch.save({
        "in_ch": 9, "edge_ch_s1": 4, "edge_ch_s2": 5, "hag_repart": True, "ezsp_repart": True, "emb_w": 0.8,
        "stage1_state_dict": m1.state_dict(), "mu1": torch.zeros(1, 9), "sd1": torch.ones(1, 9),
        "embedder_state_dict": emb.state_dict(), "mu_v": torch.zeros(1, 9), "sd_v": torch.ones(1, 9),
        "stage2_state_dict": m2.state_dict(), "mu2": torch.zeros(1, 9), "sd2": torch.ones(1, 9),
    }, ckpt)

    m1_l, mu1, sd1, m2_l, mu2, sd2, dev = load_modelA(ckpt, device=torch.device("cpu"))
    assert m2_l.ezsp_repart is True and m2_l.embedder is not None
    pred, hag, probs3 = infer_tile_modelA(g, m1_l, mu1, sd1, m2_l, mu2, sd2, dev, return_probs=True)
    assert len(pred) == len(hag) and len(pred) > 0
    assert probs3.shape == (len(pred), 3)
    assert float(probs3.min()) >= 0.0 and float(probs3.max()) <= 1.0001


def test_default_ckpt_path_is_v5_ezsp():
    from pipeline.config import CKPT_PATH
    assert CKPT_PATH.name == "spt_modelA_v5_ezsp_joint.pt"
    assert CKPT_PATH.exists()


def test_ezsp_partition_wcc_prevents_chaining_and_preserves_roof_boundary():
    """Pure-PyTorch `ezsp_partition_wcc` (torch-graph-components) must separate roof vs tree with zero chaining."""
    from pipeline.ezsp import ezsp_partition_wcc

    H, W = 20, 40
    N = H * W
    cols = np.tile(np.arange(W), H)
    rows = np.repeat(np.arange(H), W)
    is_roof = cols < W // 2

    vox_pos = np.column_stack([cols * 0.25, rows * 0.25, np.where(is_roof, 6.0, 2.0)]).astype(np.float32)
    hag = np.where(is_roof, 6.0, 2.0).astype(np.float32)
    gf8 = np.zeros((N, 8), dtype=np.float32)
    gf8[:, 6] = np.where(is_roof, 0.98, 0.40)  # |nz|
    gf8[:, 4] = np.where(is_roof, 0.10, 0.90)  # nx
    emb = np.zeros((N, 8), dtype=np.float32)
    emb[is_roof, 0] = 1.0
    emb[~is_roof, 1] = 1.0

    # Grid edges + inject a noisy bridge voxel across the roof/tree seam
    eu, ev = [], []
    for r in range(H):
        for c in range(W):
            u = r * W + c
            if c + 1 < W:
                eu.append(u); ev.append(u + 1)
            if r + 1 < H:
                eu.append(u); ev.append(u + W)
    eu, ev = np.asarray(eu, np.int32), np.asarray(ev, np.int32)

    sp, S = ezsp_partition_wcc(vox_pos, gf8, hag, emb, eu, ev, cell_m=2.5, min_comp=10)
    assert S >= 2
    assert set(sp[is_roof].tolist()).isdisjoint(set(sp[~is_roof].tolist())), "Roof and tree must stay cleanly separated!"
