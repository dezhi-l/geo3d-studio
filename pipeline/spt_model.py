"""Stage-1 & Stage-2: Minimal 9+4 Pure-Geometry Superpoint Transformer (Zero RGB, Zero CSF) + Adaptive Graph-Cut."""
from __future__ import annotations

import time
from pathlib import Path

import laspy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv

from .config import CKPT_PATH, EDGE_4D_COLS, NODE_P1_COLS, NODE_S2_BASE_COLS, PROFILE_1TO500
from .dinov3_3d_lift import lift_2d_features_to_superpoints, lift_2d_features_to_voxels
from .ezsp import EZSPEmbedder, ezsp_partition_cut_pursuit, ezsp_partition_wcc
from .refine import features_9p4, refine_graph, tin_dtm_vertices, voxel_hag
from .tin_hag import delaunay_tin_hag, filter_connected_ground


class SuperpointTransformerDALES8(nn.Module):
    """Lightweight 4-layer edge-conditioned Superpoint Transformer (official DALES-8 output head)."""

    def __init__(self, in_ch: int = 9, edge_ch: int = 4, hid: int = 96, n_layers: int = 4, n_cls: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Linear(in_ch, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
            nn.Linear(hid, hid),
            nn.LayerNorm(hid),
            nn.GELU(),
        )
        self.convs = nn.ModuleList([
            TransformerConv(hid, hid, heads=4, concat=False, edge_dim=edge_ch, dropout=0.1, beta=True)
            for _ in range(n_layers)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        self.ffns = nn.ModuleList([
            nn.Sequential(nn.Linear(hid, hid * 2), nn.GELU(), nn.Dropout(0.1), nn.Linear(hid * 2, hid))
            for _ in range(n_layers)
        ])
        self.norms2 = nn.ModuleList([nn.LayerNorm(hid) for _ in range(n_layers)])
        self.head = nn.Sequential(nn.Linear(hid, hid // 2), nn.GELU(), nn.Linear(hid // 2, n_cls))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        for conv, n1, ffn, n2 in zip(self.convs, self.norms, self.ffns, self.norms2):
            h = n1(h + conv(h, edge_index, edge_attr))
            h = n2(h + ffn(h))
        return self.head(h)


def slice_p1(g: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """Slice Pass-1 minimal 9-d pure-geometry node features and 4-d SO(2)-invariant edge features."""
    return g["x"][:, NODE_P1_COLS], g["edge_attr"][:, EDGE_4D_COLS]


def adaptive_graphcut_probs(
    probs: np.ndarray,
    edge_index: np.ndarray,
    edge_4d: np.ndarray,
    hag_m: np.ndarray,
    n_iters: int = 8,
) -> np.ndarray:
    """Zero-magic-lambda adaptive 3D Graph-Cut / mean-field MRF smoothing returning smoothed probabilities."""
    S = len(probs)
    u, v = edge_index[0], edge_index[1]
    ndot = np.clip(edge_4d[:, 2], 0.0, 1.0)
    dhag = np.abs(hag_m[u] - hag_m[v])
    w = (ndot * np.exp(-dhag / 1.5)).astype(np.float32)

    p = probs.copy().astype(np.float32)
    deg = np.bincount(u, weights=w, minlength=S).astype(np.float32) + 1e-6
    for _ in range(n_iters):
        msg = np.zeros_like(p)
        for c in (0, 1, 7):
            msg[:, c] = np.bincount(u, weights=w * p[v, c], minlength=S) / deg
        p = 0.65 * probs + 0.35 * msg
    return p


def adaptive_graphcut_building(
    probs: np.ndarray,
    edge_index: np.ndarray,
    edge_4d: np.ndarray,
    hag_m: np.ndarray,
    n_iters: int = 8,
) -> np.ndarray:
    """Zero-magic-lambda adaptive 3D Graph-Cut / mean-field MRF smoothing returning argmax classes."""
    return adaptive_graphcut_probs(probs, edge_index, edge_4d, hag_m, n_iters=n_iters).argmax(1)


def load_modelA(ckpt_path: Path = CKPT_PATH, device: torch.device | None = None):
    """Load unified 2-stage Model A checkpoint (supports v1/v2/v3 pure-3D and v4 3D-native DINOv3 lift)."""
    if device is None:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    edge_ch_s1 = int(ck.get("edge_ch_s1", 4))
    edge_ch_s2 = int(ck.get("edge_ch_s2", ck.get("edge_ch", 4)))
    in_ch_s2 = int(ck.get("in_ch_s2", ck.get("in_ch", 9)))
    m1 = SuperpointTransformerDALES8(in_ch=9, edge_ch=edge_ch_s1, hid=96, n_layers=4, n_cls=8).to(device)
    m1.load_state_dict(ck["stage1_state_dict"])
    m1.eval()
    m2 = SuperpointTransformerDALES8(in_ch=in_ch_s2, edge_ch=edge_ch_s2, hid=96, n_layers=4, n_cls=8).to(device)
    m2.load_state_dict(ck["stage2_state_dict"])
    m2.eval()
    m2.hag_repart = bool(ck.get("hag_repart", False))
    m2.edge_ch = edge_ch_s2
    m2.in_ch = in_ch_s2
    m2.sem_repart = bool(ck.get("sem_repart", False))
    m2.sem_dims = int(ck.get("sem_dims", 8))
    m2.sem_w = float(ck.get("sem_w", 0.35))
    m2.pca_mean = ck.get("pca_mean", None)
    m2.pca_proj = ck.get("pca_proj", None)
    m2.ezsp_repart = bool(ck.get("ezsp_repart", False))
    m2.emb_w = float(ck.get("emb_w", 0.8))
    if m2.ezsp_repart and "embedder_state_dict" in ck:
        emb = EZSPEmbedder(in_ch=9, emb_dim=8, hid=32, n_layers=2, n_cls=8)
        emb.load_state_dict(ck["embedder_state_dict"], strict=True)
        emb.eval()
        m2.embedder = emb  # runs on CPU to avoid MPS sorted-edge index_add_ atomic contention
        m2.mu_v = ck["mu_v"].cpu()
        m2.sd_v = ck["sd_v"].cpu()
    else:
        m2.embedder = None
    return m1, ck["mu1"], ck["sd1"], m2, ck["mu2"], ck["sd2"], device


def infer_tile_modelA(
    g: dict,
    m1: nn.Module,
    mu1: torch.Tensor,
    sd1: torch.Tensor,
    m2: nn.Module,
    mu2: torch.Tensor,
    sd2: torch.Tensor,
    dev: torch.device,
    pca_map: np.ndarray | None = None,
    map_x0: float = 0.0,
    map_y0: float = 0.0,
    map_res_m: float = 1.6,
    return_probs: bool = False,
):
    """Run Pass-1 -> Connected-Ground -> Delaunay TIN HAG -> (HAG/EZ-SP re-partition) -> Pass-2 -> Graph-Cut.

    For v4 (`m2.in_ch > 9`): if `pca_map` is provided, lifts Z-buffer visible DINOv3 PCA features onto
    voxels (for EZ-SP semantic repartition) and superpoints; if `pca_map is None`, seamlessly falls back
    to Pure-3D (`vis=0, dino=0`).
    """
    xg1, eag = slice_p1(g)
    with torch.inference_mode():
        p1_probs = m1(((xg1 - mu1) / sd1).to(dev), g["edge_index"].to(dev), eag.to(dev)).softmax(-1).cpu().numpy()
    p1 = p1_probs.argmax(1)
    area_m2 = np.expm1(g["x"][:, 28].numpy())
    gnd_clean = filter_connected_ground(p1 == 0, g["edge_index"].numpy(), area_m2)

    if getattr(m2, "hag_repart", False) and "vox_pos" in g:
        in_ch = getattr(m2, "in_ch", 9)
        precomp = None
        vox_sem = None
        if getattr(m2, "ezsp_repart", False) and getattr(m2, "embedder", None) is not None:
            verts = tin_dtm_vertices(g["sp_pos"].numpy(), p1_probs[:, 0], gnd_clean)
            vhag = voxel_hag(g["vox_pos"], verts)
            x9_v = np.column_stack([g["vox_gf8"], np.log1p(vhag)]).astype(np.float32)
            eu, ev, ew = g["vox_edges"]
            with torch.inference_mode():
                emb_np = m2.embedder(
                    (torch.from_numpy(x9_v) - m2.mu_v) / m2.sd_v,
                    torch.from_numpy(eu).long(),
                    torch.from_numpy(ev).long(),
                )[0].numpy()
            if getattr(m2, "ezsp_use_wcc", True):
                sp, S = ezsp_partition_wcc(g["vox_pos"], g["vox_gf8"], vhag, emb_np, eu, ev)
            else:
                sp, S = ezsp_partition_cut_pursuit(g["vox_pos"], g["vox_gf8"], vhag, emb_np, (eu, ev, ew), emb_w=m2.emb_w)
            r = features_9p4(g["vox_pos"], g["vox_gf8"], vhag, sp, S, (eu, ev, ew), PROFILE_1TO500["vox_s"])
            r["vox_hag"] = vhag
        else:
            if in_ch > 9 and pca_map is not None:
                vox_world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
                vox_feat, vox_vis = lift_2d_features_to_voxels(vox_world, pca_map, map_x0, map_y0, map_res_m)
                precomp = (vox_feat, vox_vis)
                if getattr(m2, "sem_repart", False):
                    vox_sem = vox_feat[:, : getattr(m2, "sem_dims", 8)]
            r = refine_graph(g, p1_probs, gnd_clean, cfg=PROFILE_1TO500, vox_sem=vox_sem, sem_w=getattr(m2, "sem_w", 0.35))
        if in_ch > 9:
            if precomp is not None:
                vox_world = g["vox_pos"].astype(np.float64) + np.array([g["rx0"], g["ry0"], g["z0"]], dtype=np.float64)
                sp_feat, sp_vis = lift_2d_features_to_superpoints(
                    vox_world, r["sp"], r["n_sp"], pca_map, map_x0, map_y0, map_res_m, precomputed=precomp
                )
                x_s2 = torch.from_numpy(np.column_stack([r["x9"], sp_vis[:, None], sp_feat]).astype(np.float32))
            else:
                pad = np.zeros((r["n_sp"], in_ch - 9), dtype=np.float32)
                x_s2 = torch.from_numpy(np.column_stack([r["x9"], pad]).astype(np.float32))
        else:
            x_s2 = torch.from_numpy(r["x9"])

        xn = ((x_s2 - mu2) / sd2).to(dev)
        if in_ch > 9 and precomp is None:
            xn[:, 9:] = 0.0
        ei_s2 = torch.from_numpy(r["edge_index"])
        ea_key = "ea5" if getattr(m2, "edge_ch", 4) == 5 else "ea4"
        ea_s2 = torch.from_numpy(r[ea_key])
        with torch.inference_mode():
            p2_probs = m2(xn, ei_s2.to(dev), ea_s2.to(dev)).softmax(-1).cpu().numpy()
        p2_gc = adaptive_graphcut_probs(p2_probs, r["edge_index"], r["ea4"], r["hag_sp"])
        pred = p2_gc.argmax(1).astype(np.int64)
        sp_probs3 = np.column_stack([p2_gc[:, 0], p2_gc[:, 1], p2_gc[:, 7]]).astype(np.float32)
        g["sp_probs3"] = sp_probs3
        g["vox_sp"] = r["sp"]
        if "vox_inv" in g:
            g["raw_sp"] = r["sp"][g["vox_inv"]]
        if return_probs:
            return pred, r["hag_sp"], sp_probs3
        return pred, r["hag_sp"]

    hag_m = delaunay_tin_hag(g["sp_pos"].numpy(), p1_probs[:, 0], gnd_clean, grid_m=2.0)
    x_s2 = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_m))[:, None]], dim=1)
    with torch.inference_mode():
        p2_probs = m2(((x_s2 - mu2) / sd2).to(dev), g["edge_index"].to(dev), eag.to(dev)).softmax(-1).cpu().numpy()
    p2_gc = adaptive_graphcut_probs(p2_probs, g["edge_index"].numpy(), eag.numpy(), hag_m)
    pred = p2_gc.argmax(1).astype(np.int64)
    sp_probs3 = np.column_stack([p2_gc[:, 0], p2_gc[:, 1], p2_gc[:, 7]]).astype(np.float32)
    g["sp_probs3"] = sp_probs3
    if return_probs:
        return pred, hag_m, sp_probs3
    return pred, hag_m


def dales8_to_asprs(pred: np.ndarray) -> np.ndarray:
    """Map official DALES-8 (0=Ground, 1=Veg, 7=Building) to standard ASPRS LAS classes (2, 5, 6)."""
    cls = np.full(len(pred), 5, dtype=np.uint8)
    cls[pred == 0] = 2
    cls[pred == 7] = 6
    return cls


def write_las12(path: Path, xyz: np.ndarray, rgb_u8: np.ndarray | None, cls: np.ndarray):
    """Write standard ASPRS LAS 1.2 (Point Format 2) with millimeter scale and local integer offset."""
    path.parent.mkdir(parents=True, exist_ok=True)
    hdr = laspy.LasHeader(point_format=2, version="1.2")
    hdr.scales = np.array([0.001, 0.001, 0.001], dtype=np.float64)
    hdr.offsets = np.floor(xyz.min(axis=0))
    las = laspy.LasData(hdr)
    las.x = xyz[:, 0]
    las.y = xyz[:, 1]
    las.z = xyz[:, 2]
    if rgb_u8 is None:
        rgb_u8 = np.full((len(xyz), 3), 140, dtype=np.uint8)
    las.red = rgb_u8[:, 0].astype(np.uint16) * 257
    las.green = rgb_u8[:, 1].astype(np.uint16) * 257
    las.blue = rgb_u8[:, 2].astype(np.uint16) * 257
    las.classification = cls
    las.write(str(path))
    mb = path.stat().st_size / (1024 * 1024)
    print(f"  -> Wrote {path} ({len(xyz):,} pts, {mb:.1f} MB)", flush=True)


def train_modelA(
    tr_m: list[dict],
    va_m: list[dict],
    tr_c: list[dict],
    va_c: list[dict],
    save_path: Path = CKPT_PATH,
    ep1: int = 30,
    ep2: int = 25,
) -> Path:
    """Jointly train Stage-1 & Stage-2 Minimal 9+4 Pure-3D SPT with Zero-Param Delaunay TIN HAG."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    train_all = tr_m + tr_c
    train_bal = tr_m + tr_m + tr_c  # 2x mountain + 1x city for balanced terrain supervision

    # Auto inverse-sqrt class frequency weights (zero hand-tuned cls_w)
    cnt_cls = np.zeros(8, dtype=np.float64)
    for g in train_bal:
        y = g["y"].numpy()
        s = g["sz"].numpy()
        for c in (0, 1, 7):
            cnt_cls[c] += float(s[y == c].sum())
    w_auto = np.ones(8, dtype=np.float32)
    ref = cnt_cls[0]
    for c in (0, 1, 7):
        w_auto[c] = float(np.sqrt(ref / max(cnt_cls[c], 1.0)))
    m_act = float(np.mean([w_auto[0], w_auto[1], w_auto[7]]))
    for c in (0, 1, 7):
        w_auto[c] /= m_act
    print(f"[Train] Auto class weights: gnd={w_auto[0]:.2f}, veg={w_auto[1]:.2f}, bldg={w_auto[7]:.2f}", flush=True)

    all_x1 = torch.cat([slice_p1(g)[0] for g in train_bal], dim=0)
    mu1 = all_x1.mean(0, keepdim=True)
    sd1 = all_x1.std(0, keepdim=True).clamp(min=1e-4)

    m1 = SuperpointTransformerDALES8(in_ch=9, edge_ch=4, hid=96, n_layers=4, n_cls=8).to(dev)
    cls_w = torch.tensor(w_auto, device=dev)

    def eval_scene(model, graphs, mu_v, sd_v, is_s2: bool = False):
        model.eval()
        cm = np.zeros((8, 8), np.int64)
        with torch.inference_mode():
            for g in graphs:
                xg, eag = (g["x_s2"], g["ea_4d"]) if is_s2 else slice_p1(g)
                pred = model(((xg - mu_v) / sd_v).to(dev), g["edge_index"].to(dev), eag.to(dev)).argmax(1).cpu().numpy()
                yt = g["y"].numpy()
                s = g["sz"].numpy().astype(np.int64)
                m = yt >= 0
                for ct in (0, 1, 7):
                    for cp in (0, 1, 7):
                        cm[ct, cp] += int(s[m & (yt == ct) & (pred == cp)].sum())
        iou = lambda c: cm[c, c] / max(cm[c].sum() + cm[:, c].sum() - cm[c, c], 1)
        tp = cm[7, 7]
        fp = cm[:, 7].sum() - tp
        fn = cm[7].sum() - tp
        return iou(0), iou(1), tp / max(tp + fp + fn, 1), tp / max(tp + fp, 1), tp / max(tp + fn, 1)

    opt1 = torch.optim.AdamW(m1.parameters(), lr=3e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=ep1, eta_min=1e-4)
    rng = np.random.default_rng(42)
    best1, best1_sd = -1.0, None
    t1 = time.time()
    print(f"[Train] Stage-1 Minimal 9+4 Pure-Geom for {ep1} epochs on {dev}...", flush=True)
    for ep in range(1, ep1 + 1):
        m1.train()
        ls = 0.0
        for idx_g in rng.permutation(len(train_bal)):
            g = train_bal[idx_g]
            xg, eag = slice_p1(g)
            x = ((xg - mu1) / sd1).to(dev)
            ei, ea, y, sz = g["edge_index"].to(dev), eag.to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt1.zero_grad()
            lg = m1(x + torch.randn_like(x) * 0.05, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m1.parameters(), 2.0)
            opt1.step()
            ls += float(loss.detach())
        sched1.step()
        if ep % 5 == 0 or ep == 1:
            rm = eval_scene(m1, va_m, mu1, sd1, is_s2=False)
            rc = eval_scene(m1, va_c, mu1, sd1, is_s2=False)
            sc1 = 0.25 * (rm[0] + rm[2] + rc[0] + rc[2])
            if sc1 > best1:
                best1, best1_sd = sc1, {k: v.detach().cpu().clone() for k, v in m1.state_dict().items()}
            print(
                f"  [S1] Ep {ep:2d}/{ep1} ({time.time()-t1:3.0f}s) loss={ls/len(train_bal):.3f} | "
                f"0825(g={rm[0]:.2f} b={rm[2]:.3f}) | City(g={rc[0]:.2f} b={rc[2]:.3f})",
                flush=True,
            )
    m1.load_state_dict(best1_sd)
    m1.eval()

    # Build Zero-Param Delaunay TIN HAG for all tiles
    t_h = time.time()
    for g in train_all + va_m + va_c:
        xg, eag = slice_p1(g)
        with torch.inference_mode():
            probs = m1(((xg - mu1) / sd1).to(dev), g["edge_index"].to(dev), eag.to(dev)).softmax(-1).cpu().numpy()
        p1 = probs.argmax(1)
        area_m2 = np.expm1(g["x"][:, 28].numpy())
        gnd_clean = filter_connected_ground(p1 == 0, g["edge_index"].numpy(), area_m2)
        hag_m = delaunay_tin_hag(g["sp_pos"].numpy(), probs[:, 0], gnd_clean, grid_m=2.0)
        g["hag_m"] = hag_m
        g["x_s2"] = torch.cat([g["x"][:, NODE_S2_BASE_COLS], torch.from_numpy(np.log1p(hag_m))[:, None]], dim=1)
        g["ea_4d"] = eag
    print(f"[Train] Built Delaunay TIN HAG for {len(train_all)+len(va_m)+len(va_c)} tiles in {time.time()-t_h:.2f}s!", flush=True)

    all_x2 = torch.cat([g["x_s2"] for g in train_bal], dim=0)
    mu2 = all_x2.mean(0, keepdim=True)
    sd2 = all_x2.std(0, keepdim=True).clamp(min=1e-4)

    m2 = SuperpointTransformerDALES8(in_ch=9, edge_ch=4, hid=96, n_layers=4, n_cls=8).to(dev)
    opt2 = torch.optim.AdamW(m2.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=ep2, eta_min=1e-4)
    best2, best2_sd = -1.0, None
    t2 = time.time()
    print(f"[Train] Stage-2 Minimal 9+4 + TIN HAG (30% HAG-drop) for {ep2} epochs...", flush=True)
    for ep in range(1, ep2 + 1):
        m2.train()
        ls = 0.0
        for idx_g in rng.permutation(len(train_bal)):
            g = train_bal[idx_g]
            x = ((g["x_s2"] - mu2) / sd2).to(dev)
            ei, ea, y, sz = g["edge_index"].to(dev), g["ea_4d"].to(dev), g["y"].to(dev), g["sz"].to(dev)
            opt2.zero_grad()
            x_in = x + torch.randn_like(x) * 0.05
            x_in[torch.rand(x_in.shape[0], device=dev) < 0.30, 8] = 0.0
            lg = m2(x_in, ei, ea)
            v = y >= 0
            lp = F.cross_entropy(lg, y, weight=cls_w, ignore_index=-1, reduction="none")
            w = torch.log1p(sz[v])
            loss = (lp[v] * w).sum() / w.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m2.parameters(), 2.0)
            opt2.step()
            ls += float(loss.detach())
        sched2.step()
        if ep % 5 == 0 or ep == 1:
            rm = eval_scene(m2, va_m, mu2, sd2, is_s2=True)
            rc = eval_scene(m2, va_c, mu2, sd2, is_s2=True)
            sc2 = 0.15 * (rm[0] + rc[0]) + 0.35 * (rm[2] + rc[2])
            if sc2 > best2:
                best2, best2_sd = sc2, {k: v.detach().cpu().clone() for k, v in m2.state_dict().items()}
            print(
                f"  [S2] Ep {ep:2d}/{ep2} ({time.time()-t2:3.0f}s) loss={ls/len(train_bal):.3f} | "
                f"0825(g={rm[0]:.2f} v={rm[1]:.2f} b={rm[2]:.3f} P={rm[3]:.3f} R={rm[4]:.3f}) | "
                f"City(g={rc[0]:.2f} v={rc[1]:.2f} b={rc[2]:.3f} P={rc[3]:.3f} R={rc[4]:.3f})",
                flush=True,
            )

    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "name": "ModelA_1to500_Minimal_9plus4_DelaunayTIN_ZeroRGB_ZeroCSF",
        "scenes": ["0825-1", "city"],
        "vox_s": 0.25,
        "in_ch": 9,
        "edge_ch": 4,
        "w_auto": w_auto,
        "stage1_state_dict": best1_sd,
        "mu1": mu1,
        "sd1": sd1,
        "stage2_state_dict": best2_sd,
        "mu2": mu2,
        "sd2": sd2,
    }, save_path)
    print(f"[Train] Saved unified checkpoint -> {save_path}", flush=True)
    return save_path
