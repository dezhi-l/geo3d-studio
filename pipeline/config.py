"""Central configuration for the standalone Delaunay TIN + Minimal 9+4 SPT + CGAL/CAD project."""
from __future__ import annotations

from pathlib import Path

# Project-local paths (100% self-contained)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = PROJECT_ROOT / "weights"
TOOLS_DIR = PROJECT_ROOT / "tools"
OUT_ROOT = PROJECT_ROOT / "outputs"

CKPT_PATH = WEIGHTS_DIR / "spt_modelA_v5_ezsp_joint.pt"
CKPT_V3_PATH = WEIGHTS_DIR / "spt_modelA_v3_joint_9plus5.pt"
CKPT_V2_PATH = WEIGHTS_DIR / "spt_modelA_v2_joint_city_0825.pt"
CKPT_V1_PATH = WEIGHTS_DIR / "spt_modelA_final_9plus4_tin_city_0825.pt"
KSR_BIN = TOOLS_DIR / "cgal_ksr_verify"

# External workspace graph cache (only needed if re-training from cached 0.25m graphs)
WORKSPACE_ROOT = PROJECT_ROOT.parent
CACHE_DIR = WORKSPACE_ROOT / "spt_0825_cache"

# Scene grid definitions (Direct py = (y - Y0) / G)
M_GRID = dict(X0=610800.0, Y0=2568650.0, G=0.1, H=7680, W=10240)
CITY_GRID = dict(X0=547900.0, Y0=4937120.0, G=0.1, H=13900, W=16000)

# 1:500 Golden Profile (0.25m voxel, strict physical-meter radii, ZERO RGB, ZERO CSF)
PROFILE_1TO500 = dict(
    name="ModelA_1to500_Minimal_9plus4_DelaunayTIN",
    vox_s=0.25,
    pgeof_k=20,
    pgeof_rmax=1.5,
    cp_reg=0.28,
    cp_sw=0.05,
    cp_min_comp=14,
    cp_dmax=1.2,
    in_ch=9,
    edge_ch=4,
    hid=96,
    n_layers=4,
    n_cls=8,  # Official DALES-8 (0=Ground, 1=Vegetation, 7=Building)
)

# Column indices into the 33-d cached node features & 8-d edge features:
# Pass-1 (9-d pure geom): lin, plan, scat, vert, |nz|, curv (6) + log1p(area), log1p(z_span) (2) + z_rel_14m_p10 (1)
NODE_P1_COLS = [9, 10, 11, 12, 15, 16, 28, 29, 25]
# Stage-2 (8-d pure geom, NO z_rel!) + col 8 = log1p(HAG_TIN) -> exact 9 dims!
NODE_S2_BASE_COLS = [9, 10, 11, 12, 15, 16, 28, 29]
# Edge (4-d SO(2)-invariant pure geom): dz_norm, log1p(dist3), |n_u.n_v|, |plan_v-plan_u|
EDGE_4D_COLS = [2, 3, 4, 6]

# 8 dimensionless pgeof columns: 0:lin, 1:plan, 2:scat, 3:vert, 4:nx, 5:ny, 6:|nz|, 10:curv
PGEOF_INV_COLS = [0, 1, 2, 3, 4, 5, 6, 10]
