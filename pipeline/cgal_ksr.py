"""Stage-4 (Optional): Native C++ CGAL 6.2.1 Kinetic Surface Reconstruction (KSR) 3D Solid Verification."""
from __future__ import annotations

import subprocess
import time
from pathlib import Path

import geopandas as gpd
import laspy
import numpy as np
from scipy.spatial import cKDTree
from shapely import contains_xy

from .cad_vectorize import export_dxf
from .config import KSR_BIN


def verify_cad_with_cgal_ksr(
    cad_gpkg: Path,
    las_path: Path,
    out_dir: Path,
    prefix: str,
    ksr_bin: Path = KSR_BIN,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Run native C++ CGAL 6.2.1 KSR on each candidate CAD polygon's Class-6 3D point cloud.

    Drops flat/non-3D false positives (e.g. pond embankments with zero vertical wall area) and
    exports CGAL-verified GPKG, GeoJSON, DXF + rejected FP GPKG for QC.
    """
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    pts_dir = out_dir / "cgal_tmp_pts"
    obj_dir = out_dir / "cgal_ksr_obj"
    pts_dir.mkdir(exist_ok=True)
    obj_dir.mkdir(exist_ok=True)

    gdf = gpd.read_file(cad_gpkg)
    las = laspy.read(str(las_path))
    cls = np.asarray(las.classification, dtype=np.uint8)
    mb = cls == 6
    bx = np.asarray(las.x, dtype=np.float64)[mb]
    by = np.asarray(las.y, dtype=np.float64)[mb]
    bz = np.asarray(las.z, dtype=np.float64)[mb]
    tree_b = cKDTree(np.stack([bx, by], axis=1))

    manifest = out_dir / "cgal_manifest.txt"
    mlines = []
    for _, row in gdf.iterrows():
        bid = int(row.bldg_id)
        p = row.geometry
        pb = p.buffer(0.6)
        cx, cy = p.centroid.x, p.centroid.y
        x0b, y0b, x1b, y1b = pb.bounds
        rad = 0.5 * np.hypot(x1b - x0b, y1b - y0b) + 0.5
        idxs = tree_b.query_ball_point([cx, cy], rad)
        if not idxs:
            continue
        qx, qy, qz = bx[idxs], by[idxs], bz[idxs]
        m_in = contains_xy(pb, qx, qy)
        qx, qy, qz = qx[m_in], qy[m_in], qz[m_in]
        if len(qx) < 15:
            continue
        if len(qx) > 3500:
            sel = np.linspace(0, len(qx) - 1, 3500, dtype=int)
            qx, qy, qz = qx[sel], qy[sel], qz[sel]
        z0 = float(qz.min())
        fp = pts_dir / f"bldg_{bid}.xyz"
        np.savetxt(fp, np.stack([qx - cx, qy - cy, qz - z0], axis=1), fmt="%.3f")
        mlines.append(f"{bid} {fp}\n")
    manifest.write_text("".join(mlines))

    t1 = time.time()
    print(f"[CGAL-KSR] Running native C++ CGAL 6.2.1 KSR on {len(mlines)} buildings...", flush=True)
    res = subprocess.run([str(ksr_bin), str(manifest), str(obj_dir)], capture_output=True, text=True, check=True)
    print(f"[CGAL-KSR] Finished in {time.time()-t1:.1f}s!", flush=True)

    ksr_map = {}
    for line in res.stdout.strip().splitlines()[1:]:
        p = line.split(",")
        ksr_map[int(p[0])] = dict(
            n_planes=int(p[2]),
            n_roof_p=int(p[3]),
            n_wall_p=int(p[4]),
            roof_inl=float(p[5]),
            wall_inl=float(p[6]),
            ksr_faces=int(p[7]),
            ksr_roof_a=float(p[8]),
            ksr_wall_a=float(p[9]),
            ksr_vol=float(p[10]),
            ksr_h=float(p[11]),
        )

    cols = {k: [] for k in ["n_roof_p", "n_wall_p", "wall_inl", "ksr_faces", "ksr_wall_a", "ksr_vol", "ksr_h"]}
    keep_flags = []
    for _, row in gdf.iterrows():
        km = ksr_map.get(int(row.bldg_id))
        if km is None:
            for k in cols:
                cols[k].append(0.0)
            keep_flags.append(False)
            continue
        for k in cols:
            cols[k].append(km[k])
        is_valid_3d = (
            (km["ksr_faces"] >= 4 and km["ksr_wall_a"] >= 4.0 and km["ksr_h"] >= 1.5)
            or (float(row.area_m2) >= 120.0 and km["n_wall_p"] >= 2 and km["wall_inl"] >= 0.08)
        )
        keep_flags.append(bool(is_valid_3d))

    for k, v in cols.items():
        gdf[k] = v
    gdf["cgal_valid"] = keep_flags

    gdf_keep = gdf[gdf["cgal_valid"]].copy()
    gdf_rej = gdf[~gdf["cgal_valid"]].copy()
    gdf_keep.to_file(out_dir / f"{prefix}_cgal_verified.gpkg", driver="GPKG")
    gdf_keep.to_file(out_dir / f"{prefix}_cgal_verified.geojson", driver="GeoJSON")
    export_dxf(out_dir / f"{prefix}_cgal_verified.dxf", gdf_keep)
    if len(gdf_rej) > 0:
        gdf_rej.to_file(out_dir / f"{prefix}_cgal_rejected.gpkg", driver="GPKG")

    print(
        f"[CGAL-KSR] Total {time.time()-t0:.1f}s | Kept={len(gdf_keep)}/{len(gdf)} | Rejected={len(gdf_rej)}",
        flush=True,
    )
    return gdf_keep, gdf_rej
