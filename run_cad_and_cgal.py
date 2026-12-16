#!/usr/bin/env python3
"""Entry 3: Classified LAS -> Height-Tiered MDL-Auto CAD (GPKG/DXF/GeoJSON) + Optional CGAL 6.2.1 KSR Verification."""
from __future__ import annotations

import argparse
from pathlib import Path

from pipeline.cad_vectorize import vectorize_las_to_cad
from pipeline.cgal_ksr import verify_cad_with_cgal_ksr
from pipeline.config import KSR_BIN, OUT_ROOT


def main():
    ap = argparse.ArgumentParser(description="Vectorize classified LAS to CAD + optional CGAL KSR 3D verification")
    ap.add_argument("--las", type=Path, required=True, help="Input classified LAS 1.2 (2=Ground, 6=Building)")
    ap.add_argument("--out-dir", type=Path, default=OUT_ROOT, help="Output directory")
    ap.add_argument("--prefix", type=str, default="scene_cad", help="Output filename prefix")
    ap.add_argument("--grid-res", type=float, default=0.1, help="Raster grid resolution in meters (default 0.1m)")
    ap.add_argument("--min-area", type=float, default=5.0, help="Minimum building area in m^2")
    ap.add_argument("--dz-split", type=float, default=1.6, help="3D roof height-tier split threshold in meters")
    ap.add_argument("--crs", type=str, default="EPSG:4548", help="Output CRS")
    ap.add_argument("--cgal-verify", action="store_true", help="Run native C++ CGAL 6.2.1 KSR 3D solid verification")
    args = ap.parse_args()

    cad_gpkg, _ = vectorize_las_to_cad(
        las_path=args.las,
        out_dir=args.out_dir,
        prefix=args.prefix,
        grid_res=args.grid_res,
        min_area_m2=args.min_area,
        dz_split=args.dz_split,
        crs=args.crs,
    )

    if args.cgal_verify:
        verify_cad_with_cgal_ksr(
            cad_gpkg=cad_gpkg,
            las_path=args.las,
            out_dir=args.out_dir,
            prefix=args.prefix,
            ksr_bin=KSR_BIN,
        )


if __name__ == "__main__":
    main()
