#!/usr/bin/env python3
"""Entry 1: Train Unified Minimal 9+4 Pure-3D SPT + Zero-Param Delaunay TIN HAG (0825-1 + City)."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from pipeline.config import CACHE_DIR, CKPT_PATH
from pipeline.spt_model import train_modelA


def main():
    ap = argparse.ArgumentParser(description="Train Minimal 9+4 Pure-3D SPT + Delaunay TIN HAG")
    ap.add_argument("--cache-dir", type=Path, default=CACHE_DIR, help="Directory containing cached 0.25m graphs")
    ap.add_argument("--out-ckpt", type=Path, default=CKPT_PATH, help="Output checkpoint path")
    ap.add_argument("--ep1", type=int, default=30, help="Stage-1 epochs")
    ap.add_argument("--ep2", type=int, default=25, help="Stage-2 epochs")
    args = ap.parse_args()

    pk_m = torch.load(args.cache_dir / "graphs_0825_1to500_0p25m.pt", weights_only=False)
    pk_c = torch.load(args.cache_dir / "graphs_city_1to500_0p25m.pt", weights_only=False)
    train_modelA(
        tr_m=pk_m["train"],
        va_m=pk_m["val"],
        tr_c=pk_c["train"],
        va_c=pk_c["val"],
        save_path=args.out_ckpt,
        ep1=args.ep1,
        ep2=args.ep2,
    )


if __name__ == "__main__":
    main()
