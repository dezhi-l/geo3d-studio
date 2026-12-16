"""Synthetic scene fixtures shared by all tests (flat/sloped ground + box building + tree blob)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def make_scene(seed: int = 0, slope: float = 0.0, offset=(611000.0, 2568800.0, 120.0)):
    """60x60m tile: ground (optionally sloped), 20x12x8m flat-roof building with walls, one tree.

    Returns xyz (float64, world coords) and labels (0=ground, 1=veg, 7=building).
    """
    rng = np.random.default_rng(seed)
    pts, lab = [], []

    def gz(x, y):
        return slope * x

    # ground 0.2m spacing, hole under building footprint (occluded like real data)
    g = rng.uniform(0, 60, size=(90000, 2))
    inside = (g[:, 0] > 20) & (g[:, 0] < 40) & (g[:, 1] > 24) & (g[:, 1] < 36)
    g = g[~inside]
    pts.append(np.c_[g, gz(g[:, 0], g[:, 1]) + rng.normal(0, 0.03, len(g))]); lab.append(np.zeros(len(g), int))

    # roof
    r = rng.uniform([20, 24], [40, 36], size=(12000, 2))
    pts.append(np.c_[r, gz(30, 30) + 8.0 + rng.normal(0, 0.02, len(r))]); lab.append(np.full(len(r), 7))
    # walls
    walls = []
    for _ in range(4000):
        side = rng.integers(4)
        t = rng.uniform(0, 1); z = rng.uniform(0, 8)
        if side == 0: x, y = 20 + 20 * t, 24
        elif side == 1: x, y = 20 + 20 * t, 36
        elif side == 2: x, y = 20, 24 + 12 * t
        else: x, y = 40, 24 + 12 * t
        walls.append([x, y, gz(x, y) + z])
    walls = np.array(walls)
    pts.append(walls); lab.append(np.full(len(walls), 7))

    # tree: sphere blob r=3m centred 5m above ground
    v = rng.normal(size=(5000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= rng.uniform(0, 3, size=(5000, 1)) ** (1 / 3) * 3 ** (2 / 3)
    c = np.array([10.0, 10.0, gz(10, 10) + 5.0])
    pts.append(v + c); lab.append(np.ones(len(v), int))

    xyz = np.vstack(pts).astype(np.float64) + np.array(offset)
    return xyz, np.concatenate(lab)


@pytest.fixture(scope="session")
def scene():
    return make_scene()


@pytest.fixture(scope="session")
def sloped_scene():
    return make_scene(seed=1, slope=0.4)


def make_hard_scene(seed: int = 2):
    """Real failure modes: tree crown overhanging roof edge + 1.0m low shed with NO wall points (occluded)."""
    xyz, lab = make_scene(seed=seed)
    off = np.array([611000.0, 2568800.0, 120.0])
    rng = np.random.default_rng(seed + 100)
    # overhanging tree: crown centred on the roof edge x=40 at roof height
    v = rng.normal(size=(6000, 3)); v /= np.linalg.norm(v, axis=1, keepdims=True)
    v *= rng.uniform(0, 1, size=(6000, 1)) ** (1 / 3) * 3.5
    tree = v + np.array([41.0, 30.0, 8.5])
    # low shed 1.0m, 6x6m, walls occluded (no points), ground under it missing
    s = rng.uniform([48, 8], [54, 14], size=(1500, 2))
    shed = np.c_[s, 1.0 + rng.normal(0, 0.02, len(s))]
    keep = ~((xyz[:, 0] - off[0] > 48) & (xyz[:, 0] - off[0] < 54) & (xyz[:, 1] - off[1] > 8) & (xyz[:, 1] - off[1] < 14))
    xyz, lab = xyz[keep], lab[keep]
    xyz = np.vstack([xyz, tree + off, shed + off])
    lab = np.concatenate([lab, np.ones(len(tree), int), np.full(len(shed), 7)])
    return xyz, lab


@pytest.fixture(scope="session")
def hard_scene():
    return make_hard_scene()
