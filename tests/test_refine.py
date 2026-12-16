"""Pass-1.5 refinement tests: voxel HAG, HAG-aware re-partition purity, 9+4 feature schema."""
from __future__ import annotations

import numpy as np
import pytest

from pipeline.config import PROFILE_1TO500
from pipeline.refine import (
    build_valid_gt_mask,
    features_9p4,
    label_refined_superpoints,
    repartition_with_hag,
    tin_dtm_vertices,
    voxel_hag,
)
from pipeline.tin_hag import build_tile_graph


def _voxel_labels(g, lab):
    inv = g["vox_inv"]
    n = len(g["vox_pos"])
    cnt = np.zeros((n, 8)); np.add.at(cnt, (inv, lab), 1)
    return cnt.argmax(1)


def _purity(sp, vlab, S):
    """Fraction of voxels whose superpoint majority label equals their own label (1.0 = no straddling)."""
    cnt = np.zeros((S, 8)); np.add.at(cnt, (sp, vlab), 1)
    return cnt.max(1).sum() / len(sp)


@pytest.fixture(scope="module")
def graphs(scene, sloped_scene, hard_scene):
    out = []
    for xyz, lab in (scene, sloped_scene, hard_scene):
        g = build_tile_graph(xyz, cfg=PROFILE_1TO500, keep_voxel_map=True)
        out.append((g, _voxel_labels(g, lab)))
    return out


def _oracle_hag(g, vlab):
    """Use GT-ground voxels as an ideal Pass-1 to isolate the effect of re-partitioning."""
    pos = g["vox_pos"]
    verts = tin_dtm_vertices(pos, np.ones(len(pos)), vlab == 0)
    return voxel_hag(pos, verts)


def test_voxel_hag_roof_height(graphs):
    for g, vlab in graphs:
        hag = _oracle_hag(g, vlab)
        assert np.median(hag[vlab == 0]) < 0.15
        roof = (vlab == 7) & (g["vox_gf8"][:, 6] > 0.9)
        assert abs(np.median(hag[roof]) - 8.0) < 0.5


def test_repartition_improves_purity(graphs):
    res = []
    for g, vlab in graphs:
        S0 = int(g["vox_sp"].max()) + 1
        p0 = _purity(g["vox_sp"], vlab, S0)
        sp, S = repartition_with_hag(g["vox_pos"], g["vox_gf8"], _oracle_hag(g, vlab), g["vox_edges"])
        p1 = _purity(sp, vlab, S)
        res.append((p0, p1))
        assert p1 > 0.99, res
        assert p1 >= p0 - 2e-3, res  # HAG re-partition must never meaningfully degrade purity
    # NOTE: on the hard scene residual impurity is wall-foot (HAG~0) and tree-in-roof voxels;
    # HAG alone cannot split those -> handled by voxel-level refinement (next step).


def test_features_9p4_schema(graphs):
    g, vlab = graphs[0]
    hag = _oracle_hag(g, vlab)
    sp, S = repartition_with_hag(g["vox_pos"], g["vox_gf8"], hag, g["vox_edges"])
    f = features_9p4(g["vox_pos"], g["vox_gf8"], hag, sp, S, g["vox_edges"])
    assert f["x9"].shape == (S, 9) and f["ea4"].shape[1] == 4 and f["ea5"].shape[1] == 5
    assert np.allclose(f["ea5"][:, :4], f["ea4"]) and (f["ea5"][:, 4] >= 0).all()
    assert f["edge_index"].max() < S and np.isfinite(f["x9"]).all()
    # Verify Gate 2: roof<->tree edges have higher |d_scat| than roof<->roof edges!
    g_h, vlab_h = graphs[2]
    hag_h = _oracle_hag(g_h, vlab_h)
    sp_h, S_h = repartition_with_hag(g_h["vox_pos"], g_h["vox_gf8"], hag_h, g_h["vox_edges"])
    fh = features_9p4(g_h["vox_pos"], g_h["vox_gf8"], hag_h, sp_h, S_h, g_h["vox_edges"])
    cnt_h = np.zeros((S_h, 8)); np.add.at(cnt_h, (sp_h, vlab_h), 1); maj_h = cnt_h.argmax(1)
    u, v = fh["edge_index"][0], fh["edge_index"][1]
    e_rr = (maj_h[u] == 7) & (maj_h[v] == 7)
    e_rt = ((maj_h[u] == 7) & (maj_h[v] == 1)) | ((maj_h[u] == 1) & (maj_h[v] == 7))
    assert e_rr.any() and e_rt.any()
    assert float(np.median(fh["ea5"][e_rt, 4])) > float(np.median(fh["ea5"][e_rr, 4]))
    # roof superpoints carry ~8m HAG, ground ~0
    cnt = np.zeros((S, 8)); np.add.at(cnt, (sp, vlab), 1); maj = cnt.argmax(1)
    assert np.median(f["hag_sp"][maj == 0]) < 0.3
    assert np.median(f["hag_sp"][maj == 7]) > 3.0


def test_label_refined_superpoints_low_shed_and_wallfoot():
    """Refined superpoint labeler must supervise low 1.0m sheds and 0.4m wall-feet as 7_building."""
    sp = np.array([0, 1, 2, 3], dtype=np.int32)
    gf8 = np.zeros((4, 8), np.float32)
    gf8[0, 6] = 0.95                                # flat ground
    gf8[1, 2] = 0.70                                # tree
    gf8[2, 1], gf8[2, 6] = 0.75, 0.90               # 1.0m low shed roof
    gf8[3, 1], gf8[3, 3], gf8[3, 2] = 0.65, 0.85, 0.08  # 0.4m wall-foot
    hag = np.array([0.05, 4.0, 1.0, 0.4], np.float32)
    gt_b = np.array([0, 0, 1, 1], np.uint8)
    gt_e = np.array([0, 0, 0, 1], np.uint8)
    y = label_refined_superpoints(sp, 4, gf8, hag, gt_b, gt_e)
    assert y.tolist() == [0, 1, 7, 7]


def test_gt_hygiene_masks_unlabeled_and_overhanging_trees():
    """Unlabeled outside-hull regions and overhanging high-scattering tree crowns inside GT must be ignored (-1)."""
    gt = np.zeros((100, 100), np.uint8)
    gt[20:40, 20:40] = 1
    gt[60:80, 60:80] = 1
    vm = build_valid_gt_mask(gt)
    assert vm[30, 30] and vm[70, 70] and not vm[5, 5] and not vm[95, 95]

    sp = np.array([0, 1, 2], dtype=np.int32)
    gf8 = np.zeros((3, 8), np.float32)
    gf8[0, 1], gf8[0, 6] = 0.7, 0.9           # valid roof inside GT
    gf8[1, 1], gf8[1, 2], gf8[1, 6] = 0.1, 0.55, 0.5  # overhanging tree crown inside 2D roof GT -> must be -1!
    gf8[2, 1], gf8[2, 6] = 0.7, 0.9           # unlabeled building outside valid_gt_mask -> must be -1!
    hag = np.array([5.0, 7.0, 10.0], np.float32)
    gt_b = np.array([1, 1, 0], np.uint8)
    gt_e = np.array([0, 0, 0], np.uint8)
    valid = np.array([True, True, False])
    y = label_refined_superpoints(sp, 3, gf8, hag, gt_b, gt_e, vox_valid_gt=valid)
    assert y.tolist() == [7, -1, -1]
