"""Unit tests for pure-PyTorch `wcc_by_max_propagation` (`torch-graph-components` style)."""
from __future__ import annotations

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components as scipy_cc

from pipeline.graph_components import connected_components_torch, wcc_by_max_propagation


def _canonical_labels(lbl: np.ndarray) -> np.ndarray:
    """Remap component IDs in order of first appearance so any two equivalent partitions are identical."""
    _, first_idx, inv = np.unique(lbl, return_index=True, return_inverse=True)
    order = np.argsort(first_idx)
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return rank[inv]


def test_wcc_matches_scipy_on_random_sparse_graph():
    rng = np.random.default_rng(42)
    N, E = 2000, 3200
    src = rng.integers(0, N, size=E)
    dst = rng.integers(0, N, size=E)

    adj = csr_matrix((np.ones(E, dtype=np.int8), (src, dst)), shape=(N, N))
    n_sp, lbl_sp = scipy_cc(adj + adj.T, directed=False)

    n_cpu, lbl_cpu = connected_components_torch(N, src, dst, device="cpu")
    assert n_cpu == n_sp
    assert np.array_equal(_canonical_labels(lbl_cpu), _canonical_labels(lbl_sp))

    if torch.backends.mps.is_available():
        n_mps, lbl_mps = connected_components_torch(N, src, dst, device="mps")
        assert n_mps == n_sp
        assert np.array_equal(_canonical_labels(lbl_mps), _canonical_labels(lbl_sp))


def test_wcc_long_chain_converges_in_log_steps():
    """A 2048-node chain must collapse into 1 component cleanly via pointer jumping (O(log D) iters)."""
    N = 2048
    src = torch.arange(0, N - 1, dtype=torch.int64)
    dst = torch.arange(1, N, dtype=torch.int64)
    n_cc, labels = wcc_by_max_propagation(N, src, dst, max_iters=32)
    assert n_cc == 1
    assert int(labels.min()) == 0 and int(labels.max()) == 0


def test_wcc_edge_cases_empty_and_isolated():
    n0, l0 = connected_components_torch(0, np.array([]), np.array([]))
    assert n0 == 0 and len(l0) == 0

    n5, l5 = connected_components_torch(5, np.array([], dtype=np.int64), np.array([], dtype=np.int64))
    assert n5 == 5 and len(np.unique(l5)) == 5
