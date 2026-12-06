"""Connected sets of the store-manager graph and numerical rank of the weighted AKM design."""

from __future__ import annotations

import logging

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph


logger = logging.getLogger(__name__)


def connected_sets(
    store: np.ndarray,
    manager: np.ndarray,
    n_stores: int,
    n_managers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Label the connected sets of the bipartite graph of stores and managers.

    Two stores are in the same set if a chain of managers who worked at both links them.

    Args:
        store:
            Store index of every observation.
        manager:
            Manager index of every observation.
        n_stores:
            Number of stores.
        n_managers:
            Number of managers.

    Returns:
        Tuple (store_label, manager_label).
        Managers who never appear get label -1.
    """
    pairs = np.unique(np.asarray(store, dtype=np.int64) * n_managers + np.asarray(manager, dtype=np.int64))
    rows = pairs // n_managers
    cols = pairs % n_managers + n_stores
    n = n_stores + n_managers
    adj = sparse.coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(n, n))
    _, lab = csgraph.connected_components(adj, directed=False)
    store_lab = lab[:n_stores]
    sizes = np.bincount(store_lab, minlength=lab.max() + 1)
    order = np.argsort(-sizes, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    store_out = rank[store_lab]
    mgr_out = rank[lab[n_stores:]]
    seen = np.zeros(n_managers, dtype=bool)
    seen[np.asarray(manager)] = True
    mgr_out = np.where(seen, mgr_out, -1)
    return store_out.astype(np.int32), mgr_out.astype(np.int32)
