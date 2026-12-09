"""Cluster selection on fPCA scores (Silhouette by default)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)

METRICS = ("silhouette", "davies_bouldin", "calinski_harabasz", "rank_sum")
_COLUMN = {
    "silhouette": ("Silhouette", False),          # (column, lower_is_better)
    "davies_bouldin": ("Davies_Bouldin", True),
    "calinski_harabasz": ("Calinski_Harabasz", False),
}


@dataclass
class ClusteringResult:
    """Outcome of the (n_pcs, k) search."""

    grid: pd.DataFrame          # one row per (PCs, Clusters), all metrics + ranks
    metric: str
    algorithm: str
    n_pcs: int
    n_clusters: int
    labels: np.ndarray


def _fit_labels(X, k, algorithm, random_state, n_init):
    if algorithm == "kmeans":
        return KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit_predict(X)
    if algorithm == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    raise ValueError("algorithm must be 'kmeans' or 'ward'.")


def select_clusters(
    scores,
    pc_range: Optional[Iterable[int]] = None,
    k_range: Iterable[int] = range(2, 9),
    metric: str = "silhouette",
    algorithm: str = "kmeans",
    random_state: int = 42,
    n_init: int = 50,
) -> ClusteringResult:
    """Grid-search the number of retained PCs and of clusters.

    Every (n_pcs, k) pair is scored with Silhouette, Davies-Bouldin and
    Calinski-Harabasz, and ranked on each (as in the notebook). The winner is
    chosen by ``metric``:

    - ``"silhouette"`` (default): highest silhouette;
    - ``"davies_bouldin"``: lowest index;
    - ``"calinski_harabasz"``: highest index;
    - ``"rank_sum"``: lowest sum of the three ranks (notebook's ``Overall``).

    Ties are broken by the rank sum, then by fewer PCs and fewer clusters.
    """
    if metric not in METRICS:
        raise ValueError(f"metric must be one of {METRICS}.")
    scores = np.asarray(scores, dtype=float)
    n_units, n_total_pcs = scores.shape

    if pc_range is None:
        pc_range = range(2, min(10, n_total_pcs) + 1)
    pcs = [p for p in pc_range if 1 <= p <= n_total_pcs]
    ks = [k for k in k_range if 2 <= k <= n_units - 1]
    if not pcs or not ks:
        raise ValueError("Empty (n_pcs, k) grid: check pc_range / k_range and sample size.")

    rows, label_store = [], {}
    for n_pc in pcs:
        X = scores[:, :n_pc]
        for k in ks:
            labels = _fit_labels(X, k, algorithm, random_state, n_init)
            if len(np.unique(labels)) < 2:
                continue
            label_store[(n_pc, k)] = labels
            rows.append(
                {
                    "PCs": n_pc,
                    "Clusters": k,
                    "Silhouette": silhouette_score(X, labels),
                    "Davies_Bouldin": davies_bouldin_score(X, labels),
                    "Calinski_Harabasz": calinski_harabasz_score(X, labels),
                }
            )
    grid = pd.DataFrame(rows)
    if grid.empty:
        raise ValueError("No valid clustering could be computed.")

    grid["Sil_rank"] = grid["Silhouette"].rank(ascending=False)
    grid["DB_rank"] = grid["Davies_Bouldin"].rank(ascending=True)
    grid["CH_rank"] = grid["Calinski_Harabasz"].rank(ascending=False)
    grid["Overall"] = grid["Sil_rank"] + grid["DB_rank"] + grid["CH_rank"]

    if metric == "rank_sum":
        sort_cols, asc = ["Overall", "PCs", "Clusters"], [True, True, True]
    else:
        col, lower = _COLUMN[metric]
        sort_cols = [col, "Overall", "PCs", "Clusters"]
        asc = [lower, True, True, True]
    grid = grid.sort_values(sort_cols, ascending=asc).reset_index(drop=True)

    best = grid.iloc[0]
    n_pcs, k = int(best["PCs"]), int(best["Clusters"])
    return ClusteringResult(
        grid=grid,
        metric=metric,
        algorithm=algorithm,
        n_pcs=n_pcs,
        n_clusters=k,
        labels=label_store[(n_pcs, k)],
    )
