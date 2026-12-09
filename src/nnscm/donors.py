"""Step 1 of the pipeline: fPCA + clustering -> donor pool."""

from __future__ import annotations

import warnings
from typing import Iterable, Optional, Sequence

import pandas as pd

from .clustering import select_clusters
from .data import build_functional_array, build_outcome_wide, check_columns
from .fpca import FunctionalPCA


class DonorSelector:
    """Select the donor pool as the treated unit's cluster in fPCA space.

    Only pre-treatment observations (``time < treatment_time``) are used.

    Parameters
    ----------
    fpca_mode : "multivariate" or "univariate" (single variable, the outcome by default).
    fpca_variables : variables for the fPCA. Default: ``[outcome] + covariates``
        (multivariate) or ``[outcome]`` (univariate).
    n_knots, degree : B-spline settings; ``n_knots`` is the only smoothing control.
    cluster_metric : "silhouette" (default), "davies_bouldin",
        "calinski_harabasz" or "rank_sum".
    cluster_algorithm : "kmeans" or "ward".
    pc_range, k_range : search grids; ``n_pcs`` / ``n_clusters`` fix a value.
    missing : "drop", "interpolate" or "raise" for units with missing fPCA data.
    min_donors : warn if the final donor pool is smaller.
    """

    def __init__(
        self,
        fpca_mode: str = "multivariate",
        fpca_variables: Optional[Sequence[str]] = None,
        n_knots: Optional[int] = None,
        degree: int = 3,
        cluster_metric: str = "silhouette",
        cluster_algorithm: str = "kmeans",
        pc_range: Optional[Iterable[int]] = None,
        k_range: Iterable[int] = range(2, 9),
        n_pcs: Optional[int] = None,
        n_clusters: Optional[int] = None,
        missing: str = "drop",
        min_donors: int = 5,
        random_state: int = 42,
        n_init: int = 50,
    ):
        self.fpca_mode = fpca_mode
        self.fpca_variables = fpca_variables
        self.n_knots = n_knots
        self.degree = degree
        self.cluster_metric = cluster_metric
        self.cluster_algorithm = cluster_algorithm
        self.pc_range = pc_range
        self.k_range = k_range
        self.n_pcs = n_pcs
        self.n_clusters = n_clusters
        self.missing = missing
        self.min_donors = min_donors
        self.random_state = random_state
        self.n_init = n_init

    def _resolve_variables(self, outcome, covariates):
        if self.fpca_mode not in {"multivariate", "univariate"}:
            raise ValueError("fpca_mode must be 'multivariate' or 'univariate'.")
        if self.fpca_variables is not None:
            variables = list(self.fpca_variables)
        elif self.fpca_mode == "univariate":
            variables = [outcome]
        else:
            variables = [outcome] + [c for c in (covariates or []) if c != outcome]
        if self.fpca_mode == "univariate" and len(variables) != 1:
            raise ValueError(
                f"Univariate fPCA needs exactly one variable; got {variables}. "
                "Use fpca_mode='multivariate' for several."
            )
        if self.fpca_mode == "multivariate" and len(variables) < 2:
            raise ValueError(
                "Multivariate fPCA needs at least two variables (pass "
                "`covariates` or `fpca_variables`), or use fpca_mode='univariate'."
            )
        return variables

    def fit(self, df, unit, time, outcome, treated_unit, treatment_time,
            covariates=None, exclude_units=()):
        if self.n_knots is None:
            raise ValueError(
                "n_knots must be set explicitly, e.g. DonorSelector(n_knots=8)."
            )
        variables = self._resolve_variables(outcome, covariates)
        # ... rest unchanged
        variables = self._resolve_variables(outcome, covariates)
        check_columns(df, [unit, time, outcome] + variables)

        df = df[~df[unit].isin(list(exclude_units))]
        if treated_unit not in set(df[unit]):
            raise ValueError(f"Treated unit {treated_unit!r} not found in the data.")

        # ---- fPCA on the pre-treatment panel -------------------------------
        pre = df.loc[df[time] < treatment_time, [unit, time] + variables]
        X, units, times, dropped = build_functional_array(
            pre, unit, time, variables, missing=self.missing, protected=[treated_unit],
        )
        self.dropped_units_ = dropped
        self.fpca_ = FunctionalPCA(n_knots=self.n_knots, degree=self.degree)
        n_basis = self.n_knots + self.degree - 1
        if len(times) <= n_basis:
            warnings.warn(
                f"Only {len(times)} pre-treatment periods for {n_basis} spline basis "
                "functions: the spline will interpolate the data. Consider a smaller `n_knots`.",
                stacklevel=2,
            )
        self.fpca_.fit(X, times=times, units=units, variables=variables)
        self.scores_ = self.fpca_.scores_
        self.fpca_variables_ = variables

        # ---- cluster selection ---------------------------------------------
        pc_range = [self.n_pcs] if self.n_pcs is not None else self.pc_range
        k_range = [self.n_clusters] if self.n_clusters is not None else self.k_range
        self.clustering_ = select_clusters(
            self.scores_.to_numpy(), pc_range=pc_range, k_range=k_range,
            metric=self.cluster_metric, algorithm=self.cluster_algorithm,
            random_state=self.random_state, n_init=self.n_init,
        )
        self.cluster_scores_ = self.clustering_.grid
        self.best_n_pcs_ = self.clustering_.n_pcs
        self.best_k_ = self.clustering_.n_clusters
        self.clusters_ = pd.Series(
            self.clustering_.labels, index=self.scores_.index, name="cluster"
        )

        # ---- donor pool ----------------------------------------------------
        self.treated_cluster_ = int(self.clusters_.loc[treated_unit])
        members = [
            u for u in self.clusters_.index[self.clusters_ == self.treated_cluster_]
            if u != treated_unit
        ]
        self.cluster_members_ = sorted(members)

        wide = build_outcome_wide(df, unit, time, outcome, treated_unit)
        available = [u for u in self.cluster_members_ if u in wide.columns]
        complete = [u for u in available if wide[u].notna().all()]
        self.excluded_donors_ = sorted(set(self.cluster_members_) - set(complete))
        if not complete:
            raise ValueError("No complete donor remains in the treated unit's cluster.")
        if len(complete) < self.min_donors:
            warnings.warn(
                f"Only {len(complete)} donors in the treated cluster "
                f"(min_donors={self.min_donors}).", stacklevel=2,
            )
        self.selected_donors_ = complete
        return self