"""End-to-end pipeline: fPCA donor selection -> NN-SCM."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
import pandas as pd

from .data import build_outcome_wide
from .donors import DonorSelector
from .model import NNSCMModel


class NNSCMPipeline:
    """Two-step pipeline.

    1. :class:`DonorSelector`: fPCA (multivariate or univariate) on
       pre-treatment data, cluster selection (silhouette by default), donors =
       the treated unit's cluster.
    2. :class:`NNSCMModel`: neural-network synthetic control trained on the
       donors' pre-treatment outcomes.
    """

    def __init__(
        self,
        # --- step 1: fPCA + clustering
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
        cluster_random_state: int = 42,
        # --- step 2: NN-SCM
        hidden_layers_grid: Optional[Sequence[tuple]] = None,
        weight_decay_grid: Optional[Sequence[float]] = None,
        activation: str = "tanh",
        linear_skip: bool = False,
        lr: float = 0.001,
        max_epochs: int = 1000,
        cv_splits: int = 3,
        cv_test_size: int = 2,
        seed: int = 8,
        device: Optional[str] = None,
        verbose: int = 0,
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
        self.cluster_random_state = cluster_random_state
        self.hidden_layers_grid = hidden_layers_grid
        self.weight_decay_grid = weight_decay_grid
        self.activation = activation
        self.linear_skip = linear_skip
        self.lr = lr
        self.max_epochs = max_epochs
        self.cv_splits = cv_splits
        self.cv_test_size = cv_test_size
        self.seed = seed
        self.device = device
        self.verbose = verbose

    def fit(self, df, unit, time, outcome, treated_unit, treatment_time,
            covariates=None, exclude_units=(), donors=None) -> "NNSCMPipeline":
        """Run both steps.

        ``donors`` bypasses step 1 and uses the given donor pool directly.
        ``covariates`` only feed the multivariate fPCA (the NN-SCM itself uses
        donor outcomes, as in the notebook).
        """
        self.unit_, self.time_, self.outcome_ = unit, time, outcome
        self.treated_unit_, self.treatment_time_ = treated_unit, treatment_time

        df = df.sort_values([unit, time])
        df = df[~df[unit].isin(list(exclude_units))]

        if donors is None:
            self.selector_ = DonorSelector(
                fpca_mode=self.fpca_mode, fpca_variables=self.fpca_variables,
                n_knots=self.n_knots, degree=self.degree,
                cluster_metric=self.cluster_metric,
                cluster_algorithm=self.cluster_algorithm,
                pc_range=self.pc_range, k_range=self.k_range,
                n_pcs=self.n_pcs, n_clusters=self.n_clusters,
                missing=self.missing, min_donors=self.min_donors,
                random_state=self.cluster_random_state,
            ).fit(
                df, unit=unit, time=time, outcome=outcome,
                treated_unit=treated_unit, treatment_time=treatment_time,
                covariates=covariates,
            )
            self.selected_donors_ = self.selector_.selected_donors_
            self.cluster_scores_ = self.selector_.cluster_scores_
            self.fpca_scores_ = self.selector_.scores_
            self.clusters_ = self.selector_.clusters_
            self.excluded_donors_ = self.selector_.excluded_donors_
        else:
            self.selector_ = None
            self.selected_donors_ = list(donors)
            self.cluster_scores_ = self.fpca_scores_ = self.clusters_ = None
            self.excluded_donors_ = []

        wide = build_outcome_wide(df, unit, time, outcome, treated_unit)
        missing_donors = [d for d in self.selected_donors_ if d not in wide.columns]
        if missing_donors:
            raise ValueError(f"Donors absent from the outcome panel: {missing_donors}")
        X = wide[self.selected_donors_]
        if X.isna().any().any():
            raise ValueError("Donor outcomes contain missing values.")
        y = wide[treated_unit]
        pre = X.index < treatment_time
        if pre.sum() < 5:
            raise ValueError("Fewer than 5 pre-treatment periods.")

        self.model_ = NNSCMModel(
            hidden_layers_grid=self.hidden_layers_grid,
            weight_decay_grid=self.weight_decay_grid,
            activation=self.activation, linear_skip=self.linear_skip,
            lr=self.lr, max_epochs=self.max_epochs,
            cv_splits=self.cv_splits, cv_test_size=self.cv_test_size,
            seed=self.seed, device=self.device, verbose=self.verbose,
        ).fit(X.loc[pre].to_numpy(), y.loc[pre].to_numpy())

        synthetic = pd.Series(self.model_.predict(X.to_numpy()), index=X.index, name="Synthetic")
        res = pd.DataFrame({"Actual": y, "Synthetic": synthetic})
        res["Effect"] = res["Actual"] - res["Synthetic"]
        post = res.index >= treatment_time
        self.pre_rmse_ = float(np.sqrt((res.loc[~post, "Effect"] ** 2).mean()))
        self.post_rmse_ = (
            float(np.sqrt((res.loc[post, "Effect"] ** 2).mean())) if post.any() else np.nan
        )
        self.att_ = float(res.loc[post, "Effect"].mean()) if post.any() else np.nan
        self.results_ = res
        self.synthetic_ = synthetic
        self.effects_ = res["Effect"]
        self.best_hidden_layers_ = self.model_.best_hidden_layers_
        self.best_weight_decay_ = self.model_.best_weight_decay_
        self.cv_results_ = self.model_.cv_results_
        return self

    def summary(self) -> str:
        if not hasattr(self, "results_"):
            raise RuntimeError("Call fit() first.")
        lines = [
            f"NN-SCM | treated: {self.treated_unit_} | treatment: {self.treatment_time_}",
            "-" * 60,
        ]
        if self.selector_ is not None:
            s = self.selector_
            lines += [
                f"fPCA mode          : {s.fpca_mode} ({', '.join(s.fpca_variables_)})",
                f"Cluster metric     : {s.cluster_metric} ({s.cluster_algorithm})",
                f"Selected PCs / k   : {s.best_n_pcs_} / {s.best_k_}",
                f"Donors             : {len(self.selected_donors_)}"
                f" (excluded incomplete: {len(self.excluded_donors_)})",
            ]
        else:
            lines.append(f"Donors (user-given): {len(self.selected_donors_)}")
        lines += [
            f"Activation         : {self.activation}"
            f"{' + linear skip' if self.linear_skip else ''}",
            f"Hidden layers      : {self.best_hidden_layers_}",
            f"Weight decay       : {self.best_weight_decay_}",
            f"CV RMSE            : {self.model_.best_cv_rmse_:.4f}",
            f"Pre-treatment RMSE : {self.pre_rmse_:.4f}",
            f"Post-treatment RMSE: {self.post_rmse_:.4f}",
            f"Average effect (ATT): {self.att_:.4f}",
        ]
        return "\n".join(lines)