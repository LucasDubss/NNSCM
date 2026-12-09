"""Functional PCA via B-spline coefficients (univariate or multivariate)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import SplineTransformer, StandardScaler


class FunctionalPCA:
    """fPCA on cubic B-spline coefficients.

    1. standardise every variable over the pooled unit-time observations;
    2. project each unit/variable curve on a B-spline basis by ordinary
       least squares;
    3. stack the coefficients of all variables into one vector per unit;
    4. standardise the coefficients and run an ordinary PCA.

    One variable = univariate fPCA; several = multivariate fPCA.

    Smoothness is controlled only by ``n_knots`` (basis size =
    n_knots + degree - 1). Use clearly fewer basis functions than time
    points, otherwise the spline interpolates the data and smooths nothing.
    """

    def __init__(
        self,
        n_knots: int | None = None,       
        degree: int = 3,
        variance_threshold: float = 0.80,
    ):
        self.n_knots = n_knots
        self.degree = degree
        self.variance_threshold = variance_threshold

    def fit(self, X, times=None, units=None, variables=None):
        """Fit on ``X`` of shape (n_units, n_times, n_variables)."""
        X = np.asarray(X, dtype=float)
        if X.ndim != 3:
            raise ValueError("X must have shape (units, times, variables).")
        if np.isnan(X).any():
            raise ValueError("X contains NaN; handle missing values first.")
        n_units, n_times, n_vars = X.shape
        if n_units < 3:
            raise ValueError("fPCA needs at least 3 units.")

        self.units_ = list(units) if units is not None else list(range(n_units))
        self.variables_ = (
            list(variables) if variables is not None
            else [f"x{p}" for p in range(n_vars)]
        )
        self.times_ = (
            np.asarray(times, dtype=float) if times is not None
            else np.arange(n_times, dtype=float)
        )

        # 1. pooled standardisation per variable
        self.value_scaler_ = StandardScaler()
        X_scaled = self.value_scaler_.fit_transform(
            X.reshape(n_units * n_times, n_vars)
        ).reshape(n_units, n_times, n_vars)

        # 2. spline basis on normalised time, least-squares fit per curve
        span = self.times_.max() - self.times_.min()
        t_norm = ((self.times_ - self.times_.min()) / span).reshape(-1, 1)
        self.basis_ = SplineTransformer(
            n_knots=self.n_knots, degree=self.degree, include_bias=True
        ).fit_transform(t_norm)
        self.n_basis_ = self.basis_.shape[1]

        coefs = np.zeros((n_units, n_vars, self.n_basis_))
        smooth = np.zeros_like(X_scaled)
        for i in range(n_units):
            for p in range(n_vars):
                coef = np.linalg.lstsq(self.basis_, X_scaled[i, :, p], rcond=None)[0]
                coefs[i, p, :] = coef
                smooth[i, :, p] = self.basis_ @ coef
        self.spline_coefficients_ = coefs
        self.smoothing_rmse_ = pd.Series(
            np.sqrt(((X_scaled - smooth) ** 2).mean(axis=(0, 1))),
            index=self.variables_,
            name="smoothing_rmse",
        )

        # 3.-4. coefficients -> standardise -> PCA
        flat = coefs.reshape(n_units, n_vars * self.n_basis_)
        self.coef_scaler_ = StandardScaler()
        flat_scaled = self.coef_scaler_.fit_transform(flat)
        self.pca_ = PCA()
        scores = self.pca_.fit_transform(flat_scaled)

        self.scores_ = pd.DataFrame(
            scores,
            index=pd.Index(self.units_, name="unit"),
            columns=[f"PC{i}" for i in range(1, scores.shape[1] + 1)],
        )
        ratio = self.pca_.explained_variance_ratio_
        self.explained_variance_ = pd.DataFrame(
            {
                "PC": np.arange(1, len(ratio) + 1),
                "Eigenvalue": self.pca_.explained_variance_,
                "Explained (%)": 100 * ratio,
                "Cumulative (%)": 100 * np.cumsum(ratio),
            }
        )
        reached = np.cumsum(ratio) >= self.variance_threshold
        self.n_components_ = int(np.argmax(reached) + 1) if reached.any() else len(ratio)
        return self

    def fit_transform(self, X, **kwargs) -> pd.DataFrame:
        return self.fit(X, **kwargs).scores_