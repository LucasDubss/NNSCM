"""Panel validation and reshaping helpers."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd


def check_columns(df: pd.DataFrame, columns: Sequence[str]) -> None:
    """Raise a KeyError listing every requested column absent from ``df``."""
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise KeyError(f"Columns absent from the data frame: {missing}")


def check_no_duplicates(df: pd.DataFrame, unit: str, time: str) -> None:
    """Raise if there is more than one row per unit-time pair."""
    dup = df.duplicated(subset=[unit, time], keep=False)
    if dup.any():
        raise ValueError(
            "Duplicate unit-time observations detected:\n"
            f"{df.loc[dup, [unit, time]].head(20)}"
        )


def build_functional_array(
    df: pd.DataFrame,
    unit: str,
    time: str,
    variables: Sequence[str],
    missing: str = "drop",
    protected: Sequence[str] = (),
):
    """Reshape a long panel into an array of shape (units, times, variables).

    Parameters
    ----------
    df : long panel, already restricted to the period to be used.
    missing : {"drop", "interpolate", "raise"}
        What to do with units having missing values in ``variables``.
        ``"drop"`` removes those units, ``"interpolate"`` fills gaps linearly
        in time (edges are filled with the nearest value), ``"raise"`` errors.
    protected : units that must never be dropped (e.g. the treated unit).

    Returns
    -------
    X : ndarray (n_units, n_times, n_variables)
    units : list of unit labels (sorted)
    times : ndarray of sorted time labels
    dropped : list of units removed because of missing values
    """
    variables = list(variables)
    check_columns(df, [unit, time] + variables)
    check_no_duplicates(df, unit, time)
    if missing not in {"drop", "interpolate", "raise"}:
        raise ValueError("missing must be 'drop', 'interpolate' or 'raise'.")

    units = sorted(df[unit].dropna().unique().tolist())
    times = np.sort(df[time].unique())

    X = np.full((len(units), len(times), len(variables)), np.nan)
    ui = {u: i for i, u in enumerate(units)}
    ti = {t: j for j, t in enumerate(times)}
    rows = df[unit].map(ui).to_numpy()
    cols = df[time].map(ti).to_numpy()
    X[rows, cols, :] = df[variables].to_numpy(dtype=float)

    dropped: list = []
    bad = np.isnan(X).any(axis=(1, 2))
    if bad.any():
        bad_units = [u for u, b in zip(units, bad) if b]
        if missing == "raise":
            raise ValueError(f"Missing values for units: {bad_units}")
        if missing == "interpolate":
            for i in np.where(bad)[0]:
                for p in range(X.shape[2]):
                    s = pd.Series(X[i, :, p])
                    if s.isna().all():
                        continue
                    X[i, :, p] = (
                        s.interpolate(limit_direction="both").to_numpy()
                    )
            bad = np.isnan(X).any(axis=(1, 2))
            bad_units = [u for u, b in zip(units, bad) if b]
        protected_hit = [u for u in bad_units if u in set(protected)]
        if protected_hit:
            raise ValueError(
                f"Protected unit(s) {protected_hit} have missing values in "
                "the fPCA variables and cannot be dropped."
            )
        if bad_units:
            keep = ~bad
            X = X[keep]
            units = [u for u, k in zip(units, keep) if k]
            dropped = bad_units

    return X, units, times, dropped


def build_outcome_wide(
    df: pd.DataFrame,
    unit: str,
    time: str,
    outcome: str,
    treated_unit,
) -> pd.DataFrame:
    """Year-by-unit outcome matrix, keeping periods where the treated unit is observed."""
    check_columns(df, [unit, time, outcome])
    check_no_duplicates(df, unit, time)
    wide = df.pivot(index=time, columns=unit, values=outcome).sort_index()
    if treated_unit not in wide.columns:
        raise ValueError(f"{treated_unit!r} is absent from the outcome panel.")
    return wide.loc[wide[treated_unit].notna()].copy()
