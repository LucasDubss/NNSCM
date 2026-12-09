# NN-SCM: A Neural-Network Synthetic Control Method

Neural-network synthetic control (NN-SCM) with fPCA-based donor selection.

**Step 1 – donors.** Functional PCA on pre-treatment data (multivariate or
univariate), then k-means (or Ward) clustering of the scores. The number of PCs
and clusters is chosen with Silhouette (default), Davies-Bouldin,
Calinski-Harabasz, or the rank-sum of the three. Donors = the treated unit's
cluster.

**Step 2 – NN-SCM.** A small feed-forward network maps donors' outcomes to the
treated unit's outcome (AdamW, MSE, full batch). Architecture and weight decay
are tuned by RMSE on expanding-window time-series CV.

## Install

```bash
pip install -e .          # from the repo root
```

## Quick start

```python
from nnscm import NNSCMPipeline

pipe = NNSCMPipeline(
    fpca_mode="multivariate",       # or "univariate"
    cluster_metric="silhouette",    # "davies_bouldin" | "calinski_harabasz" | "rank_sum"
)
pipe.fit(
    df,
    unit="Country Name", time="Year",
    outcome="top1_inc",
    covariates=["gdp_per_cap", "hc", "emp_share", "cn_pc", "inflation"],  # fPCA only
    treated_unit="United States", treatment_time=2003,
    exclude_units=["Dominica", "Grenada"],
)

print(pipe.summary())
pipe.selected_donors_     # donor pool
pipe.cluster_scores_      # Silhouette / DB / CH for every (PCs, k)
pipe.results_             # Actual, Synthetic, Effect
pipe.effects_             # gap series
pipe.cv_results_          # grid-search table
```

Univariate fPCA uses the outcome by default (`fpca_variables=["gdp_per_cap"]`
to use another single variable). Fix `n_pcs=2, n_clusters=3` to skip the
search, or pass `donors=[...]` to `fit` to skip step 1 entirely.

Each step is also usable alone: `DonorSelector`, `FunctionalPCA`,
`select_clusters`, `NNSCMModel`.

## Tests

```bash
pip install -e ".[dev]" && pytest
```
