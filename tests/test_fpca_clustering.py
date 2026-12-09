import numpy as np
import pytest

from nnscm import DonorSelector, FunctionalPCA, build_functional_array, select_clusters


def test_functional_array_shape(panel):
    X, units, times, dropped = build_functional_array(
        panel, "country", "year", ["top1", "gdp"]
    )
    assert X.shape == (24, 31, 2) and not dropped and len(units) == 24


def test_missing_policy(panel):
    p = panel.copy()
    p.loc[(p.country == "G1_C0") & (p.year == 1990), "gdp"] = np.nan
    X, units, _, dropped = build_functional_array(p, "country", "year", ["top1", "gdp"])
    assert dropped == ["G1_C0"] and "G1_C0" not in units
    X, units, _, dropped = build_functional_array(
        p, "country", "year", ["top1", "gdp"], missing="interpolate"
    )
    assert not dropped and not np.isnan(X).any()
    with pytest.raises(ValueError):
        build_functional_array(p, "country", "year", ["top1", "gdp"], protected=["G1_C0"])


@pytest.mark.parametrize("nvars", [1, 3])
def test_fpca_scores(panel, nvars):
    cols = ["top1", "gdp", "hc"][:nvars]
    X, units, times, _ = build_functional_array(panel, "country", "year", cols)
    f = FunctionalPCA().fit(X, times=times, units=units, variables=cols)
    assert f.scores_.shape[0] == 24
    assert 1 <= f.n_components_ <= 24
    assert np.isclose(f.explained_variance_["Explained (%)"].sum(), 100)


def test_select_clusters_default_is_silhouette(panel):
    X, units, times, _ = build_functional_array(panel, "country", "year", ["top1", "gdp", "hc"])
    s = FunctionalPCA().fit(X, units=units).scores_.to_numpy()
    res = select_clusters(s, n_init=10)
    assert res.metric == "silhouette"
    assert res.grid.iloc[0]["Silhouette"] == res.grid["Silhouette"].max()
    assert {"Silhouette", "Davies_Bouldin", "Calinski_Harabasz"} <= set(res.grid.columns)
    db = select_clusters(s, metric="davies_bouldin", n_init=10)
    assert db.grid.iloc[0]["Davies_Bouldin"] == db.grid["Davies_Bouldin"].min()


@pytest.mark.parametrize("mode,covs", [("multivariate", ["gdp", "hc"]), ("univariate", None)])
def test_donor_selector_recovers_groups(panel, mode, covs):
    sel = DonorSelector(fpca_mode=mode, n_init=10, k_range=range(2, 6)).fit(
        panel, unit="country", time="year", outcome="top1",
        treated_unit="TREATED", treatment_time=2003, covariates=covs,
    )
    donors = sel.selected_donors_
    assert donors and all(d.startswith("G0_") for d in donors)
    assert "TREATED" not in donors


def test_mode_validation(panel):
    with pytest.raises(ValueError):
        DonorSelector(fpca_mode="multivariate").fit(
            panel, "country", "year", "top1", "TREATED", 2003
        )
    with pytest.raises(ValueError):
        DonorSelector(fpca_mode="univariate", fpca_variables=["top1", "gdp"]).fit(
            panel, "country", "year", "top1", "TREATED", 2003
        )
