import numpy as np

from nnscm import NNSCMPipeline


def _pipe(**kw):
    return NNSCMPipeline(
        k_range=range(2, 6),
        hidden_layers_grid=[(2,), (3, 1)],
        weight_decay_grid=[0.0, 1e-3],
        max_epochs=150,
        **kw,
    )


def test_end_to_end_and_reproducible(panel):
    args = dict(unit="country", time="year", outcome="top1", covariates=["gdp", "hc"],
                treated_unit="TREATED", treatment_time=2003)
    a = _pipe().fit(panel, **args)
    b = _pipe().fit(panel, **args)
    assert all(d.startswith("G0_") for d in a.selected_donors_)
    assert np.allclose(a.effects_.to_numpy(), b.effects_.to_numpy())
    assert a.att_ > 1.0           # true effect is +3
    assert a.pre_rmse_ < a.post_rmse_
    assert "ATT" in a.summary()


def test_given_donors_skip_selection(panel):
    donors = [c for c in panel.country.unique() if c.startswith("G0_")]
    p = _pipe().fit(panel, unit="country", time="year", outcome="top1",
                    treated_unit="TREATED", treatment_time=2003, donors=donors)
    assert p.selector_ is None and p.selected_donors_ == donors
