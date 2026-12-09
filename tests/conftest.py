import numpy as np
import pandas as pd
import pytest


@pytest.fixture(scope="module")
def panel():
    """Synthetic panel: 3 latent groups of countries, treated unit in group 0."""
    rng = np.random.default_rng(0)
    years = np.arange(1980, 2011)
    t = (years - years.min()) / (years.max() - years.min())
    rows = []
    n_per_group = 8
    for g, (level, slope) in enumerate([(10, 8), (30, -5), (50, 15)]):
        common = rng.normal(0, 0.3, len(years)).cumsum() * 0.2
        for j in range(n_per_group):
            name = "TREATED" if (g == 0 and j == 0) else f"G{g}_C{j}"
            top1 = level + slope * t + common + rng.normal(0, 0.2, len(years))
            gdp = 2 * level + 5 * t + rng.normal(0, 0.3, len(years))
            hc = level / 10 + t + rng.normal(0, 0.05, len(years))
            effect = np.where(years >= 2003, 3.0, 0.0) if name == "TREATED" else 0.0
            for yi, yr in enumerate(years):
                rows.append((name, yr, top1[yi] + (effect[yi] if name == "TREATED" else 0.0),
                             gdp[yi], hc[yi]))
    return pd.DataFrame(rows, columns=["country", "year", "top1", "gdp", "hc"])
