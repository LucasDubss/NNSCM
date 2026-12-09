"""NN-SCM: feed-forward network mapping donor outcomes to the treated outcome."""

from __future__ import annotations

import random
from typing import Optional, Sequence

import numpy as np
import pandas as pd
import torch
from skorch import NeuralNetRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

DEFAULT_HIDDEN_GRID = [(1,), (2,), (3,), (2, 1), (3, 1), (3, 2), (3, 2, 1)]
DEFAULT_WD_GRID = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]

ACTIVATIONS = {
    "tanh": nn.Tanh,
    "leaky_relu": nn.LeakyReLU,
    "relu": nn.ReLU,
    "elu": nn.ELU,
    "gelu": nn.GELU,
    "softplus": nn.Softplus,
    "identity": nn.Identity,
}


class NNSCM(nn.Module):
    """Feed-forward network with 1-3 small hidden layers and a linear output.

    ``tanh`` is bounded: once the standardised donor outcomes leave the
    pre-treatment range (e.g. a trending GDP level), the hidden units
    saturate and the prediction flattens. Use an unbounded activation
    (``leaky_relu``, ``elu``, ``gelu``, ``softplus``) or ``linear_skip=True``
    (a direct linear path from the inputs to the output, added to the network
    output) when the inputs can trend outside the training range.
    """

    def __init__(self, n_features, hidden_layers=(2,), activation="tanh",
                 linear_skip=False, seed=None):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {list(ACTIVATIONS)}.")
        if not isinstance(hidden_layers, tuple):
            raise TypeError("hidden_layers must be a tuple, such as (2,) or (3, 2).")
        if not 1 <= len(hidden_layers) <= 3:
            raise ValueError("hidden_layers must contain one to three layers.")
        if any(not isinstance(s, int) or s < 1 for s in hidden_layers):
            raise ValueError("Every hidden-layer size must be a positive integer.")

        if seed is not None:  # makes every (re)initialisation reproducible
            torch.manual_seed(seed)

        layers, d_in = [], n_features
        for d_out in hidden_layers:
            layers += [nn.Linear(d_in, d_out), ACTIVATIONS[activation]()]
            d_in = d_out
        layers.append(nn.Linear(d_in, 1))
        self.network = nn.Sequential(*layers)
        self.skip = nn.Linear(n_features, 1) if linear_skip else None

    def forward(self, X):
        out = self.network(X)
        return out + self.skip(X) if self.skip is not None else out


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NNSCMModel:
    """Tune and fit the NN-SCM on pre-treatment data.

    Donors' standardised outcomes are the inputs, the standardised treated
    outcome is the target; AdamW + MSE, full batch; grid search over
    architecture and weight decay scored by RMSE on expanding-window
    time-series splits. Pass single-value grids to skip tuning.

    Parameters
    ----------
    activation : one of ``ACTIVATIONS`` (default "tanh").
    linear_skip : add a linear path from the inputs to the output so the
        model can extrapolate trends outside the training range.
    """

    def __init__(
        self,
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

    def _build_regressor(self, n_features):
        device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        net = NeuralNetRegressor(
            module=NNSCM,
            module__n_features=n_features,
            module__hidden_layers=(2,),
            module__activation=self.activation,
            module__linear_skip=self.linear_skip,
            module__seed=self.seed,
            criterion=nn.MSELoss,
            optimizer=torch.optim.AdamW,
            optimizer__weight_decay=1e-4,
            lr=self.lr,
            max_epochs=self.max_epochs,
            batch_size=-1,
            train_split=None,
            iterator_train__shuffle=False,
            device=device,
            verbose=0,
        )
        pipe = Pipeline([("scaler", StandardScaler()), ("net", net)])
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())

    def fit(self, X_pre, y_pre) -> "NNSCMModel":
        """``X_pre``: (T_pre, n_donors) donor outcomes; ``y_pre``: (T_pre,) treated outcome."""
        X = np.asarray(X_pre, dtype=np.float32)
        y = np.asarray(y_pre, dtype=np.float32).reshape(-1, 1)
        set_global_seed(self.seed)

        n_obs = len(X)
        splits = self.cv_splits
        while splits > 1 and n_obs < self.cv_test_size * splits + 1:
            splits -= 1
        if splits < 2:
            raise ValueError(f"Only {n_obs} pre-treatment periods: too few for time-series CV.")
        self.cv_splits_used_ = splits

        grid = {
            "regressor__net__module__hidden_layers": list(
                self.hidden_layers_grid or DEFAULT_HIDDEN_GRID
            ),
            "regressor__net__optimizer__weight_decay": list(
                self.weight_decay_grid or DEFAULT_WD_GRID
            ),
        }
        self.search_ = GridSearchCV(
            estimator=self._build_regressor(X.shape[1]),
            param_grid=grid,
            scoring="neg_root_mean_squared_error",
            cv=TimeSeriesSplit(n_splits=splits, test_size=self.cv_test_size),
            refit=True, n_jobs=1, verbose=self.verbose,
            return_train_score=True, error_score="raise",
        )
        self.search_.fit(X, y)

        bp = self.search_.best_params_
        self.best_hidden_layers_ = bp["regressor__net__module__hidden_layers"]
        self.best_weight_decay_ = bp["regressor__net__optimizer__weight_decay"]
        self.best_cv_rmse_ = -self.search_.best_score_

        cv = pd.DataFrame(self.search_.cv_results_)
        cv["Mean_CV_RMSE"] = -cv["mean_test_score"]
        cv["Mean_Training_RMSE"] = -cv["mean_train_score"]
        cv = cv.rename(
            columns={
                "param_regressor__net__module__hidden_layers": "hidden_layers",
                "param_regressor__net__optimizer__weight_decay": "weight_decay",
            }
        ).sort_values("Mean_CV_RMSE").reset_index(drop=True)
        self.cv_results_ = cv[
            ["rank_test_score", "Mean_CV_RMSE", "std_test_score",
             "Mean_Training_RMSE", "hidden_layers", "weight_decay"]
        ]
        self.best_estimator_ = self.search_.best_estimator_
        return self

    def predict(self, X) -> np.ndarray:
        return self.best_estimator_.predict(np.asarray(X, dtype=np.float32)).reshape(-1)