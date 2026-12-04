"""HAR: Heterogeneous Autoregressive model of variance (Corsi, 2009).

    y[t,h] = b0 + b1 * rv_1[t] + b2 * rv_5[t] + b3 * rv_22[t] + error

The idea: traders with daily, weekly and monthly horizons react to volatility at their own
time scale, so tomorrow's variance depends on recent variance at all three scales. It is a
plain linear regression, fit by ordinary least squares (OLS), with one fit per asset and
horizon. The walk-forward loop decides which rows it sees (only matured labels).

Library: statsmodels OLS (US-02.1). It reports coefficients with standard errors and
t-statistics, which we need for logging coefficients at every refit (US-02.5) and is the
standard econometrics tool for HAR. scikit-learn would only give point estimates.

OLS does not force the prediction to be positive, so HAR can forecast a negative variance.
We return the raw prediction; the walk-forward loop applies the fixed positive floor and
counts the clips.
"""

from __future__ import annotations

import pandas as pd
import statsmodels.api as sm

HAR_FEATURES = ["rv_1", "rv_5", "rv_22"]


class HARModel:
    name = "har"

    def __init__(self, features: list[str] | None = None):
        self.features = list(features or HAR_FEATURES)
        self.result = None

    def fit(self, features: pd.DataFrame, target: pd.Series) -> None:
        x = sm.add_constant(features[self.features], has_constant="add")
        if len(x) <= x.shape[1]:
            raise ValueError(f"HAR needs more than {x.shape[1]} training rows, got {len(x)}")
        self.result = sm.OLS(target, x).fit()

    @property
    def params(self) -> pd.Series:
        """Fitted coefficients: const, rv_1, rv_5, rv_22."""
        if self.result is None:
            raise RuntimeError("HAR model has not been fit")
        return self.result.params

    def predict(self, features: pd.DataFrame) -> pd.Series:
        x = sm.add_constant(features[self.features], has_constant="add")
        return pd.Series(x.to_numpy() @ self.params.to_numpy(), index=features.index)
