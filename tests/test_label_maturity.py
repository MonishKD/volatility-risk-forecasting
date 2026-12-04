"""Required tests 4 and 5 (START_HERE): label maturity and refit leakage, with real HAR.

A training row with origin s has target r[s+1..s+h]. It is "mature" at the close of s+h.
A refit at cutoff t may only use rows with s+h <= t.
"""

import numpy as np
import pandas as pd
import pytest

from vol_forecast.evaluation.walk_forward import training_rows, walk_forward
from vol_forecast.models.har import HAR_FEATURES, HARModel
from vol_forecast.pipeline import modelling_frame

DEV_START, DEV_END = pd.Timestamp("2018-01-01"), pd.Timestamp("2020-12-31")
POISON = 5.0  # an absurd daily log return: any leak shows up immediately


class RecordingHAR(HARModel):
    """HAR that keeps the coefficients from every refit."""

    def __init__(self):
        super().__init__()
        self.fitted = []

    def fit(self, features, target):
        super().fit(features, target)
        self.fitted.append(self.params.copy())


def run_har(returns, horizon):
    model = RecordingHAR()
    out = walk_forward(modelling_frame(returns, horizon), [model], HAR_FEATURES, horizon,
                       DEV_START, DEV_END, 1e-8, "TEST", "cfg")
    cutoffs = list(out["fit_cutoff"].drop_duplicates())
    return out, dict(zip(cutoffs, model.fitted, strict=True))


def fit_at(returns, horizon, cutoff):
    frame = modelling_frame(returns, horizon)
    model = HARModel()
    train = training_rows(frame, HAR_FEATURES, cutoff)
    model.fit(train[HAR_FEATURES], train["target"])
    return model.params


# --- Required test 4: a label is not eligible before its last future return is observed ---

@pytest.mark.parametrize("horizon", [1, 5])
def test_label_not_eligible_before_last_future_return(returns, horizon):
    frame = modelling_frame(returns, horizon)
    s = 400
    for k in range(horizon):  # cutoffs s .. s+h-1: the label for origin s is incomplete
        assert frame.index[s] not in training_rows(frame, HAR_FEATURES, frame.index[s + k]).index
    assert frame.index[s] in training_rows(frame, HAR_FEATURES, frame.index[s + horizon]).index


@pytest.mark.parametrize("horizon", [1, 5])
def test_training_rows_all_matured_and_latest_is_exactly_h_back(returns, horizon):
    frame = modelling_frame(returns, horizon)
    cutoff = frame.index[700]
    train = training_rows(frame, HAR_FEATURES, cutoff)
    assert (train["maturity"] <= cutoff).all()
    assert train.index.max() == frame.index[700 - horizon]


# --- Required test 5: refitting HAR at cutoff t never touches future data ---

@pytest.mark.parametrize("horizon", [1, 5])
def test_har_refit_equals_fit_on_data_truncated_at_cutoff(returns, horizon):
    """Each walk-forward HAR fit must equal a fit on a dataset that ends at its cutoff."""
    _, fits = run_har(returns, horizon)
    for cutoff in list(fits)[::7]:
        expected = fit_at(returns.loc[:cutoff], horizon, cutoff)
        pd.testing.assert_series_equal(fits[cutoff], expected, rtol=1e-10)


@pytest.mark.parametrize("horizon", [1, 5])
def test_har_leakage_trap_poisoned_future(returns, horizon):
    """Poison every return after a cutoff: earlier fits and forecasts must not move."""
    cutoff = pd.Timestamp("2019-06-28")
    poisoned = returns.copy()
    poisoned.loc[poisoned.index > cutoff] = POISON
    clean_out, clean_fits = run_har(returns, horizon)
    trap_out, trap_fits = run_har(poisoned, horizon)

    early = [c for c in clean_fits if c <= cutoff]
    assert len(early) == 18  # Jan 2018 .. Jun 2019
    for c in early:
        pd.testing.assert_series_equal(clean_fits[c], trap_fits[c])

    known = clean_out["forecast_origin"] <= cutoff
    assert known.sum() > 300
    np.testing.assert_array_equal(clean_out.loc[known, "prediction_raw"],
                                  trap_out.loc[known, "prediction_raw"])
    # Sanity: the trap is live. The first refit after the cutoff does see poisoned labels.
    first_after = min(c for c in clean_fits if c > cutoff)
    assert not np.allclose(clean_fits[first_after], trap_fits[first_after])


def test_har_boundary_immature_weekly_labels_ignored(returns):
    """At cutoff t, poisoning r[t+1] changes only immature 5-day labels, so the fit is unchanged.
    Poisoning r[t] changes the label of origin t-5, which IS mature, so the fit must change."""
    i = 800
    cutoff = returns.index[i]
    base = fit_at(returns, 5, cutoff)

    future = returns.copy()
    future.iloc[i + 1] = POISON
    pd.testing.assert_series_equal(fit_at(future, 5, cutoff), base)

    known = returns.copy()
    known.iloc[i] = POISON
    assert not np.allclose(fit_at(known, 5, cutoff), base)
