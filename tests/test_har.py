import numpy as np
import pandas as pd
import pytest

from vol_forecast.models.baselines import make_model
from vol_forecast.models.har import HAR_FEATURES, HARModel
from vol_forecast.pipeline import modelling_frame


def test_har_recovers_known_coefficients(returns):
    """If the target is an exact linear function of the features, OLS must find it."""
    x = modelling_frame(returns, 1)[HAR_FEATURES].dropna()
    true = pd.Series({"const": 1e-5, "rv_1": 0.1, "rv_5": 0.3, "rv_22": 0.5})
    y = true["const"] + x @ true[HAR_FEATURES]
    model = HARModel()
    model.fit(x, y)
    pd.testing.assert_series_equal(model.params, true, check_names=False, rtol=1e-6)
    np.testing.assert_allclose(model.predict(x), y, rtol=1e-8)


def test_predict_uses_only_each_rows_own_features(returns):
    x = modelling_frame(returns, 1)[HAR_FEATURES].dropna()
    model = HARModel()
    model.fit(x, x["rv_22"] * 0.9)
    full = model.predict(x)
    assert model.predict(x.iloc[[50]]).iloc[0] == pytest.approx(full.iloc[50])


def test_negative_forecasts_are_returned_raw():
    """HAR can predict a negative variance; flooring is the walk-forward loop's job."""
    x = pd.DataFrame({"rv_1": [1.0, 2.0, 3.0, 4.0, 5.0], "rv_5": [0.0, 1.0, 0.0, 1.0, 0.5],
                      "rv_22": [2.0, 1.0, 1.0, 0.5, 0.0]})
    y = pd.Series([-1.0, -2.5, -2.0, -3.0, -4.0])
    model = HARModel()
    model.fit(x, y)
    assert (model.predict(x) < 0).all()


def test_too_few_rows_raises():
    x = pd.DataFrame({c: [1.0, 2.0, 3.0] for c in HAR_FEATURES})
    with pytest.raises(ValueError):
        HARModel().fit(x, pd.Series([1.0, 2.0, 3.0]))


def test_registry():
    assert isinstance(make_model("har"), HARModel)
