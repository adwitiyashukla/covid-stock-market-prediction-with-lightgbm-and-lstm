import numpy as np
import pandas as pd
import statsmodels.api as sm

from stockpred.stats import bmp, dm_test, kp_adjust, max_drawdown, nw_se, sharpe, sign_test


def test_newey_west_matches_statsmodels():
    rng = np.random.default_rng(3)
    e = rng.normal(size=400)
    x = np.convolve(e, [1.0, 0.6, 0.3], mode="same") + 0.2
    lags = 5
    fit = sm.OLS(x, np.ones(len(x))).fit(cov_type="HAC", cov_kwds={"maxlags": lags})
    assert np.isclose(nw_se(x, lags), fit.bse[0], rtol=1e-6)


def test_dm_test_picks_the_better_forecast():
    rng = np.random.default_rng(4)
    good = rng.gamma(2.0, 0.5, 300)
    bad = good + rng.gamma(2.0, 0.2, 300)
    t, p = dm_test(good, bad)
    assert t < -3 and p < 0.01


def test_bmp_and_kp_adjustment():
    rng = np.random.default_rng(5)
    scar = rng.normal(0.5, 1.0, 200)
    t, n = bmp(scar)
    assert n == 200 and t > 4
    assert np.isclose(kp_adjust(t, 0.0, n), t)
    assert kp_adjust(t, 0.1, n) < t / 4


def test_sign_test_is_zero_at_base_rate():
    car = np.array([1.0, -1.0] * 50)
    assert abs(sign_test(car, 0.5)) < 1e-12


def test_drawdown_and_sharpe():
    r = pd.Series([0.1, -0.5, 0.2])
    assert np.isclose(max_drawdown(r), -0.5)
    assert np.isnan(sharpe(pd.Series([0.01, 0.01, 0.01]), 52))
