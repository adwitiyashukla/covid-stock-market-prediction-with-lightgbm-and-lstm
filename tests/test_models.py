import numpy as np
import pandas as pd
from arch import arch_model

from stockpred.crash import episode, recovery_days
from stockpred.events import estimation_rows, market_model
from stockpred.lstm import LSTM, fit_predict
from stockpred.regimes import change_points, runs, spell_around
from stockpred.vol import garch_one, qlike


def test_lstm_gradients_match_finite_differences():
    rng = np.random.default_rng(0)
    net = LSTM(3, 4, 1)
    X = rng.normal(size=(5, 6, 3))
    y = rng.normal(size=5)
    _, grads = net.loss_and_grads(X, y)
    for key, p in net.params.items():
        i = tuple(rng.integers(0, s) for s in p.shape)
        old = p[i]
        p[i] = old + 1e-6
        up, _ = net.loss_and_grads(X, y)
        p[i] = old - 1e-6
        down, _ = net.loss_and_grads(X, y)
        p[i] = old
        assert np.isclose((up - down) / 2e-6, grads[key][i], rtol=1e-4, atol=1e-8)


def test_lstm_learns_a_simple_signal():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(6000, 10, 2))
    y = X[:, -3:, 0].mean(axis=1)
    lc = {
        "hidden": 8,
        "epochs": 6,
        "batch": 256,
        "learning_rate": 0.005,
        "clip": 1.0,
        "val_share": 0.1,
        "patience": 3,
    }
    pred, smear = fit_predict(X[:5000], y[:5000], X[5000:], lc, 2)
    r2 = 1 - np.mean((pred - y[5000:]) ** 2) / np.var(y[5000:])
    assert r2 > 0.8 and smear > 0


def test_garch_recursion_matches_arch_forecast():
    sim = arch_model(None, mean="Zero", vol="GARCH", p=1, q=1)
    data = sim.simulate([0.05, 0.08, 0.9], 1500, burn=200)["data"].to_numpy()
    gc = {"window": 1500, "min_obs": 500, "maxiter": 300}
    pos = np.array([1499])
    ours = garch_one((data, pos, [0], gc, 5, "garch"))[0] * 1e4
    res = arch_model(data, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    want = res.forecast(horizon=5, reindex=False).variance.to_numpy()[-1].sum()
    assert np.isclose(ours, want, rtol=0.02)


def test_qlike_is_zero_at_truth():
    assert qlike(2.0, 2.0) == 0.0
    assert qlike(2.0, 1.0) > qlike(2.0, 4.0) > 0


def test_market_model_recovers_beta_and_shock():
    rng = np.random.default_rng(3)
    m = rng.normal(0, 0.01, 260)
    r = 0.001 + 1.3 * m[:, None] + rng.normal(0, 0.004, (260, 2))
    r[:20, 1] = np.nan
    alpha, beta, s2, n, *_ = market_model(r, m)
    assert np.allclose(beta, 1.3, atol=0.08)
    assert n.tolist() == [260, 240]


def test_estimation_window_skips_excluded_days():
    days = pd.bdate_range("2019-01-01", "2020-12-31")
    cfg = {"event_study": {"gap": 10, "length": 100, "exclude": [["2020-02-20", "2020-06-30"]]}}
    k0 = days.searchsorted(pd.Timestamp("2020-11-09"))
    rows = estimation_rows(days, k0, cfg)
    picked = days[rows]
    assert len(rows) == 100
    assert not ((picked >= "2020-02-20") & (picked <= "2020-06-30")).any()
    assert picked.max() < days[k0 - 10]


def test_change_points_find_a_shift():
    idx = pd.date_range("2018-01-05", periods=120, freq="W-FRI")
    x = np.r_[np.zeros(60), np.full(60, 3.0)] + np.random.default_rng(4).normal(0, 0.3, 120)
    cfg = {"regimes": {"cp_penalty": 3.0, "cp_min_weeks": 4}}
    cps = change_points(pd.Series(x, index=idx), cfg)
    assert any(abs((c - idx[60]).days) <= 14 for c in cps)


def test_runs_and_spells():
    mask = np.array([0, 1, 1, 0, 0, 1, 1, 1, 0], dtype=bool)
    assert runs(mask) == [(1, 2), (5, 7)]
    days = pd.bdate_range("2020-03-02", periods=9)
    a, b = spell_around(days, mask, days[6], gap=2)
    assert a == days[1] and b == days[7]


def test_crash_episode_and_recovery():
    days = pd.bdate_range("2020-01-01", periods=60)
    path = np.r_[np.linspace(100, 110, 20), np.linspace(110, 70, 10), np.linspace(70, 115, 30)]
    spx = pd.Series(path, index=days)
    peak, trough, rec = episode(spx, ["2020-01-01", "2020-02-28"], "2020-03-31")
    assert spx[peak] == 110 and spx[trough] == 70 and spx[rec] >= 110
    prices = pd.DataFrame({"a": path, "b": np.r_[path[:30], np.full(30, 80.0)]}, index=days)
    t, e = recovery_days(prices, peak, trough, days[-1])
    assert e["a"] == 1 and e["b"] == 0 and t["b"] == len(prices.loc[trough:]) - 1
