import io
import zipfile

import numpy as np
import pandas as pd

from stockpred.data import fred_series, french_table, growth
from stockpred.features import forward_sum, gk_variance, grid, rolling_beta


def test_garman_klass_matches_formula():
    o, h, lo, c = 100.0, 104.0, 98.0, 102.0
    v = gk_variance(pd.Series([o]), pd.Series([h]), pd.Series([lo]), pd.Series([c]))[0]
    expected = 0.5 * np.log(h / lo) ** 2 - (2 * np.log(2) - 1) * np.log(c / o) ** 2
    assert np.isclose(v, expected)


def test_forward_sum_matches_loop():
    rng = np.random.default_rng(1)
    daily = pd.DataFrame(rng.normal(size=(40, 3)), index=pd.bdate_range("2020-01-01", periods=40))
    daily.iloc[12, 1] = np.nan
    pos = np.array([0, 5, 10, 15, 30])
    out = forward_sum(daily, pos, 5)
    for p in pos[pos + 5 < 40]:
        for j in range(3):
            window = daily.iloc[p + 1 : p + 6, j]
            want = window.sum() if window.notna().all() else np.nan
            got = out.loc[daily.index[p]].iloc[j]
            assert (np.isnan(want) and np.isnan(got)) or np.isclose(want, got)


def test_grid_starts_at_date():
    days = pd.bdate_range("2019-12-20", periods=30)
    pos = grid(days, "2020-01-01", 5)
    assert days[pos[0]] >= pd.Timestamp("2020-01-01")
    assert np.all(np.diff(pos) == 5)


def test_rolling_beta_against_polyfit():
    rng = np.random.default_rng(2)
    m = pd.Series(rng.normal(0, 0.01, 300))
    r = pd.DataFrame({"x": 0.8 * m + rng.normal(0, 0.003, 300)})
    b = rolling_beta(r, m, 120, 60)["x"].iloc[-1]
    assert np.isclose(b, np.polyfit(m.iloc[-120:], r["x"].iloc[-120:], 1)[0])


def test_fred_series_respects_release_lag(tmp_path):
    path = tmp_path / "x.csv"
    path.write_text("observation_date,X\n2020-01-03,1.0\n2020-01-10,2.0\n", encoding="utf-8")
    days = pd.bdate_range("2020-01-06", "2020-01-17")
    got = fred_series(path, 5, days)
    s = pd.Series(got, index=days)
    assert np.isnan(s.loc["2020-01-07"])
    assert s.loc["2020-01-08"] == 1.0
    assert s.loc["2020-01-14"] == 1.0
    assert s.loc["2020-01-15"] == 2.0


def test_french_parser_reads_daily_block():
    text = "This file was created by\n\n,Mkt-RF,SMB\n"
    text += "20200102,  0.86, -0.97\n20200103, -0.67,  0.30\n\n"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("F.CSV", text)
    df = french_table(buf.getvalue())
    assert list(df.columns) == ["mkt_rf", "smb"]
    assert np.isclose(df.loc["2020-01-02", "mkt_rf"], 0.0086)
    assert len(df) == 2


def test_case_growth_is_zero_before_and_after():
    idx = pd.date_range("2020-03-01", periods=30)
    new = pd.Series(np.arange(30, dtype=float) * 10, index=idx)
    days = pd.bdate_range("2020-02-03", "2020-05-29")
    g = growth(new, days, 1)
    assert g.loc[:"2020-02-28", "growth"].eq(0).all()
    assert g.loc["2020-05-01":, "growth"].eq(0).all()
    assert g.loc["2020-03-16", "growth"] > 0


def test_yahoo_frame_to_long():
    from stockpred.fetch import to_long

    idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"], tz="America/New_York")
    cols = pd.MultiIndex.from_product([["AAA", "BBB"], ["Open", "Close", "Adj Close", "Volume"]])
    df = pd.DataFrame(np.arange(16, dtype=float).reshape(2, 8), index=idx, columns=cols)
    df[("BBB", "Close")] = np.nan
    df[("BBB", "Open")] = np.nan
    df[("BBB", "Adj Close")] = np.nan
    out = to_long(df, ["AAA", "BBB", "CCC"])
    assert set(out["ticker"]) == {"AAA"}
    assert out["date"].dt.tz is None
    assert list(out.columns[:4]) == ["date", "ticker", "open", "close"]


def test_site_json_cleaning():
    from stockpred.site import clean

    out = clean({"a": np.float64(1.234567), "b": float("nan"), "c": [np.int64(3), np.bool_(True)]})
    assert out == {"a": 1.2346, "b": None, "c": [3, True]}
