import numpy as np
import pandas as pd

from stockpred.config import folder


def load(cfg, name):
    return pd.read_parquet(folder(cfg, "work") / f"{name}.parquet")


def load_panels(cfg):
    out = {
        name: load(cfg, name) for name in ["adj_close", "open", "high", "low", "close", "volume"]
    }
    out["universe"] = load(cfg, "universe")
    return out


def log_returns(prices):
    return np.log(prices).diff()


def gk_variance(o, h, lo, c):
    hl = np.log(h / lo)
    co = np.log(c / o)
    v = 0.5 * hl**2 - (2.0 * np.log(2.0) - 1.0) * co**2
    return v.clip(lower=0.0)


def floor_var(v, eps):
    return np.maximum(v, eps)


def grid(days, start, step):
    days = pd.DatetimeIndex(days)
    pos = np.arange(0, len(days), step)
    pos = pos[days[pos] >= pd.Timestamp(start)]
    return pos


def forward_sum(daily, pos, h):
    arr = daily.to_numpy()
    csum = np.vstack([np.zeros((1, arr.shape[1])), np.nancumsum(arr, axis=0)])
    counts = np.vstack([np.zeros((1, arr.shape[1])), np.cumsum(~np.isnan(arr), axis=0)])
    ok = pos + h < len(arr)
    p = pos[ok]
    total = csum[p + h + 1] - csum[p + 1]
    n = counts[p + h + 1] - counts[p + 1]
    total[n < h] = np.nan
    return pd.DataFrame(total, index=daily.index[p], columns=daily.columns)


def backward_mean(daily, window, min_periods=None):
    return daily.rolling(window, min_periods=min_periods or window).mean()


def rolling_beta(r, m, window, min_periods):
    mm = r.notna().mul(m, axis=0).where(r.notna())
    roll = {"window": window, "min_periods": min_periods}
    mr = r.rolling(**roll).mean()
    mmean = mm.rolling(**roll).mean()
    cov = (r * mm).rolling(**roll).mean() - mr * mmean
    var = (mm * mm).rolling(**roll).mean() - mmean * mmean
    return cov / var


def cross_rank(frame):
    return frame.rank(axis=1, pct=True)


def zscore(frame):
    mu = frame.mean(axis=1)
    sd = frame.std(axis=1)
    return frame.sub(mu, axis=0).div(sd.replace(0, np.nan), axis=0)


def winsor(s, q):
    lo, hi = s.quantile(q), s.quantile(1 - q)
    return s.clip(lo, hi)
