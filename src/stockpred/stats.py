import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats as st


def nw_lags(n):
    return int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))


def nw_se(x, lags=None):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n < 3:
        return np.nan
    lags = nw_lags(n) if lags is None else lags
    e = x - x.mean()
    s = e @ e / n
    for k in range(1, lags + 1):
        w = 1.0 - k / (lags + 1.0)
        s += 2.0 * w * (e[k:] @ e[:-k]) / n
    return np.sqrt(max(s, 0.0) / n)


def nw_t(x, lags=None):
    x = np.asarray(x, dtype=float)
    se = nw_se(x, lags)
    return np.nanmean(x) / se if se and se > 0 else np.nan


def dm_test(loss_a, loss_b, h=1):
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    t = d.mean() / nw_se(d)
    t *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2 * st.t.sf(abs(t), df=n - 1)
    return t, p


def bmp(scar):
    s = np.asarray(scar, dtype=float)
    s = s[~np.isnan(s)]
    n = len(s)
    if n < 3:
        return np.nan, n
    return s.mean() / (s.std(ddof=1) / np.sqrt(n)), n


def kp_adjust(t, rbar, n):
    if np.isnan(t) or n < 2:
        return np.nan
    return t * np.sqrt((1 - rbar) / (1 + (n - 1) * rbar))


def sign_test(car, p_hat):
    c = np.asarray(car, dtype=float)
    c = c[~np.isnan(c)]
    n = len(c)
    if n == 0 or not 0 < p_hat < 1:
        return np.nan
    w = (c > 0).sum()
    return (w - n * p_hat) / np.sqrt(n * p_hat * (1 - p_hat))


def p_value(t):
    return 2 * st.norm.sf(abs(t))


def model_confidence_set(losses, size, reps, block, seed):
    clean = losses.dropna()
    if len(clean) < 20 or clean.shape[1] < 2:
        return pd.Series(1.0, index=losses.columns)
    m = MCS(clean.to_numpy(), size=size, reps=reps, block_size=block, method="R", seed=seed)
    m.compute()
    pv = m.pvalues.iloc[:, 0]
    pv.index = [clean.columns[i] for i in pv.index]
    return pv.reindex(losses.columns)


def max_drawdown(returns):
    wealth = (1 + pd.Series(returns).fillna(0)).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def sharpe(returns, per_year):
    r = pd.Series(returns).dropna()
    if len(r) < 3 or r.std() == 0:
        return np.nan
    return float(r.mean() / r.std() * np.sqrt(per_year))
