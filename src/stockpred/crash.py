import json

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.duration.survfunc import SurvfuncRight, survdiff

from stockpred.config import folder, log
from stockpred.features import load, winsor

TRAITS = ["beta", "vol", "momentum", "log_assets", "cash_to_assets", "liabilities_to_assets", "roa"]


def episode(spx, peak_window, trough_end):
    a, b = (pd.Timestamp(x) for x in peak_window)
    peak = spx.loc[a:b].idxmax()
    trough = spx.loc[peak : pd.Timestamp(trough_end)].idxmin()
    after = spx.loc[trough:]
    back = after[after >= spx.loc[peak]]
    recovery = back.index.min() if len(back) else None
    return peak, trough, recovery


def at(prices, day):
    return prices.loc[:day].iloc[-1]


def recovery_days(prices, peak, trough, censor):
    level = prices.loc[peak]
    path = prices.loc[trough:censor]
    days = len(path) - 1
    t, e = [], []
    for tk in prices.columns:
        hit = np.flatnonzero((path[tk] >= level[tk]).to_numpy())
        if np.isnan(level[tk]):
            t.append(np.nan)
            e.append(0)
        elif len(hit):
            t.append(int(hit[0]))
            e.append(1)
        else:
            t.append(days)
            e.append(0)
    return pd.Series(t, index=prices.columns), pd.Series(e, index=prices.columns)


def traits(adj, mkt, cfg, fund):
    cc = cfg["crash"]
    end = pd.Timestamp(cfg["dates"]["universe"])
    r = adj.pct_change(fill_method=None).loc[:end].iloc[-cc["traits_window"] :]
    m = mkt.pct_change(fill_method=None).reindex(r.index)
    mm = r.notna().mul(m, axis=0).where(r.notna())
    cov = (r * mm).mean() - r.mean() * mm.mean()
    beta = cov / (mm * mm).mean().sub(mm.mean() ** 2)
    vol = r.std() * np.sqrt(252)
    px = adj.loc[:end]
    momentum = px.iloc[-1 - cc["momentum_skip"]] / px.iloc[-1 - cc["traits_window"]] - 1
    t = pd.DataFrame({"beta": beta, "vol": vol, "momentum": momentum})
    cols = ["market_cap", "log_assets", "cash_to_assets", "liabilities_to_assets", "roa"]
    return t.join(fund[cols])


def regress(df, outcome, cfg, fixed_effects=True):
    q = cfg["crash"]["winsor"]
    data = df[[outcome, "sector"] + TRAITS].dropna().copy()
    for c in TRAITS:
        x = winsor(data[c], q)
        data[c] = (x - x.mean()) / x.std()
    rhs = " + ".join(TRAITS) + (" + C(sector)" if fixed_effects else "")
    fit = smf.ols(f"{outcome} ~ {rhs}", data=data).fit(cov_type="HC3")
    rows = []
    for name in ["Intercept"] + TRAITS:
        rows.append(
            {
                "outcome": outcome,
                "sector_effects": fixed_effects,
                "term": name,
                "coef": fit.params[name],
                "se": fit.bse[name],
                "t": fit.tvalues[name],
                "p": fit.pvalues[name],
                "n": int(fit.nobs),
                "r2": fit.rsquared,
            }
        )
    return rows


def km_table(df, censor_days):
    rows = []
    grid = np.arange(0, censor_days + 1, 5)
    for sec, g in [("All stocks", df)] + list(df.groupby("sector")):
        g = g.dropna(subset=["recover_days"])
        sf = SurvfuncRight(g["recover_days"].to_numpy(), g["recovered"].to_numpy())
        times, probs = sf.surv_times, sf.surv_prob
        for d in grid:
            k = np.searchsorted(times, d, side="right") - 1
            p = 1.0 if k < 0 else probs[k]
            rows.append({"group": sec, "day": int(d), "not_recovered": float(p)})
    return pd.DataFrame(rows)


def median_days(df):
    out = {}
    for sec, g in [("All stocks", df)] + list(df.groupby("sector")):
        g = g.dropna(subset=["recover_days"])
        sf = SurvfuncRight(g["recover_days"].to_numpy(), g["recovered"].to_numpy())
        below = np.flatnonzero(sf.surv_prob <= 0.5)
        out[sec] = float(sf.surv_times[below[0]]) if len(below) else None
    return out


def run(cfg):
    out = folder(cfg, "results")
    cc = cfg["crash"]
    adj = load(cfg, "adj_close")
    uni = load(cfg, "universe")
    m = load(cfg, "market")
    fund = load(cfg, "fundamentals")
    spx = m["spx"].dropna()
    peak, trough, rec = episode(spx, cc["peak_search"], cc["trough_search_end"])
    b_peak, b_trough, b_rec = episode(spx, cc["bear_peak_search"], cc["bear_trough_search_end"])
    start = pd.Timestamp(cfg["dates"]["universe"])
    censor = pd.Timestamp(cc["censor"])
    p0 = at(adj, start)
    df = pd.DataFrame(index=adj.columns)
    df["sector"] = uni.loc[adj.columns, "sector"]
    df["industry"] = uni.loc[adj.columns, "industry"]
    df["name"] = uni.loc[adj.columns, "name"]
    df["crash_return"] = adj.loc[trough] / adj.loc[peak] - 1
    df["rebound_return"] = adj.loc[rec] / adj.loc[trough] - 1
    df["year_2020"] = at(adj, pd.Timestamp("2020-12-31")) / p0 - 1
    df["covid_total"] = at(adj, censor) / p0 - 1
    df["bear_2022"] = adj.loc[b_trough] / adj.loc[b_peak] - 1
    y2020 = adj.loc[pd.Timestamp("2020-01-01") : pd.Timestamp("2020-12-31")]
    df["max_drawdown_2020"] = (y2020 / y2020.cummax() - 1).min()
    t, e = recovery_days(adj, peak, trough, censor)
    df["recover_days"] = t
    df["recovered"] = e
    df = df.join(traits(adj, m["spy"].reindex(adj.index), cfg, fund))
    df.to_parquet(out / "crash_stocks.parquet")
    rows = []
    for outcome in ["crash_return", "rebound_return", "covid_total", "bear_2022"]:
        rows += regress(df, outcome, cfg, True)
        rows += regress(df, outcome, cfg, False)
    pd.DataFrame(rows).to_csv(out / "crash_regression.csv", index=False)
    censor_days = len(adj.loc[trough:censor]) - 1
    km_table(df, censor_days).to_csv(out / "crash_survival.csv", index=False)
    ok = df.dropna(subset=["recover_days", "sector"])
    chi2, pval = survdiff(ok["recover_days"], ok["recovered"], ok["sector"])
    ew = adj.pct_change(fill_method=None).mean(axis=1)
    rsp = m["rsp"].pct_change(fill_method=None).reindex(adj.index)
    sel = (adj.index > start) & (adj.index <= censor)
    gap = (ew[sel] - rsp[sel]).dropna()
    by_ind = df.groupby("industry")["crash_return"].agg(["median", "count"])
    by_ind = by_ind[by_ind["count"] >= cc["min_industry"]].sort_values("median")
    vix = m["vix"].dropna()
    spx_r = spx.pct_change().dropna()
    summary = {
        "peak": str(peak.date()),
        "trough": str(trough.date()),
        "recovery": str(rec.date()) if rec is not None else None,
        "peak_level": float(spx.loc[peak]),
        "trough_level": float(spx.loc[trough]),
        "crash_pct": float(spx.loc[trough] / spx.loc[peak] - 1),
        "crash_trading_days": int(len(spx.loc[peak:trough]) - 1),
        "recovery_trading_days": int(len(spx.loc[trough:rec]) - 1) if rec is not None else None,
        "bear_2022_peak": str(b_peak.date()),
        "bear_2022_trough": str(b_trough.date()),
        "bear_2022_pct": float(spx.loc[b_trough] / spx.loc[b_peak] - 1),
        "vix_max": float(vix.max()),
        "vix_max_date": str(vix.idxmax().date()),
        "worst_day": str(spx_r.idxmin().date()),
        "worst_day_return": float(spx_r.min()),
        "days_over_5pct_2020": int((spx_r.loc["2020"].abs() > 0.05).sum()),
        "days_over_5pct_2005_2019": int((spx_r.loc[:"2019"].abs() > 0.05).sum()),
        "stocks": int(len(df)),
        "median_crash_return": float(df["crash_return"].median()),
        "share_recovered_by_censor": float(df["recovered"].mean()),
        "median_recover_days": median_days(df),
        "logrank_chi2": float(chi2),
        "logrank_p": float(pval),
        "ew_vs_rsp_daily_corr": float(ew[sel].corr(rsp[sel])),
        "ew_vs_rsp_tracking_error": float(gap.std() * np.sqrt(252)),
        "ew_vs_rsp_mean_gap_ann": float(gap.mean() * 252),
        "worst_industries": by_ind.head(8)["median"].round(4).to_dict(),
        "best_industries": by_ind.tail(8)["median"].round(4).to_dict(),
    }
    (out / "crash_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"crash: {summary['peak']} to {summary['trough']}, {summary['crash_pct']:.1%}")
    log(f"recovered on {summary['recovery']}, log-rank p = {pval:.3g}")
    return summary
