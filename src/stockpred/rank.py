import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import Ridge

from stockpred.config import folder, log
from stockpred.features import grid, load, rolling_beta
from stockpred.stats import max_drawdown, nw_t, sharpe

STOCK = [
    "r_w",
    "r_m",
    "r_q",
    "r_h",
    "mom",
    "vol_m",
    "vol_q",
    "ivol",
    "beta",
    "maxr",
    "dist_high",
    "dvol_shock",
    "amihud",
    "sec_rel",
]
MARKET = ["l_vix", "vix_term", "mkt_r_m"]
COVID_STOCK = ["covid_beta"]
COVID_MARKET = ["l_idemv", "us_case_growth", "stringency"]
MODELS = ["mom", "rev", "ridge", "lgbm", "lgbm_covid"]


def stock_features(cfg):
    adj = load(cfg, "adj_close")
    close = load(cfg, "close")
    vol = load(cfg, "volume")
    m = load(cfg, "market")
    macro = load(cfg, "macro")
    uni = load(cfg, "universe")
    days = adj.index
    r = np.log(adj).diff()
    spy = np.log(m["spy"]).diff().reindex(days)
    dv = (close * vol).replace(0, np.nan)
    f = {}
    f["r_w"] = r.rolling(5).sum()
    f["r_m"] = r.rolling(21).sum()
    f["r_q"] = r.rolling(63).sum()
    f["r_h"] = r.rolling(126).sum()
    f["mom"] = np.log(adj.shift(21) / adj.shift(252))
    f["vol_m"] = r.rolling(21).std()
    f["vol_q"] = r.rolling(63).std()
    beta_q = rolling_beta(r, spy, 63, 40)
    var_m = spy.rolling(63, min_periods=40).var()
    f["ivol"] = np.sqrt((f["vol_q"] ** 2 - beta_q.pow(2).mul(var_m, axis=0)).clip(lower=0))
    f["beta"] = rolling_beta(r, spy, 252, 126)
    f["maxr"] = r.rolling(21).max()
    f["dist_high"] = np.log(adj / adj.rolling(252, min_periods=126).max())
    f["dvol_shock"] = np.log(dv.rolling(5).mean() / dv.rolling(63).mean())
    f["amihud"] = np.log((r.abs() / dv).rolling(21).mean() * 1e9 + 1e-12)
    sector = uni.loc[adj.columns, "sector"]
    med = f["r_m"].T.groupby(sector.to_numpy()).transform("median").T
    f["sec_rel"] = f["r_m"] - med
    idemv = np.log1p(macro["infectdisemvtrackd"].reindex(days).rolling(5, min_periods=1).mean())
    f["covid_beta"] = rolling_beta(r, idemv.diff(), 63, 40)
    market = pd.DataFrame(index=days)
    market["l_vix"] = np.log(m["vix"].reindex(days))
    market["vix_term"] = (m["vix"] / m["vix3m"]).reindex(days)
    market["mkt_r_m"] = spy.rolling(21).sum()
    market["l_idemv"] = idemv
    cov = load(cfg, "covid")
    market["us_case_growth"] = cov["us_case_growth"].reindex(days)
    market["stringency"] = cov["stringency"].reindex(days)
    return adj, r, f, market


def build(cfg):
    rc = cfg["rank"]
    adj, r, f, market = stock_features(cfg)
    days = adj.index
    pos = grid(days, cfg["dates"]["train_start"], rc["horizon"])
    pos = pos[pos + rc["horizon"] < len(days)]
    idx = days[pos]
    fwd = adj.shift(-rc["horizon"]) / adj - 1
    parts = {}
    for name, frame in f.items():
        x = frame.iloc[pos]
        parts[name] = (x.rank(axis=1, pct=True) - 0.5).stack(future_stack=True)
    fr = fwd.iloc[pos]
    parts["fwd"] = fr.stack(future_stack=True)
    excess = fr.sub(fr.mean(axis=1), axis=0)
    parts["target"] = (excess.rank(axis=1, pct=True) - 0.5).stack(future_stack=True)
    df = pd.DataFrame(parts)
    df.index.names = ["date", "ticker"]
    df = df.join(market.loc[idx], on="date").reset_index()
    df = df.dropna(subset=["fwd", "mom", "r_w", "vol_q"])
    return df, r, adj


def fit_scores(df, cfg):
    rc = cfg["rank"]
    dates = np.array(sorted(df["date"].unique()))
    first = np.searchsorted(dates, pd.Timestamp(cfg["dates"]["eval_start"]))
    starts = list(range(first, len(dates), rc["refit_weeks"]))
    edges = [dates[s] for s in starts] + [pd.Timestamp.max]
    d = df["date"].to_numpy()
    scores = pd.DataFrame(index=df.index)
    scores["mom"] = df["mom"]
    scores["rev"] = -df["r_w"]
    sets = {
        "ridge": STOCK,
        "lgbm": STOCK + MARKET,
        "lgbm_covid": STOCK + MARKET + COVID_STOCK + COVID_MARKET,
    }
    params = dict(rc["lgbm"])
    rounds = params.pop("rounds")
    params.update(
        {
            "objective": "regression",
            "verbose": -1,
            "seed": cfg["project"]["seed"],
            "deterministic": True,
            "num_threads": cfg["project"]["workers"],
        }
    )
    for name in ["ridge", "lgbm", "lgbm_covid"]:
        scores[name] = np.nan
    y = df["target"].to_numpy()
    mats = {name: df[cols].to_numpy(dtype=np.float32) for name, cols in sets.items()}
    for k, s in enumerate(starts):
        a = dates[s]
        b = edges[k + 1]
        train = d < a
        test = (d >= a) & (d < b)
        if not test.any():
            continue
        cut = dates[max(0, s - rc["val_weeks"])]
        fit, val = d < cut, (d >= cut) & (d < a)
        trees = []
        for name, X in mats.items():
            if name == "ridge":
                model = Ridge(alpha=rc["ridge_alpha"]).fit(np.nan_to_num(X[train]), y[train])
                scores.loc[test, name] = model.predict(np.nan_to_num(X[test]))
                continue
            ds = lgb.Dataset(X[fit], y[fit])
            check = lgb.Dataset(X[val], y[val], reference=ds)
            stop = lgb.early_stopping(rc["early_stop"], verbose=False)
            booster = lgb.train(params, ds, rounds, valid_sets=[check], callbacks=[stop])
            best = booster.best_iteration or rounds
            scores.loc[test, name] = booster.predict(X[test], num_iteration=best)
            trees.append(best)
        log(f"    ranking refit {pd.Timestamp(a).date()}, trees {trees}")
    return scores


def portfolios(df, scores, r, adj, cfg):
    rc = cfg["rank"]
    h = rc["horizon"]
    days = adj.index
    simple = adj.pct_change(fill_method=None)
    weekly_rows, daily = [], {m: pd.Series(0.0, index=days) for m in MODELS}
    held = {m: pd.Series(np.nan, index=days) for m in MODELS}
    prev = {m: (set(), set()) for m in MODELS}
    start = pd.Timestamp(cfg["dates"]["eval_start"])
    frame = df[["date", "ticker", "fwd"]].join(scores)
    for d, g in frame[frame["date"] >= start].groupby("date"):
        k = days.get_loc(d)
        span = days[k + 1 : k + 1 + h]
        row = {"date": d}
        for mname in MODELS:
            s = g.dropna(subset=[mname])
            if len(s) < rc["min_stocks"]:
                continue
            q = max(int(len(s) * rc["quantile"]), 1)
            order = s.sort_values(mname)
            short = set(order["ticker"].iloc[:q])
            long = set(order["ticker"].iloc[-q:])
            gross = order["fwd"].iloc[-q:].mean() - order["fwd"].iloc[:q].mean()
            pl, ps = prev[mname]
            traded = 2 * (len(long - pl) / q + len(short - ps) / q) if pl else 2.0
            cost = rc["cost_bps"] / 1e4 * traded
            prev[mname] = (long, short)
            ic = s[mname].rank().corr(s["fwd"].rank())
            row[f"{mname}_ic"] = ic
            row[f"{mname}_gross"] = gross
            row[f"{mname}_net"] = gross - cost
            row[f"{mname}_turnover"] = traded / 4
            seg = simple.loc[span]
            dl = seg[list(long)].mean(axis=1) - seg[list(short)].mean(axis=1)
            daily[mname].loc[span] = dl.to_numpy()
            held[mname].loc[span] = 1
        weekly_rows.append(row)
    weekly = pd.DataFrame(weekly_rows).set_index("date")
    dly = pd.DataFrame(daily).where(pd.DataFrame(held).notna())
    return weekly, dly


def factor_weekly(cfg, weekly_dates, days, h):
    fac = load(cfg, "factors")
    out = []
    for d in weekly_dates:
        k = days.get_loc(d)
        span = days[k + 1 : k + 1 + h]
        seg = fac.reindex(span).dropna()
        out.append((1 + seg).prod() - 1)
    return pd.DataFrame(out, index=weekly_dates)


def alpha_table(weekly, fw, cfg, keys):
    rows = []
    cols = ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"]
    win = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg["windows"].items()}
    for key in keys:
        a, b = win[key]
        for mname in MODELS:
            y = weekly.loc[a:b, f"{mname}_net"]
            X = sm.add_constant(fw.loc[y.index, cols])
            ok = y.notna() & X.notna().all(axis=1)
            if ok.sum() < 20:
                continue
            fit = sm.OLS(y[ok], X[ok]).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
            row = {"window": key, "model": mname, "alpha_ann": fit.params["const"] * 52}
            row["alpha_t"] = fit.tvalues["const"]
            for c in cols:
                row[f"b_{c}"] = fit.params[c]
            rows.append(row)
    return pd.DataFrame(rows)


def score_table(weekly, cfg, keys):
    win = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg["windows"].items()}
    rows = []
    for key in keys:
        a, b = win[key]
        w = weekly.loc[a:b]
        if len(w) < 4:
            continue
        for mname in MODELS:
            ic = w[f"{mname}_ic"]
            net = w[f"{mname}_net"]
            rows.append(
                {
                    "window": key,
                    "model": mname,
                    "weeks": int(ic.notna().sum()),
                    "mean_ic": float(ic.mean()),
                    "ic_t": float(nw_t(ic.to_numpy())),
                    "ic_hit": float((ic > 0).mean()),
                    "gross_ann": float(w[f"{mname}_gross"].mean() * 52),
                    "net_ann": float(net.mean() * 52),
                    "net_sharpe": sharpe(net, 52),
                    "max_drawdown": max_drawdown(net),
                    "turnover": float(w[f"{mname}_turnover"].mean()),
                }
            )
        for a_m, b_m in [("lgbm", "ridge"), ("lgbm_covid", "lgbm"), ("lgbm", "mom")]:
            diff = (w[f"{a_m}_ic"] - w[f"{b_m}_ic"]).to_numpy()
            rows.append(
                {
                    "window": key,
                    "model": f"{a_m} minus {b_m}",
                    "weeks": int(np.isfinite(diff).sum()),
                    "mean_ic": float(np.nanmean(diff)),
                    "ic_t": float(nw_t(diff)),
                }
            )
    return pd.DataFrame(rows)


def run(cfg):
    out = folder(cfg, "results")
    log("building ranking features")
    df, r, adj = build(cfg)
    log(f"  {len(df):,} stock weeks")
    scores = fit_scores(df, cfg)
    keep = df[["date", "ticker", "fwd", "target"]].join(scores)
    keep.to_parquet(out / "rank_scores.parquet")
    weekly, daily = portfolios(df, scores, r, adj, cfg)
    weekly.to_parquet(out / "rank_weekly.parquet")
    daily.to_parquet(out / "rank_daily.parquet")
    fw = factor_weekly(cfg, weekly.index, adj.index, cfg["rank"]["horizon"])
    fw.to_parquet(out / "rank_factor_weekly.parquet")
    report(cfg, dev=True)


def report(cfg, dev=True):
    out = folder(cfg, "results")
    rc = cfg["rank"]
    weekly = pd.read_parquet(out / "rank_weekly.parquet")
    daily = pd.read_parquet(out / "rank_daily.parquet")
    fw = pd.read_parquet(out / "rank_factor_weekly.parquet")
    end = pd.Timestamp(cfg["dates"]["covid_end"])
    if dev:
        weekly = weekly.loc[:end]
        keys, tag = rc["dev_windows"], "dev"
    else:
        keys, tag = rc["holdout_windows"], "holdout"
    score_table(weekly, cfg, keys).to_csv(out / f"rank_scores_{tag}.csv", index=False)
    alpha_table(weekly, fw, cfg, keys).to_csv(out / f"rank_alpha_{tag}.csv", index=False)
    if dev:
        fac = load(cfg, "factors")
        day = pd.Timestamp(rc["vaccine_day"])
        umd = fac["mom"]
        summary = {
            "vaccine_day": str(day.date()),
            "umd_return": float(umd.loc[day]),
            "umd_rank_since": str(umd.index.min().date()),
            "umd_worse_days_share": float((umd < umd.loc[day]).mean()),
            "umd_days_worse": int((umd < umd.loc[day]).sum()),
            "ls_returns": {m: float(daily.loc[day, m]) for m in MODELS},
        }
        (out / "rank_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"ranking scores ({tag}) written")
