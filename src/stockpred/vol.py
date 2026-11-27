import warnings
from concurrent.futures import ProcessPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd
from arch import arch_model

from stockpred import lstm
from stockpred.config import folder, log
from stockpred.features import forward_sum, gk_variance, grid, load, rolling_beta
from stockpred.stats import dm_test, model_confidence_set

BASE = [
    "l_rv_d",
    "l_rv_w",
    "l_rv_m",
    "l_sq_w",
    "l_sq_m",
    "l_sq_q",
    "ret_w",
    "ret_m",
    "beta",
    "l_dvol",
    "l_sec_sq_w",
    "l_mkt_rv_w",
    "l_mkt_sq_m",
    "l_vix",
    "vix_term",
    "baa",
    "l_sq_y",
    "gap",
]
COVID = ["l_idemv", "us_case_growth", "world_case_growth", "us_case_level", "stringency"]
SEQ = ["l_gk", "r", "l_sq", "l_vix", "l_mkt_gk"]
MODELS = ["naive", "ewma", "garch", "gjr", "har", "harx", "lgbm", "lgbm_covid", "lstm"]


def safe_log(x, floor):
    return np.log(np.maximum(x, floor))


def daily_inputs(cfg):
    vc = cfg["vol"]
    fl = vc["var_floor"]
    adj = load(cfg, "adj_close")
    o, h, lo, c = (load(cfg, n) for n in ["open", "high", "low", "close"])
    vol = load(cfg, "volume")
    m = load(cfg, "market")
    macro = load(cfg, "macro")
    cov = load(cfg, "covid")
    uni = load(cfg, "universe")
    days = adj.index
    r = np.log(adj).diff()
    gk = gk_variance(o, h, lo, c).where(lambda x: np.isfinite(x))
    r2 = r * r
    spy_r = np.log(m["spy"]).diff().reindex(days)
    spy_gk = gk_variance(m["spy_open"], m["spy_high"], m["spy_low"], m["spy_close"]).reindex(days)
    etf_sq = (np.log(m[cfg["universe"]["sectors"]]).diff() ** 2).rolling(5).mean().reindex(days)
    sec = uni.loc[adj.columns, "sector_etf"]
    sec_sq = pd.DataFrame({t: etf_sq[sec[t]] for t in adj.columns}, index=days)
    stock = {
        "l_rv_d": safe_log(gk, fl),
        "l_rv_w": safe_log(gk.rolling(5).mean(), fl),
        "l_rv_m": safe_log(gk.rolling(22).mean(), fl),
        "l_sq_w": safe_log(r2.rolling(5).mean(), fl),
        "l_sq_m": safe_log(r2.rolling(22).mean(), fl),
        "l_sq_q": safe_log(r2.rolling(63).mean(), fl),
        "ret_w": r.rolling(5).sum(),
        "ret_m": r.rolling(22).sum(),
        "beta": rolling_beta(r, spy_r, 252, 126),
        "l_dvol": np.log((c * vol).rolling(22).mean().replace(0, np.nan)),
        "l_sec_sq_w": safe_log(sec_sq, fl),
        "l_sq_y": safe_log(r2.rolling(252, min_periods=126).mean(), fl),
        "gap": safe_log(r2.rolling(252, min_periods=126).mean(), fl)
        - safe_log(gk.rolling(252, min_periods=126).mean(), fl),
    }
    idemv = macro["infectdisemvtrackd"].reindex(days).rolling(5, min_periods=1).mean()
    market = pd.DataFrame(index=days)
    market["l_mkt_rv_w"] = safe_log(spy_gk.rolling(5).mean(), fl)
    market["l_mkt_sq_m"] = safe_log((spy_r * spy_r).rolling(22).mean(), fl)
    market["l_vix"] = np.log(m["vix"].reindex(days))
    market["vix_term"] = (m["vix"] / m["vix3m"]).reindex(days)
    market["baa"] = macro["baa10y"].reindex(days)
    market["l_idemv"] = np.log1p(idemv)
    for col in ["us_case_growth", "world_case_growth", "us_case_level", "stringency"]:
        market[col] = cov[col].reindex(days)
    seq = {
        "l_gk": safe_log(gk, fl),
        "r": r * 10.0,
        "l_sq": safe_log(r2, fl),
    }
    return {
        "days": days,
        "r": r,
        "r2": r2,
        "gk": gk,
        "stock": stock,
        "market": market,
        "seq": seq,
        "spy_r": spy_r,
        "spy_gk": spy_gk,
    }


def long_frame(inp, pos, cfg):
    days = inp["days"]
    y = forward_sum(inp["r2"], pos, cfg["vol"]["horizon"])
    idx = days[pos[: len(y)]]
    parts = {}
    for name, frame in inp["stock"].items():
        parts[name] = frame.iloc[pos[: len(y)]].stack(future_stack=True)
    parts["y"] = y.stack(future_stack=True)
    df = pd.DataFrame(parts)
    df.index.names = ["date", "ticker"]
    mk = inp["market"].loc[idx]
    df = df.join(mk, on="date")
    r2 = inp["r2"]
    ew = r2.ewm(alpha=1 - cfg["vol"]["ewma_lambda"], adjust=False, ignore_na=True).mean()
    df["f_naive"] = cfg["vol"]["horizon"] * np.exp(df["l_sq_w"])
    df["f_ewma"] = cfg["vol"]["horizon"] * ew.iloc[pos[: len(y)]].stack(future_stack=True)
    return df.reset_index()


def refit_starts(dates, start, every):
    dates = pd.DatetimeIndex(dates)
    first = np.searchsorted(dates, pd.Timestamp(start))
    return list(range(first, len(dates), every))


def garch_one(args):
    x, pos, starts, gc, h, kind = args
    out = np.full(len(pos), np.nan)
    params = None
    for b, s in enumerate(starts):
        e = starts[b + 1] if b + 1 < len(starts) else len(pos)
        p0 = pos[s]
        lo = max(0, p0 - gc["window"] + 1)
        sample = x[lo : p0 + 1]
        sample = sample[~np.isnan(sample)]
        if len(sample) >= gc["min_obs"]:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    am = arch_model(
                        sample,
                        mean="Zero",
                        vol="GARCH",
                        p=1,
                        o=1 if kind == "gjr" else 0,
                        q=1,
                        dist="t",
                        rescale=False,
                    )
                    res = am.fit(disp="off", show_warning=False, options={"maxiter": gc["maxiter"]})
                pr = res.params
                cand = (
                    pr["omega"],
                    pr["alpha[1]"],
                    pr.get("gamma[1]", 0.0),
                    pr["beta[1]"],
                )
                if np.all(np.isfinite(cand)) and cand[0] > 0:
                    params = cand
            except (ValueError, np.linalg.LinAlgError, RuntimeError):
                pass
        if params is None:
            continue
        omega, alpha, gamma, beta = params
        pers = alpha + gamma / 2 + beta
        last = pos[e - 1]
        seg = x[lo : last + 1]
        s2 = np.nanvar(sample) if len(sample) else 1.0
        path = np.empty(len(seg))
        for t in range(len(seg)):
            path[t] = s2
            eps = seg[t]
            if np.isnan(eps):
                continue
            s2 = omega + (alpha + gamma * (eps < 0)) * eps * eps + beta * s2
            path[t] = s2
        for k in range(s, e):
            nxt = path[pos[k] - lo]
            if pers < 0.999:
                vbar = omega / (1 - pers)
                f = sum(vbar + pers**j * (nxt - vbar) for j in range(h))
            else:
                f = h * nxt
            out[k] = f / 1e4
    return out


def garch_all(inp, pos, dates, cfg, kind, columns):
    vc = cfg["vol"]
    gc = vc["garch"]
    starts = refit_starts(dates, cfg["dates"]["eval_start"], gc["refit_weeks"])
    jobs = [
        ((inp["r"][t].to_numpy() * 100.0), pos, starts, gc, vc["horizon"], kind) for t in columns
    ]
    with ProcessPoolExecutor(max_workers=cfg["project"]["workers"]) as ex:
        res = list(ex.map(garch_one, jobs, chunksize=4))
    return pd.DataFrame(np.column_stack(res), index=dates, columns=columns)


def ols_smear(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    return beta, float(np.mean(np.exp(resid)))


def har_all(df, cfg, extra):
    vc = cfg["vol"]
    fl = vc["var_floor"]
    starts_dates = sorted(df["date"].unique())
    starts = refit_starts(starts_dates, cfg["dates"]["eval_start"], vc["har_refit_weeks"])
    edges = [starts_dates[s] for s in starts] + [pd.Timestamp.max]
    cols = ["l_rv_d", "l_rv_w", "l_rv_m"] + extra
    out = pd.Series(np.nan, index=df.index)
    for _, g in df.groupby("ticker"):
        g = g.dropna(subset=cols)
        if g.empty:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy() for c in cols])
        yl = safe_log(g["y"].to_numpy(), fl)
        d = g["date"].to_numpy()
        for a, b in zip(edges[:-1], edges[1:], strict=True):
            train = (d < a) & ~np.isnan(g["y"].to_numpy())
            test = (d >= a) & (d < b)
            if train.sum() < vc["har_min_weeks"] or not test.any():
                continue
            beta, smear = ols_smear(X[train], yl[train])
            out.loc[g.index[test]] = np.exp(X[test] @ beta) * smear
    return out


def lgbm_all(df, cfg, cols, name):
    vc = cfg["vol"]
    params = dict(vc["lgbm"])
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
    dates = sorted(df["date"].unique())
    starts = refit_starts(dates, cfg["dates"]["eval_start"], vc["lgbm_refit_weeks"])
    out = pd.Series(np.nan, index=df.index)
    yl = safe_log(df["y"].to_numpy(), vc["var_floor"])
    has_y = df["y"].notna().to_numpy()
    d = df["date"].to_numpy()
    X = df[cols].to_numpy(dtype=np.float32)
    for k, s in enumerate(starts):
        a = dates[s]
        b = dates[starts[k + 1]] if k + 1 < len(starts) else pd.Timestamp.max
        cut = dates[max(0, s - vc["lgbm_val_weeks"])]
        fit = (d < cut) & has_y
        val = (d >= cut) & (d < a) & has_y
        test = (d >= a) & (d < b)
        if not test.any() or fit.sum() < 1000 or val.sum() < 100:
            continue
        train = lgb.Dataset(X[fit], yl[fit])
        check = lgb.Dataset(X[val], yl[val], reference=train)
        stop = lgb.early_stopping(vc["lgbm_early_stop"], verbose=False)
        booster = lgb.train(params, train, rounds, valid_sets=[check], callbacks=[stop])
        best = booster.best_iteration or rounds
        smear = float(np.mean(np.exp(yl[val] - booster.predict(X[val], num_iteration=best))))
        out[test] = np.exp(booster.predict(X[test], num_iteration=best)) * smear
        log(f"    {name} refit {pd.Timestamp(a).date()}, {best} trees")
    return out


def sequences(inp, df, cfg):
    L = cfg["vol"]["lstm"]["steps"]
    days = inp["days"]
    pos_of = {d: i for i, d in enumerate(days)}
    seq = inp["seq"]
    mkt = pd.DataFrame(
        {
            "l_vix": inp["market"]["l_vix"],
            "l_mkt_gk": safe_log(inp["spy_gk"], cfg["vol"]["var_floor"]),
        }
    )
    cols = list(seq["l_gk"].columns)
    col_of = {t: j for j, t in enumerate(cols)}
    stock_arr = np.stack([seq[k].to_numpy(dtype=np.float32) for k in ["l_gk", "r", "l_sq"]], 2)
    mkt_arr = mkt.to_numpy(dtype=np.float32)
    n = len(df)
    X = np.full((n, L, len(SEQ)), np.nan, dtype=np.float32)
    p = df["date"].map(pos_of).to_numpy()
    j = df["ticker"].map(col_of).to_numpy()
    for k in range(L):
        rows = p - (L - 1) + k
        okr = rows >= 0
        X[okr, k, :3] = stock_arr[rows[okr], j[okr]]
        X[okr, k, 3:] = mkt_arr[rows[okr]]
    good = ~np.isnan(X).any(axis=(1, 2))
    return X, good


def lstm_all(inp, df, cfg):
    vc = cfg["vol"]
    lc = vc["lstm"]
    X, good = sequences(inp, df, cfg)
    dates = sorted(df["date"].unique())
    starts = refit_starts(dates, cfg["dates"]["eval_start"], lc["refit_weeks"])
    edges = [dates[s] for s in starts] + [pd.Timestamp.max]
    out = pd.Series(np.nan, index=df.index)
    d = df["date"].to_numpy()
    yl = safe_log(df["y"].to_numpy(), vc["var_floor"])
    has_y = df["y"].notna().to_numpy()
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        train = np.flatnonzero((d < a) & has_y & good)
        test = np.flatnonzero((d >= a) & (d < b) & good)
        if len(test) == 0 or len(train) < 1000:
            continue
        train = train[-lc["max_train"] :]
        pred, smear = lstm.fit_predict(
            X[train], yl[train], X[test], lc, cfg["project"]["seed"] + len(train)
        )
        out.iloc[test] = np.exp(pred) * smear
        log(f"    lstm refit {pd.Timestamp(a).date()} on {len(train):,} sequences")
    return out


def qlike(y, f):
    ratio = y / f
    return ratio - np.log(ratio) - 1.0


def windows(cfg):
    return {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg["windows"].items()}


def evaluate(df, cfg, names, keys):
    vc = cfg["vol"]
    fl = vc["var_floor"]
    base = df.dropna(subset=["y"] + [f"f_{m}" for m in names]).copy()
    y = np.maximum(base["y"].to_numpy(), fl)
    for mname in names:
        f = np.maximum(base[f"f_{mname}"].to_numpy(), fl)
        base[f"q_{mname}"] = qlike(y, f)
        base[f"b_{mname}"] = np.log(y / f)
    weekly = base.groupby("date")[[f"q_{m}" for m in names]].mean()
    weekly.columns = names
    bias = base.groupby("date")[[f"b_{m}" for m in names]].mean()
    bias.columns = names
    win = windows(cfg)
    rows = []
    for key in keys:
        a, b = win[key]
        w = weekly.loc[a:b]
        if len(w) < 4:
            continue
        mcs = model_confidence_set(
            w, vc["mcs_size"], vc["mcs_reps"], vc["mcs_block"], cfg["project"]["seed"]
        )
        for mname in names:
            t, p = dm_test(w[mname], w[vc["benchmark"]]) if mname != vc["benchmark"] else (0, 1)
            rows.append(
                {
                    "window": key,
                    "model": mname,
                    "weeks": len(w),
                    "qlike": float(w[mname].mean()),
                    "vs_benchmark": float(w[mname].mean() / w[vc["benchmark"]].mean()),
                    "dm_t": float(t),
                    "dm_p": float(p),
                    "mcs_p": float(mcs[mname]),
                    "log_bias": float(bias.loc[a:b, mname].mean()),
                }
            )
    return weekly, bias, pd.DataFrame(rows)


def breakdown(weekly, cfg):
    vc = cfg["vol"]
    win = windows(cfg)
    a, b = win["before"]
    calm = weekly.loc[a:b].median()
    roll = weekly.rolling(vc["roll_weeks"], min_periods=1).mean() / calm
    s, e = win["covid"]
    shock = roll.loc[s:e]
    rows = []
    for m in weekly.columns:
        peak_date = shock[m].loc[: pd.Timestamp("2020-12-31")].idxmax()
        after = shock[m].loc[peak_date:]
        ok = (after < vc["recover_ratio"]).astype(int)
        streak = ok.groupby((ok != ok.shift()).cumsum()).cumsum() * ok
        hit = streak[streak >= vc["recover_streak"]]
        back = hit.index[0] - pd.Timedelta(weeks=vc["recover_streak"] - 1) if len(hit) else None
        rows.append(
            {
                "model": m,
                "calm_median_qlike": float(calm[m]),
                "peak_ratio": float(shock[m].max()),
                "peak_week": str(peak_date.date()),
                "back_to_normal": str(back.date()) if back is not None else None,
                "weeks_to_recover": int((back - peak_date).days // 7) if back is not None else None,
            }
        )
    return roll, pd.DataFrame(rows)


def spy_forecasts(inp, cfg, pos):
    vc = cfg["vol"]
    days = inp["days"]
    r = inp["spy_r"].to_frame("SPY")
    y = forward_sum(r * r, pos, vc["horizon"])
    dates = y.index
    out = pd.DataFrame(index=dates)
    out["y"] = y["SPY"]
    r2 = r["SPY"] ** 2
    out["naive"] = vc["horizon"] * r2.rolling(5).mean().reindex(dates)
    ew = r2.ewm(alpha=1 - vc["ewma_lambda"], adjust=False, ignore_na=True).mean()
    out["ewma"] = vc["horizon"] * ew.reindex(dates)
    gc = vc["garch"]
    starts = refit_starts(dates, cfg["dates"]["eval_start"], gc["refit_weeks"])
    x = r["SPY"].to_numpy() * 100.0
    p = pos[: len(dates)]
    out["garch"] = garch_one((x, p, starts, gc, vc["horizon"], "garch"))
    out["gjr"] = garch_one((x, p, starts, gc, vc["horizon"], "gjr"))
    out["vix_implied"] = (inp["market"]["l_vix"].reindex(dates).pipe(np.exp) / 100.0) ** 2 * (
        vc["horizon"] / 252.0
    )
    out.index = days[p]
    return out


def run(cfg):
    out = folder(cfg, "results")
    vc = cfg["vol"]
    log("building volatility features")
    inp = daily_inputs(cfg)
    pos = grid(inp["days"], cfg["dates"]["train_start"], vc["horizon"])
    df = long_frame(inp, pos, cfg)
    dates = inp["days"][pos[: df["date"].nunique()]]
    cols = list(inp["r"].columns)
    for kind in ["garch", "gjr"]:
        log(f"  fitting {kind} per stock")
        g = garch_all(inp, pos[: len(dates)], dates, cfg, kind, cols)
        df[f"f_{kind}"] = (
            g.stack(future_stack=True)
            .reindex(pd.MultiIndex.from_frame(df[["date", "ticker"]]))
            .to_numpy()
        )
    log("  fitting HAR per stock")
    df["f_har"] = har_all(df, cfg, [])
    df["f_harx"] = har_all(df, cfg, ["l_vix", "l_idemv"])
    log("  training LightGBM")
    df["f_lgbm"] = lgbm_all(df, cfg, BASE, "lgbm")
    df["f_lgbm_covid"] = lgbm_all(df, cfg, BASE + COVID, "lgbm_covid")
    log("  training the LSTM")
    df["f_lstm"] = lstm_all(inp, df, cfg)
    keep = ["date", "ticker", "y"] + [f"f_{m}" for m in MODELS]
    df[keep].to_parquet(out / "vol_forecasts.parquet")
    spy_forecasts(inp, cfg, pos).to_parquet(out / "vol_spy.parquet")
    report(cfg, dev=True)


def report(cfg, dev=True):
    out = folder(cfg, "results")
    df = pd.read_parquet(out / "vol_forecasts.parquet")
    end = pd.Timestamp(cfg["dates"]["covid_end"])
    if dev:
        df = df[df["date"] <= end]
        keys = cfg["vol"]["dev_windows"]
        tag = "dev"
    else:
        keys = cfg["vol"]["holdout_windows"]
        tag = "holdout"
    weekly, bias, table = evaluate(df, cfg, MODELS, keys)
    weekly.to_parquet(out / f"vol_weekly_{tag}.parquet")
    bias.to_parquet(out / f"vol_bias_{tag}.parquet")
    table.to_csv(out / f"vol_scores_{tag}.csv", index=False)
    if dev:
        roll, brk = breakdown(weekly, cfg)
        roll.to_parquet(out / "vol_roll_dev.parquet")
        brk.to_csv(out / "vol_breakdown.csv", index=False)
    log(f"volatility scores ({tag}) written")
    return table
