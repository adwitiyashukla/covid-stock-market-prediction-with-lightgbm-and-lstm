import json
import math

import numpy as np
import pandas as pd

from stockpred.config import folder, log
from stockpred.features import load

SPACE = """---
title: covid-stock-market-prediction-with-lightgbm-and-lstm
emoji: \U0001f4c9
colorFrom: gray
colorTo: red
sdk: static
pinned: false
---

Interactive results for a study of how the COVID crash hit the US stock market and how well
different models could predict volatility, returns and stress through it.
"""


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        v = float(x)
        if not math.isfinite(v):
            return None
        return float(f"{v:.5g}")
    if isinstance(x, (pd.Timestamp,)):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), separators=(",", ":")), encoding="utf-8")


def dates(index):
    return [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(index)]


def records(df):
    return [clean(r) for r in df.to_dict(orient="records")]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def overview(cfg, res):
    reg = pd.read_parquet(res / "regimes_daily.parquet")
    spx_r = reg["spx"].pct_change()
    return {
        "dates": dates(reg.index),
        "ret": spx_r.round(5).tolist(),
        "state": reg["state"].astype(int).tolist(),
        "vix": reg["vix"].round(2).tolist(),
        "spx": reg["spx"].round(2).tolist(),
        "p_stress": reg["p2"].round(3).tolist(),
        "crash": read_json(res / "crash_summary.json"),
        "regimes": read_json(res / "regimes_summary.json"),
        "phases": {
            "covid_start": str(cfg["dates"]["covid_start"]),
            "covid_end": str(cfg["dates"]["covid_end"]),
        },
    }


def regimes(res):
    reg = pd.read_parquet(res / "regimes_daily.parquet")
    weekly = reg.resample("W-FRI").last().dropna(subset=["spx"])
    states = pd.read_csv(res / "regimes_states.csv")
    return {
        "dates": dates(weekly.index),
        "p": [weekly[f"p{s}"].round(3).tolist() for s in range(len(states))],
        "ms_crisis": weekly["ms_crisis"].round(3).tolist(),
        "avg_corr": weekly["avg_corr"].round(4).tolist(),
        "pc1_share": weekly["pc1_share"].round(4).tolist(),
        "dispersion": weekly["dispersion"].round(5).tolist(),
        "states": records(states),
        "summary": read_json(res / "regimes_summary.json"),
    }


def events(cfg, res):
    groups = pd.read_csv(res / "events_groups.csv")
    market = pd.read_csv(res / "events_market.csv")
    etfs = pd.read_csv(res / "events_etfs.csv")
    stocks = pd.read_parquet(res / "events_stocks.parquet")
    out = []
    for item in cfg["events"]:
        name = item["name"]
        g = groups[(groups["event"] == name) & (groups["window"] == "car_0_1")]
        st = stocks[stocks["event"] == name].dropna(subset=["car_0_1"])
        st = st.sort_values("car_0_1")
        mk = market[market["event"] == name].iloc[0]
        out.append(
            {
                "name": name,
                "date": mk["date"][:10],
                "market": clean(mk.drop(["event", "date"]).to_dict()),
                "groups": records(g.drop(columns=["event", "window"])),
                "etfs": records(etfs[etfs["event"] == name].drop(columns=["event"])),
                "worst": records(st.head(8)[["ticker", "sector", "car_0_1"]]),
                "best": records(st.tail(8)[["ticker", "sector", "car_0_1"]].iloc[::-1]),
            }
        )
    return {"events": out}


def crash(res):
    df = pd.read_parquet(res / "crash_stocks.parquet")
    cols = ["crash_return", "rebound_return", "covid_total", "bear_2022", "max_drawdown_2020"]
    by = df.groupby("sector")[cols].median()
    by["stocks"] = df.groupby("sector").size()
    by["recovered_share"] = df.groupby("sector")["recovered"].mean()
    reg = pd.read_csv(res / "crash_regression.csv")
    km = pd.read_csv(res / "crash_survival.csv")
    curves = {g: k["not_recovered"].round(4).tolist() for g, k in km.groupby("group")}
    return {
        "sectors": records(by.reset_index()),
        "regression": records(reg[reg["term"] != "Intercept"]),
        "km_days": sorted(km["day"].unique().tolist()),
        "km": curves,
        "summary": read_json(res / "crash_summary.json"),
    }


def vol(res):
    weekly = pd.read_parquet(res / "vol_weekly_dev.parquet")
    hold = res / "vol_weekly_holdout.parquet"
    if hold.exists():
        weekly = pd.concat([weekly, pd.read_parquet(hold)])
        weekly = weekly[~weekly.index.duplicated(keep="last")].sort_index()
    roll = pd.read_parquet(res / "vol_roll_dev.parquet")
    spy = pd.read_parquet(res / "vol_spy.parquet").dropna(subset=["y"])
    ann = np.sqrt(spy * (252 / 5))
    out = {
        "weekly_dates": dates(weekly.index),
        "weekly": {m: weekly[m].round(4).tolist() for m in weekly.columns},
        "roll_dates": dates(roll.index),
        "roll": {m: roll[m].round(3).tolist() for m in roll.columns},
        "scores_dev": records(pd.read_csv(res / "vol_scores_dev.csv")),
        "breakdown": records(pd.read_csv(res / "vol_breakdown.csv")),
        "spy_dates": dates(ann.index),
        "spy": {c: ann[c].round(4).tolist() for c in ann.columns},
    }
    if (res / "vol_scores_holdout.csv").exists():
        out["scores_holdout"] = records(pd.read_csv(res / "vol_scores_holdout.csv"))
    return out


def rank(res):
    weekly = pd.read_parquet(res / "rank_weekly.parquet")
    nets = [c for c in weekly.columns if c.endswith("_net")]
    wealth = (1 + weekly[nets].fillna(0)).cumprod()
    out = {
        "dates": dates(weekly.index),
        "wealth": {c[:-4]: wealth[c].round(4).tolist() for c in nets},
        "ic": {c[:-3]: weekly[c].round(4).tolist() for c in weekly.columns if c.endswith("_ic")},
        "scores_dev": records(pd.read_csv(res / "rank_scores_dev.csv")),
        "alpha_dev": records(pd.read_csv(res / "rank_alpha_dev.csv")),
        "summary": read_json(res / "rank_summary.json"),
    }
    if (res / "rank_scores_holdout.csv").exists():
        out["scores_holdout"] = records(pd.read_csv(res / "rank_scores_holdout.csv"))
        out["alpha_holdout"] = records(pd.read_csv(res / "rank_alpha_holdout.csv"))
    return out


def warn(res):
    d = pd.read_parquet(res / "warn_daily.parquet").dropna(subset=["p_logit"])
    out = {
        "dates": dates(d.index),
        "vix": d["vix"].round(2).tolist(),
        "starts": dates(d.index[d["episode_start"]]),
        "p": {m: d[f"p_{m}"].round(4).tolist() for m in ["naive", "logit", "lgbm"]},
        "alarm": {m: d[f"alarm_{m}"].astype(int).tolist() for m in ["naive", "logit", "lgbm"]},
        "scores_dev": records(pd.read_csv(res / "warn_scores_dev.csv")),
        "summary_dev": read_json(res / "warn_summary_dev.json"),
    }
    if (res / "warn_episodes_dev.csv").exists():
        out["episodes_dev"] = records(pd.read_csv(res / "warn_episodes_dev.csv"))
    if (res / "warn_scores_holdout.csv").exists():
        out["scores_holdout"] = records(pd.read_csv(res / "warn_scores_holdout.csv"))
        out["summary_holdout"] = read_json(res / "warn_summary_holdout.json")
    if (res / "warn_episodes_holdout.csv").exists():
        out["episodes_holdout"] = records(pd.read_csv(res / "warn_episodes_holdout.csv"))
    return out


def stocks(cfg, res, site):
    adj = load(cfg, "adj_close")
    m = load(cfg, "market")
    crash_df = pd.read_parquet(res / "crash_stocks.parquet")
    fc = pd.read_parquet(res / "vol_forecasts.parquet")
    scores = pd.read_parquet(res / "rank_scores.parquet")
    ev = pd.read_parquet(res / "events_stocks.parquet")
    start = pd.Timestamp(cfg["dates"]["eval_start"])
    base_day = pd.Timestamp(cfg["dates"]["universe"])
    wk = adj.loc[start:].resample("W-FRI").last()
    spy = m["spy"].reindex(adj.index).loc[start:].resample("W-FRI").last()
    base = adj.loc[:base_day].iloc[-1]
    spy_base = m["spy"].loc[:base_day].iloc[-1]
    fc = fc[fc["date"] >= start].copy()
    shown = ["har", "garch", "lgbm", "lstm"]
    for c in ["y"] + [f"f_{s}" for s in shown]:
        fc[c] = np.sqrt(fc[c] * (252 / cfg["vol"]["horizon"]))
    scores = scores[scores["date"] >= start].copy()
    scores["pct"] = scores.groupby("date")["lgbm"].rank(pct=True)
    index = []
    for t in adj.columns:
        if t not in crash_df.index:
            continue
        row = crash_df.loc[t]
        info = {
            "ticker": t,
            "name": row["name"],
            "sector": row["sector"],
            "industry": row["industry"],
            "crash": row["crash_return"],
            "rebound": row["rebound_return"],
            "total": row["covid_total"],
            "recover_days": row["recover_days"] if row["recovered"] == 1 else None,
        }
        index.append(clean(info))
        f = fc[fc["ticker"] == t]
        sc = scores[scores["ticker"] == t]
        e = ev[ev["ticker"] == t]
        traits = ["beta", "vol", "momentum", "market_cap", "cash_to_assets"]
        traits += ["liabilities_to_assets", "roa"]
        detail = dict(info)
        detail.update(
            {
                "price_dates": dates(wk.index),
                "price": (wk[t] / base[t] * 100).round(2).tolist(),
                "spy": (spy / spy_base * 100).round(2).tolist(),
                "vol_dates": dates(f["date"]),
                "vol": {c: f[c].round(4).tolist() for c in ["y"] + [f"f_{s}" for s in shown]},
                "rank_dates": dates(sc["date"]),
                "rank": sc["pct"].round(3).tolist(),
                "traits": {k: row[k] for k in traits},
                "events": records(e[["event", "car_0_1", "beta"]]),
            }
        )
        write(site / "stocks" / f"{t}.json", detail)
    write(site / "stocks" / "index.json", {"stocks": index})
    return len(index)


def run(cfg):
    res = folder(cfg, "results")
    site = folder(cfg, "site")
    write(site / "overview.json", overview(cfg, res))
    write(site / "regimes.json", regimes(res))
    write(site / "events.json", events(cfg, res))
    write(site / "crash.json", crash(res))
    write(site / "vol.json", vol(res))
    write(site / "rank.json", rank(res))
    write(site / "warn.json", warn(res))
    n = stocks(cfg, res, site)
    (site.parent / "README.md").write_text(SPACE, encoding="utf-8")
    log(f"site data written for {n} stocks")
