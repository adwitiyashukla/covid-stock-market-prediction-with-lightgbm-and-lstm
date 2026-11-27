import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from stockpred.config import folder, log
from stockpred.features import load

FEATURES = [
    "l_vix",
    "vix_chg5",
    "vix_term",
    "spy_rv21",
    "spy_dd",
    "spy_r5",
    "spy_r21",
    "baa",
    "baa_chg21",
    "term",
    "d10_chg21",
    "stlfsi",
    "nfci",
    "l_epu",
    "l_idemv",
    "idemv_chg",
    "us_case_growth",
    "world_case_growth",
]
MODELS = ["naive", "logit", "lgbm"]


def frame(cfg):
    wc = cfg["warn"]
    m = load(cfg, "market")
    macro = load(cfg, "macro")
    cov = load(cfg, "covid")
    days = m.index
    vix = m["vix"]
    spy = np.log(m["spy"])
    r = spy.diff()
    f = pd.DataFrame(index=days)
    f["vix"] = vix
    f["l_vix"] = np.log(vix)
    f["vix_chg5"] = f["l_vix"].diff(5)
    f["vix_term"] = vix / m["vix3m"]
    f["spy_rv21"] = r.rolling(21).std() * np.sqrt(252)
    f["spy_dd"] = spy - spy.rolling(252, min_periods=126).max()
    f["spy_r5"] = spy.diff(5)
    f["spy_r21"] = spy.diff(21)
    f["baa"] = macro["baa10y"]
    f["baa_chg21"] = macro["baa10y"].diff(21)
    f["term"] = macro["dgs10"] - macro["dgs3mo"]
    f["d10_chg21"] = macro["dgs10"].diff(21)
    f["stlfsi"] = macro["stlfsi4"]
    f["nfci"] = macro["nfci"]
    f["l_epu"] = np.log(macro["usepuindxd"].rolling(5, min_periods=1).mean())
    f["l_idemv"] = np.log1p(macro["infectdisemvtrackd"].rolling(5, min_periods=1).mean())
    f["idemv_chg"] = f["l_idemv"].diff(21)
    f["us_case_growth"] = cov["us_case_growth"]
    f["world_case_growth"] = cov["world_case_growth"]
    stress = (vix >= wc["vix_threshold"]).to_numpy()
    start = np.zeros(len(days), dtype=bool)
    calm = 0
    for i, s in enumerate(stress):
        if s and calm >= wc["calm_days"]:
            start[i] = True
        calm = 0 if s else calm + 1
    f["stress"] = stress
    f["episode_start"] = start
    ahead = np.zeros(len(days), dtype=bool)
    idx = np.flatnonzero(start)
    for k in idx:
        ahead[max(0, k - wc["horizon"]) : k] = True
    f["y"] = ahead.astype(int)
    known = np.arange(len(days)) + wc["horizon"] < len(days)
    f.loc[~known, "y"] = np.nan
    return f


def fit_predict(f, cfg):
    wc = cfg["warn"]
    days = f.index
    usable = f[FEATURES].notna().all(axis=1) & ~f["stress"]
    X_all = f[FEATURES].to_numpy(dtype=np.float64)
    y_all = f["y"].to_numpy()
    first = days.searchsorted(pd.Timestamp(cfg["dates"]["eval_start"]))
    starts = list(range(first, len(days), wc["refit_days"]))
    probs = {m: np.full(len(days), np.nan) for m in MODELS}
    cuts = {m: np.full(len(days), np.nan) for m in MODELS}
    params = dict(wc["lgbm"])
    rounds = params.pop("rounds")
    params.update(
        {
            "objective": "binary",
            "verbose": -1,
            "seed": cfg["project"]["seed"],
            "deterministic": True,
            "num_threads": cfg["project"]["workers"],
        }
    )
    for b, s in enumerate(starts):
        e = starts[b + 1] if b + 1 < len(starts) else len(days)
        train = np.zeros(len(days), dtype=bool)
        train[: max(s - wc["horizon"], 0)] = True
        train &= usable.to_numpy() & ~np.isnan(y_all)
        test = np.zeros(len(days), dtype=bool)
        test[s:e] = True
        test &= f[FEATURES].notna().all(axis=1).to_numpy()
        if train.sum() < wc["min_train_days"] or y_all[train].sum() < 5 or not test.any():
            continue
        mu = X_all[train].mean(axis=0)
        sd = X_all[train].std(axis=0) + 1e-9
        Z = (X_all - mu) / sd
        sets = {"naive": [FEATURES.index("l_vix")], "logit": list(range(len(FEATURES)))}
        for name, cols in sets.items():
            clf = LogisticRegression(C=wc["logit_c"], max_iter=2000)
            clf.fit(Z[train][:, cols], y_all[train])
            p_tr = clf.predict_proba(Z[train][:, cols])[:, 1]
            probs[name][test] = clf.predict_proba(Z[test][:, cols])[:, 1]
            cuts[name][test] = np.quantile(p_tr, 1 - wc["alarm_rate"])
        ds = lgb.Dataset(X_all[train].astype(np.float32), y_all[train])
        booster = lgb.train(params, ds, num_boost_round=rounds)
        p_tr = booster.predict(X_all[train].astype(np.float32))
        probs["lgbm"][test] = booster.predict(X_all[test].astype(np.float32))
        cuts["lgbm"][test] = np.quantile(p_tr, 1 - wc["alarm_rate"])
    out = f[["vix", "stress", "episode_start", "y"]].copy()
    for m in MODELS:
        out[f"p_{m}"] = probs[m]
        out[f"alarm_{m}"] = probs[m] >= cuts[m]
    return out


def episodes(daily, a, b, horizon):
    rows = []
    days = daily.index
    for k in np.flatnonzero(daily["episode_start"].to_numpy()):
        d = days[k]
        if not a <= d <= b:
            continue
        row = {"episode_start": str(d.date()), "vix": float(daily["vix"].iloc[k])}
        lo = max(0, k - horizon)
        for m in MODELS:
            alarms = daily[f"alarm_{m}"].iloc[lo:k].to_numpy()
            hit = np.flatnonzero(alarms)
            row[f"{m}_warned"] = bool(len(hit))
            row[f"{m}_lead_days"] = int(k - (lo + hit[0])) if len(hit) else 0
        rows.append(row)
    return pd.DataFrame(rows)


def scores(daily, a, b, key):
    sub = daily.loc[a:b]
    sub = sub[~sub["stress"] & sub["y"].notna()]
    rows = []
    for m in MODELS:
        s = sub.dropna(subset=[f"p_{m}"])
        y = s["y"].to_numpy().astype(int)
        p = s[f"p_{m}"].to_numpy()
        alarm = s[f"alarm_{m}"].to_numpy()
        two = len(np.unique(y)) == 2
        rows.append(
            {
                "window": key,
                "model": m,
                "days": int(len(s)),
                "base_rate": float(y.mean()) if len(y) else np.nan,
                "roc_auc": float(roc_auc_score(y, p)) if two else np.nan,
                "pr_auc": float(average_precision_score(y, p)) if two else np.nan,
                "brier": float(brier_score_loss(y, p)) if len(y) else np.nan,
                "alarm_share": float(alarm.mean()) if len(alarm) else np.nan,
                "false_alarm_share": float((alarm & (y == 0)).sum() / max(alarm.sum(), 1)),
            }
        )
    return rows


def alarm_days(daily, a, b):
    sub = daily.loc[a:b]
    out = {}
    for m in MODELS:
        hit = sub.index[sub[f"alarm_{m}"].fillna(False).astype(bool)]
        out[m] = [str(d.date()) for d in hit]
    return out


def run(cfg):
    out = folder(cfg, "results")
    log("building early warning data")
    f = frame(cfg)
    daily = fit_predict(f, cfg)
    daily.to_parquet(out / "warn_daily.parquet")
    report(cfg, dev=True)


def report(cfg, dev=True):
    out = folder(cfg, "results")
    wc = cfg["warn"]
    daily = pd.read_parquet(out / "warn_daily.parquet")
    win = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg["windows"].items()}
    keys = wc["dev_windows"] if dev else wc["holdout_windows"]
    tag = "dev" if dev else "holdout"
    end = pd.Timestamp(cfg["dates"]["covid_end"])
    if dev:
        daily = daily.loc[:end]
    rows, eps = [], []
    for key in keys:
        a, b = win[key]
        rows += scores(daily, a, b, key)
        e = episodes(daily, a, b, wc["horizon"])
        if len(e):
            e.insert(0, "window", key)
            eps.append(e)
    pd.DataFrame(rows).to_csv(out / f"warn_scores_{tag}.csv", index=False)
    if eps:
        pd.concat(eps).to_csv(out / f"warn_episodes_{tag}.csv", index=False)
    a, b = (pd.Timestamp(x) for x in wc[f"{tag}_focus"])
    days = alarm_days(daily, a, b)
    summary = {
        "focus": [str(a.date()), str(b.date())],
        "first_alarm": {m: (v[0] if v else None) for m, v in days.items()},
        "alarm_days": days,
        "episode_starts": [
            str(d.date()) for d in daily.loc[a:b].index[daily.loc[a:b, "episode_start"]]
        ],
    }
    (out / f"warn_summary_{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"early warning scores ({tag}) written, first alarms {summary['first_alarm']}")
