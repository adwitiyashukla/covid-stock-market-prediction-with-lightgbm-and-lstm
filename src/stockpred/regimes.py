import json

import numpy as np
import pandas as pd
import ruptures as rpt
import statsmodels.api as sm
from hmmlearn.hmm import GaussianHMM
from sklearn.metrics import cohen_kappa_score

from stockpred.config import folder, log, phase
from stockpred.features import gk_variance, load


def fit_hmm(x, cfg):
    rc = cfg["regimes"]
    best = None
    for k in range(rc["hmm_starts"]):
        m = GaussianHMM(
            n_components=rc["states"],
            covariance_type="full",
            n_iter=rc["hmm_iter"],
            tol=1e-5,
            random_state=cfg["project"]["seed"] + k,
        )
        m.fit(x)
        ll = m.score(x)
        if best is None or ll > best[0]:
            best = (ll, m)
    model = best[1]
    order = np.argsort(model.means_[:, 1])
    post = model.predict_proba(x)[:, order]
    path = np.argsort(order)[model.predict(x)]
    return model, order, post, path


def fit_switching(r, cfg):
    rc = cfg["regimes"]
    mod = sm.tsa.MarkovRegression(r, k_regimes=rc["states"], trend="c", switching_variance=True)
    res = mod.fit(
        search_reps=rc["ms_starts"],
        em_iter=rc["ms_em_iter"],
        maxiter=rc["ms_maxiter"],
        disp=False,
    )
    names = list(mod.param_names)
    sig = np.array([res.params[names.index(f"sigma2[{i}]")] for i in range(rc["states"])])
    order = np.argsort(sig)
    probs = np.asarray(res.smoothed_marginal_probabilities)[:, order]
    return probs, sig[order]


def change_points(weekly, cfg):
    rc = cfg["regimes"]
    signal = weekly.to_numpy().reshape(-1, 1)
    pen = rc["cp_penalty"] * np.log(len(signal)) * float(np.var(signal))
    algo = rpt.Pelt(model="l2", min_size=rc["cp_min_weeks"], jump=1).fit(signal)
    breaks = algo.predict(pen=pen)
    return [weekly.index[b] for b in breaks[:-1]]


def lockstep(r, cfg):
    rc = cfg["regimes"]
    win, step = rc["corr_window"], rc["corr_step"]
    rows = []
    arr = r.to_numpy()
    for p in range(win - 1, len(r), step):
        block = arr[p - win + 1 : p + 1]
        ok = ~np.isnan(block).any(axis=0)
        if ok.sum() < rc["min_stocks"]:
            continue
        c = np.corrcoef(block[:, ok].T)
        n = c.shape[0]
        avg = (c.sum() - n) / (n * (n - 1))
        top = np.linalg.eigvalsh(c)[-1] / n
        rows.append((r.index[p], avg, top, n))
    out = pd.DataFrame(rows, columns=["date", "avg_corr", "pc1_share", "n_stocks"])
    return out.set_index("date")


def runs(mask):
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        if not v and start is not None:
            out.append((start, i - 1))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


def spell_around(days, mask, anchor, gap):
    merged = []
    for a, b in runs(mask):
        if merged and a - merged[-1][1] - 1 <= gap:
            merged[-1] = (merged[-1][0], b)
        else:
            merged.append((a, b))
    k = days.get_indexer([anchor], method="nearest")[0]
    for a, b in merged:
        if a <= k <= b:
            return days[a], days[b]
    return None, None


def first_calm(days, calm, after, length):
    start = days.get_indexer([after], method="bfill")[0]
    count = 0
    for i in range(start, len(days)):
        count = count + 1 if calm[i] else 0
        if count >= length:
            return days[i - length + 1]
    return None


def run(cfg):
    out = folder(cfg, "results")
    rc = cfg["regimes"]
    m = load(cfg, "market")
    adj = load(cfg, "adj_close")
    m = m.dropna(subset=["spy", "vix"])
    r = np.log(m["spy"]).diff().dropna()
    vix = m["vix"].reindex(r.index)
    x = np.column_stack([r.to_numpy() * 100.0, np.log(vix.to_numpy())])
    log("fitting the hidden Markov model")
    model, order, post, path = fit_hmm(x, cfg)
    log("fitting the Markov switching model")
    ms_probs, ms_sig = fit_switching(r.to_numpy() * 100.0, cfg)
    daily = pd.DataFrame(index=r.index)
    daily["spx"] = m["spx"].reindex(r.index)
    daily["spy"] = m["spy"].reindex(r.index)
    daily["vix"] = vix
    daily["r"] = r
    daily["state"] = path
    for s in range(rc["states"]):
        daily[f"p{s}"] = post[:, s]
    daily["ms_crisis"] = ms_probs[:, -1]
    top = rc["states"] - 1
    hmm_crisis = (daily["state"] == top).to_numpy()
    ms_crisis = (daily["ms_crisis"] > 0.5).to_numpy()
    sr = np.log(adj).diff()
    log("measuring how tightly stocks moved together")
    lock = lockstep(sr, cfg)
    daily = daily.join(lock, how="left")
    for col in ["avg_corr", "pc1_share", "n_stocks"]:
        daily[col] = daily[col].ffill()
    disp = sr.std(axis=1).rolling(21, min_periods=10).mean()
    daily["dispersion"] = disp.reindex(daily.index)
    gk = gk_variance(m["spy_open"], m["spy_high"], m["spy_low"], m["spy_close"])
    weekly = np.log(gk.resample("W-FRI").sum().replace(0, np.nan)).dropna()
    cps = change_points(weekly, cfg)
    daily["phase"] = phase(daily.index, cfg).to_numpy()
    daily.to_parquet(out / "regimes_daily.parquet")
    states = []
    for s in range(rc["states"]):
        sel = daily["state"] == s
        lengths = [b - a + 1 for a, b in runs(sel.to_numpy())]
        row = {
            "state": s,
            "mean_return_ann": daily.loc[sel, "r"].mean() * 252,
            "vol_ann": daily.loc[sel, "r"].std() * np.sqrt(252),
            "mean_vix": daily.loc[sel, "vix"].mean(),
            "share_of_days": sel.mean(),
            "avg_spell_days": float(np.mean(lengths)) if lengths else 0.0,
        }
        for ph in ["before", "covid", "after"]:
            sub = daily["phase"] == ph
            row[f"share_{ph}"] = float((sel & sub).sum() / max(sub.sum(), 1))
        states.append(row)
    pd.DataFrame(states).to_csv(out / "regimes_states.csv", index=False)
    anchor = pd.Timestamp(rc["anchor"])
    h_start, h_end = spell_around(daily.index, hmm_crisis, anchor, rc["merge_gap"])
    m_start, m_end = spell_around(daily.index, ms_crisis, anchor, rc["merge_gap"])
    calm = (daily["state"] == 0).to_numpy()
    back = first_calm(daily.index, calm, anchor, rc["calm_run"])
    in_covid = (daily["phase"] == "covid").to_numpy()
    peak_corr = daily.loc[in_covid, "avg_corr"].idxmax()
    summary = {
        "hmm_crisis_start": str(h_start.date()) if h_start is not None else None,
        "hmm_crisis_end": str(h_end.date()) if h_end is not None else None,
        "ms_crisis_start": str(m_start.date()) if m_start is not None else None,
        "ms_crisis_end": str(m_end.date()) if m_end is not None else None,
        "first_calm_month": str(back.date()) if back is not None else None,
        "agreement_all": float((hmm_crisis == ms_crisis).mean()),
        "kappa_all": float(cohen_kappa_score(hmm_crisis, ms_crisis)),
        "agreement_covid": float((hmm_crisis[in_covid] == ms_crisis[in_covid]).mean()),
        "change_points": [str(d.date()) for d in cps],
        "peak_avg_corr": float(daily.loc[peak_corr, "avg_corr"]),
        "peak_avg_corr_date": str(peak_corr.date()),
        "pre_covid_avg_corr": float(daily.loc[daily["phase"] == "before", "avg_corr"].mean()),
        "ms_sigma2": [float(v) for v in ms_sig],
    }
    (out / "regimes_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"crisis regime by HMM: {summary['hmm_crisis_start']} to {summary['hmm_crisis_end']}")
    log(f"crisis regime by switching: {summary['ms_crisis_start']} to {summary['ms_crisis_end']}")
    return summary
