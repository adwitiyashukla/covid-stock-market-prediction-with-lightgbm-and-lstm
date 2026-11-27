import numpy as np
import pandas as pd

from stockpred.config import folder, log
from stockpred.features import load
from stockpred.stats import bmp, kp_adjust, p_value, sign_test


def estimation_rows(days, k0, cfg):
    ec = cfg["event_study"]
    keep = np.arange(0, max(k0 - ec["gap"], 0))
    dates = days[keep]
    bad = np.zeros(len(keep), dtype=bool)
    for lo, hi in ec["exclude"]:
        bad |= (dates >= pd.Timestamp(lo)) & (dates <= pd.Timestamp(hi))
    keep = keep[~bad]
    return keep[-ec["length"] :]


def market_model(est, mkt):
    valid = ~np.isnan(est)
    mv = np.where(valid, mkt[:, None], np.nan)
    n = valid.sum(axis=0)
    mm = np.nanmean(mv, axis=0)
    mr = np.nanmean(est, axis=0)
    dm = mv - mm
    beta = np.nansum(dm * (est - mr), axis=0) / np.nansum(dm * dm, axis=0)
    alpha = mr - beta * mm
    resid = est - alpha - beta * mv
    s2 = np.nansum(resid * resid, axis=0) / np.maximum(n - 2, 1)
    sxx = np.nansum(dm * dm, axis=0)
    return alpha, beta, s2, n, mm, sxx, resid


def avg_corr(resid):
    ok = ~np.isnan(resid).any(axis=0)
    if ok.sum() < 3:
        return 0.0, ok
    c = np.corrcoef(resid[:, ok].T)
    n = c.shape[0]
    return float((c.sum() - n) / (n * (n - 1))), ok


def group_stats(car, scar, resid, label, window, event):
    t, n = bmp(scar)
    rbar, _ = avg_corr(resid)
    t_kp = kp_adjust(t, rbar, n)
    p_hat = float(np.nanmean(resid > 0)) if np.isfinite(resid).any() else np.nan
    z_sign = sign_test(car, p_hat)
    return {
        "event": event,
        "group": label,
        "window": window,
        "n": n,
        "mean_car": float(np.nanmean(car)),
        "median_car": float(np.nanmedian(car)),
        "share_positive": float(np.nanmean(car > 0)),
        "t_bmp": t,
        "t_kp": t_kp,
        "p_kp": p_value(t_kp) if np.isfinite(t_kp) else np.nan,
        "z_sign": z_sign,
        "rbar": rbar,
    }


def run(cfg):
    out = folder(cfg, "results")
    ec = cfg["event_study"]
    adj = load(cfg, "adj_close")
    uni = load(cfg, "universe")
    m = load(cfg, "market")
    days = adj.index
    rets = adj.pct_change(fill_method=None)
    mkt = m["spy"].pct_change(fill_method=None).reindex(days)
    sector = uni.loc[adj.columns, "sector"]
    etfs = m[cfg["universe"]["sectors"]].pct_change(fill_method=None).reindex(days)
    spy_all = m["spy"].pct_change(fill_method=None).dropna()
    rows, stock_rows, market_rows, etf_rows = [], [], [], []
    windows = [tuple(w) for w in ec["windows"]]
    lo_off = min(a for a, _ in windows)
    hi_off = max(b for _, b in windows)
    for item in cfg["events"]:
        k0 = days.searchsorted(pd.Timestamp(item["date"]))
        name = item["name"]
        est = estimation_rows(days, k0, cfg)
        e_r = rets.iloc[est].to_numpy()
        e_m = mkt.iloc[est].to_numpy()
        alpha, beta, s2, n, mm, sxx, resid = market_model(e_r, e_m)
        too_short = n < ec["min_obs"]
        span = np.arange(k0 + lo_off, k0 + hi_off + 1)
        w_r = rets.iloc[span].to_numpy()
        w_m = mkt.iloc[span].to_numpy()
        ar = w_r - alpha - beta * w_m[:, None]
        var = s2 * (1 + 1 / np.maximum(n, 1) + (w_m[:, None] - mm) ** 2 / sxx)
        ar[:, too_short] = np.nan
        offs = np.arange(lo_off, hi_off + 1)
        table = pd.DataFrame({"ticker": adj.columns, "sector": sector.to_numpy(), "beta": beta})
        table["event"] = name
        table["date"] = days[k0]
        for a, b in windows:
            sel = (offs >= a) & (offs <= b)
            car = ar[sel].sum(axis=0)
            scar = car / np.sqrt(var[sel].sum(axis=0))
            key = f"car_{a}_{b}"
            table[key] = car
            table[f"s{key}"] = scar
            rows.append(group_stats(car, scar, resid, "All stocks", key, name))
            for sec in sorted(sector.dropna().unique()):
                mask = (sector == sec).to_numpy()
                rows.append(group_stats(car[mask], scar[mask], resid[:, mask], sec, key, name))
        stock_rows.append(table)
        sd = float(np.nanstd(e_m, ddof=1))
        r0 = float(mkt.iloc[k0])
        market_rows.append(
            {
                "event": name,
                "date": days[k0],
                "spy_return": r0,
                "spy_return_0_1": float((1 + mkt.iloc[k0 : k0 + 2]).prod() - 1),
                "z_vs_estimation": r0 / sd if sd > 0 else np.nan,
                "abs_rank_pct": float((spy_all.abs() < abs(r0)).mean()),
                "vix": float(m["vix"].reindex(days).iloc[k0]),
            }
        )
        ee = etfs.iloc[est].to_numpy()
        ea, eb, es2, en, emm, esxx, _ = market_model(ee, e_m)
        we = etfs.iloc[span].to_numpy()
        ear = we - ea - eb * w_m[:, None]
        evar = es2 * (1 + 1 / np.maximum(en, 1) + (w_m[:, None] - emm) ** 2 / esxx)
        for j, etf in enumerate(etfs.columns):
            row = {"event": name, "etf": etf, "beta": eb[j]}
            for a, b in windows:
                sel = (offs >= a) & (offs <= b)
                car = ear[sel, j].sum()
                row[f"car_{a}_{b}"] = car
                row[f"t_{a}_{b}"] = car / np.sqrt(evar[sel, j].sum())
            etf_rows.append(row)
        log(f"  {days[k0].date()} {name}: SPY {r0:+.2%}")
    pd.concat(stock_rows).to_parquet(out / "events_stocks.parquet")
    pd.DataFrame(rows).to_csv(out / "events_groups.csv", index=False)
    pd.DataFrame(market_rows).to_csv(out / "events_market.csv", index=False)
    pd.DataFrame(etf_rows).to_csv(out / "events_etfs.csv", index=False)
    log("event study done")
