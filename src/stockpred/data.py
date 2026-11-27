import io
import json
import zipfile

import numpy as np
import pandas as pd

from stockpred.config import folder, log

PANELS = ["adj_close", "open", "high", "low", "close", "volume"]


def fix_adjustments(px, cfg):
    u = cfg["universe"]
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    g = px.groupby("ticker")
    ra = np.log(px["adj_close"]) - np.log(g["adj_close"].shift())
    rc = np.log(px["close"]) - np.log(g["close"].shift())
    bad = (ra.abs() > u["adj_jump"]) & (ra.abs() > rc.abs() + u["adj_gap"])
    fixes = []
    for i in np.flatnonzero(bad.to_numpy()):
        t, d = px.at[i, "ticker"], px.at[i, "date"]
        factor = np.exp(ra.iat[i] - rc.iat[i])
        rows = (px["ticker"] == t) & (px["date"] < d)
        px.loc[rows, "adj_close"] *= factor
        fixes.append({"ticker": t, "date": d, "adj_return": ra.iat[i], "close_return": rc.iat[i]})
    return px, pd.DataFrame(fixes)


def trim_start(px, cfg, stocks):
    run = cfg["universe"]["start_run"]
    days = pd.DatetimeIndex(sorted(px.loc[px["ticker"] == cfg["universe"]["market"], "date"]))
    pos = pd.Series(np.arange(len(days)), index=days)
    keep = []
    for t, g in px.groupby("ticker"):
        if t not in stocks:
            keep.append(g)
            continue
        k = pos.reindex(g["date"]).to_numpy()
        ok = ~np.isnan(k)
        g, k = g[ok], k[ok]
        steps = np.diff(k) == 1
        csum = np.concatenate([[0], np.cumsum(steps)])
        full = np.flatnonzero(csum[run - 1 :] - csum[: len(csum) - run + 1] == run - 1)
        if len(full):
            keep.append(g.iloc[full[0] :])
    return pd.concat(keep, ignore_index=True)


def read_prices(cfg):
    path = folder(cfg, "raw") / "prices.csv.gz"
    px = pd.read_csv(path, parse_dates=["date"])
    px["ticker"] = px["ticker"].astype(str)
    px = px.dropna(subset=["adj_close", "close"])
    req = pd.read_csv(folder(cfg, "raw") / "universe_request.csv")
    stock = px["ticker"].isin(set(req["ticker"]))
    thin = stock & (px["volume"].fillna(0) < cfg["universe"]["min_volume"])
    px = px[~thin]
    px = trim_start(px, cfg, set(req["ticker"]))
    px, fixes = fix_adjustments(px, cfg)
    px.attrs["thin_rows"] = int(thin.sum())
    px.attrs["fixes"] = fixes
    return px


def calendar(px, cfg):
    days = px.loc[px["ticker"] == cfg["universe"]["market"], "date"]
    days = pd.DatetimeIndex(sorted(days.unique()))
    start = pd.Timestamp(cfg["dates"]["market_start"])
    end = pd.Timestamp(cfg["dates"]["end"])
    return days[(days >= start) & (days <= end)]


def build_universe(cfg, px, days):
    raw = folder(cfg, "raw")
    u = cfg["universe"]
    req = pd.read_csv(raw / "universe_request.csv")
    prof = pd.read_csv(raw / "profiles.csv").drop_duplicates("ticker", keep="last")
    req = req.merge(prof, on="ticker", how="left")
    stats = px.groupby("ticker")["date"].agg(first="min", last="max")
    req = req.merge(stats, left_on="ticker", right_index=True, how="left")
    lo = pd.Timestamp(u["coverage_start"])
    hi = pd.Timestamp(u["coverage_end"])
    inside = px[(px["date"] >= lo) & (px["date"] <= hi)]
    counts = inside.groupby("ticker")["date"].nunique()
    window = days[(days >= lo) & (days <= hi)]
    begin = req["first"].fillna(hi).clip(lower=lo)
    expected = [int(((window >= b) & (window <= hi)).sum()) for b in begin]
    req["coverage"] = req["ticker"].map(counts).fillna(0) / np.maximum(expected, 1)
    req["sector"] = req["sector"].fillna(req["ticker"].map(u["sector_fix"]))
    req["sector"] = req["sector"].map(u["sector_names"])
    req["name"] = req["ticker"].map(u["names"]).fillna(req["longName"])
    exclude = u.get("exclude", {})
    status = []
    for row in req.itertuples():
        if row.ticker in exclude:
            status.append(f"excluded: {exclude[row.ticker]}")
        elif pd.isna(row.first):
            status.append("no price history on Yahoo")
        elif row.first > pd.Timestamp(u["history_by"]):
            status.append("listed too late")
        elif row.coverage < u["min_coverage"]:
            status.append("gaps in 2019-2022 prices")
        elif row.quoteType != "EQUITY":
            status.append("not a common stock on Yahoo")
        elif pd.isna(row.sector):
            status.append("no sector")
        else:
            status.append("kept")
    req["status"] = status
    req["sector_etf"] = req["sector"].map(u["sector_etf"])
    return req


def quality(px, keep):
    sub = px[px["ticker"].isin(keep)].sort_values(["ticker", "date"])
    r = np.log(sub["adj_close"]).groupby(sub["ticker"]).diff()
    sub = sub.assign(r=r)
    g = sub.groupby("ticker")
    out = pd.DataFrame(
        {
            "rows": g.size(),
            "first": g["date"].min(),
            "last": g["date"].max(),
            "max_abs_log_return": g["r"].apply(lambda x: x.abs().max()),
            "days_over_40pct": g["r"].apply(lambda x: int((x.abs() > np.log(1.4)).sum())),
            "zero_volume_days": g["volume"].apply(lambda x: int((x.fillna(0) <= 0).sum())),
            "bad_ranges": g.apply(
                lambda d: int(((d["high"] < d["low"]) | (d["close"] <= 0)).sum()),
                include_groups=False,
            ),
        }
    )
    return out


def panels(px, tickers, days):
    sub = px[px["ticker"].isin(tickers) & px["date"].isin(days)]
    out = {}
    for field in PANELS:
        wide = sub.pivot(index="date", columns="ticker", values=field)
        out[field] = wide.reindex(index=days, columns=sorted(tickers))
    return out


def market_frame(px, cfg, days):
    u = cfg["universe"]
    wide = px[px["date"].isin(days)].pivot(index="date", columns="ticker", values="adj_close")
    close = px[px["date"].isin(days)].pivot(index="date", columns="ticker", values="close")
    spy = px[px["ticker"] == u["market"]].set_index("date").reindex(days)
    m = pd.DataFrame(index=days)
    m["spx"] = close[u["index"]].reindex(days)
    m["vix"] = close[u["vix"]].reindex(days)
    m["vix3m"] = close[u["vix3m"]].reindex(days)
    m["spy"] = wide[u["market"]].reindex(days)
    m["rsp"] = wide[u["equal_weight"]].reindex(days)
    for col in ["open", "high", "low", "close"]:
        m[f"spy_{col}"] = spy[col]
    for etf in u["sectors"]:
        m[etf] = wide[etf].reindex(days) if etf in wide else np.nan
    m.index.name = "date"
    return m


def fred_series(path, lag_days, days):
    df = pd.read_csv(path)
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna()
    df["avail"] = df["date"] + pd.Timedelta(days=lag_days)
    left = pd.DataFrame({"date": days})
    got = pd.merge_asof(left, df[["avail", "value"]], left_on="date", right_on="avail")
    return got["value"].to_numpy()


def macro_frame(cfg, days):
    raw = folder(cfg, "raw") / "fred"
    lags = cfg["macro"]["lags"]
    m = pd.DataFrame(index=days)
    for s in cfg["sources"]["fred_series"]:
        m[s.lower()] = fred_series(raw / f"{s}.csv", lags.get(s, cfg["macro"]["default_lag"]), days)
    m.index.name = "date"
    return m


def growth(daily_new, days, lag):
    avg = daily_new.clip(lower=0).rolling(7, min_periods=1).mean()
    g = np.log((avg + 1) / (avg.shift(7) + 1))
    level = np.log1p(avg)
    frame = pd.DataFrame({"growth": g, "level": level})
    frame.index = frame.index + pd.Timedelta(days=lag)
    out = frame.reindex(frame.index.union(days)).ffill().reindex(days)
    end = daily_new.index.max() + pd.Timedelta(days=lag)
    out.loc[out.index > end, "growth"] = 0.0
    return out.fillna(0.0)


def covid_frame(cfg, days):
    raw = folder(cfg, "raw") / "covid"
    lags = cfg["covid"]
    nyt = pd.read_csv(raw / "nyt_us.csv", parse_dates=["date"]).set_index("date")
    us_cases = growth(nyt["cases"].diff().fillna(nyt["cases"]), days, lags["case_lag"])
    us_deaths = growth(nyt["deaths"].diff().fillna(nyt["deaths"]), days, lags["case_lag"])
    jhu = pd.read_csv(raw / "jhu_global.csv")
    cols = [c for c in jhu.columns if c.count("/") == 2]
    world = jhu[jhu["Country/Region"] != "US"][cols].sum()
    world.index = pd.to_datetime(world.index, format="%m/%d/%y")
    world_new = world.diff().fillna(world)
    world_cases = growth(world_new, days, lags["case_lag"])
    ox = pd.read_csv(raw / "oxcgrt.csv", usecols=["Date", "StringencyIndex_Average"])
    ox["Date"] = pd.to_datetime(ox["Date"].astype(str), format="%Y%m%d")
    ox = ox.set_index("Date")["StringencyIndex_Average"]
    ox.index = ox.index + pd.Timedelta(days=lags["stringency_lag"])
    string = ox.reindex(ox.index.union(days)).ffill().reindex(days).fillna(0.0)
    c = pd.DataFrame(index=days)
    c["us_case_growth"] = us_cases["growth"]
    c["us_case_level"] = us_cases["level"]
    c["us_death_growth"] = us_deaths["growth"]
    c["world_case_growth"] = world_cases["growth"]
    c["world_case_level"] = world_cases["level"]
    c["stringency"] = string / 100.0
    c.index.name = "date"
    return c


def french_table(blob):
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        text = z.read(z.namelist()[0]).decode("latin-1")
    lines = text.splitlines()
    head = next(i for i, line in enumerate(lines) if line.startswith(",") and len(line) > 3)
    names = [n.strip().lower().replace("-", "_") for n in lines[head].split(",")[1:]]
    rows = []
    for line in lines[head + 1 :]:
        parts = line.split(",")
        key = parts[0].strip()
        if len(key) != 8 or not key.isdigit():
            if rows:
                break
            continue
        rows.append([key] + [float(p) for p in parts[1 : len(names) + 1]])
    df = pd.DataFrame(rows, columns=["date"] + names)
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    return df.set_index("date") / 100.0


def factors_frame(cfg):
    raw = folder(cfg, "raw") / "french"
    parts = [french_table((raw / name).read_bytes()) for name in cfg["sources"]["french_files"]]
    f = pd.concat(parts, axis=1, join="inner")
    f.columns = [c.strip() for c in f.columns]
    return f


def split_factor_after(px, tickers, when):
    sub = px[(px["ticker"].isin(tickers)) & (px["date"] > when)]
    s = sub["splits"].fillna(0.0)
    s = s.where(s > 0, 1.0)
    return s.groupby(sub["ticker"]).prod()


def fundamentals_frame(cfg, px, uni):
    raw = folder(cfg, "raw") / "sec"
    tick = json.loads((raw / "company_tickers.json").read_text(encoding="utf-8"))
    cik = {v["ticker"].upper(): int(v["cik_str"]) for v in tick.values()}
    kept = uni[uni["status"] == "kept"].copy()
    kept["cik"] = kept["ticker"].str.upper().map(cik)
    for item in cfg["sources"]["sec"]:
        frame = json.loads((raw / f"{item['name']}.json").read_text(encoding="utf-8"))
        vals = {}
        for d in frame.get("data", []):
            vals[int(d["cik"])] = float(d["val"])
        kept[item["name"]] = kept["cik"].map(vals)
    kept["cash"] = kept["cash"].fillna(kept["cash_restricted"])
    kept["equity"] = kept["equity"].fillna(kept["equity_total"])
    kept["liabilities"] = kept["liabilities"].fillna(kept["liabilities_equity"] - kept["equity"])
    kept["liabilities"] = kept["liabilities"].fillna(kept["assets"] - kept["equity"])
    kept["net_income"] = kept["net_income"].fillna(kept["net_income_common"])
    kept["net_income"] = kept["net_income"].fillna(kept["profit"])
    when = pd.Timestamp(cfg["dates"]["universe"])
    base = px[(px["date"] <= when) & px["ticker"].isin(kept["ticker"])]
    last = base.sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    factor = split_factor_after(px, kept["ticker"], when)
    unadjusted = last["close"] * factor.reindex(last.index).fillna(1.0)
    kept["price_2019"] = kept["ticker"].map(unadjusted)
    kept["market_cap"] = kept["price_2019"] * kept["shares"]
    kept["cash_to_assets"] = kept["cash"] / kept["assets"]
    kept["liabilities_to_assets"] = kept["liabilities"] / kept["assets"]
    kept["roa"] = kept["net_income"] / kept["assets"]
    kept["log_assets"] = np.log(kept["assets"])
    cols = [
        "ticker",
        "cik",
        "assets",
        "liabilities",
        "cash",
        "equity",
        "net_income",
        "shares",
        "price_2019",
        "market_cap",
        "cash_to_assets",
        "liabilities_to_assets",
        "roa",
        "log_assets",
    ]
    return kept[cols].set_index("ticker")


def build(cfg):
    work = folder(cfg, "work")
    results = folder(cfg, "results")
    log("reading raw prices")
    px = read_prices(cfg)
    days = calendar(px, cfg)
    uni = build_universe(cfg, px, days)
    uni.to_csv(results / "universe.csv", index=False)
    kept = uni.loc[uni["status"] == "kept", "ticker"].tolist()
    log(f"dropped {px.attrs['thin_rows']} stock rows with almost no volume")
    fixes = px.attrs["fixes"]
    fixes.to_csv(results / "adjustment_fixes.csv", index=False)
    log(f"fixed {len(fixes)} bad price adjustments")
    log(f"universe: {len(uni)} members requested, {len(kept)} kept")
    for reason, n in uni["status"].value_counts().items():
        log(f"  {n:4d} {reason}")
    quality(px, kept).to_csv(results / "data_quality.csv")
    stock_days = days[days >= pd.Timestamp(cfg["dates"]["stock_start"])]
    for name, wide in panels(px, kept, stock_days).items():
        wide.to_parquet(work / f"{name}.parquet")
    market_frame(px, cfg, days).to_parquet(work / "market.parquet")
    macro_frame(cfg, days).to_parquet(work / "macro.parquet")
    covid_frame(cfg, days).to_parquet(work / "covid.parquet")
    factors_frame(cfg).to_parquet(work / "factors.parquet")
    fundamentals_frame(cfg, px, uni).to_parquet(work / "fundamentals.parquet")
    uni.set_index("ticker").to_parquet(work / "universe.parquet")
    log("build done")
