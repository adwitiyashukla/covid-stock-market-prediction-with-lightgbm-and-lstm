import io
import json
import logging
import time
from datetime import timedelta

import pandas as pd
import requests
import yfinance as yf

from stockpred.config import folder, log

logging.getLogger("yfinance").setLevel(logging.CRITICAL)

FIELDS = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividends",
    "Stock Splits": "splits",
}


def http_get(url, cfg, params=None, tries=4):
    headers = {"User-Agent": cfg["sources"]["user_agent"]}
    for attempt in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers, timeout=120)
            if r.status_code == 200:
                return r
            log(f"  {url} returned {r.status_code}, retrying")
        except requests.RequestException as err:
            log(f"  {url} failed ({err}), retrying")
        time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def constituents(cfg, force=False):
    out = folder(cfg, "raw") / "sp500_history.csv"
    if force or not out.exists():
        out.write_bytes(http_get(cfg["sources"]["constituents"], cfg).content)
    return out


def universe(cfg):
    hist = pd.read_csv(folder(cfg, "raw") / "sp500_history.csv", parse_dates=["date"])
    snap = hist[hist["date"] <= pd.Timestamp(cfg["dates"]["universe"])].iloc[-1]
    members = sorted(set(snap["tickers"].split(",")))
    drop = set(cfg["universe"]["drop"])
    aliases = cfg["universe"]["aliases"]
    rows = []
    for m in members:
        if m in drop:
            continue
        rows.append({"member": m, "ticker": aliases.get(m, m.replace(".", "-"))})
    table = pd.DataFrame(rows)
    table.attrs["snapshot"] = snap["date"].date().isoformat()
    return table


def to_long(df, tickers):
    parts = []
    for t in tickers:
        if isinstance(df.columns, pd.MultiIndex):
            if t not in df.columns.get_level_values(0):
                continue
            sub = df[t].copy()
        else:
            sub = df.copy()
        sub = sub.rename(columns=FIELDS)
        prices = [c for c in ["open", "high", "low", "close", "adj_close"] if c in sub.columns]
        sub = sub.dropna(how="all", subset=prices)
        if sub.empty:
            continue
        index = pd.DatetimeIndex(sub.index)
        if index.tz is not None:
            index = index.tz_localize(None)
        sub.index = index.normalize()
        sub.index.name = "date"
        sub = sub.reset_index()
        sub.insert(1, "ticker", t)
        parts.append(sub[["date", "ticker"] + [c for c in FIELDS.values() if c in sub.columns]])
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def download(tickers, start, stop, threads):
    df = yf.download(
        tickers,
        start=str(start),
        end=stop,
        auto_adjust=False,
        actions=True,
        group_by="ticker",
        threads=threads,
        progress=False,
    )
    return to_long(df, tickers) if df is not None and not df.empty else pd.DataFrame()


def yahoo(tickers, start, end, cfg):
    src = cfg["sources"]
    stop = (pd.Timestamp(end) + timedelta(days=1)).date().isoformat()
    frames, missing = [], []
    for i in range(0, len(tickers), src["yahoo_batch"]):
        batch = tickers[i : i + src["yahoo_batch"]]
        got = download(batch, start, stop, True)
        found = set(got["ticker"]) if not got.empty else set()
        frames.append(got)
        missing += [t for t in batch if t not in found]
        done = min(i + len(batch), len(tickers))
        log(f"  prices {done}/{len(tickers)}, missing so far {len(missing)}")
        time.sleep(src["yahoo_pause"])
    failed = []
    for t in missing:
        got = pd.DataFrame()
        for attempt in range(src["yahoo_retries"]):
            time.sleep(src["yahoo_pause"] * (attempt + 1))
            got = download([t], start, stop, False)
            if not got.empty:
                break
        if got.empty:
            failed.append(t)
        else:
            frames.append(got)
    frames = [f for f in frames if not f.empty]
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), failed


def prices(cfg, force=False):
    raw = folder(cfg, "raw")
    out = raw / "prices.csv.gz"
    u = cfg["universe"]
    table = universe(cfg)
    table.to_csv(raw / "universe_request.csv", index=False)
    old = pd.DataFrame()
    if out.exists() and not force:
        old = pd.read_csv(out, parse_dates=["date"])
    have = set(old["ticker"]) if not old.empty else set()
    gone = raw / "prices_failed.csv"
    known_bad = set(pd.read_csv(gone)["ticker"]) if gone.exists() and not force else set()
    market = [u["index"], u["vix"], u["vix3m"], u["market"], u["equal_weight"]] + u["sectors"]
    market = [t for t in market if t not in have | known_bad]
    stocks = sorted(set(table["ticker"]) - have - known_bad)
    if not market and not stocks:
        log("  all requested tickers are already downloaded")
        return out
    parts, failed = [old], sorted(known_bad & set(table["ticker"]))
    if market:
        log(f"downloading {len(market)} market series from {cfg['dates']['market_start']}")
        got, fail = yahoo(market, cfg["dates"]["market_start"], cfg["dates"]["end"], cfg)
        parts.append(got)
        failed += fail
    if stocks:
        log(f"downloading {len(stocks)} stocks from {cfg['dates']['stock_start']}")
        got, fail = yahoo(stocks, cfg["dates"]["stock_start"], cfg["dates"]["end"], cfg)
        parts.append(got)
        failed += fail
    pd.DataFrame({"ticker": failed}).to_csv(raw / "prices_failed.csv", index=False)
    both = pd.concat([x for x in parts if not x.empty], ignore_index=True)
    both = both.sort_values(["ticker", "date"])
    both.to_csv(out, index=False, compression="gzip")
    log(f"saved {len(both):,} price rows for {both['ticker'].nunique()} tickers")
    log(f"no data for {len(failed)}: {' '.join(failed)}")
    return out


def profiles(cfg, force=False):
    raw = folder(cfg, "raw")
    out = raw / "profiles.csv"
    px = pd.read_csv(raw / "prices.csv.gz", usecols=["ticker"])["ticker"].unique()
    if force and out.exists():
        out.unlink()
    done = set()
    if out.exists():
        old = pd.read_csv(out).drop_duplicates("ticker", keep="last")
        ok = old["sector"].notna() | (old["quoteType"] != "EQUITY")
        done = set(old.loc[ok, "ticker"])
    todo = [t for t in sorted(px) if t not in done]
    keys = ["longName", "shortName", "sector", "industry", "quoteType", "exchange", "country"]
    rows = []
    for n, t in enumerate(todo, 1):
        info = {}
        for attempt in range(3):
            try:
                info = yf.Ticker(t).get_info() or {}
                break
            except Exception as err:
                log(f"  profile {t} failed ({err}), retrying")
                time.sleep(cfg["sources"]["profile_pause"] * 10 * (attempt + 1))
        row = {"ticker": t}
        row.update({k: info.get(k) for k in keys})
        first = info.get("firstTradeDateMilliseconds") or info.get("firstTradeDateEpochUtc")
        if first:
            unit = "ms" if info.get("firstTradeDateMilliseconds") else "s"
            row["first_trade"] = pd.to_datetime(first, unit=unit).date().isoformat()
        rows.append(row)
        time.sleep(cfg["sources"]["profile_pause"])
        if n % 25 == 0 or n == len(todo):
            part = pd.DataFrame(rows)
            part.to_csv(out, mode="a", header=not out.exists(), index=False)
            rows = []
            log(f"  profiles {n}/{len(todo)}")
    return out


def fred(cfg, force=False):
    out = folder(cfg, "raw") / "fred"
    out.mkdir(exist_ok=True)
    for s in cfg["sources"]["fred_series"]:
        target = out / f"{s}.csv"
        if target.exists() and not force:
            continue
        start, end = str(cfg["dates"]["market_start"]), str(cfg["dates"]["end"])
        params = {"id": s, "cosd": start, "coed": end}
        target.write_text(http_get(cfg["sources"]["fred"], cfg, params).text, encoding="utf-8")
        log(f"  fred {s}")
        time.sleep(0.5)
    return out


def french(cfg, force=False):
    out = folder(cfg, "raw") / "french"
    out.mkdir(exist_ok=True)
    for name in cfg["sources"]["french_files"]:
        target = out / name
        if target.exists() and not force:
            continue
        target.write_bytes(http_get(cfg["sources"]["french"] + name, cfg).content)
        log(f"  french {name}")
    return out


def sec(cfg, force=False):
    out = folder(cfg, "raw") / "sec"
    out.mkdir(exist_ok=True)
    pause = cfg["sources"]["sec_pause"]
    target = out / "company_tickers.json"
    if force or not target.exists():
        target.write_bytes(http_get(cfg["sources"]["sec_tickers"], cfg).content)
        time.sleep(pause)
    for item in cfg["sources"]["sec"]:
        target = out / f"{item['name']}.json"
        if target.exists() and not force:
            continue
        url = f"{cfg['sources']['sec_frames']}{item['concept']}/{item['unit']}/{item['frame']}.json"
        data = http_get(url, cfg).json()
        target.write_text(json.dumps(data), encoding="utf-8")
        log(f"  sec {item['name']}: {len(data.get('data', []))} companies")
        time.sleep(pause)
    return out


def covid(cfg, force=False):
    out = folder(cfg, "raw") / "covid"
    out.mkdir(exist_ok=True)
    src = cfg["sources"]
    for name, url in [("nyt_us.csv", src["nyt"]), ("jhu_global.csv", src["jhu"])]:
        target = out / name
        if force or not target.exists():
            target.write_bytes(http_get(url, cfg).content)
            log(f"  covid {name}")
    target = out / "oxcgrt.csv"
    if force or not target.exists():
        text = http_get(src["oxcgrt"], cfg).content
        ox = pd.read_csv(io.BytesIO(text), low_memory=False)
        keep = (ox["CountryCode"] == src["oxcgrt_country"]) & (ox["Jurisdiction"] == "NAT_TOTAL")
        ox[keep].to_csv(target, index=False)
        log(f"  covid oxcgrt {int(keep.sum())} rows")
    return out


STEPS = {
    "constituents": constituents,
    "prices": prices,
    "profiles": profiles,
    "fred": fred,
    "french": french,
    "sec": sec,
    "covid": covid,
}


def run(cfg, only="", force=False):
    names = [s for s in only.split(",") if s] or list(STEPS)
    for name in names:
        if name not in STEPS:
            raise ValueError(f"unknown fetch step {name}, pick from {', '.join(STEPS)}")
        log(f"fetch {name}")
        STEPS[name](cfg, force=force)
    log("fetch done")
