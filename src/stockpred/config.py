import time
import tomllib
from datetime import date
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

LGBM = {
    "rounds": (int, 10, 10000),
    "num_leaves": (int, 2, 1024),
    "learning_rate": (float, 0.001, 1.0),
    "min_data_in_leaf": (int, 1, 100000),
    "feature_fraction": (float, 0.1, 1.0),
    "bagging_fraction": (float, 0.1, 1.0),
    "bagging_freq": (int, 0, 100),
    "lambda_l2": (float, 0.0, 1000.0),
}

SCHEMA = {
    "project": {"seed": (int, 0, 10**6), "workers": (int, 1, 64)},
    "paths": {k: (str,) for k in ["raw", "work", "results", "site", "charts"]},
    "dates": {
        k: (date,)
        for k in [
            "market_start",
            "stock_start",
            "train_start",
            "eval_start",
            "universe",
            "covid_start",
            "covid_end",
            "end",
        ]
    },
    "sources": {
        "user_agent": (str,),
        "yahoo_batch": (int, 1, 200),
        "yahoo_pause": (float, 0.0, 60.0),
        "yahoo_retries": (int, 0, 10),
        "profile_pause": (float, 0.0, 10.0),
        "sec_pause": (float, 0.1, 10.0),
        "constituents": (str,),
        "nyt": (str,),
        "jhu": (str,),
        "oxcgrt": (str,),
        "oxcgrt_country": (str,),
        "fred": (str,),
        "french": (str,),
        "sec_tickers": (str,),
        "sec_frames": (str,),
        "fred_series": (list,),
        "french_files": (list,),
        "sec": (list,),
    },
    "universe": {
        "market": (str,),
        "equal_weight": (str,),
        "index": (str,),
        "vix": (str,),
        "vix3m": (str,),
        "sectors": (list,),
        "drop": (list,),
        "history_by": (date,),
        "coverage_start": (date,),
        "coverage_end": (date,),
        "min_coverage": (float, 0.5, 1.0),
        "min_volume": (int, 0, 10**7),
        "start_run": (int, 1, 252),
        "adj_jump": (float, 0.05, 2.0),
        "adj_gap": (float, 0.01, 2.0),
        "aliases": (dict,),
        "exclude": (dict,),
        "sector_fix": (dict,),
        "names": (dict,),
        "sector_names": (dict,),
        "sector_etf": (dict,),
    },
    "macro": {"default_lag": (int, 0, 30), "lags": (dict,)},
    "covid": {"case_lag": (int, 0, 30), "stringency_lag": (int, 0, 60)},
    "regimes": {
        "states": (int, 2, 5),
        "hmm_starts": (int, 1, 50),
        "hmm_iter": (int, 10, 5000),
        "ms_starts": (int, 0, 50),
        "ms_em_iter": (int, 0, 500),
        "ms_maxiter": (int, 10, 10000),
        "cp_penalty": (float, 0.1, 100.0),
        "cp_min_weeks": (int, 1, 52),
        "corr_window": (int, 21, 504),
        "corr_step": (int, 1, 63),
        "min_stocks": (int, 10, 600),
        "anchor": (date,),
        "merge_gap": (int, 0, 63),
        "calm_run": (int, 1, 252),
    },
    "event_study": {
        "length": (int, 60, 1000),
        "gap": (int, 0, 250),
        "min_obs": (int, 30, 1000),
        "windows": (list,),
        "exclude": (list,),
    },
    "crash": {
        "peak_search": (list,),
        "trough_search_end": (date,),
        "bear_peak_search": (list,),
        "bear_trough_search_end": (date,),
        "censor": (date,),
        "traits_window": (int, 60, 504),
        "momentum_skip": (int, 0, 63),
        "winsor": (float, 0.0, 0.1),
        "min_industry": (int, 1, 50),
    },
    "windows": {},
    "vol": {
        "horizon": (int, 1, 22),
        "var_floor": (float, 1e-12, 1e-4),
        "ewma_lambda": (float, 0.5, 0.999),
        "benchmark": (str,),
        "har_refit_weeks": (int, 1, 52),
        "har_min_weeks": (int, 10, 520),
        "lgbm_refit_weeks": (int, 1, 104),
        "lgbm_val_weeks": (int, 4, 260),
        "lgbm_early_stop": (int, 5, 1000),
        "mcs_size": (float, 0.01, 0.5),
        "mcs_reps": (int, 100, 100000),
        "mcs_block": (int, 1, 52),
        "roll_weeks": (int, 1, 26),
        "recover_ratio": (float, 1.0, 10.0),
        "recover_streak": (int, 1, 26),
        "dev_windows": (list,),
        "holdout_windows": (list,),
    },
    "vol.garch": {
        "window": (int, 250, 5000),
        "min_obs": (int, 100, 5000),
        "refit_weeks": (int, 1, 104),
        "maxiter": (int, 10, 5000),
    },
    "vol.lgbm": LGBM,
    "vol.lstm": {
        "steps": (int, 2, 120),
        "hidden": (int, 2, 256),
        "epochs": (int, 1, 200),
        "batch": (int, 16, 8192),
        "learning_rate": (float, 1e-5, 0.1),
        "clip": (float, 0.01, 100.0),
        "val_share": (float, 0.01, 0.5),
        "patience": (int, 1, 50),
        "refit_weeks": (int, 4, 520),
        "max_train": (int, 1000, 10**7),
    },
    "rank": {
        "horizon": (int, 1, 22),
        "refit_weeks": (int, 1, 104),
        "quantile": (float, 0.01, 0.5),
        "min_stocks": (int, 20, 1000),
        "cost_bps": (float, 0.0, 200.0),
        "ridge_alpha": (float, 0.0, 1e6),
        "val_weeks": (int, 4, 260),
        "early_stop": (int, 5, 1000),
        "vaccine_day": (date,),
        "dev_windows": (list,),
        "holdout_windows": (list,),
    },
    "rank.lgbm": LGBM,
    "warn": {
        "vix_threshold": (float, 10.0, 100.0),
        "calm_days": (int, 1, 252),
        "horizon": (int, 1, 63),
        "refit_days": (int, 1, 252),
        "alarm_rate": (float, 0.01, 0.5),
        "logit_c": (float, 1e-4, 1e4),
        "min_train_days": (int, 100, 10000),
        "dev_windows": (list,),
        "holdout_windows": (list,),
        "dev_focus": (list,),
        "holdout_focus": (list,),
    },
    "warn.lgbm": LGBM,
}

DATE_ORDER = [
    "market_start",
    "stock_start",
    "train_start",
    "eval_start",
    "universe",
    "covid_start",
    "covid_end",
    "end",
]


def section(cfg, name):
    node = cfg
    for part in name.split("."):
        if not isinstance(node, dict) or part not in node:
            raise ValueError(f"config.toml is missing the [{name}] section")
        node = node[part]
    return node


def check(name, key, value, rule):
    kind = rule[0]
    where = f"config.toml: {name}.{key}"
    if kind is float and isinstance(value, int) and not isinstance(value, bool):
        value = float(value)
    if isinstance(value, bool) or not isinstance(value, kind):
        raise ValueError(f"{where} should be {kind.__name__}, got {value!r}")
    if len(rule) == 3 and not rule[1] <= value <= rule[2]:
        raise ValueError(f"{where} = {value} is outside [{rule[1]}, {rule[2]}]")
    return value


def date_pair(value, where):
    if (
        not isinstance(value, list)
        or len(value) != 2
        or not all(isinstance(v, date) for v in value)
        or value[0] > value[1]
    ):
        raise ValueError(f"config.toml: {where} should be [start date, end date]")


def validate(cfg):
    for name, rules in SCHEMA.items():
        node = section(cfg, name)
        for key, rule in rules.items():
            if key not in node:
                raise ValueError(f"config.toml is missing {name}.{key}")
            node[key] = check(name, key, node[key], rule)
    d = cfg["dates"]
    for a, b in pairwise(DATE_ORDER):
        if not d[a] < d[b]:
            raise ValueError(f"config.toml: dates.{a} must come before dates.{b}")
    for item in cfg["sources"]["sec"]:
        for field in ["name", "concept", "unit", "frame"]:
            if not isinstance(item.get(field), str):
                raise ValueError(f"config.toml: every [[sources.sec]] needs a text {field}")
    last = None
    for item in cfg.get("events", []):
        if not isinstance(item.get("date"), date) or not isinstance(item.get("name"), str):
            raise ValueError("config.toml: every [[events]] needs a date and a name")
        if not d["covid_start"] <= item["date"] <= d["covid_end"]:
            raise ValueError(f"config.toml: event {item['name']} is outside the COVID window")
        if last is not None and item["date"] <= last:
            raise ValueError("config.toml: events must be in date order")
        last = item["date"]
    if not cfg.get("events"):
        raise ValueError("config.toml needs at least one [[events]] entry")
    u = cfg["universe"]
    for old, new in u["aliases"].items():
        if not isinstance(new, str) or not new:
            raise ValueError(f"config.toml: alias for {old} must be a ticker")
    for name, lag in cfg["macro"]["lags"].items():
        if name not in cfg["sources"]["fred_series"]:
            raise ValueError(f"config.toml: macro lag for {name} but it is not downloaded")
        if not isinstance(lag, int) or not 0 <= lag <= 30:
            raise ValueError(f"config.toml: macro lag for {name} must be 0 to 30 days")
    for sector, etf in u["sector_etf"].items():
        if etf not in u["sectors"]:
            raise ValueError(f"config.toml: {sector} maps to {etf}, which is not in sectors")
    if set(u["sector_names"].values()) != set(u["sector_etf"]):
        raise ValueError("config.toml: sector_names and sector_etf must cover the same sectors")
    validate_models(cfg)
    return cfg


def validate_models(cfg):
    ec = cfg["event_study"]
    if ec["min_obs"] > ec["length"]:
        raise ValueError("config.toml: event_study.min_obs cannot exceed event_study.length")
    for w in ec["windows"]:
        if len(w) != 2 or not all(isinstance(v, int) for v in w) or w[0] > w[1]:
            raise ValueError(f"config.toml: event window {w} should be [start, end] in days")
        if not -10 <= w[0] <= w[1] <= 20:
            raise ValueError(f"config.toml: event window {w} should stay within [-10, 20]")
    for pair in ec["exclude"]:
        date_pair(pair, "event_study.exclude")
    cc = cfg["crash"]
    date_pair(cc["peak_search"], "crash.peak_search")
    date_pair(cc["bear_peak_search"], "crash.bear_peak_search")
    for key, value in cfg["windows"].items():
        date_pair(value, f"windows.{key}")
    for need in ["before", "covid"]:
        if need not in cfg["windows"]:
            raise ValueError(f"config.toml: [windows] needs a {need} window")
    for part in ["vol", "rank", "warn"]:
        for key in cfg[part]["dev_windows"] + cfg[part]["holdout_windows"]:
            if key not in cfg["windows"]:
                raise ValueError(f"config.toml: {part} window {key} is not in [windows]")
    date_pair(cfg["warn"]["dev_focus"], "warn.dev_focus")
    date_pair(cfg["warn"]["holdout_focus"], "warn.holdout_focus")
    if cfg["rank"]["horizon"] != cfg["vol"]["horizon"]:
        raise ValueError("config.toml: rank.horizon and vol.horizon must match")
    vc = cfg["vol"]
    if vc["benchmark"] not in ["naive", "ewma", "garch", "gjr", "har", "harx"]:
        raise ValueError("config.toml: vol.benchmark should be one of the per stock models")
    if vc["garch"]["min_obs"] > vc["garch"]["window"]:
        raise ValueError("config.toml: vol.garch.min_obs cannot exceed vol.garch.window")
    return cfg


def load(path="config.toml"):
    path = Path(path).resolve()
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    validate(cfg)
    cfg["_root"] = path.parent
    return cfg


def folder(cfg, name):
    out = cfg["_root"] / cfg["paths"][name]
    out.mkdir(parents=True, exist_ok=True)
    return out


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


def phase(dates, cfg):
    dates = pd.DatetimeIndex(dates)
    start = pd.Timestamp(cfg["dates"]["covid_start"])
    end = pd.Timestamp(cfg["dates"]["covid_end"])
    out = np.where(dates < start, "before", np.where(dates <= end, "covid", "after"))
    return pd.Series(out, index=dates)
