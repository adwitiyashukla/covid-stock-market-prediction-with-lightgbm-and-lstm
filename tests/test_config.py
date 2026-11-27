import copy
import tomllib
from datetime import date
from pathlib import Path

import pytest

from stockpred.config import load, phase, validate

ROOT = Path(__file__).resolve().parents[1]


def raw():
    with open(ROOT / "config.toml", "rb") as f:
        return tomllib.load(f)


def test_config_loads():
    cfg = load(ROOT / "config.toml")
    assert cfg["dates"]["covid_start"] == date(2020, 1, 1)
    assert len(cfg["events"]) >= 10
    assert cfg["_root"] == ROOT


def test_dates_must_be_in_order():
    cfg = raw()
    cfg["dates"]["covid_end"] = date(2019, 6, 1)
    with pytest.raises(ValueError, match="must come before"):
        validate(cfg)


def test_range_is_checked():
    cfg = raw()
    cfg["universe"]["min_coverage"] = 1.5
    with pytest.raises(ValueError, match="outside"):
        validate(cfg)


def test_type_is_checked():
    cfg = raw()
    cfg["vol"]["horizon"] = "five"
    with pytest.raises(ValueError, match="should be int"):
        validate(cfg)


def test_event_outside_covid_window():
    cfg = raw()
    cfg["events"] = copy.deepcopy(cfg["events"]) + [{"date": date(2024, 1, 2), "name": "late"}]
    with pytest.raises(ValueError, match="outside the COVID window"):
        validate(cfg)


def test_unknown_window_is_rejected():
    cfg = raw()
    cfg["vol"]["dev_windows"] = ["before", "nope"]
    with pytest.raises(ValueError, match="nope"):
        validate(cfg)


def test_phase_labels():
    cfg = load(ROOT / "config.toml")
    p = phase(["2019-12-31", "2020-01-02", "2022-12-30", "2023-01-03"], cfg)
    assert p.tolist() == ["before", "covid", "covid", "after"]
