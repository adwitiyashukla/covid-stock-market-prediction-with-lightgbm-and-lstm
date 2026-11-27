import json

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from stockpred.config import folder, log

INK = "#14181b"
INK2 = "#4b5358"
MUTED = "#80878b"
GRID = "#e2e4e0"
SURFACE = "#fbfbf9"
CALM = "#c9cdc9"
NORMAL = "#8d9497"
STRESS = "#d63b3a"
POS = "#2a78d6"
NEG = "#e34948"
MODEL = {
    "har": "#2a78d6",
    "garch": "#eb6834",
    "lgbm": "#1baf7a",
    "lstm": "#eda100",
    "logit": "#2a78d6",
    "naive": "#eb6834",
}
NAMES = {
    "har": "HAR",
    "garch": "GARCH",
    "lgbm": "LightGBM",
    "lstm": "LSTM",
    "logit": "Logistic",
    "naive": "VIX only",
}


def style():
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "axes.edgecolor": GRID,
            "axes.labelcolor": INK2,
            "axes.titlecolor": INK,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "font.size": 10,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 1.8,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "savefig.facecolor": SURFACE,
        }
    )


def seismogram(res, out):
    reg = pd.read_parquet(res / "regimes_daily.parquet")
    r = reg["spx"].pct_change()
    fig, ax = plt.subplots(figsize=(11, 3.4))
    tone = {0: CALM, 1: NORMAL, 2: STRESS}
    for s, col in tone.items():
        m = (reg["state"] == s).to_numpy()
        ax.vlines(reg.index[m], 0, r[m].clip(-0.1, 0.1), color=col, linewidth=0.6)
    ax.axhline(0, color=GRID, linewidth=0.8)
    ax.set_ylim(-0.125, 0.125)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.grid(False)
    ax.set_title("Daily S&P 500 moves, colored by the regime the HMM found")
    for label, s in [("Calm", 0), ("Normal", 1), ("Stress", 2)]:
        ax.plot([], [], color=tone[s], linewidth=3, label=label)
    ax.legend(loc="upper left", ncol=3)
    i = r.loc["2020-03"].abs().idxmax()
    ax.annotate(
        "Mar 16, 2020: " + f"{r[i]:.1%}",
        (i, -0.1),
        xytext=(-150, -2),
        textcoords="offset points",
        color=INK,
        fontsize=9,
        va="center",
        arrowprops={"arrowstyle": "-", "color": MUTED},
    )
    fig.savefig(out / "seismogram.png")
    plt.close(fig)


def sectors(res, out):
    df = pd.read_parquet(res / "crash_stocks.parquet")
    g = df.groupby("sector")[["crash_return", "rebound_return"]].median()
    g = g.sort_values("crash_return", ascending=False)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    y = np.arange(len(g))
    ax.barh(
        y + 0.18, g["crash_return"], height=0.34, color=NEG, label="Crash, Feb 19 to Mar 23, 2020"
    )
    ax.barh(y - 0.18, g["rebound_return"], height=0.34, color=POS, label="Rebound, to Aug 18, 2020")
    for k, (a, b) in enumerate(zip(g["crash_return"], g["rebound_return"], strict=True)):
        ax.text(a - 0.01, k + 0.18, f"{a:.0%}", va="center", ha="right", color=INK2, fontsize=8)
        ax.text(b + 0.01, k - 0.18, f"+{b:.0%}", va="center", ha="left", color=INK2, fontsize=8)
    ax.set_yticks(y, g.index, color=INK)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-0.75, 1.05)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_title("Median stock return by sector")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    fig.savefig(out / "sectors.png")
    plt.close(fig)


def recovery(res, out):
    km = pd.read_csv(res / "crash_survival.csv")
    summary = json.loads((res / "crash_summary.json").read_text(encoding="utf-8"))
    med = {k: v for k, v in summary["median_recover_days"].items() if k != "All stocks" and v}
    fast = min(med, key=med.get)
    slow = max(med, key=med.get)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for group, col in [("All stocks", INK), (fast, POS), (slow, NEG)]:
        k = km[km["group"] == group]
        ax.step(k["day"], k["not_recovered"], where="post", color=col, label=group)
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_xlabel("Trading days after the Mar 23, 2020 bottom")
    ax.set_title("Share of stocks still below their Feb 19, 2020 price")
    ax.legend(loc="upper right")
    fig.savefig(out / "recovery.png")
    plt.close(fig)


def breakdown(res, out):
    roll = pd.read_parquet(res / "vol_roll_dev.parquet").loc["2019-07-01":"2021-06-30"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    for m in ["har", "garch", "lgbm", "lstm"]:
        ax.plot(roll.index, roll[m], color=MODEL[m], label=NAMES[m])
    ax.set_yscale("log")
    ax.axhline(1, color=MUTED, linewidth=0.8)
    ax.axvspan(pd.Timestamp("2020-02-20"), pd.Timestamp("2020-04-30"), color=STRESS, alpha=0.08)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}x")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title("Volatility forecast error against each model's calm level")
    ax.legend(loc="upper right", ncol=4)
    fig.savefig(out / "vol_breakdown.png")
    plt.close(fig)


def warning(res, out):
    d = pd.read_parquet(res / "warn_daily.parquet")
    panels = [
        ("2020-01-02", "2020-03-31", "Early 2020"),
        ("2025-02-14", "2025-04-30", "Early 2025"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
    for ax, (a, b, title) in zip(axes, panels, strict=True):
        sub = d.loc[a:b]
        for m in ["naive", "logit", "lgbm"]:
            ax.plot(sub.index, sub[f"p_{m}"], color=MODEL[m], label=NAMES[m])
        for s in sub.index[sub["episode_start"]]:
            ax.axvline(s, color=STRESS, linewidth=1)
            ax.text(s, 0.97, " VIX over 30", color=INK2, fontsize=8, va="top")
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.set_title(title)
    axes[0].legend(loc="upper left")
    fig.suptitle(
        "Chance of a VIX spike above 30 in the next ten days",
        x=0.01,
        y=1.06,
        ha="left",
        color=INK,
        fontweight="bold",
    )
    fig.savefig(out / "warning.png")
    plt.close(fig)


def run(cfg):
    res = folder(cfg, "results")
    out = folder(cfg, "charts")
    style()
    seismogram(res, out)
    sectors(res, out)
    recovery(res, out)
    breakdown(res, out)
    if (res / "warn_daily.parquet").exists():
        warning(res, out)
    log(f"charts saved in {out}")
