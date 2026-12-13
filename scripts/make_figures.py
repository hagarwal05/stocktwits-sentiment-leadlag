"""Figures for the report (static PNG + PDF in results/figures/).

    fig1_coverage        posts per trading day across the 22 tickers, with the low-retention window
    fig2_xcorr           corr(sentiment[t], return[t+k]) by lag k for each sentiment measure
    fig3_event_bullish   bullish share of self-tags around earnings releases, good vs bad vs neutral
    fig4_event_volume    post volume around earnings releases relative to the pre-event baseline
    fig5_prediction      test accuracy gain over the price-only baseline, with 95% bootstrap CIs

Each figure uses only the results files that exist, so it can be re-run as experiments finish.
Colors: validated categorical slots (blue, orange, aqua, yellow) for sentiment measures;
blue/red with a gray midpoint for good/bad/neutral events (a polarity, not identities).

usage: python scripts/make_figures.py
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sentlead.config import load_config
from sentlead.panel import load_panel

INK, INK2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = {"self_tags": "#2a78d6", "finbert_ft": "#eb6834", "generic": "#1baf7a", "vader": "#eda100",
          "finbert_zeroshot": "#4a3aa7"}
LABELS = {"self_tags": "Self-tags (bullish ratio)", "finbert_ft": "FinBERT fine-tuned",
          "generic": "Generic (Twitter RoBERTa)", "vader": "VADER", "finbert_zeroshot": "FinBERT zero-shot",
          "attention": "Abnormal post volume"}
POLARITY = {"good": "#2a78d6", "bad": "#e34948", "neutral": "#898781"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
    "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "legend.frameon": False, "lines.linewidth": 1.6, "savefig.dpi": 200,
})


def save(fig, out, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"{name}.{ext}", bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    print("wrote", name)


def fig_coverage(cfg, out):
    p = load_panel(cfg)
    p = p[p.split.isin(["train", "val", "test"])]
    daily = p.groupby("trading_day").n_posts.sum().rolling(20).mean() / 1000
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.axvspan(pd.Timestamp("2020-07-01"), pd.Timestamp("2021-05-31"), color=GRID, alpha=0.6, lw=0)
    ax.text(pd.Timestamp("2020-07-10"), daily.max() * 0.55, "more deleted posts\nmissing from\nthe archive",
            color=INK2, fontsize=7.5, va="top")
    ax.plot(daily.index, daily, color=SERIES["self_tags"], solid_capstyle="round")
    for s, (lo, hi) in {"train": cfg["periods"]["train"], "val": cfg["periods"]["val"],
                        "test": cfg["periods"]["test"]}.items():
        mid = pd.Timestamp(lo) + (pd.Timestamp(hi) - pd.Timestamp(lo)) / 2
        ax.text(mid, -0.18, s, transform=ax.get_xaxis_transform(), ha="center", color=INK2, fontsize=8)
        ax.axvline(pd.Timestamp(lo), color=AXIS, lw=0.8)
    ax.set_ylabel("posts per trading day (thousands,\n20-day mean, 22 tickers)")
    ax.set_ylim(bottom=0)
    save(fig, out, "fig1_coverage")


def fig_xcorr(cfg, out):
    x = pd.read_csv(cfg["paths"]["results"] / "leadlag_xcorr.csv")
    x = x[(x["sample"] == "2019-2021") & (x.group == "all") & (x.measure != "attention")]
    measures = [m for m in SERIES if m in set(x.measure) and m != "finbert_zeroshot"]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    for m in measures:
        d = x[x.measure == m].sort_values("lag")
        ax.fill_between(d.lag, d["corr"] - 1.96 * d.se, d["corr"] + 1.96 * d.se, color=SERIES[m], alpha=0.10, lw=0)
        ax.plot(d.lag, d["corr"], color=SERIES[m], marker="o", ms=4.5, mec=SURFACE, mew=1.2, label=LABELS[m])
    ax.set_xticks(range(-5, 6))
    ax.set_xlabel("lag k (trading days): return on day t + k")
    ax.set_ylabel("corr(sentiment on day t, return t + k)")
    ax.text(-4.9, ax.get_ylim()[1] * 0.92, "returns came first\n(sentiment lags)", color=INK2, fontsize=7.5, va="top")
    ax.text(4.9, ax.get_ylim()[1] * 0.92, "sentiment came first\n(sentiment leads)", color=INK2, fontsize=7.5,
            va="top", ha="right")
    if len(measures) > 1:  # a single series is named by the axis label instead of a legend
        ax.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=min(4, len(measures)), fontsize=8)
    else:
        ax.set_ylabel(f"corr({LABELS[measures[0]].lower()} on day t,\nreturn t + k)")
    save(fig, out, "fig2_xcorr")


def fig_events(cfg, out):
    h = pd.read_csv(cfg["paths"]["results"] / "event_study_hourly.csv")
    summ = pd.read_csv(cfg["paths"]["results"] / "event_study_summary.csv").set_index("label")
    order = ["good", "neutral", "bad"]

    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.axvline(0, color=AXIS, lw=0.8)
    for lab in order:
        d = h[(h.label == lab)].dropna(subset=["bull_share"]).drop_duplicates("rel_hour").sort_values("rel_hour")
        d = d.assign(mid=d.rel_hour + 3)
        ax.plot(d.mid, d.bull_share, color=POLARITY[lab], marker="o", ms=4.5, mec=SURFACE, mew=1.2,
                label=f"{lab} (n = {int(summ.loc[lab, 'events'])}, mean AR {summ.loc[lab, 'mean_ar']:+.1%})")
        ax.text(d.mid.iloc[-1] + 1.5, d.bull_share.iloc[-1], lab, color=INK2, fontsize=8, va="center")
    ax.set_xlabel("hours relative to the earnings release (SEC acceptance time)")
    ax.set_ylabel("bullish share of self-tagged posts\n(6-hour bins)")
    ax.set_xlim(-50, 56)
    ax.legend(loc="lower left", fontsize=8)
    save(fig, out, "fig3_event_bullish")

    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    ax.axvline(0, color=AXIS, lw=0.8)
    for lab in order:
        d = h[h.label == lab].sort_values("rel_hour")
        ax.plot(d.rel_hour, d.rel_volume, color=POLARITY[lab], label=lab, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("hours relative to the earnings release")
    ax.set_ylabel("posts per hour / pre-event\nmedian hourly posts")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, out, "fig4_event_volume")


def fig_prediction(cfg, out):
    path = cfg["paths"]["results"] / "prediction_vs_price.csv"
    if not path.exists():
        return
    c = pd.read_csv(path)
    c = c[(c.target == "raw") & (c.classifier == "logistic")].reset_index(drop=True)
    c = c.iloc[::-1].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(c) + 1.0))
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.errorbar(c.acc_diff * 100, c.index, xerr=[(c.acc_diff - c.ci_low) * 100, (c.ci_high - c.acc_diff) * 100],
                fmt="o", color=SERIES["self_tags"], ms=5, mec=SURFACE, mew=1.2, elinewidth=1.4, capsize=0)
    def name(f):
        parts = ["Self-tags" if p == "tags" else LABELS[p] for p in f.split("+")]
        return "price + " + " + ".join(parts)
    ax.set_yticks(c.index, [name(f) for f in c.features])
    ax.set_xlabel("2022 test accuracy minus price-only logistic baseline\n"
                  "(percentage points, 95% CI from a day-block bootstrap)")
    ax.grid(axis="y", visible=False)
    save(fig, out, "fig5_prediction")


def main():
    cfg = load_config()
    out = cfg["paths"]["results"] / "figures"
    out.mkdir(exist_ok=True)
    fig_coverage(cfg, out)
    fig_xcorr(cfg, out)
    fig_events(cfg, out)
    fig_prediction(cfg, out)


if __name__ == "__main__":
    main()
