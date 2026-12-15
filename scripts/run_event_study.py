"""Earnings event study: hourly sentiment and post volume around earnings releases.

Uses ALL posts (post metadata, not only the scored sample), at hourly resolution, around the
SEC acceptance time of each quarterly earnings release in the study period.
For each event and each hour h in [-48, +48] relative to the release:
    posts per hour (normalized by the ticker's median hourly volume in the 30 days before),
    bullish share of self-tagged posts.
Events are grouped by the price reaction: good (abnormal return >= +3%), bad (<= -3%), neutral.
If posts carry information, sentiment should split by good/bad only AFTER the release; if it
splits before, posters anticipated the news (or there was leakage in our alignment).

Outputs: results/event_study_hourly.csv (mean curves by group), results/event_study_summary.csv

usage: python scripts/run_event_study.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentlead.config import load_config
from sentlead.stocktwits import META_SCHEMA, read_parts

WINDOW_H = 48
BASELINE_DAYS = 30


def main():
    cfg = load_config()
    ev = pd.read_csv(cfg["paths"]["events"] / "earnings_events.csv", parse_dates=["reaction_day"])
    ev = ev[(ev.event_type == "earnings") & (ev.reaction_day >= cfg["periods"]["train"][0])
            & (ev.reaction_day <= cfg["periods"]["test"][1])].copy()
    ev["t0"] = pd.to_datetime(ev.announced_et, utc=True).dt.floor("h")

    meta = read_parts(cfg["paths"]["stocktwits"] / "meta", META_SCHEMA,
                      columns=["created_at", "sentiment", "symbol"], symbols=sorted(ev.ticker.unique()))
    meta["symbol"] = meta.symbol.astype(str)
    meta["hour"] = meta.created_at.dt.floor("h")
    meta["bull"] = (meta.sentiment == "Bullish").astype(int)
    meta["bear"] = (meta.sentiment == "Bearish").astype(int)
    hourly = meta.groupby(["symbol", "hour"]).agg(n=("bull", "size"), bull=("bull", "sum"), bear=("bear", "sum"))

    rows = []
    for e in ev.itertuples():
        h = hourly.loc[e.ticker]
        base = h.loc[e.t0 - pd.Timedelta(days=BASELINE_DAYS + 2): e.t0 - pd.Timedelta(days=2)]
        full = pd.date_range(e.t0 - pd.Timedelta(days=BASELINE_DAYS + 2), e.t0 - pd.Timedelta(days=2), freq="h")
        base_med = base.n.reindex(full, fill_value=0).median()
        win = h.reindex(pd.date_range(e.t0 - pd.Timedelta(hours=WINDOW_H), e.t0 + pd.Timedelta(hours=WINDOW_H),
                                      freq="h"), fill_value=0)
        rel = ((win.index - e.t0) / pd.Timedelta(hours=1)).astype(int)
        rows.append(pd.DataFrame({
            "ticker": e.ticker, "announced_et": e.announced_et, "label": e.label, "ar": e.ar_reaction,
            "rel_hour": rel, "n": win.n.to_numpy(), "bull": win.bull.to_numpy(), "bear": win.bear.to_numpy(),
            "rel_volume": win.n.to_numpy() / max(base_med, 1.0),
        }))
    d = pd.concat(rows, ignore_index=True)

    # Mean curves by reaction group; bullish share pooled over 6-hour bins for stability.
    d["bin6"] = (np.floor(d.rel_hour / 6) * 6).astype(int)
    curves = d.groupby(["label", "rel_hour"]).agg(rel_volume=("rel_volume", "mean"), n_events=("ticker", "size"))
    tags = d.groupby(["label", "bin6"])[["bull", "bear"]].sum()
    tags["bull_share"] = tags.bull / (tags.bull + tags.bear)
    res = cfg["paths"]["results"]
    curves.reset_index().merge(tags.bull_share.reset_index().rename(columns={"bin6": "rel_hour"}),
                               on=["label", "rel_hour"], how="left").to_csv(res / "event_study_hourly.csv",
                                                                            index=False)

    # Per-event bullish share before ([-24, 0)) and after ([0, +24)) the release.
    def share(x):
        return x.bull.sum() / max(1, x.bull.sum() + x.bear.sum())
    per = d.groupby(["ticker", "announced_et", "label", "ar"]).apply(
        lambda x: pd.Series({"bull_pre": share(x[(x.rel_hour >= -24) & (x.rel_hour < 0)]),
                             "bull_post": share(x[(x.rel_hour >= 0) & (x.rel_hour < 24)]),
                             "vol_pre": x[(x.rel_hour >= -24) & (x.rel_hour < 0)].rel_volume.mean(),
                             "vol_post": x[(x.rel_hour >= 0) & (x.rel_hour < 24)].rel_volume.mean()}),
        include_groups=False).reset_index()
    per["bull_change"] = per.bull_post - per.bull_pre
    summ = per.groupby("label").agg(events=("ticker", "size"), mean_ar=("ar", "mean"),
                                    bull_pre=("bull_pre", "mean"), bull_post=("bull_post", "mean"),
                                    bull_change=("bull_change", "mean"), vol_pre=("vol_pre", "mean"),
                                    vol_post=("vol_post", "mean"))
    summ["corr_ar_vs_bull_change"] = per[["ar", "bull_change"]].corr().iloc[0, 1]
    summ["corr_ar_vs_bull_pre"] = per[["ar", "bull_pre"]].corr().iloc[0, 1]
    summ.to_csv(res / "event_study_summary.csv")
    per.to_csv(res / "event_study_per_event.csv", index=False)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
