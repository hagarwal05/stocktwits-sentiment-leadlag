"""Aggregate post-level sentiment into a ticker x trading-day panel.

Input: one row per (post, ticker) with columns
    symbol, trading_day, created_at (UTC), self_label (+1 Bullish, -1 Bearish, NaN untagged),
    and one `score_<model>` column per sentiment model, each in [-1, 1]
    (P(positive) - P(negative) for classifiers, compound score for VADER).

Output: one row per (symbol, trading_day) with the proposal's features:
    volume      n_posts, log_posts, abn_posts (log volume vs. trailing 20-day mean)
    self-labels n_bull, n_bear, bull_ratio, bullishness (Antweiler & Frank 2004),
                tag_disagreement (std of +/-1 tags, Cookson & Niessner 2020)
    per model   <m>_mean, <m>_max, <m>_slope (within-window trend), <m>_std (disagreement)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MIN_POSTS_SLOPE = 5


def daily_features(posts: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    keys = ["symbol", "trading_day"]
    posts = posts.dropna(subset=["trading_day"])
    hours = pd.to_datetime(posts["created_at"], utc=True).dt.as_unit("ns").astype("int64").to_numpy() / 3.6e12
    d = pd.DataFrame({
        "symbol": posts["symbol"].astype(str).to_numpy(),
        "trading_day": posts["trading_day"].to_numpy(),
        "bull": (posts["self_label"] == 1).to_numpy(dtype=float),
        "bear": (posts["self_label"] == -1).to_numpy(dtype=float),
        "hours": hours,
    })
    for col in score_cols:
        d[col] = posts[col].to_numpy(dtype=float)
    g = d.groupby(keys, sort=True)

    out = g.agg(n_posts=("hours", "size"), n_bull=("bull", "sum"), n_bear=("bear", "sum"))
    out["bull_ratio"] = out["n_bull"] / (out["n_bull"] + out["n_bear"]).replace(0, np.nan)
    out["tag_disagreement"] = 2 * np.sqrt(out["bull_ratio"] * (1 - out["bull_ratio"]))
    out["bullishness"] = np.log((1 + out["n_bull"]) / (1 + out["n_bear"]))
    out["log_posts"] = np.log1p(out["n_posts"])

    # Within-window OLS slope of score on time (per hour): is sentiment rising into the close?
    # Computed from grouped sums after centering time within each group.
    d["h"] = d["hours"] - g["hours"].transform("mean")
    for col in score_cols:
        m = col.removeprefix("score_")
        ok = d[col].notna()
        x = d.loc[ok, ["h", col]].assign(hs=lambda t: t["h"] * t[col], hh=lambda t: t["h"] ** 2)
        x[keys] = d.loc[ok, keys]
        s = x.groupby(keys)
        sums = s[["h", col, "hs", "hh"]].sum()
        n = s.size()
        cov = sums["hs"] - sums["h"] * sums[col] / n
        var = sums["hh"] - sums["h"] ** 2 / n
        slope = (cov / var.where(var > 0)).where(n >= MIN_POSTS_SLOPE)
        out[f"{m}_mean"] = s[col].mean()
        out[f"{m}_max"] = s[col].max()
        out[f"{m}_std"] = s[col].std(ddof=0)
        out[f"{m}_slope"] = slope

    out = out.reset_index()
    # Abnormal attention: today's log volume minus the ticker's trailing 20-day mean (past only).
    trailing = out.groupby("symbol")["log_posts"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    out["abn_posts"] = out["log_posts"] - trailing
    return out
