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


def _slope(hours: np.ndarray, scores: np.ndarray, min_posts: int = 5) -> float:
    """OLS slope of score on post time (hours), i.e. is sentiment rising into the close?"""
    if len(scores) < min_posts or np.ptp(hours) == 0:
        return np.nan
    return float(np.polyfit(hours, scores, 1)[0])


def daily_features(posts: pd.DataFrame, score_cols: list[str]) -> pd.DataFrame:
    posts = posts.dropna(subset=["trading_day"]).copy()
    posts["hours"] = pd.to_datetime(posts["created_at"], utc=True).astype("int64") / 3.6e12
    g = posts.groupby(["symbol", "trading_day"], sort=True)

    out = pd.DataFrame({
        "n_posts": g.size(),
        "n_bull": g["self_label"].apply(lambda s: (s == 1).sum()),
        "n_bear": g["self_label"].apply(lambda s: (s == -1).sum()),
        "tag_disagreement": g["self_label"].std(ddof=0),
    })
    tagged = out["n_bull"] + out["n_bear"]
    out["bull_ratio"] = out["n_bull"] / tagged.replace(0, np.nan)
    out["bullishness"] = np.log((1 + out["n_bull"]) / (1 + out["n_bear"]))
    out["log_posts"] = np.log1p(out["n_posts"])

    for col in score_cols:
        m = col.removeprefix("score_")
        out[f"{m}_mean"] = g[col].mean()
        out[f"{m}_max"] = g[col].max()
        out[f"{m}_std"] = g[col].std(ddof=0)
        out[f"{m}_slope"] = g.apply(lambda d, c=col: _slope(d["hours"].to_numpy(), d[c].to_numpy()))

    out = out.reset_index()
    # Abnormal attention: today's log volume minus the ticker's trailing 20-day mean (past only).
    trailing = out.groupby("symbol")["log_posts"].transform(
        lambda s: s.shift(1).rolling(20, min_periods=5).mean()
    )
    out["abn_posts"] = out["log_posts"] - trailing
    return out
