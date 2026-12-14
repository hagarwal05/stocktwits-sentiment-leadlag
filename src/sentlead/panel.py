"""Load the ticker x day panel and attach model-sentiment features and lagged predictors.

Every predictor for target y_up[t] = 1[r(t+1) > 0] is known by the close of day t:
same-window sentiment (posts up to the close of t), r(t), r(t-1), ..., volume up to t.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentlead.features import daily_features

PRICE_FEATURES = ["ret", "ret_l1", "ret_l2", "ret_5d", "mkt_ret", "vol_chg", "abs_ret_5d"]
TAG_FEATURES = ["bull_ratio", "bullishness", "tag_disagreement", "log_posts", "abn_posts"]


def load_panel(cfg) -> pd.DataFrame:
    p = pd.read_parquet(cfg["paths"]["processed"] / "panel_counts.parquet").sort_values(["symbol", "trading_day"])
    g = p.groupby("symbol")
    p["ret_l1"] = g["ret"].shift(1)
    p["ret_l2"] = g["ret"].shift(2)
    p["ret_5d"] = g["ret"].transform(lambda s: s.rolling(5).sum())
    p["abs_ret_5d"] = g["ret"].transform(lambda s: s.abs().rolling(5).mean())
    p["vol_chg"] = p["log_volume"] - g["log_volume"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    p["log_posts"] = np.log1p(p["n_posts"])
    p["abn_posts"] = p["log_posts"] - g["log_posts"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    p["abn_ret_next"] = p["ret_next"] - p["mkt_ret_next"]
    return p.reset_index(drop=True)


def add_model_features(panel: pd.DataFrame, cfg, names: list[str], cutoff_minutes: int = 0) -> pd.DataFrame:
    """Join daily mean/max/std/slope of each model's post scores (posts.parquet sample).

    cutoff_minutes > 0 re-assigns posts to trading days with the cutoff moved that many minutes
    before the close (robustness check); 0 uses the trading days stored in posts.parquet.
    """
    proc = cfg["paths"]["processed"]
    posts = pd.read_parquet(proc / "posts.parquet", columns=["message_id", "symbol", "trading_day", "created_at",
                                                              "self_label"])
    if cutoff_minutes:
        from sentlead.calendar import assign_trading_day, trading_schedule

        sched = trading_schedule(cfg["stocktwits"]["start"], (pd.Timestamp(cfg["stocktwits"]["end"])
                                                             + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
        posts["trading_day"] = assign_trading_day(posts["created_at"], sched,
                                                  cutoff_minutes=cutoff_minutes)["trading_day"].to_numpy()
    for n in names:
        s = pd.read_parquet(proc / f"scores_{n}.parquet").rename(columns={"score": f"score_{n}"})
        posts = posts.merge(s, on="message_id", how="left")
    feats = daily_features(posts, [f"score_{n}" for n in names])
    keep = ["symbol", "trading_day"] + [c for c in feats.columns
                                        if any(c.startswith(f"{n}_") for n in names)]
    return panel.merge(feats[keep], on=["symbol", "trading_day"], how="left")


def model_feature_cols(names: list[str], stats=("mean", "max", "std", "slope")) -> list[str]:
    return [f"{n}_{s}" for n in names for s in stats]
