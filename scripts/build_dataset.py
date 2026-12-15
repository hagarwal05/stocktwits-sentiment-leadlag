"""Assemble the processed datasets from the raw downloads.

Inputs (from the download scripts):
    data/stocktwits/meta/*.parquet   (post metadata: id, user, time, self-tag, ticker)
    data/stocktwits/text/*.parquet   (text for the sampled posts)
    data/prices/prices_daily.csv
Outputs:
    data/processed/posts.parquet     one row per (post, ticker) with text, for scoring
        message_id, user_id, created_at, symbol, trading_day, in_session, self_label, is_reply,
        n_symbols, body, text (normalized: cashtags/URLs/mentions masked)
    data/processed/panel_counts.parquet   one row per (ticker, trading day), ALL posts (not just
        the text sample): n_posts, n_bull, n_bear, n_after_hours, bull_ratio, bullishness,
        tag_disagreement, plus returns: ret (same window), ret_next (target), log_volume
    data/processed/extractor_{train,dev}.parquet   2018 self-tagged posts (balanced) for FinBERT
    results/data_summary.csv        coverage table: posts per ticker and year, tag rates

usage: python scripts/build_dataset.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentlead.calendar import assign_trading_day, trading_schedule
from sentlead.config import load_config
from sentlead.stocktwits import META_SCHEMA, TEXT_SCHEMA, read_parts
from sentlead.text import clean_post, is_informative


def load_meta(cfg) -> pd.DataFrame:
    meta = read_parts(cfg["paths"]["stocktwits"] / "meta", META_SCHEMA, symbols=cfg["tickers"])
    sched = trading_schedule(cfg["stocktwits"]["start"],
                             (pd.Timestamp(cfg["stocktwits"]["end"]) + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    meta = pd.concat([meta.reset_index(drop=True),
                      assign_trading_day(meta["created_at"].reset_index(drop=True), sched)], axis=1)
    meta["self_label"] = meta.sentiment.map({"Bullish": 1.0, "Bearish": -1.0})
    return meta.dropna(subset=["trading_day"])


def panel_counts(meta: pd.DataFrame, prices: pd.DataFrame, cfg) -> pd.DataFrame:
    m = meta.assign(bull=(meta.self_label == 1).astype("int32"), bear=(meta.self_label == -1).astype("int32"),
                    after_hours=(~meta.in_session).astype("int32"))
    g = m.groupby(["symbol", "trading_day"], observed=True)
    p = g.agg(n_posts=("message_id", "size"), n_users=("user_id", "nunique"), n_bull=("bull", "sum"),
              n_bear=("bear", "sum"), n_after_hours=("after_hours", "sum")).reset_index()
    p["symbol"] = p["symbol"].astype(str)
    # Disagreement among tagged posts: std of +1/-1 tags = 2*sqrt(q(1-q)), q = bullish share.
    p["bull_ratio"] = p.n_bull / (p.n_bull + p.n_bear).replace(0, np.nan)
    p["tag_disagreement"] = 2 * np.sqrt(p.bull_ratio * (1 - p.bull_ratio))
    p["bullishness"] = np.log((1 + p.n_bull) / (1 + p.n_bear))  # Antweiler & Frank (2004)

    px = prices.rename(columns={"ticker": "symbol", "date": "trading_day"}).sort_values(["symbol", "trading_day"])
    px["ret_next"] = px.groupby("symbol")["ret"].shift(-1)
    mkt = px[px.symbol == cfg["market_ticker"]][["trading_day", "ret", "ret_next"]].rename(
        columns={"ret": "mkt_ret", "ret_next": "mkt_ret_next"})
    px = px.merge(mkt, on="trading_day", how="left")
    p = px[["symbol", "trading_day", "close", "ret", "ret_next", "log_volume", "mkt_ret", "mkt_ret_next"]].merge(
        p, on=["symbol", "trading_day"], how="left")
    p = p[p.symbol.isin(cfg["tickers"])].copy()
    counts = ["n_posts", "n_users", "n_bull", "n_bear", "n_after_hours"]
    p[counts] = p[counts].fillna(0).astype(int)
    p["y_up"] = (p.ret_next > 0).astype("Int8").where(p.ret_next.notna())
    first, last = cfg["periods"]["extractor_train"][0], cfg["periods"]["test"][1]
    return p[(p.trading_day >= first) & (p.trading_day <= last)].reset_index(drop=True)


def split_of(day: pd.Series, periods: dict) -> pd.Series:
    out = pd.Series("none", index=day.index)
    for name in ["extractor_train", "extractor_dev", "train", "val", "test"]:
        lo, hi = periods[name]
        out[(day >= lo) & (day <= hi)] = name
    return out


def main():
    cfg = load_config()
    out, per = cfg["paths"]["processed"], cfg["periods"]
    meta = load_meta(cfg)
    prices = pd.read_csv(cfg["paths"]["prices"] / "prices_daily.csv", parse_dates=["date"])

    panel = panel_counts(meta, prices, cfg)
    panel["split"] = split_of(panel.trading_day, per)
    panel.to_parquet(out / "panel_counts.parquet", index=False)
    print(f"panel_counts: {len(panel):,} ticker-days")

    # Keep exactly the sampled (post, ticker) pairs chosen in download_stocktwits.py
    # (<= cap per ticker-day), not every ticker a sampled post happens to mention.
    sel = pd.read_parquet(cfg["paths"]["stocktwits"] / "text_selection.parquet")
    text = read_parts(cfg["paths"]["stocktwits"] / "text", TEXT_SCHEMA).drop_duplicates("message_id")
    meta["symbol"] = meta["symbol"].astype(str)
    posts = meta.merge(sel.drop_duplicates(["message_id", "symbol", "purpose"]), on=["message_id", "symbol"])
    posts = posts.merge(text, on="message_id", how="inner")
    del meta, text
    posts["text"] = posts.body.map(clean_post)
    posts = posts[posts.text.map(is_informative)]
    posts["split"] = split_of(posts.trading_day, per)
    cols = ["message_id", "user_id", "created_at", "symbol", "trading_day", "in_session", "self_label",
            "is_reply", "n_symbols", "split", "body", "text"]
    study = posts[(posts.purpose == "study") & posts.split.isin(["train", "val", "test"])]
    study[cols].to_parquet(out / "posts.parquet", index=False)
    print(f"posts (study period, with text): {len(study):,}")

    # 2018 self-tagged posts for fine-tuning: one row per message, duplicate texts removed,
    # balanced Bullish/Bearish by downsampling the larger (bullish) class.
    ext = posts[(posts.purpose == "extractor") & posts.split.isin(["extractor_train", "extractor_dev"])]
    ext = ext.drop_duplicates("message_id").drop_duplicates("text")
    ext = ext.assign(label=(ext.self_label == 1).astype(int))
    for name in ["extractor_train", "extractor_dev"]:
        d = ext[ext.split == name]
        n = d.label.value_counts().min()
        d = d.groupby("label", group_keys=False).sample(n=n, random_state=cfg["sample"]["seed"])
        d[["message_id", "created_at", "symbol", "text", "label"]].to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(d):,} posts (balanced, {n:,} per class)")

    # Coverage table: posts per ticker and year, tag rates, after-hours share.
    s = panel[panel.split.isin(["train", "val", "test"])].assign(year=lambda d: d.trading_day.dt.year)
    g = s.groupby(["symbol", "year"])
    summ = g.agg(posts=("n_posts", "sum"), bull=("n_bull", "sum"), bear=("n_bear", "sum"),
                 after_hours=("n_after_hours", "sum"), median_posts_per_day=("n_posts", "median"))
    summ["tagged_frac"] = (summ.bull + summ.bear) / summ.posts
    summ["bull_share_of_tagged"] = summ.bull / (summ.bull + summ.bear)
    summ["after_hours_frac"] = summ.after_hours / summ.posts
    summ = summ[["posts", "median_posts_per_day", "tagged_frac", "bull_share_of_tagged", "after_hours_frac"]]
    summ.round(3).to_csv(cfg["paths"]["results"] / "data_summary.csv")
    print(f"wrote results/data_summary.csv; study-period (post, ticker) pairs {int(s.n_posts.sum()):,}")


if __name__ == "__main__":
    main()
