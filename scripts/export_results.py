"""Export the full analysis tables as flat files for anyone who wants to explore the results.

Outputs (data/exports/, git-ignored; published as a GitHub release asset):
    daily_panel.csv        one row per (ticker, trading day), 2019-2022: returns, next-day target,
                           post counts, self-tag features, and the daily mean / max / std / slope
                           of every model's sentiment score
    post_scores.parquet    one row per (post, ticker) in the scored sample (3.5M rows): timestamp,
                           trading day, self-tag, normalized text and the score of each model
                           (fine-tuned FinBERT, zero-shot FinBERT, generic Twitter RoBERTa, VADER)
    README.txt             column descriptions

usage: python scripts/export_results.py
"""
from __future__ import annotations

import pandas as pd

from sentlead.config import load_config
from sentlead.panel import add_model_features, load_panel

MODELS = ["finbert_ft", "finbert_zeroshot", "generic", "vader"]
MODEL_NAMES = {
    "finbert_ft": "FinBERT fine-tuned on 2018 StockTwits self-tags (models/finbert-stocktwits)",
    "finbert_zeroshot": "ProsusAI/finbert, off the shelf",
    "generic": "cardiffnlp/twitter-roberta-base-sentiment-latest (generic tweet sentiment)",
    "vader": "VADER lexicon (compound score)",
}

COLUMN_DOCS = """\
daily_panel.csv: one row per (symbol, trading_day), 22 tickers, 2019-01-02 .. 2022-12-30
  symbol, trading_day        ticker and NYSE trading day
  split                      train (2019-2020), val (2021), test (2022)
  close, ret                 adjusted close; close-to-close return of trading_day
  ret_next, y_up             next day's return and 1 if it is > 0 (the prediction target)
  mkt_ret, mkt_ret_next      SPY return on the same / next day
  abn_ret_next               ret_next - mkt_ret_next
  ret_l1, ret_l2, ret_5d     lagged returns and 5-day cumulative return
  log_volume, vol_chg        log share volume and its change vs the trailing 20-day mean
  n_posts, n_users           all posts / distinct users tagging the ticker in the day's window
                             (window = after the previous close up to this day's close; after-hours
                             and weekend posts count toward the next trading day)
  n_bull, n_bear             posts the users tagged Bullish / Bearish
  bull_ratio                 n_bull / (n_bull + n_bear)
  bullishness                log((1 + n_bull) / (1 + n_bear))
  tag_disagreement           std of the +1/-1 tags
  log_posts, abn_posts       log(1 + n_posts) and its change vs the trailing 20-day mean
  <model>_mean/_max/_std/_slope   daily mean, max, std and within-day trend (per hour) of the
                             model's post scores, computed on the scored sample (<= 200 posts per
                             ticker-day)

post_scores.parquet: one row per (message_id, symbol) in the scored sample
  message_id, user_id        archive ids (user ids are anonymous)
  created_at                 post time, UTC
  trading_day, in_session    assigned trading day; True if posted during market hours
  symbol, split              ticker and split of the trading day
  self_label                 +1 Bullish, -1 Bearish, empty if the user did not tag the post
  text                       normalized post text (cashtags -> $TICKER, links -> [URL], mentions -> @USER)
  score_<model>              sentiment score in [-1, 1]: P(positive) - P(negative), or VADER compound

models:
"""


def main():
    cfg = load_config()
    proc = cfg["paths"]["processed"]
    out = cfg["paths"]["data"] / "exports"
    out.mkdir(exist_ok=True)

    panel = add_model_features(load_panel(cfg), cfg, MODELS)
    panel = panel[panel.split.isin(["train", "val", "test"])]
    first = ["symbol", "trading_day", "split", "close", "ret", "ret_next", "y_up", "mkt_ret", "mkt_ret_next",
             "abn_ret_next", "ret_l1", "ret_l2", "ret_5d", "abs_ret_5d", "log_volume", "vol_chg", "n_posts",
             "n_users", "n_bull", "n_bear", "n_after_hours", "bull_ratio", "bullishness", "tag_disagreement",
             "log_posts", "abn_posts"]
    model_cols = [f"{m}_{s}" for m in MODELS for s in ("mean", "max", "std", "slope")]
    panel = panel[first + model_cols]
    num = panel.select_dtypes("number").columns
    panel[num] = panel[num].round(6)
    panel.to_csv(out / "daily_panel.csv", index=False)
    print(f"daily_panel.csv: {len(panel):,} rows x {len(first) + len(model_cols)} columns")

    posts = pd.read_parquet(proc / "posts.parquet", columns=["message_id", "user_id", "created_at", "trading_day",
                                                              "in_session", "symbol", "split", "self_label", "text"])
    for m in MODELS:
        posts = posts.merge(pd.read_parquet(proc / f"scores_{m}.parquet").rename(columns={"score": f"score_{m}"}),
                            on="message_id", how="left")
    posts.to_parquet(out / "post_scores.parquet", index=False, compression="zstd")
    print(f"post_scores.parquet: {len(posts):,} rows")

    docs = COLUMN_DOCS + "".join(f"  {m:18s} {d}\n" for m, d in MODEL_NAMES.items())
    (out / "README.txt").write_text(docs)


if __name__ == "__main__":
    main()
