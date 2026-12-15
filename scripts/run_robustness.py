"""Robustness checks for the lead/lag and prediction results.

1. Earlier text cutoff. All posts are re-assigned to trading days with the cutoff moved 15 minutes
   before the close (15:45 ET; 12:45 on half days), so day t's sentiment excludes posts
   from the last 15 minutes of the session (self-tag counts and FinBERT features both recomputed).
2. Low-coverage window removed. Drop 2020-07-01 .. 2021-05-31, when the archive is missing
   12-25% of posts (deleted before the scrape).
3. Meme vs non-meme tickers. GME and AMC separately from the other 20.

For each variant: lead/lag cross-correlation at k = -1, 0, +1, the two Granger tests (3 lags),
and the prediction comparison (price vs price + self-tags vs price + fine-tuned FinBERT,
logistic regression, same tune-on-2021 / test-on-2022 protocol). Removing the low-coverage
window also shrinks the training (2020) and validation (2021) years; the test year is unchanged.

Output: results/robustness.csv

usage: python scripts/run_robustness.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from sentlead.calendar import assign_trading_day, trading_schedule
from sentlead.config import load_config
from sentlead.evaluate import paired_bootstrap
from sentlead.experiment import tune_and_test
from sentlead.leadlag import cross_correlation, granger_panel
from sentlead.panel import PRICE_FEATURES, TAG_FEATURES, add_model_features, load_panel, model_feature_cols
from sentlead.stocktwits import META_SCHEMA, read_parts

LOW_COVERAGE = ("2020-07-01", "2021-05-31")
MEME = ["GME", "AMC"]
CUTOFF_MINUTES = 15


def tag_counts_with_cutoff(cfg, minutes: int) -> pd.DataFrame:
    """Recompute n_posts / n_bull / n_bear per (symbol, trading day) with an earlier cutoff."""
    meta = read_parts(cfg["paths"]["stocktwits"] / "meta", META_SCHEMA,
                      columns=["created_at", "sentiment", "symbol"], symbols=cfg["tickers"])
    sched = trading_schedule(cfg["stocktwits"]["start"],
                             (pd.Timestamp(cfg["stocktwits"]["end"]) + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    meta["trading_day"] = assign_trading_day(meta["created_at"], sched, cutoff_minutes=minutes)["trading_day"].to_numpy()
    meta = meta.assign(symbol=meta.symbol.astype(str), bull=(meta.sentiment == "Bullish").astype(int),
                       bear=(meta.sentiment == "Bearish").astype(int))
    c = meta.groupby(["symbol", "trading_day"]).agg(n_posts=("bull", "size"), n_bull=("bull", "sum"),
                                                     n_bear=("bear", "sum")).reset_index()
    return c


def apply_counts(panel: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    p = panel.drop(columns=["n_posts", "n_bull", "n_bear"]).merge(counts, on=["symbol", "trading_day"], how="left")
    p[["n_posts", "n_bull", "n_bear"]] = p[["n_posts", "n_bull", "n_bear"]].fillna(0)
    p["bull_ratio"] = p.n_bull / (p.n_bull + p.n_bear).replace(0, np.nan)
    p["tag_disagreement"] = 2 * np.sqrt(p.bull_ratio * (1 - p.bull_ratio))
    p["bullishness"] = np.log((1 + p.n_bull) / (1 + p.n_bear))
    p["log_posts"] = np.log1p(p.n_posts)
    p = p.sort_values(["symbol", "trading_day"])
    trailing = p.groupby("symbol")["log_posts"].transform(lambda s: s.shift(1).rolling(20, min_periods=5).mean())
    p["abn_posts"] = p.log_posts - trailing
    return p.reset_index(drop=True)


def leadlag_rows(d: pd.DataFrame, variant: str) -> list[dict]:
    rows = []
    for mname, col in [("self_tags", "bull_ratio"), ("finbert_ft", "finbert_ft_mean")]:
        if col not in d or d[col].notna().sum() == 0:
            continue
        dd = d.dropna(subset=[col, "ret"])
        cc = cross_correlation(dd, col, "ret", max_lag=1).set_index("lag")
        fwd = granger_panel(dd, x=col, y="ret", p=3, controls=["mkt_ret"])
        back = granger_panel(dd, x="ret", y=col, p=3, controls=["mkt_ret"])
        rows.append({"variant": variant, "measure": mname, "n_ticker_days": len(dd),
                     "corr_k-1": cc.loc[-1, "corr"], "corr_k0": cc.loc[0, "corr"], "corr_k+1": cc.loc[1, "corr"],
                     "p_k+1": cc.loc[1, "p_value"],
                     "granger_sent_to_ret_p": fwd["p_value"], "granger_ret_to_sent_p": back["p_value"]})
    return rows


def prediction_rows(d: pd.DataFrame, variant: str) -> list[dict]:
    d = d.dropna(subset=["y_up", "ret_l2"])
    tr, va, te = (d[d.split == s] for s in ("train", "val", "test"))
    if min(len(tr), len(va), len(te)) == 0:
        return []
    sets = {"price": PRICE_FEATURES, "tags": PRICE_FEATURES + TAG_FEATURES,
            "finbert_ft": PRICE_FEATURES + model_feature_cols(["finbert_ft"])}
    preds, rows = {}, []
    for fname, cols in sets.items():
        _, mv, mt, p = tune_and_test(tr, va, te, cols, "y_up", "logistic")
        preds[fname] = p
        rows.append({"variant": variant, "features": fname, "val_auc": mv["auc"], "test_acc": mt["accuracy"],
                     "test_auc": mt["auc"], "n_test": mt["n"]})
    y = te.y_up.astype(int).to_numpy()
    for r in rows:
        if r["features"] != "price":
            b = paired_bootstrap(y, (preds[r["features"]] >= 0.5).astype(int), (preds["price"] >= 0.5).astype(int),
                                 te.trading_day)
            r.update({"acc_diff_vs_price": b["acc_diff"], "ci_low": b["ci_low"], "ci_high": b["ci_high"]})
    return rows


def main():
    cfg = load_config()
    base = add_model_features(load_panel(cfg), cfg, ["finbert_ft"])
    base = base[base.split.isin(["train", "val", "test"])]
    study = lambda d: d[d.split.isin(["train", "val"])]  # noqa: E731  (lead/lag on 2019-2021)

    cut = apply_counts(load_panel(cfg), tag_counts_with_cutoff(cfg, CUTOFF_MINUTES))
    cut = add_model_features(cut, cfg, ["finbert_ft"], cutoff_minutes=CUTOFF_MINUTES)
    cut = cut[cut.split.isin(["train", "val", "test"])]
    lo, hi = pd.Timestamp(LOW_COVERAGE[0]), pd.Timestamp(LOW_COVERAGE[1])
    no_gap = base[~base.trading_day.between(lo, hi)]

    variants = {
        "baseline (16:00 cutoff, all tickers)": base,
        f"cutoff {CUTOFF_MINUTES} min before close": cut,
        "low-coverage window 2020-07..2021-05 removed": no_gap,
        "non-meme tickers (20)": base[~base.symbol.isin(MEME)],
        "meme tickers (GME, AMC)": base[base.symbol.isin(MEME)],
    }
    ll, pr = [], []
    for name, d in variants.items():
        ll += leadlag_rows(study(d), name)
        pr += prediction_rows(d, name)
        print("done", name, flush=True)
    res = pd.concat([pd.DataFrame(ll).assign(analysis="leadlag_2019_2021"),
                     pd.DataFrame(pr).assign(analysis="prediction_test_2022")], ignore_index=True)
    res.to_csv(cfg["paths"]["results"] / "robustness.csv", index=False)
    pd.set_option("display.width", 200)
    print(pd.DataFrame(ll).round(4).to_string(index=False))
    print(pd.DataFrame(pr).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
