"""Next-day direction prediction: baselines vs. sentiment feature sets.

Target: y_up[t] = 1[r(t+1) > 0] (raw) and, as a robustness check, 1[r(t+1) - r_SPY(t+1) > 0]
(abnormal; SPY and QQQ excluded). All features are known at the close of day t.

Feature sets (each = price features + one sentiment block, so differences isolate the text):
    majority      Baseline 1: most frequent training class
    price         Baseline 2: lagged returns, market return, volume change
    tags          price + self-tag features (bullish ratio, bullishness, disagreement, attention)
    <model>       price + daily mean/max/std/slope of that model's post scores
                  (generic = Baseline 3; finbert_ft = proposed; finbert_zeroshot, vader = ablations)
    tags+<model>  price + tags + model block

Protocol: fit on train (2019-2020), choose hyperparameters on val (2021), refit on train+val with
the chosen setting, evaluate once on test (2022). Differences vs. the price baseline get a 95% CI
from a block bootstrap over trading days.

Outputs: results/prediction_metrics.csv, results/prediction_vs_price.csv,
         results/predictions_test.parquet (per-row test predictions for error analysis)

usage: python scripts/run_prediction.py [--models finbert_ft generic finbert_zeroshot vader]
"""
from __future__ import annotations

import argparse

import pandas as pd

from sentlead.config import load_config
from sentlead.evaluate import direction_metrics, paired_bootstrap
from sentlead.experiment import GRIDS, tune_and_test
from sentlead.models import MajorityClass
from sentlead.panel import PRICE_FEATURES, TAG_FEATURES, add_model_features, load_panel, model_feature_cols


def feature_sets(models: list[str]) -> dict[str, list[str]]:
    sets = {"price": PRICE_FEATURES, "tags": PRICE_FEATURES + TAG_FEATURES}
    for m in models:
        sets[m] = PRICE_FEATURES + model_feature_cols([m])
        sets[f"tags+{m}"] = PRICE_FEATURES + TAG_FEATURES + model_feature_cols([m])
    return sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = load_config()
    panel = load_panel(cfg)
    if args.models:
        panel = add_model_features(panel, cfg, args.models)
    panel["y_abn"] = (panel.abn_ret_next > 0).astype(float).where(panel.abn_ret_next.notna())
    targets = {"raw": ("y_up", panel), "abnormal": ("y_abn", panel[~panel.symbol.isin(["SPY", "QQQ"])])}

    metrics, compare, test_preds = [], [], []
    for tname, (ycol, data) in targets.items():
        data = data[data.split.isin(["train", "val", "test"])].dropna(subset=[ycol, "ret_l2"])
        tr, va, te = (data[data.split == s] for s in ("train", "val", "test"))
        y = {"te": te[ycol].astype(int).to_numpy(), "trva": pd.concat([tr, va])[ycol].astype(int).to_numpy()}

        maj = MajorityClass().fit(None, y["trva"])
        p_maj = maj.predict_proba(te)
        metrics.append({"target": tname, "features": "majority", "classifier": "majority", "params": "",
                        "split": "test", **direction_metrics(y["te"], p_maj)})
        preds = {("majority", "majority"): p_maj}

        for fname, cols in feature_sets(args.models).items():
            for clf in GRIDS:
                params, mv, mt, p_te = tune_and_test(tr, va, te, cols, ycol, clf, seed=args.seed)
                metrics.append({"target": tname, "features": fname, "classifier": clf, "params": str(params),
                                "split": "val", **mv})
                metrics.append({"target": tname, "features": fname, "classifier": clf, "params": str(params),
                                "split": "test", **mt})
                preds[(fname, clf)] = p_te
                print(f"[{tname}] {fname:24s} {clf:8s} val auc {mv['auc']:.3f} | test acc {mt['accuracy']:.3f} "
                      f"auc {mt['auc']:.3f}", flush=True)

        for (fname, clf), p in preds.items():
            if fname in ("price", "majority"):
                continue
            ref = preds[("price", clf)]
            b = paired_bootstrap(y["te"], (p >= 0.5).astype(int), (ref >= 0.5).astype(int), te.trading_day,
                                 seed=args.seed)
            compare.append({"target": tname, "features": fname, "classifier": clf, **b})
        if tname == "raw":
            out = te[["symbol", "trading_day", "ret_next", ycol]].copy()
            for (fname, clf), p in preds.items():
                out[f"p_{fname}_{clf}"] = p
            test_preds.append(out)

    res = cfg["paths"]["results"]
    pd.DataFrame(metrics).to_csv(res / "prediction_metrics.csv", index=False)
    pd.DataFrame(compare).to_csv(res / "prediction_vs_price.csv", index=False)
    pd.concat(test_preds).to_parquet(cfg["paths"]["processed"] / "predictions_test.parquet", index=False)
    m = pd.DataFrame(metrics)
    print(m[(m.split == "test")].pivot_table(index=["target", "features"], columns="classifier",
                                             values=["accuracy", "auc"]).round(3))


if __name__ == "__main__":
    main()
