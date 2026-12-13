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
import itertools

import numpy as np
import pandas as pd

from sentlead.config import load_config
from sentlead.evaluate import direction_metrics, paired_bootstrap
from sentlead.models import MLP, Logistic, MajorityClass
from sentlead.panel import PRICE_FEATURES, TAG_FEATURES, add_model_features, load_panel, model_feature_cols

GRIDS = {
    "logistic": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)],
    "mlp": [{"hidden": h, "dropout": d, "weight_decay": w, "epochs": 30}
            for h, d, w in itertools.product((16, 64), (0.2, 0.5), (1e-3, 1e-2))],
}
CLASSES = {"logistic": Logistic, "mlp": MLP}


def feature_sets(models: list[str]) -> dict[str, list[str]]:
    sets = {"price": PRICE_FEATURES, "tags": PRICE_FEATURES + TAG_FEATURES}
    for m in models:
        sets[m] = PRICE_FEATURES + model_feature_cols([m])
        sets[f"tags+{m}"] = PRICE_FEATURES + TAG_FEATURES + model_feature_cols([m])
    return sets


def fit_eval(clf, params, X_fit, y_fit, X_eval, y_eval):
    m = CLASSES[clf](**params).fit(X_fit, y_fit)
    p = m.predict_proba(X_eval)
    return p, direction_metrics(y_eval, p)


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
        trva = pd.concat([tr, va])
        y = {k: d[ycol].astype(int).to_numpy() for k, d in [("tr", tr), ("va", va), ("te", te), ("trva", trva)]}

        maj = MajorityClass().fit(None, y["trva"])
        p_maj = maj.predict_proba(te)
        metrics.append({"target": tname, "features": "majority", "classifier": "majority", "params": "",
                        "split": "test", **direction_metrics(y["te"], p_maj)})
        preds = {("majority", "majority"): p_maj}

        for fname, cols in feature_sets(args.models).items():
            X = {k: d[cols].to_numpy(dtype=float) for k, d in [("tr", tr), ("va", va), ("te", te), ("trva", trva)]}
            for clf, grid in GRIDS.items():
                best = None
                for params in grid:
                    params = {**params, "seed": args.seed} if clf == "mlp" else params
                    _, mv = fit_eval(clf, params, X["tr"], y["tr"], X["va"], y["va"])
                    if best is None or mv["auc"] > best[1]["auc"]:
                        best = (params, mv)
                params, mv = best
                metrics.append({"target": tname, "features": fname, "classifier": clf, "params": str(params),
                                "split": "val", **mv})
                p_te, mt = fit_eval(clf, params, X["trva"], y["trva"], X["te"], y["te"])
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
