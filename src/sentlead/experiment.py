"""Shared train / tune / test protocol for the direction classifiers.

Fit on train, pick hyperparameters by validation AUC, refit on train + val with the chosen
setting, and evaluate once on test. Used by run_prediction.py and run_robustness.py so every
experiment follows exactly the same protocol.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from sentlead.evaluate import direction_metrics
from sentlead.models import MLP, Logistic

GRIDS = {
    "logistic": [{"C": c} for c in (0.001, 0.01, 0.1, 1.0)],
    "mlp": [{"hidden": h, "dropout": d, "weight_decay": w, "epochs": 30}
            for h, d, w in itertools.product((16, 64), (0.2, 0.5), (1e-3, 1e-2))],
}
CLASSES = {"logistic": Logistic, "mlp": MLP}


def fit_eval(clf, params, X_fit, y_fit, X_eval, y_eval):
    m = CLASSES[clf](**params).fit(X_fit, y_fit)
    p = m.predict_proba(X_eval)
    return p, direction_metrics(y_eval, p)


def tune_and_test(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, cols: list[str], ycol: str,
                  clf: str, seed: int = 0) -> tuple[dict, dict, dict, np.ndarray]:
    """Return (chosen params, val metrics, test metrics, test probabilities)."""
    trva = pd.concat([tr, va])
    X = {k: d[cols].to_numpy(dtype=float) for k, d in [("tr", tr), ("va", va), ("te", te), ("trva", trva)]}
    y = {k: d[ycol].astype(int).to_numpy() for k, d in [("tr", tr), ("va", va), ("te", te), ("trva", trva)]}
    best = None
    for params in GRIDS[clf]:
        params = {**params, "seed": seed} if clf == "mlp" else params
        _, mv = fit_eval(clf, params, X["tr"], y["tr"], X["va"], y["va"])
        if best is None or mv["auc"] > best[1]["auc"]:
            best = (params, mv)
    params, mv = best
    p_te, mt = fit_eval(clf, params, X["trva"], y["trva"], X["te"], y["te"])
    return params, mv, mt, p_te
