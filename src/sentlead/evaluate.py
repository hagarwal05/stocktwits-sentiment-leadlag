"""Classification metrics and a paired significance test against a baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score


def direction_metrics(y_true, p_up, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(p_up) >= threshold).astype(int)
    auc = roc_auc_score(y_true, p_up) if len(np.unique(p_up)) > 1 else 0.5
    return {
        "n": len(y_true),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "auc": auc,
    }


def paired_bootstrap(y_true, pred_a, pred_b, dates, n_boot: int = 2000, seed: int = 0) -> dict:
    """Accuracy(A) - accuracy(B) with a 95% CI from a block bootstrap over trading days.

    Resampling whole days (not rows) respects the cross-sectional correlation of
    returns: on a given day most tickers move together.
    """
    df = pd.DataFrame({
        "d": np.asarray(dates),
        "a": (np.asarray(pred_a) == np.asarray(y_true)).astype(float),
        "b": (np.asarray(pred_b) == np.asarray(y_true)).astype(float),
    })
    per_day = df.groupby("d")[["a", "b"]].agg(["sum", "count"])
    hits_a, hits_b = per_day[("a", "sum")].to_numpy(), per_day[("b", "sum")].to_numpy()
    counts = per_day[("a", "count")].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    diffs = (hits_a[idx].sum(1) - hits_b[idx].sum(1)) / counts[idx].sum(1)
    point = (hits_a.sum() - hits_b.sum()) / counts.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"acc_diff": point, "ci_low": lo, "ci_high": hi, "p_le_0": float((diffs <= 0).mean())}
