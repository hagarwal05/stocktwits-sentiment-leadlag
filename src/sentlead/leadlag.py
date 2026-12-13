"""Lead/lag tests between daily sentiment and returns.

Conventions: the panel has one row per (symbol, trading_day); `ret` is the close-to-close
return of that day and sentiment columns summarize posts in the same window (see calendar.py).

1. cross_correlation: corr(sent[t], ret[t+k]) for k in [-K, K], within-ticker standardized.
   k > 0  -> sentiment LEADS returns (sentiment today, return later)
   k < 0  -> sentiment LAGS returns (return earlier, sentiment today)
   k = 0  -> contemporaneous (same window)
2. granger_panel: pooled OLS with ticker fixed effects and date-clustered standard errors,
   testing whether p lags of x improve prediction of y beyond p lags of y. Run it both ways
   (sentiment -> returns and returns -> sentiment).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm


def _zscore_within(panel: pd.DataFrame, col: str) -> pd.Series:
    g = panel.groupby("symbol")[col]
    return (panel[col] - g.transform("mean")) / g.transform("std")


def cross_correlation(panel: pd.DataFrame, sent: str, ret: str = "ret", max_lag: int = 5) -> pd.DataFrame:
    panel = panel.sort_values(["symbol", "trading_day"]).copy()
    panel["_s"] = _zscore_within(panel, sent)
    panel["_r"] = _zscore_within(panel, ret)
    rows = []
    for k in range(-max_lag, max_lag + 1):
        shifted = panel.groupby("symbol")["_r"].shift(-k)  # ret[t+k] aligned to row t
        d = pd.DataFrame({"s": panel["_s"], "r": shifted, "day": panel["trading_day"]}).dropna()
        # Slope of standardized r on standardized s = correlation; cluster SEs by day.
        fit = sm.OLS(d["r"], sm.add_constant(d["s"])).fit(
            cov_type="cluster", cov_kwds={"groups": pd.factorize(d["day"])[0]}
        )
        rows.append({"lag": k, "corr": fit.params["s"], "se": fit.bse["s"],
                     "p_value": fit.pvalues["s"], "n": int(fit.nobs)})
    return pd.DataFrame(rows)


def granger_panel(panel: pd.DataFrame, x: str, y: str, p: int = 3, controls: list[str] | None = None) -> dict:
    """H0: x[t-1..t-p] do not help predict y[t] given y[t-1..t-p] (and optional controls at t-1)."""
    panel = panel.sort_values(["symbol", "trading_day"]).copy()
    g = panel.groupby("symbol")
    cols = {f"{y}_l{i}": g[y].shift(i) for i in range(1, p + 1)}
    xcols = {f"{x}_l{i}": g[x].shift(i) for i in range(1, p + 1)}
    ctrl = {f"{c}_l1": g[c].shift(1) for c in (controls or [])}
    d = pd.DataFrame({"y": panel[y], **cols, **xcols, **ctrl,
                      "symbol": panel["symbol"], "day": panel["trading_day"]}).dropna()
    # Ticker fixed effects via within-transformation.
    num = [c for c in d.columns if c not in ("symbol", "day")]
    d[num] = d[num] - d.groupby("symbol")[num].transform("mean")
    X = d[[c for c in num if c != "y"]]
    fit = sm.OLS(d["y"], X).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["day"])[0]})
    R = np.zeros((p, X.shape[1]))
    for i, c in enumerate(xcols):
        R[i, X.columns.get_loc(c)] = 1
    wald = fit.wald_test(R, scalar=True)
    return {
        "x": x, "y": y, "p": p, "n": int(fit.nobs),
        "F": float(wald.statistic), "p_value": float(wald.pvalue),
        "coefs": {c: float(fit.params[c]) for c in xcols},
    }
