"""Sanity checks on synthetic panels where the true lead/lag direction is known."""
import numpy as np
import pandas as pd

from sentlead.leadlag import cross_correlation, granger_panel


def _panel(leads: bool, n_days=400, n_sym=10, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    frames = []
    for s in range(n_sym):
        e = rng.normal(size=n_days)
        if leads:   # ret[t] depends on sent[t-1]
            sent = e
            ret = np.r_[0, 0.5 * sent[:-1]] + rng.normal(size=n_days)
        else:       # sent[t] depends on ret[t-1]
            ret = e
            sent = np.r_[0, 0.5 * ret[:-1]] + rng.normal(size=n_days)
        frames.append(pd.DataFrame({"symbol": f"S{s}", "trading_day": days, "sent": sent, "ret": ret}))
    return pd.concat(frames, ignore_index=True)


def test_cross_correlation_finds_lead():
    cc = cross_correlation(_panel(leads=True), "sent").set_index("lag")
    assert cc["corr"].idxmax() == 1
    assert cc.loc[1, "p_value"] < 1e-3 and cc.loc[-1, "p_value"] > 0.01


def test_cross_correlation_finds_lag():
    cc = cross_correlation(_panel(leads=False), "sent").set_index("lag")
    assert cc["corr"].idxmax() == -1


def test_granger_direction():
    lead = _panel(leads=True)
    assert granger_panel(lead, x="sent", y="ret")["p_value"] < 1e-3
    assert granger_panel(lead, x="ret", y="sent")["p_value"] > 0.01
    lag = _panel(leads=False)
    assert granger_panel(lag, x="ret", y="sent")["p_value"] < 1e-3
