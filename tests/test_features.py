import numpy as np
import pandas as pd

from sentlead.features import daily_features


def _posts():
    t0 = pd.Timestamp("2020-03-02 15:00", tz="UTC")
    rows = []
    for i in range(10):  # AAPL: score rises 0.1 per hour, 6 bull / 4 bear tags
        rows.append(("AAPL", "2020-03-02", t0 + pd.Timedelta(hours=i), 1.0 if i < 6 else -1.0, -0.5 + 0.1 * i))
    for i in range(3):   # TSLA: only 3 posts, untagged -> slope undefined
        rows.append(("TSLA", "2020-03-02", t0 + pd.Timedelta(hours=i), np.nan, 0.2))
    return pd.DataFrame(rows, columns=["symbol", "trading_day", "created_at", "self_label", "score_m"]).assign(
        trading_day=lambda d: pd.to_datetime(d.trading_day))


def test_counts_and_tags():
    f = daily_features(_posts(), ["score_m"]).set_index("symbol")
    assert f.loc["AAPL", "n_posts"] == 10 and f.loc["AAPL", "n_bull"] == 6 and f.loc["AAPL", "n_bear"] == 4
    assert np.isclose(f.loc["AAPL", "bull_ratio"], 0.6)
    assert np.isclose(f.loc["AAPL", "tag_disagreement"], np.std([1] * 6 + [-1] * 4))
    assert np.isnan(f.loc["TSLA", "bull_ratio"])


def test_score_stats_and_slope():
    f = daily_features(_posts(), ["score_m"]).set_index("symbol")
    assert np.isclose(f.loc["AAPL", "m_slope"], 0.1)
    assert np.isclose(f.loc["AAPL", "m_mean"], -0.05) and np.isclose(f.loc["AAPL", "m_max"], 0.4)
    assert np.isnan(f.loc["TSLA", "m_slope"])
