"""Map post timestamps to NYSE trading days.

Alignment rule (answers TA comment 2):
    A post created at time tau belongs to trading day t when
        close[t-1] < tau <= close[t]          (closes in UTC, early closes included)
    so posts made after the close, overnight, on weekends or on holidays roll forward
    to the next trading day. The close-to-close return r[t] = C[t] / C[t-1] - 1 covers
    exactly the same interval, so text window t lines up with return t. A prediction for
    r[t+1] is made at the close of day t using only posts with trading_day <= t.

`cutoff_minutes` moves every close earlier (e.g. 15 -> posts after 15:45 ET roll to the
next day), which is a robustness check for "could you actually trade on this at the close".
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal


def trading_schedule(start: str, end: str, calendar: str = "NYSE") -> pd.DataFrame:
    """Trading days between start and end with UTC open/close times (half days included)."""
    sched = mcal.get_calendar(calendar).schedule(start_date=start, end_date=end)
    sched.index = pd.DatetimeIndex(sched.index).tz_localize(None).normalize()
    sched.index.name = "date"
    return sched[["market_open", "market_close"]]


def assign_trading_day(
    created_at: pd.Series, schedule: pd.DataFrame, cutoff_minutes: int = 0
) -> pd.DataFrame:
    """Return a frame with `trading_day` and `in_session` for each timestamp.

    in_session is True when the post was made between the open and close of its
    trading day; False means pre-market, after-hours, weekend or holiday.
    Posts before the first close in `schedule` (unknown window start) or after the
    last close get NaT, so build the schedule a few days wider than the data.
    """
    # Compare as int64 nanoseconds since epoch (UTC); tz-aware object arrays are ~100x slower.
    def ns(s: pd.Series) -> np.ndarray:
        return pd.to_datetime(s, utc=True).dt.as_unit("ns").astype("int64").to_numpy()

    t = ns(created_at)
    closes = ns(schedule["market_close"] - pd.Timedelta(minutes=cutoff_minutes))
    opens = ns(schedule["market_open"])

    pos = np.searchsorted(closes, t, side="left")  # first close >= tau
    valid = (pos > 0) & (pos < len(closes))
    pos_safe = np.clip(pos, 0, len(closes) - 1)

    day = pd.Series(schedule.index.to_numpy()[pos_safe], index=created_at.index)
    day[~valid] = pd.NaT
    in_session = pd.Series(valid & (t >= opens[pos_safe]), index=created_at.index)
    return pd.DataFrame({"trading_day": day, "in_session": in_session})
