import pandas as pd

from sentlead.calendar import assign_trading_day, trading_schedule


def _assign(stamps, **kw):
    sched = trading_schedule("2020-10-26", "2020-12-31")
    return assign_trading_day(pd.Series(pd.to_datetime(stamps, utc=True)), sched, **kw)


def test_regular_session_and_after_hours():
    out = _assign([
        "2020-11-23 15:00:00Z",  # Mon 10:00 ET  -> Mon, in session
        "2020-11-23 21:00:00Z",  # Mon 16:00 ET exactly at close -> Mon
        "2020-11-23 21:00:01Z",  # Mon 16:00:01 ET -> Tue, after hours
    ])
    assert list(out.trading_day.dt.strftime("%Y-%m-%d")) == ["2020-11-23", "2020-11-23", "2020-11-24"]
    assert list(out.in_session) == [True, True, False]


def test_weekend_holiday_and_half_day_roll_forward():
    out = _assign([
        "2020-11-26 17:00:00Z",  # Thanksgiving (closed) -> Fri 11/27
        "2020-11-27 18:30:00Z",  # Fri 13:30 ET, after the 13:00 early close -> Mon 11/30
        "2020-11-28 17:00:00Z",  # Saturday -> Mon 11/30
    ])
    assert list(out.trading_day.dt.strftime("%Y-%m-%d")) == ["2020-11-27", "2020-11-30", "2020-11-30"]
    assert not out.in_session.any()


def test_dst_handled_by_utc_closes():
    # Same 20:30 UTC wall-clock: 16:30 EDT on Fri 10/30 (after close) but 15:30 EST on 11/18.
    out = _assign(["2020-10-30 20:30:00Z", "2020-11-18 20:30:00Z"])
    assert list(out.trading_day.dt.strftime("%Y-%m-%d")) == ["2020-11-02", "2020-11-18"]


def test_cutoff_moves_late_posts_to_next_day():
    out = _assign(["2020-11-23 20:50:00Z"], cutoff_minutes=15)  # 15:50 ET > 15:45 cutoff
    assert out.trading_day.iloc[0] == pd.Timestamp("2020-11-24")
