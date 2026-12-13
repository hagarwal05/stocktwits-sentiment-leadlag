"""Build the earnings-announcement event table used for the event study (TA comment 2).

Source: SEC EDGAR submissions API (free, no key, deterministic). Earnings releases are filed
as 8-K item 2.02 ("Results of Operations"), and `acceptanceDateTime` gives the release time to
the second. That decides the reaction day: releases after the 16:00 ET close move prices on the
NEXT session (see sentlead/calendar.py).

Item 2.02 is also used for other disclosures, e.g. Tesla's quarterly delivery numbers, Apple's
2019-01-02 guidance cut, or preliminary results. Rule used here: in each calendar quarter, the
LAST 2.02 filing made >= 10 days into the quarter is the earnings release (`event_type =
earnings`); any other 2.02 filing is `other_2.02` (still a material company announcement, kept
for the "major news" analysis). This is a heuristic; spot-check before relying on single events.
Foreign issuers that file 6-K/40-F instead of 8-K (BABA, NIO, SHOP) have no events.

Output: data/events/earnings_events.csv
    ticker, cik, accession, announced_et, event_type, reaction_day, in_session,
    ar_reaction (reaction-day return minus SPY), label (good/bad/neutral at |AR| >= 3%)

usage: python scripts/download_events.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests

from sentlead.calendar import assign_trading_day, trading_schedule
from sentlead.config import load_config

SEC_TICKERS = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/{}"
AR_THRESHOLD = 0.03
MIN_DAYS_AFTER_QUARTER = 10


def sec_get(path_or_url: str, ua: str) -> dict:
    url = path_or_url if path_or_url.startswith("http") else SEC_SUBMISSIONS.format(path_or_url)
    r = requests.get(url, headers={"User-Agent": ua}, timeout=30)
    r.raise_for_status()
    time.sleep(0.15)  # SEC fair-access limit is 10 requests/second
    return r.json()


def sec_item_202(cik: int, ua: str) -> pd.DataFrame:
    j = sec_get(f"CIK{cik:010d}.json", ua)
    parts = [pd.DataFrame(j["filings"]["recent"])]
    for f in j["filings"].get("files", []):  # older filings live in paginated files
        parts.append(pd.DataFrame(sec_get(f["name"], ua)))
    f = pd.concat(parts, ignore_index=True)
    f = f[(f.form == "8-K") & f["items"].fillna("").str.contains(r"\b2\.02\b")]
    return pd.DataFrame({
        "accession": f.accessionNumber.to_numpy(),
        "announced_et": pd.to_datetime(f.acceptanceDateTime, utc=True).dt.tz_convert("America/New_York"),
    }).reset_index(drop=True)


def classify(ev: pd.DataFrame) -> pd.Series:
    """Last item-2.02 filing per (ticker, calendar quarter) made >= 10 days into the quarter.

    Earlier filings in the quarter are deliveries / preliminary results / holiday-sales
    updates (e.g. TSLA 2019-01-18, GME January sales); the full release comes last.
    """
    ts = ev.announced_et.dt.tz_localize(None)
    quarter = ts.dt.to_period("Q")
    late = (ts - quarter.dt.start_time).dt.days >= MIN_DAYS_AFTER_QUARTER
    n_late = late.astype(int).groupby([ev.ticker, quarter]).transform("sum")
    rank = late.astype(int).groupby([ev.ticker, quarter]).cumsum()
    return pd.Series(np.where(late & (rank == n_late), "earnings", "other_2.02"), index=ev.index)


def main():
    cfg = load_config()
    ua = cfg["sec"]["user_agent"]
    start, end = cfg["periods"]["extractor_train"][0], cfg["prices"]["end"]
    cik_map = {row["ticker"]: int(row["cik_str"]) for row in sec_get(SEC_TICKERS, ua).values()}

    frames = []
    for t in cfg["tickers"]:
        if t in ("SPY", "QQQ") or t not in cik_map:
            continue
        f = sec_item_202(cik_map[t], ua).assign(ticker=t, cik=cik_map[t])
        frames.append(f)
        print(f"{t}: {len(f)} 8-K item 2.02 filings (all years)")
    ev = pd.concat(frames, ignore_index=True)
    ev = ev[(ev.announced_et >= pd.Timestamp(start, tz="America/New_York"))
            & (ev.announced_et < pd.Timestamp(end, tz="America/New_York"))]
    ev = ev.sort_values(["ticker", "announced_et"]).reset_index(drop=True)
    ev["event_type"] = classify(ev)

    sched = trading_schedule(start, end)
    rd = assign_trading_day(ev.announced_et.dt.tz_convert("UTC"), sched)
    ev["reaction_day"], ev["in_session"] = rd["trading_day"].to_numpy(), rd["in_session"].to_numpy()

    px = pd.read_csv(cfg["paths"]["prices"] / "prices_daily.csv", parse_dates=["date"])
    ret = px.pivot(index="date", columns="ticker", values="ret")
    mkt = cfg["market_ticker"]
    ev["ar_reaction"] = [ret.at[d, t] - ret.at[d, mkt] if d in ret.index else np.nan
                         for t, d in zip(ev.ticker, ev.reaction_day)]
    ev["label"] = np.select([ev.ar_reaction >= AR_THRESHOLD, ev.ar_reaction <= -AR_THRESHOLD],
                            ["good", "bad"], "neutral")

    out = cfg["paths"]["events"] / "earnings_events.csv"
    cols = ["ticker", "cik", "accession", "announced_et", "event_type", "reaction_day", "in_session",
            "ar_reaction", "label"]
    ev[cols].to_csv(out, index=False)
    print(f"wrote {out}: {len(ev)} events {ev.event_type.value_counts().to_dict()}; "
          f"earnings labels {ev[ev.event_type == 'earnings'].label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
