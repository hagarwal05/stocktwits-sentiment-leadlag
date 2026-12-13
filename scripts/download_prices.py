"""Download daily OHLCV from Yahoo Finance for the configured tickers.

Output: data/prices/prices_daily.csv (long format)
    date, ticker, open, high, low, close, volume, ret, log_volume
Prices are split- and dividend-adjusted (yfinance auto_adjust=True), so close-to-close returns
are correct across splits (e.g. TSLA 5:1 and AAPL 4:1 on 2020-08-31). Raw price/volume levels
reflect today's split adjustment, so features should use returns and log-volume changes only.
Yahoo only serves intraday bars for the last 60 days (730 for hourly), which is why the
study uses daily windows.

If yfinance fails (it uses curl_cffi, which some proxies / SSL setups break), the script falls
back to Yahoo's public chart endpoint via `requests` and applies the same adjustment
(OHLC scaled by adjclose/close), which reproduces yfinance's auto_adjust output.

usage: python scripts/download_prices.py
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from sentlead.calendar import trading_schedule
from sentlead.config import load_config

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{}"


def via_yfinance(tickers, start, end) -> pd.DataFrame:
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      actions=False, progress=False, threads=True)
    return (raw.stack(level="Ticker", future_stack=True)
               .rename_axis(["date", "ticker"]).reset_index()
               .rename(columns=str.lower))


def via_chart_api(tickers, start, end) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start, tz="America/New_York").timestamp())
    p2 = int(pd.Timestamp(end, tz="America/New_York").timestamp())
    frames = []
    for t in tickers:
        r = requests.get(CHART_URL.format(t), headers={"User-Agent": "Mozilla/5.0"}, timeout=30,
                         params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split"})
        if r.status_code == 400:  # Yahoo has no history for this symbol in the window
            print(f"WARNING: {t}: {r.json()['chart']['error']['description']}")
            continue
        r.raise_for_status()
        res = r.json()["chart"]["result"][0]
        q = res["indicators"]["quote"][0]
        df = pd.DataFrame({k: q[k] for k in ("open", "high", "low", "close", "volume")})
        ratio = np.asarray(res["indicators"]["adjclose"][0]["adjclose"], dtype=float) / df["close"]
        for c in ("open", "high", "low", "close"):
            df[c] = df[c] * ratio
        df["date"] = (pd.to_datetime(res["timestamp"], unit="s", utc=True)
                        .tz_convert(res["meta"]["exchangeTimezoneName"]).tz_localize(None).normalize())
        frames.append(df.assign(ticker=t))
        time.sleep(0.5)
    return pd.concat(frames, ignore_index=True)


def main():
    cfg = load_config()
    tickers = sorted(set(cfg["tickers"]) | {cfg["market_ticker"]})
    p = cfg["prices"]
    px = via_yfinance(tickers, p["start"], p["end"]).dropna(subset=["close"])
    if px.ticker.nunique() < len(tickers):
        print(f"yfinance returned {px.ticker.nunique()}/{len(tickers)} tickers; using the chart API fallback")
        px = via_chart_api(tickers, p["start"], p["end"]).dropna(subset=["close"])
    px = px.sort_values(["ticker", "date"]).reset_index(drop=True)
    px["ret"] = px.groupby("ticker")["close"].pct_change()
    px["log_volume"] = np.log1p(px["volume"])

    last = (pd.Timestamp(p["end"]) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # end is exclusive
    sessions = trading_schedule(p["start"], last).index
    missing = {}
    for t, g in px.groupby("ticker"):
        expected = sessions[sessions >= g.date.min()]  # e.g. NIO only listed in Sept 2018
        if len(g) != len(expected):
            missing[t] = len(expected) - len(g)
    if missing:
        print("WARNING: tickers with missing sessions vs NYSE calendar:", missing)
    absent = sorted(set(tickers) - set(px.ticker))
    if absent:
        print("WARNING: no data for", absent)

    out = cfg["paths"]["prices"] / "prices_daily.csv"
    px[["date", "ticker", "open", "high", "low", "close", "volume", "ret", "log_volume"]].to_csv(out, index=False)
    print(f"wrote {out}: {len(px):,} rows, {px.ticker.nunique()} tickers, "
          f"{px.date.min():%Y-%m-%d}..{px.date.max():%Y-%m-%d}")


if __name__ == "__main__":
    main()
