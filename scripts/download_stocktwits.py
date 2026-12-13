"""Download StockTwits posts for the configured tickers from the NYU archive (no AWS account).

Step "meta": streams feature_wo_messages (~25 GB for 2018-2022) and keeps every post that tags
    one of our tickers -> data/stocktwits/meta/part-NNN.parquet
    columns: message_id, user_id, created_at (UTC), sentiment (Bullish/Bearish/None),
             is_reply, n_symbols, symbol
Step "text": streams messages (~47 GB) and keeps the text of
    (a) a seeded random sample of <= sample.cap_per_ticker_day posts per (ticker, trading day)
        in the study period, and
    (b) every Bullish/Bearish-tagged post in the extractor period (2018)
    -> data/stocktwits/text/part-NNN.parquet  columns: message_id, body

The archive is plain CSV that is not partitioned by ticker, so the files covering the date range
have to be streamed; only the filtered rows are written to disk. Re-running skips finished parts.

usage: python scripts/download_stocktwits.py [--step meta|text|all] [--workers 8]
"""
from __future__ import annotations

import argparse
import html
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from sentlead.calendar import assign_trading_day, trading_schedule
from sentlead.config import load_config
from sentlead.stocktwits import (META_SCHEMA, TEXT_SCHEMA, build_index, id_bounds, parse_metadata,
                                 read_csv_chunks, read_parts, select_files, write_parquet)

_WANTED: np.ndarray | None = None  # sorted message ids, loaded once per worker process


def _meta_part(bucket_url, key, out_path, start_iso, end_iso, tickers):
    t0 = time.time()
    parts = [parse_metadata(c, start_iso, end_iso, tickers) for c in read_csv_chunks(bucket_url, key)]
    df = pd.concat(parts, ignore_index=True)
    write_parquet(df, out_path, META_SCHEMA)
    return key, len(df), time.time() - t0


def _init_text_worker(ids_path):
    global _WANTED
    _WANTED = np.load(ids_path)


def _text_part(bucket_url, key, out_path):
    t0 = time.time()
    keep = []
    for c in read_csv_chunks(bucket_url, key):
        ids = pd.to_numeric(c["message_id"], errors="coerce").fillna(-1).astype("int64")
        mask = np.isin(ids.to_numpy(), _WANTED, assume_unique=False)
        if mask.any():
            keep.append(pd.DataFrame({"message_id": ids[mask].to_numpy(),
                                      "body": c.loc[mask, "message_body"].map(html.unescape).to_numpy()}))
    df = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame({"message_id": [], "body": []})
    write_parquet(df.drop_duplicates("message_id"), out_path, TEXT_SCHEMA)
    return key, len(df), time.time() - t0


def _run(fn, jobs, workers, label, **pool_kw):
    t0, done = time.time(), 0
    with ProcessPoolExecutor(workers, **pool_kw) as ex:
        futures = [ex.submit(fn, *job) for job in jobs]
        for f in as_completed(futures):
            key, n, secs = f.result()
            done += 1
            print(f"[{label}] {done}/{len(jobs)} {Path(key).name}: {n:,} rows ({secs:.0f}s, "
                  f"elapsed {(time.time() - t0) / 60:.1f} min)", flush=True)


def step_meta(cfg, workers):
    st, out = cfg["stocktwits"], cfg["paths"]["stocktwits"]
    index = build_index(st["bucket_url"], st["prefix"], "feature_wo_messages", out / "index_feature_wo_messages.json")
    lo, hi = id_bounds(index, st["start"], st["end"])
    files = select_files(index, lo, hi)
    (out / "meta").mkdir(parents=True, exist_ok=True)
    keep = set(cfg["tickers"]) | set(cfg.get("extra_tickers", []))
    jobs = [(st["bucket_url"], f["key"], str(out / "meta" / f"part-{i:03d}.parquet"), st["start"], st["end"], keep)
            for i, f in enumerate(files) if not (out / "meta" / f"part-{i:03d}.parquet").exists()]
    print(f"[meta] {len(files)} files ({sum(f['size'] for f in files) / 1e9:.1f} GB), {len(jobs)} to do")
    _run(_meta_part, jobs, workers, "meta")


def select_posts(cfg) -> pd.DataFrame:
    """(message_id, symbol, purpose) pairs whose text we need: a capped random sample per
    (ticker, trading day) in the study period ("study") + tagged 2018 posts ("extractor")."""
    out, per, smp = cfg["paths"]["stocktwits"], cfg["periods"], cfg["sample"]
    meta = read_parts(out / "meta", META_SCHEMA, columns=["message_id", "created_at", "sentiment", "symbol"],
                      symbols=cfg["tickers"])
    sched = trading_schedule(cfg["stocktwits"]["start"], (pd.Timestamp(cfg["stocktwits"]["end"])
                                                         + pd.Timedelta(days=10)).strftime("%Y-%m-%d"))
    meta["trading_day"] = assign_trading_day(meta["created_at"], sched)["trading_day"]

    study = meta[(meta.trading_day >= per["train"][0]) & (meta.trading_day <= per["test"][1])]
    # Seeded random sample of <= cap posts per (ticker, day): rank posts by a random key.
    rng = np.random.default_rng(smp["seed"])
    key = pd.Series(rng.random(len(study)), index=study.index)
    rank = key.groupby([study.symbol, study.trading_day], observed=True).rank(method="first")
    sample = study[rank <= smp["cap_per_ticker_day"]]
    ext_lo, ext_hi = pd.Timestamp(per["extractor_train"][0], tz="UTC"), pd.Timestamp(per["extractor_dev"][1], tz="UTC")
    extractor = meta[(meta.created_at >= ext_lo) & (meta.created_at < ext_hi + pd.Timedelta(days=1))
                     & meta.sentiment.notna()].drop_duplicates("message_id")
    extractor = (extractor.sample(frac=1.0, random_state=smp["seed"])
                 .groupby("sentiment", observed=True).head(smp["extractor_per_class"]))
    print(f"[text] study posts {study.message_id.nunique():,} -> sampled {sample.message_id.nunique():,}; "
          f"extractor-period tagged posts {extractor.message_id.nunique():,}")
    return pd.concat([
        sample[["message_id", "symbol"]].assign(purpose="study"),
        extractor[["message_id", "symbol"]].assign(purpose="extractor"),
    ], ignore_index=True).astype({"symbol": str})


def step_text(cfg, workers):
    st, out = cfg["stocktwits"], cfg["paths"]["stocktwits"]
    sel_path, ids_path = out / "text_selection.parquet", out / "text_ids.npy"
    if not sel_path.exists():
        select_posts(cfg).to_parquet(sel_path, index=False)
    if not ids_path.exists():
        np.save(ids_path, np.unique(pd.read_parquet(sel_path).message_id.to_numpy().astype("int64")))
    ids = np.load(ids_path)
    index = build_index(st["bucket_url"], st["prefix"], "messages", out / "index_messages.json")
    files = select_files(index, int(ids.min()), int(ids.max()))
    (out / "text").mkdir(parents=True, exist_ok=True)
    jobs = [(st["bucket_url"], f["key"], str(out / "text" / f"part-{i:03d}.parquet"))
            for i, f in enumerate(files) if not (out / "text" / f"part-{i:03d}.parquet").exists()]
    print(f"[text] {len(ids):,} ids, {len(files)} files ({sum(f['size'] for f in files) / 1e9:.1f} GB), "
          f"{len(jobs)} to do")
    _run(_text_part, jobs, workers, "text", initializer=_init_text_worker, initargs=(str(ids_path),))
    found = read_parts(out / "text", TEXT_SCHEMA).message_id.nunique()
    print(f"[text] text found for {found:,} / {len(ids):,} ids ({found / len(ids):.2%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", choices=["meta", "text", "all"], default="all")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    workers = args.workers or cfg["stocktwits"]["workers"]
    if args.step in ("meta", "all"):
        step_meta(cfg, workers)
    if args.step in ("text", "all"):
        step_text(cfg, workers)
