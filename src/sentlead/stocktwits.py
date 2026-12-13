"""Anonymous access to the NYU StockTwits archive (s3://stocktwits-nyu, us-west-2).

Bucket layout (checked Dec 2026), plain uncompressed CSV:
    dataset/v1/data/csv/feature_wo_messages/feature_wo_messages_NNN.csv  (~31 GB, ~125 MB each)
        message_id,user_id,created_at,sentiment,parent_message_id,in_reply_to_message_id,symbol_list
    dataset/v1/data/csv/messages/msg_NNN.csv                              (~55 GB, ~280 MB each)
        message_id,message_body

Each folder is one sequence of rows split into equal-size files, sorted by the *string*
str(message_id // 1000) (the original scrape batch). All 9-digit ids (Nov 2017 onward) are
therefore in chronological order, but interleaved with ~10% older rows. We choose files by
key range using the first/last row of every file, then filter rows by timestamp / id.
"""
from __future__ import annotations

import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pyarrow as pa

S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
# Fixed schemas so every part file has identical column types (empty parts included).
META_SCHEMA = pa.schema([
    ("message_id", pa.int64()), ("user_id", pa.int64()), ("created_at", pa.timestamp("us", tz="UTC")),
    ("sentiment", pa.string()), ("is_reply", pa.bool_()), ("n_symbols", pa.int16()), ("symbol", pa.string()),
])
TEXT_SCHEMA = pa.schema([("message_id", pa.int64()), ("body", pa.string())])
PROBE = 256 * 1024
_ID_LINE = re.compile(rb"(\d{1,10}),")


def bkey(message_id: int) -> str:
    return str(int(message_id) // 1000)


def http_get(url: str, headers: dict | None = None, tries: int = 6, timeout: int = 300) -> bytes:
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=timeout) as r:
                return r.read()
        except Exception:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def list_csv(bucket_url: str, prefix: str, folder: str) -> list[tuple[str, int]]:
    """(key, size) of every CSV in a folder, via anonymous ListObjectsV2."""
    out, token = [], None
    while True:
        url = f"{bucket_url}/?list-type=2&prefix={prefix}/{folder}/"
        if token:
            url += "&continuation-token=" + urllib.request.quote(token)
        root = ET.fromstring(http_get(url))
        for c in root.findall("s:Contents", S3_NS):
            key = c.find("s:Key", S3_NS).text
            if key.endswith(".csv"):
                out.append((key, int(c.find("s:Size", S3_NS).text)))
        if root.find("s:IsTruncated", S3_NS).text != "true":
            return sorted(out)
        token = root.find("s:NextContinuationToken", S3_NS).text


def _range(bucket_url: str, key: str, start: int, end: int) -> bytes:
    return http_get(f"{bucket_url}/{key}", {"Range": f"bytes={start}-{end - 1}"})


def _last_text_record_id(buf: bytes) -> int:
    """Last record id in the tail of a messages file. Bodies can contain newlines, so a line
    'N,...' only counts as a record start if the previous record start has an id of the same
    length within 5000 (rejects body lines such as '100,000 shares')."""
    starts = [int(m.group(1)) for line in buf.split(b"\n")[1:] if (m := _ID_LINE.match(line))]
    for prev, cur in zip(reversed(starts[:-1]), reversed(starts)):
        if len(str(prev)) == len(str(cur)) and 0 < cur - prev <= 5000:
            return cur
    raise ValueError("no record boundary found in tail")


def build_index(bucket_url: str, prefix: str, folder: str, cache: Path) -> list[dict]:
    """First/last row of every file in `folder` (cached to JSON; ~2 small range reads per file)."""
    if cache.exists():
        return json.loads(cache.read_text())
    from concurrent.futures import ThreadPoolExecutor

    def one(item):
        key, size = item
        head = _range(bucket_url, key, 0, min(PROBE, size)).split(b"\n")
        tail = _range(bucket_url, key, max(0, size - PROBE), size)
        first = head[1].split(b",")
        rec = {"key": key, "size": size, "first_id": int(first[0])}
        if folder == "messages":
            rec["last_id"] = _last_text_record_id(tail)
        else:
            last = [l for l in tail.split(b"\n") if l.strip()][-1].split(b",")
            rec.update(last_id=int(last[0]), first_ts=first[2].decode(), last_ts=last[2].decode())
        return rec

    with ThreadPoolExecutor(16) as ex:
        index = list(ex.map(one, list_csv(bucket_url, prefix, folder)))
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index))
    return index


def id_bounds(feature_index: list[dict], start_iso: str, end_iso: str) -> tuple[int, int]:
    """Conservative message-id bounds for [start, end) from 9-digit file-edge rows."""
    refs = [(r[f"{e}_id"], r[f"{e}_ts"]) for r in feature_index for e in ("first", "last")
            if len(str(r[f"{e}_id"])) == 9]
    lo = max((i for i, ts in refs if ts < start_iso), default=100_000_000)
    hi = min((i for i, ts in refs if ts >= end_iso), default=max(i for i, _ in refs))
    return lo, hi


def select_files(index: list[dict], lo_id: int, hi_id: int, margin: int = 1) -> list[dict]:
    """Files whose batch-key range overlaps [bkey(lo_id), bkey(hi_id)], plus `margin` neighbours."""
    lo, hi = bkey(lo_id), bkey(hi_id)
    hits = [i for i, r in enumerate(index) if bkey(r["first_id"]) <= hi and bkey(r["last_id"]) >= lo]
    if not hits:
        return []
    a, b = max(0, hits[0] - margin), min(len(index) - 1, hits[-1] + margin)
    return index[a:b + 1]


def write_parquet(df: pd.DataFrame, path: str, schema: pa.Schema) -> None:
    import pyarrow.parquet as pq

    pq.write_table(pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False), path,
                   compression="zstd")


def read_parts(folder: Path, schema: pa.Schema, columns: list[str] | None = None,
               symbols: list[str] | None = None) -> pd.DataFrame:
    """Read all part files; optional column subset and symbol filter (pushed down to Arrow).
    String columns other than text come back as pandas categoricals to keep memory low
    (45M metadata rows fit in ~1.5 GB)."""
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    dset = ds.dataset(str(folder), format="parquet", schema=schema)
    flt = pc.field("symbol").isin(symbols) if symbols is not None else None
    table = dset.to_table(columns=columns, filter=flt)
    cats = [c for c in ("sentiment", "symbol") if c in table.column_names]
    for c in cats:
        table = table.set_column(table.column_names.index(c), c, pc.dictionary_encode(table[c]))
    return table.to_pandas()


def read_csv_chunks(bucket_url: str, key: str, chunksize: int = 200_000, **kw):
    """Stream one CSV to a temp file (with retries), then parse it in chunks to bound memory."""
    import shutil
    import tempfile

    with tempfile.NamedTemporaryFile(suffix=".csv") as tmp:
        for attempt in range(6):
            try:
                tmp.seek(0)
                tmp.truncate()
                with urllib.request.urlopen(f"{bucket_url}/{key}", timeout=300) as r:
                    shutil.copyfileobj(r, tmp, length=8 << 20)
                break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(2 ** attempt)
        tmp.flush()
        yield from pd.read_csv(tmp.name, chunksize=chunksize, dtype=str,
                               keep_default_na=False, on_bad_lines="skip", **kw)


def parse_metadata(chunk: pd.DataFrame, start_iso: str, end_iso: str, tickers: set[str]) -> pd.DataFrame:
    """feature_wo_messages rows -> one row per (post, requested ticker) inside [start, end)."""
    c = chunk[(chunk.created_at >= start_iso) & (chunk.created_at < end_iso) & (chunk.symbol_list != "[]")]
    syms = c.symbol_list.str.slice(1, -1).str.replace("'", "", regex=False).str.split(", ")
    out = pd.DataFrame({
        "message_id": c.message_id.to_numpy(),
        "user_id": c.user_id.to_numpy(),
        "created_at": c.created_at.to_numpy(),
        "sentiment": c.sentiment.to_numpy(),
        "is_reply": (c.in_reply_to_message_id != "").to_numpy(),
        "n_symbols": syms.str.len().to_numpy(),
        "symbol": syms.to_numpy(),
    }).explode("symbol")
    out = out[out.symbol.isin(tickers)]
    return out.assign(
        message_id=pd.to_numeric(out.message_id, errors="coerce"),
        user_id=pd.to_numeric(out.user_id, errors="coerce"),
        created_at=pd.to_datetime(out.created_at, utc=True, errors="coerce"),
        sentiment=out.sentiment.replace("", None),
        n_symbols=out.n_symbols.astype("int16"),
    ).dropna(subset=["message_id", "created_at"])
