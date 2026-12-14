"""Dataset statistics and examples for the report's dataset section.

Outputs:
    results/dataset_stats.csv       one row per corpus: posts, users, words/post (mean, median, p95),
                                    vocabulary size, share self-tagged, bullish share of tags,
                                    share after hours, share multi-ticker, share with emoji / link
    results/dataset_examples.csv    a seeded sample of study-period posts with their self-tag and
                                    every model's score (input/output pairs). Post text is user
                                    content; quote it in a figure, not in running text.

Corpora: the scored study sample (posts.parquet), the 2018 extractor train / dev sets, and the
labeled benchmark sets.

usage: python scripts/dataset_stats.py
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd

from sentlead.config import load_config

EMOJI = re.compile(r"[\U0001F300-\U0001FAFF☀-➿]")
TOKEN = re.compile(r"[a-z0-9$@']+|[\U0001F300-\U0001FAFF☀-➿]")


def text_stats(name: str, texts: pd.Series) -> dict:
    words = texts.str.split().str.len()
    vocab = Counter()
    for t in texts.str.lower():
        vocab.update(TOKEN.findall(t))
    return {"corpus": name, "posts": len(texts), "words_mean": words.mean(), "words_median": words.median(),
            "words_p95": words.quantile(0.95), "vocab_size": len(vocab),
            "vocab_size_freq_ge5": sum(1 for c in vocab.values() if c >= 5),
            "share_emoji": texts.str.contains(EMOJI).mean(), "share_link": texts.str.contains("[URL]", regex=False).mean()}


def main():
    cfg = load_config()
    proc, bench, res = cfg["paths"]["processed"], cfg["paths"]["benchmarks"], cfg["paths"]["results"]
    posts = pd.read_parquet(proc / "posts.parquet")
    msgs = posts.drop_duplicates("message_id")

    rows = []
    r = text_stats("StockTwits study sample 2019-2022 (scored)", msgs.text)
    r.update({"users": msgs.user_id.nunique(), "share_tagged": msgs.self_label.notna().mean(),
              "bull_share_of_tagged": (msgs.self_label == 1).sum() / msgs.self_label.notna().sum(),
              "share_after_hours": 1 - msgs.in_session.mean(), "share_multi_ticker": (msgs.n_symbols > 1).mean(),
              "share_reply": msgs.is_reply.mean()})
    rows.append(r)
    for split in ["train", "val", "test"]:
        m = msgs[msgs.split == split]
        rows.append({"corpus": f"  study {split}", "posts": len(m), "users": m.user_id.nunique(),
                     "share_tagged": m.self_label.notna().mean(),
                     "bull_share_of_tagged": (m.self_label == 1).sum() / m.self_label.notna().sum()})
    for name in ["extractor_train", "extractor_dev"]:
        d = pd.read_parquet(proc / f"{name}.parquet")
        rows.append({**text_stats(f"StockTwits 2018 {name} (balanced self-tags)", d.text),
                     "bull_share_of_tagged": d.label.mean(), "share_tagged": 1.0})
    for name in ["semeval17_test", "fiqa_posts", "stockemotions", "phrasebank"]:
        d = pd.read_parquet(bench / f"{name}.parquet")
        if name == "phrasebank":
            d = d[d.agreement == "AllAgree"]
        rows.append({**text_stats(f"benchmark: {name}", d.text.astype(str)),
                     "bull_share_of_tagged": (d.label == 1).sum() / (d.label >= 0).sum()})
    stats = pd.DataFrame(rows)
    stats.round(4).to_csv(res / "dataset_stats.csv", index=False)
    pd.set_option("display.width", 250)
    print(stats.round(3).to_string(index=False))

    # Input/output examples: posts with a tag, each model's score, stratified by agreement.
    ex = msgs[msgs.self_label.notna()][["message_id", "symbol", "created_at", "trading_day", "in_session",
                                        "self_label", "body", "text"]]
    for n in ["finbert_ft", "finbert_zeroshot", "generic", "vader"]:
        path = proc / f"scores_{n}.parquet"
        if path.exists():
            ex = ex.merge(pd.read_parquet(path).rename(columns={"score": f"score_{n}"}), on="message_id", how="left")
    ex = ex[ex.text.str.split().str.len().between(5, 30)]
    pick = pd.concat([ex[ex.self_label == lab].sample(8, random_state=1) for lab in (1.0, -1.0)])
    score_cols = [c for c in pick.columns if c.startswith("score_")]
    pick[score_cols] = pick[score_cols].round(3)
    pick.to_csv(res / "dataset_examples.csv", index=False)
    print(f"wrote {len(pick)} examples to results/dataset_examples.csv")


if __name__ == "__main__":
    main()
