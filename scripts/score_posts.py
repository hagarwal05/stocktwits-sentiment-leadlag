"""Score every sampled post with one sentiment model and save the scores.

Input:  data/processed/posts.parquet
Output: data/processed/scores_<name>.parquet  (message_id, score in [-1, 1]; join to posts on message_id)
Scores are written in chunks, so an interrupted run (e.g. a Colab disconnect) resumes.

usage:
  python scripts/score_posts.py --model vader
  python scripts/score_posts.py --model cardiffnlp/twitter-roberta-base-sentiment-latest --name generic
  python scripts/score_posts.py --model ProsusAI/finbert --name finbert_zeroshot
  python scripts/score_posts.py --model models/finbert-stocktwits --name finbert_ft
"""
from __future__ import annotations

import argparse

import pandas as pd

from sentlead.config import load_config
from sentlead.sentiment import get_scorer

CHUNK = 250_000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF model id, local model dir, or 'vader'")
    ap.add_argument("--name", default=None, help="short name used in output file and feature names")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    cfg = load_config()
    proc = cfg["paths"]["processed"]
    name = args.name or args.model.split("/")[-1].replace("-", "_")
    parts = proc / f"scores_{name}_parts"
    parts.mkdir(exist_ok=True)

    # A post that tags several sampled tickers appears once per ticker; score each message once.
    posts = (pd.read_parquet(proc / "posts.parquet", columns=["message_id", "text"])
               .drop_duplicates("message_id").sort_values("message_id").reset_index(drop=True))
    scorer = get_scorer(args.model, batch_size=args.batch_size)
    for i, start in enumerate(range(0, len(posts), CHUNK)):
        path = parts / f"part-{i:03d}.parquet"
        if path.exists():
            continue
        chunk = posts.iloc[start:start + CHUNK]
        scores = scorer.score(chunk["text"].tolist())
        chunk[["message_id"]].assign(score=scores).to_parquet(path, index=False)
        print(f"{name}: {min(start + CHUNK, len(posts)):,}/{len(posts):,}", flush=True)

    out = pd.read_parquet(parts)
    out.to_parquet(proc / f"scores_{name}.parquet", index=False)
    print(f"wrote scores_{name}.parquet ({len(out):,} messages, mean score {out.score.mean():.3f})")


if __name__ == "__main__":
    main()
