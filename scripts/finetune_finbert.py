"""Fine-tune FinBERT on 2018 StockTwits Bullish/Bearish self-tags (run on a GPU, e.g. Colab T4).

Input:  data/processed/extractor_{train,dev}.parquet  (from build_dataset.py)
Output: models/finbert-stocktwits/  (Hugging Face format; load with sentlead.sentiment.HFScorer)
        results/finetune_history.json

usage: python scripts/finetune_finbert.py [--base ProsusAI/finbert] [--n-train 100000] [--epochs 2]
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

from sentlead.config import load_config
from sentlead.finetune import balanced_sample, finetune


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="ProsusAI/finbert")
    ap.add_argument("--n-train", type=int, default=100_000, help="training posts (balanced)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cfg = load_config()
    proc, out_dir = cfg["paths"]["processed"], cfg["paths"]["models"] / "finbert-stocktwits"
    train = balanced_sample(pd.read_parquet(proc / "extractor_train.parquet"), args.n_train // 2, args.seed)
    dev = pd.read_parquet(proc / "extractor_dev.parquet")
    print(f"train {len(train):,} / dev {len(dev):,} posts; base model {args.base}")

    info = finetune(train, dev, args.base, str(out_dir), epochs=args.epochs, lr=args.lr,
                    batch_size=args.batch_size, seed=args.seed)
    (cfg["paths"]["results"] / "finetune_history.json").write_text(json.dumps({**vars(args), **info}, indent=2))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
