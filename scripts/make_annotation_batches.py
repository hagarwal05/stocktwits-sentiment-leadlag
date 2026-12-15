"""Split the 200 FinBERT errors into annotation batches with an overlap for agreement.

Input:  results/error_sample_finbert_ft.csv (from error_analysis.py)
Output: annotation/batch_<name>.csv, one per annotator. Every annotator labels the same
        OVERLAP posts (for Cohen's kappa) plus a disjoint share of the rest.
        Model scores are hidden so they don't bias the label; the user's tag is shown
        because the question is why the model disagreed with it.

usage: python scripts/make_annotation_batches.py --annotators A B [--overlap 50]
       (use initials; rerunning overwrites those annotators' batch files, and "model" is reserved
       for annotation/batch_model.csv)
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from sentlead.config import ROOT, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--annotators", nargs="+", required=True)
    ap.add_argument("--overlap", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if "model" in args.annotators:
        raise SystemExit('"model" is reserved for the existing LLM annotation pass; pick another name')
    cfg = load_config()
    errs = pd.read_csv(cfg["paths"]["results"] / "error_sample_finbert_ft.csv")
    errs = errs.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    errs["item_id"] = np.arange(len(errs))
    errs["user_tag"] = errs.label.map({1: "Bullish", 0: "Bearish"})
    errs["model_said"] = np.where(errs.score_finbert_ft > 0, "Bullish", "Bearish")

    overlap, rest = errs.iloc[:args.overlap], errs.iloc[args.overlap:]
    out_dir = ROOT / "annotation"
    out_dir.mkdir(exist_ok=True)
    cols = ["item_id", "symbol", "trading_day", "user_tag", "model_said", "body"]
    for i, name in enumerate(args.annotators):
        own = rest.iloc[i::len(args.annotators)]
        batch = pd.concat([overlap, own])[cols].sort_values("item_id")
        batch["category"] = ""
        batch["tag_matches_text"] = ""   # yes / no / unclear: does the text support the user's tag?
        batch["notes"] = ""
        batch.to_csv(out_dir / f"batch_{name}.csv", index=False)
        print(f"{name}: {len(batch)} posts ({args.overlap} shared + {len(own)} own)")


if __name__ == "__main__":
    main()
