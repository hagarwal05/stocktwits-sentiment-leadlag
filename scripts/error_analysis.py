"""Error analysis for the post-level extractors (report section 7).

Input: data/processed/extractor_errors.parquet from eval_extractors.py (20k self-tagged study
posts with each model's score).

1. Automatic slices: accuracy of each model by post property (length, has emoji, options words,
   sarcasm/irony markers, question, ticker-only, split year), to find where models fail.
2. A stratified sample of 200 posts that the fine-tuned FinBERT gets wrong, written to
   results/error_sample_finbert_ft.csv with empty annotation columns for manual labeling
   (category, notes). Suggested categories are in ERROR_CATEGORIES.

Outputs: results/error_slices.csv, results/error_sample_finbert_ft.csv

usage: python scripts/error_analysis.py
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from sentlead.config import load_config

ERROR_CATEGORIES = [
    "label_noise (tag contradicts the text)", "sarcasm_irony", "options_or_short_position (puts, shorts)",
    "neutral_or_no_opinion", "needs_price_context (e.g. 'see you at 300')", "slang_or_emoji",
    "question", "multi_ticker_mixed", "news_or_bot", "other",
]
SLICES = {
    "short (<8 words)": lambda t: t.str.split().str.len() < 8,
    "long (>=30 words)": lambda t: t.str.split().str.len() >= 30,
    "has emoji": lambda t: t.str.contains(r"[\U0001F300-\U0001FAFF☀-➿]", regex=True),
    "options words (puts/calls/short)": lambda t: t.str.contains(r"\b(?:puts?|calls?|shorts?|shorting)\b",
                                                                 case=False, regex=True),
    "question": lambda t: t.str.contains(r"\?", regex=True),
    "has link": lambda t: t.str.contains("[URL]", regex=False),
    "irony markers (lol, lmao, /s)": lambda t: t.str.contains(r"\b(?:lol|lmao|lmfao)\b|/s\b", case=False,
                                                              regex=True),
}


def main():
    cfg = load_config()
    d = pd.read_parquet(cfg["paths"]["processed"] / "extractor_errors.parquet")
    models = [c.removeprefix("score_") for c in d.columns if c.startswith("score_")]
    for m in models:
        d[f"ok_{m}"] = ((d[f"score_{m}"] > 0).astype(int) == d.label)

    rows = []
    masks = {"all": pd.Series(True, index=d.index)}
    masks.update({k: f(d.text) for k, f in SLICES.items()})
    masks.update({f"label={lab}": d.label == i for i, lab in [(1, "bullish"), (0, "bearish")]})
    masks.update({f"year {y}": pd.to_datetime(d.trading_day).dt.year == y for y in (2019, 2020, 2021, 2022)})
    for name, mask in masks.items():
        row = {"slice": name, "n": int(mask.sum()), "share": float(mask.mean())}
        row.update({m: float(d.loc[mask, f"ok_{m}"].mean()) for m in models})
        rows.append(row)
    sl = pd.DataFrame(rows)
    res = cfg["paths"]["results"]
    sl.to_csv(res / "error_slices.csv", index=False)
    print(sl.round(3).to_string(index=False))

    if "finbert_ft" in models:
        wrong = d[~d.ok_finbert_ft].copy()
        # stratify: half wrong-on-bullish, half wrong-on-bearish, confident errors first
        wrong["conf"] = wrong.score_finbert_ft.abs()
        top = wrong.sort_values("conf", ascending=False).groupby("label").head(300)
        sample = pd.concat([g.sample(min(100, len(g)), random_state=0) for _, g in top.groupby("label")])
        sample = sample[["message_id", "symbol", "trading_day", "label", "score_finbert_ft"]
                        + [f"score_{m}" for m in models if m != "finbert_ft"] + ["body", "text"]]
        sample["category"] = ""
        sample["notes"] = ""
        sample.to_csv(res / "error_sample_finbert_ft.csv", index=False)
        print(f"wrote {len(sample)} misclassified posts for annotation; categories:", *ERROR_CATEGORIES,
              sep="\n  ")


if __name__ == "__main__":
    main()
