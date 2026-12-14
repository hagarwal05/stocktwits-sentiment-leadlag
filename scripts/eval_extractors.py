"""Evaluate post-level sentiment extractors on bullish-vs-bearish classification.

Eval sets (binary; neutral items dropped):
    st_dev_2018       2018 Nov-Dec StockTwits self-tags (extractor dev set, balanced)
    st_study_tags     self-tagged posts from the study period 2019-2022 (sample of 20k, natural
                      class balance) -> how well each model recovers users' own labels in-window
    semeval17_test    SemEval-2017 Task 5 microblogs, human scores (StockTwits + Twitter, 2011-16)
    fiqa_posts        FiQA-2018 microblog posts, human scores
    stockemotions     StockEmotions test split (2020 self-tags)
    phrasebank_all    PhraseBank AllAgree news sentences (NOT valid for FinBERT models: they were
                      trained on PhraseBank; reported for the other models only)
A model predicts bullish when its score P(pos) - P(neg) > 0.

Outputs: results/extractor_eval.csv; data/processed/extractor_errors.parquet (misclassified
self-tagged study posts for error analysis)

usage: python scripts/eval_extractors.py
"""
from __future__ import annotations

import pandas as pd

from sentlead.config import load_config
from sentlead.evalsets import binary_metrics, eval_sets
from sentlead.sentiment import get_scorer

MODELS = {
    "vader": "vader",
    "generic": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "finbert_zeroshot": "ProsusAI/finbert",
    "finbert_ft": "models/finbert-stocktwits",
}
PHRASEBANK_TRAINED = {"finbert_zeroshot", "finbert_ft"}


def main():
    cfg = load_config()
    sets = eval_sets(cfg)
    rows, errors = [], None
    for mname, mid in MODELS.items():
        scorer = get_scorer(mid if mname != "finbert_ft" else str(cfg["paths"]["models"] / "finbert-stocktwits"))
        for sname, d in sets.items():
            if sname == "phrasebank_all" and mname in PHRASEBANK_TRAINED:
                continue
            s = scorer.score(d.text.tolist(), progress=False)
            rows.append({"model": mname, "eval_set": sname, **binary_metrics(d.label.to_numpy(), s)})
            print(f"{mname:18s} {sname:16s} acc {rows[-1]['accuracy']:.3f} F1 {rows[-1]['macro_f1']:.3f} "
                  f"AUC {rows[-1]['auc']:.3f}", flush=True)
            if sname == "st_study_tags":
                col = d[["message_id", "symbol", "trading_day", "split", "label", "text", "body"]].copy() \
                    if errors is None else errors
                col[f"score_{mname}"] = s
                errors = col
    res = pd.DataFrame(rows)
    res.to_csv(cfg["paths"]["results"] / "extractor_eval.csv", index=False)
    errors.to_parquet(cfg["paths"]["processed"] / "extractor_errors.parquet", index=False)
    print(res.pivot_table(index="model", columns="eval_set", values="macro_f1").round(3))


if __name__ == "__main__":
    main()
