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

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from sentlead.config import load_config
from sentlead.sentiment import get_scorer
from sentlead.text import clean_post

MODELS = {
    "vader": "vader",
    "generic": "cardiffnlp/twitter-roberta-base-sentiment-latest",
    "finbert_zeroshot": "ProsusAI/finbert",
    "finbert_ft": "models/finbert-stocktwits",
}
PHRASEBANK_TRAINED = {"finbert_zeroshot", "finbert_ft"}


def eval_sets(cfg) -> dict[str, pd.DataFrame]:
    proc, bench = cfg["paths"]["processed"], cfg["paths"]["benchmarks"]
    sets = {"st_dev_2018": pd.read_parquet(proc / "extractor_dev.parquet")[["text", "label"]]}
    posts = pd.read_parquet(proc / "posts.parquet", columns=["message_id", "symbol", "trading_day", "split",
                                                            "self_label", "text", "body"])
    tagged = posts[posts.self_label.notna()].drop_duplicates("message_id")
    sets["st_study_tags"] = (tagged.sample(20_000, random_state=0)
                             .assign(label=lambda d: (d.self_label == 1).astype(int)))
    for name, f in [("semeval17_test", "semeval17_test"), ("fiqa_posts", "fiqa_posts"),
                    ("stockemotions", "stockemotions")]:
        d = pd.read_parquet(bench / f"{f}.parquet")
        if name == "stockemotions":
            d = d[d.split == "test"]
        sets[name] = d[d.label >= 0].assign(text=lambda x: x.text.map(clean_post))[["text", "label"]]
    pb = pd.read_parquet(bench / "phrasebank.parquet")
    sets["phrasebank_all"] = pb[(pb.agreement == "AllAgree") & (pb.label >= 0)][["text", "label"]]
    return sets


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
            y, yhat = d.label.to_numpy(), (s > 0).astype(int)
            rows.append({"model": mname, "eval_set": sname, "n": len(d), "bull_share": y.mean(),
                         "accuracy": accuracy_score(y, yhat), "macro_f1": f1_score(y, yhat, average="macro"),
                         "auc": roc_auc_score(y, s), "pred_bull_share": yhat.mean()})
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
