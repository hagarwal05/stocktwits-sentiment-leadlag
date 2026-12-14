"""Bullish-vs-bearish evaluation sets for post-level sentiment extractors.

All sets are binary (1 = bullish/positive, 0 = bearish/negative; neutral items dropped):
    st_dev_2018       2018 Nov-Dec StockTwits self-tags (extractor dev set, balanced)
    st_study_tags     20k self-tagged posts from the study period 2019-2022 (natural balance)
    semeval17_test    SemEval-2017 Task 5 microblogs, human scores (StockTwits + Twitter, 2011-16)
    fiqa_posts        FiQA-2018 microblog posts, human scores
    stockemotions     StockEmotions test split (2020 self-tags)
    phrasebank_all    PhraseBank AllAgree news sentences (not valid for FinBERT models, which
                      were trained on PhraseBank)
A model predicts bullish when its score P(pos) - P(neg) > 0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from sentlead.text import clean_post


def eval_sets(cfg, include_phrasebank: bool = True) -> dict[str, pd.DataFrame]:
    proc, bench = cfg["paths"]["processed"], cfg["paths"]["benchmarks"]
    sets = {"st_dev_2018": pd.read_parquet(proc / "extractor_dev.parquet")[["text", "label"]]}
    posts = pd.read_parquet(proc / "posts.parquet", columns=["message_id", "symbol", "trading_day", "split",
                                                            "self_label", "text", "body"])
    tagged = posts[posts.self_label.notna()].drop_duplicates("message_id")
    sets["st_study_tags"] = (tagged.sample(20_000, random_state=0)
                             .assign(label=lambda d: (d.self_label == 1).astype(int)))
    for name in ["semeval17_test", "fiqa_posts", "stockemotions"]:
        d = pd.read_parquet(bench / f"{name}.parquet")
        if name == "stockemotions":
            d = d[d.split == "test"]
        sets[name] = d[d.label >= 0].assign(text=lambda x: x.text.map(clean_post))[["text", "label"]]
    if include_phrasebank:
        pb = pd.read_parquet(bench / "phrasebank.parquet")
        sets["phrasebank_all"] = pb[(pb.agreement == "AllAgree") & (pb.label >= 0)][["text", "label"]]
    return sets


def binary_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    yhat = (scores > 0).astype(int)
    return {"n": len(y), "bull_share": float(y.mean()), "accuracy": accuracy_score(y, yhat),
            "macro_f1": f1_score(y, yhat, average="macro"), "auc": roc_auc_score(y, scores),
            "pred_bull_share": float(yhat.mean())}
