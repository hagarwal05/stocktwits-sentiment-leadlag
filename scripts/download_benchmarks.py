"""Download labeled financial-sentiment benchmarks used to evaluate the sentiment extractors.

All are evaluation sets only (the extractor is trained on 2018 StockTwits self-tags):
  phrasebank     Financial PhraseBank (Malo et al. 2014), official zip on the HF Hub, CC BY-NC-SA 3.0.
                 ProsusAI/finbert was trained on it, so never use it to evaluate FinBERT variants.
  fiqa_posts     FiQA-2018 Task 1 microblog posts (~2014-15), human scores in [-1, 1].
  semeval17_test SemEval-2017 Task 5 microblog test set (StockTwits + Twitter, 2011-16) with text.
                 The official release has IDs only (platform terms forbid sharing text); this copy
                 with text and gold scores is a third-party mirror, used for research evaluation only.
  stockemotions  StockEmotions (Lee et al. 2023), StockTwits 2020 posts with bullish/bearish self-tags.
                 It falls inside the study period, so it is used for evaluation, never training.

Files are written to data/benchmarks/<name>.parquet with columns text, label (1 bullish/positive,
0 bearish/negative, -1 neutral where available) and score where available. None are committed.

usage: python scripts/download_benchmarks.py
"""
from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

from sentlead.config import load_config

SEMEVAL_URL = ("https://raw.githubusercontent.com/Mozzie91/Semeval_Headlines/master/"
               "data/finance/Microblogs_Testdata_withscores.json")
STOCKEMO_URL = "https://raw.githubusercontent.com/adlnlp/StockEmotions/main/tweet/{}_stockemo.csv"


def phrasebank() -> pd.DataFrame:
    path = hf_hub_download("takala/financial_phrasebank", "data/FinancialPhraseBank-v1.0.zip", repo_type="dataset")
    frames = []
    with zipfile.ZipFile(path) as z:
        for agree in ["AllAgree", "75Agree", "66Agree", "50Agree"]:
            lines = z.read(f"FinancialPhraseBank-v1.0/Sentences_{agree}.txt").decode("iso-8859-1").splitlines()
            rows = [l.rsplit("@", 1) for l in lines if l.strip()]
            frames.append(pd.DataFrame(rows, columns=["text", "sentiment"]).assign(agreement=agree))
    df = pd.concat(frames, ignore_index=True)
    df["label"] = df.sentiment.map({"positive": 1, "negative": 0, "neutral": -1})
    return df


def fiqa_posts() -> pd.DataFrame:
    from datasets import load_dataset

    ds = load_dataset("pauri32/fiqa-2018")
    df = pd.concat([ds[s].to_pandas().assign(split=s) for s in ds], ignore_index=True)
    df = df[df["format"] == "post"].rename(columns={"sentence": "text", "sentiment_score": "score"})
    df["label"] = (df.score > 0).astype(int).where(df.score.abs() > 0.1, -1)
    return df[["text", "score", "label", "split"]].drop_duplicates("text")


def semeval17_test() -> pd.DataFrame:
    df = pd.DataFrame(json.loads(requests.get(SEMEVAL_URL, timeout=60).text))
    df["score"] = df["sentiment score"].astype(float)
    df = df.drop_duplicates("id")  # one row per message (multi-cashtag rows share a text)
    df["label"] = (df.score > 0).astype(int).where(df.score != 0, -1)
    return df[["id", "source", "cashtag", "text", "score", "label"]]


def stockemotions() -> pd.DataFrame:
    frames = [pd.read_csv(io.StringIO(requests.get(STOCKEMO_URL.format(s), timeout=60).text)).assign(split=s)
              for s in ["train", "val", "test"]]
    df = pd.concat(frames, ignore_index=True)
    df["label"] = (df.senti_label == "bullish").astype(int)
    return df.rename(columns={"original": "text"})[["id", "date", "ticker", "text", "label", "emo_label", "split"]]


def main():
    out = load_config()["paths"]["benchmarks"]
    for name, fn in [("phrasebank", phrasebank), ("fiqa_posts", fiqa_posts),
                     ("semeval17_test", semeval17_test), ("stockemotions", stockemotions)]:
        try:
            df = fn()
        except Exception as exc:
            print(f"{name}: FAILED ({type(exc).__name__}: {exc})")
            continue
        df.to_parquet(out / f"{name}.parquet", index=False)
        print(f"{name}: {len(df):,} rows, label counts {df.label.value_counts().to_dict()}")


if __name__ == "__main__":
    main()
