"""Seed stability of the fine-tuned extractor (robustness check for section 6 of the report).

Repeats the exact recipe of finetune_finbert.py (100k balanced 2018 posts, 2 epochs, lr 2e-5,
batch 32) with different seeds. The seed changes both the training sample and the model
initialization/shuffling. Each run is evaluated on every bullish/bearish eval set; seed 0 is
the model used everywhere else in the project. The scores of seeds 1-2 are not used for the
lead/lag or prediction experiments.

Output: results/finetune_seeds.csv (one row per seed x eval set), plus a mean/std summary
        printed to stdout. Models are written to models/seeds/seed<k>/ (git-ignored).

usage: python scripts/finetune_seeds.py [--seeds 1 2]
"""
from __future__ import annotations

import argparse

import pandas as pd

from sentlead.config import load_config
from sentlead.evalsets import binary_metrics, eval_sets
from sentlead.finetune import balanced_sample, finetune
from sentlead.sentiment import HFScorer


def evaluate(model_dir, sets) -> list[dict]:
    scorer = HFScorer(str(model_dir))
    return [{"eval_set": name, **binary_metrics(d.label.to_numpy(), scorer.score(d.text.tolist(), progress=False))}
            for name, d in sets.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    ap.add_argument("--n-train", type=int, default=100_000)
    args = ap.parse_args()
    cfg = load_config()
    proc, models = cfg["paths"]["processed"], cfg["paths"]["models"]
    sets = eval_sets(cfg, include_phrasebank=False)
    train_all = pd.read_parquet(proc / "extractor_train.parquet")
    dev = pd.read_parquet(proc / "extractor_dev.parquet")

    out = cfg["paths"]["results"] / "finetune_seeds.csv"
    rows = pd.read_csv(out).to_dict("records") if out.exists() else []
    done = {r["seed"] for r in rows}
    if 0 not in done:  # the main model (seed 0) already exists
        rows += [{"seed": 0, **r} for r in evaluate(models / "finbert-stocktwits", sets)]
    for seed in args.seeds:
        if seed in done:
            continue
        mdir = models / "seeds" / f"seed{seed}"
        train = balanced_sample(train_all, args.n_train // 2, seed)
        finetune(train, dev, "ProsusAI/finbert", str(mdir), seed=seed)
        rows += [{"seed": seed, **r} for r in evaluate(mdir, sets)]
        pd.DataFrame(rows).to_csv(out, index=False)  # save after every seed
        print(f"seed {seed} done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out, index=False)
    print(res.groupby("eval_set")[["accuracy", "macro_f1", "auc"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
