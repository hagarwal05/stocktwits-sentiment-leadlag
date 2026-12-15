"""Category counts and inter-annotator agreement for the error annotation.

Input:  annotation/batch_*.csv, one per annotator (category, tag_matches_text, notes filled in).
        annotation/batch_model.csv is a full pass over all 200 items by an LLM annotator; human
        batches (from make_annotation_batches.py) can be added and are compared against it.
Output: results/annotation_categories.csv  counts per category and by the user's tag
        results/annotation_agreement.csv   Cohen's kappa + raw agreement for every annotator pair
                                           on the items both labeled (only when >= 2 batches)
        results/annotation_disagreements.csv  items where a pair disagrees on category

usage: python scripts/annotation_agreement.py
"""
from __future__ import annotations

import itertools

import pandas as pd
from sklearn.metrics import cohen_kappa_score

from sentlead.config import ROOT, load_config

CATEGORIES = {
    "label_noise", "sarcasm_irony", "options_or_short_position", "neutral_or_no_opinion",
    "needs_price_context", "slang_or_emoji", "question", "multi_ticker_mixed", "news_or_bot", "other",
}


def load_batches() -> dict[str, pd.DataFrame]:
    batches = {}
    for path in sorted((ROOT / "annotation").glob("batch_*.csv")):
        d = pd.read_csv(path, dtype={"category": str, "tag_matches_text": str})
        d["category"] = d.category.str.strip().str.lower()
        d["tag_matches_text"] = d.tag_matches_text.str.strip().str.lower()
        bad = d[d.category.notna() & ~d.category.isin(CATEGORIES)]
        if len(bad):
            raise SystemExit(f"{path.name}: unknown categories {sorted(bad.category.unique())}; "
                             f"allowed: {sorted(CATEGORIES)}")
        if d.category.notna().sum() == 0:
            raise SystemExit(f"{path.name}: no categories filled in yet")
        batches[path.stem.removeprefix("batch_")] = d
    if not batches:
        raise SystemExit("no batch files in annotation/")
    return batches


def agreement(batches: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, dis = [], []
    for a, b in itertools.combinations(batches, 2):
        m = batches[a].merge(batches[b], on="item_id", suffixes=(f"_{a}", f"_{b}"))
        for field in ["category", "tag_matches_text"]:
            x = m[[f"{field}_{a}", f"{field}_{b}"]].dropna()
            if len(x):
                rows.append({"pair": f"{a}-{b}", "field": field, "n_shared": len(x),
                             "raw_agreement": (x.iloc[:, 0] == x.iloc[:, 1]).mean(),
                             "cohen_kappa": cohen_kappa_score(x.iloc[:, 0], x.iloc[:, 1])})
        diff = m[m[f"category_{a}"] != m[f"category_{b}"]]
        dis.append(diff[["item_id", f"body_{a}", f"category_{a}", f"category_{b}"]].rename(
            columns={f"body_{a}": "body"}).assign(pair=f"{a}-{b}"))
    return pd.DataFrame(rows), (pd.concat(dis) if dis else pd.DataFrame())


def main():
    cfg = load_config()
    res = cfg["paths"]["results"]
    batches = load_batches()

    # Category counts from one label per item: the model pass if present (it covers every item),
    # otherwise the first batch that labeled the item.
    order = sorted(batches, key=lambda n: n != "model")
    labels = pd.concat([batches[n].assign(annotator=n) for n in order]).drop_duplicates("item_id", keep="first")
    cats = pd.crosstab(labels.category, labels.user_tag, margins=True, margins_name="total")
    cats = cats.sort_values("total", ascending=False)
    cats["share"] = cats["total"] / len(labels)
    cats.to_csv(res / "annotation_categories.csv")
    print(f"{len(labels)} items, labels from: {labels.annotator.value_counts().to_dict()}")
    print(cats.round(3).to_string())
    print("does the text support the user's tag?",
          labels.tag_matches_text.value_counts(normalize=True).round(3).to_dict())

    if len(batches) >= 2:
        agree, dis = agreement(batches)
        agree.to_csv(res / "annotation_agreement.csv", index=False)
        dis.to_csv(res / "annotation_disagreements.csv", index=False)
        print(agree.round(3).to_string(index=False))
    else:
        print("one annotator only: add a second batch file to compute agreement")


if __name__ == "__main__":
    main()
