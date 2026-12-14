"""Inter-annotator agreement and category counts for the manual error analysis.

Input:  annotation/batch_*.csv, filled in by the annotators (category, tag_matches_text, notes)
Output: results/annotation_agreement.csv  Cohen's kappa + raw agreement per annotator pair, on
                                          the shared items, for `category` and `tag_matches_text`
        results/annotation_categories.csv counts per category (shared items: annotator A's label;
                                          disagreements are listed for adjudication)
        results/annotation_disagreements.csv  shared items where annotators disagree on category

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
        batches[path.stem.removeprefix("batch_")] = d
    if len(batches) < 2:
        raise SystemExit("need at least two filled-in batch files in annotation/")
    empty = [n for n, d in batches.items() if d.category.notna().sum() == 0]
    if empty:
        raise SystemExit(f"no categories filled in yet for: {', '.join(empty)}")
    return batches


def main():
    cfg = load_config()
    batches = load_batches()
    rows, dis = [], []
    for a, b in itertools.combinations(batches, 2):
        m = batches[a].merge(batches[b], on="item_id", suffixes=(f"_{a}", f"_{b}"))
        for field in ["category", "tag_matches_text"]:
            x = m[[f"{field}_{a}", f"{field}_{b}"]].dropna()
            if len(x) == 0:
                continue
            rows.append({"pair": f"{a}-{b}", "field": field, "n_shared": len(x),
                         "raw_agreement": (x.iloc[:, 0] == x.iloc[:, 1]).mean(),
                         "cohen_kappa": cohen_kappa_score(x.iloc[:, 0], x.iloc[:, 1])})
        diff = m[m[f"category_{a}"] != m[f"category_{b}"]]
        dis.append(diff[["item_id", f"body_{a}", f"category_{a}", f"category_{b}"]].rename(
            columns={f"body_{a}": "body"}).assign(pair=f"{a}-{b}"))

    # One label per item: shared items take the first annotator's label (adjudicate disagreements
    # by editing that file), the rest come from whoever annotated them.
    first = next(iter(batches))
    labels = pd.concat(batches.values()).drop_duplicates("item_id", keep="first")
    labels = pd.concat([batches[first], labels]).drop_duplicates("item_id", keep="first")
    cats = (labels.category.value_counts().rename_axis("category").reset_index(name="count")
            .assign(share=lambda d: d["count"] / d["count"].sum()))
    tag = labels.tag_matches_text.value_counts(normalize=True)

    res = cfg["paths"]["results"]
    pd.DataFrame(rows).to_csv(res / "annotation_agreement.csv", index=False)
    cats.to_csv(res / "annotation_categories.csv", index=False)
    pd.concat(dis).to_csv(res / "annotation_disagreements.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print(cats.round(3).to_string(index=False))
    print("does the text support the user's tag?", tag.round(3).to_dict())


if __name__ == "__main__":
    main()
