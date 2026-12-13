"""Lead/lag tests between daily StockTwits sentiment and returns (main question).

For each sentiment measure (self-tag bullish ratio; each scored model's daily mean):
  1. cross-correlation corr(sent[t], r[t+k]), k = -5..5, within-ticker standardized,
     day-clustered SEs. k > 0: sentiment LEADS returns; k < 0: sentiment LAGS returns.
  2. panel Granger tests both ways (p = 3 lags, ticker fixed effects, day-clustered SEs).
Run on the train + val years (2019-2021) and on all years; the test year is never used
to choose anything here, so reporting it is fine (lead/lag is descriptive, not tuned).

Outputs: results/leadlag_xcorr.csv, results/leadlag_granger.csv

usage: python scripts/run_leadlag.py [--models finbert_ft generic vader finbert_zeroshot]
"""
from __future__ import annotations

import argparse

import pandas as pd

from sentlead.config import load_config
from sentlead.leadlag import cross_correlation, granger_panel
from sentlead.panel import add_model_features, load_panel

SAMPLES = {
    "2019-2021": ["train", "val"],
    "2019-2022": ["train", "val", "test"],
    "2022": ["test"],
}
GROUPS = {"all": None, "meme (GME, AMC)": ["GME", "AMC"], "non-meme": "non-meme"}


def subset(panel, splits, group):
    d = panel[panel.split.isin(splits)]
    if group == "non-meme":
        return d[~d.symbol.isin(["GME", "AMC"])]
    return d if group is None else d[d.symbol.isin(group)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[], help="score names in data/processed/scores_<name>.parquet")
    args = ap.parse_args()
    cfg = load_config()
    panel = load_panel(cfg)
    measures = {"self_tags": "bull_ratio", "attention": "abn_posts"}
    if args.models:
        panel = add_model_features(panel, cfg, args.models)
        measures.update({m: f"{m}_mean" for m in args.models})

    xc, gr = [], []
    for sname, splits in SAMPLES.items():
        for gname, group in GROUPS.items():
            d = subset(panel, splits, group)
            for mname, col in measures.items():
                dd = d.dropna(subset=[col, "ret"])
                c = cross_correlation(dd, col, "ret", max_lag=5)
                xc.append(c.assign(measure=mname, sample=sname, group=gname))
                for x, y in [(col, "ret"), ("ret", col)]:
                    r = granger_panel(dd, x=x, y=y, p=3, controls=["mkt_ret"])
                    gr.append({"measure": mname, "sample": sname, "group": gname,
                               "direction": "sentiment -> returns" if x == col else "returns -> sentiment",
                               "F": r["F"], "p_value": r["p_value"], "n": r["n"],
                               **{f"coef_l{i + 1}": v for i, v in enumerate(r["coefs"].values())}})
            print(f"done {sname} / {gname}")

    res = cfg["paths"]["results"]
    pd.concat(xc).to_csv(res / "leadlag_xcorr.csv", index=False)
    pd.DataFrame(gr).to_csv(res / "leadlag_granger.csv", index=False)
    g = pd.DataFrame(gr)
    print(g[g.group == "all"].pivot_table(index=["measure", "direction"], columns="sample", values="p_value").round(4))


if __name__ == "__main__":
    main()
