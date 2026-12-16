# Does StockTwits Sentiment Lead or Lag Price Moves?

Harshil Agarwal, Hyeran Ryu, Marcus Young, Andrew Yu, Yanming Zhang

We test whether daily StockTwits investor sentiment **leads** (predicts) or **lags** (reacts to)
stock returns, for 22 heavily discussed tickers over 2019-2022. Three ways of measuring
sentiment are compared:

1. the users' own Bullish/Bearish tags (no NLP)
2. a generic sentiment model
3. FinBERT fine-tuned on StockTwits posts

Each measure goes through lead/lag tests (cross-correlations and panel Granger tests) and
next-day direction prediction against price-only baselines.

**Main findings** (details in [`docs/results.md`](docs/results.md)):
- Sentiment lags returns. Every measure tracks the same day's return (correlation 0.18-0.32)
  and the previous day's, but not the next day's (-0.03 to +0.01).
- No sentiment measure improves next-day direction prediction over price features in the 2022
  test year.
- Fine-tuning FinBERT on 2018 self-tags is the best way to read the posts: 0.81 accuracy on
  2019-2022 tagged posts and 0.84-0.90 on human-labeled benchmarks (3-seed means), versus
  0.60-0.73 for zero-shot FinBERT.

Why the data, timing and splits are set up the way they are is explained in
[`docs/design.md`](docs/design.md).

**Full results for your own analysis** (release
[`results-v1`](https://github.com/hagarwal05/stocktwits-sentiment-leadlag/releases/tag/results-v1)):
- `daily_panel.csv`, 7.6 MB: every ticker-day 2019-2022 with returns, post counts, tags and each
  model's daily sentiment.
- `post_scores.parquet`, 255 MB: every scored post with its tag and all four model scores.
- Column descriptions are in `results-README.txt` in the same release.
- `results/` in the repo holds the summary tables behind the write-up.

**Sentiment models compared:**

| name in the code | model |
|---|---|
| `finbert_ft` | `ProsusAI/finbert` fine-tuned on 2018 StockTwits Bullish/Bearish tags (this project) |
| `finbert_zeroshot` | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert), off the shelf |
| `generic` | [`cardiffnlp/twitter-roberta-base-sentiment-latest`](https://huggingface.co/cardiffnlp/twitter-roberta-base-sentiment-latest), a general-purpose tweet sentiment model |
| `vader` | VADER lexicon (`vaderSentiment` package) |

## Repository layout

```
configs/default.yaml      every setting: tickers, date ranges, splits, sampling, paths
src/sentlead/             library code (imported by the scripts)
  calendar.py             map post timestamps to NYSE trading days (after-hours/weekends roll forward)
  stocktwits.py           anonymous access to the NYU StockTwits S3 archive
  text.py                 post normalization (mask cashtags/URLs/mentions)
  sentiment.py            score posts with Hugging Face models or VADER -> score in [-1, 1]
  finetune.py             fine-tune FinBERT on Bullish/Bearish self-tags
  evalsets.py             bullish/bearish evaluation sets and metrics for the extractors
  features.py             aggregate posts into ticker x day features
  panel.py                load the ticker x day panel, lagged price features, model-score joins
  models.py               majority / logistic regression / MLP direction classifiers
  experiment.py           shared protocol: tune on validation, refit, evaluate once on test
  leadlag.py              cross-correlation and panel Granger lead/lag tests
  evaluate.py             accuracy / F1 / MCC / AUC and day-block bootstrap tests
scripts/
  fetch_data.py           download the prepared data release (fast path)
  download_*.py           rebuild the raw data from the original sources
  build_dataset.py        raw downloads -> data/processed/ + results/data_summary.csv
  dataset_stats.py        post lengths, vocabulary, tag rates, example posts with model scores
  export_results.py       full daily panel + per-post scores as flat files (release results-v1)
  finetune_finbert.py     fine-tune the extractor (GPU recommended)
  finetune_seeds.py       rerun fine-tuning with more seeds (stability check)
  score_posts.py          score posts with any sentiment model
  eval_extractors.py      post-level accuracy of every model on every eval set
  error_analysis.py       accuracy by post type + a sample of errors for manual annotation
  run_leadlag.py          lead/lag tests (main research question)
  run_prediction.py       next-day direction vs baselines
  run_event_study.py      hourly sentiment and volume around earnings releases
  run_robustness.py       15:45 cutoff, low-coverage window removed, meme vs non-meme
  make_figures.py         report figures -> results/figures/
  make_annotation_batches.py  split the error sample into per-annotator files
  annotation_agreement.py     Cohen's kappa and category counts once annotation is done
  package_data.py         maintainers: package data/processed for a GitHub release
notebooks/
  01_explore_data.ipynb             coverage tables, example posts, a first lead/lag look
  02_colab_finetune_and_score.ipynb fine-tuning and scoring on a Colab GPU
annotation/               error categories (GUIDELINES.md) and annotation files
tests/                    unit tests (pytest)
docs/                     results write-up, design decisions, bibliography (references.bib)
data/, models/            generated, git-ignored
results/                  result tables and figures
```

## Pipeline status

Results to date, with tables and interpretation, are in [`docs/results.md`](docs/results.md).
Figures are in `results/figures/`.

| stage | script | status |
|---|---|---|
| data download and processing | `download_*.py`, `build_dataset.py` | done |
| dataset statistics and examples | `dataset_stats.py` | done |
| FinBERT fine-tuning (100k 2018 self-tags) | `finetune_finbert.py` | done (0.791 dev accuracy) |
| seed stability (3 seeds) | `finetune_seeds.py` | done (0.792 ± 0.001 dev accuracy) |
| scoring posts (3.35M messages x 4 models) | `score_posts.py` | done: fine-tuned FinBERT, zero-shot FinBERT, generic RoBERTa, VADER |
| extractor evaluation and error analysis | `eval_extractors.py`, `error_analysis.py` | done |
| error annotation (200 FinBERT errors) | `annotation_agreement.py` | done as an LLM pass (`annotation/batch_model.csv`); human batches can be added |
| lead/lag tests | `run_leadlag.py` | done for self-tags, attention and all four models |
| next-day prediction vs baselines | `run_prediction.py` | done for self-tags and all four models |
| earnings event study | `run_event_study.py` | done |
| robustness checks | `run_robustness.py` | done |
| figures | `make_figures.py` | done |
| full results export (release `results-v1`) | `export_results.py` | done |

To reproduce the analysis after `fetch_data.py`, run the scoring step first (about 2 h per BERT
model on an Apple M-series GPU). The finished scores are also published in `results-v1`, but
the scripts read them from `data/processed/`, so rescoring is the supported path:

```bash
python scripts/download_benchmarks.py
python scripts/finetune_finbert.py
python scripts/score_posts.py --model models/finbert-stocktwits --name finbert_ft
python scripts/score_posts.py --model ProsusAI/finbert --name finbert_zeroshot
python scripts/score_posts.py --model cardiffnlp/twitter-roberta-base-sentiment-latest --name generic
python scripts/score_posts.py --model vader
python scripts/eval_extractors.py && python scripts/error_analysis.py
python scripts/run_leadlag.py    --models finbert_ft finbert_zeroshot generic vader
python scripts/run_prediction.py --models finbert_ft finbert_zeroshot generic vader
python scripts/run_event_study.py
python scripts/run_robustness.py
python scripts/dataset_stats.py
python scripts/finetune_seeds.py --seeds 1 2     # optional, ~40 min per seed on a GPU
python scripts/make_figures.py
python scripts/export_results.py                  # daily_panel.csv + post_scores.parquet -> data/exports/
```

Error annotation: `annotation/batch_model.csv` is an LLM pass over all 200 errors. To add human
annotators and measure agreement:

```bash
python scripts/make_annotation_batches.py --annotators AB CD   # writes annotation/batch_<name>.csv
# each annotator fills in category / tag_matches_text / notes, following annotation/GUIDELINES.md
python scripts/annotation_agreement.py                         # category counts + kappa -> results/
```

## Setup

Python 3.10+ (tested on 3.12). From the repo root:

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # exact tested versions
pip install -e .                                      # makes `import sentlead` work
pytest -q                                             # 12 tests, ~30 s
```

On Google Colab, skip `requirements.txt` (keep Colab's own torch build) and run
`pip install -e .` after cloning.

## Getting the data

There are two options.

There are two GitHub releases:

| release | contents | use it for |
|---|---|---|
| [`data-v1`](https://github.com/hagarwal05/stocktwits-sentiment-leadlag/releases/tag/data-v1) | processed inputs: posts, panel counts, extractor train/dev, prices, events (617 MB) | running the pipeline (`fetch_data.py`) |
| [`results-v1`](https://github.com/hagarwal05/stocktwits-sentiment-leadlag/releases/tag/results-v1) | finished outputs: `daily_panel.csv`, `post_scores.parquet`, column guide | exploring the results without running anything |

### Option A: download the prepared data (recommended, ~1 min)

```bash
python scripts/fetch_data.py          # pulls the `data-v1` GitHub release into data/
python scripts/download_benchmarks.py # labeled sentiment test sets (third-party licenses, not re-hosted)
```

### Option B: rebuild everything from the original sources (~1 h, network-bound)

No accounts or API keys are needed for any step.

| step | command | source | time | output |
|---|---|---|---|---|
| 1 | `python scripts/download_prices.py` | Yahoo Finance | 1 min | `data/prices/prices_daily.csv` |
| 2 | `python scripts/download_stocktwits.py --step meta` | NYU StockTwits archive, S3 | ~15 min, streams 26 GB | `data/stocktwits/meta/` (0.5 GB) |
| 3 | `python scripts/download_stocktwits.py --step text --workers 5` | same | ~40 min, streams 46 GB | `data/stocktwits/text/` (0.2 GB) |
| 4 | `python scripts/download_events.py` | SEC EDGAR | 2 min | `data/events/earnings_events.csv` |
| 5 | `python scripts/download_benchmarks.py` | HF Hub / GitHub | 1 min | `data/benchmarks/` |
| 6 | `python scripts/build_dataset.py` | local | 3 min | `data/processed/`, `results/data_summary.csv` |

Steps 2-3 stream the archive's CSV files (it is not partitioned by ticker) and keep only
matching rows, so disk use stays around 1 GB. Both steps resume if interrupted. Use
`--workers N` to fit your bandwidth and RAM (about 0.7 GB per worker).

### Data sources

| data | source | coverage used | notes |
|---|---|---|---|
| StockTwits posts | NYU StockTwits archive, `s3://stocktwits-nyu` (us-west-2, public). README: https://stocktwits-nyu.s3.us-west-2.amazonaws.com/dataset/README.md. Paper: Li, Al Ansari & Kaufman (2025), *J. Quantitative Description: Digital Media* 5, doi:10.51685/jqd.2025.020 | 2018-01-01 to 2022-12-31 | Anonymous user id, UTC timestamp, Bullish/Bearish tag, cashtags, text. Terms: "no restrictions on the use of this data; attribution of original source is requested." |
| Daily prices | Yahoo Finance via `yfinance` (falls back to Yahoo's chart endpoint) | 2017-12 to 2023-01 | Split- and dividend-adjusted. |
| Earnings releases | SEC EDGAR submissions API, 8-K item 2.02 | 2018 to Jan 2023 | Acceptance time to the second, which sets the reaction day. |
| Financial PhraseBank | `takala/financial_phrasebank` (official zip) | - | CC BY-NC-SA 3.0. Evaluation only; ProsusAI/finbert was trained on it. |
| FiQA-2018 posts | `pauri32/fiqa-2018` | - | Evaluation only. |
| SemEval-2017 Task 5 microblog test set | text copy in GitHub `Mozzie91/Semeval_Headlines` | - | The official release has IDs only. Evaluation only; not redistributed. |
| StockEmotions | GitHub `adlnlp/StockEmotions` | 2020 | Self-tagged StockTwits posts. Evaluation only (inside the study period). |

### Processed files (`data/processed/`)

| file | rows | one row per | key columns |
|---|---|---|---|
| `panel_counts.parquet` | 27,523 | ticker x trading day, 2018-2022 | `n_posts`, `n_bull`, `n_bear`, `bull_ratio`, `bullishness`, `tag_disagreement`, `ret` (same window), `ret_next`, `y_up` (target), `log_volume`, `mkt_ret`, `split` |
| `posts.parquet` | 3.55M | (post, ticker), study period, at most 200 per ticker-day | `created_at` (UTC), `trading_day`, `in_session`, `self_label` (+1/-1/NaN), `text` (normalized), `body` (raw), `split` |
| `extractor_train.parquet` / `extractor_dev.parquet` | 214,532 / 37,128 | 2018 tagged post (balanced; train Jan-Oct, dev Nov-Dec) | `text`, `label` (1 Bullish, 0 Bearish) |

Post text is normalized before it reaches any model: cashtags become `$TICKER`, links `[URL]`
and mentions `@USER`, and posts with fewer than 3 real words are dropped. The raw text is kept
in `body`.

## Experimental design

- **Windows and alignment.** Each post is assigned to trading day *t* if it was made after the
  previous close and at or before day *t*'s close (16:00 ET, NYSE calendar, half days and
  daylight saving handled). After-hours and weekend posts roll forward to the next trading day.
  Return `r[t]` is close-to-close over the same interval.
- **Prediction target.** At the close of day *t*, using posts up to and including day *t*,
  predict whether `r[t+1] > 0`.
- **Chronological split.**

  | split | dates | use |
  |---|---|---|
  | extractor train / dev | 2018 | fine-tune FinBERT |
  | train | 2019-2020 | fit the direction classifiers |
  | val | 2021 | tune hyperparameters |
  | test | 2022 | touched once |

- **Baselines.**
  1. Majority class.
  2. Logistic regression on price-only features (lagged returns, volume, market return).
  3. The same classifier with features from a generic sentiment model
     (`cardiffnlp/twitter-roberta-base-sentiment-latest`; VADER as a lexicon floor).

  We also use a no-NLP baseline, the daily self-tagged bullish ratio.
- **Proposed model.** `ProsusAI/finbert` with a new 2-class head, fine-tuned on 2018 Bullish/Bearish
  self-tags with cashtags masked. Its daily aggregates (mean, max, slope, dispersion) feed a
  logistic regression or MLP together with the price features.
- **Lead/lag.** Within-ticker cross-correlations `corr(sent[t], r[t+k])` for k = -5..5, with
  standard errors clustered by day, and panel Granger tests in both directions with ticker fixed
  effects.
- **Earnings events.** Hourly post volume and sentiment around SEC-timestamped earnings releases,
  split by good/bad reaction (|abnormal return| ≥ 3%).

## Compute

Scoring the 3.55M sampled posts with one BERT-size model takes about 1.5 h on an Apple M3 Pro
(MPS, fp16, measured throughput) and an estimated 20-40 min on a Colab T4. Fine-tuning FinBERT
on 100k posts for 2 epochs is an estimated 10-15 min on a T4. Everything else runs on a laptop
CPU in minutes. `sentiment.py` uses CUDA, then MPS, then CPU, whichever is available.

## Troubleshooting

- **yfinance reports "possibly delisted" for every ticker.** That's a network or SSL problem,
  not a delisting. `download_prices.py` then falls back to Yahoo's chart endpoint automatically.
  On a network with a TLS-inspecting proxy, `pip install truststore` and add
  `import truststore; truststore.inject_into_ssl()` at the top of the script, or use another network.
- **Out of memory during step 3.** Lower `--workers`.
- **Step 2 or 3 was interrupted.** Re-run the same command. Finished part files are skipped.

## Citation of data and prior work

The bibliography is in [`docs/references.bib`](docs/references.bib) (34 entries, each checked
against its DOI, ACL Anthology or arXiv record). Please cite the StockTwits archive
(Li, Al Ansari & Kaufman, 2025) whenever the data is used.
