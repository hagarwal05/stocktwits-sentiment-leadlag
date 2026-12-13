# Results so far

Every number here comes from a file in `results/`, produced by the script named in each section.

## 1. Lead/lag with users' own tags (`scripts/run_leadlag.py`)

Measure: daily bullish share of self-tagged posts, `bull_ratio`, standardized within each
ticker. Sample: 22 tickers, 2019-2021 (train + val years; 2022 shown for comparison).

**Cross-correlation, corr(bull_ratio[t], r[t+k]), 2019-2021** (`results/leadlag_xcorr.csv`,
`results/figures/fig2_xcorr.png`):

| k | -5 | -4 | -3 | -2 | -1 | 0 | +1 | +2 | +3 | +4 | +5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| corr | .024 | .024 | .021 | .037 | .121 | .266 | -.026 | -.021 | -.031 | -.024 | -.018 |

- The strongest link is **same-day** (k = 0, 0.27), followed by **yesterday's return**
  (k = -1, 0.12). Correlations with future returns (k > 0) are small and slightly negative.
- In the Granger tests (`results/leadlag_granger.csv`, 3 lags, ticker fixed effects,
  day-clustered SEs), returns → sentiment is significant in every sample (p ≤ 0.002), and
  strongest for non-meme stocks (F = 79). Sentiment → returns is also significant in 2019-2021
  (p = 0.006), but the coefficients are tiny and change sign across lags (+0.020, -0.020,
  -0.007). The effect disappears in the 2022 test year (p = 0.31).
- **Reading:** daily StockTwits sentiment mostly **lags** returns. It reacts to the same-day
  and previous-day move. Any lead is small, mixed in sign, and doesn't hold out of sample. This
  agrees with Renault (2020): high correlation, but no daily predictability for large caps.
  The small negative k > 0 values hint at reversal after bullish days (Renault 2017 reports a
  next-day reversal at the intraday level), but none of them is individually significant.
- **Post volume** (abnormal post count vs. the trailing 20 days) follows the same pattern
  more strongly. Returns → volume is significant (F = 71, p < 1e-4), volume → returns is not
  (p = 0.83).

## 2. Next-day direction prediction (`scripts/run_prediction.py`)

Train 2019-2020, tune on 2021 (by validation AUC), refit on 2019-2021, test once on 2022.
Up-day share: train .529, val .508, **test .456** (2022 was a down year).

| features | classifier | test acc | macro-F1 | AUC |
|---|---|---|---|---|
| majority (predicts "up") | - | .456 | .313 | .500 |
| price only (Baseline 2) | logistic | .473 | .444 | .484 |
| price only | MLP | .475 | .457 | .497 |
| price + self-tags | logistic | .475 | .445 | .493 |
| price + self-tags | MLP | .475 | .429 | .500 |

- Adding self-tag features changes test accuracy by +0.2 points (95% CI -1.2 to +1.5) with
  logistic regression, and by -0.1 points with the MLP. Neither is distinguishable from zero.
- Every model is at chance level on AUC. The models beat the majority class on accuracy only
  because the majority class ("up") is wrong more often in a bear year.
- Text-model rows are in section 5.

## 3. Earnings event study (`scripts/run_event_study.py`)

266 quarterly earnings releases (17 US-listed tickers, 2019-2022). Each is timed by its SEC
acceptance time and labeled by the reaction-day return minus SPY: good ≥ +3% (88), bad ≤ -3%
(95), neutral (83).

| group | mean abnormal return | bullish share, 24 h before | 24 h after | change |
|---|---|---|---|---|
| good | +9.0% | .746 | .803 | +.057 |
| neutral | -0.2% | .796 | .757 | -.039 |
| bad | -9.1% | .798 | .661 | -.137 |

- **The sanity check passes.** Sentiment moves in the direction of the news *after* the
  release: across events, corr(abnormal return, change in bullish share) = 0.61
  (p < 1e-27).
- **Before the release, sentiment does not anticipate the outcome.** Corr(abnormal return,
  bullish share in the 24 h before) = -0.11 (p = 0.08), if anything slightly the wrong sign.
  Bad-news events had *higher* pre-release bullishness (.798) than good-news events (.746).
- Post volume jumps about 100× the pre-event hourly median in the release hour, for good and
  bad news alike (`fig4_event_volume.png`). The pattern is the same as in section 1: attention
  and sentiment respond to news rather than predict it.

## 4. Extractor quality (`scripts/eval_extractors.py`)

Bullish-vs-bearish accuracy, where a model calls a post bullish if its score
P(pos) - P(neg) is above 0. AUC is in `results/extractor_eval.csv`.

| model | 2018 dev tags (n=37k, 50% bull) | 2019-22 study tags (20k, 76%) | SemEval-17 test (659, 67%) | FiQA posts (644, 66%) | StockEmotions 2020 (1k, 56%) |
|---|---|---|---|---|---|
| VADER | .544 | .520 | .511 | .534 | .498 |
| Twitter RoBERTa (generic, Baseline 3) | .645 | .703 | .775 | .820 | .633 |
| FinBERT zero-shot (ProsusAI) | .604 | .616 | .656 | .728 | .596 |
| **FinBERT fine-tuned on 2018 tags** | **.791** | **.810** | **.857** | **.910** | **.777** |

- Fine-tuning on 100k self-tagged 2018 posts (2 epochs; `results/finetune_history.json`) is
  the largest effect in the whole project. It adds about 19 points over zero-shot FinBERT on
  every StockTwits set.
- It also generalizes to the **human-labeled** sets: SemEval-17 (2011-16) and FiQA (about
  2014-15) were never used for training or tuning.
- Zero-shot FinBERT does *worse* than the generic tweet model on social posts, even though
  it is a finance model. It was trained on news sentences (PhraseBank) and reads slang such as
  "to the moon" or "puts printing" as neutral. On PhraseBank itself (not a valid test for the
  FinBERT models, since they were trained on it) the generic model scores .922.
- VADER is near chance on every StockTwits set, and scores about a third of posts exactly 0.

**Error analysis** (`scripts/error_analysis.py`, `results/error_slices.csv`): accuracy on
the 20k study-period tagged posts, by post type:

| slice | share | VADER | generic | FinBERT zero-shot | FinBERT fine-tuned |
|---|---|---|---|---|---|
| all | 100% | .520 | .703 | .616 | .810 |
| options words (puts/calls/short) | 12.5% | .522 | .601 | .490 | .862 |
| questions | 9.5% | .486 | .576 | .487 | .745 |
| irony markers (lol, lmao) | 2.8% | .558 | .549 | .471 | .745 |
| short (<8 words) | 22.9% | .415 | .712 | .611 | .784 |
| bearish-tagged | 24.0% | .648 | .604 | .628 | .766 |

- Posts about options are where fine-tuning helps most: zero-shot FinBERT drops to chance
  (.490) because "buying puts" sounds negative but is a bearish *position*, and the label
  depends on which side the poster is on. The fine-tuned model gets .862.
- Questions and irony remain the hardest cases for every model.
- `results/error_sample_finbert_ft.csv` holds 200 confident fine-tuned FinBERT errors (100 per
  class) with empty `category` / `notes` columns, for the manual annotation the report asks for.
  A first look suggests many are label noise or position talk, e.g. a post tagged Bearish that
  reads "This is the most bullish I have been in years! 🚀🚀🚀", or one tagged Bullish saying
  "will close my puts tomorrow" (closing a bearish bet).

## 5. Lead/lag and prediction with model sentiment (FinBERT fine-tuned, VADER)

Generic RoBERTa and zero-shot FinBERT rows will be added when their scoring finishes.

**Cross-correlation, 2019-2021, corr(daily mean score[t], r[t+k]):**

| measure | k=-2 | k=-1 | k=0 | k=+1 | k=+2 |
|---|---|---|---|---|---|
| self-tags | .037 | .121 | .266 | -.026 | -.021 |
| FinBERT fine-tuned | .078 | .181 | .293 | -.010 | -.012 |
| VADER | .068 | .137 | .183 | .003 | .012 |

- The fine-tuned model's daily sentiment tracks returns more closely than the users' own tags
  (k = 0: .293 vs .266; k = -1: .181 vs .121), because it also covers the ~55% of posts with no
  tag. Its lagging pattern is even clearer.
- Granger tests (3 lags): returns → FinBERT sentiment p < 1e-4 in every sample. FinBERT
  sentiment → returns p = 0.017 in 2019-2021, with lag coefficients +0.012, -0.020, -0.001. That
  is small and mixed in sign, the same as the self-tags, and p = 0.43 in 2022.
- VADER → returns: p = 0.998 (2019-2021).

**Next-day direction, 2022 test year** (`results/prediction_vs_price.csv`, change in test
accuracy vs the price-only model of the same classifier, 95% day-block bootstrap CI):

| features | logistic | MLP |
|---|---|---|
| price + self-tags | +0.2 pts [-1.2, +1.5] | -0.1 [-1.9, +1.9] |
| price + FinBERT fine-tuned | -0.1 [-1.1, +0.8] | -1.5 [-3.9, +0.9] |
| price + self-tags + FinBERT fine-tuned | +0.2 [-1.3, +1.6] | +1.6 [-0.2, +3.5] |
| price + VADER | -0.7 [-1.7, +0.3] | -1.6 [-3.9, +0.9] |

- No feature set improves on price-only prediction. Every CI includes zero, and test AUCs stay
  between .48 and .51. The one positive MLP row (+1.6) has a CI that includes zero, and it is
  one of 20 comparisons (10 feature sets x 2 targets), so we read it as noise.
- For abnormal returns (vs SPY) the picture is the same.
- **Combined reading:** a better text model measures crowd mood better (section 4), and that
  mood follows prices more closely, but it still does not predict the next day's direction.
  That is the "lag" answer to the project question.

## Caveats

- 2020-07 to 2021-05 has more missing (deleted) posts in the archive (`fig1_coverage.png`).
- `bull_ratio` uses only self-tagged posts, about 45% of the total. Untagged posts enter
  through the text models.
- Bootstrap CIs resample whole trading days, which accounts for stocks moving together on
  the same day.
