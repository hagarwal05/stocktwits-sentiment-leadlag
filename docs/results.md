# Results

Every number here comes from a file in `results/`, produced by the script named in each section.

## 0. Dataset statistics (`scripts/dataset_stats.py`)

Full table in `results/dataset_stats.csv`. Example posts with every model's score are in
`results/dataset_examples.csv`.

| corpus | posts | words/post (mean / median / p95) | vocabulary (all / freq ≥ 5) | self-tagged | bullish share of tags |
|---|---|---|---|---|---|
| StockTwits study sample 2019-2022 (scored) | 3,348,782 messages, 249,682 users | 20.8 / 15 / 57 | 295,862 / 76,200 | 46.1% | 76.4% |
| 2018 extractor train (balanced) | 214,532 | 13.9 / 13 / 26 | 53,576 / 15,148 | 100% | 50% |
| 2018 extractor dev (balanced) | 37,128 | 13.8 / 12 / 26 | 21,100 / 5,694 | 100% | 50% |
| SemEval-17 test | 672 | 15.2 / 15 / 25 | 3,746 / 386 | human scores | 66.9% |
| FiQA posts | 675 | 13.4 / 13 / 24 | 3,020 / 352 | human scores | 66.1% |
| StockEmotions | 10,000 | 15.3 / 13 / 33 | 10,450 / 2,718 | 100% | 54.7% |
| PhraseBank AllAgree | 2,264 | 22.4 / 21 / 42 | 6,091 / 1,268 | human labels | 65.3% |

In the scored study sample, 46.8% of posts are made outside market hours, 29.7% tag more than
one ticker, 12.4% contain an emoji and 15.9% a link. By split, the bullish share of tags is
74.3% (train), 83.0% (val, 2021) and 73.0% (test, 2022).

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

**Seed stability** (`scripts/finetune_seeds.py`, `results/finetune_seeds.csv`): the same recipe
rerun with seeds 0, 1, 2. The seed changes both the 100k training sample and the
initialization and shuffling. Accuracy, mean ± std over the 3 seeds:

| eval set | mean ± std | seeds 0 / 1 / 2 | generic model (best baseline) |
|---|---|---|---|
| 2018 dev tags | .792 ± .001 | .791 / .791 / .793 | .645 |
| 2019-22 study tags | .811 ± .003 | .810 / .809 / .815 | .703 |
| SemEval-17 test | .842 ± .015 | .857 / .829 / .839 | .775 |
| FiQA posts | .899 ± .010 | .910 / .891 / .894 | .820 |
| StockEmotions 2020 | .777 ± .001 | .777 / .778 / .777 | .633 |

- On the large StockTwits sets the spread is at most 0.3 points.
- It is wider on the two small human-labeled sets (SemEval 659 posts, FiQA 644). Seed 0, the
  model used throughout, happens to be the best of the three there, so its .857 / .910 slightly
  overstate the typical result. The 3-seed means are the fairer numbers to report.
- The worst seed still beats the generic model on every set: by 5-7 points on SemEval and FiQA
  and by 11-15 points on the StockTwits sets. The fine-tuning gain is not a lucky seed.
- Only seed 0's scores feed the lead/lag and prediction experiments.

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
  class), annotated in section 7.

## 5. Lead/lag and prediction with model sentiment

Daily mean of each model's post scores (fine-tuned FinBERT, zero-shot FinBERT, generic
Twitter RoBERTa, VADER), on the same panel as sections 1-2.

**Cross-correlation, 2019-2021, corr(daily mean score[t], r[t+k]):**

| measure | k=-2 | k=-1 | k=0 | k=+1 | k=+2 |
|---|---|---|---|---|---|
| self-tags | .037 | .121 | .266 | -.026 | -.021 |
| FinBERT fine-tuned | .078 | .181 | .293 | -.010 | -.012 |
| FinBERT zero-shot | .095 | .197 | .317 | -.004 | .001 |
| generic (Twitter RoBERTa) | .091 | .197 | .324 | -.004 | .006 |
| VADER | .068 | .137 | .183 | .003 | .012 |

- Every text model's daily sentiment tracks same-day and previous-day returns more closely
  than the users' own tags, because the models also cover the ~55% of posts with no tag.
  For every model, the correlation with the *next* day's return is between -0.01 and +0.01.
- The models that are worse at recovering users' labels (zero-shot FinBERT, generic; section 4)
  track same-day returns slightly *more* closely than the fine-tuned model (.32 vs .29). A
  plausible reading is that they pick up generic positive/negative tone ("great day",
  "ouch"), which reacts to price moves directly. The fine-tuned model is trained to recover a
  poster's *position*, which is stickier. This is a hypothesis; we haven't tested it.
- Granger tests (3 lags, `results/leadlag_granger.csv`):

  | measure | returns → sentiment, 2019-21 | sentiment → returns, 2019-21 | sentiment → returns, 2022 |
  |---|---|---|---|
  | self-tags | p = .002 | p = .006 | p = .31 |
  | FinBERT fine-tuned | p < 1e-4 | p = .017 | p = .43 |
  | FinBERT zero-shot | p = .002 | p = .19 | p = .15 |
  | generic | p = .0001 | p = .18 | p = .70 |
  | VADER | p = .002 | p = .998 | p = .16 |

  Returns → sentiment is significant for every measure in every sample. Sentiment → returns
  reaches p < .05 only for the two label-based measures (self-tags and the model trained on
  them) in 2019-2021. Their lag coefficients are small and change sign (FinBERT fine-tuned:
  +0.012, -0.020, -0.001), and neither holds in 2022.

**Next-day direction, 2022 test year** (`results/prediction_vs_price.csv`; change in test
accuracy vs the price-only model of the same classifier, with 95% day-block bootstrap CI):

| features | logistic | MLP |
|---|---|---|
| price + self-tags | +0.2 pts [-1.2, +1.5] | -0.1 [-1.9, +1.9] |
| price + FinBERT fine-tuned | -0.1 [-1.1, +0.8] | -1.5 [-3.9, +0.9] |
| price + self-tags + FinBERT fine-tuned | +0.2 [-1.3, +1.6] | +1.6 [-0.2, +3.5] |
| price + FinBERT zero-shot | -0.4 [-1.3, +0.5] | -1.3 [-3.7, +1.3] |
| price + self-tags + FinBERT zero-shot | +0.6 [-0.9, +2.1] | +0.5 [-1.2, +2.4] |
| price + generic (Baseline 3) | -0.1 [-0.7, +0.4] | -1.3 [-3.7, +1.0] |
| price + self-tags + generic | +0.1 [-1.4, +1.7] | +0.5 [-1.2, +2.5] |
| price + VADER | -0.7 [-1.7, +0.3] | -1.6 [-3.9, +0.9] |
| price + self-tags + VADER | -0.3 [-1.7, +1.2] | -0.8 [-2.9, +1.4] |

- For raw next-day direction, every CI includes zero, and test AUCs stay between .48 and .52.
- Over all 36 comparisons (18 above plus the same 18 for abnormal returns vs SPY), exactly one
  CI excludes zero: generic + MLP on abnormal returns, +1.35 points [+0.04, +2.65]. That model's
  accuracy (.529) is still below the majority class (.542) and its AUC is .509. With 36 tests at
  the 5% level, about 2 such results are expected by chance, so we treat it as noise.
- **Combined reading:** a better text model measures crowd mood better (section 4), and that
  mood follows prices more closely, but no sentiment measure predicts the next day's direction
  beyond price features. That is the "lag" answer to the project question, and it matches
  Renault (2020) at the daily frequency.

## 6. Robustness checks (`scripts/run_robustness.py`, `results/robustness.csv`)

Lead/lag on 2019-2021; prediction on the 2022 test year (logistic regression, same protocol).

| variant | measure | corr k=-1 | corr k=0 | corr k=+1 | sentiment → returns p | returns → sentiment p |
|---|---|---|---|---|---|---|
| baseline | self-tags | .121 | .266 | -.026 | .006 | .002 |
| baseline | FinBERT ft | .181 | .293 | -.010 | .016 | <.001 |
| cutoff 15:45 ET | self-tags | .131 | .256 | -.024 | .007 | .002 |
| cutoff 15:45 ET | FinBERT ft | .192 | .281 | -.010 | .019 | <.001 |
| low-coverage window removed | self-tags | .135 | .280 | -.027 | .002 | <.001 |
| low-coverage window removed | FinBERT ft | .186 | .301 | -.011 | .024 | <.001 |
| non-meme (20 tickers) | self-tags | .123 | .280 | -.033 | .018 | <.001 |
| non-meme (20 tickers) | FinBERT ft | .186 | .308 | -.013 | .098 | <.001 |
| meme (GME, AMC) | self-tags | .096 | .128 | **+.049** (p = .009) | .039 | .19 |
| meme (GME, AMC) | FinBERT ft | .129 | .143 | +.028 (p = .17) | .069 | .024 |

- Moving the cutoff to 15:45 ET changes nothing material, so the same-day correlation isn't
  produced by posts written in the last minutes before the close.
- Dropping July 2020 to May 2021 (the archive's low-coverage window) leaves every number
  within about .02 of the baseline.
- **Meme stocks are the one exception.** For GME and AMC, self-tag sentiment has a small
  *positive* correlation with the next day's return in 2019-2021 (+.049, p = .009). It stays
  when January-February 2021 is excluded (+.058, p = .013), but it is gone in the 2022 test year
  (-.016, p = .73). It is also the only group where returns → sentiment is not significant
  (p = .19). With 2 tickers and about 1,500 ticker-days, this is suggestive at most.
- Prediction (2022): no variant gives a CI that excludes zero.
  - Non-meme: self-tags -0.1 points [-1.4, +1.3], FinBERT -0.1 [-1.3, +1.0].
  - Low-coverage window removed: self-tags +0.4 [-1.0, +1.8].
  - Meme: FinBERT +1.4 [-0.8, +3.8], on only 502 test ticker-days.

## 7. Error annotation (`annotation/`, `results/annotation_categories.csv`)

The 200 confident errors of the fine-tuned FinBERT (100 per user tag) were each assigned one
category (definitions in `annotation/GUIDELINES.md`). **These labels come from an LLM
annotator (Claude), not from people** (`annotation/batch_model.csv`). There is one annotator, so
no agreement can be computed yet. Human batches can be added and compared against it with
`scripts/annotation_agreement.py`.

| category | tagged Bearish | tagged Bullish | total |
|---|---|---|---|
| other | 33 | 31 | 64 (32%) |
| sarcasm / irony | 23 | 4 | 27 (13.5%) |
| options or short position | 13 | 10 | 23 (11.5%) |
| needs price context | 6 | 13 | 19 (9.5%) |
| slang / emoji | 5 | 13 | 18 (9%) |
| label noise | 3 | 12 | 15 (7.5%) |
| news / bot / ad | 9 | 6 | 15 (7.5%) |
| multi-ticker mixed | 4 | 6 | 10 (5%) |
| neutral / no opinion | 3 | 2 | 5 (2.5%) |
| question | 1 | 3 | 4 (2%) |

Does the text, on its own, support the user's tag? yes 41.5%, no 10.5%, unclear 48%.

- Sarcasm explains almost a quarter of the errors on Bearish-tagged posts (23 of 100) but only
  4 of the Bullish ones. Bears tend to write mock-cheerful posts that the model reads literally.
- Position talk (puts, shorts, covering) is the second clear failure mode, on both sides.
- Price-target posts ("see you at $6") and slang carry most of the Bullish-tagged errors. Their
  direction depends on where the price is now, or on community slang.
- Only about 1 in 10 errors is clear label noise, where the text contradicts the user's tag.
  For nearly half of the errors the text alone can't tell which side the poster is on.
- `other` is the largest group (32%). It is mostly long market or political rants, and
  long-term-bullish / short-term-bearish posts. A finer category scheme would split it.

## Caveats

- 2020-07 to 2021-05 has more missing (deleted) posts in the archive (`fig1_coverage.png`).
- `bull_ratio` uses only self-tagged posts, about 45% of the total. Untagged posts enter
  through the text models.
- Bootstrap CIs resample whole trading days, which accounts for stocks moving together on
  the same day.
