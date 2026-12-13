# Results so far

Every number here comes from a file in `results/`, produced by the script named in each section.
Sections marked *pending* are waiting on model scores.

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
- The text-model rows (generic, FinBERT) are *pending*.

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

## 4. Extractor quality (`scripts/eval_extractors.py`) *pending*

## 5. Model-based lead/lag and prediction *pending*

## Caveats

- 2020-07 to 2021-05 has more missing (deleted) posts in the archive (`fig1_coverage.png`).
- `bull_ratio` uses only self-tagged posts, about 45% of the total. Untagged posts enter
  through the text models.
- Bootstrap CIs resample whole trading days, which accounts for stocks moving together on
  the same day.
