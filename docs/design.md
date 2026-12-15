# Design decisions

Why the data, timing, splits and models are set up the way they are. Numbers come from the
downloaded data (`results/data_summary.csv`, `results/dataset_stats.csv`) unless a source is cited.

## Data source and coverage

**The public StockTwits API is not usable for history.** It returns the latest 30 messages per
request, and older history needs partner-level access. We use the **NYU StockTwits archive**
(Li, Al Ansari & Kaufman, 2025), a public S3 bucket (`s3://stocktwits-nyu`, us-west-2). It holds
every post from 2008-05-27 to 2023-08 that had not been deleted at scrape time: anonymous user
id, timestamp (UTC, to the second), the user's Bullish/Bearish tag, the cashtags, and the text.
The data terms say "there are no restrictions on the use of this data; attribution of original
source is requested."

The paper's Table 1 lists an end date of 2021-11-03, but the bucket has continuous daily
coverage through 2022-12-31 (checked day by day). We use:

| period | dates | use |
|---|---|---|
| extractor | 2018-01-01 to 2018-12-31 | fine-tune FinBERT on users' Bullish/Bearish tags (Jan-Oct train, Nov-Dec dev) |
| study | 2019-01-02 to 2022-12-30 (1,008 trading days) | lead/lag analysis and next-day prediction |

**Coverage for the 22 study tickers, 2019-2022:** 35.8M (post, ticker) pairs, from about 170k
(GOOGL) to 9.2M (SPY) per ticker.
- Every ticker except GME and AMC had at least 20 posts on at least 99.9% of trading days, and
  the median ticker has about 400 posts per day.
- GME and AMC are thin before mid-2020 (20+ posts on 94% and 90% of days), so they are also
  reported separately as a "meme" group.
- For scoring we keep a seeded random sample of at most 200 posts per (ticker, trading day):
  3.99M (post, ticker) pairs, of which 3.55M remain after dropping posts with fewer than 3 real
  words.
- Count-based features (volume, bull/bear ratio, disagreement) use **all** posts, not the sample.

**Known data caveat:** posts deleted before the scrape are missing. That is about 4% normally,
rising to 12-25% from July 2020 to May 2021 (archive paper, and our own id-gap check). Rerunning
the analysis without that window changes the results by about .02 or less
(`results/robustness.csv`).

**One text source, no pooling.** StockTwits is the only text source, because the archive covers
the whole period and carries self-reported sentiment labels that X and Reddit posts do not have.
Historical X data now needs a paid API. News is left out:
- GDELT's DOC API returns headlines only and rate-limits heavily.
- The free historical news sets we checked (FNSPID, Kaggle "massive stock news") stop in
  mid-2020 or skip the biggest tickers.

News and investor discussion also capture different signals (Cookson et al., 2024, on platform
differences), so any news series would be analyzed separately rather than mixed with posts.

## Timing: windows, prediction target, after-hours posts

Timing rule (`src/sentlead/calendar.py`, unit-tested in `tests/test_calendar.py`):

- A post at time τ belongs to trading day *t* if `close[t-1] < τ ≤ close[t]`, using the NYSE
  calendar's close in UTC (16:00 ET, 13:00 on half days, daylight saving handled).
- So posts made after the close, overnight, on weekends or on holidays roll forward to the
  **next** trading day. A Friday 17:00 post and a Saturday post both count toward Monday.
- `r[t] = close[t] / close[t-1] - 1` covers the same interval, so text window *t* and return
  *t* are aligned.
- **Prediction:** at the close of day *t*, using only posts with `trading_day ≤ t`, predict
  the sign of `r[t+1]`, the next close-to-close return. The lead/lag tests shift the text window
  by k = -5..+5 trading days.
- Robustness check (`scripts/run_robustness.py`): moving the cutoff to 15:45 ET, which drops
  posts from the last 15 minutes of the session, leaves the results essentially unchanged.

## Chronological split

Set in `configs/default.yaml`, with no shuffling across time:

| split | dates |
|---|---|
| train | 2019-01-01 to 2020-12-31 |
| val (hyperparameter tuning only) | 2021-01-01 to 2021-12-31 |
| test (touched once) | 2022-01-01 to 2022-12-31 |

- The sentiment extractor is trained on 2018 posts, so it never sees a post from any
  evaluation day.
- Cashtags are masked (`$TICKER`) before scoring, so the extractor cannot learn per-ticker
  base rates.
- The test year (2022) is a bear market while 2019-2021 is mostly up. That is a real
  distribution shift.

## Earnings events

The event table (`data/events/earnings_events.csv`) holds about 330 quarterly earnings releases
(17 US-listed tickers, 2018 to Jan 2023) from SEC EDGAR 8-K item 2.02 filings.
- Each filing's `acceptanceDateTime` gives the release time to the second.
- Each event gets a reaction day: an after-close release moves the next session.
- Each event gets a good/bad label from the reaction-day return minus SPY (|AR| ≥ 3%).
- Post timestamps are to the second, so the text side is studied at hourly resolution around
  each release.

The price side is daily, because Yahoo only serves 30-min bars for the last 60 days. A free
1-minute bar mirror on the Hugging Face Hub (`ggaddam/OHLCV-1m`, sourced from Finnhub, no stated
license) covers 2019-2021 and could support an intraday price extension. We didn't use it
because of the license question.

## Relation to Renault (2017, 2020) and Tetlock (2007)

- **Method borrowed from Renault (2017):** use posters' own Bullish/Bearish tags as labels,
  average sentiment over fixed windows, and test whether sentiment comes before or after
  returns.
- **Differences:**
  - Renault used half-hour windows on SPY for 2012-2016. Half-hour price history for 2019-2022
    isn't freely available, so we work at **daily** frequency.
  - We use a **newer period**: 2019-2022, covering the COVID crash, the meme-stock episode and
    the 2022 bear market.
  - We use a **cross-section of 22 tickers** instead of one index.
- **Extension:** three sentiment measures are compared in the same lead/lag and prediction setup:
  1. users' self-labels (no NLP)
  2. a generic sentiment model (`cardiffnlp/twitter-roberta-base-sentiment-latest`, plus VADER)
  3. FinBERT fine-tuned on 2018 StockTwits self-labels

  We measure what each adds **over a price-only model**, which Renault's lexicon setup did not
  test.
- **Prior result to compare against:** Renault (2020, *Digital Finance*), on one million
  messages: "while investor sentiment and stock returns are highly correlated, we do not find
  that investor sentiment derived from messages sent on social media helps in predicting large
  capitalization stocks return at a daily frequency." Tetlock (2007) found that media pessimism
  predicts downward pressure followed by reversal; the 5-day lag window can show reversal
  patterns too.

## Model and data choices

1. **SemEval-2017 Task 5 microblog training data has no text.** The official files contain
   message IDs, cashtags and scores only, because Twitter/StockTwits terms forbid sharing the
   text, and rehydrating it needs API keys that are no longer issued.
   - FinBERT is therefore trained on 2018 StockTwits self-tags instead. About 1.7M tagged posts
     exist that year for large-cap tickers. After balancing and de-duplication there are 214,532
     training posts (Jan-Oct) and 37,128 dev posts (Nov-Dec 2018).
   - A 672-message copy of the SemEval test set that includes the text is used only as an
     **external evaluation** set, and is not redistributed.
2. **Starting checkpoint.** `ProsusAI/finbert` (Araci 2019) is FinBERT already fine-tuned on
   Financial PhraseBank, so we start from it. Because it was trained on PhraseBank, PhraseBank
   cannot be used to evaluate it (all agreement subsets overlap the training data).
3. **Generic baseline.** `distilbert-base-uncased-finetuned-sst-2-english` (movie reviews) labels
   almost every finance post negative and scores below the majority class. The generic baseline
   is therefore `cardiffnlp/twitter-roberta-base-sentiment-latest` (tweets, 2018-2021), with
   VADER as a lexicon floor.
4. **No-NLP baseline:** the daily share of self-tagged Bullish posts. The text models have to
   beat it to show that reading the text adds anything.
5. **Ticker data quirks.**
   - Yahoo has no data for `FB` or `SQ` (renamed), and `ROKU` now returns only a 2026 listing.
   - The archive retroactively maps `$FB` to `META`, so `META` is used on both sides and ROKU
     is dropped.
   - Prices are split- and dividend-adjusted (TSLA 5:1 and AAPL 4:1 on 2020-08-31, and others).
     Features use returns and log-volume changes, never raw levels.
6. **Compute.** Measured on an Apple M3 Pro, ProsusAI/finbert scores about 665 posts/s with
   MPS, fp16 and length-sorted batches.
   - That is about 1.5 h for the 3.55M sampled posts per model. CPU only is about 190 posts/s.
   - A Colab T4 should manage about 1,500-3,000 posts/s, roughly 20-40 min per model (an
     estimate, not measured).
   - Fine-tuning on 100k posts for 2 epochs (the default) is an estimated 10-15 min on a T4.
   - Every script writes its outputs to disk, so an interrupted run loses at most the current
     step.

## Bibliography

`docs/references.bib` has 34 entries, each checked against its DOI, ACL Anthology or arXiv record.
