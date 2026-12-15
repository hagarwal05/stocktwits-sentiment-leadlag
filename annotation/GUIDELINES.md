# Error annotation guidelines

The 200 posts in `results/error_sample_finbert_ft.csv` are confident errors of the fine-tuned
FinBERT on 2019-2022 self-tagged posts (100 tagged Bullish, 100 tagged Bearish). In each one,
the user tagged the post one way (`user_tag`) and the model predicted the other (`model_said`).
The annotation explains *why* they disagree. Each post gets three fields; the annotator reads
only the raw `body` and doesn't look up the stock.

## `category`: the main reason the model and the user's tag disagree

One per post, the most important reason, written exactly as below.

| category | use when | example |
|---|---|---|
| `label_noise` | The text clearly supports the model, not the user's tag. The user probably mis-tagged. | tagged Bearish: "most bullish I have been in years 🚀" |
| `sarcasm_irony` | The literal words say one thing and the intended meaning is the opposite. | tagged Bearish: "great job, another -10% day, love it" |
| `options_or_short_position` | The sentiment depends on a position (puts, calls, shorts, closing a position). | tagged Bullish: "will close my puts tomorrow" |
| `neutral_or_no_opinion` | The post has no clear direction (a question with no lean, a fact, a chat message). | "earnings after close today" |
| `needs_price_context` | Reading the direction needs the current price or chart. | "see you at 300" |
| `slang_or_emoji` | The direction is carried by slang or emoji the model probably misreads. | "🌈🐻 r fuk", "diamond hands" |
| `question` | The post is mainly a question, and the lean is only implied. | "anyone else loading up here?" |
| `multi_ticker_mixed` | The post is bullish on one ticker and bearish on another, and the tag is for the other one. | "selling $X to buy $Y" |
| `news_or_bot` | It's a headline, an advertisement, a chat-room promotion or an automated alert. | "Join our room, 80% win rate" |
| `other` | None of the above (explained in `notes`). | |

## `tag_matches_text`: does the text, on its own, support the user's tag?

`yes`, `no` or `unclear`. This separates "the model is wrong" from "the label is wrong". Every
`label_noise` post has `no` here.

## `notes`

Optional: a few words, especially for `other` or when two categories were close.

## Annotations in this folder

`batch_model.csv` is a complete pass over all 200 posts by an LLM annotator (Claude), produced
with these guidelines. It is a model annotation, not a human one. Use and describe it that way.

To add human annotations and measure agreement with the model pass and with each other:

1. `python scripts/make_annotation_batches.py --annotators A B` (initials) writes one
   `batch_<name>.csv` per annotator. The first 50 items are shared by everyone, and the rest are
   split between annotators. Model scores are hidden.
2. Annotate independently, without discussing shared items until everyone is done.
3. `python scripts/annotation_agreement.py` reports category counts and Cohen's kappa for every
   pair of annotators, including each human against the model pass, and lists disagreements.
