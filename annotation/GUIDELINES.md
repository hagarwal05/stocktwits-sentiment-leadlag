# Error annotation guidelines

Each row is a StockTwits post where the user tagged the post one way (`user_tag`) and our
fine-tuned FinBERT predicted the other (`model_said`). For each post, fill in three columns.
Read the raw `body` and don't look up the stock.

## `category`: the main reason the model and the user's tag disagree

Pick **one**, the most important reason. Type the name exactly as written below.

| category | use when | example |
|---|---|---|
| `label_noise` | The text clearly supports the model, not the user's tag. The user probably mis-tagged. | tagged Bearish: "most bullish I have been in years 🚀" |
| `sarcasm_irony` | The literal words say one thing and the intended meaning is the opposite. | tagged Bearish: "great job, another -10% day, love it" |
| `options_or_short_position` | The sentiment depends on a position (puts, calls, shorts, closing a position). | tagged Bullish: "will close my puts tomorrow" |
| `neutral_or_no_opinion` | The post has no clear direction (a question with no lean, a fact, a chat message). | "earnings after close today" |
| `needs_price_context` | You'd need to know the current price or chart to read the direction. | "see you at 300" |
| `slang_or_emoji` | The direction is carried by slang or emoji the model probably misreads. | "🌈🐻 r fuk", "diamond hands" |
| `question` | The post is mainly a question, and the lean is only implied. | "anyone else loading up here?" |
| `multi_ticker_mixed` | The post is bullish on one ticker and bearish on another, and the tag is for the other one. | "selling $X to buy $Y" |
| `news_or_bot` | It's a headline, an advertisement, a chat-room promotion or an automated alert. | "Join our room, 80% win rate" |
| `other` | None of the above. Explain in `notes`. | |

## `tag_matches_text`: does the text, on its own, support the user's tag?

`yes`, `no` or `unclear`. This separates "the model is wrong" from "the label is wrong".

## `notes`

Optional, a few words, especially for `other` or when you hesitated between two categories.

## Process

1. `python scripts/make_annotation_batches.py --annotators A B` (use your initials) writes
   one `annotation/batch_<name>.csv` per annotator. The first 50 items (by `item_id`) are shared
   by everyone, and the rest are split between annotators.
2. Annotate your own file independently. Don't discuss the shared items until both of you are done.
3. `python scripts/annotation_agreement.py` reports Cohen's kappa on the shared items, the
   category counts, and a list of disagreements to resolve together.
4. Commit the filled-in batch files and the three `results/annotation_*.csv` outputs.

Post text is user-generated. Quote it in the report only inside a figure, not in running text
or tables (the course's AI-text detector can't tell user posts from model output).
