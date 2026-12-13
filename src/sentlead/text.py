"""Light normalization of StockTwits posts before they reach a sentiment model.

Cashtags are replaced by one generic token so the fine-tuned extractor cannot memorize
per-ticker bullish/bearish base rates (that would smuggle ticker identity, and therefore
price history, into the "text" signal). URLs and @mentions are masked the same way.
Emoji are kept because they carry sentiment on StockTwits ("🚀", "🐻").
"""
from __future__ import annotations

import html
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_CASHTAG = re.compile(r"\$[A-Za-z][A-Za-z0-9.\-]{0,9}\b")
_MENTION = re.compile(r"@\w+")
_SPACE = re.compile(r"\s+")


def clean_post(text: str) -> str:
    text = html.unescape(str(text))
    text = _URL.sub(" [URL] ", text)
    text = _CASHTAG.sub(" $TICKER ", text)
    text = _MENTION.sub(" @USER ", text)
    return _SPACE.sub(" ", text).strip()


def is_informative(clean: str, min_words: int = 3) -> bool:
    """Drop posts that are only placeholders (e.g. "$TICKER $TICKER [URL]")."""
    words = [w for w in clean.split() if w not in {"$TICKER", "[URL]", "@USER"}]
    return len(words) >= min_words
