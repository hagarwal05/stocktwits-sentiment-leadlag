from sentlead.text import clean_post, is_informative


def test_clean_post_masks_tickers_urls_mentions():
    out = clean_post("$AAPL to the moon 🚀 @bob see https://stks.co/abc &amp; $BRK.B")
    assert out == "$TICKER to the moon 🚀 @USER see [URL] & $TICKER"


def test_dollar_amounts_are_not_cashtags():
    assert clean_post("sold at $150 for $TSLA") == "sold at $150 for $TICKER"


def test_is_informative():
    assert not is_informative(clean_post("$SPY $QQQ https://x.co/1"))
    assert is_informative(clean_post("$NVDA bought the dip"))
