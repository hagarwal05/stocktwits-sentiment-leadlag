"""Score posts with a Hugging Face classifier or VADER, returning a value in [-1, 1].

For classifiers the score is P(positive) - P(negative), where positive/negative classes are
found by name in model.config.id2label (label order differs across checkpoints, e.g.
ProsusAI/finbert is 0=positive, 1=negative, 2=neutral), so never index labels by position.
"""
from __future__ import annotations

import numpy as np
import torch
from tqdm.auto import tqdm

POSITIVE = {"positive", "bullish"}
NEGATIVE = {"negative", "bearish"}


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _polarity_indices(id2label: dict) -> tuple[list[int], list[int]]:
    labels = {int(i): str(l).lower() for i, l in id2label.items()}
    pos = [i for i, l in labels.items() if l in POSITIVE]
    neg = [i for i, l in labels.items() if l in NEGATIVE]
    if not pos or not neg:
        raise ValueError(f"Cannot find positive/negative classes in id2label={id2label}")
    return pos, neg


class HFScorer:
    def __init__(self, model_id: str, max_length: int = 64, batch_size: int = 128, device: str | None = None):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device or pick_device()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        if self.device != "cpu":
            self.model.half()
        self.pos, self.neg = _polarity_indices(self.model.config.id2label)
        self.max_length, self.batch_size = max_length, batch_size

    @torch.no_grad()
    def score(self, texts: list[str], progress: bool = True) -> np.ndarray:
        # Sort by length so each batch pads to its own longest post (~2x faster).
        order = np.argsort([len(t) for t in texts])
        out = np.empty(len(texts), dtype=np.float32)
        for start in tqdm(range(0, len(texts), self.batch_size), disable=not progress):
            idx = order[start:start + self.batch_size]
            enc = self.tok([texts[i] for i in idx], truncation=True, max_length=self.max_length,
                           padding="longest", return_tensors="pt").to(self.device)
            probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu().numpy()
            out[idx] = probs[:, self.pos].sum(1) - probs[:, self.neg].sum(1)
        return out


class VaderScorer:
    def __init__(self, **_):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self.sia = SentimentIntensityAnalyzer()

    def score(self, texts: list[str], progress: bool = True) -> np.ndarray:
        return np.array([self.sia.polarity_scores(t)["compound"] for t in tqdm(texts, disable=not progress)],
                        dtype=np.float32)


def get_scorer(model_id: str, **kw):
    return VaderScorer() if model_id == "vader" else HFScorer(model_id, **kw)
