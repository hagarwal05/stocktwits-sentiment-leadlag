"""Fine-tune FinBERT as a binary Bullish/Bearish extractor on StockTwits self-tags.

Training data comes from a period strictly BEFORE the lead/lag window (configs/default.yaml:
extractor.train_start..train_end), so the extractor never sees posts from evaluation days.
Labels are the users' own tags (Bullish=1, Bearish=0); classes are balanced by downsampling.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from sentlead.sentiment import pick_device

ID2LABEL = {0: "bearish", 1: "bullish"}


def balanced_sample(df: pd.DataFrame, n_per_class: int, seed: int = 0) -> pd.DataFrame:
    parts = [g.sample(min(len(g), n_per_class), random_state=seed) for _, g in df.groupby("label")]
    return pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)


def _batches(texts, labels, tok, batch_size, max_length, shuffle, rng):
    idx = rng.permutation(len(texts)) if shuffle else np.arange(len(texts))
    for start in range(0, len(idx), batch_size):
        b = idx[start:start + batch_size]
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_length,
                  padding="longest", return_tensors="pt")
        enc["labels"] = torch.tensor(labels[b])
        yield enc


@torch.no_grad()
def evaluate(model, tok, texts, labels, batch_size=256, max_length=64) -> dict:
    model.eval()
    device = next(model.parameters()).device
    preds = []
    for enc in _batches(texts, labels, tok, batch_size, max_length, False, None):
        enc = {k: v.to(device) for k, v in enc.items() if k != "labels"}
        preds.append(model(**enc).logits.argmax(-1).cpu().numpy())
    preds = np.concatenate(preds)
    return {"n": len(labels), "accuracy": accuracy_score(labels, preds),
            "macro_f1": f1_score(labels, preds, average="macro")}


def finetune(train: pd.DataFrame, dev: pd.DataFrame, base_model: str, out_dir: str,
             epochs: int = 2, lr: float = 2e-5, batch_size: int = 32, max_length: int = 64,
             warmup: float = 0.1, weight_decay: float = 0.01, seed: int = 0) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(base_model)
    # ignore_mismatched_sizes: ProsusAI/finbert ships a 3-class head; we replace it with 2 classes.
    model = AutoModelForSequenceClassification.from_pretrained(
        base_model, num_labels=2, id2label=ID2LABEL, label2id={v: k for k, v in ID2LABEL.items()},
        ignore_mismatched_sizes=True,
    ).to(device)

    X, y = train["text"].tolist(), train["label"].to_numpy()
    steps = epochs * int(np.ceil(len(X) / batch_size))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = get_linear_schedule_with_warmup(opt, int(warmup * steps), steps)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history = []
    for ep in range(epochs):
        model.train()
        for enc in tqdm(_batches(X, y, tok, batch_size, max_length, True, rng),
                        total=int(np.ceil(len(X) / batch_size)), desc=f"epoch {ep + 1}"):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
                loss = model(**enc).loss
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad()
        dev_metrics = evaluate(model, tok, dev["text"].tolist(), dev["label"].to_numpy(), max_length=max_length)
        history.append({"epoch": ep + 1, **dev_metrics})
        print(f"epoch {ep + 1}: dev acc={dev_metrics['accuracy']:.3f} macro-F1={dev_metrics['macro_f1']:.3f}")

    model.save_pretrained(out_dir)
    tok.save_pretrained(out_dir)
    return {"base_model": base_model, "n_train": len(X), "history": history}
