"""Direction classifiers: majority class, logistic regression, and a small PyTorch MLP.

All models share fit(X, y) / predict_proba(X) -> P(up), so experiments can swap them.
Hyperparameters are chosen on the validation split only (see experiments.py).
"""
from __future__ import annotations

import numpy as np
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class MajorityClass:
    """Baseline 1: always predict the most frequent training direction."""

    def fit(self, X, y):
        self.p_up = float(np.mean(y))
        return self

    def predict_proba(self, X):
        return np.full(len(X), 1.0 if self.p_up >= 0.5 else 0.0)


class Logistic:
    """Baseline 2 (price-only features) and the sentiment-augmented logistic model."""

    def __init__(self, C: float = 1.0):
        self.C = C

    def fit(self, X, y):
        # scikit-learn >= 1.10 renames C to alpha = 1/C; support both.
        reg = {"alpha": 1 / self.C} if "alpha" in LogisticRegression().get_params() else {"C": self.C}
        self.pipe = make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(max_iter=2000, **reg),
        )
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.pipe.predict_proba(X)[:, 1]


class MLP:
    """Joint model: 2-layer MLP over price + sentiment features (PyTorch)."""

    def __init__(self, hidden: int = 32, dropout: float = 0.2, lr: float = 1e-3,
                 weight_decay: float = 1e-3, epochs: int = 50, seed: int = 0):
        self.hidden, self.dropout, self.lr = hidden, dropout, lr
        self.weight_decay, self.epochs, self.seed = weight_decay, epochs, seed

    def fit(self, X, y):
        torch.manual_seed(self.seed)
        self.prep = make_pipeline(SimpleImputer(strategy="median"), StandardScaler()).fit(X)
        Xt = torch.tensor(self.prep.transform(X), dtype=torch.float32)
        yt = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.net = torch.nn.Sequential(
            torch.nn.Linear(Xt.shape[1], self.hidden), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden, self.hidden), torch.nn.ReLU(), torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden, 1),
        )
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(Xt, yt), batch_size=256, shuffle=True,
            generator=torch.Generator().manual_seed(self.seed),
        )
        self.net.train()
        for _ in range(self.epochs):
            for xb, yb in loader:
                opt.zero_grad()
                loss_fn(self.net(xb).squeeze(-1), yb).backward()
                opt.step()
        return self

    def predict_proba(self, X):
        self.net.eval()
        with torch.no_grad():
            Xt = torch.tensor(self.prep.transform(X), dtype=torch.float32)
            return torch.sigmoid(self.net(Xt).squeeze(-1)).numpy()


MODELS = {"majority": MajorityClass, "logistic": Logistic, "mlp": MLP}
