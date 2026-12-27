"""Optional ML candidate ranker (numpy logistic regression, no sklearn dep).

Target: whether a BUY-signal day is followed by a positive close-to-close
return over the next 5 sessions (net of roughly 2x transaction cost).
Features per stock-day use only information available at that day's close.

The model is trained walk-forward style (train before the test window) via
``build_training_set`` + ``train_logistic`` and is only ever used as a
*blended ranking score* alongside the rule-based rank -- never as a sole
buy signal. If training data is insufficient it reports that honestly and
the agent falls back to rule ranking.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

FEATURES = [
    "ema_spread_pct", "rsi", "macd_spread_pct", "atr_pct",
    "ret_5_pct", "ret_20_pct", "close_vs_ema20_pct", "bullish_market",
]


def row_features(df: pd.DataFrame, idx: int, bullish_market: float = 0.0) -> dict | None:
    """Features from indicator row ``idx`` of ``df`` (needs 21 rows of history)."""
    if idx < 21 or idx >= len(df):
        return None
    row = df.iloc[idx]
    close = float(row["Close"])
    if close <= 0 or pd.isna(row["EMA_50"]) or float(row["EMA_50"]) <= 0:
        return None
    def ret(n: int) -> float:
        old = float(df["Close"].iloc[idx - n])
        return (close / old - 1) * 100 if old > 0 else 0.0
    atr = float(row.get("ATR_14", np.nan))
    return {
        "ema_spread_pct": (float(row["EMA_20"]) / float(row["EMA_50"]) - 1) * 100,
        "rsi": float(row["RSI_14"]),
        "macd_spread_pct": (float(row["MACD"]) - float(row["MACD_Signal"])) / close * 100,
        "atr_pct": (atr / close * 100) if not np.isnan(atr) else 0.0,
        "ret_5_pct": ret(5),
        "ret_20_pct": ret(20),
        "close_vs_ema20_pct": (close / float(row["EMA_20"]) - 1) * 100
            if float(row["EMA_20"]) > 0 else 0.0,
        "bullish_market": bullish_market,
    }


def build_training_set(market_data: dict[str, pd.DataFrame], index_df: pd.DataFrame,
                       horizon: int = 5, min_gain_pct: float = 0.2,
                       end_date=None) -> pd.DataFrame:
    """One row per stock-day with a BUY-like setup (EMA20>EMA50, MACD>signal).

    Label = 1 if close ``horizon`` sessions later is at least ``min_gain_pct``%.
    """
    rows = []
    bullish = {}
    if "Market_Trend" in index_df.columns:
        bullish = {d: 1.0 if t == "BULLISH" else 0.0
                   for d, t in zip(index_df.index, index_df["Market_Trend"])}
    for ticker, df in market_data.items():
        df = df.sort_index()
        closes = df["Close"].to_numpy(dtype=float)
        for i in range(21, len(df) - horizon):
            date = df.index[i]
            if end_date is not None and date >= pd.Timestamp(end_date):
                continue
            row = df.iloc[i]
            if not (row["EMA_20"] > row["EMA_50"] and row["MACD"] > row["MACD_Signal"]):
                continue
            feats = row_features(df, i, bullish.get(date, 0.0))
            if feats is None:
                continue
            fwd = (closes[i + horizon] / closes[i] - 1) * 100 if closes[i] > 0 else 0.0
            feats.update({"Ticker": ticker, "Date": date, "Label": int(fwd > min_gain_pct)})
            rows.append(feats)
    return pd.DataFrame(rows)


class LogisticModel:
    def __init__(self, weights: np.ndarray, bias: float,
                 mean: np.ndarray, std: np.ndarray, features: list[str]):
        self.weights, self.bias = weights, float(bias)
        self.mean, self.std, self.features = mean, std, list(features)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = (X - self.mean) / self.std
        z = Xs @ self.weights + self.bias
        return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, weights=self.weights, bias=np.array([self.bias]),
                 mean=self.mean, std=self.std, features=np.array(self.features))

    @classmethod
    def load(cls, path: Path) -> "LogisticModel":
        data = np.load(path, allow_pickle=False)
        return cls(data["weights"], float(data["bias"][0]), data["mean"],
                   data["std"], [str(f) for f in data["features"]])


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=float)
    ranks[order] = np.arange(1, len(p) + 1)
    pos, neg = y == 1, y == 0
    return float((ranks[pos].sum() - pos.sum() * (pos.sum() + 1) / 2)
                 / (pos.sum() * neg.sum()))


def train_logistic(X: np.ndarray, y: np.ndarray, epochs: int = 300,
                   lr: float = 0.05, l2: float = 1e-3) -> LogisticModel:
    """Full-batch gradient-descent logistic regression on standardized inputs."""
    mean, std = X.mean(axis=0), X.std(axis=0)
    std[std == 0] = 1.0
    Xs = (X - mean) / std
    rng = np.random.default_rng(42)
    w = rng.normal(0, 0.01, size=X.shape[1])
    b = 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-np.clip(Xs @ w + b, -30, 30)))
        grad_w = Xs.T @ (p - y) / len(y) + l2 * w
        grad_b = float(np.mean(p - y))
        w -= lr * grad_w
        b -= lr * grad_b
    return LogisticModel(w, b, mean, std, FEATURES[: X.shape[1]])


def train_and_evaluate(dataset: pd.DataFrame, test_frac: float = 0.3) -> dict:
    """Chronological split (no shuffling): train on the earlier part only."""
    if len(dataset) < 200 or dataset["Label"].nunique() < 2:
        return {"ok": False, "reason": "insufficient data or single class",
                "samples": int(len(dataset))}
    ds = dataset.sort_values("Date").reset_index(drop=True)
    split = int(len(ds) * (1 - test_frac))
    train, test = ds.iloc[:split], ds.iloc[split:]
    Xtr = train[FEATURES].to_numpy(dtype=float)
    ytr = train["Label"].to_numpy(dtype=float)
    Xte = test[FEATURES].to_numpy(dtype=float)
    yte = test["Label"].to_numpy(dtype=float)
    model = train_logistic(Xtr, ytr)
    proba = model.predict_proba(Xte)
    acc = float(np.mean((proba >= 0.5).astype(float) == yte))
    base_rate = float(yte.mean())
    return {
        "ok": True, "model": model, "samples": int(len(ds)),
        "train_samples": int(len(train)), "test_samples": int(len(test)),
        "test_accuracy": acc, "test_auc": _auc(yte, proba),
        "test_base_rate": base_rate,
        "note": "accuracy is only meaningful vs the base rate above",
    }
