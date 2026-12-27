"""Technical indicators as pure DataFrame functions (no import side effects).

Formulas match the project's legacy scripts (process_all_stocks.py):
EMA 20/50, RSI-14 (Wilder-style EWM), MACD(12,26,9), ATR-14.
"""
from __future__ import annotations

import pandas as pd

REQUIRED_COLUMNS = ["Date", "Open", "High", "Low", "Close"]

def clean_stock_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and clean daily stock OHLCV data."""
    required = REQUIRED_COLUMNS + ["Volume"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing stock data columns: {missing}")

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce")

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=required)
    out = out.sort_values("Date").reset_index(drop=True)

    if out["Date"].duplicated().any():
        raise ValueError("Duplicate dates found in stock data")

    prices = out[["Open", "High", "Low", "Close"]]

    valid_ohlc = (
        (prices > 0).all(axis=1)
        & (out["High"] >= prices.max(axis=1))
        & (out["Low"] <= prices.min(axis=1))
        & (out["Volume"] > 0)
    )

    return out.loc[valid_ohlc].reset_index(drop=True)

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return a sorted copy of ``df`` with EMA/RSI/MACD/ATR columns added."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    for col in ["Open", "High", "Low", "Close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.dropna(subset=["Close"]).reset_index(drop=True)

    close = out["Close"]
    out["EMA_20"] = close.ewm(span=20, adjust=False).mean()
    out["EMA_50"] = close.ewm(span=50, adjust=False).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, pd.NA)
    rsi = 100 - (100 / (1 + rs))
    out["RSI_14"] = rsi.fillna(50.0).clip(0, 100)  # flat series -> neutral 50
    # Where avg_loss is genuinely 0 and price rose, RSI should be 100.
    out.loc[(avg_loss == 0) & (avg_gain > 0), "RSI_14"] = 100.0

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema_12 - ema_26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    return out
