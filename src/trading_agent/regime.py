"""NIFTY 100 market regime classification (3-state).

Refactored from src/analysis/index_indicators.py:
  BULLISH  : Close > EMA50 and EMA50 slope (5 sessions) > +threshold
  BEARISH  : Close < EMA50 and EMA50 slope < -threshold
  SIDEWAYS : otherwise
Plus the legacy 2-state Market_Trend (Close vs EMA50) used by Strategy A/B.
"""
from __future__ import annotations

import pandas as pd

REGIMES = ("BULLISH", "BEARISH", "SIDEWAYS", "UNKNOWN")


def classify_regime(close: float, ema50: float, slope_pct: float,
                    threshold: float = 0.10) -> str:
    if pd.isna(slope_pct) or pd.isna(close) or pd.isna(ema50):
        return "UNKNOWN"
    if close > ema50 and slope_pct > threshold:
        return "BULLISH"
    if close < ema50 and slope_pct < -threshold:
        return "BEARISH"
    return "SIDEWAYS"


def add_market_regime(df: pd.DataFrame, threshold: float = 0.10) -> pd.DataFrame:
    """Add EMA_50, EMA_50_Slope, ATR_14, Market_Regime, Market_Trend."""
    out = df.copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out = out.sort_values("Date").reset_index(drop=True)
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA_50_Slope"] = ((out["EMA_50"] / out["EMA_50"].shift(5)) - 1) * 100

    prev_close = out["Close"].shift(1)
    tr = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - prev_close).abs(),
            (out["Low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()

    out["Market_Regime"] = [
        classify_regime(c, e, s, threshold)
        for c, e, s in zip(out["Close"], out["EMA_50"], out["EMA_50_Slope"])
    ]
    out["Market_Trend"] = [
        "BULLISH" if c > e else "BEARISH"
        for c, e in zip(out["Close"], out["EMA_50"])
    ]
    return out


def trend_before(index_df: pd.DataFrame, date) -> str:
    """Market_Trend as of the last session strictly before ``date`` (no lookahead)."""
    prev = index_df[index_df.index < pd.Timestamp(date)]
    if prev.empty:
        return "UNKNOWN"
    return str(prev.iloc[-1]["Market_Trend"])


def regime_before(index_df: pd.DataFrame, date) -> str:
    """Market_Regime as of the last session strictly before ``date`` (no lookahead)."""
    prev = index_df[index_df.index < pd.Timestamp(date)]
    if prev.empty:
        return "UNKNOWN"
    if "Market_Regime" not in prev.columns:
        return trend_before(index_df, date)
    return str(prev.iloc[-1]["Market_Regime"])
