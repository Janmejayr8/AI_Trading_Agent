"""Signal generation and candidate ranking.

Signal rules are identical to the legacy research scripts:
  BUY  : EMA20 > EMA50, 50 < RSI < 70, MACD > MACD_Signal, Close > EMA20
  SELL : EMA20 < EMA50, RSI < 50, MACD < MACD_Signal, Close < EMA20
Strategy B bearish entries use a stricter RSI band (55-70) plus positive
20-day relative strength vs the index.

Three entry modes:
  ranked      Strategy A: BUY entries only in a BULLISH market trend.
  strategy_b  Bullish trend -> normal signal/risk; bearish trend -> strict
              signal + relative strength, half risk.
  regime      3-state regime: BULLISH -> normal entries, SIDEWAYS -> strict
              entries at half risk, BEARISH -> no entries.
"""
from __future__ import annotations

import pandas as pd


def generate_signal(row) -> str:
    buy = (
        row["EMA_20"] > row["EMA_50"]
        and 50 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    )
    sell = (
        row["EMA_20"] < row["EMA_50"]
        and row["RSI_14"] < 50
        and row["MACD"] < row["MACD_Signal"]
        and row["Close"] < row["EMA_20"]
    )
    if buy:
        return "BUY"
    if sell:
        return "SELL"
    return "HOLD"


def generate_strict_signal(row) -> str:
    """Strategy B bearish-mode entry signal (RSI 55-70)."""
    if (
        row["EMA_20"] > row["EMA_50"]
        and 55 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    ):
        return "BUY"
    return "HOLD"


def _return_pct(df: pd.DataFrame, sessions: int = 20) -> float | None:
    """Close-to-close return (%) over the last ``sessions`` rows of df."""
    if len(df) < sessions + 1:
        return None
    old = float(df["Close"].iloc[-sessions - 1])
    new = float(df["Close"].iloc[-1])
    if old <= 0:
        return None
    return (new / old - 1) * 100


def relative_strength(stock_df: pd.DataFrame, index_df: pd.DataFrame,
                      before_date=None) -> float | None:
    """20-session stock return minus index return (%), using rows < before_date."""
    if before_date is not None:
        stock_df = stock_df[stock_df.index < pd.Timestamp(before_date)]
        index_df = index_df[index_df.index < pd.Timestamp(before_date)]
    stock_ret = _return_pct(stock_df)
    index_ret = _return_pct(index_df)
    if stock_ret is None or index_ret is None:
        return None
    return stock_ret - index_ret


def is_bearish_candidate(stock_df: pd.DataFrame, index_df: pd.DataFrame,
                         before_date=None) -> tuple[bool, float | None]:
    """True if the stock rose over 20 sessions and beat the index."""
    if before_date is not None:
        stock_df = stock_df[stock_df.index < pd.Timestamp(before_date)]
        index_df = index_df[index_df.index < pd.Timestamp(before_date)]
    stock_ret = _return_pct(stock_df)
    index_ret = _return_pct(index_df)
    if stock_ret is None or index_ret is None:
        return False, None
    if stock_ret > 0 and stock_ret > index_ret:
        return True, stock_ret - index_ret
    return False, None


def rank_candidates(candidates: list[dict]) -> pd.DataFrame:
    """Percentile-rank candidates by EMA spread / RSI / MACD spread
    (plus relative strength when present). Highest score first."""
    if not candidates:
        return pd.DataFrame(
            columns=["Ticker", "EMA_Spread", "RSI_Strength", "MACD_Spread",
                     "Relative_Strength", "Score"]
        )
    df = pd.DataFrame(candidates)
    df["EMA_Rank"] = df["EMA_Spread"].rank(pct=True)
    df["RSI_Rank"] = df["RSI_Strength"].rank(pct=True)
    df["MACD_Rank"] = df["MACD_Spread"].rank(pct=True)
    cols = ["EMA_Rank", "RSI_Rank", "MACD_Rank"]
    if "Relative_Strength" in df and df["Relative_Strength"].notna().any():
        df["RS_Rank"] = df["Relative_Strength"].rank(pct=True)
        cols.append("RS_Rank")
    df["Score"] = df[cols].mean(axis=1)
    return df.sort_values(["Score", "Ticker"], ascending=[False, True]).reset_index(drop=True)


def candidate_features(row) -> dict:
    """Ranking inputs from one indicator row."""
    return {
        "EMA_Spread": (float(row["EMA_20"]) / float(row["EMA_50"]) - 1) * 100,
        "RSI_Strength": float(row["RSI_14"]),
        "MACD_Spread": (float(row["MACD"]) - float(row["MACD_Signal"]))
                       / float(row["Close"]) * 100,
    }
