import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from trading_agent.indicators import add_indicators
from trading_agent.regime import add_market_regime, classify_regime
from trading_agent.strategy import generate_signal, rank_candidates


def synthetic_ohlc(n=150, seed=1, trend=0.001, start=100.0):
    rng = np.random.default_rng(seed)
    closes = start * np.exp(np.cumsum(trend + rng.normal(0, 0.01, n)))
    dates = pd.bdate_range("2025-01-01", periods=n)
    return pd.DataFrame({
        "Date": dates,
        "Open": closes * 0.999, "High": closes * 1.01,
        "Low": closes * 0.99, "Close": closes,
        "Volume": rng.integers(1_000_000, 5_000_000, n),
    })


class TestIndicators(unittest.TestCase):
    def test_columns_and_rsi_bounds(self):
        df = add_indicators(synthetic_ohlc())
        for col in ["EMA_20", "EMA_50", "RSI_14", "MACD", "MACD_Signal", "ATR_14"]:
            self.assertIn(col, df.columns)
        self.assertTrue(df["RSI_14"].between(0, 100).all())
        self.assertFalse(df["EMA_50"].isna().any())

    def test_flat_series_no_nan_rsi(self):
        df = synthetic_ohlc(n=60)
        for c in ["Open", "High", "Low", "Close"]:
            df[c] = 100.0
        out = add_indicators(df)
        self.assertTrue(out["RSI_14"].notna().all())


class TestRegime(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(classify_regime(110, 100, 0.5), "BULLISH")
        self.assertEqual(classify_regime(90, 100, -0.5), "BEARISH")
        self.assertEqual(classify_regime(101, 100, 0.01), "SIDEWAYS")
        self.assertEqual(classify_regime(110, 100, float("nan")), "UNKNOWN")

    def test_add_market_regime(self):
        df = add_market_regime(synthetic_ohlc(n=120))
        self.assertTrue(set(df["Market_Regime"]) <= {"BULLISH", "BEARISH", "SIDEWAYS", "UNKNOWN"})
        self.assertTrue(set(df["Market_Trend"]) <= {"BULLISH", "BEARISH"})


class TestSignalAndRanking(unittest.TestCase):
    def test_buy_signal(self):
        row = pd.Series({"EMA_20": 110, "EMA_50": 100, "RSI_14": 60,
                         "MACD": 2.0, "MACD_Signal": 1.0, "Close": 115})
        self.assertEqual(generate_signal(row), "BUY")

    def test_sell_signal(self):
        row = pd.Series({"EMA_20": 90, "EMA_50": 100, "RSI_14": 40,
                         "MACD": 0.5, "MACD_Signal": 1.0, "Close": 85})
        self.assertEqual(generate_signal(row), "SELL")

    def test_ranking_orders_by_score(self):
        ranked = rank_candidates([
            {"Ticker": "AAA", "EMA_Spread": 1.0, "RSI_Strength": 55, "MACD_Spread": 0.1, "Relative_Strength": None},
            {"Ticker": "BBB", "EMA_Spread": 5.0, "RSI_Strength": 65, "MACD_Spread": 0.9, "Relative_Strength": None},
        ])
        self.assertEqual(ranked.iloc[0]["Ticker"], "BBB")
        self.assertGreater(ranked.iloc[0]["Score"], ranked.iloc[1]["Score"])


if __name__ == "__main__":
    unittest.main()
