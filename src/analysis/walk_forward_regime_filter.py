from pathlib import Path
import sys
import pandas as pd

# Import existing Strategy B
BASE_DIR = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(ANALYSIS_DIR))

import walk_forward_strategy_b as strategy

# =====================================
# 1. EXPERIMENT SETTINGS
# =====================================

strategy.RESULT_DIR = (
    BASE_DIR
    / "backtest_results"
    / "strategy_b_bullish_regime_filter"
)


# =====================================
# 2. USE THREE-STATE MARKET REGIME
# =====================================


def get_market_regime(index_df, date):

    previous_data = index_df[index_df.index < date]

    if previous_data.empty:
        return "UNKNOWN"

    latest = previous_data.iloc[-1]

    slope = latest["EMA_50_Slope"]
    close = latest["Close"]
    ema = latest["EMA_50"]

    if pd.isna(slope):
        return "UNKNOWN"

    if close > ema and slope > 0.20:
        return "BULLISH"

    elif close < ema and slope < -0.20:
        return "BEARISH"

    else:
        return "SIDEWAYS"

# =====================================
# 3. ALLOW ENTRIES ONLY IN BULLISH
# =====================================

original_get_ranked_candidates = (
    strategy.get_ranked_candidates
)


def get_bullish_candidates(
    portfolio,
    market_data,
    index_df,
    date,
    market_trend,
    market_dates
):

    if market_trend != "BULLISH":
        return pd.DataFrame()

    return original_get_ranked_candidates(
        portfolio,
        market_data,
        index_df,
        date,
        "BULLISH",
        market_dates
    )


# Replace functions only inside this experiment
strategy.get_market_trend = get_market_regime
strategy.get_ranked_candidates = get_bullish_candidates


# =====================================
# 4. RUN EXPERIMENT
# =====================================

if __name__ == "__main__":

    print("BULLISH REGIME FILTER EXPERIMENT")
    print("================================")

    market_data = strategy.load_stock_data()

    print("Stocks loaded:", len(market_data))

    index_df = strategy.load_index_data()

    print("Index data loaded:", len(index_df))

    if "Market_Regime" not in index_df.columns:
        raise ValueError(
            "Market_Regime column missing from index indicators CSV"
        )

    all_test_dates = sorted(set(
        date
        for periods in market_data.values()
        for date in periods["test"].index
    ))

    print("First test date:", all_test_dates[0].date())
    print("Last test date:", all_test_dates[-1].date())
    print("Trading days:", len(all_test_dates))

    print(
        "First day regime:",
        get_market_regime(index_df, all_test_dates[0])
    )

    print(
        "Last day regime:",
        get_market_regime(index_df, all_test_dates[-1])
    )

    print("\nRunning bullish-only backtest...")

    portfolio = strategy.run_backtest(
        market_data,
        index_df
    )

    results = strategy.evaluate_performance(portfolio)

    if results is not None:

        equity_df, trades_df = results

        strategy.save_results(
            equity_df,
            trades_df
        )

    print("\nBullish regime experiment completed.")
