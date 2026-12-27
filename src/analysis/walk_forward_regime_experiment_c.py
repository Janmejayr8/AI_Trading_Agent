
from datetime import date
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

BULLISH_RISK = 0.005
SIDEWAYS_RISK = 0.0025

strategy.RESULT_DIR = (
    BASE_DIR
    / "backtest_results"
    / "strategy_b_bullish_sideways"
)


# =====================================
# 2. THREE-STATE MARKET REGIME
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

    return "SIDEWAYS"


# =====================================
# 3. ENTRY CANDIDATE SELECTION
# =====================================

original_get_ranked_candidates = (
    strategy.get_ranked_candidates
)


def get_regime_candidates(
    portfolio,
    market_data,
    index_df,
    date,
    market_trend,
    market_dates
):

    if market_trend == "BEARISH":
        return pd.DataFrame()

    # Use normal bullish entry signals in both
    # bullish and sideways regimes.
    return original_get_ranked_candidates(
        portfolio,
        market_data,
        index_df,
        date,
        "BULLISH",
        market_dates
    )


# =====================================
# 4. CUSTOM BACKTEST LOOP
# =====================================

def run_experiment(market_data, index_df):

    portfolio = strategy.initialize_portfolio()

    all_test_dates = sorted(set(
        date
        for periods in market_data.values()
        for date in periods["test"].index
    ))

    market_dates = sorted(index_df.index)

    for date in all_test_dates:

        # 1. Monitor existing positions
        strategy.monitor_positions(
            portfolio,
            market_data,
            date
        )

        strategy.monitor_sell_signals(
            portfolio,
            market_data,
            date
        )

        # 2. Determine previous session's regime
        regime = get_market_regime(index_df, date)

        # 3. Select candidates
        candidates = get_regime_candidates(
            portfolio,
            market_data,
            index_df,
            date,
            regime,
            market_dates
        )

        # 4. Determine risk
        if regime == "BULLISH":
            risk_per_trade = BULLISH_RISK

        elif regime == "SIDEWAYS":
            risk_per_trade = SIDEWAYS_RISK

        else:
            risk_per_trade = 0

        # 5. Execute entries
        if not candidates.empty:

            for _, candidate in candidates.iterrows():

                ticker = candidate["Ticker"]

                if len(portfolio["positions"]) >= strategy.MAX_POSITIONS:
                    break

                if ticker in portfolio["positions"]:
                    continue

                if any(
                    trade["Ticker"] == ticker
                    and trade["Action"] == "SELL"
                    and pd.Timestamp(trade["Date"]) == pd.Timestamp(date)
                    for trade in portfolio["trades"]
                ):
                    continue

                if strategy.is_in_cooldown(
                    portfolio,
                    ticker,
                    date,
                    market_dates
                ):
                    continue

                stock_df = market_data[ticker]["test"]

                if date not in stock_df.index:
                    continue

                entry_price = stock_df.loc[date]["Open"]

                # Capture indicators from the exact previous session
                full_df = pd.concat([
                    market_data[ticker]["train"],
                    market_data[ticker]["test"]
                ]).sort_index()

                previous_data = full_df[full_df.index < date]

                if previous_data.empty:
                    continue

                signal_row = previous_data.iloc[-1]

                entry_indicators = {
                    "Entry_RSI": signal_row["RSI_14"],
                    "Entry_EMA_20": signal_row["EMA_20"],
                    "Entry_EMA_50": signal_row["EMA_50"],
                    "Entry_EMA_Spread": (
                        (signal_row["EMA_20"] / signal_row["EMA_50"]) - 1
                    ) * 100,
                    "Entry_MACD_Spread": (
                        (signal_row["MACD"] - signal_row["MACD_Signal"])
                            / signal_row["Close"]
                    ) * 100
                }


                quantity = strategy.calculate_quantity(
                    portfolio["cash"],
                    entry_price,
                    risk_per_trade
                )

                if quantity <= 0:
                    continue

                strategy.execute_buy(
                    portfolio,
                    ticker,
                    entry_price,
                    date,
                    risk_per_trade,
                    regime,
                    entry_indicators
                )

                # Check same-day stop-loss / target
                strategy.monitor_positions(
                    portfolio,
                    market_data,
                    date
                )

        # 6. Calculate daily portfolio value
        stock_value = 0

        for ticker, position in portfolio["positions"].items():

            stock_df = market_data[ticker]["test"]

            available_data = stock_df.loc[:date]

            if available_data.empty:
                continue

            closing_price = available_data.iloc[-1]["Close"]

            stock_value += (
                closing_price * position["quantity"]
            )

        total_equity = portfolio["cash"] + stock_value

        portfolio["equity_history"].append({
            "Date": date,
            "Cash": portfolio["cash"],
            "Stock_Value": stock_value,
            "Total_Equity": total_equity
        })

    return portfolio


# =====================================
# 5. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("BULLISH + SIDEWAYS EXPERIMENT")
    print("=============================")

    market_data = strategy.load_stock_data()
    index_df = strategy.load_index_data()

    print("Stocks loaded:", len(market_data))
    print("Index data loaded:", len(index_df))

    all_test_dates = sorted(set(
        date
        for periods in market_data.values()
        for date in periods["test"].index
    ))

    print("Trading days:", len(all_test_dates))

    regimes = [
        get_market_regime(index_df, date)
        for date in all_test_dates
    ]

    print("\nRegime distribution:")
    print(pd.Series(regimes).value_counts())

    print("\nRunning Experiment C...")

    portfolio = run_experiment(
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


    # Export currently open positions
    open_positions = []

    last_date = portfolio["equity_history"][-1]["Date"]

    for ticker, position in portfolio["positions"].items():

        stock_df = market_data[ticker]["test"]
        available_data = stock_df.loc[:last_date]

        if available_data.empty:
            continue

        closing_price = available_data.iloc[-1]["Close"]
        quantity = position["quantity"]
        entry_price = position["entry_price"]

        open_positions.append({
            "Ticker": ticker,
            "Entry_Date": position["entry_date"],
            "Entry_Price": entry_price,
            "Current_Close": closing_price,
            "Quantity": quantity,
            "Position_Value": closing_price * quantity,
            "Unrealized_PnL": (
                closing_price - entry_price
            ) * quantity,
            "Entry_Market_Trend": position["entry_market_trend"],
            "Risk_Per_Trade": position["risk_per_trade"]
        })

    import pandas as pd
    from pathlib import Path

    open_positions_df = pd.DataFrame(open_positions)

    output_path = Path(strategy.RESULT_DIR) / "open_positions.csv"

    open_positions_df.to_csv(output_path, index=False)

    print(f"\nOpen positions exported: {output_path}")

    print("\nExperiment C completed.")
