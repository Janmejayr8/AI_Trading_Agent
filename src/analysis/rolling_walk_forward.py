
from pathlib import Path
import pandas as pd
import numpy as np
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import walk_forward_strategy_b as strategy


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

INDEX_FILE = BASE_DIR / "data" / "nifty100_index_indicators.csv"

RESULT_DIR = BASE_DIR / "backtest_results" / "rolling_walk_forward"

RESULT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# 2. INITIAL SETTINGS
# =====================================

INITIAL_CAPITAL = 10000

TRANSACTION_COST = 0.001

STOP_LOSS = 0.02

TAKE_PROFIT = 0.04

MAX_POSITIONS = 5


print("ROLLING WALK-FORWARD VALIDATION")
print("================================")
print("Data directory:", DATA_DIR)
print("Results directory:", RESULT_DIR)


# =====================================
# 3. ROLLING VALIDATION WINDOWS
# =====================================

WINDOWS = [
    {
        "name": "Window_1",
        "train_start": "2025-11-27",
        "train_end": "2026-02-28",
        "test_start": "2026-03-01",
        "test_end": "2026-04-30"
    },
    {
        "name": "Window_2",
        "train_start": "2025-11-27",
        "train_end": "2026-04-30",
        "test_start": "2026-05-01",
        "test_end": "2026-06-30"
    },
    {
        "name": "Window_3",
        "train_start": "2025-11-27",
        "train_end": "2026-06-30",
        "test_start": "2026-07-01",
        "test_end": "2026-08-31"
    },
    {
        "name": "Window_4",
        "train_start": "2025-11-27",
        "train_end": "2026-08-31",
        "test_start": "2026-09-01",
        "test_end": "2026-10-31"
    }
]

# =====================================
# 4. SYNCHRONIZE STRATEGY B SETTINGS
# =====================================

strategy.INITIAL_CAPITAL = INITIAL_CAPITAL
strategy.TRANSACTION_COST = TRANSACTION_COST
strategy.STOP_LOSS = STOP_LOSS
strategy.TAKE_PROFIT = TAKE_PROFIT
strategy.MAX_POSITIONS = MAX_POSITIONS

strategy.RISK_PER_TRADE = 0.005
strategy.BEARISH_RISK_PER_TRADE = 0.0025

strategy.COOLDOWN_TRADING_DAYS = 3

# =====================================
# 4. LOAD STOCK DATA
# =====================================


def load_stock_data(train_start, train_end, test_start, test_end):

    market_data = {}

    for file in DATA_DIR.glob("*_indicators.csv"):

        ticker = file.stem.replace("_indicators", "")

        df = pd.read_csv(file, parse_dates=["Date"])

        df = df.sort_values("Date").set_index("Date")

        train_data = df.loc[train_start:train_end].copy()

        test_data = df.loc[test_start:test_end].copy()

        if train_data.empty or test_data.empty:
            continue

        market_data[ticker] = {
            "train": train_data,
            "test": test_data
        }

    print("Stocks loaded:", len(market_data))

    return market_data


# =====================================
# 5. LOAD NIFTY 100 INDEX DATA
# =====================================

def load_index_data(train_start, test_end):

    index_df = pd.read_csv(
        INDEX_FILE,
        index_col="Date",
        parse_dates=True
    )

    index_df = index_df.sort_index()

    index_df = index_df.loc[train_start:test_end]

    print("Index records loaded:", len(index_df))

    return index_df


# =====================================
# 6. PREPARE VALIDATION WINDOW
# =====================================



def prepare_window(window):

    print("\n" + "=" * 45)
    print("PROCESSING:", window["name"])
    print("=" * 45)

    print("Training:", window["train_start"], "to", window["train_end"])
    print("Testing:", window["test_start"], "to", window["test_end"])

    market_data = {}

    for file in DATA_DIR.glob("*_indicators.csv"):

        ticker = file.stem.replace("_indicators", "")

        df = pd.read_csv(file, parse_dates=["Date"])
        df = df.sort_values("Date").set_index("Date")

        train_data = df.loc[
            window["train_start"]:window["train_end"]
        ].copy()

        test_data = df.loc[
            window["test_start"]:window["test_end"]
        ].copy()

        if train_data.empty or test_data.empty:
            continue

        market_data[ticker] = {
            "train": train_data,
            "test": test_data
        }

    index_df = load_index_data(
        window["train_start"],
        window["test_end"]
    )

    print("Stocks loaded:", len(market_data))
    print("Index records loaded:", len(index_df))

    return market_data, index_df

# =====================================
# 7. RUN ALL ROLLING WINDOWS
# =====================================

def run_rolling_validation():

    all_results = []

    for window in WINDOWS:

        market_data, index_df = prepare_window(window)

        if not market_data or index_df.empty:
            print("Skipping window: insufficient data")
            continue

        # Run Strategy B
        portfolio = strategy.run_backtest(
            market_data,
            index_df
        )

        # Evaluate performance
        results = strategy.evaluate_performance(portfolio)

        if results is None:
            continue

        equity_df, trades_df = results

        # Save results separately for each window
        window_dir = RESULT_DIR / window["name"]
        window_dir.mkdir(parents=True, exist_ok=True)

        equity_df.to_csv(
            window_dir / "portfolio_equity.csv",
            index=False
        )

        trades_df.to_csv(
            window_dir / "portfolio_trades.csv",
            index=False
        )

        # Collect performance metrics
        final_value = equity_df.iloc[-1]["Total_Equity"]

        total_return = (
            final_value / INITIAL_CAPITAL - 1
        ) * 100

        max_drawdown = equity_df["Drawdown"].min()

        sell_trades = trades_df[
            trades_df["Action"] == "SELL"
        ]

        completed_trades = len(sell_trades)

        win_rate = (
            (sell_trades["P&L"] > 0).sum()
            / completed_trades * 100
            if completed_trades else 0
        )

        all_results.append({
            "Window": window["name"],
            "Test_Start": window["test_start"],
            "Test_End": window["test_end"],
            "Final_Value": round(final_value, 2),
            "Return_%": round(total_return, 2),
            "Trades": completed_trades,
            "Win_Rate_%": round(win_rate, 2),
            "Max_Drawdown_%": round(max_drawdown, 2)
        })

    # Save combined comparison
    if all_results:

        summary_df = pd.DataFrame(all_results)

        summary_df.to_csv(
            RESULT_DIR / "rolling_summary.csv",
            index=False
        )

        print("\nROLLING VALIDATION SUMMARY")
        print("==========================")
        print(summary_df.to_string(index=False))



# =====================================
# 8. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("STRATEGY B - ROLLING WALK-FORWARD")
    print("=================================")

    run_rolling_validation()
