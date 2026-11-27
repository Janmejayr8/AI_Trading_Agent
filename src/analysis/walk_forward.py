
from pathlib import Path
import pandas as pd
import numpy as np


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

RESULT_DIR = BASE_DIR / "backtest_results" / "walk_forward"

INDEX_FILE = BASE_DIR / "data" / "nifty100_index_indicators.csv"


# =====================================
# 2. TESTING PERIODS
# =====================================

TRAIN_START = "2025-11-27"
TRAIN_END = "2026-07-31"

TEST_START = "2026-08-01"
TEST_END = "2026-11-27"


# =====================================
# 3. STRATEGY SETTINGS
# =====================================

INITIAL_CAPITAL = 10000

RISK_PER_TRADE = 0.005

STOP_LOSS = 0.02

TAKE_PROFIT = 0.04

TRANSACTION_COST = 0.001

MAX_POSITIONS = 5


# =====================================
# 4. LOAD STOCK DATA
# =====================================

def load_stock_data():

    market_data = {}

    for file in DATA_DIR.glob("*_indicators.csv"):

        ticker = file.stem.replace("_indicators", "")

        df = pd.read_csv(file, parse_dates=["Date"])

        df = df.sort_values("Date")

        df = df.set_index("Date")

        # Separate training and testing periods
        train_data = df.loc[TRAIN_START:TRAIN_END].copy()

        test_data = df.loc[TEST_START:TEST_END].copy()

        if train_data.empty or test_data.empty:

            print(f"Skipping {ticker}: insufficient data")

            continue

        market_data[ticker] = {
            "train": train_data,
            "test": test_data
        }

    return market_data


# =====================================
# 5. LOAD NIFTY 100 INDEX DATA
# =====================================

def load_index_data():

    index_df = pd.read_csv(
        INDEX_FILE,
        parse_dates=["Date"]
    )

    index_df = index_df.sort_values("Date")

    index_df = index_df.set_index("Date")

    return index_df


# =====================================
# 6. GET MARKET TREND
# =====================================

def get_market_trend(index_df, date):

    # Only use data available before the trading date
    previous_data = index_df[index_df.index < date]

    if previous_data.empty:

        return "UNKNOWN"

    latest = previous_data.iloc[-1]

    if latest["Close"] > latest["EMA_50"]:

        return "BULLISH"

    return "BEARISH"


# =====================================
# 7. GENERATE TRADING SIGNAL
# =====================================

def generate_signal(row):

    buy_condition = (
        row["EMA_20"] > row["EMA_50"]
        and 50 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    )

    sell_condition = (
        row["EMA_20"] < row["EMA_50"]
        and row["RSI_14"] < 50
        and row["MACD"] < row["MACD_Signal"]
        and row["Close"] < row["EMA_20"]
    )

    if buy_condition:
        return "BUY"

    elif sell_condition:
        return "SELL"

    return "HOLD"


# =====================================
# 8. RANK BUY CANDIDATES
# =====================================

def rank_candidates(candidates):

    if not candidates:
        return pd.DataFrame()

    df = pd.DataFrame(candidates)

    df["EMA_Rank"] = df["EMA_Spread"].rank(pct=True)

    df["RSI_Rank"] = df["RSI_Strength"].rank(pct=True)

    df["MACD_Rank"] = df["MACD_Spread"].rank(pct=True)

    df["Score"] = (
        df["EMA_Rank"]
        + df["RSI_Rank"]
        + df["MACD_Rank"]
    ) / 3

    df = df.sort_values(
        ["Score", "Ticker"],
        ascending=[False, True]
    )

    return df

# =====================================
# 9. GET RANKED BUY CANDIDATES
# =====================================

def get_ranked_candidates(market_data, date):

    candidates = []

    for ticker, periods in market_data.items():

        df = pd.concat([
            periods["train"],
            periods["test"]
        ]).sort_index()

        previous_data = df[df.index < date]

        if previous_data.empty:
            continue

        row = previous_data.iloc[-1]

        signal = generate_signal(row)

        if signal != "BUY":
            continue

        candidates.append({
            "Ticker": ticker,
            "EMA_Spread": (
                (row["EMA_20"] / row["EMA_50"]) - 1
            ) * 100,
            "RSI_Strength": row["RSI_14"],
            "MACD_Spread": (
                (row["MACD"] - row["MACD_Signal"])
                / row["Close"]
            ) * 100
        })

    return rank_candidates(candidates)


# =====================================
# 10. INITIALIZE PORTFOLIO
# =====================================

def initialize_portfolio():

    portfolio = {
        "cash": INITIAL_CAPITAL,
        "positions": {},
        "trades": [],
        "equity_history": []
    }

    return portfolio

# =====================================
# 11. POSITION SIZING
# =====================================

def calculate_quantity(cash, entry_price):

    risk_amount = cash * RISK_PER_TRADE

    stop_distance = entry_price * STOP_LOSS

    risk_quantity = int(risk_amount / stop_distance)

    cash_quantity = int(
        cash / (entry_price * (1 + TRANSACTION_COST))
    )

    quantity = min(risk_quantity, cash_quantity)

    return max(0, quantity)


# =====================================
# 12. EXECUTE BUY ORDER
# =====================================

def execute_buy(portfolio, ticker, price, date):

    quantity = calculate_quantity(
        portfolio["cash"],
        price
    )

    if quantity <= 0:
        return False

    cost = quantity * price

    fees = cost * TRANSACTION_COST

    total_cost = cost + fees

    if total_cost > portfolio["cash"]:
        return False

    portfolio["cash"] -= total_cost

    portfolio["positions"][ticker] = {
        "entry_price": price,
        "quantity": quantity,
        "stop_loss": price * (1 - STOP_LOSS),
        "take_profit": price * (1 + TAKE_PROFIT),
        "entry_date": date
    }

    portfolio["trades"].append({
        "Date": date,
        "Ticker": ticker,
        "Action": "BUY",
        "Price": price,
        "Quantity": quantity,
        "Fees": fees
    })

    return True


# =====================================
# 13. EXECUTE SELL ORDER
# =====================================

def execute_sell(portfolio, ticker, price, date, reason):

    if ticker not in portfolio["positions"]:
        return False

    position = portfolio["positions"][ticker]

    quantity = position["quantity"]

    entry_price = position["entry_price"]

    sell_value = quantity * price

    fees = sell_value * TRANSACTION_COST

    net_sell_value = sell_value - fees

    buy_cost = quantity * entry_price

    buy_fees = buy_cost * TRANSACTION_COST

    profit_loss = net_sell_value - buy_cost - buy_fees

    portfolio["cash"] += net_sell_value

    portfolio["trades"].append({
        "Date": date,
        "Ticker": ticker,
        "Action": "SELL",
        "Price": price,
        "Quantity": quantity,
        "Fees": fees,
        "P&L": profit_loss,
        "Reason": reason
    })

    del portfolio["positions"][ticker]

    return True

# =====================================
# 14. MONITOR OPEN POSITIONS
# =====================================

def monitor_positions(portfolio, market_data, date):

    exited_today = set()

    for ticker in list(portfolio["positions"].keys()):

        df = market_data[ticker]["test"]

        if date not in df.index:
            continue

        row = df.loc[date]

        position = portfolio["positions"][ticker]

        stop = position["stop_loss"]
        target = position["take_profit"]

        open_price = row["Open"]
        high_price = row["High"]
        low_price = row["Low"]

        exit_price = None
        reason = None

        # Stop-loss gap
        if open_price <= stop:
            exit_price = open_price
            reason = "Stop-loss gap"

        # Take-profit gap
        elif open_price >= target:
            exit_price = open_price
            reason = "Target gap"

        # Both levels touched: assume stop first
        elif low_price <= stop:
            exit_price = stop
            reason = "Stop-loss"

        elif high_price >= target:
            exit_price = target
            reason = "Take-profit"

        if exit_price is not None:

            execute_sell(
                portfolio,
                ticker,
                exit_price,
                date,
                reason
            )

            exited_today.add(ticker)

    return exited_today

# =====================================
# 15. MONITOR SELL SIGNALS
# =====================================

def monitor_sell_signals(portfolio, market_data, date):

    exited_today = set()

    for ticker in list(portfolio["positions"].keys()):

        df = market_data[ticker]["test"]

        # Use the previous trading day's signal
        previous_data = df[df.index < date]

        if previous_data.empty:
            continue

        previous_row = previous_data.iloc[-1]

        signal = generate_signal(previous_row)

        if signal == "SELL":

            if date not in df.index:
                continue

            row = df.loc[date]

            execute_sell(
                portfolio,
                ticker,
                row["Open"],
                date,
                "Sell signal"
            )

            exited_today.add(ticker)

    return exited_today

# =====================================
# 16. DAILY TRADING ENGINE
# =====================================


def run_backtest(market_data, index_df):

    portfolio = initialize_portfolio()

    all_dates = sorted(set(
        date
        for periods in market_data.values()
        for date in periods["test"].index
    ))

    for date in all_dates:

        exited_today = set()

        # 1. Monitor stop-loss and take-profit
        price_exits = monitor_positions(
            portfolio, market_data, date
        )

        exited_today.update(price_exits)

        # 2. Monitor SELL signals only for remaining positions
        signal_exits = monitor_sell_signals(
            portfolio, market_data, date
        )

        exited_today.update(signal_exits)

        # 3. Check market trend
        market_trend = get_market_trend(index_df, date)

        # 4. Generate BUY candidates
        if market_trend == "BULLISH":

            ranked = get_ranked_candidates(
                market_data, date
            )

            for _, candidate in ranked.iterrows():

                if len(portfolio["positions"]) >= MAX_POSITIONS:
                    break

                ticker = candidate["Ticker"]

                if ticker in portfolio["positions"]:
                    continue

                if ticker in exited_today:
                    continue

                stock_df = market_data[ticker]["test"]

                if date not in stock_df.index:
                    continue

                row = stock_df.loc[date]

                execute_buy(
                    portfolio,
                    ticker,
                    row["Open"],
                    date
                )

        # 5. Calculate daily portfolio value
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
# 17. PERFORMANCE EVALUATION
# =====================================

def evaluate_performance(portfolio):

    equity_df = pd.DataFrame(
        portfolio["equity_history"]
    )

    trades_df = pd.DataFrame(
        portfolio["trades"]
    )

    if equity_df.empty:
        print("No equity history available.")
        return

    final_value = equity_df.iloc[-1]["Total_Equity"]

    total_return = (
        (final_value / INITIAL_CAPITAL) - 1
    ) * 100

    equity_df["Peak"] = equity_df["Total_Equity"].cummax()

    equity_df["Drawdown"] = (
        (equity_df["Total_Equity"] / equity_df["Peak"]) - 1
    ) * 100

    max_drawdown = equity_df["Drawdown"].min()

    completed_trades = 0
    winning_trades = 0
    losing_trades = 0

    if not trades_df.empty:

        sell_trades = trades_df[
            trades_df["Action"] == "SELL"
        ]

        completed_trades = len(sell_trades)

        winning_trades = (
            sell_trades["P&L"] > 0
        ).sum()

        losing_trades = (
            sell_trades["P&L"] <= 0
        ).sum()

    win_rate = (
        winning_trades / completed_trades * 100
        if completed_trades > 0 else 0
    )

    print("\nWALK-FORWARD BACKTEST RESULTS")
    print("-----------------------------")

    print("Initial Capital: ₹", INITIAL_CAPITAL)
    print("Final Portfolio: ₹", round(final_value, 2))
    print("Total Return:", round(total_return, 2), "%")

    print("Completed Trades:", completed_trades)
    print("Winning Trades:", winning_trades)
    print("Losing Trades:", losing_trades)
    print("Win Rate:", round(win_rate, 2), "%")

    print("Maximum Drawdown:", round(max_drawdown, 2), "%")

    print("Open Positions:", len(portfolio["positions"]))
    print("Remaining Cash: ₹", round(portfolio["cash"], 2))

    return equity_df, trades_df

# =====================================
# 18. SAVE BACKTEST RESULTS
# =====================================

def save_results(equity_df, trades_df):

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    equity_df.to_csv(
        RESULT_DIR / "portfolio_equity.csv",
        index=False
    )

    trades_df.to_csv(
        RESULT_DIR / "portfolio_trades.csv",
        index=False
    )

    print("\nResults saved in:")
    print(RESULT_DIR)


# =====================================
# 19. MAIN PROGRAM
# =====================================

if __name__ == "__main__":

    print("WALK-FORWARD TESTING")
    print("====================")

    # 1. Load stock data
    market_data = load_stock_data()

    print("Stocks loaded:", len(market_data))

    # 2. Load NIFTY 100 index data
    index_df = load_index_data()

    print("Index data loaded:", len(index_df))

    print("\nBACKTEST VALIDATION")
    print("-------------------")

    all_test_dates = sorted(set(
        date
        for periods in market_data.values()
        for date in periods["test"].index
    ))

    print("First test date:", all_test_dates[0].date())
    print("Last test date:", all_test_dates[-1].date())
    print("Trading days:", len(all_test_dates))

    print(
        "First day market trend:",
        get_market_trend(index_df, all_test_dates[0])
    )

    print(
        "Last day market trend:",
        get_market_trend(index_df, all_test_dates[-1])
    )

    # 3. Run backtest
    print("\nRunning backtest...")

    portfolio = run_backtest(
        market_data,
        index_df
    )

    # 4. Evaluate performance
    results = evaluate_performance(portfolio)

    if results is not None:

        equity_df, trades_df = results

        # 5. Save results
        save_results(
            equity_df,
            trades_df
        )

    print("\nWalk-forward testing completed.")
