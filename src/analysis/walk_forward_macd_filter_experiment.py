from datetime import date
from pathlib import Path
import pandas as pd
import numpy as np


# =====================================
# 1. PROJECT PATHS
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

RESULT_DIR = BASE_DIR / "backtest_results" / "strategy_b_macd_filter_experiment"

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

BEARISH_RISK_PER_TRADE = 0.0025

STOP_LOSS = 0.02

TAKE_PROFIT = 0.04

TRANSACTION_COST = 0.001

MAX_POSITIONS = 5

# Prevent immediate re-entry after a stop-loss
COOLDOWN_TRADING_DAYS = 3

MACD_SPREAD_THRESHOLD = 0.5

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


def calculate_20_day_return(df, date, price_column="Close"):
    previous_data = df[df.index < date].sort_index()

    if len(previous_data) < 21:
        return None

    old_price = previous_data[price_column].iloc[-21]
    latest_price = previous_data[price_column].iloc[-1]

    if old_price <= 0:
        return None

    return (latest_price / old_price - 1) * 100


def is_bearish_candidate(stock_df, index_df, date):
    stock_return = calculate_20_day_return(stock_df, date)
    index_return = calculate_20_day_return(index_df, date)

    if stock_return is None or index_return is None:
        return False, None

    if stock_return > 0 and stock_return > index_return:
        return True, stock_return - index_return

    return False, None

def generate_bearish_signal(row):
    if (
        row["EMA_20"] > row["EMA_50"]
        and 55 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    ):
        return "BUY"

    return "HOLD"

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

    # Check whether candidates are from bearish-market selection
    if df["Relative_Strength"].notna().any():

        df["RS_Rank"] = df["Relative_Strength"].rank(pct=True)

        df["Score"] = (
            df["EMA_Rank"]
            + df["RSI_Rank"]
            + df["MACD_Rank"]
            + df["RS_Rank"]
        ) / 4

    else:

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



def get_ranked_candidates(portfolio, market_data, index_df, date, market_trend, market_dates):

    candidates = []

    for ticker, periods in market_data.items():


        # Skip stocks still in stop-loss cooldown
        if is_in_cooldown(
            portfolio,
            ticker,
            date,
            market_dates
        ):
            continue

        df = pd.concat([
            periods["train"],
            periods["test"]
        ]).sort_index()

        previous_data = df[df.index < date]

        if previous_data.empty:
            continue

        row = previous_data.iloc[-1]

        # Skip entries when market regime is unknown
        if market_trend == "UNKNOWN":
            continue

        # BULLISH MARKET
        if market_trend == "BULLISH":
            signal = generate_signal(row)

            if signal != "BUY":
                continue

            relative_strength = None

        # BEARISH MARKET
        elif market_trend == "BEARISH":
            signal = generate_bearish_signal(row)

            if signal != "BUY":
                continue

            qualifies, relative_strength = is_bearish_candidate(
                df, index_df, date
            )

            if not qualifies:
                continue

        directional_macd_spread = (abs(row["MACD"] - row["MACD_Signal"])/ row["Close"]) * 100

        if directional_macd_spread < MACD_SPREAD_THRESHOLD:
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
            ) * 100,
            "Relative_Strength": relative_strength,
        "Entry_Indicators": {
            "Signal_Date": str(previous_data.index[-1].date()),
            "Close": float(row["Close"]),
            "EMA_20": float(row["EMA_20"]),
            "EMA_50": float(row["EMA_50"]),
            "RSI_14": float(row["RSI_14"]),
            "MACD": float(row["MACD"]),
            "MACD_Signal": float(row["MACD_Signal"])
            }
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


def calculate_quantity(cash, entry_price, risk_per_trade):
    risk_amount = cash * risk_per_trade

    stop_distance = entry_price * STOP_LOSS
    risk_quantity = int(risk_amount / stop_distance)
    cash_quantity = int(cash / (entry_price * (1 + TRANSACTION_COST)))

    return min(risk_quantity, cash_quantity)


# =====================================
# 12. EXECUTE BUY ORDER
# =====================================


def execute_buy(portfolio, ticker, price, date, risk_per_trade, market_trend, entry_indicators=None):
    quantity = calculate_quantity(
        portfolio["cash"],
        price,
        risk_per_trade
    )

    if quantity <= 0:
        return False

    cost = quantity * price
    fee = cost * TRANSACTION_COST
    total_cost = cost + fee

    if total_cost > portfolio["cash"]:
        return False

    portfolio["cash"] -= total_cost

    portfolio["positions"][ticker] = {
        "quantity": quantity,
        "entry_price": price,
        "stop_loss": price * (1 - STOP_LOSS),
        "take_profit": price * (1 + TAKE_PROFIT),
        "entry_date": date,
        "entry_market_trend": market_trend,
        "risk_per_trade": risk_per_trade,
        "entry_indicators": entry_indicators or {}
    }

    portfolio["trades"].append({
        "Date": date,
        "Ticker": ticker,
        "Action": "BUY",
        "Price": price,
        "Quantity": quantity,
        "Fees": fee,
        "Reason": "Strategy B buy signal",
        "Market_Trend": market_trend,
        "Risk_Per_Trade": risk_per_trade
    })

    return True

# =====================================
# 13. EXECUTE SELL ORDER
# =====================================


def execute_sell(portfolio, ticker, price, date, reason, market_trend):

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
        "Entry_Date": position["entry_date"],
        "Ticker": ticker,
        "Action": "SELL",
        "Price": price,
        "Quantity": quantity,
        "Fees": fees,
        "P&L": profit_loss,
        "Reason": reason,
        "Entry_Market_Trend": position["entry_market_trend"],
        "Exit_Market_Trend": market_trend,
        "Entry_Risk_Per_Trade": position["risk_per_trade"],
        "Entry_Indicators": position["entry_indicators"]

    })


    del portfolio["positions"][ticker]

    return True

# =====================================
# 14. MONITOR OPEN POSITIONS
# =====================================

def monitor_positions(portfolio, market_data, index_df, date):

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
                reason,
                get_market_trend(index_df, date)
            )

            exited_today.add(ticker)

    return exited_today

# =====================================
# 15. MONITOR SELL SIGNALS
# =====================================


def monitor_sell_signals(portfolio, market_data, index_df, date):

    exited_today = set()

    for ticker in list(portfolio["positions"].keys()):

        # Combine training and testing data
        df = pd.concat([
            market_data[ticker]["train"],
            market_data[ticker]["test"]
        ]).sort_index()

        # Use only data before the current trading date
        previous_data = df[df.index < date]

        if previous_data.empty:
            continue

        previous_row = previous_data.iloc[-1]

        signal = generate_signal(previous_row)

        if signal == "SELL":

            test_df = market_data[ticker]["test"]

            if date not in test_df.index:
                continue

            row = test_df.loc[date]

            execute_sell(
                portfolio,
                ticker,
                row["Open"],
                date,
                "Sell signal",
                get_market_trend(index_df, date)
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
            portfolio, market_data, index_df, date
        )

        exited_today.update(price_exits)

        # 2. Monitor SELL signals
        signal_exits = monitor_sell_signals(
            portfolio, market_data, index_df, date
        )

        exited_today.update(signal_exits)

        # 3. Check market trend
        market_trend = get_market_trend(index_df, date)

        # 4. Generate BUY candidates in both market conditions

        market_dates = index_df.index

        ranked = get_ranked_candidates(
            portfolio,
            market_data,
            index_df,
            date,
            market_trend,
            market_dates
        )


        # Select risk according to market trend
        if market_trend == "BULLISH":
            risk_per_trade = RISK_PER_TRADE
        else:
            risk_per_trade = BEARISH_RISK_PER_TRADE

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

            bought = execute_buy(
                portfolio,
                ticker,
                row["Open"],
                date,
                risk_per_trade,
                market_trend,
                candidate["Entry_Indicators"]
)

            # Check same-day stop-loss and take-profit
            if bought:
                position = portfolio["positions"][ticker]

                stop_price = position["stop_loss"]
                target_price = position["take_profit"]

                exit_price = None
                exit_reason = None

                if row["Low"] <= stop_price:
                    exit_price = stop_price
                    exit_reason = "Stop-loss"

                elif row["High"] >= target_price:
                    exit_price = target_price
                    exit_reason = "Take-profit"

                if exit_price is not None:

                    execute_sell(
                        portfolio,
                        ticker,
                        exit_price,
                        date,
                        exit_reason,
                        get_market_trend(index_df, date)
                    )

                    exited_today.add(ticker)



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

def evaluate_performance(portfolio, index_df):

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

    total_return = ((final_value / INITIAL_CAPITAL) - 1) * 100

    test_start = equity_df["Date"].iloc[0]
    test_end = equity_df["Date"].iloc[-1]

    benchmark_data = index_df[
        index_df.index < test_start
    ]

    benchmark_end = index_df[
        index_df.index <= test_end
    ]

    if benchmark_data.empty or benchmark_end.empty:
        raise ValueError("Insufficient NIFTY benchmark data.")

    benchmark_start_price = benchmark_data.iloc[-1]["Close"]
    benchmark_end_price = benchmark_end.iloc[-1]["Close"]

    benchmark_return = (
        benchmark_end_price / benchmark_start_price - 1
    ) * 100

    outperformance = total_return - benchmark_return

    equity_df["Peak"] = (
        equity_df["Total_Equity"]
        .cummax()
        .clip(lower=INITIAL_CAPITAL)
    )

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
        if not sell_trades.empty:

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

    print("Initial Capital: â‚¹", INITIAL_CAPITAL)
    print("Final Portfolio: â‚¹", round(final_value, 2))
    print("Total Return:", round(total_return, 2), "%")
    print("NIFTY 100 Return:", round(benchmark_return, 2), "%")
    print("Outperformance:", round(outperformance, 2), "percentage points")

    print("Completed Trades:", completed_trades)
    print("Winning Trades:", winning_trades)
    print("Losing Trades:", losing_trades)
    print("Win Rate:", round(win_rate, 2), "%")

    print("Maximum Drawdown:", round(max_drawdown, 2), "%")

    print("Open Positions:", len(portfolio["positions"]))
    print("Remaining Cash: â‚¹", round(portfolio["cash"], 2))

    return equity_df, trades_df, benchmark_return, outperformance

# =====================================
# 18. SAVE BACKTEST RESULTS
# =====================================


def save_results(equity_df, trades_df, benchmark_return, outperformance):

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    equity_df.to_csv(
        RESULT_DIR / "portfolio_equity.csv",
        index=False
    )

    trades_df.to_csv(
        RESULT_DIR / "portfolio_trades.csv",
        index=False
    )

    # Create summary file
    summary = []

    summary.append("STRATEGY B WALK-FORWARD RESULTS")
    summary.append("=" * 35)

    if not equity_df.empty:
        initial_value = INITIAL_CAPITAL
        final_value = equity_df["Total_Equity"].iloc[-1]
        total_return = (final_value / initial_value - 1) * 100

        summary.append(f"Initial Capital: Rs. {initial_value:.2f}")
        summary.append(f"Final Portfolio: Rs. {final_value:.2f}")
        summary.append(f"Total Return: {total_return:.2f}%")
        summary.append(f"NIFTY 100 Return: {benchmark_return:.2f}%")
        summary.append(f"Outperformance: {outperformance:.2f} percentage points")

    if not trades_df.empty:
        sell_trades = trades_df[trades_df["Action"] == "SELL"]

        if not sell_trades.empty:
            winning = (sell_trades["P&L"] > 0).sum()
            losing = (sell_trades["P&L"] <= 0).sum()
            completed = len(sell_trades)

            win_rate = winning / completed * 100 if completed else 0

        summary.append(f"Completed Trades: {completed}")
        summary.append(f"Winning Trades: {winning}")
        summary.append(f"Losing Trades: {losing}")
        summary.append(f"Win Rate: {win_rate:.2f}%")

    with open(RESULT_DIR / "summary.txt", "w") as file:
        file.write("\n".join(summary))

    print("\nResults saved in:")
    print(RESULT_DIR)



def is_in_cooldown(portfolio, ticker, current_date, market_dates):

    current_date = pd.Timestamp(current_date)

    stop_dates = [
        pd.Timestamp(trade["Date"])
        for trade in portfolio["trades"]
        if (
            trade["Ticker"] == ticker
            and trade["Action"] == "SELL"
            and "Stop-loss" in str(trade["Reason"])
        )
    ]

    if not stop_dates:
        return False

    last_stop_date = max(stop_dates)

    # Count market sessions after the stop-loss
    sessions_passed = sum(
        1 for d in market_dates
        if last_stop_date < pd.Timestamp(d) < current_date
    )

    return sessions_passed < COOLDOWN_TRADING_DAYS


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
    if not all_test_dates:
        raise ValueError("No test dates available. Check stock data.")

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
    results = evaluate_performance(portfolio, index_df)

    if results is not None:

        equity_df, trades_df, benchmark_return, outperformance = results

        # 5. Save results
        save_results(
            equity_df,
            trades_df,
            benchmark_return,
            outperformance
        )

    print("\nWalk-forward testing completed.")
