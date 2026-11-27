
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "processed" / "RELIANCE_indicators.csv"

INITIAL_CAPITAL = 10000
RISK_PER_TRADE = 0.005
STOP_LOSS_PCT = 0.02
TAKE_PROFIT_PCT = 0.04
TRANSACTION_COST = 0.001

df = pd.read_csv(INPUT_FILE)
df = df.sort_values("Date").reset_index(drop=True)


def generate_signal(row):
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
    elif sell:
        return "SELL"
    return "HOLD"


df["Signal"] = df.apply(generate_signal, axis=1)
df["Entry_Signal"] = df["Signal"].shift(1)

capital = INITIAL_CAPITAL
quantity = 0
entry_price = 0
stop_price = 0
target_price = 0

trades = []
equity_curve = []

for i in range(1, len(df)):
    row = df.iloc[i]

    open_price = row["Open"]
    high_price = row["High"]
    low_price = row["Low"]
    signal = row["Entry_Signal"]

    if pd.isna(open_price):
        continue

    # Check existing position first
    if quantity > 0:
        exit_price = None
        exit_reason = None

        # Conservative assumption if both levels hit:
        # assume stop-loss executes first.
        if open_price <= stop_price:
            exit_price = open_price
            exit_reason = "Stop-loss gap"
        elif open_price >= target_price:
            exit_price = target_price
            exit_reason = "Take-profit gap"
        elif low_price <= stop_price:
            exit_price = stop_price
            exit_reason = "Stop-loss"
        elif high_price >= target_price:
            exit_price = target_price
            exit_reason = "Take-profit"
        elif signal == "SELL":
            exit_price = open_price
            exit_reason = "Sell signal"

        if exit_price is not None:
            proceeds = quantity * exit_price
            fee = proceeds * TRANSACTION_COST
            capital += proceeds - fee

            trades.append({
                "Action": "SELL",
                "Price": exit_price,
                "Quantity": quantity,
                "Reason": exit_reason
            })

            quantity = 0
            entry_price = 0

    # Enter only when flat
    if quantity == 0 and signal == "BUY":
        risk_amount = capital * RISK_PER_TRADE

        risk_per_share = open_price * STOP_LOSS_PCT

        qty_by_risk = int(risk_amount / risk_per_share)

        qty_by_cash = int(
            capital / (open_price * (1 + TRANSACTION_COST))
        )

        buy_quantity = min(qty_by_risk, qty_by_cash)

        if buy_quantity > 0:
            cost = buy_quantity * open_price
            fee = cost * TRANSACTION_COST

            capital -= cost + fee

            quantity = buy_quantity
            entry_price = open_price

            stop_price = entry_price * (1 - STOP_LOSS_PCT)
            target_price = entry_price * (1 + TAKE_PROFIT_PCT)

            trades.append({
                "Action": "BUY",
                "Price": entry_price,
                "Quantity": quantity,
                "Reason": "Buy signal"
            })

    # Mark portfolio value at closing price
    equity = capital + quantity * row["Close"]
    equity_curve.append(equity)


# Final portfolio valuation
final_price = df.iloc[-1]["Close"]
final_value = capital + quantity * final_price

total_return = (
    (final_value - INITIAL_CAPITAL) / INITIAL_CAPITAL
) * 100

# Completed trades
buy_trades = [t for t in trades if t["Action"] == "BUY"]
sell_trades = [t for t in trades if t["Action"] == "SELL"]

# Drawdown
equity_series = pd.Series(
    [INITIAL_CAPITAL] + equity_curve
)

running_peak = equity_series.cummax()
drawdown = (equity_series - running_peak) / running_peak * 100

print("\nBACKTEST RESULTS")
print("-------------------------")
print("Initial Capital: ₹", INITIAL_CAPITAL)
print("Final Portfolio Value: ₹", round(final_value, 2))
print("Total Return:", round(total_return, 2), "%")
print("Completed Trades:", len(sell_trades))
print("Open Position:", quantity)
print("Maximum Drawdown:", round(drawdown.min(), 2), "%")

print("\nTrade History:")
print(pd.DataFrame(trades).to_string(index=False))


# Calculate completed trade profit/loss
trade_profits = []

for i in range(0, len(sell_trades)):
    buy = buy_trades[i]
    sell = sell_trades[i]

    profit = (
        (sell["Price"] - buy["Price"]) * buy["Quantity"]
        - (buy["Price"] * buy["Quantity"] * TRANSACTION_COST)
        - (sell["Price"] * sell["Quantity"] * TRANSACTION_COST)
    )

    trade_profits.append(profit)

winning_trades = sum(p > 0 for p in trade_profits)

win_rate = (
    winning_trades / len(trade_profits) * 100
    if trade_profits else 0
)

# Buy-and-hold benchmark
first_price = df.iloc[0]["Close"]
last_price = df.iloc[-1]["Close"]

benchmark_return = (
    (last_price - first_price) / first_price
) * 100

print("\nPERFORMANCE ANALYSIS")
print("-------------------------")
print("Winning Trades:", winning_trades)
print("Losing Trades:", len(trade_profits) - winning_trades)
print("Win Rate:", round(win_rate, 2), "%")
print("Average Trade P/L: ₹", round(
    sum(trade_profits) / len(trade_profits), 2
) if trade_profits else 0)
print("Buy-and-Hold Return:", round(benchmark_return, 2), "%")
