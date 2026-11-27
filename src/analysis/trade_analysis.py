
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

trades = pd.read_csv(DATA_DIR / "portfolio_trades.csv")

index = pd.read_csv(DATA_DIR / "nifty100_index_indicators.csv")
index["Date"] = pd.to_datetime(index["Date"]).dt.strftime("%Y-%m-%d")

# Create date-to-market-trend lookup
market_trends = dict(zip(index["Date"], index["Market_Trend"]))

open_buys = {}
results = []

for _, trade in trades.iterrows():

    ticker = trade["Stock"]

    if trade["Action"] == "BUY":
        open_buys[ticker] = trade

    elif trade["Action"] == "SELL" and ticker in open_buys:

        buy = open_buys.pop(ticker)

        entry_value = buy["Price"] * buy["Quantity"]
        exit_value = trade["Price"] * trade["Quantity"]

        profit = (
            exit_value - entry_value
            - entry_value * 0.001
            - exit_value * 0.001
        )

        entry_date = pd.to_datetime(buy["Date"]).strftime("%Y-%m-%d")

        results.append({
            "Stock": ticker,
            "Profit": profit,
            "Entry_Date": entry_date,
            "Exit_Date": trade["Date"],
            "Market_Trend": market_trends.get(entry_date, "UNKNOWN"),
            "Reason": trade["Reason"]
        })

results_df = pd.DataFrame(results)

if results_df.empty:
    raise ValueError("No completed trades found.")

# Performance by stock
stock_performance = (
    results_df.groupby("Stock")
    .agg(
        Trades=("Profit", "count"),
        Total_Profit=("Profit", "sum"),
        Average_Profit=("Profit", "mean")
    )
    .sort_values("Total_Profit")
)

# Performance by exit reason
reason_performance = (
    results_df.groupby("Reason")
    .agg(
        Trades=("Profit", "count"),
        Total_Profit=("Profit", "sum"),
        Average_Profit=("Profit", "mean")
    )
    .sort_values("Total_Profit")
)

# Performance by market condition
market_performance = (
    results_df.groupby("Market_Trend")
    .agg(
        Trades=("Profit", "count"),
        Total_Profit=("Profit", "sum"),
        Average_Profit=("Profit", "mean"),
        Winning_Trades=("Profit", lambda x: (x > 0).sum())
    )
)

market_performance["Win_Rate"] = (
    market_performance["Winning_Trades"]
    / market_performance["Trades"] * 100
)

print("\nWORST 10 STOCKS")
print(stock_performance.head(10))

print("\nBEST 10 STOCKS")
print(stock_performance.tail(10))

print("\nPERFORMANCE BY EXIT REASON")
print(reason_performance)

print("\nPERFORMANCE BY MARKET CONDITION")
print(market_performance)

results_df.to_csv(
    DATA_DIR / "completed_trade_analysis.csv",
    index=False
)
