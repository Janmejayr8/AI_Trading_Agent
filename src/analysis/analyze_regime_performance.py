
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

TRADE_FILE = (
    BASE_DIR
    / "backtest_results"
    / "strategy_b_walk_forward"
    / "portfolio_trades.csv"
)

df = pd.read_csv(TRADE_FILE)

df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values(["Date"])

open_trades = {}
results = []

for _, trade in df.iterrows():

    ticker = trade["Ticker"]

    if trade["Action"] == "BUY":

        open_trades[ticker] = {
            "Market_Trend": trade["Market_Trend"],
            "Buy_Date": trade["Date"]
        }

    elif trade["Action"] == "SELL":

        if ticker not in open_trades:
            continue

        entry = open_trades.pop(ticker)

        results.append({
            "Ticker": ticker,
            "Market_Trend": entry["Market_Trend"],
            "Buy_Date": entry["Buy_Date"],
            "Sell_Date": trade["Date"],
            "P&L": trade["P&L"]
        })

results_df = pd.DataFrame(results)

print("\nSTRATEGY B: PERFORMANCE BY MARKET CONDITION")
print("=" * 50)

if results_df.empty:
    print("No matched completed trades found.")

else:
    summary = results_df.groupby("Market_Trend").agg(
        Trades=("P&L", "count"),
        Total_PnL=("P&L", "sum"),
        Average_PnL=("P&L", "mean"),
        Winning_Trades=("P&L", lambda x: (x > 0).sum()),
        Losing_Trades=("P&L", lambda x: (x <= 0).sum())
    )

    summary["Win_Rate"] = (
        summary["Winning_Trades"] / summary["Trades"] * 100
    )

    print(summary.round(2))

    print("\nUnmatched open positions:", len(open_trades))

    results_df.to_csv(
        BASE_DIR / "backtest_results"
        / "strategy_b_walk_forward"
        / "regime_trade_analysis.csv",
        index=False
    )

    print("\nDetailed analysis saved successfully.")
