import pandas as pd

file = "backtest_results/strategy_b_strict_bullish/portfolio_trades.csv"
df = pd.read_csv(file)

sells = df[df["Action"] == "SELL"].copy()

print("\nPERFORMANCE BY ENTRY MARKET TREND")
print(
    sells.groupby("Entry_Market_Trend")["P&L"]
    .agg(
        Trades="count",
        Total_PnL="sum",
        Average_PnL="mean"
    )
)

print("\nPERFORMANCE BY ENTRY AND EXIT TREND")
print(
    sells.groupby(["Entry_Market_Trend", "Exit_Market_Trend"])["P&L"]
    .agg(["count", "sum", "mean"])
)
