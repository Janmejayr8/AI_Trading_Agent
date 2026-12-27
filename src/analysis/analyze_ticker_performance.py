
import pandas as pd

file = "backtest_results/strategy_b_strict_bullish/portfolio_trades.csv"
df = pd.read_csv(file)

sells = df[df["Action"] == "SELL"].copy()

result = sells.pivot_table(
    index="Ticker",
    columns="Entry_Market_Trend",
    values="P&L",
    aggfunc="sum",
    fill_value=0
)

result["Total_PnL"] = result.sum(axis=1)

print("\nP&L BY STOCK AND ENTRY TREND")
print(result.sort_values("Total_PnL", ascending=False).to_string())

print("\nOVERALL TOTAL")
print(result[["Total_PnL"]].sum())


print("\nTRADE STATISTICS BY STOCK")

stats = sells.groupby("Ticker").agg(
    Trades=("P&L", "count"),
    Wins=("P&L", lambda x: (x > 0).sum()),
    Total_PnL=("P&L", "sum"),
    Average_PnL=("P&L", "mean")
)

stats["Win_Rate"] = (
    stats["Wins"] / stats["Trades"] * 100
)

print(
    stats.sort_values(
        "Total_PnL", ascending=False
    ).round(2).to_string()
)
