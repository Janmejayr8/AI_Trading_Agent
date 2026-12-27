
import pandas as pd
import re

# Load completed trades
file_path = "backtest_results/strategy_b_bullish_sideways/portfolio_trades.csv"
df = pd.read_csv(file_path)

# Keep SELL trades only
df = df[df["Action"] == "SELL"].copy()

df["Date"] = pd.to_datetime(df["Date"])
df["Entry_Date"] = pd.to_datetime(df["Entry_Date"])

# Calendar days between entry and exit
df["Holding_Days"] = (df["Date"] - df["Entry_Date"]).dt.days


# Convert indicator dictionary strings into dictionaries

for indicator in [
    "Entry_RSI",
    "Entry_EMA_Spread",
    "Entry_MACD_Spread"
]:
    df[indicator] = df["Entry_Indicators"].apply(
        lambda value: float(
            re.search(
                rf"'{indicator}': np\.float64\(([-+0-9.eE]+)\)",
                value
            ).group(1)
        )
    )


# Classify trades
df["Outcome"] = df["P&L"].apply(
    lambda x: "WIN" if float(x) > 0 else "LOSS"
)

# Display overall comparison
print("\nENTRY INDICATOR ANALYSIS")
print("========================")

print("\nTrade outcomes:")
print(df["Outcome"].value_counts())

print("\nAverage indicators by outcome:")
print(
    df.groupby("Outcome")[
        ["Entry_RSI", "Entry_EMA_Spread", "Entry_MACD_Spread"]
    ].mean().round(4)
)

print("\nMedian indicators by outcome:")
print(
    df.groupby("Outcome")[
        ["Entry_RSI", "Entry_EMA_Spread", "Entry_MACD_Spread"]
    ].median().round(4)
)

# Save cleaned dataset
output_path = "backtest_results/strategy_b_bullish_sideways/entry_indicator_analysis.csv"
df.to_csv(output_path, index=False)

print(f"\nAnalysis saved to: {output_path}")


# Exit reason analysis
print("\nEXIT REASON ANALYSIS")
print("====================")

print("\nTrades by exit reason:")
print(df["Reason"].value_counts())

print("\nP&L by exit reason:")
print(
    df.groupby("Reason")["P&L"]
    .agg(["count", "sum", "mean", "median"])
    .round(2)
)

# Holding duration
df["Date"] = pd.to_datetime(df["Date"])
df["Entry_Date"] = pd.to_datetime(df["Entry_Date"])

df["Holding_Days"] = (
    df["Date"] - df["Entry_Date"]
).dt.days

print("\nHOLDING DURATION ANALYSIS")
print("=========================")

print(
    df.groupby("Outcome")["Holding_Days"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

print("\nEXIT REASON ANALYSIS")
print(df.groupby("Reason")["P&L"].agg(
    ["count", "sum", "mean", "median"]
).round(2))

print("\nHOLDING DURATION BY OUTCOME")
df["Outcome"] = df["P&L"].apply(
    lambda x: "WIN" if x > 0 else "LOSS"
)

print(df.groupby("Outcome")["Holding_Days"].agg(
    ["count", "mean", "median", "min", "max"]
).round(2))

print("\nEXIT REASONS BY ENTRY MARKET REGIME")

print(
    df.groupby(["Entry_Market_Trend", "Reason"])["P&L"]
    .agg(["count", "sum", "mean"])
    .round(2)
)

print("\nEXIT REASONS BY ENTRY MARKET REGIME")