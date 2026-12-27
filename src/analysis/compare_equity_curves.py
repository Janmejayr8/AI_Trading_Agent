
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parents[2]

original = pd.read_csv(
    BASE_DIR / "backtest_results" /
    "strategy_b_strict_bullish" / "portfolio_equity.csv"
)

filtered = pd.read_csv(
    BASE_DIR / "backtest_results" /
    "strategy_b_stock_filter" / "portfolio_equity.csv"
)

original["Date"] = pd.to_datetime(original["Date"])
filtered["Date"] = pd.to_datetime(filtered["Date"])

comparison = pd.merge(
    original[["Date", "Total_Equity"]],
    filtered[["Date", "Total_Equity"]],
    on="Date",
    suffixes=("_Original", "_Filtered")
)

comparison["Difference"] = (
    comparison["Total_Equity_Filtered"]
    - comparison["Total_Equity_Original"]
)

print("\nFULL PERIOD COMPARISON")
print("Trading days:", len(comparison))

print(
    "Filtered strategy performed better:",
    (comparison["Difference"] > 0).sum(), "days"
)

print(
    "Original strategy performed better:",
    (comparison["Difference"] < 0).sum(), "days"
)

print(
    "Equal performance:",
    (comparison["Difference"] == 0).sum(), "days"
)

print(
    "Average daily equity advantage: ₹",
    round(comparison["Difference"].mean(), 2)
)

best = comparison.loc[comparison["Difference"].idxmax()]
worst = comparison.loc[comparison["Difference"].idxmin()]

print("\nLargest filtered advantage:")
print(best[["Date", "Difference"]])

print("\nLargest filtered disadvantage:")
print(worst[["Date", "Difference"]])

print("\nDAILY EQUITY COMPARISON")
print(comparison.tail(10).round(2).to_string(index=False))

plt.figure(figsize=(12, 6))

plt.plot(
    comparison["Date"],
    comparison["Total_Equity_Original"],
    label="Original Strategy B"
)

plt.plot(
    comparison["Date"],
    comparison["Total_Equity_Filtered"],
    label="Five-stock Filter"
)

plt.axhline(y=10000, linestyle="--", label="Initial Capital")

plt.title("Strategy B: Daily Equity Comparison")
plt.xlabel("Date")
plt.ylabel("Portfolio Value (₹)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
