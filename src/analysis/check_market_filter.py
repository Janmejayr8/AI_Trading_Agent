
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

# Load executed trades
trades = pd.read_csv(
    BASE_DIR / "data" / "portfolio_trades.csv"
)

# Load NIFTY 100 trend data
index_df = pd.read_csv(
    BASE_DIR / "data" / "nifty100_index_indicators.csv"
)

trades["Date"] = pd.to_datetime(trades["Date"])
index_df["Date"] = pd.to_datetime(index_df["Date"])

index_df = index_df.sort_values("Date")

# Check market trend on the previous available index date
def get_previous_trend(date):

    previous = index_df[index_df["Date"] < date]

    if previous.empty:
        return "UNKNOWN"

    return previous.iloc[-1]["Market_Trend"]


# Keep only BUY trades
buys = trades[trades["Action"] == "BUY"].copy()

buys["Market_Trend"] = buys["Date"].apply(
    get_previous_trend
)

print("\nACTUAL BUY TRADES BY MARKET TREND")
print("----------------------------------")

print(buys["Market_Trend"].value_counts())

print("\nBUY TRADE DETAILS")

print(
    buys[
        ["Date", "Stock", "Price", "Market_Trend"]
    ].to_string(index=False)
)

print("\nTOTAL BUY TRADES:", len(buys))

print(
    "BUY TRADES DURING BEARISH MARKET:",
    (buys["Market_Trend"] == "BEARISH").sum()
)
