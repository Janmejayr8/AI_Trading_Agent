
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

INITIAL_CAPITAL = 10000

# Load backtest dates
equity = pd.read_csv(DATA_DIR / "portfolio_equity.csv")
equity["Date"] = pd.to_datetime(equity["Date"])

start_date = equity["Date"].min()
end_date = equity["Date"].max()

# Load NIFTY 100 index data
index_df = pd.read_csv(DATA_DIR / "nifty100_index.csv")
index_df["Date"] = pd.to_datetime(index_df["Date"])

# Match the backtest period
index_df = index_df[
    (index_df["Date"] >= start_date) &
    (index_df["Date"] <= end_date)
].sort_values("Date")

first_close = index_df.iloc[0]["Close"]
last_close = index_df.iloc[-1]["Close"]

# Calculate buy-and-hold return
benchmark_return = (
    (last_close / first_close) - 1
) * 100

benchmark_value = INITIAL_CAPITAL * (
    last_close / first_close
)

print("\nNIFTY 100 BENCHMARK")
print("-------------------")
print("Start date:", index_df.iloc[0]["Date"].date())
print("End date:", index_df.iloc[-1]["Date"].date())
print(f"Starting index: {first_close:.2f}")
print(f"Ending index: {last_close:.2f}")
print(f"Final value: ₹{benchmark_value:.2f}")
print(f"Total return: {benchmark_return:.2f}%")
