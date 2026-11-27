
import yfinance as yf
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Download NIFTY 100 historical data
print("Downloading NIFTY 100 data...")

df = yf.download(
    "^CNX100",
    period="1y",
    interval="1d",
    auto_adjust=True,
    progress=False
)

if df.empty:
    raise ValueError("Download failed! No data received.")

# Handle Yahoo Finance's multi-level columns
if isinstance(df.columns, __import__("pandas").MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Prepare dataset
df = df.reset_index()

df = df[["Date", "Open", "High", "Low", "Close"]]

# Save CSV
output_file = BASE_DIR / "data" / "nifty100_index.csv"

df.to_csv(output_file, index=False)

print("\nDownload successful!")
print("Records:", len(df))
print("Saved to:", output_file)
print("\nLatest records:")
print(df.tail())
