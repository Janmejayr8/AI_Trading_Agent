
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = BASE_DIR / "data" / "nifty100_index.csv"

df = pd.read_csv(file_path)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

# Calculate 50-day Exponential Moving Average
df["EMA_50"] = df["Close"].ewm(
    span=50,
    adjust=False
).mean()

# Determine market trend
df["Market_Trend"] = df.apply(
    lambda row: "BULLISH"
    if row["Close"] > row["EMA_50"]
    else "BEARISH",
    axis=1
)

output_file = BASE_DIR / "data" / "nifty100_index_indicators.csv"

df.to_csv(output_file, index=False)

print("\nNIFTY 100 MARKET TREND")
print("-------------------------")

print(df[[
    "Date",
    "Close",
    "EMA_50",
    "Market_Trend"
]].tail(10).to_string(index=False))

print("\nSaved:", output_file)


print("\nMARKET TREND DISTRIBUTION")
print("-------------------------")

print(df["Market_Trend"].value_counts())

print("\nTREND PERCENTAGES")

print(
    df["Market_Trend"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nBEARISH DATES")

print(
    df[df["Market_Trend"] == "BEARISH"][
        ["Date", "Close", "EMA_50"]
    ].head(15).to_string(index=False)
)
