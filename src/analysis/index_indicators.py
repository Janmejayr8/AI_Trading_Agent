
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = BASE_DIR / "data" / "nifty100_index.csv"

df = pd.read_csv(file_path)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

# 1. Calculate 50-day EMA
df["EMA_50"] = df["Close"].ewm(
    span=50,
    adjust=False
).mean()

# 2. Calculate EMA50 slope over 5 trading sessions (%)
df["EMA_50_Slope"] = (
    (df["EMA_50"] / df["EMA_50"].shift(5)) - 1
) * 100

# 3. Calculate True Range
previous_close = df["Close"].shift(1)

df["TR"] = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - previous_close).abs(),
    (df["Low"] - previous_close).abs()
], axis=1).max(axis=1)

# 4. Calculate ATR over 14 sessions
df["ATR_14"] = df["TR"].ewm(
    alpha=1/14,
    adjust=False,
    min_periods=14
).mean()

# 5. Classify market regime using EMA50 and its slope

def classify_market(row):

    if pd.isna(row["EMA_50_Slope"]):
        return "UNKNOWN"

    if row["Close"] > row["EMA_50"] and row["EMA_50_Slope"] > 0.10:
        return "BULLISH"

    elif row["Close"] < row["EMA_50"] and row["EMA_50_Slope"] < -0.10:
        return "BEARISH"

    else:
        return "SIDEWAYS"

df["Market_Regime"] = df.apply(classify_market, axis=1)

# 6. Existing market trend classification (unchanged)
df["Market_Trend"] = df.apply(
    lambda row: "BULLISH"
    if row["Close"] > row["EMA_50"]
    else "BEARISH",
    axis=1
)

# Save updated indicators
output_file = BASE_DIR / "data" / "nifty100_index_indicators.csv"

df.to_csv(output_file, index=False)

print("\nNIFTY 100 MARKET INDICATORS")
print("---------------------------")

print(df[[
    "Date",
    "Close",
    "EMA_50",
    "EMA_50_Slope",
    "ATR_14",
    "Market_Trend"
]].tail(10).to_string(index=False))

print("\nSaved:", output_file)

print("\nMARKET TREND DISTRIBUTION")
print("-------------------------")

print(df["Market_Trend"].value_counts())

print("\nMARKET REGIME DISTRIBUTION")
print("--------------------------")
print(df["Market_Regime"].value_counts())

# MARKET REGIME TRANSITION ANALYSIS

print("\nMARKET REGIME TRANSITIONS")
print("-------------------------")

df["Previous_Regime"] = df["Market_Regime"].shift(1)

transitions = df[
    df["Market_Regime"] != df["Previous_Regime"]
].copy()

print("Total regime changes:", len(transitions) - 1)

print("\nTransition dates:")
print(
    transitions[[
        "Date",
        "Previous_Regime",
        "Market_Regime"
    ]].to_string(index=False)
)
