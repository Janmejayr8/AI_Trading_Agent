
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "historical" / "RELIANCE.csv"
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "RELIANCE_indicators.csv"

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

# Convert date column
df["Date"] = pd.to_datetime(df["Date"])

# EMA
df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

# RSI
delta = df["Close"].diff()

gain = delta.clip(lower=0)
loss = -delta.clip(upper=0)

avg_gain = gain.ewm(alpha=1/14, min_periods=14, adjust=False).mean()
avg_loss = loss.ewm(alpha=1/14, min_periods=14, adjust=False).mean()

rs = avg_gain / avg_loss
df["RSI_14"] = 100 - (100 / (1 + rs))

# MACD
ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
ema_26 = df["Close"].ewm(span=26, adjust=False).mean()

df["MACD"] = ema_12 - ema_26
df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

# ATR
previous_close = df["Close"].shift(1)

tr = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - previous_close).abs(),
    (df["Low"] - previous_close).abs()
], axis=1).max(axis=1)

df["ATR_14"] = tr.ewm(
    alpha=1/14,
    min_periods=14,
    adjust=False
).mean()

df.to_csv(OUTPUT_FILE, index=False)

print("Technical indicators calculated!")
print(df.tail(5).to_string(index=False))
print("\nSaved to:", OUTPUT_FILE)
