
from pathlib import Path
import pandas as pd
from src.trading_agent.indicators import clean_stock_data

BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_DIR = BASE_DIR / "data" / "historical"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def calculate_indicators(df):

    df["Date"] = pd.to_datetime(df["Date"])

    # EMA
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    # RSI
    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    rs = avg_gain / avg_loss
    df["RSI_14"] = 100 - (100 / (1 + rs))

    # MACD
    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(
        span=9, adjust=False
    ).mean()

    # ATR
    previous_close = df["Close"].shift(1)

    tr = pd.concat([
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ], axis=1).max(axis=1)

    df["ATR_14"] = tr.ewm(
        alpha=1/14, min_periods=14, adjust=False
    ).mean()

    return df


files = list(INPUT_DIR.glob("*.csv"))

successful = 0
failed = 0

for file in files:

    try:
        df = pd.read_csv(file)
        df = clean_stock_data(df)

        if len(df) < 60:
            raise ValueError("Insufficient valid history after cleaning")

        df = calculate_indicators(df)

        output_file = OUTPUT_DIR / f"{file.stem}_indicators.csv"

        df.to_csv(output_file, index=False)

        successful += 1
        print(f"Processed: {file.stem}")

    except Exception as e:
        failed += 1
        print(f"Failed: {file.stem} - {e}")

print("\nProcessing completed!")
print("Successful:", successful)
print("Failed:", failed)
