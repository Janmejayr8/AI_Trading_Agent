
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"


def generate_signal(row):

    buy_conditions = (
        row["EMA_20"] > row["EMA_50"]
        and 50 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    )

    sell_conditions = (
        row["EMA_20"] < row["EMA_50"]
        and row["RSI_14"] < 50
        and row["MACD"] < row["MACD_Signal"]
        and row["Close"] < row["EMA_20"]
    )

    if buy_conditions:
        return "BUY"

    elif sell_conditions:
        return "SELL"

    else:
        return "HOLD"


results = []

for file in DATA_DIR.glob("*_indicators.csv"):

    df = pd.read_csv(file)

    if df.empty:
        continue

    latest = df.iloc[-1]

    signal = generate_signal(latest)

    results.append({
        "Stock": file.stem.replace("_indicators", ""),
        "Close": round(latest["Close"], 2),
        "RSI": round(latest["RSI_14"], 2),
        "EMA_20": round(latest["EMA_20"], 2),
        "EMA_50": round(latest["EMA_50"], 2),
        "Signal": signal
    })


signals_df = pd.DataFrame(results)

signals_df = signals_df.sort_values(
    by="Signal",
    key=lambda x: x.map({"BUY": 0, "HOLD": 1, "SELL": 2})
)

output_file = BASE_DIR / "data" / "trading_signals.csv"

signals_df.to_csv(output_file, index=False)

print("\nTrading signals generated!")
print(signals_df.to_string(index=False))

print("\nSignal summary:")
print(signals_df["Signal"].value_counts())
print("\nSaved to:", output_file)
