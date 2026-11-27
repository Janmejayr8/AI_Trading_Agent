
from pathlib import Path
import pandas as pd

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Input and output files
INPUT_FILE = BASE_DIR / "data" / "nifty100_stocks.csv"
OUTPUT_FILE = BASE_DIR / "data" / "nifty100_tickers.csv"

try:
    df = pd.read_csv(INPUT_FILE)

    # Clean column names
    df.columns = df.columns.str.strip()

    # Find the Symbol column
    symbol_column = next(
        (col for col in df.columns if col.lower() == "symbol"),
        None
    )

    if symbol_column is None:
        print("Symbol column not found.")
        print("Available columns:", df.columns.tolist())
    else:
        df = df.dropna(subset=[symbol_column]).copy()

        df["Yahoo_Ticker"] = (
            df[symbol_column].astype(str).str.strip() + ".NS"
        )

        df.to_csv(OUTPUT_FILE, index=False)

        print("Stock list processed successfully!")
        print("Total stocks:", len(df))
        print(df[["Yahoo_Ticker"]].head(10))

except Exception as e:
    print("Error:", e)
