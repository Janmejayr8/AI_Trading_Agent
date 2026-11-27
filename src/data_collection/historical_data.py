
from pathlib import Path
import pandas as pd
import yfinance as yf
import time

BASE_DIR = Path(__file__).resolve().parents[2]

TICKER_FILE = BASE_DIR / "data" / "nifty100_tickers.csv"
OUTPUT_DIR = BASE_DIR / "data" / "historical"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

stocks = pd.read_csv(TICKER_FILE)

for ticker in stocks["Yahoo_Ticker"]:
    try:
        print(f"Downloading {ticker}...")

        data = yf.download(
            ticker,
            period="1y",
            interval="1d",
            progress=False,
            auto_adjust=True
        )

        if data.empty:
            print(f"No data available for {ticker}")
            continue

        # Flatten columns if yfinance returns MultiIndex columns
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        output_file = OUTPUT_DIR / f"{ticker.replace('.NS', '')}.csv"
        data.to_csv(output_file)

        print(f"Saved: {output_file.name}")

        time.sleep(1)

    except Exception as e:
        print(f"Failed: {ticker} - {e}")

print("Historical data download completed!")
