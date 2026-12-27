"""Data access and Yahoo Finance refresh.

Reads the project's existing CSV layout:
  data/historical/<TICKER>.csv          raw OHLCV (yfinance, .NS suffix stripped)
  data/processed/<TICKER>_indicators.csv OHLCV + indicators
  data/nifty100_index.csv               ^CNX100 OHLC
  data/nifty100_index_indicators.csv    index + regime/trend columns
  data/nifty100_tickers.csv             Yahoo_Ticker column
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd

from .config import Config
from .indicators import add_indicators, clean_stock_data
from .regime import add_market_regime

log = logging.getLogger(__name__)


def tickers_from_processed(processed_dir: Path) -> list[str]:
    return sorted(p.stem.replace("_indicators", "") for p in processed_dir.glob("*_indicators.csv"))


def load_processed(processed_dir: Path, min_rows: int = 60) -> dict[str, pd.DataFrame]:
    """Load all *_indicators.csv files, keyed by ticker, indexed by Date."""
    data: dict[str, pd.DataFrame] = {}
    for path in sorted(processed_dir.glob("*_indicators.csv")):
        try:
            df = pd.read_csv(path, parse_dates=["Date"])
        except Exception as exc:  # corrupt/partial file: skip, don't die
            log.warning("Skipping %s: %s", path.name, exc)
            continue
        df = df.sort_values("Date")
        if len(df) < min_rows:
            continue
        ticker = path.stem.replace("_indicators", "")
        data[ticker] = df.set_index("Date").sort_index()
    return data


def load_index(index_indicators_path: Path) -> pd.DataFrame:
    df = pd.read_csv(index_indicators_path, parse_dates=["Date"])
    df = df.sort_values("Date").set_index("Date").sort_index()
    if "Market_Regime" not in df.columns or "EMA_50_Slope" not in df.columns:
        df = add_market_regime(df.reset_index()).set_index("Date").sort_index()
    return df


def latest_date(market_data: dict[str, pd.DataFrame]) -> pd.Timestamp | None:
    dates = [df.index.max() for df in market_data.values() if not df.empty]
    return max(dates) if dates else None


def validate_data_freshness(
    market_data: dict[str, pd.DataFrame],
    index_df: pd.DataFrame,
    max_lag_sessions: int = 2,
) -> tuple[bool, dict[str, int]]:
    """Check whether stock data is within the allowed lag of index data."""

    if index_df is None or index_df.empty:
        return False, {}

    index_dates = pd.DatetimeIndex(
        pd.to_datetime(index_df.index)
    ).normalize().unique().sort_values()

    if len(index_dates) == 0:
        return False, {}

    latest_index_date = index_dates[-1]
    stale_stocks = {}

    for ticker, df in market_data.items():
        if df is None or df.empty:
            stale_stocks[ticker] = max_lag_sessions + 1
            continue

        stock_date = pd.Timestamp(df.index.max()).normalize()

        if stock_date > latest_index_date:
            stale_stocks[ticker] = max_lag_sessions + 1
            continue

        lag = int((index_dates > stock_date).sum())

        if lag > max_lag_sessions:
            stale_stocks[ticker] = lag

    return len(stale_stocks) == 0, stale_stocks

# ----------------------------------------------------------------------
# yfinance refresh (used by the autonomous agent; failures fall back to
# whatever is already on disk)
# ----------------------------------------------------------------------

def _download(ticker: str, period: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, period=period, interval="1d",
                     progress=False, auto_adjust=True)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df.reset_index()


def validate_ohlc(df: pd.DataFrame) -> bool:
    """Return True only when downloaded OHLC data is usable."""
    required = ["Date", "Open", "High", "Low", "Close"]

    if df.empty or not all(col in df.columns for col in required):
        return False

    data = df[required].copy()
    data["Date"] = pd.to_datetime(data["Date"], errors="coerce")

    for col in ["Open", "High", "Low", "Close"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    if data[required].isna().any().any():
        return False

    if data["Date"].duplicated().any():
        return False

    if (data[["Open", "High", "Low", "Close"]] <= 0).any().any():
        return False

    if (data["High"] < data[["Open", "Low", "Close"]].max(axis=1)).any():
        return False

    if (data["Low"] > data[["Open", "High", "Close"]].min(axis=1)).any():
        return False

    return True

def update_all_data(config: Config, sleep_seconds: float = 0.2) -> dict:
    """Download fresh history for every NIFTY 100 ticker + the index and
    regenerate processed indicator files. Returns a small report dict."""
    report = {"downloaded": 0, "failed": 0, "index_updated": False}
    processed_dir = config.path(config.processed_dir)
    historical_dir = config.path(config.historical_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    historical_dir.mkdir(parents=True, exist_ok=True)


    # --- index ---
    try:
        idx = _download("^CNX100", config.download_period)

        if validate_ohlc(idx):
            idx = idx[["Date", "Open", "High", "Low", "Close"]]
            idx.to_csv(config.path(config.index_file), index=False)
            add_market_regime(idx).to_csv(
                config.path(config.index_indicators_file), index=False
            )
            report["index_updated"] = True
        else:
            log.error("Index download returned invalid OHLC data")

    except Exception as exc:
        log.warning("Index download failed (%s); keeping existing index data", exc)


    # --- stocks ---

    tickers_file = config.path(config.tickers_file)

    try:
        if not tickers_file.is_file():
            raise FileNotFoundError(f"Ticker file not found: {tickers_file}")

        frame = pd.read_csv(tickers_file)

        if "Yahoo_Ticker" not in frame.columns:
            raise ValueError("Ticker file is missing the Yahoo_Ticker column")

        yahoo_tickers = (
            frame["Yahoo_Ticker"]
            .dropna()
            .astype(str)
            .str.strip()
        )

        yahoo_tickers = sorted({
            ticker for ticker in yahoo_tickers
            if ticker and ticker.lower() != "nan"
        })

        if len(yahoo_tickers) != 100:
            raise ValueError(
                f"Expected 100 unique tickers, found {len(yahoo_tickers)}"
            )

    except Exception as exc:
        log.error("Invalid ticker list; aborting data refresh: %s", exc)
        report["expected"] = 100
        report["minimum_required"] = 90
        report["success"] = False
        return report


    for yahoo_ticker in yahoo_tickers:
        symbol = yahoo_ticker.replace(".NS", "")
        try:
            raw = _download(yahoo_ticker, config.download_period)

            if not validate_ohlc(raw):
                report["failed"] += 1
                log.warning(
                    "Invalid OHLC data for %s; keeping existing files",
                    yahoo_ticker
                )
                continue

            try:
                raw = clean_stock_data(raw)
            except ValueError as exc:
                report["failed"] += 1
                log.warning(
                    "Invalid stock data for %s: %s; keeping existing files",
                    yahoo_ticker,
                    exc
                )
                continue

            if len(raw) < 60:
                report["failed"] += 1
                log.warning(
                    "Insufficient valid history for %s; keeping existing files",
                    yahoo_ticker
                )
                continue

            raw.to_csv(historical_dir / f"{symbol}.csv", index=False)

            add_indicators(raw).to_csv(
                processed_dir / f"{symbol}_indicators.csv",
                index=False
            )

            report["downloaded"] += 1

        except Exception as exc:
            report["failed"] += 1
            log.warning(
                "Download failed for %s: %s",
                yahoo_ticker,
                exc
            )

        if sleep_seconds:
            time.sleep(sleep_seconds)

    report["expected"] = len(yahoo_tickers)
    report["minimum_required"] = min(90, len(yahoo_tickers))
    report["success"] = (
        report["index_updated"]
        and report["downloaded"] >= report["minimum_required"]
    )
    return report
