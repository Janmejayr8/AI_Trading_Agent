"""Autonomous daily paper-trading agent.

One cycle (run after the close, on the latest completed daily bars):
  1. Load latest indicator data (optionally refresh from Yahoo first).
  2. Exits first: stop-loss / take-profit breaches and SELL signals on
     held stocks are sold at the latest close.
  3. Entries: ranked BUY candidates (respecting trend/regime mode,
     cooldown, max positions, kill switch) are bought at the latest close.
  4. Persist portfolio + trades + equity snapshot to SQLite.

This is PAPER trading against simulated fills -- no broker connection,
no real orders. Loop mode runs at most one cycle per trading day and
stops new entries entirely while a KILL_SWITCH file exists.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, time as dtime
from pathlib import Path

import pandas as pd

from . import regime as regime_mod
from .backtest import _entry_plan
from .config import Config
from .data import latest_date, load_index, load_processed, update_all_data, validate_data_freshness
from .ml_model import LogisticModel
from .portfolio import PaperBroker
from .state import StateStore
from .strategy import (candidate_features, generate_signal, generate_strict_signal,
                       is_bearish_candidate, rank_candidates)

log = logging.getLogger("trading_agent")


def setup_logging(config: Config) -> None:
    log_path = config.path(config.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
        force=True,
    )


def load_broker(config: Config, store: StateStore) -> PaperBroker:
    """Resume the paper portfolio from SQLite, or start fresh."""
    common = dict(
        stop_loss_pct=config.stop_loss_pct, take_profit_pct=config.take_profit_pct,
        transaction_cost=config.transaction_cost, max_positions=config.max_positions,
        cooldown_days=config.cooldown_days,
    )
    state = store.load_portfolio()
    if state is None:
        broker = PaperBroker(cash=config.initial_capital, **common)
        store.save_portfolio(broker.to_state())
        log.info("New paper portfolio started with Rs. %.2f", config.initial_capital)
        return broker
    broker = PaperBroker.from_state(state, **common)
    return broker


def latest_signals_table(market_data: dict[str, pd.DataFrame], index_df: pd.DataFrame,
                         config: Config, ml_model=None) -> pd.DataFrame:
    """Ranked signal snapshot on the latest available bar for every stock."""
    rows = []
    for ticker, df in market_data.items():
        df = df.sort_index()
        latest = df.iloc[-1]
        signal = generate_signal(latest)
        feats = candidate_features(latest)
        rows.append({
            "Ticker": ticker, "Date": df.index[-1].date(),
            "Close": round(float(latest["Close"]), 2),
            "RSI": round(float(latest["RSI_14"]), 1),
            "EMA_20": round(float(latest["EMA_20"]), 2),
            "EMA_50": round(float(latest["EMA_50"]), 2),
            "Signal": signal, **{k: round(v, 3) for k, v in feats.items()},
        })
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    buys = table[table["Signal"] == "BUY"].copy()
    if not buys.empty:
        ranked = rank_candidates([
            {"Ticker": r.Ticker, "EMA_Spread": r.EMA_Spread,
             "RSI_Strength": r.RSI_Strength, "MACD_Spread": r.MACD_Spread,
             "Relative_Strength": None}
            for r in buys.itertuples()
        ])
        score_map = dict(zip(ranked["Ticker"], ranked["Score"]))
        table["Rank_Score"] = table["Ticker"].map(score_map)
    else:
        table["Rank_Score"] = pd.NA
    order = {"BUY": 0, "HOLD": 1, "SELL": 2}
    table["_ord"] = table["Signal"].map(order)
    table = table.sort_values(["_ord", "Rank_Score", "Ticker"],
                              ascending=[True, False, True]).drop(columns="_ord")
    return table.reset_index(drop=True)


def run_daily_cycle(config: Config, store: StateStore | None = None,
                    market_data=None, index_df=None, ml_model=None,
                    update_data: bool | None = None) -> dict:
    """Execute one autonomous paper-trading cycle. Returns a report dict."""
    own_store = store is None
    store = store or StateStore(config.path(config.state_db))
    trades_before = 0
    try:
        if update_data is None:
            update_data = config.auto_update_data
        if market_data is None:



            if update_data:
                try:
                    update_report = update_all_data(config)

                    if not update_report.get("success", False):
                        raise RuntimeError(
                            f"Data refresh validation failed: {update_report}"
                        )

                except Exception as exc:
                    log.exception("Data update failed; aborting trading cycle.")
                    raise RuntimeError(
                        "Trading cycle aborted because market data update failed."
                    ) from exc

            market_data = load_processed(config.processed_path)
            index_df = load_index(config.index_indicators_path) if index_df is None else index_df

        if not market_data:
            raise FileNotFoundError("No stock indicator data found. Run update-data first.")

        if index_df is None or index_df.empty:
            raise RuntimeError(
                "Trading cycle aborted: market index data is missing."
            )

        is_fresh, stale_stocks = validate_data_freshness(
            market_data,
            index_df,
            max_lag_sessions=2,
        )

        if not is_fresh:
            raise RuntimeError(
                f"Trading cycle aborted: stale stock data detected: {stale_stocks}"
            )


        as_of = pd.Timestamp(index_df.index.max()).normalize()
        broker = load_broker(config, store)
        broker.trading_sessions = sorted(index_df.index.tolist()) if index_df is not None else []
        trades_before = len(broker.trades)

        trend = regime_mod.trend_before(index_df, as_of + pd.Timedelta(days=1)) \
            if index_df is not None else "UNKNOWN"
        reg = regime_mod.regime_before(index_df, as_of + pd.Timedelta(days=1)) \
            if index_df is not None else trend
        kill_switch = Path(config.path(config.kill_switch_file)).exists()

        latest_rows = {t: df.sort_index().iloc[-1] for t, df in market_data.items()
                       if df is not None and not df.empty}

        stale_positions = [
            ticker for ticker in broker.positions
            if ticker not in latest_rows
            or pd.Timestamp(market_data[ticker].index.max()).normalize() != as_of
        ]

        if stale_positions:
            raise RuntimeError(
                f"Trading cycle aborted: held positions lack data for "
                f"{as_of.date()}: {stale_positions}"
            )

        stale_positions = [
            ticker for ticker in broker.positions
            if ticker not in latest_rows
            or pd.Timestamp(market_data[ticker].index.max()).normalize() != as_of
        ]

        if stale_positions:
            raise RuntimeError(
                f"Trading cycle aborted: held positions lack data for "
                f"{as_of.date()}: {stale_positions}"
            )
        # ---- 1. exits (at latest close) ----
        exits = []
        for ticker in list(broker.positions):
            row = latest_rows.get(ticker)
            if row is None:
                continue
            pos = broker.positions[ticker]
            close = float(row["Close"])
            reason = None
            if close <= pos.stop_loss:
                reason = "Stop-loss (paper, at close)"
            elif close >= pos.take_profit:
                reason = "Take-profit (paper, at close)"
            elif generate_signal(row) == "SELL":
                reason = "Sell signal (paper, at close)"
            if reason and broker.sell(ticker, close, as_of, reason):
                exits.append(ticker)

        # ---- 2. entries (at latest close) ----
        entries = []
        plan = _entry_plan(config.strategy_mode, trend, reg)
        if plan is not None and not kill_switch:
            kind, mult = plan
            candidates = []
            for ticker, row in latest_rows.items():

                stock_date = pd.Timestamp(
                    market_data[ticker].index.max()
                ).normalize()

                if stock_date != as_of:
                    continue

                if ticker in broker.positions or ticker in exits:
                    continue
                if broker.is_in_cooldown(ticker, as_of):
                    continue
                if kind == "normal":
                    if generate_signal(row) != "BUY":
                        continue
                    rel = None
                else:
                    if generate_strict_signal(row) != "BUY":
                        continue
                    if config.strategy_mode == "strategy_b" and index_df is not None:
                        ok, rel = is_bearish_candidate(
                            market_data[ticker].sort_index(), index_df)
                        if not ok:
                            continue
                    else:
                        rel = None
                candidates.append({"Ticker": ticker, **candidate_features(row),
                                   "Relative_Strength": rel,
                                   "Price": float(row["Close"])})

            ranked = rank_candidates(candidates)
            if ml_model is not None and not ranked.empty:
                from .backtest import _blend_ml
                ranked = _blend_ml(ranked, config, ml_model, market_data=market_data,
                                   prev_rows=latest_rows,
                                   bullish=1.0 if trend == "BULLISH" else 0.0)
            base_risk = config.risk_per_trade if mult == 1.0 else config.bearish_risk_per_trade
            for _, cand in ranked.iterrows():
                if len(broker.positions) >= config.max_positions:
                    break
                if broker.buy(cand["Ticker"], float(cand["Price"]), as_of,
                              base_risk, trend=trend):
                    entries.append(cand["Ticker"])
        elif kill_switch:
            log.warning("KILL_SWITCH present: entries blocked, exits still processed.")


        # ---- 3. persist ----
        new_trades = broker.trades[trades_before:]
        closes = {t: float(r["Close"]) for t, r in latest_rows.items()}
        equity = broker.equity(closes)

        committed = store.commit_cycle(
            new_trades,
            broker.to_state(),
            as_of,
            broker.cash,
            equity,
            len(broker.positions),
        )

        if not committed:
            raise RuntimeError(
                f"Cycle for {as_of.date()} has already been completed."
            )



        report = {
            "as_of": str(as_of.date()), "trend": trend, "regime": reg,
            "kill_switch": kill_switch, "entries": entries, "exits": exits,
            "positions": sorted(broker.positions), "cash": round(broker.cash, 2),
            "equity": round(equity, 2),
            "return_pct": round((equity / config.initial_capital - 1) * 100, 2),
        }
        log.info("Cycle %s: trend=%s regime=%s entries=%s exits=%s equity=Rs. %.2f (%s%%)",
                 report["as_of"], trend, reg, entries, exits,
                 report["equity"], report["return_pct"])
        return report
    finally:
        if own_store:
            store.close()


def maybe_load_ml(config: Config) -> LogisticModel | None:
    if not config.use_ml_ranking:
        return None
    path = config.path(config.ml_model_file)
    if path.is_file():
        return LogisticModel.load(path)
    log.warning("ML ranking enabled but no model at %s; using rule ranking", path)
    return None


def run_loop(config: Config, store: StateStore | None = None) -> None:  # pragma: no cover
    """Poll until the configured local time on a weekday, run one cycle per
    trading day, repeat forever (Ctrl+C to stop). Intended for a home/VPS
    machine left running; the daily cycle itself is idempotent per date."""
    own_store = store is None
    store = store or StateStore(config.path(config.state_db))
    try:
        hour, minute = (int(x) for x in config.run_at.split(":"))
        log.info("Agent loop started (paper=%s, mode=%s, daily run at %s)",
                 config.paper_trading, config.strategy_mode, config.run_at)
        while True:
            now = datetime.now()
            due = now.weekday() < 5 and now.time() >= dtime(hour, minute)
            if due:
                # latest available bar date drives idempotency
                data = load_processed(config.processed_path)
                as_of = latest_date(data) if data else None
                last_run = store.get_meta("last_run_date")
                if as_of is not None and str(as_of.date()) != last_run:
                    try:
                        run_daily_cycle(config, store=store, ml_model=maybe_load_ml(config))
                    except Exception as exc:
                        log.exception("Daily cycle failed, will retry next poll: %s", exc)
            time.sleep(config.loop_poll_seconds)
    except KeyboardInterrupt:
        log.info("Agent loop stopped by user.")
    finally:
        if own_store:
            store.close()
