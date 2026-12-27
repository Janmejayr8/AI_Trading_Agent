#!/usr/bin/env python
"""Streamlit dashboard for the AI trading agent.

Run:  streamlit run app.py
Shows: paper-portfolio status, latest ranked signals, backtest equity
curves, and the legacy experiment summaries. Read-only -- it never
places trades.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd
import streamlit as st

from trading_agent.agent import latest_signals_table
from trading_agent.config import Config
from trading_agent.data import load_index, load_processed
from trading_agent.state import StateStore

st.set_page_config(page_title="AI Trading Agent", layout="wide")
cfg = Config.load()
st.title("AI Trading Agent — Paper Trading Dashboard")
st.caption(f"Strategy mode: **{cfg.strategy_mode}** · Universe: NIFTY 100 · "
           "Paper trading only (simulated fills, no broker).")

market_data = load_processed(cfg.processed_path)
if not market_data:
    st.error("No indicator data found in data/processed. Run: python run_agent.py update-data")
    st.stop()

index_df = load_index(cfg.index_indicators_path)
tab_overview, tab_signals, tab_paper, tab_backtests = st.tabs(
    ["Overview", "Today's Signals", "Paper Portfolio", "Backtests"]
)

# ---------------- Overview ----------------
with tab_overview:
    as_of = max(df.index.max() for df in market_data.values())
    latest_idx = index_df.iloc[-1] if not index_df.empty else None
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Latest data", str(as_of.date()))
    c2.metric("Stocks loaded", len(market_data))
    if latest_idx is not None:
        c3.metric("Market regime", str(latest_idx.get("Market_Regime", "-")))
        c4.metric("Market trend", str(latest_idx.get("Market_Trend", "-")))
    st.subheader("Paper portfolio equity")
    store = StateStore(cfg.path(cfg.state_db))
    try:
        equity = store.equity_dataframe()
        if not equity.empty:
            st.line_chart(equity.set_index("date")["equity"])
            last = equity.iloc[-1]
            st.write(f"Cash Rs. {last['cash']:,.2f} · Equity Rs. {last['equity']:,.2f} · "
                     f"Open positions: {int(last['positions'])}")
        else:
            st.info("No paper-trading cycles yet. Run: python run_agent.py paper-trade")
    finally:
        store.close()

# ---------------- Signals ----------------
with tab_signals:
    table = latest_signals_table(market_data, index_df, cfg)
    buys = table[table["Signal"] == "BUY"]
    st.subheader(f"BUY candidates ({len(buys)}) — ranked")
    if not buys.empty:
        st.dataframe(buys.head(25), use_container_width=True)
    else:
        st.info("No BUY signals on the latest bar.")
    st.subheader("All signals")
    st.dataframe(table, use_container_width=True)

# ---------------- Paper portfolio ----------------
with tab_paper:
    store = StateStore(cfg.path(cfg.state_db))
    try:
        state = store.load_portfolio()
        if state is None:
            st.info("No paper portfolio yet. Run: python run_agent.py paper-trade")
        else:
            st.metric("Cash", f"Rs. {state['cash']:,.2f}")
            positions = state.get("positions", {})
            if positions:
                st.dataframe(pd.DataFrame(positions).T, use_container_width=True)
            else:
                st.write("No open positions.")
            trades = store.trades_dataframe()
            if not trades.empty:
                st.subheader("Paper trade history")
                st.dataframe(trades, use_container_width=True)
    finally:
        store.close()

# ---------------- Backtests ----------------
with tab_backtests:
    results_dir = cfg.path(cfg.results_dir)
    equity_files = sorted(results_dir.glob("*/portfolio_equity.csv"))
    if not equity_files:
        st.info("No backtest results yet. Run: python run_agent.py backtest")
    for eq_file in equity_files:
        name = eq_file.parent.name
        with st.expander(f"📈 {name}", expanded=False):
            try:
                eq = pd.read_csv(eq_file, parse_dates=["Date"])
                value_col = next((c for c in ["Total_Equity", "Portfolio_Value"]
                                  if c in eq.columns), None)
                if value_col:
                    st.line_chart(eq.set_index("Date")[value_col])
                summary_file = eq_file.parent / "summary.txt"
                if summary_file.is_file():
                    st.text(summary_file.read_text(encoding="utf-8", errors="ignore"))
            except Exception as exc:
                st.warning(f"Could not load {name}: {exc}")
