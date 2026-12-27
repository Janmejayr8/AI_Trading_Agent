"""Walk-forward-safe backtesting engine.

Daily loop, strictly causal (no lookahead):
  1. Price exits (stop/target) using today's OHLC for open positions.
  2. SELL-signal exits: yesterday's signal, executed at today's Open.
  3. Entries: yesterday's BUY signal(s), ranked, executed at today's Open,
     subject to market trend/regime, cooldown, max positions and risk sizing.
  4. Mark-to-market equity at today's Close.

Same rules/costs as the legacy scripts, without their debug prints.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from . import regime as regime_mod
from .config import Config
from .data import load_index, load_processed
from .portfolio import PaperBroker
from .strategy import (candidate_features, generate_signal, generate_strict_signal,
                       is_bearish_candidate, rank_candidates)


@dataclass
class BacktestResult:
    equity_df: pd.DataFrame
    trades_df: pd.DataFrame
    summary: dict
    broker: PaperBroker = field(repr=False, default=None)


def _entry_plan(mode: str, trend: str, reg: str) -> tuple[str, float] | None:
    """Return (signal_kind, risk_multiplier) allowed in this market state.

    signal_kind: 'normal' | 'strict' ; None -> no entries today.
    """
    if mode == "ranked":
        return ("normal", 1.0) if trend == "BULLISH" else None
    if mode == "strategy_b":
        if trend == "BULLISH":
            return ("normal", 1.0)
        return ("strict", 0.5)  # risk scaled by caller via bearish risk
    if mode == "regime":
        if reg == "BULLISH":
            return ("normal", 1.0)
        if reg == "SIDEWAYS":
            return ("strict", 0.5)
        return None
    raise ValueError(f"Unknown mode {mode!r}")


def run_backtest(market_data: dict[str, pd.DataFrame], index_df: pd.DataFrame,
                 config: Config, start=None, end=None,
                 ml_model=None) -> BacktestResult:
    cfg = config
    broker = PaperBroker(
        cash=cfg.initial_capital, stop_loss_pct=cfg.stop_loss_pct,
        take_profit_pct=cfg.take_profit_pct, transaction_cost=cfg.transaction_cost,
        max_positions=cfg.max_positions, cooldown_days=cfg.cooldown_days,
    )

    # Pre-compute signals per ticker
    sig_data: dict[str, pd.DataFrame] = {}
    for ticker, df in market_data.items():
        d = df.copy()
        if "Signal" not in d.columns:
            d["Signal"] = [generate_signal(r) for _, r in d.iterrows()]
        sig_data[ticker] = d

    all_dates = sorted(set().union(*(set(df.index) for df in sig_data.values())))
    if start is not None:
        all_dates = [d for d in all_dates if d >= pd.Timestamp(start)]
    if end is not None:
        all_dates = [d for d in all_dates if d <= pd.Timestamp(end)]
    if not all_dates:
        raise ValueError("No trading dates in the requested range.")
    broker.trading_sessions = all_dates

    equity_rows = []
    for date in all_dates:
        # --- today's rows per ticker ---
        today_rows, prev_rows = {}, {}
        for ticker, df in sig_data.items():
            if date in df.index:
                today_rows[ticker] = df.loc[date]
            prev = df[df.index < date]
            if not prev.empty:
                prev_rows[ticker] = prev.iloc[-1]

        # 1. price exits
        exited = set(broker.check_price_exits(date, today_rows))

        # 2. sell-signal exits (previous day's signal at today's open)
        for ticker in list(broker.positions):
            if ticker in exited or ticker not in today_rows or ticker not in prev_rows:
                continue
            if prev_rows[ticker]["Signal"] == "SELL":
                if broker.sell(ticker, float(today_rows[ticker]["Open"]), date, "Sell signal"):
                    exited.add(ticker)

        # 3. entries
        trend = regime_mod.trend_before(index_df, date)
        reg = regime_mod.regime_before(index_df, date)
        plan = _entry_plan(cfg.strategy_mode, trend, reg)
        if plan is not None:
            kind, mult = plan
            candidates = []
            for ticker, prow in prev_rows.items():
                if ticker in broker.positions or ticker in exited:
                    continue
                if ticker not in today_rows:
                    continue
                if broker.is_in_cooldown(ticker, date):
                    continue
                if kind == "normal":
                    if generate_signal(prow) != "BUY":
                        continue
                    rel_strength = None
                else:  # strict
                    if generate_strict_signal(prow) != "BUY":
                        continue
                    if cfg.strategy_mode == "strategy_b":
                        ok, rel_strength = is_bearish_candidate(
                            sig_data[ticker], index_df, before_date=date)
                        if not ok:
                            continue
                    else:
                        rel_strength = None
                cand = {"Ticker": ticker, **candidate_features(prow),
                        "Relative_Strength": rel_strength,
                        "Price": float(today_rows[ticker]["Open"])}
                candidates.append(cand)

            ranked = rank_candidates(candidates)
            if ml_model is not None and not ranked.empty:
                ranked = _blend_ml(ranked, cfg, ml_model, market_data=sig_data,
                                   prev_rows=prev_rows,
                                   bullish=1.0 if trend == "BULLISH" else 0.0)
            base_risk = cfg.risk_per_trade if mult == 1.0 else cfg.bearish_risk_per_trade
            for _, cand in ranked.iterrows():
                if len(broker.positions) >= cfg.max_positions:
                    break
                ticker = cand["Ticker"]
                price = float(cand["Price"])
                if price <= 0 or pd.isna(price):
                    continue
                # Sizing uses current cash (as the legacy scripts did).
                if broker.buy(ticker, price, date, base_risk, trend=trend):
                    if cfg.same_day_exit_check and broker.check_same_day_exit(
                            ticker, today_rows[ticker], date):
                        exited.add(ticker)

        # 4. mark to market
        closes = {t: float(r["Close"]) for t, r in today_rows.items()}
        equity_rows.append({
            "Date": date, "Cash": broker.cash,
            "Stock_Value": broker.equity(closes) - broker.cash,
            "Total_Equity": broker.equity(closes),
            "Market_Trend": trend, "Market_Regime": reg,
        })

    equity_df = pd.DataFrame(equity_rows)
    trades_df = pd.DataFrame(broker.trades)
    summary = summarize(equity_df, trades_df, broker, cfg, index_df, all_dates)
    return BacktestResult(equity_df, trades_df, summary, broker)


def _blend_ml(ranked: pd.DataFrame, cfg: Config, ml_model,
              market_data=None, prev_rows=None, bullish: float = 1.0) -> pd.DataFrame:
    """Blend rule score with ML probability, computing each candidate's real
    feature vector from its indicator history when available."""
    from .ml_model import FEATURES, row_features
    import numpy as np

    probs = []
    for _, cand in ranked.iterrows():
        feats = None
        if market_data is not None and prev_rows is not None and cand["Ticker"] in prev_rows:
            df = market_data[cand["Ticker"]]
            prev_date = prev_rows[cand["Ticker"]].name
            if prev_date in df.index:
                feats = row_features(df, int(df.index.get_loc(prev_date)), bullish)
        if feats is None:  # fallback: ranking columns only
            feats = {
                "ema_spread_pct": cand["EMA_Spread"], "rsi": cand["RSI_Strength"],
                "macd_spread_pct": cand["MACD_Spread"], "atr_pct": 0.0,
                "ret_5_pct": 0.0, "ret_20_pct": 0.0, "close_vs_ema20_pct": 0.0,
                "bullish_market": bullish,
            }
        vector = np.array([[feats[f] for f in FEATURES]], dtype=float)
        probs.append(float(ml_model.predict_proba(vector)[0]))
    ranked = ranked.copy()
    ranked["ML_Prob"] = probs
    w = cfg.ml_blend_weight
    ranked["Score"] = (1 - w) * ranked["Score"] + w * ranked["ML_Prob"]
    return ranked.sort_values(["Score", "Ticker"], ascending=[False, True]).reset_index(drop=True)


def summarize(equity_df, trades_df, broker, cfg, index_df, dates) -> dict:
    final = float(equity_df["Total_Equity"].iloc[-1]) if not equity_df.empty else cfg.initial_capital
    total_return = (final / cfg.initial_capital - 1) * 100
    peak = equity_df["Total_Equity"].cummax().clip(lower=cfg.initial_capital)
    max_dd = float(((equity_df["Total_Equity"] / peak) - 1).min() * 100) if not equity_df.empty else 0.0
    sells = trades_df[trades_df["Action"] == "SELL"] if not trades_df.empty else trades_df
    completed = len(sells)
    winning = int((sells["P&L"] > 0).sum()) if completed else 0
    win_rate = winning / completed * 100 if completed else 0.0

    # Buy-and-hold benchmark over the same window (first/last index closes)
    bench_return = None
    window = index_df[(index_df.index >= dates[0]) & (index_df.index <= dates[-1])]
    if len(window) >= 2:
        bench_return = float((window["Close"].iloc[-1] / window["Close"].iloc[0] - 1) * 100)

    return {
        "initial_capital": cfg.initial_capital, "final_value": round(final, 2),
        "total_return_pct": round(total_return, 2), "completed_trades": completed,
        "winning_trades": winning, "losing_trades": completed - winning,
        "win_rate_pct": round(win_rate, 2), "max_drawdown_pct": round(max_dd, 2),
        "open_positions": len(broker.positions), "remaining_cash": round(broker.cash, 2),
        "benchmark_return_pct": round(bench_return, 2) if bench_return is not None else None,
        "start": str(pd.Timestamp(dates[0]).date()), "end": str(pd.Timestamp(dates[-1]).date()),
        "mode": cfg.strategy_mode,
    }


def save_result(result: BacktestResult, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    result.equity_df.to_csv(out_dir / "portfolio_equity.csv", index=False)
    result.trades_df.to_csv(out_dir / "portfolio_trades.csv", index=False)
    s = result.summary
    lines = [
        f"BACKTEST RESULTS ({s['mode']})",
        "=" * 36,
        f"Period: {s['start']} to {s['end']}",
        f"Initial Capital: Rs. {s['initial_capital']:.2f}",
        f"Final Portfolio: Rs. {s['final_value']:.2f}",
        f"Total Return: {s['total_return_pct']:.2f}%",
        f"Completed Trades: {s['completed_trades']}",
        f"Winning Trades: {s['winning_trades']}",
        f"Losing Trades: {s['losing_trades']}",
        f"Win Rate: {s['win_rate_pct']:.2f}%",
        f"Maximum Drawdown: {s['max_drawdown_pct']:.2f}%",
        f"Open Positions: {s['open_positions']}",
        f"Remaining Cash: Rs. {s['remaining_cash']:.2f}",
    ]
    if s["benchmark_return_pct"] is not None:
        lines.append(f"Benchmark (NIFTY 100 buy & hold): {s['benchmark_return_pct']:.2f}%")
    (out_dir / "summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_dir


def run_backtest_from_disk(config: Config, start=None, end=None, out_name: str | None = None,
                           ml_model=None) -> tuple[BacktestResult, Path]:
    market_data = load_processed(config.processed_path)
    if not market_data:
        raise FileNotFoundError(
            f"No *_indicators.csv files in {config.processed_path}. "
            "Run `python run_agent.py update-data` first.")
    index_df = load_index(config.index_indicators_path)
    result = run_backtest(market_data, index_df, config, start=start, end=end, ml_model=ml_model)
    out_dir = config.path(config.results_dir) / (out_name or f"{config.strategy_mode}_agent")
    save_result(result, out_dir)
    return result, out_dir
