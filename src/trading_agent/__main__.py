"""Command-line interface.

Usage (from the project root):
    python run_agent.py signals
    python run_agent.py backtest --mode ranked --capital 10000
    python run_agent.py backtest --mode strategy_b --start 2026-08-01
    python run_agent.py update-data
    python run_agent.py paper-trade            # one autonomous daily cycle
    python run_agent.py paper-loop             # run daily at config run_at
    python run_agent.py status                 # paper portfolio status
    python run_agent.py train-ml               # train the ML ranker
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace

import pandas as pd

from .agent import (latest_signals_table, maybe_load_ml, run_daily_cycle,
                    run_loop, setup_logging)
from .backtest import run_backtest_from_disk
from .config import Config
from .data import load_index, load_processed, update_all_data
from .ml_model import build_training_set, train_and_evaluate
from .state import StateStore


def _config(args) -> Config:
    cfg = Config.load(getattr(args, "config", None))
    overrides = {}
    if getattr(args, "mode", None):
        overrides["strategy_mode"] = args.mode
    if getattr(args, "capital", None):
        overrides["initial_capital"] = float(args.capital)
    if getattr(args, "use_ml", False):
        overrides["use_ml_ranking"] = True
    return replace(cfg, **overrides) if overrides else cfg


def cmd_signals(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    market_data = load_processed(cfg.processed_path)
    if not market_data:
        print("No indicator data found. Run: python run_agent.py update-data")
        return 1
    index_df = load_index(cfg.index_indicators_path)
    table = latest_signals_table(market_data, index_df, cfg)
    buys = table[table["Signal"] == "BUY"]
    print(f"\nLatest signals ({len(table)} stocks, market trend/regime from index file)")
    print(f"BUY candidates: {len(buys)}  (top ranked first, mode={cfg.strategy_mode})")
    print(buys.head(25).to_string(index=False) if not buys.empty else "  (none today)")
    print("\nSummary:", table["Signal"].value_counts().to_dict())
    return 0


def cmd_backtest(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    ml_model = maybe_load_ml(cfg)
    result, out_dir = run_backtest_from_disk(
        cfg, start=args.start, end=args.end,
        out_name=args.out or f"{cfg.strategy_mode}_agent", ml_model=ml_model)
    s = result.summary
    print(f"\nBACKTEST ({s['mode']})  {s['start']} -> {s['end']}")
    print(f"Final value : Rs. {s['final_value']:,.2f}  ({s['total_return_pct']:.2f}%)")
    print(f"Trades      : {s['completed_trades']}  win rate {s['win_rate_pct']:.2f}%")
    print(f"Max drawdown: {s['max_drawdown_pct']:.2f}%")
    if s["benchmark_return_pct"] is not None:
        print(f"Benchmark   : {s['benchmark_return_pct']:.2f}% (NIFTY 100 buy & hold)")
    print(f"Saved to    : {out_dir}")
    return 0



def cmd_update_data(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    print("Downloading latest NIFTY 100 data from Yahoo Finance ...")

    report = update_all_data(cfg)

    print(
        f"Downloaded: {report['downloaded']} | "
        f"Failed: {report['failed']} | "
        f"Index updated: {report['index_updated']}"
    )

    if not report.get("success", False):
        print("ERROR: Data refresh validation failed. Do not start trading.")
        return 1

    print("Data refresh successful.")
    return 0



def cmd_paper_trade(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    if not cfg.paper_trading:
        print("ERROR: paper_trading is disabled in config; refusing to run.")
        return 1
    report = run_daily_cycle(cfg, ml_model=maybe_load_ml(cfg),
                             update_data=not args.no_update)
    print(f"\nPaper-trading cycle as of {report['as_of']} "
          f"(trend={report['trend']}, regime={report['regime']})")
    print(f"Entries: {report['entries'] or '-'}")
    print(f"Exits  : {report['exits'] or '-'}")
    print(f"Positions: {report['positions'] or '-'}")
    print(f"Cash Rs. {report['cash']:,.2f} | Equity Rs. {report['equity']:,.2f} "
          f"({report['return_pct']:+.2f}%)")
    return 0


def cmd_paper_loop(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    if not cfg.paper_trading:
        print("ERROR: paper_trading is disabled in config; refusing to run.")
        return 1
    run_loop(cfg)
    return 0


def cmd_status(args) -> int:
    cfg = _config(args)
    store = StateStore(cfg.path(cfg.state_db))
    try:
        state = store.load_portfolio()
        if state is None:
            print("No paper portfolio yet. Run: python run_agent.py paper-trade")
            return 0
        print(f"\nPAPER PORTFOLIO (mode={cfg.strategy_mode})")
        print(f"Cash     : Rs. {state['cash']:,.2f}")
        print(f"Positions: {len(state.get('positions', {}))}")
        for ticker, p in state.get("positions", {}).items():
            print(f"  {ticker:<12} qty={p['quantity']:<5} entry Rs. {p['entry_price']:.2f} "
                  f"stop Rs. {p['stop_loss']:.2f} target Rs. {p['take_profit']:.2f}")
        equity = store.equity_dataframe()
        if not equity.empty:
            last = equity.iloc[-1]
            print(f"\nLast equity ({last['date']}): Rs. {last['equity']:,.2f}")
        trades = store.trades_dataframe()
        print(f"Total paper trades recorded: {len(trades)}")
        print(f"Last cycle date: {store.get_meta('last_run_date', '-')}")
    finally:
        store.close()
    return 0


def cmd_train_ml(args) -> int:
    cfg = _config(args)
    setup_logging(cfg)
    market_data = load_processed(cfg.processed_path)
    index_df = load_index(cfg.index_indicators_path)
    dataset = build_training_set(market_data, index_df)
    print(f"Training samples: {len(dataset)}")
    result = train_and_evaluate(dataset)
    if not result.get("ok"):
        print(f"ML training skipped: {result.get('reason')}")
        return 1
    model = result.pop("model")
    out = cfg.path(cfg.ml_model_file)
    model.save(out)
    print(f"Test accuracy : {result['test_accuracy']:.3f} "
          f"(base rate {result['test_base_rate']:.3f})")
    print(f"Test AUC      : {result['test_auc']:.3f}")
    print(f"Model saved to: {out}")
    print("Enable it with: python run_agent.py backtest --use-ml")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="trading_agent",
                                description="Autonomous paper trading agent (NIFTY 100)")
    p.add_argument("--config", default=None, help="path to config.json")
    sub = p.add_subparsers(dest="command", required=True)

    def add_common(sp):
        sp.add_argument("--mode", choices=["ranked", "strategy_b", "regime"], default=None)
        sp.add_argument("--capital", type=float, default=None)

    sp = sub.add_parser("signals", help="latest ranked signals")
    add_common(sp); sp.set_defaults(func=cmd_signals)

    sp = sub.add_parser("backtest", help="run the backtester")
    add_common(sp)
    sp.add_argument("--start", default=None)
    sp.add_argument("--end", default=None)
    sp.add_argument("--out", default=None, help="results subfolder name")
    sp.add_argument("--use-ml", action="store_true", help="blend in the ML ranker")
    sp.set_defaults(func=cmd_backtest)

    sp = sub.add_parser("update-data", help="download fresh data from Yahoo Finance")
    add_common(sp); sp.set_defaults(func=cmd_update_data)

    sp = sub.add_parser("paper-trade", help="run one autonomous paper-trading cycle")
    add_common(sp)
    sp.add_argument("--no-update", action="store_true", help="skip data download")
    sp.add_argument("--use-ml", action="store_true")
    sp.set_defaults(func=cmd_paper_trade)

    sp = sub.add_parser("paper-loop", help="run daily automatically at the configured time")
    add_common(sp); sp.set_defaults(func=cmd_paper_loop)

    sp = sub.add_parser("status", help="show paper portfolio status")
    add_common(sp); sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("train-ml", help="train the optional ML ranker")
    add_common(sp); sp.set_defaults(func=cmd_train_ml)
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
