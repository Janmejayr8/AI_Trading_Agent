# AI Trading Agent — NIFTY 100 (Autonomous Paper Trading)

A daily, autonomous **paper-trading** agent for NIFTY 100 equities, built on
your existing research codebase (EMA/RSI/MACD signals, market-trend filter,
candidate ranking, Strategy B relative-strength entries).

> ⚠️ **Read this first:** this is a research + paper-trading system. No
> real-money broker is connected and no real orders are placed. Historically
> tested variants mostly **lost money** versus buy-and-hold (see Results).
> Do not trade real money with these rules without much more validation.
> Past backtest results do not guarantee future performance.

## What's new in this completion

Your `src/analysis/*` and `src/data_collection/*` research scripts are kept
unchanged. On top of them, a proper package was added:

```
src/trading_agent/
  config.py       defaults + config.json + env overrides
  indicators.py   EMA/RSI/MACD/ATR as pure functions
  regime.py       3-state market regime (BULLISH/BEARISH/SIDEWAYS) + legacy trend
  strategy.py     BUY/SELL/strict signals, relative strength, ranking
  ml_model.py     optional numpy logistic-regression ranker
  data.py         CSV loading + Yahoo Finance refresh (2y history)
  portfolio.py    paper broker: risk sizing, fees, stops/targets, cooldown
  backtest.py     causal backtester (yesterday's signal -> today's open fill)
  agent.py        autonomous daily cycle + loop (exits -> ranked entries)
  state.py        SQLite persistence (portfolio, trades, equity log)
  __main__.py     CLI

run_agent.py      entry point:  python run_agent.py <command>
app.py            Streamlit dashboard (read-only)
tests/            pytest suite (24 tests)
config.json       strategy/risk settings
```
## Installation

### Requirements
- Python 3.11 or newer
- Git

### Setup (Windows PowerShell)

```powershell
# Clone the repository
git clone -b strategy-b --single-branch https://github.com/Janmejayr8/AI_Trading_Agent.git
cd AI_Trading_Agent

# Create a virtual environment
py -m venv venv

# Install dependencies
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
```

After installation, follow the Quick Start commands below.

## Quick start

```powershell
# 1. Download/refresh all NIFTY 100 data (100 tickers + index, ~2 min)
.\venv\Scripts\python.exe run_agent.py update-data

# 2. See today's ranked signals
.\venv\Scripts\python.exe run_agent.py signals

# 3. Backtest (3 modes)
.\venv\Scripts\python.exe run_agent.py backtest --mode ranked
.\venv\Scripts\python.exe run_agent.py backtest --mode strategy_b
.\venv\Scripts\python.exe run_agent.py backtest --mode regime

# 4. Run one autonomous paper-trading cycle (refreshes data, manages
#    exits, buys top-ranked candidates at the close, saves state)
.\venv\Scripts\python.exe run_agent.py paper-trade
.\venv\Scripts\python.exe run_agent.py status

# 5. Dashboard
.\venv\Scripts\python.exe -m streamlit run app.py

# 6. Tests
.\venv\Scripts\python.exe -m pytest -v
```

### Autonomous mode

```powershell
.\venv\Scripts\python.exe run_agent.py paper-loop
```

Runs one cycle per trading day at the `run_at` time in `config.json`
(default 15:45 local, after the NSE close), polling every 5 minutes.
State persists in `state/paper_portfolio.db`, so restarts resume safely.
Create an empty file `state/KILL_SWITCH` to block all new entries
(exits still run); delete it to resume. Logs go to `logs/agent.log`.

## Strategy modes

| Mode | Entries | Risk/trade |
|---|---|---|
| `ranked` (default) | BUY signal only when NIFTY trend bullish; top-5 ranked by EMA spread + RSI + MACD spread | 0.5% |
| `strategy_b` | As ranked in bullish markets; strict signal (RSI 55–70) + positive 20-day relative strength in bearish markets | 0.5% / 0.25% |
| `regime` | Normal entries in BULLISH regime, strict entries in SIDEWAYS, none in BEARISH | 0.5% / 0.25% |

Common rules (from your legacy scripts): stop-loss −2%, take-profit +4%,
0.1% transaction cost per side, max 5 positions, fills at next open
(backtest) or latest close (paper agent). `config.json` also offers
`cooldown_days` (sessions blocked after a stop-loss; default 0 = legacy
ranked behaviour, set 3 for your Strategy B cooldown experiment) and
`same_day_exit_check` (default off = legacy ranked; on = Strategy B
experiment's entry-day stop/target check).

## Results and Strategy Validation

Initial capital: Rs. 10,000.

### Full-period package backtests

Historical results from the December 8, 2026 data snapshot:

| Mode | Return | Trades | Win rate | Max drawdown |
|---|---:|---:|---:|---:|
| Ranked | -14.32% | 417 | 35.3% | -20.3% |
| Strategy B | +1.15% | 603 | 40.1% | -14.5% |
| Regime | -12.50% | 473 | 37.4% | -17.2% |

Benchmark return: NIFTY 100 +4.77%.

### Strategy B fixed out-of-sample experiment

Test period: August 3 – November 27, 2026 (80 trading sessions).

| Metric | Original Strategy B | MACD filter 0.6% |
|---|---:|---:|
| Portfolio return | -1.16% | +0.45% |
| NIFTY 100 return | +3.83% | +3.83% |
| Relative performance | -4.99 pp | -3.38 pp |
| Exits | 89 | 52 |
| Win rate | 35.96% | 42.31% |
| Maximum drawdown | -5.23% | -4.44% |
| Profit factor | 0.96 | 1.10 |

The MACD experiment filters candidates using the normalized MACD-to-signal spread. A 0.6% threshold produced the strongest result among the tested thresholds (0.3%, 0.4%, 0.5%, 0.6%).

**Important validation caveat:** This test period was reused during strategy experimentation and threshold selection. These results are exploratory, not independent proof of profitability. The MACD-filtered strategy also underperformed the NIFTY 100 benchmark.

### Machine learning experiment

The optional logistic-regression ranker achieved an AUC of 0.508 on its held-out evaluation. It did not demonstrate a useful predictive edge and remains disabled by default.

### Current conclusion

The project has a working research and paper-trading infrastructure, but no strategy has demonstrated independently validated profitability. Further testing, realistic transaction costs, out-of-sample validation, and extended paper trading are required before considering live deployment.

## Limitations & next steps

- All full-period modes underperform buy-and-hold; treat this as a
  research/paper system, not a money-maker yet.
- Survivorship bias (today's NIFTY 100 constituents used historically),
  one market regime sample, daily-bar fills approximating real execution.
- To go further: walk-forward parameter search, richer features
  (sentiment/fundamentals), realistic charges/slippage per broker,
  and only then a live-broker adapter behind the existing
  `PaperBroker` interface (`buy`/`sell`/`check_price_exits`).
- Legacy scripts in `src/analysis/` still contain experiments; note
  `walk_forward_strategy_b.py` has a stray `from turtle import position`
  import (harmless here because tkinter exists, but it shadows nothing
  useful) — left untouched so your prior results stay reproducible.

## Safety defaults

- Paper trading only (`paper_trading: true`); the agent refuses to run
  cycles if that is set false — real-money execution is not implemented.
- No secrets needed for paper mode. `.env.example` documents reserved
  variables for a future broker integration; never commit a real `.env`.
