"""Autonomous (paper-trading) AI trading agent for NIFTY 100 equities.

Rule-based signal engine (EMA / RSI / MACD) with candidate ranking,
an optional numpy logistic-regression ML ranker, a walk-forward-safe
backtester, and a stateful daily paper-trading agent loop.

Paper trading only by default -- no real-money broker is wired in.
See README.md.
"""

__version__ = "1.0.0"
__all__ = ["__version__"]
