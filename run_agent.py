#!/usr/bin/env python
"""Thin entry-point shim so the agent can be run from the project root:

    python run_agent.py signals
    python run_agent.py backtest --mode ranked
    python run_agent.py paper-trade
    python run_agent.py paper-loop

Equivalent to ``python -m trading_agent ...``.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from trading_agent.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
