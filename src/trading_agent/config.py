"""Central configuration.

Values come from (lowest to highest priority):
  1. built-in defaults below
  2. ``config.json`` in the project root (optional)
  3. environment variables (``TRADING_*`` prefix, see .env.example)

No third-party YAML/dotenv dependency is required for the core agent.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Config:
    # --- paths (resolved relative to project root) ---
    data_dir: str = "data"
    processed_dir: str = "data/processed"
    historical_dir: str = "data/historical"
    index_file: str = "data/nifty100_index.csv"
    index_indicators_file: str = "data/nifty100_index_indicators.csv"
    tickers_file: str = "data/nifty100_tickers.csv"
    results_dir: str = "backtest_results"
    state_db: str = "state/paper_portfolio.db"
    log_file: str = "logs/agent.log"
    kill_switch_file: str = "state/KILL_SWITCH"

    # --- strategy / risk (defaults match the legacy backtests) ---
    strategy_mode: str = "ranked"  # ranked | strategy_b | regime
    initial_capital: float = 10000.0
    risk_per_trade: float = 0.005        # 0.5% of equity risked per trade
    bearish_risk_per_trade: float = 0.0025
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    transaction_cost: float = 0.001      # 0.1% per side (as in legacy tests)
    max_positions: int = 5
    cooldown_days: int = 0               # sessions blocked after a stop-loss (0 = legacy ranked behaviour; set 3 for the Strategy B cooldown experiment)
    same_day_exit_check: bool = False    # check stop/target on the entry day's bar (OFF matches legacy ranked; ON matches Strategy B experiment)
    regime_slope_threshold: float = 0.10  # % EMA50 slope over 5 sessions

    # --- ML ranker (optional, off by default to reproduce legacy results) ---
    use_ml_ranking: bool = False
    ml_model_file: str = "models/ml_ranker.npz"
    ml_blend_weight: float = 0.3         # weight of ML probability in score

    # --- agent behaviour ---
    paper_trading: bool = True           # hard default: never trade real money here
    auto_update_data: bool = True
    download_period: str = "2y"
    loop_poll_seconds: int = 300
    run_at: str = "15:45"                # local time for the daily cycle in loop mode

    def path(self, value: str) -> Path:
        p = Path(value)
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def processed_path(self) -> Path:
        return self.path(self.processed_dir)

    @property
    def index_indicators_path(self) -> Path:
        return self.path(self.index_indicators_file)

    @classmethod
    def load(cls, config_file: str | Path | None = None) -> "Config":
        cfg = cls()
        cfg_file = Path(config_file) if config_file else PROJECT_ROOT / "config.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            known = {f.name for f in fields(cls)}
            for key, value in data.items():
                if key in known:
                    setattr(cfg, key, value)
        # environment overrides
        env_map = {
            "TRADING_STRATEGY_MODE": ("strategy_mode", str),
            "TRADING_INITIAL_CAPITAL": ("initial_capital", float),
            "TRADING_RUN_AT": ("run_at", str),
        }
        for env_name, (attr, cast) in env_map.items():
            if env_name in os.environ:
                setattr(cfg, attr, cast(os.environ[env_name]))
        cfg.paper_trading = _env_bool("TRADING_PAPER", cfg.paper_trading)
        cfg.use_ml_ranking = _env_bool("TRADING_USE_ML", cfg.use_ml_ranking)
        if cfg.strategy_mode not in {"ranked", "strategy_b", "regime"}:
            raise ValueError(f"Unknown strategy_mode: {cfg.strategy_mode!r}")
        return cfg
