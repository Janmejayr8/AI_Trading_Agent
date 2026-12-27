"""SQLite persistence for the paper-trading agent's state.

Single-file database (default state/paper_portfolio.db) storing portfolio
state, every trade, daily equity snapshots, and agent run metadata
(so loop mode runs at most one cycle per trading day).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pandas as pd


class StateStore:
    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY, value TEXT);
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT, stock TEXT, action TEXT, price REAL,
                    quantity INTEGER, fees REAL, pnl REAL, reason TEXT,
                    entry_market_trend TEXT, entry_date TEXT);
                CREATE TABLE IF NOT EXISTS equity_log (
                    date TEXT PRIMARY KEY, cash REAL, equity REAL,
                    positions INTEGER);
                """
            )

    # ---- generic meta ----
    def get_meta(self, key: str, default=None):
        cur = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,))
        row = cur.fetchone()
        return row["value"] if row else default

    def set_meta(self, key: str, value: str) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, str(value)),
            )

    # ---- portfolio snapshot ----
    def save_portfolio(self, state: dict) -> None:
        self.set_meta("portfolio", json.dumps(state))

    def load_portfolio(self) -> dict | None:
        raw = self.get_meta("portfolio")
        return json.loads(raw) if raw else None

    # ---- append-only logs ----
    def append_trades(self, trades: list[dict]) -> None:
        if not trades:
            return
        with self.conn:
            self.conn.executemany(
                "INSERT INTO trades(date, stock, action, price, quantity, fees, "
                "pnl, reason, entry_market_trend, entry_date) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (
                        str(pd.Timestamp(t["Date"]).date()), t["Stock"], t["Action"],
                        float(t["Price"]), int(t["Quantity"]), float(t.get("Fees", 0.0)),
                        float(t.get("P&L", 0.0)), t.get("Reason", ""),
                        t.get("Entry_Market_Trend", ""),
                        str(pd.Timestamp(t["Entry_Date"]).date())
                        if t.get("Entry_Date") is not None else "",
                    )
                    for t in trades
                ],
            )

    def log_equity(self, date, cash: float, equity: float, positions: int) -> None:
        with self.conn:
            self.conn.execute(
                "INSERT INTO equity_log(date, cash, equity, positions) VALUES(?, ?, ?, ?) "
                "ON CONFLICT(date) DO UPDATE SET cash = excluded.cash, "
                "equity = excluded.equity, positions = excluded.positions",
                (str(pd.Timestamp(date).date()), float(cash), float(equity), int(positions)),
            )


    def commit_cycle(self, trades: list[dict], portfolio: dict,
                     date, cash: float, equity: float,
                     positions: int) -> bool:
        """Atomically persist a completed cycle exactly once per date."""
        date_str = str(pd.Timestamp(date).date())

        with self.conn:
            self.conn.execute("BEGIN IMMEDIATE")

            last_run = self.get_meta("last_run_date")
            if last_run is not None and date_str <= last_run:
                return False

            if trades:
                self.conn.executemany(
                    "INSERT INTO trades(date, stock, action, price, quantity, fees, "
                    "pnl, reason, entry_market_trend, entry_date) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [
                        (
                            str(pd.Timestamp(t["Date"]).date()), t["Stock"],
                            t["Action"], float(t["Price"]), int(t["Quantity"]),
                            float(t.get("Fees", 0.0)), float(t.get("P&L", 0.0)),
                            t.get("Reason", ""), t.get("Entry_Market_Trend", ""),
                            str(pd.Timestamp(t["Entry_Date"]).date())
                            if t.get("Entry_Date") is not None else "",
                        )
                        for t in trades
                    ],
                )

            self.set_meta("portfolio", json.dumps(portfolio))

            self.conn.execute(
                "INSERT INTO equity_log(date, cash, equity, positions) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(date) DO UPDATE SET cash=excluded.cash, "
                "equity=excluded.equity, positions=excluded.positions",
                (date_str, float(cash), float(equity), int(positions)),
            )

            self.set_meta("last_run_date", date_str)

        return True

    # ---- reporting ----
    def equity_dataframe(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM equity_log ORDER BY date", self.conn)

    def trades_dataframe(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM trades ORDER BY id", self.conn)

    def close(self) -> None:
        self.conn.close()
