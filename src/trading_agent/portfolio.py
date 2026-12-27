"""Paper portfolio / simulated broker.

Encapsulates position sizing, simulated fills (with transaction costs),
stop-loss / take-profit exits, and the post-stop-loss cooldown -- the same
rules the legacy backtest scripts implemented inline, made reusable
by both the backtester and the autonomous agent.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


@dataclass
class Position:
    ticker: str
    quantity: int
    entry_price: float
    stop_loss: float
    take_profit: float
    entry_date: pd.Timestamp
    entry_trend: str = "UNKNOWN"
    risk_per_trade: float = 0.005


@dataclass
class PaperBroker:
    cash: float
    stop_loss_pct: float = 0.02
    take_profit_pct: float = 0.04
    transaction_cost: float = 0.001
    max_positions: int = 5
    cooldown_days: int = 3
    positions: dict[str, Position] = field(default_factory=dict)
    trades: list[dict] = field(default_factory=list)
    # ticker -> date of last stop-loss exit (for cooldown)
    last_stop_date: dict[str, pd.Timestamp] = field(default_factory=dict)
    trading_sessions: list[pd.Timestamp] = field(default_factory=list)

    # ---------- sizing ----------
    def calculate_quantity(self, entry_price: float, risk_per_trade: float,
                           equity: float | None = None) -> int:
        if entry_price <= 0:
            return 0
        equity = self.cash if equity is None else equity
        risk_amount = equity * risk_per_trade
        stop_distance = entry_price * self.stop_loss_pct
        qty_by_risk = int(risk_amount / stop_distance) if stop_distance > 0 else 0
        qty_by_cash = int(self.cash / (entry_price * (1 + self.transaction_cost)))
        return max(0, min(qty_by_risk, qty_by_cash))

    # ---------- cooldown ----------
    def is_in_cooldown(self, ticker: str, date) -> bool:
        last = self.last_stop_date.get(ticker)
        if last is None or self.cooldown_days <= 0:
            return False
        date = pd.Timestamp(date)
        sessions = [d for d in self.trading_sessions if last < d < date]
        if sessions:
            passed = len(sessions)
        else:
            # Fallback when no session calendar was supplied: calendar days.
            passed = (date - last).days
            return passed < self.cooldown_days
        return passed < self.cooldown_days

    # ---------- orders ----------
    def buy(self, ticker: str, price: float, date, risk_per_trade: float,
            trend: str = "UNKNOWN", equity: float | None = None) -> bool:
        if ticker in self.positions or price <= 0:
            return False
        if len(self.positions) >= self.max_positions:
            return False
        qty = self.calculate_quantity(price, risk_per_trade, equity=equity)
        if qty <= 0:
            return False
        cost = qty * price
        fee = cost * self.transaction_cost
        if cost + fee > self.cash:
            return False
        date = pd.Timestamp(date)
        self.cash -= cost + fee
        self.positions[ticker] = Position(
            ticker=ticker, quantity=qty, entry_price=float(price),
            stop_loss=float(price) * (1 - self.stop_loss_pct),
            take_profit=float(price) * (1 + self.take_profit_pct),
            entry_date=date, entry_trend=trend, risk_per_trade=risk_per_trade,
        )
        self.trades.append({
            "Date": date, "Stock": ticker, "Action": "BUY", "Price": float(price),
            "Quantity": qty, "Fees": round(fee, 2), "P&L": 0.0,
            "Reason": "Strategy buy signal", "Entry_Market_Trend": trend,
        })
        return True

    def sell(self, ticker: str, price: float, date, reason: str) -> bool:
        pos = self.positions.get(ticker)
        if pos is None or price <= 0:
            return False
        date = pd.Timestamp(date)
        proceeds = pos.quantity * float(price)
        fee = proceeds * self.transaction_cost
        buy_cost = pos.quantity * pos.entry_price
        buy_fee = buy_cost * self.transaction_cost
        pnl = (proceeds - fee) - buy_cost - buy_fee
        self.cash += proceeds - fee
        self.trades.append({
            "Date": date, "Stock": ticker, "Action": "SELL", "Price": float(price),
            "Quantity": pos.quantity, "Fees": round(fee, 2), "P&L": round(pnl, 2),
            "Reason": reason, "Entry_Market_Trend": pos.entry_trend,
            "Entry_Date": pos.entry_date,
        })
        if "Stop-loss" in reason:
            self.last_stop_date[ticker] = date
        del self.positions[ticker]
        return True

    # ---------- exit checks ----------
    def check_price_exits(self, date, prices: dict[str, dict]) -> list[str]:
        """Stop/target exits for one session. ``prices`` maps ticker -> OHLC row.

        Priority (as in legacy scripts): gap stop, gap target, intraday stop
        (assumed first if both levels touched), intraday target.
        Returns tickers exited today.
        """
        exited = []
        for ticker in list(self.positions):
            row = prices.get(ticker)
            if row is None:
                continue
            pos = self.positions[ticker]
            open_, high, low = float(row["Open"]), float(row["High"]), float(row["Low"])
            exit_price, reason = None, None
            if open_ <= pos.stop_loss:
                exit_price, reason = open_, "Stop-loss gap"
            elif open_ >= pos.take_profit:
                exit_price, reason = open_, "Target gap"
            elif low <= pos.stop_loss:
                exit_price, reason = pos.stop_loss, "Stop-loss"
            elif high >= pos.take_profit:
                exit_price, reason = pos.take_profit, "Take-profit"
            if exit_price is not None and self.sell(ticker, exit_price, date, reason):
                exited.append(ticker)
        return exited

    def check_same_day_exit(self, ticker: str, row, date) -> bool:
        """Immediate stop/target check on the entry day's bar."""
        pos = self.positions.get(ticker)
        if pos is None:
            return False
        if float(row["Low"]) <= pos.stop_loss:
            return self.sell(ticker, pos.stop_loss, date, "Stop-loss")
        if float(row["High"]) >= pos.take_profit:
            return self.sell(ticker, pos.take_profit, date, "Take-profit")
        return False

    # ---------- valuation / reporting ----------
    def equity(self, close_prices: dict[str, float]) -> float:
        value = self.cash
        for ticker, pos in self.positions.items():
            price = close_prices.get(ticker)
            if price is not None:
                value += pos.quantity * float(price)
        return value

    def completed_pnl(self) -> list[float]:
        return [t["P&L"] for t in self.trades if t["Action"] == "SELL"]

    def to_state(self) -> dict:
        return {
            "cash": self.cash,
            "positions": {
                t: {
                    "quantity": p.quantity, "entry_price": p.entry_price,
                    "stop_loss": p.stop_loss, "take_profit": p.take_profit,
                    "entry_date": str(p.entry_date.date()),
                    "entry_trend": p.entry_trend, "risk_per_trade": p.risk_per_trade,
                }
                for t, p in self.positions.items()
            },
            "last_stop_date": {t: str(d.date()) for t, d in self.last_stop_date.items()},
        }

    @classmethod
    def from_state(cls, state: dict, **kwargs) -> "PaperBroker":
        broker = cls(cash=float(state.get("cash", kwargs.pop("cash", 0.0))), **kwargs)
        for ticker, p in state.get("positions", {}).items():
            broker.positions[ticker] = Position(
                ticker=ticker, quantity=int(p["quantity"]),
                entry_price=float(p["entry_price"]), stop_loss=float(p["stop_loss"]),
                take_profit=float(p["take_profit"]),
                entry_date=pd.Timestamp(p["entry_date"]),
                entry_trend=p.get("entry_trend", "UNKNOWN"),
                risk_per_trade=float(p.get("risk_per_trade", 0.005)),
            )
        broker.last_stop_date = {
            t: pd.Timestamp(d) for t, d in state.get("last_stop_date", {}).items()
        }
        return broker
