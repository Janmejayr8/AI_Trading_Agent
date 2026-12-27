import sys
import tempfile
import unittest
from unittest.mock import patch
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from trading_agent.agent import run_daily_cycle
from trading_agent.backtest import run_backtest
from trading_agent.config import Config
from trading_agent.indicators import add_indicators
from trading_agent.ml_model import train_logistic
from trading_agent.portfolio import PaperBroker
from trading_agent.regime import add_market_regime
from trading_agent.state import StateStore
from trading_agent.data import validate_ohlc, update_all_data, validate_data_freshness

try:
    from tests.test_core import synthetic_ohlc
except ImportError:  # when discovered with tests/ as the top-level dir
    from test_core import synthetic_ohlc  # type: ignore


def indexed(frame, with_indicators=True):
    df = add_indicators(frame) if with_indicators else frame.copy()
    return df.set_index("Date").sort_index()


def make_index(n=150):
    idx = add_market_regime(synthetic_ohlc(n=n, seed=7, trend=0.0008, start=24000.0))
    return idx.set_index("Date").sort_index()


class TestPortfolio(unittest.TestCase):
    def test_risk_sizing(self):
        broker = PaperBroker(cash=10000.0)
        self.assertEqual(broker.calculate_quantity(100.0, 0.005), 25)

    def test_validate_ohlc_accepts_valid_data(self):
        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2),
            "Open": [100, 105],
            "High": [110, 112],
            "Low": [98, 103],
            "Close": [108, 110],
        })
        self.assertTrue(validate_ohlc(data))

    def test_validate_ohlc_rejects_invalid_prices(self):
        data = pd.DataFrame({
            "Date": pd.date_range("2026-01-01", periods=2),
            "Open": [100, 105],
            "High": [95, 112],
            "Low": [98, 103],
            "Close": [108, 110],
        })
        self.assertFalse(validate_ohlc(data))

    def test_buy_sell_pnl_with_fees(self):
        broker = PaperBroker(cash=10000.0)
        day = pd.Timestamp("2025-02-03")
        self.assertTrue(broker.buy("AAA", 100.0, day, 0.005))
        self.assertEqual(broker.positions["AAA"].quantity, 25)
        self.assertTrue(broker.sell("AAA", 110.0, day, "Take-profit"))
        pnl = broker.completed_pnl()[0]
        expected = 25 * 10 - 25 * 100 * 0.001 - 25 * 110 * 0.001
        self.assertAlmostEqual(pnl, expected, places=2)

    def test_stop_exit_and_cooldown(self):
        broker = PaperBroker(cash=10000.0, cooldown_days=3)
        sessions = pd.bdate_range("2025-02-03", periods=10)
        broker.trading_sessions = list(sessions)
        broker.buy("AAA", 100.0, sessions[0], 0.005)
        row = {"Open": 99.0, "High": 100.0, "Low": 97.0, "Close": 98.0}  # stop 98
        exited = broker.check_price_exits(sessions[1], {"AAA": row})
        self.assertEqual(exited, ["AAA"])
        self.assertTrue(broker.is_in_cooldown("AAA", sessions[2]))
        self.assertFalse(broker.is_in_cooldown("AAA", sessions[9]))


class TestBacktestAndAgent(unittest.TestCase):
    def setUp(self):
        self.market_data = {
            "AAA": indexed(synthetic_ohlc(n=150, seed=1, trend=0.0012)),
            "BBB": indexed(synthetic_ohlc(n=150, seed=2, trend=0.0005, start=200.0)),
        }
        self.index_df = make_index()
        self.cfg = Config()

    def test_backtest_runs_and_is_causal_shape(self):
        result = run_backtest(self.market_data, self.index_df, self.cfg)
        self.assertFalse(result.equity_df.empty)
        self.assertIn("total_return_pct", result.summary)
        self.assertLessEqual(result.summary["open_positions"], self.cfg.max_positions)

    def test_backtest_all_modes(self):
        for mode in ["ranked", "strategy_b", "regime"]:
            cfg = replace(self.cfg, strategy_mode=mode)
            result = run_backtest(self.market_data, self.index_df, cfg)
            self.assertEqual(result.summary["mode"], mode)


    def test_agent_cycle_persists_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state" / "paper.db"
            store = StateStore(db)
            try:
                cfg = replace(self.cfg, auto_update_data=False)

                report = run_daily_cycle(
                    cfg,
                    store=store,
                    market_data=self.market_data,
                    index_df=self.index_df,
                    update_data=False,
                )

                self.assertIn("equity", report)

                # Capture persisted state after the first cycle.
                equity_before = store.equity_dataframe()
                trades_before = store.conn.execute(
                    "SELECT COUNT(*) FROM trades"
                ).fetchone()[0]
                portfolio_before = store.load_portfolio()

                self.assertEqual(len(equity_before), 1)

                # A second cycle for the same date must be rejected.
                with self.assertRaisesRegex(RuntimeError, "already been completed"):
                    run_daily_cycle(
                        cfg,
                        store=store,
                        market_data=self.market_data,
                        index_df=self.index_df,
                        update_data=False,
                    )

                # Confirm that nothing was persisted a second time.
                equity_after = store.equity_dataframe()
                trades_after = store.conn.execute(
                    "SELECT COUNT(*) FROM trades"
                ).fetchone()[0]
                portfolio_after = store.load_portfolio()

                self.assertEqual(len(equity_after), len(equity_before))
                self.assertEqual(trades_after, trades_before)
                self.assertEqual(portfolio_after, portfolio_before)

            finally:
                store.close()


    def test_failed_data_update_aborts_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state" / "paper.db"
            store = StateStore(db)
            try:
                cfg = replace(self.cfg, auto_update_data=True)

                with patch(
                    "trading_agent.agent.update_all_data",
                    side_effect=OSError("Simulated download failure"),
                ):
                    with self.assertRaisesRegex(
                        RuntimeError, "market data update failed"
                    ):
                        run_daily_cycle(
                            cfg,
                            store=store,
                            market_data=None,
                            update_data=True,
                        )

                # Failed update must not persist trading activity.
                self.assertTrue(store.trades_dataframe().empty)
                self.assertTrue(store.equity_dataframe().empty)
                self.assertIsNone(store.load_portfolio())
                self.assertIsNone(store.get_meta("last_run_date"))

            finally:
                store.close()


    def test_stale_data_aborts_agent_cycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state" / "paper.db"
            store = StateStore(db)

            try:
                cfg = replace(self.cfg, auto_update_data=False)

                # Make AAA three index sessions stale.
                stale_data = {
                    ticker: df.copy()
                    for ticker, df in self.market_data.items()
                }

                latest_index_date = self.index_df.index.max()
                stale_date = self.index_df.index[-4]

                stale_data["AAA"] = stale_data["AAA"].loc[
                    stale_data["AAA"].index <= stale_date
                ]

                with self.assertRaisesRegex(
                    RuntimeError, "stale stock data detected"
                ):
                    run_daily_cycle(
                        cfg,
                        store=store,
                        market_data=stale_data,
                        index_df=self.index_df,
                        update_data=False,
                    )

                # No trading state should be persisted.
                self.assertTrue(store.trades_dataframe().empty)
                self.assertTrue(store.equity_dataframe().empty)
                self.assertIsNone(store.load_portfolio())
                self.assertIsNone(store.get_meta("last_run_date"))

            finally:
                store.close()

    def test_stale_stock_is_excluded_from_new_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "state" / "paper.db"
            store = StateStore(db)

            try:
                cfg = replace(
                    self.cfg,
                    auto_update_data=False,
                    strategy_mode="ranked",
                )

                test_data = {
                    ticker: df.copy()
                    for ticker, df in self.market_data.items()
                }

                # Make AAA one index session stale.
                test_data["AAA"] = test_data["AAA"].iloc[:-1].copy()

                valid, stale = validate_data_freshness(
                    test_data, self.index_df
                )
                self.assertTrue(valid)
                self.assertEqual(stale, {})

                captured_candidates = []

                def capture_rank(candidates):
                    captured_candidates.extend(
                        item["Ticker"] for item in candidates
                    )
                    return pd.DataFrame()

                with patch(
                    "trading_agent.agent._entry_plan",
                    return_value=("normal", 1.0),
                ), patch(
                    "trading_agent.agent.generate_signal",
                    return_value="BUY",
                ), patch(
                    "trading_agent.agent.rank_candidates",
                    side_effect=capture_rank,
                ):
                    run_daily_cycle(
                        cfg,
                        store=store,
                        market_data=test_data,
                        index_df=self.index_df,
                        update_data=False,
                    )

                self.assertIn("BBB", captured_candidates)
                self.assertNotIn("AAA", captured_candidates)

            finally:
                store.close()


class TestDataRefresh(unittest.TestCase):

    def run_refresh(self, successful_stocks, index_success=True):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            cfg = replace(
                Config(),
                processed_dir=str(root / "processed"),
                historical_dir=str(root / "historical"),
                tickers_file=str(root / "tickers.csv"),
                index_file=str(root / "index.csv"),
                index_indicators_file=str(root / "index_indicators.csv"),
            )

            tickers = [f"T{i:03d}.NS" for i in range(100)]
            pd.DataFrame({"Yahoo_Ticker": tickers}).to_csv(
                cfg.path(cfg.tickers_file), index=False
            )

            valid_data = synthetic_ohlc(
                n=70, seed=12, trend=0.001, start=100.0
            )

            stock_count = 0

            def mock_download(ticker, period):
                nonlocal stock_count

                if ticker == "^CNX100":
                    return valid_data.copy() if index_success else pd.DataFrame()

                stock_count += 1
                if stock_count <= successful_stocks:
                    return valid_data.copy()

                return pd.DataFrame()

            with patch(
                "trading_agent.data._download",
                side_effect=mock_download,
            ):
                return update_all_data(cfg, sleep_seconds=0)

    def test_refresh_fails_when_index_download_fails(self):
        report = self.run_refresh(100, index_success=False)

        self.assertFalse(report["success"])
        self.assertFalse(report["index_updated"])

    def test_refresh_fails_with_only_89_stocks(self):
        report = self.run_refresh(89)

        self.assertEqual(report["downloaded"], 89)
        self.assertEqual(report["minimum_required"], 90)
        self.assertFalse(report["success"])

    def test_refresh_succeeds_with_90_stocks(self):
        report = self.run_refresh(90)

        self.assertEqual(report["downloaded"], 90)
        self.assertEqual(report["minimum_required"], 90)
        self.assertTrue(report["index_updated"])
        self.assertTrue(report["success"])

    def test_freshness_accepts_current_data(self):
        dates = pd.bdate_range("2026-12-14", periods=5)
        index_df = pd.DataFrame({"Close": range(100, 105)}, index=dates)

        market_data = {
            "RELIANCE": pd.DataFrame({"Close": [100]}, index=[dates[-1]])
        }

        valid, stale = validate_data_freshness(market_data, index_df)

        self.assertTrue(valid)
        self.assertEqual(stale, {})

    def test_freshness_accepts_one_session_lag(self):
        dates = pd.bdate_range("2026-12-14", periods=5)
        index_df = pd.DataFrame({"Close": range(100, 105)}, index=dates)

        market_data = {
            "INFY": pd.DataFrame({"Close": [100]}, index=[dates[-2]])
        }

        valid, stale = validate_data_freshness(market_data, index_df)

        self.assertTrue(valid)
        self.assertEqual(stale, {})

    def test_freshness_rejects_three_session_lag(self):
        dates = pd.bdate_range("2026-12-14", periods=5)
        index_df = pd.DataFrame({"Close": range(100, 105)}, index=dates)
        market_data = {
            "TCS": pd.DataFrame({"Close": [100]}, index=[dates[-4]])
        }

        valid, stale = validate_data_freshness(market_data, index_df)

        self.assertFalse(valid)
        self.assertEqual(stale, {"TCS": 3})

if __name__ == "__main__":
    unittest.main()
