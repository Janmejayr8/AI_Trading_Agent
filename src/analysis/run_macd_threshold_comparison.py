import walk_forward_macd_filter_experiment as experiment

THRESHOLDS = [0.3, 0.4, 0.5, 0.6]

market_data = experiment.load_stock_data()
index_df = experiment.load_index_data()

results = []

for threshold in THRESHOLDS:

    print(f"\nTesting MACD threshold: {threshold}%")

    experiment.MACD_SPREAD_THRESHOLD = threshold

    experiment.RESULT_DIR = (
        experiment.BASE_DIR
        / "backtest_results"
        / f"strategy_b_macd_{str(threshold).replace('.', '_')}"
    )

    portfolio = experiment.run_backtest(market_data, index_df)

    evaluation = experiment.evaluate_performance(
        portfolio, index_df
    )

    if evaluation is None:
        continue

    equity_df, trades_df, benchmark_return, outperformance = evaluation

    experiment.save_results(
        equity_df,
        trades_df,
        benchmark_return,
        outperformance
    )

    summary_path = experiment.RESULT_DIR / "summary.txt"

    print(summary_path.read_text())

print("\nTHRESHOLD COMPARISON COMPLETED")