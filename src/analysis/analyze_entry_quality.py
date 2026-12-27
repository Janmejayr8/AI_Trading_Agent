import ast
import csv

path = "backtest_results/strategy_b_cooldown_3days/portfolio_trades.csv"

trades = []

with open(path, newline="", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row["Action"] != "SELL":
            continue

        try:
            ind = ast.literal_eval(row["Entry_Indicators"])
            close = float(ind["Close"])

            trades.append({
                "trend": row["Entry_Market_Trend"],
                "win": float(row["P&L"]) > 0,
                "macd_diff": (
                    float(ind["MACD"]) -
                    float(ind["MACD_Signal"])
                ) / close * 100,
                "ema_gap": (
                    float(ind["EMA_20"]) -
                    float(ind["EMA_50"])
                ) / close * 100,
            })
        except (ValueError, SyntaxError, TypeError, KeyError):
            continue

for trend in ["BULLISH", "BEARISH"]:
    subset = [t for t in trades if t["trend"] == trend]

    print(f"\n===== {trend} =====")

    for field, thresholds in [
        ("macd_diff", [0.3, 0.4, 0.5, 0.6, 0.7]),
        ("ema_gap", [1.0, 1.2, 1.4, 1.6, 1.8, 2.0]),
    ]:
        print(f"\n{field}")

        for threshold in thresholds:
            selected = [t for t in subset if t[field] >= threshold]

            if not selected:
                continue

            wins = sum(t["win"] for t in selected)
            losses = len(selected) - wins
            win_rate = wins / len(selected) * 100

            print(
                f">= {threshold:.1f}% | "
                f"Trades: {len(selected)} | "
                f"Wins: {wins} | "
                f"Losses: {losses} | "
                f"Win rate: {win_rate:.1f}%"
            )