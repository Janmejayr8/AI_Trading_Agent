
from pathlib import Path
import pandas as pd

# =====================================
# 1. CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "processed"

INITIAL_CAPITAL = 10000
RISK_PER_TRADE = 0.005

STOP_LOSS = 0.02
TAKE_PROFIT = 0.04

TRANSACTION_COST = 0.001
MAX_POSITIONS = 5


# =====================================
# 2. LOAD NIFTY 100 MARKET DATA
# =====================================

index_file = BASE_DIR / "data" / "nifty100_index_indicators.csv"

index_df = pd.read_csv(index_file)

index_df["Date"] = pd.to_datetime(index_df["Date"])

index_df = index_df.set_index("Date").sort_index()


def get_market_trend(date):

    previous_dates = index_df.index[index_df.index < date]

    if len(previous_dates) == 0:
        return "UNKNOWN"

    previous_date = previous_dates[-1]

    return index_df.loc[previous_date, "Market_Trend"]


# =====================================
# 3. GENERATE STOCK SIGNALS
# =====================================

def generate_signal(row):

    buy = (
        row["EMA_20"] > row["EMA_50"]
        and 50 < row["RSI_14"] < 70
        and row["MACD"] > row["MACD_Signal"]
        and row["Close"] > row["EMA_20"]
    )

    sell = (
        row["EMA_20"] < row["EMA_50"]
        and row["RSI_14"] < 50
        and row["MACD"] < row["MACD_Signal"]
        and row["Close"] < row["EMA_20"]
    )

    if buy:
        return "BUY"

    elif sell:
        return "SELL"

    return "HOLD"


# =====================================
# 4. LOAD ALL STOCK DATA
# =====================================

market_data = {}

for file in DATA_DIR.glob("*_indicators.csv"):

    df = pd.read_csv(file)

    df["Date"] = pd.to_datetime(df["Date"])

    df = df.sort_values("Date").reset_index(drop=True)

    if len(df) < 60:
        continue

    df["Signal"] = df.apply(generate_signal, axis=1)

    ticker = file.stem.replace("_indicators", "")

    market_data[ticker] = df.set_index("Date")


if not market_data:
    raise ValueError("No stock data found!")


# =====================================
# 5. INITIALIZE PORTFOLIO
# =====================================

cash = INITIAL_CAPITAL

positions = {}

trades = []

equity_history = []

all_dates = sorted(
    set().union(*(set(df.index) for df in market_data.values()))
)


# =====================================
# 6. RUN BACKTEST
# =====================================

for date in all_dates:

    exited_today = set()

    # ---------------------------------
    # A. PROCESS EXISTING POSITIONS
    # ---------------------------------

    for ticker in list(positions):

        df = market_data[ticker]

        if date not in df.index:
            continue

        row = df.loc[date]

        position = positions[ticker]

        open_price = row["Open"]
        high = row["High"]
        low = row["Low"]

        # Previous day's stock signal
        previous_dates = df.index[df.index < date]

        previous_signal = (
            df.loc[previous_dates[-1], "Signal"]
            if len(previous_dates)
            else "HOLD"
        )

        exit_price = None
        reason = None

        # Stop-loss gap
        if open_price <= position["stop"]:

            exit_price = open_price
            reason = "Stop-loss gap"

        # Target gap
        elif open_price >= position["target"]:

            exit_price = open_price
            reason = "Target gap"

        # Intraday stop-loss
        elif low <= position["stop"]:

            exit_price = position["stop"]
            reason = "Stop-loss"

        # Intraday take-profit
        elif high >= position["target"]:

            exit_price = position["target"]
            reason = "Take-profit"

        # Previous day's SELL signal
        elif previous_signal == "SELL":

            exit_price = open_price
            reason = "Sell signal"

        # Execute exit
        if exit_price is not None:

            qty = position["quantity"]

            proceeds = qty * exit_price

            fee = proceeds * TRANSACTION_COST

            cash += proceeds - fee

            trades.append({
                "Date": date,
                "Stock": ticker,
                "Action": "SELL",
                "Price": exit_price,
                "Quantity": qty,
                "Reason": reason
            })

            del positions[ticker]

            exited_today.add(ticker)


    # ---------------------------------
    # B. CHECK MARKET TREND
    # ---------------------------------

    market_trend = get_market_trend(date)

    
    print("DEBUG:", date, "| TREND:", market_trend)


    if date >= pd.Timestamp("2025-12-15") and date <= pd.Timestamp("2025-12-22"):

        print(
            date,
            "| Market trend:",
            market_trend,
            "| Date type:",
            type(date)
        )



    # ---------------------------------
    # C. RANK AND PROCESS BUY CANDIDATES
    # ---------------------------------

    if market_trend == "BULLISH":

        candidates = []

        # First collect every eligible BUY candidate
        for ticker, df in market_data.items():

            if ticker in positions or ticker in exited_today:
                continue

            if date not in df.index:
                continue

            previous_dates = df.index[df.index < date]

            if len(previous_dates) == 0:
                continue

            previous_row = df.loc[previous_dates[-1]]

            if previous_row["Signal"] != "BUY":
                continue

            row = df.loc[date]
            price = row["Open"]

            if pd.isna(price) or price <= 0:
                continue

            ema_spread = (
                (previous_row["EMA_20"] /
                 previous_row["EMA_50"]) - 1
            ) * 100

            rsi_strength = previous_row["RSI_14"]

            macd_spread = (
                (previous_row["MACD"] -
                 previous_row["MACD_Signal"])
                / previous_row["Close"]
            ) * 100

            candidates.append({
                "Stock": ticker,
                "Price": price,
                "EMA_Spread": ema_spread,
                "RSI_Strength": rsi_strength,
                "MACD_Spread": macd_spread
            })

        # Rank candidates using same-day percentile scores
        if candidates:

            print(
                date.date(),
                "| Market:",
                market_trend,
                "| Eligible candidates:",
                len(candidates)
            )

            
            candidates_df = pd.DataFrame(candidates)

            print(
                date.date(),
                "| Eligible BUY candidates:",
                len(candidates_df)
            )

            candidates_df["EMA_Rank"] = (
                candidates_df["EMA_Spread"].rank(pct=True)
            )

            candidates_df["RSI_Rank"] = (
                candidates_df["RSI_Strength"].rank(pct=True)
            )

            candidates_df["MACD_Rank"] = (
                candidates_df["MACD_Spread"].rank(pct=True)
            )

            candidates_df["Score"] = (
                candidates_df["EMA_Rank"]
                + candidates_df["RSI_Rank"]
                + candidates_df["MACD_Rank"]
            ) / 3

            # Highest score first; ticker breaks ties consistently
            candidates_df = candidates_df.sort_values(
                ["Score", "Stock"],
                ascending=[False, True]
            )

            if len(candidates_df) > MAX_POSITIONS:
                print(
                    date.date(),
                    "| Candidates:",
                    len(candidates_df),
                    "| Selected:",
                    candidates_df.head(MAX_POSITIONS)["Stock"].tolist()
                )


            # Process strongest candidates first
            for _, candidate in candidates_df.iterrows():

                if len(positions) >= MAX_POSITIONS:
                    break

                ticker = candidate["Stock"]
                price = candidate["Price"]

                risk_amount = cash * RISK_PER_TRADE
                risk_per_share = price * STOP_LOSS

                qty_by_risk = int(
                    risk_amount / risk_per_share
                )

                qty_by_cash = int(
                    cash / (price * (1 + TRANSACTION_COST))
                )

                qty = min(qty_by_risk, qty_by_cash)

                if qty <= 0:
                    continue

                cost = qty * price
                fee = cost * TRANSACTION_COST

                cash -= cost + fee

                positions[ticker] = {
                    "quantity": qty,
                    "entry": price,
                    "stop": price * (1 - STOP_LOSS),
                    "target": price * (1 + TAKE_PROFIT)
                }

                trades.append({
                    "Date": date,
                    "Stock": ticker,
                    "Action": "BUY",
                    "Price": price,
                    "Quantity": qty,
                    "Reason": "Ranked buy signal"
                })

    # ---------------------------------
    # D. CALCULATE PORTFOLIO VALUE
    # ---------------------------------

    portfolio_value = cash

    for ticker, position in positions.items():

        df = market_data[ticker]

        available = df[df.index <= date]

        if not available.empty:

            latest_close = available.iloc[-1]["Close"]

            portfolio_value += (
                position["quantity"] * latest_close
            )

    equity_history.append({
        "Date": date,
        "Portfolio_Value": portfolio_value,
        "Market_Trend": market_trend
    })


# =====================================
# 7. PERFORMANCE ANALYSIS
# =====================================

equity_df = pd.DataFrame(equity_history)

if equity_df.empty:
    raise ValueError("No portfolio data available.")

final_value = equity_df.iloc[-1]["Portfolio_Value"]

total_return = (
    (final_value - INITIAL_CAPITAL)
    / INITIAL_CAPITAL
) * 100

equity_df["Peak"] = equity_df["Portfolio_Value"].cummax()

equity_df["Drawdown"] = (
    (equity_df["Portfolio_Value"] - equity_df["Peak"])
    / equity_df["Peak"]
) * 100


# =====================================
# 8. WIN RATE
# =====================================

open_buys = {}

profits = []

for trade in trades:

    ticker = trade["Stock"]

    if trade["Action"] == "BUY":

        open_buys[ticker] = trade

    elif trade["Action"] == "SELL" and ticker in open_buys:

        buy = open_buys.pop(ticker)

        entry_cost = (
            buy["Price"]
            * buy["Quantity"]
            * TRANSACTION_COST
        )

        exit_cost = (
            trade["Price"]
            * trade["Quantity"]
            * TRANSACTION_COST
        )

        profit = (
            (trade["Price"] - buy["Price"])
            * buy["Quantity"]
            - entry_cost
            - exit_cost
        )

        profits.append(profit)


winning = sum(p > 0 for p in profits)

losing = sum(p < 0 for p in profits)

win_rate = (
    winning / len(profits) * 100
    if profits else 0
)


# =====================================
# 9. SAVE RESULTS
# =====================================

equity_df.to_csv(
    BASE_DIR / "data" / "portfolio_equity.csv",
    index=False
)

pd.DataFrame(trades).to_csv(
    BASE_DIR / "data" / "portfolio_trades.csv",
    index=False
)


# =====================================
# 10. DISPLAY RESULTS
# =====================================

print("\nMULTI-STOCK BACKTEST WITH MARKET FILTER")
print("----------------------------------------")

print("Stocks tested:", len(market_data))

print("Initial capital: ₹", INITIAL_CAPITAL)

print("Final portfolio value: ₹", round(final_value, 2))

print("Total return:", round(total_return, 2), "%")

print("Completed trades:", len(profits))

print("Winning trades:", winning)

print("Losing trades:", losing)

print("Win rate:", round(win_rate, 2), "%")

print(
    "Maximum drawdown:",
    round(equity_df["Drawdown"].min(), 2),
    "%"
)

print("Open positions:", len(positions))

print("Remaining cash: ₹", round(cash, 2))

print("\nSaved portfolio_equity.csv and portfolio_trades.csv")
