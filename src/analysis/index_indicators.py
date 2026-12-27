from scipy.stats import ttest_ind
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

file_path = BASE_DIR / "data" / "nifty100_index.csv"

df = pd.read_csv(file_path)

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date").reset_index(drop=True)

# 1. Calculate 50-day EMA
df["EMA_50"] = df["Close"].ewm(
    span=50,
    adjust=False
).mean()

# 2. Calculate EMA50 slope over 5 trading sessions (%)
df["EMA_50_Slope"] = (
    (df["EMA_50"] / df["EMA_50"].shift(5)) - 1
) * 100

# 3. Calculate True Range
previous_close = df["Close"].shift(1)

df["TR"] = pd.concat([
    df["High"] - df["Low"],
    (df["High"] - previous_close).abs(),
    (df["Low"] - previous_close).abs()
], axis=1).max(axis=1)

# 4. Calculate ATR over 14 sessions
df["ATR_14"] = df["TR"].ewm(
    alpha=1/14,
    adjust=False,
    min_periods=14
).mean()

# 5. Classify market regime using EMA50 and its slope

def classify_market(row):

    if pd.isna(row["EMA_50_Slope"]):
        return "UNKNOWN"

    if row["Close"] > row["EMA_50"] and row["EMA_50_Slope"] > 0.10:
        return "BULLISH"

    elif row["Close"] < row["EMA_50"] and row["EMA_50_Slope"] < -0.10:
        return "BEARISH"

    else:
        return "SIDEWAYS"

df["Market_Regime"] = df.apply(classify_market, axis=1)

# 6. Existing market trend classification (unchanged)
df["Market_Trend"] = df.apply(
    lambda row: "BULLISH"
    if row["Close"] > row["EMA_50"]
    else "BEARISH",
    axis=1
)

# Save updated indicators
output_file = BASE_DIR / "data" / "nifty100_index_indicators.csv"

df.to_csv(output_file, index=False)

print("\nNIFTY 100 MARKET INDICATORS")
print("---------------------------")

print(df[[
    "Date",
    "Close",
    "EMA_50",
    "EMA_50_Slope",
    "ATR_14",
    "Market_Trend"
]].tail(10).to_string(index=False))

print("\nSaved:", output_file)

print("\nMARKET TREND DISTRIBUTION")
print("-------------------------")

print(df["Market_Trend"].value_counts())

print("\nMARKET REGIME DISTRIBUTION")
print("--------------------------")
print(df["Market_Regime"].value_counts())

# MARKET REGIME TRANSITION ANALYSIS

print("\nMARKET REGIME TRANSITIONS")
print("-------------------------")

df["Previous_Regime"] = df["Market_Regime"].shift(1)

transitions = df[
    df["Market_Regime"] != df["Previous_Regime"]
].copy()

print("Total regime changes:", len(transitions) - 1)

print("\nTransition dates:")
print(
    transitions[[
        "Date",
        "Previous_Regime",
        "Market_Regime"
    ]].to_string(index=False)
)

# MARKET REGIME DURATION ANALYSIS

print("\nMARKET REGIME DURATION")
print("----------------------")

# Assign a new group whenever the regime changes
df["Regime_Group"] = (
    df["Market_Regime"] != df["Market_Regime"].shift()
).cumsum()

# Calculate duration of each continuous regime
regime_periods = (
    df.groupby(["Regime_Group", "Market_Regime"])
    .agg(
        Start_Date=("Date", "first"),
        End_Date=("Date", "last"),
        Duration_Days=("Date", "size")
    )
    .reset_index()
)

print("\nAverage duration by regime:")

valid_periods = regime_periods[
    regime_periods["Market_Regime"] != "UNKNOWN"
]

print(
    valid_periods.groupby("Market_Regime")["Duration_Days"]
    .agg(["count", "mean", "median", "min", "max"])
    .round(2)
)


print("\nEMA50 SLOPE DISTRIBUTION")
print("------------------------")

print(
    df["EMA_50_Slope"]
    .describe()
    .round(4)
)

# =====================================
# THRESHOLD COMPARISON
# =====================================

thresholds = [0.10, 0.20, 0.30]

print("\nREGIME THRESHOLD COMPARISON")
print("===========================")

for threshold in thresholds:

    def classify_with_threshold(row):
        if pd.isna(row["EMA_50_Slope"]):
            return "UNKNOWN"

        if (
            row["Close"] > row["EMA_50"]
            and row["EMA_50_Slope"] > threshold
        ):
            return "BULLISH"

        elif (
            row["Close"] < row["EMA_50"]
            and row["EMA_50_Slope"] < -threshold
        ):
            return "BEARISH"

        return "SIDEWAYS"

    test_regime = df.apply(classify_with_threshold, axis=1)

    changes = (test_regime != test_regime.shift()).sum() - 1

    print(f"\nThreshold: +/-{threshold:.2f}%")
    print("Regime distribution:")
    print(test_regime.value_counts().to_string())

    print(f"Regime transitions: {changes}")

    groups = (test_regime != test_regime.shift()).cumsum()

    durations = (
        pd.DataFrame({
            "Regime": test_regime,
            "Group": groups
        })
        .groupby(["Group", "Regime"])
        .size()
        .reset_index(name="Duration")
    )

    durations = durations[durations["Regime"] != "UNKNOWN"]

    print("\nAverage duration:")
    print(
        durations.groupby("Regime")["Duration"]
        .agg(["count", "mean", "median"])
        .round(2)
    )

# =====================================
# DETAILED DURATION ANALYSIS: 0.20%
# =====================================

threshold = 0.20

df["Test_Regime"] = df.apply(
    lambda row:
        "UNKNOWN" if pd.isna(row["EMA_50_Slope"])
        else "BULLISH" if row["Close"] > row["EMA_50"]
        and row["EMA_50_Slope"] > threshold
        else "BEARISH" if row["Close"] < row["EMA_50"]
        and row["EMA_50_Slope"] < -threshold
        else "SIDEWAYS",
    axis=1
)

df["Test_Group"] = (
    df["Test_Regime"] != df["Test_Regime"].shift()
).cumsum()

periods = (
    df.groupby(["Test_Group", "Test_Regime"])
    .agg(
        Start=("Date", "first"),
        End=("Date", "last"),
        Duration=("Date", "size")
    )
    .reset_index()
)

print("\nALL REGIME PERIODS - 0.20%")
print("===========================")
print(periods.to_string(index=False))

# =====================================
# REGIME PERFORMANCE ANALYSIS
# =====================================

df["Daily_Return"] = df["Close"].pct_change() * 100

# Next-day returns were calculated above, before validation splitting.

print("\nMARKET BEHAVIOUR BY REGIME - 0.20%")
print("==================================")

print(
    df[df["Test_Regime"] != "UNKNOWN"]
    .groupby("Test_Regime")
    .agg(
        Sessions=("Daily_Return", "count"),
        Average_Return=("Daily_Return", "mean"),
        Median_Return=("Daily_Return", "median"),
        Positive_Days=(
            "Daily_Return",
            lambda x: (x > 0).mean() * 100
        ),
        Average_Absolute_Return=(
            "Daily_Return",
            lambda x: x.abs().mean()
        )
    )
    .round(3)
)

print("\nREGIME RETURN DETAILS")
print("=====================")

print(
    df[df["Test_Regime"] != "UNKNOWN"]
    .groupby("Test_Regime")["Daily_Return"]
    .agg(
        Average="mean",
        Median="median",
        Positive_Days=lambda x: (x > 0).mean() * 100,
        Negative_Days=lambda x: (x < 0).mean() * 100
    )
    .round(3)
)



# =====================================
# CUMULATIVE RETURN BY REGIME
# =====================================

print("\nCUMULATIVE RETURN BY REGIME")
print("===========================")

for regime in ["BULLISH", "BEARISH", "SIDEWAYS"]:

    regime_data = df[df["Test_Regime"] == regime]

    cumulative_return = (
        (1 + regime_data["Daily_Return"].dropna() / 100)
        .prod() - 1
    ) * 100

    print(
        f"{regime}: "
        f"{cumulative_return:.2f}% "
        f"({len(regime_data)} sessions)"
    )


# =====================================
# CORRECTED OUT-OF-SAMPLE VALIDATION
# =====================================

print("\nCORRECTED OUT-OF-SAMPLE VALIDATION")
print("=================================")

# Calculate returns BEFORE splitting
df["Next_Day_Return"] = (df["Close"].shift(-1) / df["Close"] - 1) * 100

split_index = int(len(df) * 0.70)

validation_df = df.iloc[split_index:].copy()

print(f"Validation start: {validation_df['Date'].iloc[0]}")
print(f"Validation end: {validation_df['Date'].iloc[-1]}")
print(f"Validation sessions: {len(validation_df)}")

results = (
    validation_df[
        validation_df["Test_Regime"] != "UNKNOWN"
    ]
    .groupby("Test_Regime")
    .agg(
        Sessions=("Next_Day_Return", "count"),
        Average_Return=("Next_Day_Return", "mean"),
        Median_Return=("Next_Day_Return", "median"),
        Positive_Days=(
            "Next_Day_Return",
            lambda x: (x > 0).mean() * 100
        ),
        Average_Absolute_Return=(
            "Next_Day_Return",
            lambda x: x.abs().mean()
        )
    )
    .round(3)
)

print("\nVALIDATION RESULTS")
print(results)


print("\nNEXT-DAY RETURN DISTRIBUTION")
print("============================")

print(
    validation_df[
        validation_df["Test_Regime"] != "UNKNOWN"
    ]
    .groupby("Test_Regime")["Next_Day_Return"]
    .agg(
        Std_Dev="std",
        Minimum="min",
        Q25=lambda x: x.quantile(0.25),
        Median="median",
        Q75=lambda x: x.quantile(0.75),
        Maximum="max"
    )
    .round(3)
)


# ================================
# STATISTICAL SIGNIFICANCE TEST
# ================================

print("\nSTATISTICAL SIGNIFICANCE TEST")
print("=============================")

bullish_returns = validation_df[
    validation_df["Test_Regime"] == "BULLISH"
]["Next_Day_Return"].dropna()

for regime in ["BEARISH", "SIDEWAYS"]:

    comparison_returns = validation_df[
        validation_df["Test_Regime"] == regime
    ]["Next_Day_Return"].dropna()

    print(f"\nBULLISH vs {regime}")

    if len(bullish_returns) < 2 or len(comparison_returns) < 2:
        print("Insufficient observations for statistical testing.")
        continue

    statistic, p_value = ttest_ind(
        bullish_returns,
        comparison_returns,
        equal_var=False
    )

    difference = (
        bullish_returns.mean()
        - comparison_returns.mean()
    )

    print(f"Observations: {len(bullish_returns)} vs {len(comparison_returns)}")
    print(f"Mean difference: {difference:.4f}%")
    print(f"T-statistic: {statistic:.4f}")
    print(f"P-value: {p_value:.4f}")

# ================================
# MONTHLY REGIME PERFORMANCE
# ================================

print("\nMONTHLY REGIME PERFORMANCE")
print("===========================")

validation_df["Month"] = (
    validation_df["Date"].dt.to_period("M")
)

monthly_results = (
    validation_df[
        validation_df["Test_Regime"] != "UNKNOWN"
    ]
    .groupby(["Month", "Test_Regime"])
    ["Next_Day_Return"]
    .agg(["count", "mean"])
    .round(3)
)

print(monthly_results.to_string())

print("\nMONTHLY REGIME CONSISTENCY")
print("===========================")

monthly_consistency = (
    validation_df[
        validation_df["Test_Regime"] != "UNKNOWN"
    ]
    .groupby(["Month", "Test_Regime"])
    ["Next_Day_Return"]
    .agg(["count", "mean"])
    .reset_index()
)

consistency = (
    monthly_consistency
    .groupby("Test_Regime")
    .agg(
        Active_Months=("mean", "count"),
        Positive_Months=("mean", lambda x: (x > 0).sum()),
        Negative_Months=("mean", lambda x: (x < 0).sum()),
        Average_Daily_Return_Within_Month=("mean", "mean")
    )
)

consistency["Positive_Month_Rate"] = (
    consistency["Positive_Months"]
    / consistency["Active_Months"] * 100
)

print(consistency.round(2))

print("\nVALIDATION DIRECTION CHECK")
print("==========================")

for regime in ["BULLISH", "BEARISH", "SIDEWAYS"]:

    data = validation_df[
        validation_df["Test_Regime"] == regime
    ]["Next_Day_Return"].dropna()

    cumulative = (
        (1 + data / 100).prod() - 1
    ) * 100

    print(f"\n{regime}")
    print(f"Sessions: {len(data)}")
    print(f"Average return: {data.mean():.3f}%")
    print(f"Positive days: {(data > 0).mean() * 100:.2f}%")
    print(f"Cumulative return: {cumulative:.2f}%")
