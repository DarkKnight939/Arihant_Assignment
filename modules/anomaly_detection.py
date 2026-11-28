import os
import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csv"
RESULTS_DIR = ROOT / "results"
INPUT_FILE = CSV_DIR / "processed_trading_history.csv"
GROUND_TRUTH_FILE = CSV_DIR / "synthetic_ground_truth.csv"

USER_ID = os.environ.get("TRADING_USER_ID", "U001")

OUTPUT_DIR = RESULTS_DIR / f"ensemble_analysis_{USER_ID}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_EVENTS = OUTPUT_DIR / "anomaly_events.csv"
OUTPUT_CLASSIFICATION = OUTPUT_DIR / "user_behaviour_classification.csv"
OUTPUT_MONTHLY = OUTPUT_DIR / "monthly_behaviour_analysis.csv"
OUTPUT_POST_LOSS = OUTPUT_DIR / "post_loss_analysis.csv"
OUTPUT_EVALUATION = OUTPUT_DIR / "ground_truth_comparison.csv"
OUTPUT_METRICS = OUTPUT_DIR / "ground_truth_metrics.csv"

# Overtrading
OVERTRADING_BASELINE_MONTHS = 3
OVERTRADING_MIN_TRADES = 6
OVERTRADING_MULTIPLIER = 1.8
OVERTRADING_MIN_INCREASE = 3

# Revenge trading
REVENGE_HISTORY = 10
REVENGE_MIN_HISTORY = 5
REVENGE_SIZE_MULTIPLIER = 1.8

# Position sizing
SIZING_HISTORY = 15
SIZING_MIN_SAME_STOCK_HISTORY = 2
SIZING_QUANTITY_MULTIPLIER = 2.5
SIZING_ROBUST_Z_THRESHOLD = 3.5


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

df = pd.read_csv(INPUT_FILE)

df["entry_timestamp"] = pd.to_datetime(
    df["entry_timestamp"], errors="coerce"
)

df["exit_timestamp"] = pd.to_datetime(
    df["exit_timestamp"], errors="coerce"
)

numeric_columns = [
    "entry_price",
    "exit_price",
    "quantity",
    "entry_trade_value",
    "gross_pnl",
    "net_pnl",
    "net_return_pct",
    "holding_period_days",
    "total_transaction_cost"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "entry_trade_value" not in df.columns:
    df["entry_trade_value"] = (
        df["entry_price"] * df["quantity"]
    )

if "net_pnl" not in df.columns:
    if "gross_pnl" not in df.columns:
        raise ValueError("Both net_pnl and gross_pnl are missing.")

    if "total_transaction_cost" in df.columns:
        df["net_pnl"] = (
            df["gross_pnl"] - df["total_transaction_cost"]
        )
    else:
        df["net_pnl"] = df["gross_pnl"]

if "holding_period_days" not in df.columns:
    df["holding_period_days"] = (
        df["exit_timestamp"].dt.normalize()
        - df["entry_timestamp"].dt.normalize()
    ).dt.days

df = df[df["user_id"] == USER_ID].copy()

if df.empty:
    raise ValueError(f"No trades found for {USER_ID}")

if "trade_id" not in df.columns:
    raise ValueError("trade_id is required for ground-truth evaluation.")

if "symbol" not in df.columns:
    raise ValueError("symbol column is required for position sizing.")

df = df.dropna(
    subset=[
        "entry_timestamp",
        "exit_timestamp",
        "entry_trade_value",
        "net_pnl"
    ]
)

df = df.sort_values(
    "entry_timestamp"
).reset_index(drop=True)

df["outcome"] = np.select(
    [
        df["net_pnl"] > 0,
        df["net_pnl"] < 0
    ],
    ["WIN", "LOSS"],
    default="BREAKEVEN"
)

df["month"] = (
    df["entry_timestamp"].dt.to_period("M").astype(str)
)

print("\n======================================")
print("SINGLE USER BEHAVIOUR ANALYSIS")
print("======================================")
print("User:", USER_ID)
print("Total trades:", len(df))


# ============================================================
# 3. EVENT STORAGE
# ============================================================

events = []


def add_event(
    behaviour,
    timestamp,
    trade_id,
    observed,
    baseline,
    description
):
    events.append({
        "user_id": USER_ID,
        "behaviour": behaviour,
        "timestamp": timestamp,
        "trade_id": trade_id,
        "observed_value": observed,
        "baseline_value": baseline,
        "description": description
    })


# ============================================================
# 4. OVERTRADING DETECTION
# ============================================================

def detect_overtrading(trades):

    monthly = (
        trades.groupby("month")
        .size()
        .rename("trade_count")
        .to_frame()
    )

    # Include months with zero trades.
    month_index = pd.period_range(
        start=pd.Period(trades["month"].min(), freq="M"),
        end=pd.Period(trades["month"].max(), freq="M"),
        freq="M"
    )

    monthly.index = pd.PeriodIndex(
        monthly.index, freq="M"
    )

    monthly = monthly.reindex(
        month_index, fill_value=0
    )

    monthly.index.name = "month"

    monthly["baseline_median"] = np.nan
    monthly["detection_threshold"] = np.nan
    monthly["overtrading_detected"] = False

    for i in range(len(monthly)):

        if i < OVERTRADING_BASELINE_MONTHS:
            continue

        history = monthly["trade_count"].iloc[
            i - OVERTRADING_BASELINE_MONTHS:i
        ]

        baseline = history.median()

        # Require both a meaningful absolute frequency
        # and a substantial increase over historical behaviour.
        threshold = max(
            OVERTRADING_MIN_TRADES,
            baseline * OVERTRADING_MULTIPLIER,
            baseline + OVERTRADING_MIN_INCREASE
        )

        current_count = monthly.iloc[i]["trade_count"]

        detected = current_count >= threshold

        monthly.iloc[
            i, monthly.columns.get_loc("baseline_median")
        ] = baseline

        monthly.iloc[
            i, monthly.columns.get_loc("detection_threshold")
        ] = threshold

        monthly.iloc[
            i, monthly.columns.get_loc("overtrading_detected")
        ] = detected

        if detected:

            month_string = str(monthly.index[i])

            month_trades = trades[
                trades["month"] == month_string
            ]

            add_event(
                "OVERTRADING",
                month_trades["entry_timestamp"].min(),
                None,
                current_count,
                baseline,
                (
                    f"Monthly trades increased to {current_count}; "
                    f"historical baseline = {baseline:.1f}; "
                    f"threshold = {threshold:.1f}"
                )
            )

    detected_months = [
        str(month)
        for month in monthly.index[
            monthly["overtrading_detected"]
        ]
    ]

    trades = trades.copy()

    trades["predicted_overtrading"] = (
        trades["month"].isin(detected_months)
    )

    monthly.index = monthly.index.astype(str)

    return trades, monthly.reset_index()


# ============================================================
# 5. REVENGE TRADING DETECTION
# ============================================================

def detect_revenge_trading(trades):

    trades = trades.copy()

    trades["predicted_revenge_trading"] = False
    trades["revenge_size_ratio"] = np.nan

    rows = []

    for i in range(1, len(trades)):

        previous_trade = trades.iloc[i - 1]
        current_trade = trades.iloc[i]

        # The next trade after a losing trade is examined.
        if previous_trade["outcome"] != "LOSS":
            continue

        history = trades.iloc[
            max(0, i - REVENGE_HISTORY):i
        ]["entry_trade_value"].dropna()

        if len(history) < REVENGE_MIN_HISTORY:
            continue

        baseline = history.median()

        if baseline <= 0:
            continue

        current_size = current_trade["entry_trade_value"]

        size_ratio = current_size / baseline

        trades.loc[
            i, "revenge_size_ratio"
        ] = size_ratio

        detected = (
            size_ratio >= REVENGE_SIZE_MULTIPLIER
        )

        trades.loc[
            i, "predicted_revenge_trading"
        ] = detected

        gap_minutes = (
            current_trade["entry_timestamp"]
            - previous_trade["exit_timestamp"]
        ).total_seconds() / 60

        rows.append({
            "previous_trade_id": previous_trade["trade_id"],
            "previous_outcome": previous_trade["outcome"],
            "next_trade_id": current_trade["trade_id"],
            "next_trade_notional": current_size,
            "historical_median_notional": baseline,
            "next_size_ratio": size_ratio,
            "time_to_next_trade_minutes": gap_minutes,
            "predicted_revenge_trading": detected
        })

        if detected:
            add_event(
                "REVENGE_TRADING",
                current_trade["entry_timestamp"],
                current_trade["trade_id"],
                current_size,
                baseline,
                (
                    f"Trade placed after a loss with position size "
                    f"{size_ratio:.2f}x the previous-trade baseline"
                )
            )

    return trades, pd.DataFrame(rows)


# ============================================================
# 6. POOR POSITION SIZING DETECTION
# ============================================================

def detect_position_sizing(trades):

    trades = trades.copy()

    trades["predicted_poor_position_sizing"] = False
    trades["same_stock_quantity_history"] = 0
    trades["same_stock_quantity_baseline"] = np.nan
    trades["same_stock_quantity_ratio"] = np.nan

    for i in range(len(trades)):

        current = trades.iloc[i]
        previous = trades.iloc[:i]

        same_stock_history = previous[
            previous["symbol"] == current["symbol"]
        ]["quantity"].dropna()

        history_count = len(same_stock_history)

        trades.loc[i, "same_stock_quantity_history"] = history_count

        if history_count < SIZING_MIN_SAME_STOCK_HISTORY:
            continue

        baseline = same_stock_history.median()

        if baseline <= 0:
            continue

        current_quantity = current["quantity"]

        quantity_ratio = current_quantity / baseline

        trades.loc[i, "same_stock_quantity_baseline"] = baseline
        trades.loc[i, "same_stock_quantity_ratio"] = quantity_ratio

        detected = quantity_ratio >= SIZING_QUANTITY_MULTIPLIER

        trades.loc[i, "predicted_poor_position_sizing"] = detected

        if detected:
          add_event(
              "POOR_POSITION_SIZING",
              current["entry_timestamp"],
              current["trade_id"],
              current_quantity,
              baseline,
              (
                  f"Trade quantity is {quantity_ratio:.2f}x "
                  f"the historical same-stock median quantity."
              )
          )

    return trades



# ============================================================
# 7. USER-LEVEL METRICS
# ============================================================

def calculate_user_metrics(trades):

    wins = trades[trades["net_pnl"] > 0]
    losses = trades[trades["net_pnl"] < 0]

    total_trades = len(trades)

    average_win = (
        wins["net_pnl"].mean()
        if len(wins) else np.nan
    )

    average_loss = (
        abs(losses["net_pnl"].mean())
        if len(losses) else np.nan
    )

    max_consecutive_losses = 0
    current_streak = 0

    for outcome in trades["outcome"]:

        if outcome == "LOSS":
            current_streak += 1
            max_consecutive_losses = max(
                max_consecutive_losses,
                current_streak
            )
        else:
            current_streak = 0

    recent = trades.tail(20)
    previous = trades.iloc[-40:-20]

    recent_win_rate = (
        (recent["net_pnl"] > 0).mean()
        if len(recent) >= 10 else np.nan
    )

    previous_win_rate = (
        (previous["net_pnl"] > 0).mean()
        if len(previous) >= 10 else np.nan
    )

    recent_return = (
        recent["net_return_pct"].mean()
        if "net_return_pct" in trades.columns
        and len(recent) >= 10
        else np.nan
    )

    previous_return = (
        previous["net_return_pct"].mean()
        if "net_return_pct" in trades.columns
        and len(previous) >= 10
        else np.nan
    )

    return {
        "total_trades": total_trades,
        "win_rate": (
            len(wins) / total_trades
            if total_trades else np.nan
        ),
        "average_win": average_win,
        "average_loss": average_loss,
        "max_consecutive_losses": max_consecutive_losses,
        "median_trade_notional": trades[
            "entry_trade_value"
        ].median(),
        "recent_win_rate": recent_win_rate,
        "previous_win_rate": previous_win_rate,
        "recent_return": recent_return,
        "previous_return": previous_return
    }


# ============================================================
# 8. USER-LEVEL CLASSIFICATION
# ============================================================

def classify_user(trades, metrics, monthly):

    overtrading = trades[
        "predicted_overtrading"
    ].any()

    revenge = trades[
        "predicted_revenge_trading"
    ].any()

    poor_sizing = trades[
        "predicted_poor_position_sizing"
    ].any()

    repeated_losses = (
        metrics["max_consecutive_losses"] >= 4
        or (
            metrics["total_trades"] >= 15
            and metrics["win_rate"] < 0.35
        )
    )

    poor_pl_ratio = (
        pd.notna(metrics["average_win"])
        and pd.notna(metrics["average_loss"])
        and metrics["average_win"] > 0
        and metrics["average_loss"]
            >= 1.5 * metrics["average_win"]
        and metrics["total_trades"] >= 10
    )

    deteriorating = (
        pd.notna(metrics["recent_win_rate"])
        and pd.notna(metrics["previous_win_rate"])
        and metrics["recent_win_rate"]
            < metrics["previous_win_rate"]
        and pd.notna(metrics["recent_return"])
        and pd.notna(metrics["previous_return"])
        and metrics["recent_return"]
            < metrics["previous_return"]
        and metrics["total_trades"] >= 40
    )

    return {
        "user_id": USER_ID,
        "total_trades": metrics["total_trades"],
        "win_rate": metrics["win_rate"],
        "max_consecutive_losses":
            metrics["max_consecutive_losses"],
        "overtrading": bool(overtrading),
        "repeated_losses": bool(repeated_losses),
        "revenge_trading": bool(revenge),
        "poor_position_sizing": bool(poor_sizing),
        "poor_profit_loss_ratio": bool(poor_pl_ratio),
        "deteriorating_performance": bool(deteriorating)
    }


# ============================================================
# 9. GROUND-TRUTH EVALUATION
# ============================================================

def calculate_confusion_metrics(actual, predicted):

    actual = actual.astype(bool)
    predicted = predicted.astype(bool)

    tp = int((actual & predicted).sum())
    fp = int((~actual & predicted).sum())
    fn = int((actual & ~predicted).sum())
    tn = int((~actual & ~predicted).sum())

    precision = (
        tp / (tp + fp)
        if tp + fp else 0
    )

    recall = (
        tp / (tp + fn)
        if tp + fn else 0
    )

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    accuracy = (
        (tp + tn) / (tp + fp + fn + tn)
        if tp + fp + fn + tn else 0
    )

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "actual_anomalies": tp + fn,
        "detected_anomalies": tp + fp,
        "missed_anomalies": fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "accuracy": accuracy
    }


def evaluate_ground_truth(trades):

    if not os.path.exists(GROUND_TRUTH_FILE):
        print("\nGround truth file not found. Skipping evaluation.")
        return None, None

    gt = pd.read_csv(GROUND_TRUTH_FILE)

    required_gt_columns = [
        "trade_id",
        "injected_overtrading",
        "injected_revenge_pattern",
        "injected_position_size_anomaly"
    ]

    missing = [
        col for col in required_gt_columns
        if col not in gt.columns
    ]

    if missing:
        raise ValueError(
            f"Missing ground truth columns: {missing}"
        )

    gt = gt[required_gt_columns].copy()

    comparison = trades.merge(
        gt,
        on="trade_id",
        how="left",
        validate="one_to_one"
    )

    label_mapping = {
        "injected_overtrading": "predicted_overtrading",
        "injected_revenge_pattern": "predicted_revenge_trading",
        "injected_position_size_anomaly":
            "predicted_poor_position_sizing"
    }

    metric_rows = []

    for actual_col, predicted_col in label_mapping.items():

        actual = (
            comparison[actual_col]
            .fillna(False)
            .astype(bool)
        )

        predicted = (
            comparison[predicted_col]
            .fillna(False)
            .astype(bool)
        )

        result = calculate_confusion_metrics(
            actual, predicted
        )

        result["behaviour"] = actual_col.replace(
            "injected_", ""
        ).upper()

        metric_rows.append(result)

    metrics_df = pd.DataFrame(metric_rows)

    # Micro-averaged overall metrics.
    all_actual = np.concatenate([
        comparison[col].fillna(False).astype(bool).values
        for col in label_mapping.keys()
    ])

    all_predicted = np.concatenate([
        comparison[col].fillna(False).astype(bool).values
        for col in label_mapping.values()
    ])

    overall = calculate_confusion_metrics(
        pd.Series(all_actual),
        pd.Series(all_predicted)
    )

    overall["behaviour"] = "OVERALL"

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame([overall])],
        ignore_index=True
    )

    return comparison, metrics_df


# ============================================================
# 10. RUN THE DETECTORS
# ============================================================

print("\nRunning improved anomaly detectors...")

df, monthly_df = detect_overtrading(df)

df, post_loss_df = detect_revenge_trading(df)

df = detect_position_sizing(df)

metrics = calculate_user_metrics(df)

classification = classify_user(
    df,
    metrics,
    monthly_df
)

classification_df = pd.DataFrame([classification])

events_df = pd.DataFrame(events)


# ============================================================
# 11. SAVE DETECTION OUTPUTS
# ============================================================

events_df.to_csv(
    OUTPUT_EVENTS,
    index=False
)

monthly_df.to_csv(
    OUTPUT_MONTHLY,
    index=False
)

post_loss_df.to_csv(
    OUTPUT_POST_LOSS,
    index=False
)

classification_df.to_csv(
    OUTPUT_CLASSIFICATION,
    index=False
)

# Save all trade-level predictions.
df.to_csv(
    OUTPUT_DIR / "trade_level_predictions.csv",
    index=False
)


# ============================================================
# 12. EVALUATE AGAINST GROUND TRUTH
# ============================================================

comparison_df, metrics_df = evaluate_ground_truth(df)

if comparison_df is not None:

    comparison_df.to_csv(
        OUTPUT_EVALUATION,
        index=False
    )

    metrics_df.to_csv(
        OUTPUT_METRICS,
        index=False
    )

    print("\n======================================")
    print("GROUND TRUTH EVALUATION")
    print("======================================")

    print(metrics_df.to_string(index=False))

    print("\nMISSED ANOMALIES")

    for actual_col, predicted_col in [
        ("injected_overtrading", "predicted_overtrading"),
        ("injected_revenge_pattern", "predicted_revenge_trading"),
        (
            "injected_position_size_anomaly",
            "predicted_poor_position_sizing"
        )
    ]:

        missed = comparison_df[
            comparison_df[actual_col].fillna(False).astype(bool)
            &
            ~comparison_df[predicted_col].fillna(False).astype(bool)
        ]

        print(f"\n{actual_col.upper()}: {len(missed)} missed")

        if not missed.empty:
            print(
                missed[
                    [
                        "trade_id",
                        "entry_timestamp",
                        "entry_trade_value",
                        "net_pnl"
                    ]
                ].to_string(index=False)
            )

    print("\nFALSE POSITIVES")

    for actual_col, predicted_col in [
        ("injected_overtrading", "predicted_overtrading"),
        ("injected_revenge_pattern", "predicted_revenge_trading"),
        (
            "injected_position_size_anomaly",
            "predicted_poor_position_sizing"
        )
    ]:

        false_positives = comparison_df[
            ~comparison_df[actual_col].fillna(False).astype(bool)
            &
            comparison_df[predicted_col].fillna(False).astype(bool)
        ]

        print(
            f"\n{actual_col.upper()}: "
            f"{len(false_positives)} false positives"
        )

        if not false_positives.empty:
            print(
                false_positives[
                    [
                        "trade_id",
                        "entry_timestamp",
                        "entry_trade_value",
                        "net_pnl"
                    ]
                ].to_string(index=False)
            )


# ============================================================
# 13. FINAL OUTPUT
# ============================================================

print("\n======================================")
print("IMPROVED ENSEMBLE ANALYSIS COMPLETED")
print("======================================")

print("\nUSER CLASSIFICATION")
print(classification_df.to_string(index=False))

print("\nMONTHLY TRADING FREQUENCY")
print(monthly_df.to_string(index=False))

print("\nDETECTED EVENTS")

if not events_df.empty:
    print(events_df.to_string(index=False))
else:
    print("No anomalies detected.")

print("\nOUTPUT FILES")
print(OUTPUT_EVENTS)
print(OUTPUT_MONTHLY)
print(OUTPUT_POST_LOSS)
print(OUTPUT_CLASSIFICATION)
print(OUTPUT_EVALUATION)
print(OUTPUT_METRICS)

print("\nAll outputs saved in:", OUTPUT_DIR)
