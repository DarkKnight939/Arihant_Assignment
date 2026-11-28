import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csv"
INPUT_FILE = CSV_DIR / "processed_trading_history.csv"

# Change this whenever you want to analyse another user
USER_ID = "U001"

OUTPUT_FILE = CSV_DIR / "user_level_features.csv"
SELECTED_USER_FILE = CSV_DIR / "selected_user_trades.csv"


df = pd.read_csv(INPUT_FILE)

df["entry_timestamp"] = pd.to_datetime(df["entry_timestamp"])
df["exit_timestamp"] = pd.to_datetime(df["exit_timestamp"])

numeric_columns = [
    "net_pnl",
    "gross_pnl",
    "net_return_pct",
    "gross_return_pct",
    "entry_trade_value",
    "total_transaction_cost"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.sort_values(
    ["user_id", "exit_timestamp", "trade_id"]
).reset_index(drop=True)


def calculate_max_consecutive_losses(trades):

    losses = trades["net_pnl"] < 0

    max_streak = 0
    current_streak = 0

    for is_loss in losses:
        if is_loss:
            current_streak += 1
            max_streak = max(max_streak, current_streak)
        else:
            current_streak = 0

    return max_streak


def calculate_profit_factor(trades):

    total_profit = trades.loc[
        trades["net_pnl"] > 0, "net_pnl"
    ].sum()

    total_loss = abs(
        trades.loc[trades["net_pnl"] < 0, "net_pnl"].sum()
    )

    if total_loss == 0:
        return np.nan if total_profit == 0 else np.inf

    return total_profit / total_loss


def calculate_recent_performance(trades):

    trades = trades.sort_values("exit_timestamp")

    result = {}

    # Most recent 20 trades
    recent = trades.tail(20)

    # 20 trades immediately preceding the recent 20
    previous = trades.iloc[-40:-20]

    result["recent_20_net_pnl"] = recent["net_pnl"].sum()
    result["recent_20_win_rate"] = (
        (recent["net_pnl"] > 0).mean() * 100
        if len(recent) > 0 else np.nan
    )

    result["previous_20_net_pnl"] = previous["net_pnl"].sum()
    result["previous_20_win_rate"] = (
        (previous["net_pnl"] > 0).mean() * 100
        if len(previous) > 0 else np.nan
    )

    return result

def calculate_user_features(trades):

    trades = trades.sort_values("exit_timestamp").copy()

    total_trades = len(trades)

    winning_trades = trades[trades["net_pnl"] > 0]
    losing_trades = trades[trades["net_pnl"] < 0]

    active_days = trades["entry_timestamp"].dt.date.nunique()

    first_trade = trades["entry_timestamp"].min()
    last_trade = trades["exit_timestamp"].max()

    total_calendar_days = (
        last_trade.normalize() - first_trade.normalize()
    ).days + 1

    total_weeks = max(total_calendar_days / 7, 1 / 7)

    # Position sizing
    trade_values = trades["entry_trade_value"]

    # Profitability
    avg_win = (
        winning_trades["net_pnl"].mean()
        if len(winning_trades) > 0 else np.nan
    )

    avg_loss = (
        abs(losing_trades["net_pnl"].mean())
        if len(losing_trades) > 0 else np.nan
    )

    features = {

        "total_trades": total_trades,

        "active_trading_days": active_days,

        "trades_per_active_day": (
            total_trades / active_days
            if active_days > 0 else np.nan
        ),

        "trades_per_week": total_trades / total_weeks,

        "gross_pnl": trades["gross_pnl"].sum(),

        "net_pnl": trades["net_pnl"].sum(),

        "total_transaction_cost": trades[
            "total_transaction_cost"
        ].sum(),

        "winning_trades": len(winning_trades),

        "losing_trades": len(losing_trades),

        "breakeven_trades": (
            trades["net_pnl"] == 0
        ).sum(),

        "win_rate_pct": (
            len(winning_trades) / total_trades * 100
        ),

        "loss_rate_pct": (
            len(losing_trades) / total_trades * 100
        ),

        "avg_winning_trade": avg_win,

        "avg_losing_trade": avg_loss,

        "profit_factor": calculate_profit_factor(trades),

        "max_consecutive_losses": (
            calculate_max_consecutive_losses(trades)
        ),

        "avg_trade_value": trade_values.mean(),

        "median_trade_value": trade_values.median(),

        "max_trade_value": trade_values.max(),

        "min_trade_value": trade_values.min(),

        "trade_value_std": trade_values.std(),

        "trade_value_cv": (
            trade_values.std() / trade_values.mean()
            if trade_values.mean() != 0 else np.nan
        ),

        "avg_net_return_pct": trades[
            "net_return_pct"
        ].mean(),

        "best_trade_return_pct": trades[
            "net_return_pct"
        ].max(),

        "worst_trade_return_pct": trades[
            "net_return_pct"
        ].min(),

        "avg_holding_period_days": trades[
            "holding_period_days"
        ].mean(),

        "median_holding_period_days": trades[
            "holding_period_days"
        ].median()
    }

    features.update(calculate_recent_performance(trades))

    return pd.Series(features)

user_features = (
    df.groupby("user_id")
    .apply(calculate_user_features)
    .reset_index()
)

user_features.to_csv(OUTPUT_FILE, index=False)

print("\n========== USER LEVEL FEATURES ==========")
print(user_features.to_string(index=False))

print(f"\nSaved aggregate features to: {OUTPUT_FILE}")

selected_trades = df[df["user_id"] == USER_ID].copy()

if selected_trades.empty:

    print(f"\nUser {USER_ID} not found in dataset.")

else:

    selected_trades = selected_trades.sort_values(
        "exit_timestamp"
    ).reset_index(drop=True)

    selected_features = user_features[
        user_features["user_id"] == USER_ID
    ]

    print(f"\n========== SELECTED USER: {USER_ID} ==========")

    print(selected_features.T.to_string(header=False))

    print("\n========== TRADE HISTORY ==========")

    display_columns = [
        "trade_id",
        "symbol",
        "position_side",
        "entry_timestamp",
        "exit_timestamp",
        "entry_price",
        "exit_price",
        "quantity",
        "entry_trade_value",
        "gross_pnl",
        "total_transaction_cost",
        "net_pnl",
        "net_return_pct",
        "holding_period_days"
    ]

    display_columns = [
        col for col in display_columns
        if col in selected_trades.columns
    ]

    print(selected_trades[display_columns].to_string(index=False))

    selected_trades.to_csv(
        SELECTED_USER_FILE,
        index=False
    )

    print(
        f"\nSelected user's trade history saved to: "
        f"{SELECTED_USER_FILE}"
    )
