import yfinance as yf
import pandas as pd
import numpy as np
import random
import os
import math
from pathlib import Path


SEED = 42

random.seed(SEED)
np.random.seed(SEED)

USER_PHASE_SCHEDULES = {
    "U001": {},
    "U002": {
        3: "OVERTRADING",
        4: "OVERTRADING",
        7: "OVERTRADING",
        8: "OVERTRADING",
        10: "OVERTRADING",
    },
    "U003": {
        4: "REVENGE_TRADING",
        5: "REVENGE_TRADING",
        6: "REVENGE_TRADING",
        8: "REVENGE_TRADING",
        9: "REVENGE_TRADING",
    },
    "U004": {
        month: "POOR_POSITION_SIZING"
        for month in range(3, 11)
    },
    "U005": {
        3: "OVERTRADING",
        4: "OVERTRADING",
        6: "REVENGE_TRADING",
        7: "REVENGE_TRADING",
        8: "POOR_POSITION_SIZING",
        9: "POOR_POSITION_SIZING",
        10: "POOR_POSITION_SIZING",
    },
}

END_DATE = pd.Timestamp.today().normalize()
START_DATE = END_DATE - pd.DateOffset(years=1)

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_FILE = CSV_DIR / "synthetic_trading_history.csv"
GROUND_TRUTH_FILE = CSV_DIR / "synthetic_ground_truth.csv"
MONTHLY_SUMMARY_FILE = CSV_DIR / "synthetic_monthly_summary.csv"

STOCKS = [
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "ICICIBANK.NS",
    "SBIN.NS",
    "ITC.NS",
    "MARUTI.NS",
    "LT.NS",
    "BHARTIARTL.NS"
]

BASE_NOTIONAL = 10_000

def get_phase(month_number, phase_schedule):
    return phase_schedule.get(month_number, "NORMAL")


def get_monthly_trade_target(phase):

    if phase == "NORMAL":
        return random.randint(2, 4)

    elif phase == "OVERTRADING":
        return random.randint(9, 12)

    elif phase == "REVENGE_TRADING":
        return random.randint(2, 4)

    elif phase == "POOR_POSITION_SIZING":
        return random.randint(2, 4)

    return random.randint(2, 4)


def get_holding_period(phase):

    if phase == "OVERTRADING":
        return random.randint(1, 2)

    elif phase == "REVENGE_TRADING":
        return random.randint(1, 2)

    elif phase == "POOR_POSITION_SIZING":
        return random.randint(2, 5)

    else:
        return random.randint(3, 8)


print("Downloading stock data...")

market_data = {}

for stock in STOCKS:

    try:

        data = yf.download(
            stock,
            start=START_DATE.strftime("%Y-%m-%d"),
            end=(END_DATE + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=True,
            progress=False
        )

        if data.empty:
            print(f"Skipping {stock}: No data")
            continue

        # Handle MultiIndex columns.
        if isinstance(data.columns, pd.MultiIndex):
            data.columns = data.columns.get_level_values(0)

        required = ["Open", "High", "Low", "Close"]

        data = data.dropna(subset=required)

        # Validate OHLC data.
        data = data[
            (data["Low"] > 0) &
            (data["High"] >= data["Low"]) &
            (data["Open"] >= data["Low"]) &
            (data["Open"] <= data["High"]) &
            (data["Close"] >= data["Low"]) &
            (data["Close"] <= data["High"])
        ].copy()

        data.index = pd.to_datetime(data.index).tz_localize(None).normalize()

        data = data[~data.index.duplicated(keep="first")]
        data = data.sort_index()

        if len(data) > 10:

            market_data[stock] = data

            print(f"Downloaded {stock}: {len(data)} days")

    except Exception as e:

        print(f"Error downloading {stock}: {e}")


if not market_data:
    raise RuntimeError("No market data available.")

all_dates = sorted(
    set().union(
        *[set(data.index) for data in market_data.values()]
    )
)

calendar = pd.DataFrame({
    "date": all_dates
})

calendar["month"] = calendar["date"].dt.to_period("M")

monthly_dates = {
    month: list(group["date"])
    for month, group in calendar.groupby("month")
}

months = list(monthly_dates.keys())

print("\nDataset period:")
print("Start:", months[0])
print("End:", months[-1])


def get_available_trade_options(entry_date, phase):

    """
    Return valid stock and exit-date combinations
    for a particular entry date.
    """

    options = []

    holding_period = get_holding_period(phase)

    for stock, data in market_data.items():

        if entry_date not in data.index:
            continue

        stock_dates = data.index

        entry_idx = stock_dates.get_loc(entry_date)

        # Require enough future price data.
        if entry_idx + holding_period >= len(stock_dates):
            continue

        exit_date = stock_dates[entry_idx + holding_period]

        entry_price = float(
            data.loc[entry_date, "Open"]
        )

        exit_price = float(
            data.loc[exit_date, "Close"]
        )

        if entry_price <= 0 or exit_price <= 0:
            continue

        options.append({

            "stock": stock,

            "entry_date": entry_date,

            "exit_date": exit_date,

            "entry_price": entry_price,

            "exit_price": exit_price

        })

    return options


def choose_position_side(
    entry_price,
    exit_price,
    force_loss=False,
    force_win=False
):

    """
    Select LONG or SHORT.

    During deliberately injected loss events,
    choose the side that produces a loss based
    on the entry Open and exit Close.
    """

    if force_loss:

        if exit_price < entry_price:
            return "LONG"

        elif exit_price > entry_price:
            return "SHORT"

    if force_win:

        if exit_price > entry_price:
            return "LONG"

        elif exit_price < entry_price:
            return "SHORT"

    return random.choice(["LONG", "SHORT"])


def calculate_quantity(
    entry_price,
    historical_median_notional,
    revenge_trade,
    oversized_trade
):

    """
    Increase quantity after losses or during
    the deliberate position-sizing anomaly period.
    """

    base_quantity = max(1, int(round(BASE_NOTIONAL / entry_price)))

    quantity = base_quantity

    if revenge_trade:

        # Make the next position substantially
        # larger than the user's historical baseline.
        target_notional = historical_median_notional * 2

        quantity = max(
            base_quantity,
            math.ceil(target_notional / entry_price)
        )

    elif oversized_trade:

        # Deliberate occasional position-size spike.
        quantity = base_quantity * 4

    return int(quantity)


records = []
ground_truth = []
trade_counter = 1

for user_id, phase_schedule in USER_PHASE_SCHEDULES.items():
    last_exit = None
    previous_trade_was_loss = False
    historical_notionals = []

    for month_number, (month, dates) in enumerate(monthly_dates.items()):
        phase = get_phase(month_number, phase_schedule)
        target_trades = get_monthly_trade_target(phase)
        monthly_count = 0

        print(
            f"\n{user_id} | {month} | Phase: {phase} | "
            f"Target trades: {target_trades}"
        )

        while monthly_count < target_trades:
            eligible_dates = []

            for date in dates:
                entry_timestamp = pd.Timestamp(date).replace(
                    hour=9,
                    minute=15
                )

                if last_exit is not None and entry_timestamp <= last_exit:
                    continue

                options = get_available_trade_options(date, phase)
                if options:
                    eligible_dates.append(date)

            if not eligible_dates:
                break

            if phase in ["OVERTRADING", "REVENGE_TRADING"]:
                entry_date = eligible_dates[0]
            else:
                candidate_pool = eligible_dates[:min(8, len(eligible_dates))]
                entry_date = random.choice(candidate_pool)

            options = get_available_trade_options(entry_date, phase)
            if not options:
                break

            force_loss = (
                phase == "REVENGE_TRADING"
                and monthly_count % 3 == 0
            )
            if force_loss:
                loss_options = [
                    option for option in options
                    if option["entry_price"] != option["exit_price"]
                ]
                if loss_options:
                    options = loss_options
                else:
                    force_loss = False

            selected = random.choice(options)
            stock = selected["stock"]
            entry_price = selected["entry_price"]
            exit_price = selected["exit_price"]
            exit_date = selected["exit_date"]

            oversized_trade = (
                phase == "POOR_POSITION_SIZING"
                and monthly_count % 3 == 0
                and not previous_trade_was_loss
            )
            position_side = choose_position_side(
                entry_price,
                exit_price,
                force_loss,
                oversized_trade
            )
            revenge_trade = (
                phase == "REVENGE_TRADING"
                and previous_trade_was_loss
            )
            if historical_notionals:
                historical_median_notional = float(
                    np.median(historical_notionals)
                )
            else:
                historical_median_notional = (
                    entry_price
                    * max(1, int(round(BASE_NOTIONAL / entry_price)))
                )

            quantity = calculate_quantity(
                entry_price,
                historical_median_notional,
                revenge_trade,
                oversized_trade
            )

            entry_timestamp = pd.Timestamp(entry_date).replace(
                hour=9,
                minute=15
            )
            exit_timestamp = pd.Timestamp(exit_date).replace(
                hour=15,
                minute=30
            )
            stock_return_pct = (
                (exit_price - entry_price) / entry_price
            ) * 100
            trade_return_pct = (
                stock_return_pct
                if position_side == "LONG"
                else -stock_return_pct
            )
            gross_pnl = (exit_price - entry_price) * quantity
            if position_side == "SHORT":
                gross_pnl = -gross_pnl

            trade_notional = entry_price * quantity
            trade_id = f"T{trade_counter:06d}"
            records.append({
                "user_id": user_id,
                "trade_id": trade_id,
                "symbol": stock.replace(".NS", ""),
                "exchange": "NSE",
                "segment": "EQUITY",
                "instrument_type": "STOCK",
                "position_side": position_side,
                "entry_timestamp": entry_timestamp,
                "exit_timestamp": exit_timestamp,
                "entry_price": round(entry_price, 2),
                "exit_price": round(exit_price, 2),
                "quantity": quantity,
                "option_type": None,
                "strike_price": None,
                "expiry_date": None,
                "lot_size": None
            })

            actual_outcome = (
                "WIN" if gross_pnl > 0
                else "LOSS" if gross_pnl < 0
                else "BREAKEVEN"
            )
            ground_truth.append({
                "user_id": user_id,
                "trade_id": trade_id,
                "phase": phase,
                "injected_overtrading": phase == "OVERTRADING",
                "injected_revenge_pattern": revenge_trade,
                "injected_forced_loss": force_loss,
                "injected_position_size_anomaly": oversized_trade,
                "actual_outcome": actual_outcome,
                "trade_notional": round(trade_notional, 2),
                "gross_pnl": round(gross_pnl, 2)
            })

            historical_notionals.append(trade_notional)
            previous_trade_was_loss = actual_outcome == "LOSS"
            last_exit = exit_timestamp
            trade_counter += 1
            monthly_count += 1

        print(f"Generated {monthly_count} trades for {user_id} in {month}")


trades_df = pd.DataFrame(records)

ground_truth_df = pd.DataFrame(ground_truth)

if trades_df.empty:
    raise RuntimeError("No trades generated.")

trades_df = trades_df.sort_values(
    "entry_timestamp"
).reset_index(drop=True)

ground_truth_df = ground_truth_df.sort_values(
    "trade_id"
).reset_index(drop=True)



print("\n========== DATA VALIDATION ==========")

print("Total trades:", len(trades_df))

print("Unique users:", trades_df["user_id"].nunique())

print("\nTrades per month:")

trades_df["month"] = (
    trades_df["entry_timestamp"].dt.to_period("M")
)

monthly_counts = (
    trades_df.groupby("month")
    .size()
    .reset_index(name="trade_count")
)

print(monthly_counts.to_string(index=False))


# Check user count.
assert set(trades_df["user_id"].unique()) == set(USER_PHASE_SCHEDULES)

# Check timestamps.
assert (
    trades_df["exit_timestamp"]
    > trades_df["entry_timestamp"]
).all()

# Check positive prices and quantities.
assert (trades_df["entry_price"] > 0).all()

assert (trades_df["exit_price"] > 0).all()

assert (trades_df["quantity"] > 0).all()

# Check no overlapping positions.
for user_id, group in trades_df.groupby("user_id"):

    group = group.sort_values("entry_timestamp")

    entries = group["entry_timestamp"].tolist()

    exits = group["exit_timestamp"].tolist()

    for i in range(1, len(group)):

        assert entries[i] > exits[i - 1], (
            f"Overlapping positions found for {user_id}"
        )

# Check trade IDs.
assert trades_df["trade_id"].is_unique

# Check ground-truth alignment.
assert ground_truth_df["trade_id"].is_unique

assert set(trades_df["trade_id"]) == set(
    ground_truth_df["trade_id"]
)

print("\nAll validation checks passed!")


ground_truth_df["entry_timestamp"] = (
    trades_df.set_index("trade_id")["entry_timestamp"]
    .reindex(ground_truth_df["trade_id"])
    .values
)

ground_truth_df["month"] = (
    pd.to_datetime(ground_truth_df["entry_timestamp"])
    .dt.to_period("M")
)

monthly_summary = ground_truth_df.groupby(
    ["month", "phase"]
).agg(

    total_trades=("trade_id", "count"),

    overtrading_trades=(
        "injected_overtrading", "sum"
    ),

    revenge_trades=(
        "injected_revenge_pattern", "sum"
    ),

    forced_losses=(
        "injected_forced_loss", "sum"
    ),

    oversized_trades=(
        "injected_position_size_anomaly", "sum"
    )

).reset_index()

trades_df.drop(
    columns=["month"],
    errors="ignore"
).to_csv(
    OUTPUT_FILE,
    index=False
)

ground_truth_df.to_csv(
    GROUND_TRUTH_FILE,
    index=False
)

monthly_summary.to_csv(
    MONTHLY_SUMMARY_FILE,
    index=False
)


print("\n========== GROUND TRUTH ==========")

print(monthly_summary.to_string(index=False))

print("\n========== GENERATED TRADES ==========")

print(trades_df.head(10).to_string(index=False))

print("\n========== FILES SAVED ==========")

print(OUTPUT_FILE)
print(GROUND_TRUTH_FILE)
print(MONTHLY_SUMMARY_FILE)
