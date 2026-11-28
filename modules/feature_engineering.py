import pandas as pd
import numpy as np
import yfinance as yf
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csv"
INPUT_FILE = CSV_DIR / "synthetic_trading_history.csv"
OUTPUT_FILE = CSV_DIR / "processed_trading_history.csv"

NIFTY_TICKER = "^NSEI"
VIX_TICKER = "^INDIAVIX"
USDINR_TICKER = "INR=X"

LOOKBACK_DAYS = 120


BROKERAGE_RATE = 0.0003       # 0.03%
BROKERAGE_CAP = 20.0           # Rs. 20 per order

STT_RATE = 0.001               # 0.1%
EXCHANGE_RATE = 0.0000307      # 0.00307%
SEBI_RATE = 0.000001           # Rs. 10 per crore
STAMP_DUTY_RATE = 0.00015     # 0.015%
GST_RATE = 0.18                # 18%


print("Loading trading dataset...")

trades = pd.read_csv(INPUT_FILE)

required_columns = [
    "user_id",
    "trade_id",
    "symbol",
    "position_side",
    "entry_timestamp",
    "exit_timestamp",
    "entry_price",
    "exit_price",
    "quantity"
]

missing_columns = set(required_columns) - set(trades.columns)

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

trades["entry_timestamp"] = pd.to_datetime(
    trades["entry_timestamp"]
)

trades["exit_timestamp"] = pd.to_datetime(
    trades["exit_timestamp"]
)

for col in ["entry_price", "exit_price", "quantity"]:
    trades[col] = pd.to_numeric(
        trades[col], errors="coerce"
    )

trades["symbol"] = trades["symbol"].astype(str).str.strip()

trades["position_side"] = (
    trades["position_side"].astype(str).str.upper()
)

if trades[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in required trade columns."
    )

if not trades["position_side"].isin(["LONG", "SHORT"]).all():
    raise ValueError("Invalid position_side. Expected LONG or SHORT.")

if (
    (trades["entry_price"] <= 0).any()
    or (trades["exit_price"] <= 0).any()
    or (trades["quantity"] <= 0).any()
):
    raise ValueError("Prices and quantities must be positive.")

if (trades["exit_timestamp"] <= trades["entry_timestamp"]).any():
    raise ValueError("Found trades with invalid entry/exit timestamps.")

trades = trades.sort_values(
    ["user_id", "entry_timestamp"]
).reset_index(drop=True)


# Download extra history for technical indicators
start_date = (
    trades["entry_timestamp"].min().normalize()
    - pd.Timedelta(days=LOOKBACK_DAYS)
)

end_date = (
    trades["exit_timestamp"].max().normalize()
    + pd.Timedelta(days=2)
)

print("Dataset rows:", len(trades))
print("Historical data start:", start_date.date())
print("Historical data end:", end_date.date())



def normalize_ticker(ticker):

    ticker = str(ticker).strip().upper()

    # Preserve index tickers such as ^NSEI
    if ticker.startswith("^"):
        return ticker

    # Add NSE suffix to equity tickers
    if not ticker.endswith(".NS"):
        ticker += ".NS"

    return ticker


def download_data(ticker, auto_adjust=True):

    print(f"Downloading {ticker}...")

    try:

        df = yf.download(
            ticker,
            start=start_date.strftime("%Y-%m-%d"),
            end=end_date.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=auto_adjust,
            progress=False,
            threads=False
        )

        if df.empty:
            print(f"WARNING: No data available for {ticker}")
            return None

        # Handle yfinance MultiIndex columns
        if isinstance(df.columns, pd.MultiIndex):

            if ticker in df.columns.get_level_values(-1):
                df = df.xs(
                    ticker,
                    axis=1,
                    level=-1
                )

            elif ticker in df.columns.get_level_values(0):
                df = df.xs(
                    ticker,
                    axis=1,
                    level=0
                )

            else:
                df.columns = df.columns.get_level_values(0)

        df.columns = [
            str(col).lower() for col in df.columns
        ]

        required = ["open", "high", "low", "close", "volume"]

        missing = set(required) - set(df.columns)

        if missing:
            print(
                f"WARNING: Missing columns for {ticker}: {missing}"
            )
            return None

        df = df[required].copy()

        # Normalize date index
        df.index = pd.to_datetime(df.index)

        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df.index = df.index.normalize()

        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()

        df = df.dropna(subset=["open", "high", "low", "close"])

        if df.empty:
            return None

        print(
            f"Downloaded {ticker}: {len(df)} days "
            f"({df.index.min().date()} to {df.index.max().date()})"
        )

        return df

    except Exception as e:

        print(f"ERROR downloading {ticker}: {e}")
        return None



def calculate_indicators(df):

    df = df.copy()

    close = df["close"]

    df["return_1d"] = close.pct_change()

    df["return_5d"] = close.pct_change(5)

    df["return_20d"] = close.pct_change(20)

    df["volatility_20d"] = (
        df["return_1d"].rolling(20).std()
        * np.sqrt(252)
    )

    delta = close.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    rs = avg_gain / avg_loss

    df["rsi_14"] = 100 - (100 / (1 + rs))

    df.loc[
        (avg_loss == 0) & (avg_gain > 0),
        "rsi_14"
    ] = 100

    df.loc[
        (avg_loss == 0) & (avg_gain == 0),
        "rsi_14"
    ] = 50

    df["sma_20"] = close.rolling(20).mean()

    df["sma_50"] = close.rolling(50).mean()

    avg_volume = df["volume"].rolling(20).mean()

    df["volume_ratio"] = (
        df["volume"]
        / avg_volume.replace(0, np.nan)
    )

    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - previous_close).abs(),
            (df["low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    df["atr_14"] = true_range.ewm(
        alpha=1 / 14,
        min_periods=14,
        adjust=False
    ).mean()

    return df

stock_data = {}

for symbol in trades["symbol"].unique():

    ticker = normalize_ticker(symbol)

    df = download_data(ticker)

    if df is not None:

        stock_data[symbol] = calculate_indicators(df)


# NIFTY 50
nifty_raw = download_data(NIFTY_TICKER)

nifty = (
    calculate_indicators(nifty_raw)
    if nifty_raw is not None
    else None
)


# INDIA VIX
vix_raw = download_data(VIX_TICKER)

if vix_raw is not None:

    vix = vix_raw[["close"]].rename(
        columns={"close": "india_vix"}
    )

else:
    vix = None


# USD/INR
usdinr_raw = download_data(
    USDINR_TICKER,
    auto_adjust=False
)

if usdinr_raw is not None:

    usdinr = usdinr_raw[["close"]].copy()

    usdinr["return_1d"] = usdinr["close"].pct_change()

    usdinr["return_5d"] = usdinr["close"].pct_change(5)

    usdinr["return_20d"] = usdinr["close"].pct_change(20)

else:
    usdinr = None

STOCK_FEATURES = [
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_20d",
    "rsi_14",
    "sma_20",
    "sma_50",
    "volume_ratio",
    "atr_14"
]

MARKET_FEATURES = [
    "return_1d",
    "return_5d",
    "return_20d",
    "volatility_20d",
    "rsi_14"
]

FX_FEATURES = [
    "close",
    "return_1d",
    "return_5d",
    "return_20d"
]

def get_asof_value(df, date, column, strict=False):

    if df is None or column not in df.columns:
        return np.nan

    date = pd.Timestamp(date).normalize()

    if strict:
        # Latest observation strictly before the date
        idx = df.index.searchsorted(
            date,
            side="left"
        ) - 1

    else:
        # Latest observation on or before the date
        idx = df.index.searchsorted(
            date,
            side="right"
        ) - 1

    if idx < 0:
        return np.nan

    return df.iloc[idx][column]

for feature in STOCK_FEATURES:

    trades[f"entry_stock_{feature}"] = np.nan

    trades[f"exit_stock_{feature}"] = np.nan


for feature in MARKET_FEATURES:

    trades[f"entry_nifty_{feature}"] = np.nan

    trades[f"exit_nifty_{feature}"] = np.nan


for feature in FX_FEATURES:

    trades[f"entry_usdinr_{feature}"] = np.nan

    trades[f"exit_usdinr_{feature}"] = np.nan


trades["entry_india_vix"] = np.nan

trades["exit_india_vix"] = np.nan

print("\nCalculating market features...")

for i, trade in trades.iterrows():

    symbol = trade["symbol"]

    entry_date = trade["entry_timestamp"].normalize()

    exit_date = trade["exit_timestamp"].normalize()


    df = stock_data.get(symbol)

    if df is not None:

        for feature in STOCK_FEATURES:

            trades.at[
                i, f"entry_stock_{feature}"
            ] = get_asof_value(
                df,
                entry_date,
                feature,
                strict=True
            )

            trades.at[
                i, f"exit_stock_{feature}"
            ] = get_asof_value(
                df,
                exit_date,
                feature
            )

    for feature in MARKET_FEATURES:

        trades.at[
            i, f"entry_nifty_{feature}"
        ] = get_asof_value(
            nifty,
            entry_date,
            feature,
            strict=True
        )

        trades.at[
            i, f"exit_nifty_{feature}"
        ] = get_asof_value(
            nifty,
            exit_date,
            feature
        )

    trades.at[i, "entry_india_vix"] = get_asof_value(
        vix,
        entry_date,
        "india_vix",
        strict=True
    )

    trades.at[i, "exit_india_vix"] = get_asof_value(
        vix,
        exit_date,
        "india_vix"
    )

    for feature in FX_FEATURES:

        trades.at[
            i, f"entry_usdinr_{feature}"
        ] = get_asof_value(
            usdinr,
            entry_date,
            feature,
            strict=True
        )

        trades.at[
            i, f"exit_usdinr_{feature}"
        ] = get_asof_value(
            usdinr,
            exit_date,
            feature
        )


# Rename currency close columns
trades.rename(
    columns={
        "entry_usdinr_close": "entry_usdinr",
        "exit_usdinr_close": "exit_usdinr"
    },
    inplace=True
)


print("\nCalculating trade outcome features...")

# Underlying stock return, irrespective of position side
trades["stock_return_pct"] = (
    (trades["exit_price"] - trades["entry_price"])
    / trades["entry_price"]
) * 100


# Directional trade return
trades["trade_return_pct"] = np.where(
    trades["position_side"] == "LONG",
    trades["stock_return_pct"],
    -trades["stock_return_pct"]
)


# Calendar holding period
trades["holding_period_days"] = (
    trades["exit_timestamp"].dt.normalize()
    - trades["entry_timestamp"].dt.normalize()
).dt.days


# Trading sessions held, counting entry and exit sessions
trades["holding_period_sessions"] = np.nan


trades["max_favorable_excursion_pct"] = np.nan

trades["max_adverse_excursion_pct"] = np.nan


for i, trade in trades.iterrows():

    symbol = trade["symbol"]

    df = stock_data.get(symbol)

    if df is None:
        continue

    entry_date = trade["entry_timestamp"].normalize()

    exit_date = trade["exit_timestamp"].normalize()

    period = df.loc[entry_date:exit_date]

    if period.empty:
        continue

    entry_price = trade["entry_price"]

    side = trade["position_side"]

    # Number of daily bars included in the holding period
    trades.at[
        i, "holding_period_sessions"
    ] = len(period)

    if side == "LONG":

        favorable = (
            period["high"].max() - entry_price
        ) / entry_price * 100

        adverse = (
            period["low"].min() - entry_price
        ) / entry_price * 100

    else:

        favorable = (
            entry_price - period["low"].min()
        ) / entry_price * 100

        adverse = (
            entry_price - period["high"].max()
        ) / entry_price * 100

    trades.at[
        i, "max_favorable_excursion_pct"
    ] = favorable

    trades.at[
        i, "max_adverse_excursion_pct"
    ] = adverse


def calculate_order_cost(turnover, side):

    side = side.upper()

    brokerage = min(
        turnover * BROKERAGE_RATE,
        BROKERAGE_CAP
    )

    exchange_charge = turnover * EXCHANGE_RATE

    sebi_charge = turnover * SEBI_RATE

    # Delivery STT: both buy and sell
    stt = turnover * STT_RATE

    # Stamp duty: buy side only
    stamp_duty = (
        turnover * STAMP_DUTY_RATE
        if side == "BUY"
        else 0.0
    )

    # GST on brokerage + exchange + SEBI charges
    gst = GST_RATE * (
        brokerage
        + exchange_charge
        + sebi_charge
    )

    total = (
        brokerage
        + exchange_charge
        + sebi_charge
        + stt
        + stamp_duty
        + gst
    )

    return {
        "brokerage": brokerage,
        "exchange_charge": exchange_charge,
        "sebi_charge": sebi_charge,
        "stt": stt,
        "stamp_duty": stamp_duty,
        "gst": gst,
        "total": total
    }


print("\nCalculating transaction costs...")

COST_COMPONENTS = [
    "brokerage",
    "exchange_charge",
    "sebi_charge",
    "stt",
    "stamp_duty",
    "gst"
]

for component in COST_COMPONENTS:

    trades[f"entry_{component}"] = 0.0

    trades[f"exit_{component}"] = 0.0


trades["entry_transaction_cost"] = 0.0

trades["exit_transaction_cost"] = 0.0


for i, trade in trades.iterrows():

    entry_turnover = (
        trade["entry_price"] * trade["quantity"]
    )

    exit_turnover = (
        trade["exit_price"] * trade["quantity"]
    )

    position_side = trade["position_side"]

    if position_side == "LONG":

        entry_side = "BUY"

        exit_side = "SELL"

    else:

        entry_side = "SELL"

        exit_side = "BUY"

    entry_cost = calculate_order_cost(
        entry_turnover,
        entry_side
    )

    exit_cost = calculate_order_cost(
        exit_turnover,
        exit_side
    )

    for component in COST_COMPONENTS:

        trades.at[
            i, f"entry_{component}"
        ] = entry_cost[component]

        trades.at[
            i, f"exit_{component}"
        ] = exit_cost[component]

    trades.at[
        i, "entry_transaction_cost"
    ] = entry_cost["total"]

    trades.at[
        i, "exit_transaction_cost"
    ] = exit_cost["total"]


print("\nCalculating P&L...")

# Trade value at entry and exit
trades["entry_trade_value"] = (
    trades["entry_price"] * trades["quantity"]
)

trades["exit_trade_value"] = (
    trades["exit_price"] * trades["quantity"]
)


# Total costs
trades["total_transaction_cost"] = (
    trades["entry_transaction_cost"]
    + trades["exit_transaction_cost"]
)


# Gross P&L
trades["gross_pnl"] = (
    trades["exit_price"] - trades["entry_price"]
) * trades["quantity"]


# Adjust for short positions
trades.loc[
    trades["position_side"] == "SHORT",
    "gross_pnl"
] *= -1


# Net P&L
trades["net_pnl"] = (
    trades["gross_pnl"]
    - trades["total_transaction_cost"]
)


# Gross and net returns
trades["gross_return_pct"] = (
    trades["gross_pnl"]
    / trades["entry_trade_value"]
) * 100

trades["net_return_pct"] = (
    trades["net_pnl"]
    / trades["entry_trade_value"]
) * 100


print("\nValidating final dataset...")

print("Original trade count:", len(trades))

print("Final feature count:", len(trades.columns))


# Check duplicate trade IDs
print(
    "Duplicate trade IDs:",
    trades["trade_id"].duplicated().sum()
)


# Check P&L consistency
expected_net_pnl = (
    trades["gross_pnl"]
    - trades["total_transaction_cost"]
)

pnl_errors = (
    trades["net_pnl"] - expected_net_pnl
).abs().gt(0.000001).sum()

print("P&L calculation errors:", pnl_errors)


# Download summary
print("\nDownload summary:")

for symbol in trades["symbol"].unique():

    if symbol in stock_data:

        print(
            symbol,
            "Downloaded:",
            len(stock_data[symbol])
        )

    else:

        print(symbol, "NOT AVAILABLE")


print("\nIndex availability:")

print("NIFTY:", nifty is not None)

print("India VIX:", vix is not None)

print("USD/INR:", usdinr is not None)


# Missing-value report
print("\nTop 25 missing-value columns:")

missing_report = (
    trades.isnull()
    .sum()
    .sort_values(ascending=False)
)

print(missing_report.head(25))


trades.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n===================================")
print("FEATURE ENGINEERING COMPLETED")
print("===================================")

print("Output file:", OUTPUT_FILE)

print("Rows:", len(trades))

print("Columns:", len(trades.columns))


print("\nP&L summary:")

print(
    trades[
        [
            "gross_pnl",
            "total_transaction_cost",
            "net_pnl",
            "net_return_pct"
        ]
    ].describe()
)


print("\nSample processed data:")

print(trades.head())
