"""Transparent, trade-history-based trading discipline scoring."""

import numpy as np
import pandas as pd


COMPONENT_WEIGHTS = {
    "Risk management": 30,
    "Loss management": 25,
    "Trading frequency": 15,
    "Consistency": 15,
    "Portfolio concentration": 15,
}

SECTOR_BY_SYMBOL = {
    "RELIANCE": "Diversified energy and retail",
    "TCS": "Information technology",
    "INFY": "Information technology",
    "HDFCBANK": "Financials",
    "ICICIBANK": "Financials",
    "SBIN": "Financials",
    "ITC": "Consumer staples",
    "MARUTI": "Automotive",
    "LT": "Industrials",
    "BHARTIARTL": "Telecommunications",
}


def _lower_is_better_score(value, full_score_at, zero_score_at):
    if value is None or not np.isfinite(value):
        return None
    if value <= full_score_at:
        return 100.0
    if value >= zero_score_at:
        return 0.0
    return 100.0 * (zero_score_at - value) / (
        zero_score_at - full_score_at
    )


def _coefficient_of_variation(values):
    values = pd.to_numeric(values, errors="coerce").dropna()
    if len(values) < 2 or values.mean() <= 0:
        return None
    return float(values.std(ddof=0) / values.mean())


def _max_consecutive_losses(pnl):
    longest = 0
    current = 0
    for value in pnl:
        if value < 0:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _hhi_score(exposure):
    exposure = pd.to_numeric(exposure, errors="coerce").dropna()
    exposure = exposure[exposure > 0]
    if exposure.empty or exposure.sum() <= 0:
        return None, None
    shares = exposure / exposure.sum()
    hhi = float((shares ** 2).sum())
    return hhi, 100.0 * (1.0 - hhi)


def calculate_trading_discipline_score(trades):
    """Return weighted component scores and their measured indicators."""
    ordered = trades.copy()
    ordered["entry_timestamp"] = pd.to_datetime(
        ordered["entry_timestamp"], errors="coerce"
    )
    ordered["entry_trade_value"] = pd.to_numeric(
        ordered["entry_trade_value"], errors="coerce"
    )
    ordered["net_pnl"] = pd.to_numeric(ordered["net_pnl"], errors="coerce")
    ordered = ordered.dropna(subset=["entry_timestamp"]).sort_values(
        ["entry_timestamp", "trade_id"]
    ).reset_index(drop=True)

    indicators = []

    def add_indicator(component, name, observed, score, formula):
        indicators.append({
            "component": component,
            "indicator": name,
            "observed": observed,
            "score": score,
            "formula": formula,
        })

    # Risk management: position-size outliers and adverse-move proxy.
    notionals = ordered["entry_trade_value"]
    prior_median = notionals.shift(1).rolling(20, min_periods=5).median()
    sizing_ratios = (notionals / prior_median).dropna()
    sizing_score = (
        100.0 * float((sizing_ratios <= 2.0).mean())
        if not sizing_ratios.empty else None
    )
    sizing_rate = (
        float((sizing_ratios > 2.0).mean())
        if not sizing_ratios.empty else None
    )
    add_indicator(
        "Risk management",
        "Position sizing",
        (
            f"{sizing_rate:.1%} of eligible trades exceed 2x "
            "the prior-trade median"
            if sizing_rate is not None else "Not enough trade history"
        ),
        sizing_score,
        "100 x (1 - share of trades > 2x the preceding 20-trade "
        "median; minimum 5 prior trades).",
    )

    if "max_adverse_excursion_pct" in ordered:
        adverse_moves = pd.to_numeric(
            ordered["max_adverse_excursion_pct"], errors="coerce"
        ).dropna()
        adverse_moves = (-adverse_moves).clip(lower=0)
        adverse_p95 = (
            float(adverse_moves.quantile(0.95))
            if not adverse_moves.empty else None
        )
    else:
        adverse_p95 = None
    adverse_score = _lower_is_better_score(adverse_p95, 0.0, 10.0)
    add_indicator(
        "Risk management",
        "Per-trade adverse-move proxy",
        (
            f"95th percentile adverse move: {adverse_p95:.2f}%"
            if adverse_p95 is not None else "Unavailable"
        ),
        adverse_score,
        "100 x (1 - min(95th-percentile adverse excursion / 10%, 1)); "
        "market-move proxy, not account-level risk.",
    )

    # Loss management: realized drawdown, loss streaks, and post-loss sizing.
    pnl = ordered["net_pnl"].dropna()
    if not pnl.empty and notionals.sum(skipna=True) > 0:
        equity_curve = pnl.cumsum()
        running_peak = pd.concat(
            [pd.Series([0.0]), equity_curve.reset_index(drop=True)]
        ).cummax().iloc[1:].reset_index(drop=True)
        drawdown = running_peak - equity_curve.reset_index(drop=True)
        drawdown_pct = (
            float(drawdown.max())
            / float(notionals.clip(lower=0).sum())
            * 100
        )
    else:
        drawdown_pct = None
    drawdown_score = _lower_is_better_score(drawdown_pct, 1.0, 5.0)
    add_indicator(
        "Loss management",
        "Maximum realized drawdown",
        (
            f"{drawdown_pct:.2f}% of cumulative traded notional"
            if drawdown_pct is not None else "Unavailable"
        ),
        drawdown_score,
        "Peak-to-trough cumulative net P&L decline / total entry "
        "notional; full score at <=1%, zero at >=5%.",
    )

    loss_streak = _max_consecutive_losses(pnl)
    streak_score = _lower_is_better_score(loss_streak, 2, 8)
    add_indicator(
        "Loss management",
        "Consecutive losses",
        f"Maximum streak: {loss_streak}",
        streak_score,
        "Full score for <=2 consecutive losses; zero at >=8; linear "
        "between these limits.",
    )

    eligible_after_loss = 0
    increased_after_loss = 0
    for index in range(1, len(ordered)):
        previous = ordered.iloc[index - 1]
        current = ordered.iloc[index]
        if pd.isna(previous["net_pnl"]) or previous["net_pnl"] >= 0:
            continue
        if pd.isna(previous["entry_trade_value"]) or pd.isna(
            current["entry_trade_value"]
        ):
            continue
        eligible_after_loss += 1
        if (
            current["symbol"] == previous["symbol"]
            and current["entry_trade_value"]
            > previous["entry_trade_value"] * 1.2
        ):
            increased_after_loss += 1
    loss_averaging_rate = (
        increased_after_loss / eligible_after_loss
        if eligible_after_loss else None
    )
    add_indicator(
        "Loss management",
        "Post-loss same-symbol size increase",
        (
            f"{increased_after_loss}/{eligible_after_loss} "
            f"eligible follow-up trades ({loss_averaging_rate:.1%})"
            if loss_averaging_rate is not None else "No eligible follow-up trades"
        ),
        (
            100.0 * (1.0 - loss_averaging_rate)
            if loss_averaging_rate is not None else None
        ),
        "100 x (1 - share of next trades after a loss that repeat the "
        "same symbol at >1.2x the prior notional); proxy, not true "
        "intratrade averaging.",
    )

    # Trading frequency: weekday-normalized rate and peak monthly activity.
    valid_dates = ordered["entry_timestamp"].dropna()
    if not valid_dates.empty:
        trading_days = max(
            len(pd.bdate_range(
                valid_dates.min().normalize(),
                valid_dates.max().normalize(),
            )),
            1,
        )
        trades_per_weekday = len(ordered) / trading_days
        daily_activity_score = _lower_is_better_score(
            trades_per_weekday, 0.2, 1.0
        )
        monthly_counts = ordered.groupby(
            ordered["entry_timestamp"].dt.to_period("M")
        ).size()
        peak_month = int(monthly_counts.max())
        peak_month_score = _lower_is_better_score(peak_month, 4, 12)
    else:
        trades_per_weekday = None
        daily_activity_score = None
        peak_month = None
        peak_month_score = None
    add_indicator(
        "Trading frequency",
        "Trades per weekday",
        (
            f"{trades_per_weekday:.3f} trades per weekday"
            if trades_per_weekday is not None else "Unavailable"
        ),
        daily_activity_score,
        "Linear score: full at <=0.2 trades/weekday; zero at >=1.0.",
    )
    add_indicator(
        "Trading frequency",
        "Peak monthly trade count",
        f"{peak_month} trades" if peak_month is not None else "Unavailable",
        peak_month_score,
        "Linear score: full at <=4 trades/month; zero at >=12.",
    )

    # Consistency: variation in monthly activity and typical position size.
    if not valid_dates.empty:
        month_index = pd.period_range(
            valid_dates.min().to_period("M"),
            valid_dates.max().to_period("M"),
            freq="M",
        )
        monthly_counts = ordered.groupby(
            ordered["entry_timestamp"].dt.to_period("M")
        ).size().reindex(month_index, fill_value=0)
        frequency_cv = _coefficient_of_variation(monthly_counts)
        monthly_median_size = ordered.groupby(
            ordered["entry_timestamp"].dt.to_period("M")
        )["entry_trade_value"].median()
        size_cv = _coefficient_of_variation(monthly_median_size)
    else:
        frequency_cv = None
        size_cv = None
    add_indicator(
        "Consistency",
        "Monthly frequency variability",
        f"CV: {frequency_cv:.2f}" if frequency_cv is not None else "Unavailable",
        _lower_is_better_score(frequency_cv, 0.2, 1.0),
        "Coefficient of variation (std / mean) of monthly trade counts, "
        "including zero-trade months; full at <=0.2, zero at >=1.0.",
    )
    add_indicator(
        "Consistency",
        "Monthly position-size variability",
        f"CV: {size_cv:.2f}" if size_cv is not None else "Unavailable",
        _lower_is_better_score(size_cv, 0.2, 1.0),
        "Coefficient of variation (std / mean) of monthly median trade "
        "notional; full at <=0.2, zero at >=1.0.",
    )

    # Portfolio concentration: inverse HHI on trade-notional allocations.
    exposure = ordered[["symbol", "entry_trade_value"]].dropna().copy()
    exposure = exposure[exposure["entry_trade_value"] > 0]
    if not exposure.empty:
        exposure["symbol"] = (
            exposure["symbol"].astype(str).str.strip().str.upper()
            .str.replace(r"\.NS$", "", regex=True)
        )
        stock_exposure = exposure.groupby("symbol")["entry_trade_value"].sum()
        stock_hhi, stock_score = _hhi_score(stock_exposure)
        exposure["sector"] = exposure["symbol"].map(SECTOR_BY_SYMBOL)
        exposure["sector"] = exposure["sector"].fillna(
            "Unmapped: " + exposure["symbol"]
        )
        sector_exposure = exposure.groupby("sector")["entry_trade_value"].sum()
        sector_hhi, sector_score = _hhi_score(sector_exposure)
    else:
        stock_hhi = stock_score = sector_hhi = sector_score = None
    add_indicator(
        "Portfolio concentration",
        "Stock concentration",
        f"HHI: {stock_hhi:.3f}" if stock_hhi is not None else "Unavailable",
        stock_score,
        "100 x (1 - sum of squared stock shares of total entry notional).",
    )
    add_indicator(
        "Portfolio concentration",
        "Sector concentration",
        f"HHI: {sector_hhi:.3f}" if sector_hhi is not None else "Unavailable",
        sector_score,
        "100 x (1 - sum of squared sector shares of total entry notional); "
        "unmapped symbols are treated as separate sectors.",
    )

    component_scores = []
    weighted_score = 0.0
    available_weight = 0
    for component, weight in COMPONENT_WEIGHTS.items():
        component_indicators = [
            row["score"] for row in indicators
            if row["component"] == component and row["score"] is not None
        ]
        score = (
            float(np.mean(component_indicators))
            if component_indicators else None
        )
        component_scores.append({
            "component": component,
            "weight": weight,
            "score": score,
            "scored_indicators": len(component_indicators),
            "total_indicators": sum(
                row["component"] == component for row in indicators
            ),
        })
        if score is not None:
            weighted_score += weight * score
            available_weight += weight

    overall_score = (
        weighted_score / available_weight
        if available_weight else None
    )
    scored_count = sum(row["score"] is not None for row in indicators)

    return {
        "overall_score": overall_score,
        "component_scores": component_scores,
        "indicators": indicators,
        "scored_indicators": scored_count,
        "total_indicators": len(indicators),
        "available_weight": available_weight,
    }
