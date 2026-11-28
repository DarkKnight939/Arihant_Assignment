import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from modules.personalized_report import (
    DEFAULT_GROQ_MODEL,
    ReportGenerationError,
    build_personalized_pdf,
    build_report_stats,
    generate_ai_insights,
)
from modules.trading_discipline import calculate_trading_discipline_score

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "csv"
MODULES_DIR = ROOT / "modules"
RESULTS_DIR = ROOT / "results"
REQUIRED_COLUMNS = {
    "user_id",
    "trade_id",
    "symbol",
    "entry_timestamp",
    "exit_timestamp",
    "entry_trade_value",
    "net_pnl",
    "total_transaction_cost",
    "holding_period_days",
}


def format_value(value, format_string):
    if pd.isna(value):
        return "N/A"
    if np.isinf(value):
        return "Infinite" if value > 0 else "-Infinite"
    return format_string.format(value)


def as_bool(value):
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value) if pd.notna(value) else False


def load_optional_csv(path):
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def ensure_user_analysis(user_id):
    output_dir = RESULTS_DIR / f"ensemble_analysis_{user_id}"
    events_file = output_dir / "anomaly_events.csv"
    classification_file = output_dir / "user_behaviour_classification.csv"
    if events_file.exists() and classification_file.exists():
        return output_dir

    environment = os.environ.copy()
    environment["TRADING_USER_ID"] = str(user_id)
    with st.spinner(f"Analyzing {user_id}..."):
        subprocess.run(
            [sys.executable, str(MODULES_DIR / "anomaly_detection.py")],
            cwd=ROOT,
            env=environment,
            check=True,
        )
    return output_dir


def ensure_analysis_data():
    trades_path = CSV_DIR / "processed_trading_history.csv"
    features_path = CSV_DIR / "user_level_features.csv"
    if trades_path.exists() and features_path.exists():
        return

    from app import prepare_data

    with st.spinner(
        "Preparing analysis data. The first run may take a few minutes."
    ):
        prepare_data()


def make_monthly_summary(trades):
    monthly = trades.copy()
    monthly["month"] = monthly["exit_timestamp"].dt.to_period("M").astype(str)
    return (
        monthly.groupby("month", as_index=False)
        .agg(
            net_pnl=("net_pnl", "sum"),
            trades=("trade_id", "count"),
            transaction_cost=("total_transaction_cost", "sum"),
        )
        .sort_values("month")
    )


def show_dashboard():
    st.set_page_config(
        page_title="Trading Behaviour Dashboard",
        page_icon="📊",
        layout="wide",
    )
    st.title("Trading Behaviour Dashboard")
    st.caption(
        "Explore performance, risk patterns, and detected trading behaviour."
    )

    ensure_analysis_data()
    trades_path = CSV_DIR / "processed_trading_history.csv"
    features_path = CSV_DIR / "user_level_features.csv"
    if not trades_path.exists() or not features_path.exists():
        st.error(
            "Analysis data could not be prepared. Check the application logs."
        )
        st.stop()

    all_trades = pd.read_csv(trades_path)
    missing_columns = REQUIRED_COLUMNS - set(all_trades.columns)
    if missing_columns:
        st.error(f"Processed trade data is missing columns: {sorted(missing_columns)}")
        st.stop()

    all_trades["entry_timestamp"] = pd.to_datetime(
        all_trades["entry_timestamp"], errors="coerce"
    )
    all_trades["exit_timestamp"] = pd.to_datetime(
        all_trades["exit_timestamp"], errors="coerce"
    )
    numeric_columns = [
        "quantity",
        "net_pnl",
        "gross_pnl",
        "total_transaction_cost",
        "entry_trade_value",
        "holding_period_days",
        "net_return_pct",
        "max_adverse_excursion_pct",
    ]
    for column in numeric_columns:
        if column in all_trades:
            all_trades[column] = pd.to_numeric(
                all_trades[column], errors="coerce"
            )

    user_ids = sorted(all_trades["user_id"].dropna().astype(str).unique())
    if not user_ids:
        st.error("No users were found in the processed trade data.")
        st.stop()

    selected_user = st.sidebar.selectbox("Select a user", user_ids)
    trades = all_trades[
        all_trades["user_id"].astype(str) == selected_user
    ].copy()
    trades = trades.dropna(subset=["entry_timestamp", "exit_timestamp"])
    trades = trades.sort_values("exit_timestamp").reset_index(drop=True)
    if trades.empty:
        st.warning("There are no valid trades for this user.")
        st.stop()
    discipline_scores = calculate_trading_discipline_score(trades)

    features = pd.read_csv(features_path)
    if "user_id" not in features:
        st.error("User-level feature data does not contain a user_id column.")
        st.stop()
    matching_features = features[
        features["user_id"].astype(str) == selected_user
    ]
    feature = matching_features.iloc[0] if not matching_features.empty else pd.Series(dtype=object)

    output_dir = ensure_user_analysis(selected_user)
    events = load_optional_csv(output_dir / "anomaly_events.csv")
    classification = load_optional_csv(
        output_dir / "user_behaviour_classification.csv"
    )
    classification_row = (
        classification.iloc[0] if not classification.empty else pd.Series(dtype=object)
    )

    win_rate = feature.get("win_rate_pct", np.nan)
    if pd.isna(win_rate):
        win_rate = (trades["net_pnl"] > 0).mean() * 100
    net_pnl = trades["net_pnl"].sum()
    total_cost = trades["total_transaction_cost"].sum()
    profit_factor = feature.get("profit_factor", np.nan)

    st.sidebar.metric("Trades in view", f"{len(trades):,}")
    st.sidebar.caption(
        f"{trades['entry_timestamp'].min():%d %b %Y} – "
        f"{trades['exit_timestamp'].max():%d %b %Y}"
    )

    (
        summary_tab,
        performance_tab,
        behaviour_tab,
        discipline_tab,
        trades_tab,
        report_tab,
    ) = st.tabs(
        [
            "Overview",
            "Performance & charts",
            "Risk & anomalies",
            "Trading discipline",
            "Trade history",
            "Personalized report",
        ]
    )

    with summary_tab:
        first_row = st.columns(4)
        first_row[0].metric("Net P&L", format_value(net_pnl, "₹{:,.2f}"))
        first_row[1].metric("Win rate", format_value(win_rate, "{:.1f}%"))
        first_row[2].metric("Profit factor", format_value(profit_factor, "{:.2f}"))
        first_row[3].metric("Total trading costs", format_value(total_cost, "₹{:,.2f}"))

        second_row = st.columns(4)
        second_row[0].metric(
            "Total trades", f"{int(feature.get('total_trades', len(trades))):,}"
        )
        second_row[1].metric(
            "Average holding period",
            format_value(
                feature.get("avg_holding_period_days", trades["holding_period_days"].mean()),
                "{:.1f} days",
            ),
        )
        second_row[2].metric(
            "Average trade value",
            format_value(feature.get("avg_trade_value", trades["entry_trade_value"].mean()), "₹{:,.2f}"),
        )
        second_row[3].metric("Detected events", f"{len(events):,}")

        monthly = make_monthly_summary(trades)
        if not monthly.empty:
            fig = px.bar(
                monthly,
                x="month",
                y="net_pnl",
                color="net_pnl",
                color_continuous_scale=["#c2413b", "#d9a441", "#2c8a67"],
                title="Monthly net P&L",
                labels={"month": "Month", "net_pnl": "Net P&L (INR)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        if not classification_row.empty:
            st.subheader("Behaviour summary")
            behavior_labels = {
                "overtrading": "Overtrading",
                "repeated_losses": "Repeated losses",
                "revenge_trading": "Revenge trading",
                "poor_position_sizing": "Position sizing",
                "poor_profit_loss_ratio": "Profit/loss balance",
                "deteriorating_performance": "Recent performance",
            }
            flagged = [
                label
                for column, label in behavior_labels.items()
                if as_bool(classification_row.get(column, False))
            ]
            if flagged:
                st.warning("Review these patterns: " + ", ".join(flagged))
            else:
                st.success("No behaviour patterns were flagged for this user.")

    with performance_tab:
        left, right = st.columns(2)
        equity = trades[["exit_timestamp", "net_pnl"]].copy()
        equity["cumulative_net_pnl"] = equity["net_pnl"].cumsum()
        equity["running_peak"] = equity["cumulative_net_pnl"].cummax().clip(lower=0)
        equity["drawdown"] = equity["cumulative_net_pnl"] - equity["running_peak"]

        with left:
            fig = px.line(
                equity,
                x="exit_timestamp",
                y="cumulative_net_pnl",
                title="Realized cumulative net P&L",
                labels={
                    "exit_timestamp": "Exit date",
                    "cumulative_net_pnl": "Cumulative net P&L (INR)",
                },
            )
            fig.add_hline(y=0, line_dash="dash", line_color="gray")
            st.plotly_chart(fig, use_container_width=True)

        with right:
            fig = px.area(
                equity,
                x="exit_timestamp",
                y="drawdown",
                title="Realized P&L drawdown",
                labels={"exit_timestamp": "Exit date", "drawdown": "Drawdown (INR)"},
                color_discrete_sequence=["#d45a50"],
            )
            st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            fig = px.histogram(
                trades,
                x="net_pnl",
                nbins=30,
                color_discrete_sequence=["#4779a8"],
                title="Trade outcome distribution",
                labels={"net_pnl": "Net P&L per trade (INR)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            monthly = make_monthly_summary(trades)
            fig = px.bar(
                monthly,
                x="month",
                y="trades",
                title="Trade frequency by month",
                labels={"month": "Month", "trades": "Trades"},
            )
            st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            holding_data = trades.dropna(subset=["holding_period_days"])
            fig = px.histogram(
                holding_data,
                x="holding_period_days",
                color="trade_outcome" if "trade_outcome" in trades else None,
                nbins=20,
                title="Holding period distribution",
                labels={"holding_period_days": "Holding period (days)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            symbol_values = (
                trades.groupby("symbol", as_index=False)["entry_trade_value"]
                .sum()
                .sort_values("entry_trade_value", ascending=False)
            )
            fig = px.bar(
                symbol_values,
                x="symbol",
                y="entry_trade_value",
                title="Trading value by symbol",
                labels={"symbol": "Symbol", "entry_trade_value": "Trade value (INR)"},
            )
            st.plotly_chart(fig, use_container_width=True)

        costs = trades[["exit_timestamp", "total_transaction_cost"]].copy()
        costs["cumulative_cost"] = costs["total_transaction_cost"].cumsum()
        fig = px.line(
            costs,
            x="exit_timestamp",
            y="cumulative_cost",
            title="Cumulative transaction costs",
            labels={"exit_timestamp": "Exit date", "cumulative_cost": "Costs (INR)"},
        )
        st.plotly_chart(fig, use_container_width=True)

    with behaviour_tab:
        st.subheader("Detected behaviour")
        if classification_row.empty:
            st.info("No behaviour classification is available for this user.")
        else:
            behavior_labels = {
                "overtrading": "Overtrading",
                "repeated_losses": "Repeated losses",
                "revenge_trading": "Revenge trading",
                "poor_position_sizing": "Poor position sizing",
                "poor_profit_loss_ratio": "Poor profit/loss ratio",
                "deteriorating_performance": "Deteriorating performance",
            }
            for column, label in behavior_labels.items():
                if as_bool(classification_row.get(column, False)):
                    st.warning(f"{label}: flagged")
                else:
                    st.success(f"{label}: not flagged")

        st.subheader("Anomaly events")
        if events.empty:
            st.info("No anomaly events were detected for this user.")
        else:
            if "timestamp" in events:
                events["timestamp"] = pd.to_datetime(
                    events["timestamp"], errors="coerce"
                )
                events = events.sort_values("timestamp", ascending=False)
            if "behaviour" in events:
                event_counts = (
                    events["behaviour"]
                    .value_counts()
                    .rename_axis("behaviour")
                    .reset_index(name="events")
                )
                fig = px.bar(
                    event_counts,
                    x="behaviour",
                    y="events",
                    title="Events by behaviour",
                    labels={"behaviour": "Behaviour", "events": "Event count"},
                )
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(events, use_container_width=True, hide_index=True)

    with discipline_tab:
        st.subheader("Transparent trading discipline score")
        st.caption(
            "Higher scores indicate healthier observed trading patterns; "
            "this is a trade-history proxy, not financial advice."
        )

        overall_score = discipline_scores["overall_score"]
        scoreable_components = [
            component for component in discipline_scores["component_scores"]
            if component["score"] is not None
        ]
        scoreable_indicators = [
            indicator for indicator in discipline_scores["indicators"]
            if indicator["score"] is not None
        ]
        if overall_score is None:
            st.info("A score could not be calculated for these trades.")
        else:
            st.metric("Overall score", f"{overall_score:.1f} / 100")
            st.progress(int(round(overall_score)))

        component_columns = st.columns(5)
        for column, component in zip(
            component_columns, scoreable_components
        ):
            column.metric(
                component["component"],
                f"{component['score']:.1f} / 100",
            )
            column.caption(f"Weight {component['weight']}%")

        st.markdown("#### Indicator scores and calculations")
        indicator_table = pd.DataFrame(
            [
                {
                    "Component": indicator["component"],
                    "Indicator": indicator["indicator"],
                    "Observed value": indicator["observed"],
                    "Score": f"{indicator['score']:.1f} / 100",
                    "Scoring rule": indicator["formula"],
                }
                for indicator in scoreable_indicators
            ]
        )
        st.dataframe(
            indicator_table,
            use_container_width=True,
            hide_index=True,
        )

        with st.expander("How the overall score is calculated", expanded=True):
            st.markdown(
                "**Step 1 — Score each indicator.** The table above shows "
                "the selected user's observed value and exact scoring rule. "
                "Each indicator score ranges from 0 to 100."
            )
            st.markdown(
                "**Step 2 — Calculate component scores.** Within each "
                "component, take the arithmetic mean of its indicator scores."
            )
            st.markdown(
                "**Step 3 — Apply the component weights.** Multiply each "
                "component score by its weight, then divide by the sum of "
                "the weights."
            )
            st.latex(
                r"\text{Overall Score} = "
                r"\frac{\sum_c w_c \times S_c}{\sum_c w_c}"
            )
            st.markdown(
                "The weights are Risk management 30%, Loss management 25%, "
                "Trading frequency 15%, Consistency 15%, and Portfolio "
                "concentration 15%."
            )
            component_breakdown = pd.DataFrame(
                [
                    {
                        "Component": component["component"],
                        "Weight": f"{component['weight']}%",
                        "Indicators used": ", ".join(
                            indicator["indicator"]
                            for indicator in scoreable_indicators
                            if indicator["component"] == component["component"]
                        ),
                        "Component score": f"{component['score']:.1f}",
                        "Weighted points": round(
                            component["weight"]
                            * component["score"]
                            / discipline_scores["available_weight"],
                            2,
                        ),
                    }
                    for component in scoreable_components
                ]
            )
            st.dataframe(
                component_breakdown,
                use_container_width=True,
                hide_index=True,
            )
            st.markdown(
                "The **Indicators used** column shows exactly which inputs "
                "contribute to each component. Their observed values and "
                "scoring rules are listed in the indicator table above."
            )
            st.info(
                "This score describes historical trading patterns. Drawdown "
                "is scaled by total entry trade value, and concentration is "
                "based on historical trade-notional shares."
            )

    with trades_tab:
        st.subheader("Trade history")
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
            "holding_period_days",
        ]
        display_columns = [column for column in display_columns if column in trades]
        st.dataframe(
            trades[display_columns],
            use_container_width=True,
            hide_index=True,
        )

        st.download_button(
            "Download this user's trades",
            data=trades.to_csv(index=False).encode("utf-8"),
            file_name=f"{selected_user}_trades.csv",
            mime="text/csv",
        )

    with report_tab:
        st.subheader("Personalized trading behaviour report")
        st.info(
            "The report is educational, not financial advice. With your consent, "
            "only aggregate statistics are sent to Groq; user IDs, symbols, "
            "trade IDs, and individual trades are excluded. Aggregate financial "
            "statistics may still be sensitive."
        )
        model = os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
        st.caption(
            f"Model: {model}. Groq account limits and any applicable pricing apply."
        )

        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            st.warning(
                "Set the GROQ_API_KEY environment variable and restart the app "
                "to enable report generation."
            )

        consent = st.checkbox(
            "I consent to sending these aggregate trading statistics to Groq.",
            key=f"groq_report_consent_{selected_user}",
        )
        report_key = f"personalized_report_{selected_user}"
        if st.button(
            "Generate PDF report",
            key=f"generate_personalized_report_{selected_user}",
            disabled=not consent or not api_key,
        ):
            try:
                report_stats = build_report_stats(
                    trades,
                    feature,
                    classification_row,
                    events,
                )
                with st.spinner("Generating your educational report..."):
                    insights = generate_ai_insights(
                        report_stats,
                        api_key=api_key,
                        model=model,
                    )
                    pdf_data = build_personalized_pdf(
                        trades,
                        report_stats,
                        insights,
                    )
                st.session_state[report_key] = {
                    "pdf": pdf_data,
                    "insights": insights,
                }
            except (ReportGenerationError, ValueError) as error:
                st.error(f"Could not generate the report: {error}")

        report = st.session_state.get(report_key)
        if report:
            st.success("Your report is ready to download.")
            st.download_button(
                "Download personalized report",
                data=report["pdf"],
                file_name=f"trading_behaviour_report_{selected_user}.pdf",
                mime="application/pdf",
                key=f"download_personalized_report_{selected_user}",
            )


if __name__ == "__main__":
    show_dashboard()
