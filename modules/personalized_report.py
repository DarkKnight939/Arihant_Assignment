import json
import math
import os
from datetime import datetime
from io import BytesIO
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from groq import APIError, Groq
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
BEHAVIOUR_FLAGS = {
    "overtrading": "Overtrading",
    "repeated_losses": "Repeated losses",
    "revenge_trading": "Revenge trading",
    "poor_position_sizing": "Poor position sizing",
    "poor_profit_loss_ratio": "Poor profit/loss ratio",
    "deteriorating_performance": "Deteriorating performance",
}
EVENT_LABELS = {
    "OVERTRADING": "Overtrading",
    "REVENGE_TRADING": "Revenge trading",
    "POOR_POSITION_SIZING": "Poor position sizing",
}

SYSTEM_PROMPT = """
You are a personal trading behaviour coach.

Your job is to help a retail trader understand their trading habits,
identify areas where their decisions may be hurting their performance,
and learn practical ways to improve.

The report must feel personal, supportive, clear, and educational.
It should sound like someone explaining the trader's own trading history,
not like a technical financial analysis.

IMPORTANT RULES:
1. Use ONLY the statistics and detector results provided.
2. Never invent trades, events, reasons, or explanations.
3. Do not assume that a detected pattern definitely caused a loss.
4. Distinguish between observed facts and possible interpretations.
5. Do not give stock recommendations, buy/sell advice, price predictions,
   or specific investment instructions.
6. Explain financial and statistical terms in simple language.
7. Avoid excessive technical terminology and generic advice.
8. Address the trader directly using "you" and "your".
9. Do not make the trader feel judged. Keep the tone constructive.
10. If there is insufficient evidence for a conclusion, say so clearly.

REPORT STRUCTURE:

1. SUMMARY
Give the trader a short overview of their trading behaviour.
Mention the most important positive and negative observations.
Explain the overall picture in simple language.

2. HISTORICAL COMPARISON
Compare the most recent 20 trades with the preceding 20 trades.
Explain whether performance improved or declined.
Discuss changes in profitability and win rate.
If there are fewer than 20 trades in either period, explicitly mention
the limited sample size.

3. EDUCATIONAL RISK ALERTS
Identify the most important behavioural concerns indicated by the data.
For every concern:
- What happened: Explain the observed pattern.
- Why it matters: Explain how this behaviour may affect trading discipline
  or risk management.
- What to watch: Explain what the trader should pay attention to.

Prioritize the most significant concerns. Do not repeat the same concern
in multiple alerts.

4. OBSERVATIONS
Highlight specific things the trader is doing well and areas that need
attention. Refer to actual statistics wherever possible.
Do not produce generic statements that could apply to every trader.

5. IMPROVEMENT ACTIONS
Give practical, specific and achievable suggestions based on the detected
behaviour.

For each suggestion:
- Identify the behaviour that needs improvement.
- Explain what the trader can do differently.
- Explain how the trader can evaluate whether they are improving.

Suggestions must be educational and focused on trading discipline.
Do not recommend particular stocks, trades, or investment decisions.

6. REFLECTION QUESTIONS
Ask questions that encourage the trader to examine their own decisions.
Questions should be connected to the patterns observed in their history.

WRITING STYLE:
- Use simple, conversational English.
- Prefer short sentences and clear explanations.
- Explain the meaning of numbers instead of just listing them.
- Avoid phrases such as "volatility-adjusted exposure", "distributional
  characteristics", or "statistical anomaly" unless absolutely necessary.
- Do not overwhelm the trader with too many numbers.
- Focus on the 2-3 most important areas for improvement.
- Make every recommendation relevant to the supplied statistics.

OUTPUT FORMAT:
Return ONLY one valid JSON object.
Do not include Markdown code fences or text outside the JSON.

The JSON must contain exactly these fields:

{
    "summary": "A clear and personalized overview.",
    "historical_comparison": "An understandable comparison of recent and previous performance.",
    "educational_risk_alerts": [
        "What happened: ... Why it matters: ... What to watch: ..."
    ],
    "observations": [
        "A specific positive or negative observation based on the data."
    ],
    "improvement_actions": [
        "Behaviour to improve: ... What to do: ... How to track progress: ..."
    ],
    "reflection_questions": [
        "A relevant question for the trader to reflect on."
    ]
}

All four array fields MUST always be JSON arrays of strings.
If there are no relevant items for a section, return an empty array.
Never return an object or a single string in place of an array.
Keep each array to at most 4 items.
"""


class ReportGenerationError(Exception):
    pass


def _number(value, digits=2):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _flag_value(row, name):
    value = row.get(name, None)
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes"}
    return bool(value)


def _window_summary(window):
    pnl = pd.to_numeric(window["net_pnl"], errors="coerce").dropna()
    return {
        "trade_count": int(len(pnl)),
        "net_pnl_inr": _number(pnl.sum()),
        "win_rate_pct": _number((pnl > 0).mean() * 100) if len(pnl) else None,
    }


def build_report_stats(trades, feature, classification, events):
    """Build a compact allowlisted payload; never include IDs, symbols, or raw trades."""
    required = {"exit_timestamp", "net_pnl"}
    if not required.issubset(trades.columns):
        missing = sorted(required - set(trades.columns))
        raise ValueError(f"Trade data is missing columns: {missing}")

    clean = trades.copy()
    clean["exit_timestamp"] = pd.to_datetime(
        clean["exit_timestamp"], errors="coerce"
    )
    clean["net_pnl"] = pd.to_numeric(clean["net_pnl"], errors="coerce")
    clean = clean.dropna(subset=["exit_timestamp", "net_pnl"])
    clean = clean.sort_values("exit_timestamp").reset_index(drop=True)
    if clean.empty:
        raise ValueError("No valid trades are available for this report.")

    pnl = clean["net_pnl"]
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    profit_factor = _number(
        feature.get("profit_factor", np.nan)
        if feature is not None
        else np.nan
    )
    if profit_factor is None:
        gross_profit = wins.sum()
        gross_loss = abs(losses.sum())
        profit_factor = (
            _number(gross_profit / gross_loss)
            if gross_loss > 0
            else None
        )

    cumulative = pnl.cumsum()
    drawdown = cumulative - cumulative.cummax().clip(lower=0)

    last_trade = clean["exit_timestamp"].max()
    first_trade = clean["exit_timestamp"].min()
    monthly = clean.assign(
        month=clean["exit_timestamp"].dt.to_period("M").astype(str)
    ).groupby("month", as_index=False).agg(
        net_pnl_inr=("net_pnl", "sum"),
        trade_count=("net_pnl", "size"),
    )
    monthly = monthly.tail(6)

    previous = clean.iloc[-40:-20]
    recent = clean.tail(20)
    avg_trade_value = (
        feature.get("avg_trade_value", np.nan)
        if feature is not None
        else np.nan
    )
    if pd.isna(avg_trade_value) and "entry_trade_value" in clean:
        avg_trade_value = pd.to_numeric(
            clean["entry_trade_value"], errors="coerce"
        ).mean()

    avg_holding = (
        feature.get("avg_holding_period_days", np.nan)
        if feature is not None
        else np.nan
    )
    if pd.isna(avg_holding) and "holding_period_days" in clean:
        avg_holding = pd.to_numeric(
            clean["holding_period_days"], errors="coerce"
        ).mean()

    max_loss_streak = (
        feature.get("max_consecutive_losses", np.nan)
        if feature is not None
        else np.nan
    )
    if pd.isna(max_loss_streak):
        streak = 0
        max_loss_streak = 0
        for value in pnl:
            streak = streak + 1 if value < 0 else 0
            max_loss_streak = max(max_loss_streak, streak)

    flags = {
        label: _flag_value(classification, column)
        for column, label in BEHAVIOUR_FLAGS.items()
    }
    event_counts = []
    if events is not None and not events.empty and "behaviour" in events:
        behaviours = (
            events["behaviour"]
            .dropna()
            .astype(str)
            .str.upper()
            .map(EVENT_LABELS)
            .dropna()
        )
        counts = behaviours.value_counts()
        event_counts = [
            {"behaviour": label, "event_count": int(count)}
            for label, count in counts.items()
        ]

    return {
        "period_months": {
            "from": first_trade.strftime("%Y-%m"),
            "to": last_trade.strftime("%Y-%m"),
        },
        "overview": {
            "trade_count": int(len(clean)),
            "net_pnl_inr": _number(pnl.sum()),
            "win_rate_pct": _number((pnl > 0).mean() * 100),
            "profit_factor": profit_factor,
            "average_winning_trade_inr": _number(wins.mean()),
            "average_losing_trade_abs_inr": _number(abs(losses.mean())),
            "total_transaction_cost_inr": _number(
                pd.to_numeric(
                    clean.get("total_transaction_cost", pd.Series(dtype=float)),
                    errors="coerce",
                ).sum()
            ),
            "average_trade_value_inr": _number(avg_trade_value),
            "average_holding_days": _number(avg_holding),
            "maximum_consecutive_losses": int(max_loss_streak),
            "maximum_drawdown_inr": _number(abs(drawdown.min())),
        },
        "recent_vs_previous_20_trades": {
            "recent": _window_summary(recent),
            "previous": _window_summary(previous),
        },
        "monthly_recent_six": [
            {
                "month": row.month,
                "trade_count": int(row.trade_count),
                "net_pnl_inr": _number(row.net_pnl_inr),
            }
            for row in monthly.itertuples(index=False)
        ],
        "detector_flags": flags,
        "detected_event_counts": event_counts,
    }


def _validate_insights(data):
    if not isinstance(data, dict):
        raise ReportGenerationError("Groq returned an invalid report format.")

    validated = {}
    for key in ("summary", "historical_comparison"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ReportGenerationError(
                f"Groq response is missing the '{key}' section."
            )
        validated[key] = value.strip()[:2000]

    for key in (
        "educational_risk_alerts",
        "observations",
        "reflection_questions",
    ):
        value = data.get(key)
        if not isinstance(value, list) or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ReportGenerationError(
                f"Groq response has an invalid '{key}' section."
            )
        validated[key] = [item.strip()[:500] for item in value[:4]]
    return validated


def generate_ai_insights(stats, api_key=None, model=None, client=None):
    api_key = api_key or os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Set the GROQ_API_KEY environment variable first.")

    model = model or os.environ.get("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    client = client or Groq(api_key=api_key, timeout=30.0)
    prompt = (
        "Create an educational report from these aggregate statistics. "
        "Do not infer missing data:\n"
        + json.dumps(stats, separators=(",", ":"), ensure_ascii=True)
    )
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_completion_tokens=1800,
            response_format={"type": "json_object"},
        )
    except APIError as error:
        raise ReportGenerationError(
            f"Groq request failed: {error}"
        ) from error

    choices = getattr(completion, "choices", None)
    content = (
        choices[0].message.content
        if choices and choices[0].message
        else None
    )
    if not content:
        raise ReportGenerationError("Groq returned an empty report.")
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        raise ReportGenerationError(
            "Groq returned a report that was not valid JSON."
        ) from error
    return _validate_insights(parsed)


def _chart_buffer(trades, chart_name):
    clean = trades.copy()
    clean["exit_timestamp"] = pd.to_datetime(
        clean["exit_timestamp"], errors="coerce"
    )
    clean["net_pnl"] = pd.to_numeric(clean["net_pnl"], errors="coerce")
    clean = clean.dropna(subset=["exit_timestamp", "net_pnl"]).sort_values(
        "exit_timestamp"
    )

    figure = Figure(figsize=(8, 3.2), tight_layout=True)
    axes = figure.subplots()
    if chart_name == "equity":
        axes.plot(
            clean["exit_timestamp"],
            clean["net_pnl"].cumsum(),
            color="#2c8a67",
            linewidth=1.8,
        )
        axes.axhline(0, color="#777777", linewidth=0.8, linestyle="--")
        axes.set_title("Cumulative realized net P&L")
        axes.set_ylabel("INR")
        figure.autofmt_xdate()
    elif chart_name == "monthly":
        monthly = clean.assign(
            month=clean["exit_timestamp"].dt.to_period("M").astype(str)
        ).groupby("month")["net_pnl"].sum().tail(12)
        axes.bar(
            monthly.index,
            monthly.values,
            color=[
                "#2c8a67" if value >= 0 else "#c2413b"
                for value in monthly.values
            ],
        )
        axes.axhline(0, color="#777777", linewidth=0.8)
        axes.set_title("Monthly net P&L")
        axes.set_ylabel("INR")
        axes.tick_params(axis="x", labelrotation=45)
    else:
        axes.hist(clean["net_pnl"], bins=min(20, max(5, len(clean))), color="#4779a8")
        axes.axvline(0, color="#777777", linewidth=0.8, linestyle="--")
        axes.set_title("Trade outcome distribution")
        axes.set_xlabel("Net P&L per trade (INR)")
        axes.set_ylabel("Trade count")
    axes.grid(axis="y", alpha=0.2)

    buffer = BytesIO()
    FigureCanvasAgg(figure).print_png(buffer)
    buffer.seek(0)
    figure.clear()
    return buffer


def _paragraph(text, style):
    safe_text = escape(str(text)).replace("\n", "<br/>")
    return Paragraph(safe_text, style)


def _format_inr(value):
    return "N/A" if value is None else f"INR {value:,.2f}"


def _format_percent(value):
    return "N/A" if value is None else f"{value:.1f}%"


def build_personalized_pdf(trades, stats, insights):
    overview = stats["overview"]
    recent = stats["recent_vs_previous_20_trades"]["recent"]
    previous = stats["recent_vs_previous_20_trades"]["previous"]
    styles = getSampleStyleSheet()
    styles["Title"].alignment = TA_CENTER
    styles["BodyText"].leading = 14
    styles["Heading2"].spaceBefore = 10
    styles["Heading2"].spaceAfter = 5

    output = BytesIO()
    document = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Personalized Trading Behaviour Report",
    )
    story = [
        _paragraph("Personalized Trading Behaviour Report", styles["Title"]),
        Spacer(1, 4 * mm),
        _paragraph(
            f"Review period: {stats['period_months']['from']} to "
            f"{stats['period_months']['to']} | Generated "
            f"{datetime.now().astimezone():%Y-%m-%d %H:%M %Z}",
            styles["BodyText"],
        ),
        Spacer(1, 2 * mm),
        _paragraph(
            "Educational information only; this is not financial advice or a "
            "recommendation to trade.",
            styles["Italic"],
        ),
        _paragraph("Essential statistics", styles["Heading2"]),
    ]

    metric_rows = [
        ["Metric", "Observed value"],
        ["Trades", f"{overview['trade_count']:,}"],
        ["Net P&L", _format_inr(overview["net_pnl_inr"])],
        ["Win rate", _format_percent(overview["win_rate_pct"])],
        [
            "Profit factor",
            "N/A" if overview["profit_factor"] is None
            else f"{overview['profit_factor']:.2f}",
        ],
        [
            "Average winning trade",
            _format_inr(overview["average_winning_trade_inr"]),
        ],
        [
            "Average losing trade",
            _format_inr(overview["average_losing_trade_abs_inr"]),
        ],
        ["Total transaction costs", _format_inr(overview["total_transaction_cost_inr"])],
        ["Average trade value", _format_inr(overview["average_trade_value_inr"])],
        [
            "Average holding period",
            "N/A" if overview["average_holding_days"] is None
            else f"{overview['average_holding_days']:.1f} days",
        ],
        ["Maximum consecutive losses", str(overview["maximum_consecutive_losses"])],
        ["Maximum drawdown", _format_inr(overview["maximum_drawdown_inr"])],
    ]
    metric_table = Table(metric_rows, colWidths=[85 * mm, 85 * mm], repeatRows=1)
    metric_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#24465b")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5db")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f3f6f7")]),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            metric_table,
            _paragraph("Detected behaviour flags", styles["Heading2"]),
        ]
    )

    flag_rows = [["Pattern", "Detector status"]]
    for label, value in stats["detector_flags"].items():
        status = (
            "Flagged"
            if value is True
            else "Not flagged"
            if value is False
            else "Not available"
        )
        flag_rows.append([label, status])
    flag_table = Table(flag_rows, colWidths=[85 * mm, 85 * mm], repeatRows=1)
    flag_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8ed")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5db")),
                ("LEFTPADDING", (0, 0), (-1, -1), 7),
                ("RIGHTPADDING", (0, 0), (-1, -1), 7),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [
            flag_table,
            _paragraph("Detected event counts", styles["Heading3"]),
        ]
    )
    if stats["detected_event_counts"]:
        event_rows = [["Behaviour", "Events"]]
        event_rows.extend(
            [
                [event["behaviour"], str(event["event_count"])]
                for event in stats["detected_event_counts"]
            ]
        )
        event_table = Table(event_rows, colWidths=[120 * mm, 50 * mm], repeatRows=1)
        event_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8ed")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5db")),
                ]
            )
        )
        story.append(event_table)
    else:
        story.append(_paragraph("No detected events are available.", styles["BodyText"]))

    story.append(_paragraph("Recent vs. prior trades", styles["Heading2"]))

    comparison_rows = [
        ["Window", "Trades", "Net P&L", "Win rate"],
        [
            "Most recent 20",
            str(recent["trade_count"]),
            _format_inr(recent["net_pnl_inr"]),
            _format_percent(recent["win_rate_pct"]),
        ],
        [
            "Previous 20",
            str(previous["trade_count"]),
            _format_inr(previous["net_pnl_inr"]),
            _format_percent(previous["win_rate_pct"]),
        ],
    ]
    comparison_table = Table(comparison_rows, colWidths=[42 * mm, 25 * mm, 60 * mm, 40 * mm])
    comparison_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8ed")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5db")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend(
        [
            comparison_table,
            _paragraph("AI-generated educational review", styles["Heading2"]),
            _paragraph(insights["summary"], styles["BodyText"]),
            _paragraph("Educational risk alerts", styles["Heading3"]),
        ]
    )
    for item in insights["educational_risk_alerts"]:
        story.append(_paragraph(f"- {item}", styles["BodyText"]))
    story.extend(
        [
            _paragraph("Historical comparison", styles["Heading3"]),
            _paragraph(insights["historical_comparison"], styles["BodyText"]),
            _paragraph("Observed patterns", styles["Heading3"]),
        ]
    )
    for item in insights["observations"]:
        story.append(_paragraph(f"- {item}", styles["BodyText"]))
    story.append(_paragraph("Reflection questions", styles["Heading3"]))
    for item in insights["reflection_questions"]:
        story.append(_paragraph(f"- {item}", styles["BodyText"]))

    if stats["monthly_recent_six"]:
        story.append(_paragraph("Recent monthly history", styles["Heading2"]))
        monthly_rows = [["Month", "Trades", "Net P&L"]]
        monthly_rows.extend(
            [
                [
                    month["month"],
                    str(month["trade_count"]),
                    _format_inr(month["net_pnl_inr"]),
                ]
                for month in stats["monthly_recent_six"]
            ]
        )
        monthly_table = Table(
            monthly_rows, colWidths=[55 * mm, 35 * mm, 70 * mm], repeatRows=1
        )
        monthly_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8ed")),
                    ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5db")),
                    ("ALIGN", (1, 1), (-1, -1), "RIGHT"),
                ]
            )
        )
        story.append(monthly_table)

    story.extend(
        [
            PageBreak(),
            _paragraph("Performance plots", styles["Heading1"]),
        ]
    )
    for chart_name in ("equity", "monthly", "distribution"):
        chart = _chart_buffer(trades, chart_name)
        story.append(Image(chart, width=170 * mm, height=68 * mm))
        story.append(Spacer(1, 3 * mm))

    document.build(story)
    return output.getvalue()
