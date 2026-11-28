import json
import unittest
from types import SimpleNamespace

import pandas as pd

from modules.personalized_report import (
    build_personalized_pdf,
    build_report_stats,
    generate_ai_insights,
)


def sample_trades():
    dates = pd.date_range("2025-01-01", periods=48, freq="7D")
    return pd.DataFrame(
        {
            "user_id": ["PRIVATE_USER"] * len(dates),
            "trade_id": [f"PRIVATE_TRADE_{index}" for index in range(len(dates))],
            "symbol": ["PRIVATE_SYMBOL"] * len(dates),
            "exit_timestamp": dates,
            "net_pnl": [index - 20 for index in range(len(dates))],
            "entry_trade_value": [1000 + index for index in range(len(dates))],
            "total_transaction_cost": [2.5] * len(dates),
            "holding_period_days": [2] * len(dates),
        }
    )


def sample_insights():
    return {
        "summary": "The sample contains mixed outcomes.",
        "historical_comparison": "Recent results differ from the earlier sample.",
        "educational_risk_alerts": ["Review the losing-trade streak."],
        "observations": ["Costs accumulate across repeated trades."],
        "reflection_questions": ["What rules guide entries after a loss?"],
    }


class FakeGroqClient:
    def __init__(self):
        self.call_args = None
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(sample_insights()))
                )
            ]
        )
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )
        self.response = response

    def _create(self, **kwargs):
        self.call_args = kwargs
        return self.response


class PersonalizedReportTests(unittest.TestCase):
    def setUp(self):
        self.trades = sample_trades()
        self.stats = build_report_stats(
            self.trades,
            pd.Series(
                {
                    "profit_factor": 1.25,
                    "avg_trade_value": 1023.5,
                    "avg_holding_period_days": 2.0,
                    "max_consecutive_losses": 4,
                }
            ),
            pd.Series({"revenge_trading": True}),
            pd.DataFrame(
                {
                    "behaviour": ["Revenge trading", "Revenge trading"],
                    "trade_id": ["PRIVATE_TRADE_1", "PRIVATE_TRADE_2"],
                }
            ),
        )

    def test_stats_are_aggregated_and_include_historical_comparisons(self):
        self.assertEqual(
            self.stats["recent_vs_previous_20_trades"]["recent"]["trade_count"],
            20,
        )
        self.assertEqual(
            self.stats["recent_vs_previous_20_trades"]["previous"]["trade_count"],
            20,
        )
        self.assertEqual(len(self.stats["monthly_recent_six"]), 6)
        self.assertTrue(self.stats["detector_flags"]["Revenge trading"])

        serialized = json.dumps(self.stats)
        self.assertNotIn("PRIVATE_USER", serialized)
        self.assertNotIn("PRIVATE_SYMBOL", serialized)
        self.assertNotIn("PRIVATE_TRADE", serialized)

    def test_groq_request_uses_compact_report_prompt_and_validates_response(self):
        client = FakeGroqClient()

        insights = generate_ai_insights(
            self.stats,
            api_key="test-key",
            client=client,
        )

        self.assertEqual(insights, sample_insights())
        self.assertEqual(client.call_args["model"], "qwen/qwen3.8-27b")
        self.assertEqual(
            client.call_args["response_format"], {"type": "json_object"}
        )
        prompt = client.call_args["messages"][1]["content"]
        self.assertNotIn("PRIVATE_USER", prompt)
        self.assertNotIn("PRIVATE_SYMBOL", prompt)

    def test_pdf_contains_report_and_plot_images(self):
        pdf = build_personalized_pdf(
            self.trades,
            self.stats,
            sample_insights(),
        )

        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertGreaterEqual(pdf.count(b"/Subtype /Image"), 3)


if __name__ == "__main__":
    unittest.main()
