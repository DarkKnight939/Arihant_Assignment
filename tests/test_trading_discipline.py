import unittest

import pandas as pd

from modules.trading_discipline import (
    COMPONENT_WEIGHTS,
    calculate_trading_discipline_score,
)


def sample_trades():
    dates = pd.date_range("2025-01-02", periods=6, freq="20D")
    return pd.DataFrame(
        {
            "trade_id": [f"T{index:03d}" for index in range(6)],
            "symbol": ["TCS"] * 6,
            "entry_timestamp": dates,
            "entry_trade_value": [1000, 1000, 1300, 1000, 1000, 3000],
            "net_pnl": [10, -10, 5, 5, 5, 5],
            "max_adverse_excursion_pct": [-1.0] * 6,
        }
    )


class TradingDisciplineTests(unittest.TestCase):
    def test_components_follow_weights_and_scores_are_bounded(self):
        result = calculate_trading_discipline_score(sample_trades())

        self.assertEqual(
            {item["component"]: item["weight"] for item in result["component_scores"]},
            COMPONENT_WEIGHTS,
        )
        available = [
            item for item in result["component_scores"]
            if item["score"] is not None
        ]
        expected = sum(
            item["weight"] * item["score"] for item in available
        ) / sum(item["weight"] for item in available)
        self.assertAlmostEqual(result["overall_score"], expected)
        self.assertTrue(
            all(
                item["score"] is None
                or 0 <= item["score"] <= 100
                for item in result["indicators"]
            )
        )
        self.assertNotIn(
            "Leverage",
            {item["indicator"] for item in result["indicators"]},
        )

    def test_post_loss_size_increase_and_position_outlier_are_scored(self):
        result = calculate_trading_discipline_score(sample_trades())
        indicators = {
            item["indicator"]: item for item in result["indicators"]
        }

        self.assertEqual(
            indicators["Post-loss same-symbol size increase"]["score"],
            0,
        )
        self.assertIn(
            "1/1",
            indicators["Post-loss same-symbol size increase"]["observed"],
        )
        self.assertEqual(indicators["Position sizing"]["score"], 0)


if __name__ == "__main__":
    unittest.main()
