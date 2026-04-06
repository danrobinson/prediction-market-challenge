from __future__ import annotations

import unittest

from orderbook_pm_challenge.config import ChallengeConfig, CompetitorConfig, JumpDiffusionConfig
from orderbook_pm_challenge.engine import SimulationEngine
from orderbook_pm_challenge.market import PredictionMarket
from orderbook_pm_challenge.types import PlaceOrder, Side


class BadStrategy:
    def on_step(self, _state):
        return [PlaceOrder(side=Side.BUY, price_ticks=0, quantity=1.0)]


class PassiveStrategy:
    def on_step(self, _state):
        return []


class OrderbookChallengeTests(unittest.TestCase):
    def test_initial_competitor_quotes_follow_start_price_and_spread(self) -> None:
        config = ChallengeConfig(competitor=CompetitorConfig(spread_ticks=2, quote_notional=10.0))
        market = PredictionMarket(config)
        market.initialize_competitor(0.503)
        self.assertEqual(market.competitor_best_quotes(), (49, 52))

    def test_uncovered_sell_fill_creates_no_inventory(self) -> None:
        market = PredictionMarket(ChallengeConfig())
        market.place_order(
            PlaceOrder(side=Side.SELL, price_ticks=60, quantity=1.0, client_order_id="ask"),
            step=0,
        )
        fills = market.execute_retail_buy(notional=1.0, step=0)
        market.record_participant_fills(fills, probability=0.55)

        self.assertEqual(len(fills), 1)
        self.assertAlmostEqual(market.cash, 999.6, places=6)
        self.assertAlmostEqual(market.yes_inventory, 0.0, places=6)
        self.assertAlmostEqual(market.no_inventory, 1.0, places=6)
        self.assertAlmostEqual(market.stats.traded_quantity, 1.0, places=6)

    def test_bid_fill_spends_reserved_cash_and_receives_yes(self) -> None:
        market = PredictionMarket(ChallengeConfig())
        market.place_order(
            PlaceOrder(side=Side.BUY, price_ticks=40, quantity=2.5, client_order_id="bid"),
            step=0,
        )
        self.assertAlmostEqual(market.reserved_cash(), 1.0, places=6)
        fills = market.execute_retail_sell(quantity=2.5, step=0)
        market.record_participant_fills(fills, probability=0.45)

        self.assertEqual(len(fills), 1)
        self.assertAlmostEqual(market.cash, 999.0, places=6)
        self.assertAlmostEqual(market.yes_inventory, 2.5, places=6)
        self.assertAlmostEqual(market.reserved_cash(), 0.0, places=6)

    def test_invalid_action_fails_simulation(self) -> None:
        config = ChallengeConfig(process=JumpDiffusionConfig(n_steps=5))
        result = SimulationEngine(config, lambda: BadStrategy(), seed=0).run()
        self.assertTrue(result.failed)
        self.assertIn("price_ticks out of range", result.error or "")

    def test_smoke_run_with_passive_strategy(self) -> None:
        config = ChallengeConfig(process=JumpDiffusionConfig(n_steps=25))
        result = SimulationEngine(config, lambda: PassiveStrategy(), seed=2).run()
        self.assertFalse(result.failed)
        self.assertEqual(result.fill_count, 0)


if __name__ == "__main__":
    unittest.main()
