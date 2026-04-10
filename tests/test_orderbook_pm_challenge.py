from __future__ import annotations

import unittest

from orderbook_pm_challenge.config import ChallengeConfig, CompetitorConfig, JumpDiffusionConfig
from orderbook_pm_challenge.engine import SimulationEngine
from orderbook_pm_challenge.market import COMPETITOR, PARTICIPANT, PredictionMarket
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

    def test_step_state_only_exposes_aggregate_buy_and_sell_fill_quantities(self) -> None:
        market = PredictionMarket(ChallengeConfig())
        market.place_order(
            PlaceOrder(side=Side.BUY, price_ticks=40, quantity=1.25, client_order_id="bid-1"),
            step=0,
        )
        market.place_order(
            PlaceOrder(side=Side.BUY, price_ticks=40, quantity=0.75, client_order_id="bid-2"),
            step=0,
        )
        market.place_order(
            PlaceOrder(side=Side.SELL, price_ticks=60, quantity=1.5, client_order_id="ask-1"),
            step=0,
        )
        market.place_order(
            PlaceOrder(side=Side.SELL, price_ticks=60, quantity=0.5, client_order_id="ask-2"),
            step=0,
        )

        fills = []
        fills.extend(market.execute_retail_sell(quantity=2.0, step=0))
        fills.extend(market.execute_retail_buy(notional=1.2, step=0))
        buy_filled_quantity, sell_filled_quantity = market.summarize_participant_fills(fills)

        state = market.build_step_state(
            step=1,
            steps_remaining=10,
            buy_filled_quantity=buy_filled_quantity,
            sell_filled_quantity=sell_filled_quantity,
        )

        self.assertAlmostEqual(state.buy_filled_quantity, 2.0, places=6)
        self.assertAlmostEqual(state.sell_filled_quantity, 2.0, places=6)
        self.assertFalse(hasattr(state, "fills"))
        self.assertFalse(hasattr(state, "fill_count"))
        self.assertEqual(
            set(state.__dataclass_fields__),
            {
                "step",
                "steps_remaining",
                "yes_inventory",
                "no_inventory",
                "cash",
                "reserved_cash",
                "free_cash",
                "competitor_best_bid_ticks",
                "competitor_best_ask_ticks",
                "buy_filled_quantity",
                "sell_filled_quantity",
                "own_orders",
            },
        )

    def test_invalid_action_fails_simulation(self) -> None:
        config = ChallengeConfig(process=JumpDiffusionConfig(n_steps=5))
        result = SimulationEngine(config, lambda: BadStrategy(), seed=0).run()
        self.assertTrue(result.failed)
        self.assertIn("price_ticks out of range", result.error or "")

    def test_cancel_all_does_not_remove_competitor_order_after_future_id_collision(self) -> None:
        market = PredictionMarket(ChallengeConfig())
        market.initialize_competitor(0.503)

        market.place_order(
            PlaceOrder(side=Side.BUY, price_ticks=1, quantity=0.01, client_order_id="competitor-98"),
            step=0,
        )
        self.assertIn("competitor-98", market._participant_order_ids)
        self.assertEqual(market._orders["competitor-98"].owner, PARTICIPANT)

        market._pending_competitor_replenishments.append((Side.BUY, 50))
        market.refresh_competitor(step=1)

        self.assertEqual(market._orders["competitor-98"].owner, PARTICIPANT)
        self.assertIn("competitor-99", market._orders)
        self.assertEqual(market._orders["competitor-99"].owner, COMPETITOR)

        market.cancel_all_orders()

        self.assertNotIn("competitor-98", market._orders)
        self.assertNotIn("competitor-98", market._participant_order_ids)
        self.assertIn("competitor-99", market._orders)
        self.assertEqual(market._orders["competitor-99"].owner, COMPETITOR)
        self.assertIn("competitor-99", market._competitor_order_ids)
        self.assertNotIn("competitor-99", market._participant_order_ids)

    def test_smoke_run_with_passive_strategy(self) -> None:
        config = ChallengeConfig(process=JumpDiffusionConfig(n_steps=25))
        result = SimulationEngine(config, lambda: PassiveStrategy(), seed=2).run()
        self.assertFalse(result.failed)
        self.assertEqual(result.fill_count, 0)


if __name__ == "__main__":
    unittest.main()
