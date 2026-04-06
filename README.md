# Orderbook Prediction Market Challenge

This repository contains a local-first trading challenge built around a single
FIFO limit order book for a binary `YES` contract.

Participants write a Python strategy that manages passive orders while the
market is driven by:

- a latent fair-value process
- an informed arbitrageur
- uninformed retail market orders
- a simple hidden-liquidity competitor

The contract settles to `1` if the latent score finishes above `0`, otherwise
it settles to `0`.

## Included Files

- `docs/orderbook_prediction_market_challenge.md`
  Challenge spec and design notes.
- `orderbook_pm_challenge/`
  Local simulator, strategy API, CLI, and scoring implementation.
- `examples/starter_strategy.py`
  Minimal example strategy that uses the public participant API.
- `tests/test_orderbook_pm_challenge.py`
  Basic coverage for book mechanics and simulation behavior.

## Run It

```bash
# Quick smoke run
python3 -m orderbook_pm_challenge run examples/starter_strategy.py --simulations 5 --steps 100

# Full JSON output
python3 -m orderbook_pm_challenge run examples/starter_strategy.py --simulations 5 --steps 100 --json

# Run tests
python3 -m unittest discover -s tests -v
```

## Main Entry Points

- `orderbook_pm_challenge/market.py`
- `orderbook_pm_challenge/engine.py`
- `orderbook_pm_challenge/runner.py`
- `orderbook_pm_challenge/cli.py`
