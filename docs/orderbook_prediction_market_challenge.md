# FIFO Orderbook Prediction Market Challenge

## Goal

Design a local-first trading challenge that feels like the Optimization Arena AMM challenges, but swaps the AMM for a single shared FIFO limit order book.

Participants write a Python strategy that manages passive limit orders on a binary prediction market. The market is driven by:

- a latent Gaussian score process with compound Poisson jumps
- an informed arbitrageur that knows the true probability
- uninformed retail market order flow
- a dumb competitor market maker

The strategy callback is once per timestep, not per fill.

## Instrument

Trade a single `YES` share that settles to:

- `1.0` if `Z_T > 0`
- `0.0` otherwise

where `Z_t` is the latent score process.

Prices are bounded to `(0, 1)` and represented as integer percentage ticks:

- `price_ticks in {1, 2, ..., 99}`
- economic price = `price_ticks / 100`
- there are no `0%` or `100%` quotes

Quantities are fractional shares rounded down to the nearest `0.01`.

## Latent Process

Use a score process rather than a direct price process:

```text
Z_{t+1} = Z_t + sigma * epsilon_t + sum_{k=1}^{N_t} J_{t,k}

epsilon_t ~ N(0, 1)
N_t ~ Poisson(lambda_jump)
J_{t,k} ~ N(mu_jump, sigma_jump^2)
```

Recommended local defaults:

- `n_steps = 2_000`
- randomize the initial score per simulation
- `sigma = 0.02`
- `lambda_jump = 0.001`
- `mu_jump = 0.0`
- `sigma_jump = 0.75`

That gives roughly `2` expected jumps over a full simulation at the default intensity, while still allowing meaningful jump-intensity variation across regimes.

The initial true probability should simply be whatever the sampled initial score implies.

### True Probability

At step `t`, with `H = T - t` steps remaining, the informed fair value is:

```text
p_t = Pr(Z_T > 0 | Z_t)
```

Under the compound-Poisson Gaussian-jump model, that is:

```text
p_t =
  sum_{n=0}^{infinity}
    Poi(n; lambda_jump * H)
    * Phi((Z_t + n * mu_jump) / sqrt(H * sigma^2 + n * sigma_jump^2))
```

This is exact when future jumps are Gaussian and the future jump count is Poisson.

The simulator can evaluate that with a truncated Poisson sum. The scaffold in
`orderbook_pm_challenge/process.py` already does this.

### Important Modeling Note

If you remove jumps and keep only Brownian score dynamics, the observable probability process from the pm-AMM model is largely invariant to the diffusion scale. So this design keeps the Brownian diffusion fixed and does **not** vary volatility across regimes. The regime-level information-shock knobs are the jump parameters.

## Book Mechanics

Use a standard price-time-priority FIFO book for participant orders:

- highest bid matches first
- lowest ask matches first
- same price is FIFO by arrival time
- resting orders persist until filled or cancelled
- participant orders are passive-only in v1
- the participant does not observe competitor depth
- the participant only observes the competitor best bid and best ask

I recommend `v1` stays passive-only for strategies:

- allowed: place limit orders, cancel orders
- not allowed: market orders, IOC orders, hidden orders

This keeps the challenge focused on market making rather than discretionary directional trading, and makes the score cleaner.

## Competitor

Use the dumb competitor you described.

### Behavior

The competitor maintains a full hidden ladder of resting orders:

- bids at every tick below the starting price, outside its spread
- asks at every tick above the starting price, outside its spread
- same dollar notional at every quoted price level

Parameters:

- `quote_notional`
- `spread_ticks`

Rules:

1. Drop the idea of a discrete "reference tick". The anchor is the continuous starting probability implied by the sampled initial score.
2. Interpret `spread_ticks` as both:
   - the initial exclusion width around the starting price
   - the replenishment offset after a full fill
3. Let `m` be the starting price rounded to the nearest visible tick.
4. The initial best competitor prices should straddle that starting price using `spread_ticks`.
   A simple implementation is:
   - best bid = largest visible tick strictly below the starting price, then shifted down by `spread_ticks - 1`
   - best ask = smallest visible tick strictly above the starting price, then shifted up by `spread_ticks - 1`
5. Equivalently, once the initial best bid and ask are set, the competitor quotes every lower bid tick and every higher ask tick with the standard quote notional.
6. If a resting order is partially filled, the remainder stays resting forever until fully filled.
7. If a resting order is fully filled during a step, it is not replaced intrastep.
8. At the beginning of the next step, the standard quote notional reappears on the opposite side offset by `spread_ticks`.
   If an ask at tick `a` is fully filled, a new bid appears at `a - spread_ticks`.
   If a bid at tick `b` is fully filled, a new ask appears at `b + spread_ticks`.
9. Untouched resting competitor liquidity never moves or recenters.

This competitor is intentionally dumb:

- it does not re-anchor to fair value
- it does not react to jumps
- it just leaves fixed hidden liquidity around the starting market center

That should make queue position and quote selection matter without making the competitor impossible to beat.

## Strategy API

Expose one callback per timestep:

```python
actions = strategy.on_step(state)
```

The `state` should contain:

- `step`
- `steps_remaining`
- `yes_inventory`
- `no_inventory`
- `cash`
- `reserved_cash`
- `free_cash`
- `competitor_best_bid_ticks`
- `competitor_best_ask_ticks`
- `fills_since_last_step`
- `own_orders`

The participant does **not** receive the true probability or latent score.
The participant does **not** receive competitor depth.

### Suggested Types

See `orderbook_pm_challenge/types.py` and `orderbook_pm_challenge/strategy.py`.

Core actions:

- `PlaceOrder(side, price_ticks, quantity)`
- `CancelOrder(order_id)`
- `CancelAll()`

Core observations:

- detailed fills for the participant's own resting orders
- participant's current live orders
- competitor best bid and best ask only

## Event Loop

This is the cleanest analogue to the AMM challenges:

1. Start of step `t`: refresh any competitor replenishments from the previous step.
2. Call participant with fills from step `t-1` and their current private state, including the competitor best bid and ask.
3. Apply participant cancels, then participant new passive limit orders.
4. Advance the latent score process to `Z_t` and compute true fair probability `p_t`.
5. Let the arbitrageur sweep all stale quotes with positive expected value versus `p_t`.
6. Generate retail market orders and match them against the book.
7. Record participant fills and competitor replenishments for the next callback.

Why this ordering works:

- strategies quote before the next latent move, so they are exposed to adverse selection
- arbitrage happens before uninformed retail, matching the AMM challenge structure
- the callback sees a stable once-per-step private state snapshot, which is much easier to sandbox later

## Arbitrageur

The arb bot knows `p_t`.

It should behave like an infinite-capital expected-value maximizer:

- buy every resting ask with `ask_price < p_t`
- sell into every resting bid with `bid_price > p_t`

Because prices live on discrete 1% ticks, if the true probability has moved through a tick, that whole stale tick is taken.

The arb never leaves resting orders. It only sends marketable flow.

## Retail Flow

Keep retail close to the AMM challenges:

- arrivals per step: `Poisson(lambda_retail)`
- side: `Bernoulli(0.5)`
- order notional: `LogNormal(mu_ln, sigma_size)`

Use value-based sizing so buys and sells stay comparable when the event probability moves:

- buy retail order: spend `notional` cash on `YES`
- sell retail order: sell `quantity = notional / max(p_t, p_floor)` shares

Retail flow is totally exogenous to the latent state except for the cash-to-share conversion on sells. Converted share quantities are rounded down to the nearest `0.01`.

Recommended randomized bands:

- `lambda_retail ~ U[0.4, 1.2]`
- `mean_notional ~ U[8.0, 20.0]`
- `sigma_size = 1.2`

## Scoring

Use the AMM-challenge-style `edge` metric rather than realized terminal PnL.

For each passive fill of the participant:

- participant buys `q` at price `x`: `edge = q * (p_t - x)`
- participant sells `q` at price `x`: `edge = q * (x - p_t)`

where `x` is the economic execution price in `[0, 1]`.

That gives:

- positive edge when retail crosses a good quote
- negative edge when the arb bot picks off stale orders

The primary leaderboard score should be:

- average participant edge across all simulations

Secondary diagnostics worth reporting:

- retail edge
- arb loss
- fill count
- traded volume
- average inventory
- max absolute inventory

## Risk Controls

Use simple risk controls in v1:

- passive-only orders
- a dollar budget constraint
- invalid actions raise an exception
- participant starts with `$1000`, `0` YES, and `0` NO
- participant can mint one YES and one NO for `$1`
- resting bids reserve `price * quantity` cash
- uncovered resting asks reserve `(1 - price) * quantity` cash

This reservation rule is the natural collateral rule for a binary market where shorts are created by minting YES-NO pairs.

If the strategy raises an uncaught exception, the simulation ends in failure.

## Recommended Randomized Parameters

These are the knobs that feel most worth randomizing per simulation:

- `initial_score`
- `jump_intensity`
- `jump_sigma`
- `jump_mean`
- `retail_arrival_rate`
- `retail_mean_notional`
- `competitor_quote_notional`
- `competitor_spread_ticks`

The pure Gaussian diffusion term should remain fixed across regimes.

## First Local Version

For the first build, I would ship exactly this:

- one binary `YES` contract
- one shared FIFO orderbook
- one participant strategy
- one dumb hidden competitor ladder
- one informed arb bot
- uninformed retail market orders
- passive-only participant API
- edge-based scoring

That is enough to be interesting, queue-sensitive, and meaningfully different from the AMM challenges without getting buried in exchange microstructure complexity.

Local runner defaults should start smaller than the AMM challenges:

- `200` simulations
- `2,000` steps per simulation

## Good Next Steps

After this design, the next useful implementation steps are:

1. Build the book and matching engine.
2. Implement the participant callback runner with deterministic seeds.
3. Add the competitor ladder and arb sweep.
4. Add retail flow and edge accounting.
5. Add a `starter_strategy.py` and local CLI runner.

The Python scaffolding in this workspace is designed so we can do that incrementally.
