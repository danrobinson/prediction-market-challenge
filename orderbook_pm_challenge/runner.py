from __future__ import annotations

from dataclasses import replace
import random

from .config import ChallengeConfig, ParameterVariance
from .engine import SimulationEngine
from .results import BatchResult


def sample_config(
    base_config: ChallengeConfig,
    variance: ParameterVariance,
    *,
    seed: int,
) -> ChallengeConfig:
    rng = random.Random(seed)
    process = replace(
        base_config.process,
        initial_score=rng.uniform(variance.initial_score_min, variance.initial_score_max),
        jump_intensity=rng.uniform(variance.jump_intensity_min, variance.jump_intensity_max),
        jump_sigma=rng.uniform(variance.jump_sigma_min, variance.jump_sigma_max),
        jump_mean=rng.uniform(variance.jump_mean_min, variance.jump_mean_max),
    )
    retail = replace(
        base_config.retail,
        arrival_rate=rng.uniform(variance.retail_arrival_rate_min, variance.retail_arrival_rate_max),
        mean_notional=rng.uniform(variance.retail_mean_notional_min, variance.retail_mean_notional_max),
    )
    competitor = replace(
        base_config.competitor,
        quote_notional=rng.uniform(
            variance.competitor_quote_notional_min,
            variance.competitor_quote_notional_max,
        ),
        spread_ticks=rng.randint(
            variance.competitor_spread_ticks_min,
            variance.competitor_spread_ticks_max,
        ),
    )
    return replace(base_config, process=process, retail=retail, competitor=competitor)


def run_batch(
    strategy_factory,
    *,
    base_config: ChallengeConfig | None = None,
    variance: ParameterVariance | None = None,
    n_simulations: int | None = None,
    seed_start: int = 0,
) -> BatchResult:
    base = base_config or ChallengeConfig()
    variance = variance or ParameterVariance()
    count = n_simulations or base.default_simulations

    results = []
    for offset in range(count):
        seed = seed_start + offset
        config = sample_config(base, variance, seed=seed)
        engine = SimulationEngine(config, strategy_factory, seed=seed)
        results.append(engine.run())
    return BatchResult(simulation_results=tuple(results))
