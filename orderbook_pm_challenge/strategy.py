from __future__ import annotations

from typing import Protocol, Sequence

from .types import Action, StepState


class Strategy(Protocol):
    """Local submission protocol."""

    def on_step(self, state: StepState) -> Sequence[Action]:
        """Return the actions to apply for the next timestep."""


class BaseStrategy:
    """Convenience base class for local development."""

    def on_step(self, state: StepState) -> Sequence[Action]:
        return []
