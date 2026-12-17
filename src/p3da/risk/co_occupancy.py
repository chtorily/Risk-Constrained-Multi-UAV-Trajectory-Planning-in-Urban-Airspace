from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


def _require_probability(probability: float) -> float:
    """Validate that an occupancy probability lies in [0, 1]."""

    value = float(probability)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError("Occupancy probability must be a finite value in [0, 1].")
    return value


@dataclass(frozen=True, slots=True, init=False)
class CoOccupancyMoments:
    """Zero-, single-, and multi-agent voxel occupancy moments (Q0, Q1, p_co)."""

    q0: float
    q1: float
    p_co: float

    def __init__(
        self,
        q0: float = 1.0,
        q1: float = 0.0,
        p_co: float = 0.0,
    ) -> None:
        object.__setattr__(self, "q0", float(q0))
        object.__setattr__(self, "q1", float(q1))
        object.__setattr__(self, "p_co", float(p_co))

    def with_agent(self, occupancy_probability: float) -> "CoOccupancyMoments":
        """Incorporate one independent agent occupancy probability into the state."""

        probability = _require_probability(occupancy_probability)
        new_q0 = self.q0 * (1.0 - probability)
        new_q1 = self.q1 * (1.0 - probability) + self.q0 * probability
        new_p_co = self.p_co + self.q1 * probability
        return CoOccupancyMoments(new_q0, new_q1, new_p_co)

    @property
    def prob_at_least_one(self) -> float:
        """Return P(N >= 1) = Q1 + p_co."""

        return self.q1 + self.p_co

    def validate(self, tolerance: float = 1e-12) -> None:
        """Verify probability bounds and unit total mass conservation."""

        values = (self.q0, self.q1, self.p_co)
        if any(
            not math.isfinite(value) or value < -tolerance or value > 1.0 + tolerance
            for value in values
        ):
            raise ArithmeticError("Q0, Q1, or p_co drifted outside [0, 1].")
        if abs(math.fsum(values) - 1.0) > tolerance:
            raise ArithmeticError("Q0 + Q1 + p_co violates unit probability conservation.")

    updated = with_agent
    probability_any = prob_at_least_one


def accumulate_moments(probabilities: Iterable[float]) -> CoOccupancyMoments:
    """Compute exact occupancy moments for an iterable of occupancy probabilities."""

    state = CoOccupancyMoments()
    for probability in probabilities:
        state = state.with_agent(probability)
    state.validate()
    return state


def co_occupancy_probability(probabilities: Iterable[float]) -> float:
    """Return the voxel co-occupancy probability P(N >= 2)."""

    return accumulate_moments(probabilities).p_co


occupancy_moments = accumulate_moments
