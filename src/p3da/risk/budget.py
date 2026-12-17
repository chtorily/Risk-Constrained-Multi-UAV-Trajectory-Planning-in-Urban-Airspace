from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence


def _validate_probability(value: float, name: str) -> None:
    """Verify that value is a finite probability in [0, 1]."""

    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must lie within [0, 1].")


def uniform_tail_mass_budget(
    delta_fleet: float,
    agent_count: int,
    max_checks: int,
    *,
    maximum_certificate_error_fraction: float = 0.01,
    tail_error_share: float = 0.5,
    maximum_tail_mass: float = 1.0e-8,
) -> float:
    """Scale per-distribution tail truncation bound to fit within local certificate error share."""

    _validate_probability(delta_fleet, "delta_fleet")
    if delta_fleet == 0.0:
        raise ValueError("delta_fleet must exceed zero.")
    if not isinstance(agent_count, int) or isinstance(agent_count, bool) or agent_count <= 0:
        raise ValueError("agent_count must be a positive integer.")
    if not isinstance(max_checks, int) or isinstance(max_checks, bool) or max_checks <= 0:
        raise ValueError("max_checks must be a positive integer.")
    for value, name in (
        (maximum_certificate_error_fraction, "maximum_certificate_error_fraction"),
        (tail_error_share, "tail_error_share"),
        (maximum_tail_mass, "maximum_tail_mass"),
    ):
        if not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError(f"{name} must lie in (0, 1].")
    if agent_count == 1:
        return maximum_tail_mass

    local_limit = delta_fleet / ((agent_count - 1) * max_checks)
    scaled_tail_mass = (
        tail_error_share
        * maximum_certificate_error_fraction
        * local_limit
        / agent_count
    )
    return min(maximum_tail_mass, scaled_tail_mass)


@dataclass(frozen=True, slots=True)
class PathRiskBudget:
    """Sequential incremental risk allowance assigned to one UAV from a fleet budget."""

    delta_i: float
    max_checks: int
    delta_fleet: float | None = None
    fleet_weight: float | None = None
    checkpoint_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        _validate_probability(self.delta_i, "delta_i")
        if (
            not isinstance(self.max_checks, int)
            or isinstance(self.max_checks, bool)
            or self.max_checks <= 0
        ):
            raise ValueError("max_checks must be a positive non-boolean integer.")
        if (self.delta_fleet is None) != (self.fleet_weight is None):
            raise ValueError("delta_fleet and fleet_weight must be supplied or omitted together.")
        if self.delta_fleet is not None and self.fleet_weight is not None:
            _validate_probability(self.delta_fleet, "delta_fleet")
            _validate_probability(self.fleet_weight, "fleet_weight")
            expected = self.delta_fleet * self.fleet_weight
            if not math.isclose(self.delta_i, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
                raise ValueError("delta_i must equal delta_fleet * fleet_weight.")

        weights = self.checkpoint_weights
        if weights is None:
            uniform = 1.0 / self.max_checks
            weights = (uniform,) * self.max_checks
        else:
            weights = tuple(weights)
        if len(weights) != self.max_checks:
            raise ValueError("len(checkpoint_weights) must equal max_checks.")
        if any(not math.isfinite(value) or value < 0.0 for value in weights):
            raise ValueError("checkpoint_weights entries must be finite and non-negative.")
        if math.fsum(weights) > 1.0 + 1.0e-12:
            raise ValueError("Sum of checkpoint_weights cannot exceed 1.")
        object.__setattr__(self, "checkpoint_weights", weights)

    @property
    def local_limit(self) -> float:
        """Per-checkpoint budget when checkpoint weights are uniform."""

        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        first = self.checkpoint_weights[0]
        if not all(
            math.isclose(value, first, rel_tol=1.0e-12, abs_tol=1.0e-15)
            for value in self.checkpoint_weights
        ):
            raise ValueError("Non-uniform checkpoint weights have no scalar local_limit.")
        return self.delta_i * first

    @property
    def minimum_local_limit(self) -> float:
        """Smallest per-checkpoint risk limit along the declared horizon."""

        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        return self.delta_i * min(self.checkpoint_weights)

    @property
    def maximum_local_limit(self) -> float:
        """Largest per-checkpoint risk limit along the declared horizon."""

        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        return self.delta_i * max(self.checkpoint_weights)

    def checkpoint_limit(self, ordinal: int) -> float:
        """Return the local risk ceiling at the ordinal-th trajectory checkpoint."""

        if not isinstance(ordinal, int) or isinstance(ordinal, bool):
            raise TypeError("ordinal must be a non-boolean integer.")
        if not 0 <= ordinal < self.max_checks:
            raise IndexError("Checkpoint ordinal exceeds max_checks.")
        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        return self.delta_i * self.checkpoint_weights[ordinal]

    local_limit_for_ordinal = checkpoint_limit


@dataclass(frozen=True, slots=True)
class FleetRiskBudget:
    """Fleet-level risk budget and sequential per-agent weight decomposition."""

    delta_fleet: float
    weights: Mapping[str, float]
    checkpoint_weights: Mapping[str, tuple[float, ...]] | None = None

    def __post_init__(self) -> None:
        copied_weights = dict(self.weights)
        copied_checkpoints = {
            agent_id: tuple(values)
            for agent_id, values in (self.checkpoint_weights or {}).items()
        }
        object.__setattr__(self, "weights", MappingProxyType(copied_weights))
        object.__setattr__(self, "checkpoint_weights", MappingProxyType(copied_checkpoints))
        self.validate()

    def validate(self) -> None:
        """Verify fleet weights and optional per-agent checkpoint weights."""

        _validate_probability(self.delta_fleet, "delta_fleet")
        if any(not agent_id for agent_id in self.weights):
            raise ValueError("Agent IDs in fleet weights must be non-empty.")
        if any(not math.isfinite(value) or value < 0.0 for value in self.weights.values()):
            raise ValueError("Fleet allocation weights must be finite and non-negative.")
        if math.fsum(self.weights.values()) > 1.0 + 1.0e-12:
            raise ValueError("Sum of fleet weights cannot exceed 1.")
        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        unknown = set(self.checkpoint_weights) - set(self.weights)
        if unknown:
            raise ValueError(f"checkpoint_weights contains unknown agents: {sorted(unknown)}")
        for values in self.checkpoint_weights.values():
            if not values:
                raise ValueError("Explicit checkpoint_weights sequence must be non-empty.")
            if any(not math.isfinite(value) or value < 0.0 for value in values):
                raise ValueError("Checkpoint allocation weights must be finite and non-negative.")
            if math.fsum(values) > 1.0 + 1.0e-12:
                raise ValueError("Sum of per-agent checkpoint weights cannot exceed 1.")

    @classmethod
    def uniform_sequential(cls, delta_fleet: float, planning_order: Sequence[str]) -> "FleetRiskBudget":
        """Assign weight 0 to the first agent and equal weights 1/(N-1) to subsequent agents."""

        order = tuple(planning_order)
        if not order or any(not agent_id for agent_id in order):
            raise ValueError("planning_order must contain non-empty agent IDs.")
        if len(set(order)) != len(order):
            raise ValueError("planning_order cannot contain duplicate agent IDs.")
        later_weight = 0.0 if len(order) == 1 else 1.0 / (len(order) - 1)
        return cls(
            delta_fleet=delta_fleet,
            weights={
                agent_id: 0.0 if index == 0 else later_weight
                for index, agent_id in enumerate(order)
            },
        )

    def allocation_for(self, agent_id: str) -> float:
        """Return sequential incremental risk budget w_i * delta_fleet for agent_id."""

        if agent_id not in self.weights:
            raise KeyError(f"Agent ID absent from fleet budget: {agent_id}")
        return self.delta_fleet * self.weights[agent_id]

    def path_budget_for(self, agent_id: str, max_checks: int) -> PathRiskBudget:
        """Construct the PathRiskBudget for agent_id over max_checks checkpoints."""

        if self.checkpoint_weights is None:
            raise RuntimeError("Missing checkpoint weights.")
        return PathRiskBudget(
            delta_i=self.allocation_for(agent_id),
            max_checks=max_checks,
            delta_fleet=self.delta_fleet,
            fleet_weight=self.weights[agent_id],
            checkpoint_weights=self.checkpoint_weights.get(agent_id),
        )

    uniform = uniform_sequential
    allocated_risk = allocation_for

    path_budget = path_budget_for


RiskBudget = PathRiskBudget
support_tail_mass_for_uniform_fleet_budget = uniform_tail_mass_budget
