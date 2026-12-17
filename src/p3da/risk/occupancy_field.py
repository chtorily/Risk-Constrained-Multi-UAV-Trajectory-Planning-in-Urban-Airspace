from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Mapping

from p3da.core.types import VoxelIndex
from p3da.risk.co_occupancy import CoOccupancyMoments
from p3da.risk.gaussian import VoxelOccupancyDistribution


_EMPTY_MOMENTS = CoOccupancyMoments()


@dataclass(frozen=True, slots=True)
class CheckpointRiskBound:
    """Candidate incremental co-occupancy probability and error enclosures at one checkpoint."""

    model_risk: float
    tail_overlap_upper_bound: float
    numerical_error_upper_bound: float
    conservative_upper_bound: float
    numerical_error_validated: bool

    def __post_init__(self) -> None:
        values = (
            self.model_risk,
            self.tail_overlap_upper_bound,
            self.numerical_error_upper_bound,
            self.conservative_upper_bound,
        )
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in values):
            raise ValueError("Risk and error bound fields must be finite values in [0, 1].")
        expected = min(
            1.0,
            self.model_risk
            + self.tail_overlap_upper_bound
            + self.numerical_error_upper_bound,
        )
        if abs(self.conservative_upper_bound - expected) > 16.0 * math.ulp(1.0):
            raise ValueError("conservative_upper_bound is inconsistent with component risk bounds.")
        if not isinstance(self.numerical_error_validated, bool):
            raise TypeError("numerical_error_validated must be a boolean.")


@dataclass(slots=True)
class _CheckpointState:
    cells: dict[VoxelIndex, CoOccupancyMoments] = field(default_factory=dict)
    tail: float = 0.0
    numerical_error: float = 0.0
    numerical_validation: bool = True
    aggregation_validation: bool = True
    recurrence_error: float = 0.0
    maximum_validated_agents: int = 0
    agent_count: int = 0

    def clone(self) -> _CheckpointState:
        return replace(self, cells=self.cells.copy())


_EMPTY_STATE = _CheckpointState()


class OccupancyField:
    """Sparse voxel-time occupancy state shared across sequentially committed agents."""

    def __init__(self) -> None:
        self._states: dict[int, _CheckpointState] = {}
        self._agent_ids: set[str] = set()
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonically incremented revision after each committed injection."""

        return self._revision

    def moments_at(self, check_index: int, voxel: VoxelIndex) -> CoOccupancyMoments:
        """Return stored occupancy moments for (check_index, voxel) or empty moments."""

        if check_index < 0:
            raise ValueError("check_index must be non-negative.")
        cells = self._state(check_index).cells
        stored = cells.get(voxel)
        return _EMPTY_MOMENTS if stored is None else stored

    def is_empty_at(self, check_index: int) -> bool:
        """Return True if no prior agent has injected occupancy at check_index."""

        if check_index < 0:
            raise ValueError("check_index must be non-negative.")
        return self._state(check_index).agent_count == 0

    def bound_incremental_risk(
        self,
        check_index: int,
        candidate: VoxelOccupancyDistribution,
    ) -> CheckpointRiskBound:
        """Evaluate incremental co-occupancy risk for candidate at check_index."""

        if check_index < 0:
            raise ValueError("check_index must be non-negative.")
        if self.is_empty_at(check_index):
            return CheckpointRiskBound(
                model_risk=0.0,
                tail_overlap_upper_bound=0.0,
                numerical_error_upper_bound=0.0,
                conservative_upper_bound=0.0,
                numerical_error_validated=(
                    candidate.numerical_error_validated
                    and candidate.risk_aggregation_validated
                ),
            )

        state = self._state(check_index)
        cells = state.cells
        get_cell = cells.get
        terms: list[float] = []
        for voxel, candidate_mass in candidate.masses.items():
            previous = get_cell(voxel)
            if previous is not None:
                terms.append(candidate_mass * previous.prob_at_least_one)
        model_risk = math.fsum(terms)
        candidate_term_count = len(candidate.masses)
        tail_bound = min(
            1.0,
            candidate.omitted_mass_upper_bound + state.tail,
        )
        numerical_bound = min(
            1.0,
            candidate.numerical_error_upper_bound
            + state.numerical_error
            + state.recurrence_error
            + candidate_term_count * candidate.candidate_sum_rounding_error_per_term,
        )
        prior_count = state.agent_count
        candidate_agent_limit = candidate.maximum_validated_prior_agents or 0
        prior_agent_limit = state.maximum_validated_agents
        conservative = min(1.0, model_risk + tail_bound + numerical_bound)
        return CheckpointRiskBound(
            model_risk=model_risk,
            tail_overlap_upper_bound=tail_bound,
            numerical_error_upper_bound=numerical_bound,
            conservative_upper_bound=conservative,
            numerical_error_validated=(
                candidate.numerical_error_validated
                and state.numerical_validation
                and candidate.risk_aggregation_validated
                and state.aggregation_validation
                and prior_count <= candidate_agent_limit
                and prior_count <= prior_agent_limit
            ),
        )

    def add_agent(
        self,
        agent_id: str,
        distributions: Mapping[int, VoxelOccupancyDistribution],
    ) -> None:
        """Atomically inject all checkpoint occupancy distributions for one agent."""

        if not agent_id:
            raise ValueError("agent_id must be non-empty.")
        if agent_id in self._agent_ids:
            raise ValueError(f"agent_id already injected: {agent_id}")
        if not distributions:
            raise ValueError("distributions must be non-empty.")
        if any(check_index < 0 for check_index in distributions):
            raise ValueError("Checkpoint indices must be non-negative.")

        states = self._states.copy()
        for check_index, distribution in distributions.items():
            state = self._state(check_index).clone()
            states[check_index] = state
            updated_cells = state.cells
            for voxel, probability in distribution.masses.items():
                previous = updated_cells.get(voxel)
                updated_cells[voxel] = (
                    _EMPTY_MOMENTS if previous is None else previous
                ).with_agent(probability)
            state.tail = min(
                1.0,
                state.tail + distribution.omitted_mass_upper_bound,
            )
            state.numerical_error = min(
                1.0,
                state.numerical_error + distribution.numerical_error_upper_bound,
            )
            state.numerical_validation = (
                state.numerical_validation
                and distribution.numerical_error_validated
            )
            state.aggregation_validation = (
                state.aggregation_validation
                and distribution.risk_aggregation_validated
            )
            state.recurrence_error = min(
                1.0,
                state.recurrence_error
                + distribution.recurrence_rounding_error_per_agent,
            )
            distribution_limit = distribution.maximum_validated_prior_agents or 0
            state.maximum_validated_agents = min(
                state.maximum_validated_agents if state.agent_count else distribution_limit,
                distribution_limit,
            )
            state.agent_count = state.agent_count + 1

        self._states = states
        self._agent_ids.add(agent_id)
        self._revision += 1

    def agent_ids(self) -> frozenset[str]:
        """Return the set of agent IDs committed into this field."""

        return frozenset(self._agent_ids)

    def clone(self) -> "OccupancyField":
        """Create an independent copy for transactional staged updates."""

        copied = OccupancyField()
        copied._states = {k: v.clone() for k, v in self._states.items()}
        copied._agent_ids = set(self._agent_ids)
        copied._revision = self._revision
        return copied

    def assign_from(self, validated_copy: "OccupancyField") -> None:
        """Replace state atomically using a validated working copy."""

        if not isinstance(validated_copy, OccupancyField):
            raise TypeError("validated_copy must be an OccupancyField instance.")
        copied = validated_copy.clone()
        self._states = copied._states
        self._agent_ids = copied._agent_ids
        self._revision = copied._revision

    cell = moments_at
    evaluate_candidate = bound_incremental_risk


    def inject_agent(
        self, agent_id: str, distributions: Mapping[int, VoxelOccupancyDistribution]
    ) -> None:
        """Forward legacy injection calls to the transactional update."""
        self.add_agent(agent_id, distributions)

    injected_agent_ids = agent_ids

    replace_with = assign_from

    def _state(self, index: int) -> _CheckpointState:
        return self._states.get(index, _EMPTY_STATE)


SharedOccupancyField = OccupancyField
RiskEstimate = CheckpointRiskBound
