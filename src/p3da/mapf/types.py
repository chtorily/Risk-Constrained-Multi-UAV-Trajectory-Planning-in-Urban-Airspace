from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping, NamedTuple, Protocol, Sequence

from p3da.core.geometry import SeparationConstraint
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import KinematicLimits
from p3da.core.types import Vector3, VoxelIndex
from p3da.io import wire


@dataclass(frozen=True, slots=True)
class MAPFRequest:
    """Single-agent origin and goal voxels for baseline MAPF solvers."""

    agent_id: str
    start: VoxelIndex
    goal: VoxelIndex
    initial_velocity_mps: Vector3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True, slots=True, order=True)
class EdgeConstraint:
    """Directed space-time edge prohibition for high-level CBS branching."""

    agent_id: str
    main_step: int
    start: VoxelIndex
    end: VoxelIndex


@dataclass(frozen=True, slots=True)
class MAPFPath:
    """Discrete voxel sequence from step 0 to arrival; agent holds goal thereafter."""

    voxels: tuple[VoxelIndex, ...]

    @property
    def arrival_step(self) -> int:
        """Main time step at which the agent arrives at its goal."""

        return len(self.voxels) - 1

    def voxel_at(self, main_step: int) -> VoxelIndex:
        """Return voxel occupied at main_step, holding at goal after arrival."""

        return self.voxels[min(main_step, self.arrival_step)]


@dataclass(frozen=True, slots=True)
class CBSMetrics:
    """Search effort counters for CBS."""

    high_level_expanded: int
    low_level_expanded: int
    generated_high_level_nodes: int
    wall_time_s: float


@dataclass(frozen=True, slots=True)
class CBSResult:
    """Joint outcome returned by CBS."""

    success: bool
    failure_reason: str | None
    paths: Mapping[str, MAPFPath]
    sum_of_arrival_steps: int | None
    metrics: CBSMetrics

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", MappingProxyType(dict(self.paths)))


@dataclass(frozen=True, slots=True)
class KinematicState:
    voxel: VoxelIndex
    main_step: int
    previous_velocity_mps: Vector3


class MAPFStatus(StrEnum):
    """Termination status for baseline MAPF solvers."""

    SOLVED = wire.SOLVED
    INFEASIBLE = wire.INFEASIBLE
    TIMEOUT = wire.TIMEOUT
    EXPANSION_LIMIT = wire.EXPANSION_LIMIT
    DEADLOCK = wire.DEADLOCK


@dataclass(frozen=True, slots=True)
class MAPFConfig:
    """Common environment, kinematics, separation, and resource bounds for MAPF baselines."""

    navigation_grid: NavigationGrid
    kinematic_limits: KinematicLimits
    step_duration_s: float
    horizon_step: int
    separation_constraint: SeparationConstraint
    maximum_wall_time_s: float = 60.0
    maximum_low_level_expansions: int = 500_000
    maximum_high_level_expansions: int = 20_000

    def __post_init__(self) -> None:
        if not math.isfinite(self.step_duration_s) or self.step_duration_s <= 0.0:
            raise ValueError("step_duration_s must be finite and positive.")
        if self.horizon_step <= 0:
            raise ValueError("horizon_step must be a positive integer.")
        if not math.isfinite(self.maximum_wall_time_s) or self.maximum_wall_time_s <= 0.0:
            raise ValueError("maximum_wall_time_s must be finite and positive.")
        if self.maximum_low_level_expansions <= 0:
            raise ValueError("maximum_low_level_expansions must be a positive integer.")
        if self.maximum_high_level_expansions <= 0:
            raise ValueError("maximum_high_level_expansions must be a positive integer.")


@dataclass(frozen=True, slots=True)
class MAPFMetrics:
    """Execution effort counters across prioritized and optimal MAPF solvers."""

    wall_time_s: float
    low_level_generated: int
    low_level_expanded: int
    high_level_generated: int | None
    high_level_expanded: int | None
    conflict_checks: int
    replans: int
    window_iterations: int | None = None
    safe_interval_states: int | None = None
    peak_open_size: int = 0


@dataclass(frozen=True, slots=True)
class MAPFResult:
    """output container across all MAPF baseline algorithms."""

    algorithm: str
    status: MAPFStatus
    paths: Mapping[str, MAPFPath]
    requested_agents: int
    planned_agents: int
    sum_of_arrival_steps: int | None
    makespan_steps: int | None
    total_distance_m: float | None
    total_wait_steps: int | None
    remaining_conflicts: int | None
    suboptimality_bound: float | None
    metrics: MAPFMetrics
    failure_reason: str | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", MappingProxyType(dict(self.paths)))
        if self.status is MAPFStatus.SOLVED:
            if self.planned_agents != self.requested_agents:
                raise ValueError("Solved MAPFResult must include paths for all requested agents.")
            if self.failure_reason is not None:
                raise ValueError("Solved MAPFResult must have failure_reason=None.")

    @property
    def success(self) -> bool:
        """Return True iff the joint solution passed terminal validation."""

        return self.status is MAPFStatus.SOLVED


@dataclass(frozen=True, slots=True)
class PairConflict:
    """Earliest synchronous edge pair violating continuous separation."""

    first_agent_id: str
    second_agent_id: str
    main_step: int
    first_start: VoxelIndex
    first_end: VoxelIndex
    second_start: VoxelIndex
    second_end: VoxelIndex
    minimum_distance_m: float


@dataclass(frozen=True, slots=True)
class LowLevelQuery:
    """Single-agent space-time search query with dynamic reserved paths and edge bans."""

    request: MAPFRequest
    edge_constraints: frozenset[EdgeConstraint] = frozenset()
    reserved_paths: Mapping[str, MAPFPath] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reserved_paths",
            MappingProxyType(dict(self.reserved_paths)),
        )


@dataclass(frozen=True, slots=True)
class LowLevelResult:
    """Outcome of a single low-level space-time A* search."""

    path: MAPFPath | None
    status: MAPFStatus
    path_cost: int | None
    lower_bound: float | None
    generated: int
    expanded: int
    peak_open_size: int
    failure_reason: str | None

    @classmethod
    def window(
        cls,
        voxels: tuple[VoxelIndex, ...] | None,
        generated: int,
        expanded: int,
        peak_open_size: int,
    ) -> LowLevelResult:
        """Record a local window without claiming a complete joint solution."""
        path = MAPFPath(voxels) if voxels is not None else None
        return cls(
            path, MAPFStatus.SOLVED if path else MAPFStatus.DEADLOCK,
            path.arrival_step if path else None, None, generated, expanded,
            peak_open_size, None if path else wire.WINDOW_LOW_LEVEL_FAILED,
        )

    @property
    def voxels(self) -> tuple[VoxelIndex, ...] | None:
        return self.path.voxels if self.path else None


class PathSummary(NamedTuple):
    sum_of_arrival_steps: int
    makespan_steps: int
    total_distance_m: float
    total_wait_steps: int


class MAPFSolver(Protocol):
    def solve(self, requests: Sequence[MAPFRequest]) -> MAPFResult | CBSResult: ...


_LowLevelState = KinematicState
_State = KinematicState
_FocalState = KinematicState
_WindowSearchState = KinematicState
ContinuousConflict = PairConflict
_Conflict = PairConflict
FocalLowLevelResult = LowLevelResult
