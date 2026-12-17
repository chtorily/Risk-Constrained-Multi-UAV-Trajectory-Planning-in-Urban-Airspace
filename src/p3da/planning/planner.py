from __future__ import annotations

import heapq
import itertools
import math
import time
from collections import OrderedDict
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping

from p3da.core._validate import require_finite_vector3
from p3da.core.geometry import lerp_position
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import (
    KinematicLimits,
    enumerate_motion_primitives,
    evaluate_transition,
    transition_velocity,
)
from p3da.core.time_grid import TemporalGrid
from p3da.core.trajectory import MotionSegment, TimedWaypoint, Trajectory
from p3da.core.types import Vector3, VoxelIndex
from p3da.io import wire
from p3da.planning.separation import SeparationReservationTable
from p3da.risk.audit import PathRiskAudit, audit_path_risk
from p3da.risk.budget import PathRiskBudget
from p3da.risk.gaussian import DiagonalGaussianModel, TruncationPolicy, VoxelOccupancyDistribution
from p3da.risk.occupancy_field import CheckpointRiskBound, OccupancyField


_EMPTY_FIELD_RISK_ESTIMATE = CheckpointRiskBound(0.0, 0.0, 0.0, 0.0, False)


_MAX_GRAPH_CACHE_ENTRIES = 16


_MAX_HEURISTIC_CACHE_ENTRIES = 256


def _deadline_reached(deadline_monotonic_s: float | None) -> bool:
    """Compare time.perf_counter() against an optional monotonic deadline in seconds."""

    return (
        deadline_monotonic_s is not None
        and time.perf_counter() >= deadline_monotonic_s
    )


class PlanningFailure(StrEnum):
    """Planner termination codes."""

    INVALID_REQUEST = wire.INVALID_REQUEST
    START_SEPARATION = wire.START_SEPARATION_INFEASIBLE
    START_RISK = wire.START_RISK_INFEASIBLE
    EXPANSION_LIMIT = wire.EXPANSION_LIMIT
    OPEN_EXHAUSTED = wire.OPEN_EXHAUSTED
    WALL_TIME_LIMIT = wire.WALL_TIME_LIMIT


@dataclass(frozen=True, slots=True)
class PlanningRequest:
    """Single-agent origin, destination, start step, and allocated risk budget."""

    agent_id: str
    start: VoxelIndex
    goal: VoxelIndex
    delta_i: float
    start_step: int = 0
    initial_velocity_mps: Vector3 = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not self.agent_id:
            raise ValueError("agent_id must be non-empty.")
        if self.start_step < 0:
            raise ValueError("start_step must be non-negative.")
        if not math.isfinite(self.delta_i) or not 0.0 <= self.delta_i <= 1.0:
            raise ValueError("delta_i must lie in [0, 1].")
        require_finite_vector3("initial_velocity_mps", self.initial_velocity_mps)


@dataclass(frozen=True, slots=True)
class ObjectiveWeights:
    """Non-negative scalar objective weights for search expansion."""

    time_cost_per_s: float = 1.0
    distance_cost_per_m: float = 0.0
    risk_cost: float = 0.0

    def __post_init__(self) -> None:
        values = (self.time_cost_per_s, self.distance_cost_per_m, self.risk_cost)
        if any(not math.isfinite(value) or value < 0.0 for value in values):
            raise ValueError("All planner objective weights must be finite and non-negative.")
        if self.time_cost_per_s == 0.0 and self.distance_cost_per_m == 0.0:
            raise ValueError("At least one of time_cost_per_s or distance_cost_per_m must be positive.")


@dataclass(frozen=True, slots=True)
class PlannerConfig:
    """Horizon, terminal goal-hold duration, expansion caps, and risk enforcement switches."""

    horizon_step: int
    minimum_goal_hold_steps: int = 1
    maximum_expansions: int = 1_000_000
    require_validated_numerics: bool = True
    maximum_numerical_error_fraction: float = 0.01
    enforce_model_risk_constraint: bool = True
    use_heuristic: bool = True
    weights: ObjectiveWeights = ObjectiveWeights()

    def __post_init__(self) -> None:
        if self.horizon_step <= 0:
            raise ValueError("horizon_step must be a positive integer.")
        if self.minimum_goal_hold_steps <= 0:
            raise ValueError("minimum_goal_hold_steps must be a positive integer.")
        if self.maximum_expansions <= 0:
            raise ValueError("maximum_expansions must be a positive integer.")
        if (
            not math.isfinite(self.maximum_numerical_error_fraction)
            or not 0.0 < self.maximum_numerical_error_fraction <= 1.0
        ):
            raise ValueError("maximum_numerical_error_fraction must lie in (0, 1].")
        if self.weights.risk_cost != 0.0:
            raise ValueError("Model risk is enforced solely as a hard constraint; risk_cost must be 0.")
        if not isinstance(self.enforce_model_risk_constraint, bool):
            raise TypeError("enforce_model_risk_constraint must be a boolean.")


@dataclass(frozen=True, slots=True)
class PlanningContext:
    """Planning environment references shared read-only during single-agent search."""

    navigation_grid: NavigationGrid
    temporal_grid: TemporalGrid
    occupancy_field: OccupancyField
    reservations: SeparationReservationTable
    kinematic_limits: KinematicLimits
    support_policy: TruncationPolicy

    @property
    def revision(self) -> tuple[int, int]:
        """Return (occupancy_field.revision, reservations.revision)."""

        return self.occupancy_field.revision, self.reservations.revision


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    """Search effort and returned trajectory geometry counters."""

    generated_nodes: int
    expanded_nodes: int
    reopened_nodes: int
    peak_open_size: int
    obstacle_pruned: int
    kinematic_pruned: int
    separation_pruned: int
    risk_pruned: int
    risk_queries: int
    returned_path_nodes: int
    objective_cost: float | None
    physical_path_distance_m: float | None
    wait_time_s: float | None
    wall_time_s: float


@dataclass(frozen=True, slots=True)
class PlanningResult:
    """Single-agent search outcome including trajectory, audit, and resource metrics."""

    success: bool
    failure_reason: PlanningFailure | None
    trajectory: Trajectory | None
    risk_audit: PathRiskAudit | None
    risk_estimates: tuple[CheckpointRiskBound, ...]
    occupancy_distributions: Mapping[int, VoxelOccupancyDistribution]
    metrics: SearchMetrics
    context_revision: tuple[int, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "occupancy_distributions",
            MappingProxyType(dict(self.occupancy_distributions)),
        )
        if self.success:
            if self.failure_reason is not None or self.trajectory is None:
                raise ValueError("Successful result must contain a trajectory and no failure_reason.")
            if self.risk_audit is None or not self.risk_audit.accepted:
                raise ValueError("Successful result must contain an accepted PathRiskAudit.")
        elif self.failure_reason is None:
            raise ValueError("Failed result must report a PlanningFailure.")


@dataclass(frozen=True, slots=True)
class _SearchState:
    """Discrete graph state including previous-step velocity for acceleration bounds."""

    voxel: VoxelIndex
    main_step: int
    previous_velocity_mps: Vector3


@dataclass(slots=True)
class _MutableMetrics:
    """Mutable search counters accumulated during one plan() call."""

    generated_nodes: int = 0
    expanded_nodes: int = 0
    reopened_nodes: int = 0
    peak_open_size: int = 0
    obstacle_pruned: int = 0
    kinematic_pruned: int = 0
    separation_pruned: int = 0
    risk_pruned: int = 0
    risk_queries: int = 0


@dataclass(frozen=True, slots=True)
class _FinalCandidate:
    """Goal candidate verified by end-to-end kinematic, separation, and risk audits."""

    trajectory: Trajectory
    risk_audit: PathRiskAudit
    risk_estimates: tuple[CheckpointRiskBound, ...]
    distributions: Mapping[int, VoxelOccupancyDistribution]
    physical_distance_m: float
    wait_time_s: float


class P3DAPlanner:
    """Risk-constrained space-time A* planner for sequential multi-UAV coordination."""

    def __init__(self, config: PlannerConfig) -> None:
        self._config = config
        self._heuristic_cache: OrderedDict[
            tuple[NavigationGrid, float, KinematicLimits, VoxelIndex],
            Mapping[VoxelIndex, float],
        ] = OrderedDict()
        self._static_objective_graph_cache: OrderedDict[
            tuple[NavigationGrid, float, KinematicLimits],
            Mapping[
                VoxelIndex,
                tuple[tuple[VoxelIndex, float], ...],
            ],
        ] = OrderedDict()

    @property
    def config(self) -> PlannerConfig:
        """Return immutable planner configuration."""

        return self._config

    def plan(
        self,
        request: PlanningRequest,
        uncertainty: DiagonalGaussianModel,
        context: PlanningContext,
        deadline_monotonic_s: float | None = None,
        risk_budget: PathRiskBudget | None = None,
        deadline_perf_s: float | None = None,
    ) -> PlanningResult:
        """Search for and audit a trajectory against an optional time.perf_counter() deadline."""

        if deadline_perf_s is not None:
            deadline_monotonic_s = deadline_perf_s
        started_at = time.perf_counter()
        counters = _MutableMetrics()
        context_revision = context.revision
        if deadline_monotonic_s is not None and not math.isfinite(deadline_monotonic_s):
            raise ValueError("deadline_monotonic_s must be finite or None.")
        if deadline_monotonic_s is not None and started_at >= deadline_monotonic_s:
            return self._failure(
                PlanningFailure.WALL_TIME_LIMIT,
                counters,
                started_at,
                context_revision,
            )
        if self._is_invalid_request(request, context):
            return self._failure(
                PlanningFailure.INVALID_REQUEST,
                counters,
                started_at,
                context_revision,
            )

        grid = context.navigation_grid
        temporal = context.temporal_grid
        start_position = grid.lattice.voxel_center(request.start)
        initial_kinematics = evaluate_transition(
            (0.0, 0.0, 0.0),
            tuple(velocity * temporal.step_duration_s for velocity in request.initial_velocity_mps),
            temporal.step_duration_s,
            context.kinematic_limits,
        )
        if not initial_kinematics.accepted:
            return self._failure(
                PlanningFailure.INVALID_REQUEST,
                counters,
                started_at,
                context_revision,
            )
        if not context.reservations.audit_point(request.start_step, start_position).accepted:
            return self._failure(
                PlanningFailure.START_SEPARATION,
                counters,
                started_at,
                context_revision,
            )

        maximum_motion_steps = self._config.horizon_step - request.start_step
        maximum_path_checks = temporal.max_path_checkpoints(maximum_motion_steps)
        budget = risk_budget or PathRiskBudget(
            delta_i=request.delta_i,
            max_checks=maximum_path_checks,
        )
        if budget.max_checks != maximum_path_checks:
            raise ValueError("External risk_budget.max_checks mismatches horizon B_i.")
        checkpoint_risk_cache: dict[tuple[int, Vector3], CheckpointRiskBound] = {}
        segment_separation_cache: dict[MotionSegment, bool] = {}
        start_check_index = temporal.checkpoint_index_at_step(request.start_step)
        start_estimate = self._checkpoint_risk_estimate(
            start_check_index,
            start_position,
            uncertainty,
            context,
            checkpoint_risk_cache,
        )
        counters.risk_queries += 1
        if not self._risk_is_acceptable(
            start_estimate,
            budget,
            check_ordinal=0,
            defer_numerical_validation=context.occupancy_field.is_empty_at(start_check_index),
        ):
            return self._failure(
                PlanningFailure.START_RISK,
                counters,
                started_at,
                context_revision,
            )

        actions = enumerate_motion_primitives(
            grid.lattice,
            temporal.step_duration_s,
            context.kinematic_limits,
        )
        start_state = _SearchState(
            request.start,
            request.start_step,
            request.initial_velocity_mps,
        )
        open_queue: list[tuple[float, float, int, _SearchState]] = []
        tie_breaker = itertools.count()
        start_h = self._heuristic(
            request.start,
            request.goal,
            context,
            deadline_monotonic_s,
        )
        if start_h is None or _deadline_reached(deadline_monotonic_s):
            return self._failure(
                PlanningFailure.WALL_TIME_LIMIT,
                counters,
                started_at,
                context_revision,
            )
        heapq.heappush(open_queue, (start_h, 0.0, next(tie_breaker), start_state))
        counters.generated_nodes = 1
        counters.peak_open_size = 1
        best_cost: dict[_SearchState, float] = {start_state: 0.0}
        parent: dict[_SearchState, _SearchState] = {}
        closed_states: set[_SearchState] = set()
        expansion_limit_hit = False

        while open_queue:
            if deadline_monotonic_s is not None and time.perf_counter() >= deadline_monotonic_s:
                return self._failure(
                    PlanningFailure.WALL_TIME_LIMIT,
                    counters,
                    started_at,
                    context_revision,
                )
            _, cost, _, state = heapq.heappop(open_queue)
            if cost != best_cost.get(state):
                continue
            if counters.expanded_nodes >= self._config.maximum_expansions:
                expansion_limit_hit = True
                break
            counters.expanded_nodes += 1
            closed_states.add(state)

            if state.voxel == request.goal:
                final = self._finalize_candidate(
                    request,
                    state,
                    parent,
                    uncertainty,
                    context,
                    budget,
                    counters,
                    deadline_monotonic_s,
                )
                if final is not None:
                    return self._success(
                        final,
                        counters,
                        cost,
                        started_at,
                        context_revision,
                    )
                if _deadline_reached(deadline_monotonic_s):
                    return self._failure(
                        PlanningFailure.WALL_TIME_LIMIT,
                        counters,
                        started_at,
                        context_revision,
                    )

            latest_arrival = self._config.horizon_step - self._config.minimum_goal_hold_steps
            if state.main_step >= latest_arrival:
                continue

            current_position = grid.lattice.voxel_center(state.voxel)
            for action in actions:
                if _deadline_reached(deadline_monotonic_s):
                    return self._failure(
                        PlanningFailure.WALL_TIME_LIMIT,
                        counters,
                        started_at,
                        context_revision,
                    )
                next_voxel = tuple(
                    value + offset for value, offset in zip(state.voxel, action.offset)
                )
                typed_next = (int(next_voxel[0]), int(next_voxel[1]), int(next_voxel[2]))
                if not grid.is_free(typed_next):
                    counters.obstacle_pruned += 1
                    continue
                next_position = grid.lattice.voxel_center(typed_next)
                if not grid.is_segment_free(current_position, next_position):
                    counters.obstacle_pruned += 1
                    continue
                kinematics = evaluate_transition(
                    current_position,
                    next_position,
                    temporal.step_duration_s,
                    context.kinematic_limits,
                    previous_velocity_mps=state.previous_velocity_mps,
                )
                if not kinematics.accepted:
                    counters.kinematic_pruned += 1
                    continue
                segment = MotionSegment(
                    start_main_step=state.main_step,
                    start_position_m=current_position,
                    end_position_m=next_position,
                )
                separation_accepted = segment_separation_cache.get(segment)
                if separation_accepted is None:
                    separation_accepted = context.reservations.audit_segment(segment).accepted
                    segment_separation_cache[segment] = separation_accepted
                if not separation_accepted:
                    counters.separation_pruned += 1
                    continue
                edge_estimates = self._edge_risk_estimates(
                    segment,
                    uncertainty,
                    context,
                    budget,
                    counters,
                    checkpoint_risk_cache,
                    first_check_index=start_check_index,
                    deadline_monotonic_s=deadline_monotonic_s,
                )
                if _deadline_reached(deadline_monotonic_s):
                    return self._failure(
                        PlanningFailure.WALL_TIME_LIMIT,
                        counters,
                        started_at,
                        context_revision,
                    )
                if edge_estimates is None:
                    counters.risk_pruned += 1
                    continue

                move_distance = math.dist(current_position, next_position)
                increment = (
                    self._config.weights.time_cost_per_s * temporal.step_duration_s
                    + self._config.weights.distance_cost_per_m * move_distance
                )
                next_state = _SearchState(
                    voxel=typed_next,
                    main_step=state.main_step + 1,
                    previous_velocity_mps=transition_velocity(
                        current_position,
                        next_position,
                        temporal.step_duration_s,
                    ),
                )
                new_cost = cost + increment
                previous_best = best_cost.get(next_state)
                if previous_best is not None and new_cost >= previous_best:
                    continue
                if next_state in closed_states:
                    counters.reopened_nodes += 1
                best_cost[next_state] = new_cost
                parent[next_state] = state
                heuristic = self._heuristic(
                    typed_next,
                    request.goal,
                    context,
                    deadline_monotonic_s,
                )
                if heuristic is None:
                    return self._failure(
                        PlanningFailure.WALL_TIME_LIMIT,
                        counters,
                        started_at,
                        context_revision,
                    )
                estimate = new_cost + heuristic
                heapq.heappush(
                    open_queue,
                    (estimate, new_cost, next(tie_breaker), next_state),
                )
                counters.generated_nodes += 1
                counters.peak_open_size = max(counters.peak_open_size, len(open_queue))

        reason = (
            PlanningFailure.EXPANSION_LIMIT
            if expansion_limit_hit
            else PlanningFailure.OPEN_EXHAUSTED
        )
        return self._failure(reason, counters, started_at, context_revision)

    def _is_invalid_request(self, request: PlanningRequest, context: PlanningContext) -> bool:
        """Return True if start/goal voxels or step bounds violate context geometry."""

        if request.start_step >= self._config.horizon_step:
            return True
        if not context.navigation_grid.is_free(request.start):
            return True
        if not context.navigation_grid.is_free(request.goal):
            return True
        return request.start_step + self._config.minimum_goal_hold_steps > self._config.horizon_step

    def _risk_is_acceptable(
        self,
        estimate: CheckpointRiskBound,
        budget: PathRiskBudget,
        *,
        check_ordinal: int,
        defer_numerical_validation: bool = False,
    ) -> bool:
        """Check local risk and certificate error fraction at check_ordinal."""

        if not self._config.enforce_model_risk_constraint:
            return True
        if (
            self._config.require_validated_numerics
            and not estimate.numerical_error_validated
            and not defer_numerical_validation
        ):
            return False
        local_limit = budget.checkpoint_limit(check_ordinal)
        certificate_error = (
            estimate.tail_overlap_upper_bound + estimate.numerical_error_upper_bound
        )
        if local_limit == 0.0:
            if certificate_error != 0.0:
                return False
        elif certificate_error > self._config.maximum_numerical_error_fraction * local_limit:
            return False
        return estimate.conservative_upper_bound <= local_limit

    def _checkpoint_risk_estimate(
        self,
        check_index: int,
        position_m: Vector3,
        uncertainty: DiagonalGaussianModel,
        context: PlanningContext,
        cache: dict[tuple[int, Vector3], CheckpointRiskBound],
    ) -> CheckpointRiskBound:
        """Compute or retrieve cached incremental risk against OccupancyField."""

        key = (check_index, position_m)
        cached = cache.get(key)
        if cached is not None:
            return cached
        if context.occupancy_field.is_empty_at(check_index):
            estimate = _EMPTY_FIELD_RISK_ESTIMATE
        else:
            distribution = uncertainty.voxel_distribution(
                position_m,
                context.navigation_grid.lattice,
                context.support_policy,
            )
            estimate = context.occupancy_field.bound_incremental_risk(check_index, distribution)
        cache[key] = estimate
        return estimate

    def _edge_risk_estimates(
        self,
        segment: MotionSegment,
        uncertainty: DiagonalGaussianModel,
        context: PlanningContext,
        budget: PathRiskBudget,
        counters: _MutableMetrics,
        checkpoint_risk_cache: dict[tuple[int, Vector3], CheckpointRiskBound],
        *,
        first_check_index: int,
        deadline_monotonic_s: float | None,
    ) -> tuple[CheckpointRiskBound, ...] | None:
        """Evaluate all sub-step co-occupancy checkpoints along a candidate segment."""

        estimates: list[CheckpointRiskBound] = []
        for checkpoint in context.temporal_grid.edge_checkpoints(segment.start_main_step):
            if _deadline_reached(deadline_monotonic_s):
                return None
            position = lerp_position(
                segment.start_position_m,
                segment.end_position_m,
                checkpoint.edge_fraction,
            )
            estimate = self._checkpoint_risk_estimate(
                checkpoint.check_index,
                position,
                uncertainty,
                context,
                checkpoint_risk_cache,
            )
            counters.risk_queries += 1
            if not self._risk_is_acceptable(
                estimate,
                budget,
                check_ordinal=checkpoint.check_index - first_check_index,
                defer_numerical_validation=context.occupancy_field.is_empty_at(
                    checkpoint.check_index
                ),
            ):
                return None
            estimates.append(estimate)
        return tuple(estimates)

    def _finalize_candidate(
        self,
        request: PlanningRequest,
        goal_state: _SearchState,
        parent: Mapping[_SearchState, _SearchState],
        uncertainty: DiagonalGaussianModel,
        context: PlanningContext,
        budget: PathRiskBudget,
        counters: _MutableMetrics,
        deadline_monotonic_s: float | None,
    ) -> _FinalCandidate | None:
        """Run end-to-end kinematics, continuous separation, and full trajectory risk audit."""

        states = [goal_state]
        while states[-1] in parent:
            states.append(parent[states[-1]])
        states.reverse()
        waypoints = tuple(
            TimedWaypoint(
                state.main_step,
                context.navigation_grid.lattice.voxel_center(state.voxel),
            )
            for state in states
        )
        trajectory = Trajectory(waypoints)

        previous_velocity = request.initial_velocity_mps
        for segment in trajectory.segments():
            if _deadline_reached(deadline_monotonic_s):
                return None
            audit = evaluate_transition(
                segment.start_position_m,
                segment.end_position_m,
                context.temporal_grid.step_duration_s,
                context.kinematic_limits,
                previous_velocity_mps=previous_velocity,
            )
            if not audit.accepted:
                return None
            previous_velocity = transition_velocity(
                segment.start_position_m,
                segment.end_position_m,
                context.temporal_grid.step_duration_s,
            )
        for _ in range(trajectory.end_step, self._config.horizon_step):
            if _deadline_reached(deadline_monotonic_s):
                return None
            audit = evaluate_transition(
                trajectory.goal_position_m,
                trajectory.goal_position_m,
                context.temporal_grid.step_duration_s,
                context.kinematic_limits,
                previous_velocity_mps=previous_velocity,
            )
            if not audit.accepted:
                return None
            previous_velocity = (0.0, 0.0, 0.0)

        if _deadline_reached(deadline_monotonic_s):
            return None
        separation = context.reservations.audit_trajectory(
            trajectory,
            self._config.horizon_step,
        )
        if not separation.accepted:
            return None

        distributions: dict[int, VoxelOccupancyDistribution] = {}
        estimates: list[CheckpointRiskBound] = []
        samples = trajectory.sample_checkpoints(
            context.temporal_grid,
            hold_until_step=self._config.horizon_step,
        )
        for sample in samples:
            if _deadline_reached(deadline_monotonic_s):
                return None
            distribution = uncertainty.voxel_distribution(
                sample.position_m,
                context.navigation_grid.lattice,
                context.support_policy,
            )
            estimate = context.occupancy_field.bound_incremental_risk(sample.check_index, distribution)
            counters.risk_queries += 1
            distributions[sample.check_index] = distribution
            estimates.append(estimate)
        risk_audit = audit_path_risk(
            estimates,
            budget,
            allowed_certificate_error_fraction=self._config.maximum_numerical_error_fraction,
            enforce_budget=self._config.enforce_model_risk_constraint,
            require_validated_numerics=(
                self._config.require_validated_numerics
                and self._config.enforce_model_risk_constraint
            ),
        )
        if not risk_audit.accepted:
            return None

        distance = math.fsum(
            math.dist(segment.start_position_m, segment.end_position_m)
            for segment in trajectory.segments()
        )
        waits = sum(
            1
            for segment in trajectory.segments()
            if segment.start_position_m == segment.end_position_m
        )
        return _FinalCandidate(
            trajectory=trajectory,
            risk_audit=risk_audit,
            risk_estimates=tuple(estimates),
            distributions=MappingProxyType(distributions),
            physical_distance_m=distance,
            wait_time_s=waits * context.temporal_grid.step_duration_s,
        )

    def _heuristic(
        self,
        current: VoxelIndex,
        goal: VoxelIndex,
        context: PlanningContext,
        deadline_monotonic_s: float | None,
    ) -> float | None:
        """Return exact lower-bound static goal cost ignoring dynamics and other agents."""

        if not self._config.use_heuristic:
            return 0.0
        if _deadline_reached(deadline_monotonic_s):
            return None
        key = (
            context.navigation_grid,
            context.temporal_grid.step_duration_s,
            context.kinematic_limits,
            goal,
        )
        cached = self._heuristic_cache.get(key)
        if cached is not None:
            self._heuristic_cache.move_to_end(key)
        else:
            heuristic = self._build_static_objective_heuristic(
                goal,
                context,
                deadline_monotonic_s,
            )
            if heuristic is None:
                return None
            cached = MappingProxyType(heuristic)
            self._heuristic_cache[key] = cached
            if len(self._heuristic_cache) > _MAX_HEURISTIC_CACHE_ENTRIES:
                self._heuristic_cache.popitem(last=False)
        return cached.get(current, math.inf)

    def _build_static_objective_heuristic(
        self,
        goal: VoxelIndex,
        context: PlanningContext,
        deadline_monotonic_s: float | None,
    ) -> dict[VoxelIndex, float] | None:
        """Run backward Dijkstra over the static obstacle-free action graph from goal."""

        grid = context.navigation_grid
        if not grid.is_free(goal):
            return {}
        graph = self._static_objective_graph(context, deadline_monotonic_s)
        if graph is None:
            return None
        queue: list[tuple[float, VoxelIndex]] = [(0.0, goal)]
        distance: dict[VoxelIndex, float] = {goal: 0.0}
        while queue:
            if _deadline_reached(deadline_monotonic_s):
                return None
            cost, current = heapq.heappop(queue)
            if cost != distance.get(current):
                continue
            for predecessor, edge_cost in graph.get(current, ()):
                new_cost = cost + edge_cost
                if new_cost >= distance.get(predecessor, math.inf):
                    continue
                distance[predecessor] = new_cost
                heapq.heappush(queue, (new_cost, predecessor))
        return distance

    def _static_objective_graph(
        self,
        context: PlanningContext,
        deadline_monotonic_s: float | None,
    ) -> Mapping[VoxelIndex, tuple[tuple[VoxelIndex, float], ...]] | None:
        """Build or retrieve cached reverse adjacency graph keyed by grid, step duration, and limits."""

        grid = context.navigation_grid
        cache_key = (grid, context.temporal_grid.step_duration_s, context.kinematic_limits)
        cached = self._static_objective_graph_cache.get(cache_key)
        if cached is not None:
            self._static_objective_graph_cache.move_to_end(cache_key)
            return cached
        actions = enumerate_motion_primitives(
            grid.lattice,
            context.temporal_grid.step_duration_s,
            context.kinematic_limits,
        )
        graph: dict[VoxelIndex, tuple[tuple[VoxelIndex, float], ...]] = {}
        for x_index in range(grid.shape[0]):
            for y_index in range(grid.shape[1]):
                for z_index in range(grid.shape[2]):
                    if _deadline_reached(deadline_monotonic_s):
                        return None
                    current = (x_index, y_index, z_index)
                    if not grid.is_free(current):
                        continue
                    current_position = grid.lattice.voxel_center(current)
                    predecessors: list[tuple[VoxelIndex, float]] = []
                    for action in actions:
                        if action.is_wait:
                            continue
                        predecessor = (
                            current[0] - action.offset[0],
                            current[1] - action.offset[1],
                            current[2] - action.offset[2],
                        )
                        if not grid.is_free(predecessor):
                            continue
                        predecessor_position = grid.lattice.voxel_center(predecessor)
                        if not grid.is_segment_free(predecessor_position, current_position):
                            continue
                        move_distance = math.dist(predecessor_position, current_position)
                        edge_cost = (
                            self._config.weights.time_cost_per_s * context.temporal_grid.step_duration_s
                            + self._config.weights.distance_cost_per_m * move_distance
                        )
                        predecessors.append((predecessor, edge_cost))
                    graph[current] = tuple(predecessors)
        immutable_graph = MappingProxyType(graph)
        self._static_objective_graph_cache[cache_key] = immutable_graph
        if len(self._static_objective_graph_cache) > _MAX_GRAPH_CACHE_ENTRIES:
            self._static_objective_graph_cache.popitem(last=False)
        return immutable_graph

    def _success(
        self,
        final: _FinalCandidate,
        counters: _MutableMetrics,
        objective_cost: float,
        started_at: float,
        context_revision: tuple[int, int],
    ) -> PlanningResult:
        """Assemble successful PlanningResult from verified trajectory candidate."""

        metrics = self._freeze_metrics(
            counters,
            started_at,
            returned_path_nodes=len(final.trajectory.waypoints),
            objective_cost=objective_cost,
            physical_distance_m=final.physical_distance_m,
            wait_time_s=final.wait_time_s,
        )
        return PlanningResult(
            success=True,
            failure_reason=None,
            trajectory=final.trajectory,
            risk_audit=final.risk_audit,
            risk_estimates=final.risk_estimates,
            occupancy_distributions=final.distributions,
            metrics=metrics,
            context_revision=context_revision,
        )

    def _failure(
        self,
        reason: PlanningFailure,
        counters: _MutableMetrics,
        started_at: float,
        context_revision: tuple[int, int],
    ) -> PlanningResult:
        """Assemble failed PlanningResult preserving accumulated search counters."""

        return PlanningResult(
            success=False,
            failure_reason=reason,
            trajectory=None,
            risk_audit=None,
            risk_estimates=(),
            occupancy_distributions={},
            metrics=self._freeze_metrics(counters, started_at),
            context_revision=context_revision,
        )

    @staticmethod
    def _freeze_metrics(
        counters: _MutableMetrics,
        started_at: float,
        returned_path_nodes: int = 0,
        objective_cost: float | None = None,
        physical_distance_m: float | None = None,
        wait_time_s: float | None = None,
    ) -> SearchMetrics:
        """Snapshot immutable search effort metrics with elapsed wall time."""

        return SearchMetrics(
            generated_nodes=counters.generated_nodes,
            expanded_nodes=counters.expanded_nodes,
            reopened_nodes=counters.reopened_nodes,
            peak_open_size=counters.peak_open_size,
            obstacle_pruned=counters.obstacle_pruned,
            kinematic_pruned=counters.kinematic_pruned,
            separation_pruned=counters.separation_pruned,
            risk_pruned=counters.risk_pruned,
            risk_queries=counters.risk_queries,
            returned_path_nodes=returned_path_nodes,
            objective_cost=objective_cost,
            physical_path_distance_m=physical_distance_m,
            wait_time_s=wait_time_s,
            wall_time_s=time.perf_counter() - started_at,
        )


AgentRequest = PlanningRequest
PlanResult = PlanningResult
FailureReason = PlanningFailure
PlannerWeights = ObjectiveWeights
