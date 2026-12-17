from __future__ import annotations

import heapq
import itertools
import math
import time
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Protocol, Sequence

from p3da.core.geometry import SeparationConstraint, closest_approach
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import (
    KinematicLimits,
    enumerate_motion_primitives,
    evaluate_transition,
    transition_velocity,
)
from p3da.core.types import VoxelIndex
from p3da.io import wire
from p3da.mapf.heuristics import reverse_distances
from p3da.mapf.types import (
    CBSMetrics,
    CBSResult,
    EdgeConstraint,
    KinematicState,
    MAPFPath,
    MAPFRequest,
    PairConflict,
)


_MAX_PATH_COST = 2**63 - 1


class _DeadlineCheck(Protocol):
    def check(self) -> None: ...


@dataclass(frozen=True, slots=True)
class _LowLevelPlanResult:
    path: MAPFPath | None
    expanded: int
    failure_reason: str | None


@dataclass(frozen=True, slots=True)
class _CBSNode:
    constraints: frozenset[EdgeConstraint]
    paths: Mapping[str, MAPFPath]


class CBS:
    """Optimal Conflict-Based Search resolving synchronous continuous segment conflicts."""

    ALGORITHM_ID = "continuous_cbs"
    algorithm_name = ALGORITHM_ID

    def __init__(
        self,
        navigation_grid: NavigationGrid,
        kinematic_limits: KinematicLimits,
        step_duration_s: float,
        horizon_step: int,
        separation_constraint: SeparationConstraint,
        maximum_low_level_expansions: int = 500_000,
        maximum_high_level_expansions: int = 10_000,
        maximum_wall_time_s: float = 60.0,
    ) -> None:
        if not math.isfinite(step_duration_s) or step_duration_s <= 0.0:
            raise ValueError("step_duration_s must be finite and positive.")
        if horizon_step <= 0:
            raise ValueError("horizon_step must be a positive integer.")
        if maximum_low_level_expansions <= 0:
            raise ValueError("maximum_low_level_expansions must be a positive integer.")
        if maximum_high_level_expansions <= 0:
            raise ValueError("maximum_high_level_expansions must be a positive integer.")
        if not math.isfinite(maximum_wall_time_s) or maximum_wall_time_s <= 0.0:
            raise ValueError("maximum_wall_time_s must be finite and positive.")
        self._grid = navigation_grid
        self._limits = kinematic_limits
        self._step_duration_s = step_duration_s
        self._horizon_step = horizon_step
        self._separation = separation_constraint
        self._maximum_low_level_expansions = maximum_low_level_expansions
        self._maximum_high_level_expansions = maximum_high_level_expansions
        self._maximum_wall_time_s = maximum_wall_time_s
        self._actions = enumerate_motion_primitives(
            navigation_grid.lattice,
            step_duration_s,
            kinematic_limits,
        )
        self._heuristic_cache: dict[VoxelIndex, Mapping[VoxelIndex, int]] = {}

    def solve(self, requests: Sequence[MAPFRequest]) -> CBSResult:
        """Minimize sum-of-arrival-steps under continuous edge separation constraints."""

        started_at = time.perf_counter()
        if not requests:
            raise ValueError("requests must be non-empty.")
        identifiers = [request.agent_id for request in requests]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Agent IDs in requests must be unique.")
        if any(
            not self._grid.is_free(request.start)
            or not self._grid.is_free(request.goal)
            for request in requests
        ):
            raise ValueError("All start and goal voxels must be navigable.")

        deadline_monotonic_s = started_at + self._maximum_wall_time_s
        low_level_expanded = 0
        initial_paths: dict[str, MAPFPath] = {}
        for request in requests:
            low_level = self._low_level_plan(
                request,
                frozenset(),
                deadline_monotonic_s,
            )
            low_level_expanded += low_level.expanded
            if low_level.path is None:
                return self._failure(
                    (
                        wire.INITIAL_LOW_LEVEL_INFEASIBLE
                        if low_level.failure_reason == wire.OPEN_EXHAUSTED
                        else low_level.failure_reason or wire.INITIAL_LOW_LEVEL_INFEASIBLE
                    ),
                    started_at,
                    0,
                    low_level_expanded,
                    0,
                )
            initial_paths[request.agent_id] = low_level.path

        root = _CBSNode(frozenset(), MappingProxyType(initial_paths))
        tie_breaker = itertools.count()
        queue: list[tuple[int, int, _CBSNode]] = [
            (self._path_cost(initial_paths), next(tie_breaker), root)
        ]
        visited: set[frozenset[EdgeConstraint]] = {frozenset()}
        high_expanded = 0
        generated = 1
        request_by_id = {request.agent_id: request for request in requests}

        while queue:
            if time.perf_counter() >= deadline_monotonic_s:
                return self._failure(
                    wire.WALL_TIME_LIMIT,
                    started_at,
                    high_expanded,
                    low_level_expanded,
                    generated,
                )
            if high_expanded >= self._maximum_high_level_expansions:
                return self._failure(
                    wire.HIGH_LEVEL_EXPANSION_LIMIT,
                    started_at,
                    high_expanded,
                    low_level_expanded,
                    generated,
                )
            _, _, node = heapq.heappop(queue)
            high_expanded += 1
            conflict = self._first_conflict(node.paths)
            if conflict is None:
                return CBSResult(
                    success=True,
                    failure_reason=None,
                    paths=node.paths,
                    sum_of_arrival_steps=self._path_cost(node.paths),
                    metrics=CBSMetrics(
                        high_level_expanded=high_expanded,
                        low_level_expanded=low_level_expanded,
                        generated_high_level_nodes=generated,
                        wall_time_s=time.perf_counter() - started_at,
                    ),
                )

            branches = (
                EdgeConstraint(
                    conflict.first_agent_id,
                    conflict.main_step,
                    conflict.first_start,
                    conflict.first_end,
                ),
                EdgeConstraint(
                    conflict.second_agent_id,
                    conflict.main_step,
                    conflict.second_start,
                    conflict.second_end,
                ),
            )
            for constraint in branches:
                child_constraints = frozenset((*node.constraints, constraint))
                if child_constraints in visited:
                    continue
                visited.add(child_constraints)
                low_level = self._low_level_plan(
                    request_by_id[constraint.agent_id],
                    child_constraints,
                    deadline_monotonic_s,
                )
                low_level_expanded += low_level.expanded
                if low_level.failure_reason in {wire.WALL_TIME_LIMIT, wire.LOW_LEVEL_EXPANSION_LIMIT}:
                    return self._failure(
                        low_level.failure_reason,
                        started_at,
                        high_expanded,
                        low_level_expanded,
                        generated,
                    )
                if low_level.path is None:
                    continue
                child_paths = dict(node.paths)
                child_paths[constraint.agent_id] = low_level.path
                child = _CBSNode(child_constraints, MappingProxyType(child_paths))
                heapq.heappush(queue, (self._path_cost(child_paths), next(tie_breaker), child))
                generated += 1

        return self._failure(
            wire.OPEN_EXHAUSTED,
            started_at,
            high_expanded,
            low_level_expanded,
            generated,
        )

    def _low_level_plan(
        self,
        request: MAPFRequest,
        constraints: frozenset[EdgeConstraint],
        deadline_monotonic_s: float,
    ) -> _LowLevelPlanResult:
        """Run constrained single-agent space-time A* under kinodynamic and edge constraints."""

        relevant = {
            constraint
            for constraint in constraints
            if constraint.agent_id == request.agent_id
        }
        if time.perf_counter() >= deadline_monotonic_s:
            return _LowLevelPlanResult(None, 0, wire.WALL_TIME_LIMIT)
        start = KinematicState(request.start, 0, request.initial_velocity_mps)
        queue: list[tuple[float, int, int, KinematicState]] = []
        tie_breaker = itertools.count()
        expanded = 0
        try:
            start_h = self._heuristic_steps(
                request.start,
                request.goal,
                deadline_monotonic_s=deadline_monotonic_s,
            )
        except TimeoutError:
            return _LowLevelPlanResult(None, 0, wire.WALL_TIME_LIMIT)
        heapq.heappush(queue, (start_h, 0, next(tie_breaker), start))
        best: dict[KinematicState, int] = {start: 0}
        parent: dict[KinematicState, KinematicState] = {}
        while queue:
            if time.perf_counter() >= deadline_monotonic_s:
                return _LowLevelPlanResult(None, expanded, wire.WALL_TIME_LIMIT)
            _, cost, _, state = heapq.heappop(queue)
            if cost != best.get(state):
                continue
            if expanded >= self._maximum_low_level_expansions:
                return _LowLevelPlanResult(None, expanded, wire.LOW_LEVEL_EXPANSION_LIMIT)
            expanded += 1
            if state.voxel == request.goal and self._goal_hold_allowed(
                request.agent_id,
                state,
                relevant,
            ):
                states = [state]
                while states[-1] in parent:
                    states.append(parent[states[-1]])
                states.reverse()
                return _LowLevelPlanResult(
                    MAPFPath(tuple(item.voxel for item in states)),
                    expanded,
                    None,
                )
            # Enforce at least one post-arrival hold step within horizon_step.
            if state.main_step >= self._horizon_step - 1:
                continue
            current_position = self._grid.lattice.voxel_center(state.voxel)
            for action in self._actions:
                next_voxel = (
                    state.voxel[0] + action.offset[0],
                    state.voxel[1] + action.offset[1],
                    state.voxel[2] + action.offset[2],
                )
                if not self._grid.is_free(next_voxel):
                    continue
                next_position = self._grid.lattice.voxel_center(next_voxel)
                if not self._grid.is_segment_free(current_position, next_position):
                    continue
                if EdgeConstraint(
                    request.agent_id,
                    state.main_step,
                    state.voxel,
                    next_voxel,
                ) in relevant:
                    continue
                kinematics = evaluate_transition(
                    current_position,
                    next_position,
                    self._step_duration_s,
                    self._limits,
                    previous_velocity_mps=state.previous_velocity_mps,
                )
                if not kinematics.accepted:
                    continue
                next_state = KinematicState(
                    next_voxel,
                    state.main_step + 1,
                    transition_velocity(current_position, next_position, self._step_duration_s),
                )
                new_cost = cost + 1
                if new_cost >= best.get(next_state, _MAX_PATH_COST):
                    continue
                best[next_state] = new_cost
                parent[next_state] = state
                try:
                    h_val = self._heuristic_steps(
                        next_voxel,
                        request.goal,
                        deadline_monotonic_s=deadline_monotonic_s,
                    )
                except TimeoutError:
                    return _LowLevelPlanResult(None, expanded, wire.WALL_TIME_LIMIT)
                heapq.heappush(queue, (new_cost + h_val, new_cost, next(tie_breaker), next_state))
        return _LowLevelPlanResult(None, expanded, wire.OPEN_EXHAUSTED)

    def _goal_hold_allowed(
        self,
        agent_id: str,
        state: KinematicState,
        constraints: set[EdgeConstraint],
    ) -> bool:
        """Check braking feasibility and absence of goal-hold edge constraints until horizon."""

        goal_position = self._grid.lattice.voxel_center(state.voxel)
        braking = evaluate_transition(
            goal_position,
            goal_position,
            self._step_duration_s,
            self._limits,
            previous_velocity_mps=state.previous_velocity_mps,
        )
        if not braking.accepted:
            return False
        return all(
            EdgeConstraint(agent_id, step, state.voxel, state.voxel) not in constraints
            for step in range(state.main_step, self._horizon_step)
        )

    def _heuristic_steps(
        self,
        current: VoxelIndex,
        goal: VoxelIndex,
        *,
        deadline: _DeadlineCheck | None = None,
        deadline_monotonic_s: float | None = None,
    ) -> float:
        """Return unit-step backward BFS distance lower bound on the obstacle-free grid."""

        if goal not in self._heuristic_cache:
            self._heuristic_cache[goal] = MappingProxyType(
                self._build_static_heuristic(
                    goal,
                    deadline=deadline,
                    deadline_monotonic_s=deadline_monotonic_s,
                )
            )
        value = self._heuristic_cache[goal].get(current)
        return math.inf if value is None else float(value)

    def _build_static_heuristic(
        self,
        goal: VoxelIndex,
        deadline: _DeadlineCheck | None = None,
        deadline_monotonic_s: float | None = None,
    ) -> dict[VoxelIndex, int]:
        """Populate backward BFS hop distance from goal while checking solver deadlines."""

        def check() -> None:
            if deadline is not None:
                deadline.check()
            elif deadline_monotonic_s is not None and time.perf_counter() >= deadline_monotonic_s:
                raise TimeoutError(wire.WALL_TIME_LIMIT)

        return reverse_distances(self._grid, self._actions, goal, check)

    def _first_conflict(self, paths: Mapping[str, MAPFPath]) -> PairConflict | None:
        """Return earliest synchronous separation conflict across all agent pairs."""

        identifiers = sorted(paths)
        for step in range(self._horizon_step):
            for first_index, first_id in enumerate(identifiers):
                first_path = paths[first_id]
                for second_id in identifiers[first_index + 1 :]:
                    second_path = paths[second_id]
                    first_start = first_path.voxel_at(step)
                    first_end = first_path.voxel_at(step + 1)
                    second_start = second_path.voxel_at(step)
                    second_end = second_path.voxel_at(step + 1)
                    separation = closest_approach(
                        self._grid.lattice.voxel_center(first_start),
                        self._grid.lattice.voxel_center(first_end),
                        self._grid.lattice.voxel_center(second_start),
                        self._grid.lattice.voxel_center(second_end),
                    )
                    if not self._separation.is_satisfied_by(separation):
                        return PairConflict(
                            first_id,
                            second_id,
                            step,
                            first_start,
                            first_end,
                            second_start,
                            second_end,
                            separation.minimum_distance_m,
                        )
        return None

    @staticmethod
    def _path_cost(paths: Mapping[str, MAPFPath]) -> int:
        return sum(path.arrival_step for path in paths.values())

    @staticmethod
    def _failure(
        reason: str,
        started_at: float,
        high_expanded: int,
        low_expanded: int,
        generated: int,
    ) -> CBSResult:
        return CBSResult(
            success=False,
            failure_reason=reason,
            paths={},
            sum_of_arrival_steps=None,
            metrics=CBSMetrics(
                high_level_expanded=high_expanded,
                low_level_expanded=low_expanded,
                generated_high_level_nodes=generated,
                wall_time_s=time.perf_counter() - started_at,
            ),
        )


ContinuousCBS = CBS
