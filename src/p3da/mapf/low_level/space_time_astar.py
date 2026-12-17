from __future__ import annotations

import heapq
import itertools
import math
from types import MappingProxyType
from typing import Mapping

from p3da.core.geometry import closest_approach
from p3da.core.kinematics import (
    enumerate_motion_primitives,
    evaluate_transition,
    transition_velocity,
)
from p3da.core.types import VoxelIndex
from p3da.io import wire
from p3da.mapf.deadline import Deadline
from p3da.mapf.heuristics import reverse_distances
from p3da.mapf.types import (
    EdgeConstraint,
    KinematicState,
    LowLevelQuery,
    LowLevelResult,
    MAPFConfig,
    MAPFPath,
    MAPFRequest,
    MAPFStatus,
)


class SpaceTimeAStar:
    """Kinodynamic space-time A* respecting continuous segment separation reservations."""

    def __init__(self, config: MAPFConfig) -> None:
        self._config = config
        self._actions = enumerate_motion_primitives(
            config.navigation_grid.lattice,
            config.step_duration_s,
            config.kinematic_limits,
        )
        self._heuristic_cache: dict[VoxelIndex, Mapping[VoxelIndex, int]] = {}

    def plan(self, query: LowLevelQuery, deadline: Deadline) -> LowLevelResult:
        """Return earliest arrival trajectory satisfying kinematics, constraints, and goal hold."""

        request = query.request
        grid = self._config.navigation_grid
        if not grid.is_free(request.start) or not grid.is_free(request.goal):
            return LowLevelResult(
                None,
                MAPFStatus.INFEASIBLE,
                None,
                None,
                0,
                0,
                0,
                wire.INVALID_TERMINAL,
            )
        if self._point_conflicts(request.start, 0, query.reserved_paths, deadline):
            return LowLevelResult(
                None,
                MAPFStatus.INFEASIBLE,
                None,
                None,
                0,
                0,
                0,
                wire.START_CONFLICT,
            )

        start = KinematicState(request.start, 0, request.initial_velocity_mps)
        tie_breaker = itertools.count()
        queue: list[tuple[float, int, int, KinematicState]] = [
            (
                self._heuristic(request.start, request.goal, deadline),
                0,
                next(tie_breaker),
                start,
            )
        ]
        best: dict[KinematicState, int] = {start: 0}
        parent: dict[KinematicState, KinematicState] = {}
        generated = 1
        expanded = 0
        peak_open = 1

        while queue:
            deadline.check()
            _, cost, _, state = heapq.heappop(queue)
            if cost != best.get(state):
                continue
            if expanded >= self._config.maximum_low_level_expansions:
                return LowLevelResult(
                    None,
                    MAPFStatus.EXPANSION_LIMIT,
                    None,
                    float(queue[0][0]) if queue else None,
                    generated,
                    expanded,
                    peak_open,
                    wire.LOW_LEVEL_EXPANSION_LIMIT,
                )
            expanded += 1
            if state.voxel == request.goal and self._goal_hold_allowed(
                request,
                state,
                query,
                deadline,
            ):
                states = [state]
                while states[-1] in parent:
                    states.append(parent[states[-1]])
                states.reverse()
                return LowLevelResult(
                    MAPFPath(tuple(item.voxel for item in states)),
                    MAPFStatus.SOLVED,
                    state.main_step,
                    float(state.main_step),
                    generated,
                    expanded,
                    peak_open,
                    None,
                )
            # Enforce at least one post-arrival goal-hold step within horizon_step.
            if state.main_step >= self._config.horizon_step - 1:
                continue
            current_position = grid.lattice.voxel_center(state.voxel)
            for action in self._actions:
                next_voxel = (
                    state.voxel[0] + action.offset[0],
                    state.voxel[1] + action.offset[1],
                    state.voxel[2] + action.offset[2],
                )
                if not grid.is_free(next_voxel):
                    continue
                next_position = grid.lattice.voxel_center(next_voxel)
                if not grid.is_segment_free(current_position, next_position):
                    continue
                if EdgeConstraint(
                    request.agent_id,
                    state.main_step,
                    state.voxel,
                    next_voxel,
                ) in query.edge_constraints:
                    continue
                kinematics = evaluate_transition(
                    current_position,
                    next_position,
                    self._config.step_duration_s,
                    self._config.kinematic_limits,
                    previous_velocity_mps=state.previous_velocity_mps,
                )
                if not kinematics.accepted:
                    continue
                if self._segment_conflicts(
                    state.voxel,
                    next_voxel,
                    state.main_step,
                    query.reserved_paths,
                    deadline,
                ):
                    continue
                next_state = KinematicState(
                    next_voxel,
                    state.main_step + 1,
                    transition_velocity(
                        current_position,
                        next_position,
                        self._config.step_duration_s,
                    ),
                )
                new_cost = cost + 1
                if new_cost >= best.get(next_state, 2**63 - 1):
                    continue
                best[next_state] = new_cost
                parent[next_state] = state
                heapq.heappush(
                    queue,
                    (
                        new_cost + self._heuristic(next_voxel, request.goal, deadline),
                        new_cost,
                        next(tie_breaker),
                        next_state,
                    ),
                )
                generated += 1
            peak_open = max(peak_open, len(queue))

        return LowLevelResult(
            None,
            MAPFStatus.INFEASIBLE,
            None,
            None,
            generated,
            expanded,
            peak_open,
            wire.OPEN_EXHAUSTED,
        )

    def _heuristic(
        self,
        current: VoxelIndex,
        goal: VoxelIndex,
        deadline: Deadline,
    ) -> float:
        """Return unit-step static obstacle-free shortest distance lower bound."""

        if goal not in self._heuristic_cache:
            self._heuristic_cache[goal] = MappingProxyType(
                self._build_static_heuristic(goal, deadline)
            )
        value = self._heuristic_cache[goal].get(current)
        return math.inf if value is None else float(value)

    def _build_static_heuristic(
        self,
        goal: VoxelIndex,
        deadline: Deadline,
    ) -> dict[VoxelIndex, int]:
        """Compute reverse BFS distances from goal on the static action graph."""

        grid = self._config.navigation_grid
        return reverse_distances(grid, self._actions, goal, deadline.check)

    def _point_conflicts(
        self,
        voxel: VoxelIndex,
        main_step: int,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> bool:
        """Return True if occupying voxel at main_step violates separation."""

        candidate = self._config.navigation_grid.lattice.voxel_center(voxel)
        for path in reserved_paths.values():
            deadline.check()
            other = self._config.navigation_grid.lattice.voxel_center(path.voxel_at(main_step))
            separation = closest_approach(candidate, candidate, other, other)
            if not self._config.separation_constraint.is_satisfied_by(separation):
                return True
        return False

    def _segment_conflicts(
        self,
        start: VoxelIndex,
        end: VoxelIndex,
        main_step: int,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> bool:
        """Return True if segment [start, end] at main_step violates synchronous separation."""

        lattice = self._config.navigation_grid.lattice
        start_position = lattice.voxel_center(start)
        end_position = lattice.voxel_center(end)
        for path in reserved_paths.values():
            deadline.check()
            other_start = lattice.voxel_center(path.voxel_at(main_step))
            other_end = lattice.voxel_center(path.voxel_at(main_step + 1))
            separation = closest_approach(
                start_position,
                end_position,
                other_start,
                other_end,
            )
            if not self._config.separation_constraint.is_satisfied_by(separation):
                return True
        return False

    def _goal_hold_allowed(
        self,
        request: MAPFRequest,
        state: KinematicState,
        query: LowLevelQuery,
        deadline: Deadline,
    ) -> bool:
        """Verify terminal hover braking and separation while holding goal until horizon."""

        goal_position = self._config.navigation_grid.lattice.voxel_center(request.goal)
        braking = evaluate_transition(
            goal_position,
            goal_position,
            self._config.step_duration_s,
            self._config.kinematic_limits,
            previous_velocity_mps=state.previous_velocity_mps,
        )
        if not braking.accepted:
            return False
        for step in range(state.main_step, self._config.horizon_step):
            deadline.check()
            if EdgeConstraint(
                request.agent_id,
                step,
                request.goal,
                request.goal,
            ) in query.edge_constraints:
                return False
            if self._segment_conflicts(
                request.goal,
                request.goal,
                step,
                query.reserved_paths,
                deadline,
            ):
                return False
        return True


ContinuousSpaceTimeAStar = SpaceTimeAStar
