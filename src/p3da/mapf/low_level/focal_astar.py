from __future__ import annotations

import heapq
import itertools
import math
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
from p3da.mapf.heuristics import StaticDistanceHeuristic
from p3da.mapf.types import (
    EdgeConstraint,
    KinematicState,
    LowLevelResult,
    MAPFConfig,
    MAPFPath,
    MAPFRequest,
    MAPFStatus,
)


class FocalSpaceTimeAStar:
    """Low-level bounded-suboptimal focal A* minimizing continuous path conflicts."""

    def __init__(self, config: MAPFConfig, weight: float) -> None:
        if not math.isfinite(weight) or weight < 1.0:
            raise ValueError("ECBS weight must be finite and >= 1.0.")
        self._config = config
        self._weight = weight
        self._actions = enumerate_motion_primitives(
            config.navigation_grid.lattice,
            config.step_duration_s,
            config.kinematic_limits,
        )
        self._static_heuristic = StaticDistanceHeuristic(config)

    def plan(
        self,
        request: MAPFRequest,
        constraints: frozenset[EdgeConstraint],
        other_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> LowLevelResult:
        """Find a constrained path within weight * lower_bound while minimizing conflicts."""

        grid = self._config.navigation_grid
        if not grid.is_free(request.start) or not grid.is_free(request.goal):
            return self._failure(MAPFStatus.INFEASIBLE, 0, 0, 0, wire.INVALID_TERMINAL)
        start = KinematicState(request.start, 0, request.initial_velocity_mps)
        start_heuristic = self._heuristic(request.start, request.goal, deadline)
        stable_id = itertools.count()
        start_id = next(stable_id)
        open_states: dict[KinematicState, tuple[int, float, int, int]] = {
            start: (0, start_heuristic, 0, start_id)
        }
        open_heap: list[tuple[float, int, KinematicState]] = [
            (start_heuristic, start_id, start)
        ]
        pending_focal: list[tuple[float, int, KinematicState]] = [
            (start_heuristic, start_id, start)
        ]
        focal_heap: list[tuple[int, float, int, int, KinematicState]] = []
        best: dict[KinematicState, int] = {start: 0}
        secondary: dict[KinematicState, int] = {start: 0}
        parent: dict[KinematicState, KinematicState] = {}
        generated = 1
        expanded = 0
        peak_open = 1

        while open_states:
            deadline.check()
            if expanded >= self._config.maximum_low_level_expansions:
                return self._failure(
                    MAPFStatus.EXPANSION_LIMIT,
                    generated,
                    expanded,
                    peak_open,
                    wire.LOW_LEVEL_EXPANSION_LIMIT,
                )
            while open_heap:
                minimum_f, minimum_id, minimum_state = open_heap[0]
                current = open_states.get(minimum_state)
                if current is not None and current[3] == minimum_id:
                    break
                heapq.heappop(open_heap)
            if not open_heap:
                raise RuntimeError("ECBS low-level OPEN heap out of sync with open_states.")
            focal_limit = self._weight * minimum_f + 1.0e-12
            while pending_focal and pending_focal[0][0] <= focal_limit:
                candidate_f, candidate_id, candidate_state = heapq.heappop(pending_focal)
                current = open_states.get(candidate_state)
                if current is None or current[3] != candidate_id:
                    continue
                heapq.heappush(
                    focal_heap,
                    (current[2], candidate_f, current[0], candidate_id, candidate_state),
                )
            selected: tuple[int, float, int, int, KinematicState] | None = None
            while focal_heap:
                candidate = heapq.heappop(focal_heap)
                (
                    candidate_conflicts,
                    candidate_f,
                    candidate_cost,
                    candidate_id,
                    candidate_state,
                ) = candidate
                current = open_states.get(candidate_state)
                if (
                    current is None
                    or current[3] != candidate_id
                    or current[0] != candidate_cost
                    or current[2] != candidate_conflicts
                ):
                    continue
                if candidate_f > focal_limit:
                    heapq.heappush(pending_focal, (candidate_f, candidate_id, candidate_state))
                    continue
                selected = candidate
                break
            if selected is None:
                raise RuntimeError("ECBS low-level FOCAL heap failed to yield an active state.")

            conflict_score, _, cost, selected_id, state = selected
            current_values = open_states.pop(state)
            if current_values[3] != selected_id:
                continue
            if cost != best.get(state) or conflict_score != secondary.get(state):
                continue
            expanded += 1
            if state.voxel == request.goal and self._goal_hold_allowed(
                request,
                state,
                constraints,
                deadline,
            ):
                states = [state]
                while states[-1] in parent:
                    states.append(parent[states[-1]])
                states.reverse()
                return LowLevelResult(
                    path=MAPFPath(tuple(item.voxel for item in states)),
                    status=MAPFStatus.SOLVED,
                    path_cost=state.main_step,
                    lower_bound=minimum_f,
                    generated=generated,
                    expanded=expanded,
                    peak_open_size=peak_open,
                    failure_reason=None,
                )
            # Reserve at least one goal-hold step inside horizon_step.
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
                ) in constraints:
                    continue
                audit = evaluate_transition(
                    current_position,
                    next_position,
                    self._config.step_duration_s,
                    self._config.kinematic_limits,
                    previous_velocity_mps=state.previous_velocity_mps,
                )
                if not audit.accepted:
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
                edge_conflicts = self._edge_conflict_count(
                    state.voxel,
                    next_voxel,
                    state.main_step,
                    other_paths,
                    deadline,
                )
                new_secondary = conflict_score + edge_conflicts
                old_cost = best.get(next_state)
                old_secondary = secondary.get(next_state, 2**63 - 1)
                if old_cost is not None and (
                    new_cost > old_cost
                    or (new_cost == old_cost and new_secondary >= old_secondary)
                ):
                    continue
                best[next_state] = new_cost
                secondary[next_state] = new_secondary
                parent[next_state] = state
                next_id = next(stable_id)
                heuristic = self._heuristic(next_voxel, request.goal, deadline)
                open_states[next_state] = (new_cost, heuristic, new_secondary, next_id)
                next_f = new_cost + heuristic
                heapq.heappush(open_heap, (next_f, next_id, next_state))
                if next_f <= focal_limit:
                    heapq.heappush(
                        focal_heap,
                        (new_secondary, next_f, new_cost, next_id, next_state),
                    )
                else:
                    heapq.heappush(pending_focal, (next_f, next_id, next_state))
                generated += 1
            peak_open = max(peak_open, len(open_states))

        return self._failure(
            MAPFStatus.INFEASIBLE,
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
        return self._static_heuristic.distance(current, goal, deadline)

    def _edge_conflict_count(
        self,
        start: VoxelIndex,
        end: VoxelIndex,
        main_step: int,
        other_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> int:
        lattice = self._config.navigation_grid.lattice
        conflicts = 0
        for path in other_paths.values():
            deadline.check()
            separation = closest_approach(
                lattice.voxel_center(start),
                lattice.voxel_center(end),
                lattice.voxel_center(path.voxel_at(main_step)),
                lattice.voxel_center(path.voxel_at(main_step + 1)),
            )
            if not self._config.separation_constraint.is_satisfied_by(separation):
                conflicts += 1
        return conflicts

    def _goal_hold_allowed(
        self,
        request: MAPFRequest,
        state: KinematicState,
        constraints: frozenset[EdgeConstraint],
        deadline: Deadline,
    ) -> bool:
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
            ) in constraints:
                return False
        return True

    @staticmethod
    def _failure(
        status: MAPFStatus,
        generated: int,
        expanded: int,
        peak_open: int,
        reason: str,
    ) -> LowLevelResult:
        return LowLevelResult(
            path=None,
            status=status,
            path_cost=None,
            lower_bound=None,
            generated=generated,
            expanded=expanded,
            peak_open_size=peak_open,
            failure_reason=reason,
        )


FocalContinuousAStar = FocalSpaceTimeAStar
