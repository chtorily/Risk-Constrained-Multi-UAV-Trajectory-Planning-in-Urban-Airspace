from __future__ import annotations

import heapq
import itertools
from dataclasses import dataclass
from typing import Mapping, Sequence

from p3da.core.geometry import closest_approach
from p3da.core.kinematics import (
    enumerate_motion_primitives,
    evaluate_transition,
    transition_velocity,
)
from p3da.core.types import Vector3, VoxelIndex
from p3da.io import wire
from p3da.mapf.deadline import Deadline, DeadlineExceeded
from p3da.mapf.heuristics import StaticDistanceHeuristic
from p3da.mapf.solvers._base import _MutableSolverMetrics
from p3da.mapf.types import (
    KinematicState,
    LowLevelResult,
    MAPFConfig,
    MAPFMetrics,
    MAPFPath,
    MAPFRequest,
    MAPFResult,
    MAPFStatus,
)
from p3da.mapf.validation import summarize_paths, verify_joint_solution


@dataclass(frozen=True, slots=True)
class WHCAStarConfig:
    """Horizon window width, commit stride, and priority rotation policy for WHCA*."""

    window_steps: int = 8
    commit_steps: int = 1
    rotate_priorities: bool = False

    def __post_init__(self) -> None:
        if self.window_steps <= 0 or self.commit_steps <= 0:
            raise ValueError("window_steps and commit_steps must be positive integers.")
        if self.commit_steps > self.window_steps:
            raise ValueError("commit_steps cannot exceed window_steps.")


@dataclass(frozen=True, slots=True)
class _WindowAgentState:
    voxel: VoxelIndex
    previous_velocity_mps: Vector3
    executed_voxels: tuple[VoxelIndex, ...]
    locked_at_goal: bool


class WHCAStar:
    """Receding-horizon Windowed Hierarchical Cooperative A* under continuous separation."""

    ALGORITHM_ID = "continuous_whca_star"
    algorithm_name = ALGORITHM_ID

    def __init__(
        self,
        config: MAPFConfig,
        whca_config: WHCAStarConfig | None = None,
    ) -> None:
        self._config = config
        self._whca = whca_config or WHCAStarConfig()
        self._actions = enumerate_motion_primitives(
            config.navigation_grid.lattice,
            config.step_duration_s,
            config.kinematic_limits,
        )
        self._heuristic = StaticDistanceHeuristic(config)

    def _finalize_solved(
        self,
        requests: Sequence[MAPFRequest],
        request_by_id: Mapping[str, MAPFRequest],
        states: Mapping[str, _WindowAgentState],
        metrics: _MutableSolverMetrics,
        deadline: Deadline,
    ) -> MAPFResult:
        paths = {
            agent_id: self._trim_goal_hold(
                state.executed_voxels,
                request_by_id[agent_id].goal,
            )
            for agent_id, state in states.items()
        }
        verify_joint_solution(requests, paths, self._config, deadline)
        return self._result(MAPFStatus.SOLVED, requests, paths, metrics, deadline, None)

    def solve(self, requests: Sequence[MAPFRequest]) -> MAPFResult:
        """Plan rolling lookahead windows and commit actions up to horizon_step."""

        if not requests:
            raise ValueError("requests must be non-empty.")
        identifiers = [request.agent_id for request in requests]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Agent IDs in requests must be unique.")
        deadline = Deadline(self._config.maximum_wall_time_s)
        metrics = _MutableSolverMetrics()
        request_by_id = {request.agent_id: request for request in requests}
        states = {
            request.agent_id: _WindowAgentState(
                voxel=request.start,
                previous_velocity_mps=request.initial_velocity_mps,
                executed_voxels=(request.start,),
                locked_at_goal=False,
            )
            for request in requests
        }
        current_step = 0
        try:
            while current_step < self._config.horizon_step:
                deadline.check()
                if all(state.locked_at_goal for state in states.values()):
                    return self._finalize_solved(
                        requests,
                        request_by_id,
                        states,
                        metrics,
                        deadline,
                    )
                window_length = min(
                    self._whca.window_steps,
                    self._config.horizon_step - current_step,
                )
                locked = sorted(
                    agent_id
                    for agent_id, state in states.items()
                    if state.locked_at_goal
                )
                active = sorted(
                    agent_id
                    for agent_id, state in states.items()
                    if not state.locked_at_goal
                )
                if self._whca.rotate_priorities and active:
                    offset = metrics.window_iterations % len(active)
                    active = active[offset:] + active[:offset]
                order = (*locked, *active)
                reservations: dict[str, tuple[VoxelIndex, ...]] = {}
                window_paths: dict[str, tuple[VoxelIndex, ...]] = {}
                for agent_id in order:
                    deadline.check()
                    state = states[agent_id]
                    if state.locked_at_goal:
                        local = (state.voxel,) * (window_length + 1)
                        if self._window_path_conflicts(local, reservations, deadline):
                            return self._result(
                                MAPFStatus.DEADLOCK,
                                requests,
                                self._locked_paths(states, request_by_id),
                                metrics,
                                deadline,
                                wire.LOCKED_GOAL_CONFLICT,
                            )
                        window_paths[agent_id] = local
                        reservations[agent_id] = local
                        continue
                    local_result = self._plan_window(
                        request_by_id[agent_id],
                        state,
                        window_length,
                        reservations,
                        deadline,
                    )
                    metrics.add_low_level(
                        local_result.generated,
                        local_result.expanded,
                        local_result.peak_open_size,
                    )
                    metrics.replans += 1
                    if local_result.voxels is None:
                        return self._result(
                            MAPFStatus.DEADLOCK,
                            requests,
                            self._locked_paths(states, request_by_id),
                            metrics,
                            deadline,
                            wire.WINDOW_LOW_LEVEL_FAILED,
                        )
                    window_paths[agent_id] = local_result.voxels
                    reservations[agent_id] = local_result.voxels
                commit_steps = min(self._whca.commit_steps, window_length)
                next_states: dict[str, _WindowAgentState] = {}
                for agent_id, state in states.items():
                    local = window_paths[agent_id]
                    committed = local[1 : commit_steps + 1]
                    executed = (*state.executed_voxels, *committed)
                    previous = state.previous_velocity_mps
                    current = state.voxel
                    for next_voxel in committed:
                        previous = transition_velocity(
                            self._config.navigation_grid.lattice.voxel_center(current),
                            self._config.navigation_grid.lattice.voxel_center(next_voxel),
                            self._config.step_duration_s,
                        )
                        current = next_voxel
                    goal = request_by_id[agent_id].goal
                    locked_at_goal = current == goal and self._can_brake(current, previous)
                    next_states[agent_id] = _WindowAgentState(
                        current,
                        previous,
                        tuple(executed),
                        locked_at_goal,
                    )
                states = next_states
                current_step += commit_steps
                metrics.window_iterations += 1

            # Check goal-locked state once more if the final commit reached horizon_step.
            if all(state.locked_at_goal for state in states.values()):
                return self._finalize_solved(
                    requests,
                    request_by_id,
                    states,
                    metrics,
                    deadline,
                )
            return self._result(
                MAPFStatus.INFEASIBLE,
                requests,
                self._locked_paths(states, request_by_id),
                metrics,
                deadline,
                wire.HORIZON_EXHAUSTED,
            )
        except DeadlineExceeded:
            return self._result(
                MAPFStatus.TIMEOUT,
                requests,
                self._locked_paths(states, request_by_id),
                metrics,
                deadline,
                wire.WALL_TIME_LIMIT,
            )

    def _plan_window(
        self,
        request: MAPFRequest,
        state: _WindowAgentState,
        window_length: int,
        reservations: Mapping[str, tuple[VoxelIndex, ...]],
        deadline: Deadline,
    ) -> LowLevelResult:
        start = KinematicState(state.voxel, 0, state.previous_velocity_mps)
        tie_breaker = itertools.count()
        start_h = self._heuristic.distance(state.voxel, request.goal, deadline)
        queue: list[tuple[float, int, int, KinematicState]] = [
            (start_h, 0, next(tie_breaker), start)
        ]
        best: dict[KinematicState, int] = {start: 0}
        parent: dict[KinematicState, KinematicState] = {}
        generated = 1
        expanded = 0
        peak_open = 1
        grid = self._config.navigation_grid

        while queue:
            deadline.check()
            _, cost, _, current_state = heapq.heappop(queue)
            if cost != best.get(current_state):
                continue
            if expanded >= self._config.maximum_low_level_expansions:
                break
            expanded += 1
            if current_state.voxel == request.goal:
                held = self._goal_hold_window(
                    current_state,
                    window_length,
                    reservations,
                    deadline,
                )
                if held is not None:
                    prefix = self._reconstruct_window(current_state, parent)
                    return LowLevelResult.window((*prefix, *held[1:]), generated, expanded, peak_open)
            if current_state.main_step == window_length:
                return LowLevelResult.window(
                    self._reconstruct_window(current_state, parent),
                    generated,
                    expanded,
                    peak_open,
                )
            current_position = grid.lattice.voxel_center(current_state.voxel)
            for action in self._actions:
                next_voxel = (
                    current_state.voxel[0] + action.offset[0],
                    current_state.voxel[1] + action.offset[1],
                    current_state.voxel[2] + action.offset[2],
                )
                if not grid.is_free(next_voxel):
                    continue
                next_position = grid.lattice.voxel_center(next_voxel)
                if not grid.is_segment_free(current_position, next_position):
                    continue
                kinematics = evaluate_transition(
                    current_position,
                    next_position,
                    self._config.step_duration_s,
                    self._config.kinematic_limits,
                    previous_velocity_mps=current_state.previous_velocity_mps,
                )
                if not kinematics.accepted:
                    continue
                if self._window_segment_conflicts(
                    current_state.voxel,
                    next_voxel,
                    current_state.main_step,
                    reservations,
                    deadline,
                ):
                    continue
                next_state = KinematicState(
                    next_voxel,
                    current_state.main_step + 1,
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
                parent[next_state] = current_state
                heuristic = self._heuristic.distance(next_voxel, request.goal, deadline)
                heapq.heappush(
                    queue,
                    (new_cost + heuristic, new_cost, next(tie_breaker), next_state),
                )
                generated += 1
            peak_open = max(peak_open, len(queue))
        return LowLevelResult.window(None, generated, expanded, peak_open)

    def _goal_hold_window(
        self,
        goal_state: KinematicState,
        window_length: int,
        reservations: Mapping[str, tuple[VoxelIndex, ...]],
        deadline: Deadline,
    ) -> tuple[VoxelIndex, ...] | None:
        if not self._can_brake(goal_state.voxel, goal_state.previous_velocity_mps):
            return None
        for relative_step in range(goal_state.main_step, window_length):
            if self._window_segment_conflicts(
                goal_state.voxel,
                goal_state.voxel,
                relative_step,
                reservations,
                deadline,
            ):
                return None
        return (goal_state.voxel,) * (window_length - goal_state.main_step + 1)

    def _window_segment_conflicts(
        self,
        start: VoxelIndex,
        end: VoxelIndex,
        relative_step: int,
        reservations: Mapping[str, tuple[VoxelIndex, ...]],
        deadline: Deadline,
    ) -> bool:
        lattice = self._config.navigation_grid.lattice
        candidate_start = lattice.voxel_center(start)
        candidate_end = lattice.voxel_center(end)
        for path in reservations.values():
            deadline.check()
            separation = closest_approach(
                candidate_start,
                candidate_end,
                lattice.voxel_center(path[relative_step]),
                lattice.voxel_center(path[relative_step + 1]),
            )
            if not self._config.separation_constraint.is_satisfied_by(separation):
                return True
        return False

    def _window_path_conflicts(
        self,
        path: tuple[VoxelIndex, ...],
        reservations: Mapping[str, tuple[VoxelIndex, ...]],
        deadline: Deadline,
    ) -> bool:
        return any(
            self._window_segment_conflicts(
                path[step],
                path[step + 1],
                step,
                reservations,
                deadline,
            )
            for step in range(len(path) - 1)
        )

    def _can_brake(self, voxel: VoxelIndex, previous_velocity_mps: Vector3) -> bool:
        position = self._config.navigation_grid.lattice.voxel_center(voxel)
        return evaluate_transition(
            position,
            position,
            self._config.step_duration_s,
            self._config.kinematic_limits,
            previous_velocity_mps=previous_velocity_mps,
        ).accepted

    @staticmethod
    def _reconstruct_window(
        goal: KinematicState,
        parent: Mapping[KinematicState, KinematicState],
    ) -> tuple[VoxelIndex, ...]:
        states = [goal]
        while states[-1] in parent:
            states.append(parent[states[-1]])
        states.reverse()
        return tuple(state.voxel for state in states)

    @staticmethod
    def _trim_goal_hold(
        executed_voxels: tuple[VoxelIndex, ...],
        goal: VoxelIndex,
    ) -> MAPFPath:
        trimmed = list(executed_voxels)
        while len(trimmed) > 1 and trimmed[-1] == goal and trimmed[-2] == goal:
            trimmed.pop()
        return MAPFPath(tuple(trimmed))

    def _locked_paths(
        self,
        states: Mapping[str, _WindowAgentState],
        request_by_id: Mapping[str, MAPFRequest],
    ) -> dict[str, MAPFPath]:
        return {
            agent_id: self._trim_goal_hold(
                state.executed_voxels,
                request_by_id[agent_id].goal,
            )
            for agent_id, state in states.items()
            if state.locked_at_goal
        }

    def _result(
        self,
        status: MAPFStatus,
        requests: Sequence[MAPFRequest],
        paths: Mapping[str, MAPFPath],
        metrics: _MutableSolverMetrics,
        deadline: Deadline,
        failure_reason: str | None,
    ) -> MAPFResult:
        if status is MAPFStatus.SOLVED:
            arrival_sum, makespan, distance, waits = summarize_paths(paths, self._config)
            remaining_conflicts: int | None = 0
        else:
            arrival_sum = None
            makespan = None
            distance = None
            waits = None
            remaining_conflicts = None
        return MAPFResult(
            algorithm=self.algorithm_name,
            status=status,
            paths=paths,
            requested_agents=len(requests),
            planned_agents=len(paths),
            sum_of_arrival_steps=arrival_sum,
            makespan_steps=makespan,
            total_distance_m=distance,
            total_wait_steps=waits,
            remaining_conflicts=remaining_conflicts,
            suboptimality_bound=None,
            metrics=MAPFMetrics(
                wall_time_s=deadline.elapsed_s,
                low_level_generated=metrics.low_generated,
                low_level_expanded=metrics.low_expanded,
                high_level_generated=None,
                high_level_expanded=None,
                conflict_checks=metrics.conflict_checks,
                replans=metrics.replans,
                window_iterations=metrics.window_iterations,
                peak_open_size=metrics.peak_open_size,
            ),
            failure_reason=failure_reason,
        )


ContinuousWHCAStar = WHCAStar
WHCAConfig = WHCAStarConfig

_WindowSearchResult = LowLevelResult.window
