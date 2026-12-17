from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from typing import Mapping

from p3da.core.kinematics import (
    enumerate_motion_primitives,
    evaluate_transition,
    transition_velocity,
)
from p3da.core.types import Vector3, VoxelIndex
from p3da.io import wire
from p3da.mapf.deadline import Deadline
from p3da.mapf.heuristics import StaticDistanceHeuristic
from p3da.mapf.low_level.safe_intervals import SafeInterval, SafeIntervalTable
from p3da.mapf.types import MAPFConfig, MAPFPath, MAPFRequest, MAPFStatus


@dataclass(frozen=True, slots=True)
class _SIPPState:
    voxel: VoxelIndex
    interval_id: int
    previous_velocity_mps: Vector3
    arrival_step: int


@dataclass(frozen=True, slots=True)
class _SIPPParent:
    state: _SIPPState
    departure_step: int


@dataclass(frozen=True, slots=True)
class SIPPResult:
    path: MAPFPath | None
    status: MAPFStatus
    generated: int
    expanded: int
    peak_open_size: int
    safe_interval_states: int
    failure_reason: str | None


class KinodynamicSIPP:
    """Single-agent kinodynamic Safe Interval Path Planning with continuous separation."""

    def __init__(self, config: MAPFConfig) -> None:
        self._config = config
        self._actions = enumerate_motion_primitives(
            config.navigation_grid.lattice,
            config.step_duration_s,
            config.kinematic_limits,
        )
        self._static_heuristic = StaticDistanceHeuristic(config)

    def plan(
        self,
        request: MAPFRequest,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> SIPPResult:
        """Find earliest collision-free path arriving at goal inside safe hold interval."""

        grid = self._config.navigation_grid
        table = SafeIntervalTable(self._config, reserved_paths, deadline)
        if not grid.is_free(request.start) or not grid.is_free(request.goal):
            return SIPPResult(None, MAPFStatus.INFEASIBLE, 0, 0, 0, 0, wire.INVALID_TERMINAL)
        start_interval = table.interval_at(request.start, 0)
        if start_interval is None:
            return SIPPResult(
                None,
                MAPFStatus.INFEASIBLE,
                0,
                0,
                0,
                table.generated_interval_count,
                wire.START_HAS_NO_SAFE_INTERVAL,
            )
        start = _SIPPState(
            request.start,
            start_interval.interval_id,
            request.initial_velocity_mps,
            0,
        )
        tie_breaker = itertools.count()
        queue: list[tuple[float, int, int, _SIPPState]] = [
            (
                self._heuristic(request.start, request.goal, deadline),
                0,
                next(tie_breaker),
                start,
            )
        ]
        best: dict[tuple[VoxelIndex, int, Vector3, int], int] = {
            self._dominance_key(start): 0
        }
        parent: dict[_SIPPState, _SIPPParent] = {}
        generated = 1
        expanded = 0
        peak_open = 1

        while queue:
            deadline.check()
            _, arrival, _, state = heapq.heappop(queue)
            key = self._dominance_key(state)
            if arrival != best.get(key):
                continue
            if expanded >= self._config.maximum_low_level_expansions:
                return SIPPResult(
                    None,
                    MAPFStatus.EXPANSION_LIMIT,
                    generated,
                    expanded,
                    peak_open,
                    table.generated_interval_count,
                    wire.LOW_LEVEL_EXPANSION_LIMIT,
                )
            expanded += 1
            interval = table.intervals(state.voxel)[state.interval_id]
            if state.voxel == request.goal and self._goal_hold_allowed(state, interval):
                return SIPPResult(
                    self._reconstruct(state, parent),
                    MAPFStatus.SOLVED,
                    generated,
                    expanded,
                    peak_open,
                    table.generated_interval_count,
                    None,
                )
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
                departure_steps = self._departure_steps(state, interval, action.is_wait)
                seen_destination_intervals: set[int] = set()
                for departure in departure_steps:
                    deadline.check()
                    arrival_step = departure + 1
                    destination_interval = table.interval_at(next_voxel, arrival_step)
                    if destination_interval is None:
                        continue
                    if (
                        not action.is_wait
                        and destination_interval.interval_id in seen_destination_intervals
                    ):
                        continue
                    previous_velocity = (
                        state.previous_velocity_mps
                        if departure == state.arrival_step
                        else (0.0, 0.0, 0.0)
                    )
                    kinematics = evaluate_transition(
                        current_position,
                        next_position,
                        self._config.step_duration_s,
                        self._config.kinematic_limits,
                        previous_velocity_mps=previous_velocity,
                    )
                    if not kinematics.accepted:
                        continue
                    if not table.is_segment_safe(state.voxel, next_voxel, departure):
                        continue
                    next_state = _SIPPState(
                        next_voxel,
                        destination_interval.interval_id,
                        transition_velocity(
                            current_position,
                            next_position,
                            self._config.step_duration_s,
                        ),
                        arrival_step,
                    )
                    next_key = self._dominance_key(next_state)
                    if arrival_step >= best.get(next_key, 2**63 - 1):
                        continue
                    best[next_key] = arrival_step
                    parent[next_state] = _SIPPParent(state, departure)
                    heapq.heappush(
                        queue,
                        (
                            arrival_step + self._heuristic(next_voxel, request.goal, deadline),
                            arrival_step,
                            next(tie_breaker),
                            next_state,
                        ),
                    )
                    generated += 1
                    if not action.is_wait:
                        seen_destination_intervals.add(destination_interval.interval_id)
                peak_open = max(peak_open, len(queue))

        return SIPPResult(
            None,
            MAPFStatus.INFEASIBLE,
            generated,
            expanded,
            peak_open,
            table.generated_interval_count,
            wire.OPEN_EXHAUSTED,
        )

    def _departure_steps(
        self,
        state: _SIPPState,
        interval: SafeInterval,
        is_wait: bool,
    ) -> range:
        if is_wait:
            end = min(interval.end_step, state.arrival_step + 1)
            return range(state.arrival_step, end)
        speed = math.sqrt(math.fsum(value * value for value in state.previous_velocity_mps))
        if speed > self._config.kinematic_limits.tolerance:
            return range(state.arrival_step, min(interval.end_step, state.arrival_step + 1))
        return range(state.arrival_step, interval.end_step)

    def _goal_hold_allowed(self, state: _SIPPState, interval: SafeInterval) -> bool:
        if interval.end_step < self._config.horizon_step:
            return False
        goal_position = self._config.navigation_grid.lattice.voxel_center(state.voxel)
        braking = evaluate_transition(
            goal_position,
            goal_position,
            self._config.step_duration_s,
            self._config.kinematic_limits,
            previous_velocity_mps=state.previous_velocity_mps,
        )
        return braking.accepted

    def _heuristic(self, current: VoxelIndex, goal: VoxelIndex, deadline: Deadline) -> float:
        return self._static_heuristic.distance(current, goal, deadline)

    def _dominance_key(
        self,
        state: _SIPPState,
    ) -> tuple[VoxelIndex, int, Vector3, int]:
        speed = math.sqrt(math.fsum(value * value for value in state.previous_velocity_mps))
        time_label = (
            -1
            if speed <= self._config.kinematic_limits.tolerance
            else state.arrival_step
        )
        return (state.voxel, state.interval_id, state.previous_velocity_mps, time_label)

    @staticmethod
    def _reconstruct(
        goal: _SIPPState,
        parent: Mapping[_SIPPState, _SIPPParent],
    ) -> MAPFPath:
        chain = [goal]
        while chain[-1] in parent:
            chain.append(parent[chain[-1]].state)
        chain.reverse()
        voxels = [chain[0].voxel]
        for state in chain[1:]:
            relation = parent[state]
            previous = relation.state
            for _ in range(previous.arrival_step + 1, relation.departure_step + 1):
                voxels.append(previous.voxel)
            voxels.append(state.voxel)
        if len(voxels) - 1 != goal.arrival_step:
            raise RuntimeError("SIPP implicit wait reconstruction length mismatch.")
        return MAPFPath(tuple(voxels))


_SIPPResult = SIPPResult
