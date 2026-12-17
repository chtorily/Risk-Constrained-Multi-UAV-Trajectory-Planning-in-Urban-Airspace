from __future__ import annotations

import heapq
import math
from types import MappingProxyType
from typing import Callable, Mapping, Sequence

from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import MotionPrimitive, enumerate_motion_primitives
from p3da.core.types import VoxelIndex
from p3da.mapf.deadline import Deadline
from p3da.mapf.types import MAPFConfig


class StaticDistanceHeuristic:
    """Reverse unit-step Dijkstra lower bound ignoring time and other agents."""

    def __init__(self, config: MAPFConfig) -> None:
        self._config = config
        self._actions = enumerate_motion_primitives(
            config.navigation_grid.lattice,
            config.step_duration_s,
            config.kinematic_limits,
        )
        self._cache: dict[VoxelIndex, Mapping[VoxelIndex, int]] = {}

    def distance(self, current: VoxelIndex, goal: VoxelIndex, deadline: Deadline) -> float:
        if goal not in self._cache:
            self._cache[goal] = MappingProxyType(self._build(goal, deadline))
        value = self._cache[goal].get(current)
        return math.inf if value is None else float(value)

    def _build(self, goal: VoxelIndex, deadline: Deadline) -> dict[VoxelIndex, int]:
        grid = self._config.navigation_grid
        if not grid.is_free(goal):
            return {}
        queue: list[tuple[int, VoxelIndex]] = [(0, goal)]
        distance = {goal: 0}
        while queue:
            deadline.check()
            cost, current = heapq.heappop(queue)
            if cost != distance.get(current):
                continue
            current_position = grid.lattice.voxel_center(current)
            for action in self._actions:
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
                new_cost = cost + 1
                if new_cost >= distance.get(predecessor, 2**63 - 1):
                    continue
                distance[predecessor] = new_cost
                heapq.heappush(queue, (new_cost, predecessor))
        return distance


StaticAbstractHeuristicCache = StaticDistanceHeuristic


def reverse_distances(
    grid: NavigationGrid,
    actions: Sequence[MotionPrimitive],
    goal: VoxelIndex,
    check: Callable[[], None],
) -> dict[VoxelIndex, int]:
    """Traverse the reverse graph in motion primitive order."""
    if not grid.is_free(goal):
        return {}
    queue: list[VoxelIndex] = [goal]

    head = 0
    distance = {goal: 0}
    while head < len(queue):
        check()
        current = queue[head]
        head += 1
        current_position = grid.lattice.voxel_center(current)
        for action in actions:
            if action.is_wait:
                continue
            predecessor = (
                current[0] - action.offset[0],
                current[1] - action.offset[1],
                current[2] - action.offset[2],
            )
            if predecessor in distance or not grid.is_free(predecessor):
                continue
            predecessor_position = grid.lattice.voxel_center(predecessor)
            if not grid.is_segment_free(predecessor_position, current_position):
                continue
            distance[predecessor] = distance[current] + 1
            queue.append(predecessor)
    return distance
