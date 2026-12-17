"""Sample terminal pairs and measure geometric route interactions."""

from __future__ import annotations
from collections import deque
from dataclasses import dataclass
import hashlib
import random
from typing import Mapping
from p3da.grid import NavigationGrid
from p3da.mapf import MAPFRequest
from p3da.models import VoxelIndex
from p3da.benchmarks.scenarios import BoundarySide
from p3da.benchmarks.scenarios import FleetScenario
from p3da.benchmarks.scenarios import ScenarioCapacityError
from p3da.benchmarks.scenarios import DistributedConfig
from p3da.benchmarks.scenarios import RandomODConfig

@dataclass(frozen=True, slots=True)
class _MatchedRoute:
    start: VoxelIndex
    goal: VoxelIndex
    distance: int
    flow: str
    stratum: int


def _neighbors(grid: NavigationGrid, index: VoxelIndex) -> tuple[VoxelIndex, ...]:
    """Return 4-connected navigable horizontal neighbors on layer z=0."""
    x, y, _ = index
    candidates = ((x - 1, y, 0), (x + 1, y, 0), (x, y - 1, 0), (x, y + 1, 0))
    return tuple(candidate for candidate in candidates if grid.is_navigable(candidate))


def derive_seed(*parts: object) -> int:
    """Derive a deterministic 64-bit integer seed via SHA-256."""
    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def largest_free_component(grid: NavigationGrid) -> frozenset[VoxelIndex]:
    """Return the largest 4-connected navigable component on layer z=0."""
    remaining = {
        (x, y, 0)
        for x in range(grid.shape[0])
        for y in range(grid.shape[1])
        if grid.is_navigable((x, y, 0))
    }
    largest: set[VoxelIndex] = set()
    while remaining:
        start = min(remaining)
        component = {start}
        queue = deque([start])
        remaining.remove(start)
        while queue:
            current = queue.popleft()
            for neighbor in _neighbors(grid, current):
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    component.add(neighbor)
                    queue.append(neighbor)
        if len(component) > len(largest):
            largest = component
    return frozenset(largest)


def distributed_candidate_bins(
    grid: NavigationGrid,
    component: frozenset[VoxelIndex],
    config: DistributedConfig,
    parity: int,
) -> tuple[tuple[VoxelIndex, ...], ...]:
    width, height, _ = grid.shape
    bins: list[tuple[VoxelIndex, ...]] = []
    for bin_y in range(config.spatial_bins_per_axis):
        lower_y = bin_y * height // config.spatial_bins_per_axis
        upper_y = (bin_y + 1) * height // config.spatial_bins_per_axis
        for bin_x in range(config.spatial_bins_per_axis):
            lower_x = bin_x * width // config.spatial_bins_per_axis
            upper_x = (bin_x + 1) * width // config.spatial_bins_per_axis
            candidates = tuple(
                sorted(
                    voxel
                    for voxel in component
                    if lower_x <= voxel[0] < upper_x
                    and lower_y <= voxel[1] < upper_y
                    and (voxel[0] + voxel[1] + voxel[2]) % 2 == parity
                    and sum(1 for _ in _neighbors(grid, voxel)) >= config.minimum_terminal_degree
                )
            )
            bins.append(candidates)
    return tuple(bins)


def sample_distributed_terminals(
    candidate_bins: tuple[tuple[VoxelIndex, ...], ...],
    config: DistributedConfig,
    generator: random.Random,
) -> tuple[tuple[VoxelIndex, ...], tuple[VoxelIndex, ...]] | None:
    starts: list[VoxelIndex] = []
    goals: list[VoxelIndex] = []
    required = 2 * config.terminals_per_bin_per_role
    for candidates in candidate_bins:
        if len(candidates) < required:
            return None
        shuffled = list(candidates)
        generator.shuffle(shuffled)
        selected = shuffled[:required]
        starts.extend(selected[0::2])
        goals.extend(selected[1::2])
    return tuple(starts), tuple(goals)


def _distributed_flow(start: VoxelIndex, goal: VoxelIndex) -> str:
    delta_x = goal[0] - start[0]
    delta_y = goal[1] - start[1]
    if abs(delta_x) >= abs(delta_y):
        return "eastbound" if delta_x >= 0 else "westbound"
    return "northbound" if delta_y >= 0 else "southbound"


def stratify_distributed_routes(
    pairs: tuple[tuple[VoxelIndex, VoxelIndex, int], ...],
    config: DistributedConfig,
    generator: random.Random,
) -> tuple[_MatchedRoute, ...]:
    ordered_pairs = sorted(pairs, key=lambda item: (item[2], item[0], item[1]))
    routes_per_stratum = len(ordered_pairs) // config.distance_strata
    strata: list[list[_MatchedRoute]] = []
    for stratum in range(config.distance_strata):
        lower = stratum * routes_per_stratum
        upper = lower + routes_per_stratum
        routes = [
            _MatchedRoute(
                start=start,
                goal=goal,
                distance=distance,
                flow=_distributed_flow(start, goal),
                stratum=stratum,
            )
            for start, goal, distance in ordered_pairs[lower:upper]
        ]
        generator.shuffle(routes)
        strata.append(routes)
    interleaved = tuple(
        strata[stratum][round_index]
        for round_index in range(routes_per_stratum)
        for stratum in range(config.distance_strata)
    )
    if len(interleaved) != config.master_agent_count:
        raise RuntimeError("Distributed stratification did not cover all routes")
    return interleaved


def _orientation_2d(first: VoxelIndex, second: VoxelIndex, third: VoxelIndex) -> int:
    value = (second[0] - first[0]) * (third[1] - first[1]) - (second[1] - first[1]) * (
        third[0] - first[0]
    )
    return (value > 0) - (value < 0)


def _between(value: int, endpoint_a: int, endpoint_b: int) -> bool:
    return min(endpoint_a, endpoint_b) <= value <= max(endpoint_a, endpoint_b)


def _point_on_segment_2d(point: VoxelIndex, start: VoxelIndex, end: VoxelIndex) -> bool:
    return (
        _orientation_2d(start, end, point) == 0
        and _between(point[0], start[0], end[0])
        and _between(point[1], start[1], end[1])
    )


def _segments_intersect_2d(
    first_start: VoxelIndex,
    first_goal: VoxelIndex,
    second_start: VoxelIndex,
    second_goal: VoxelIndex,
) -> bool:
    first_second_start = _orientation_2d(first_start, first_goal, second_start)
    first_second_goal = _orientation_2d(first_start, first_goal, second_goal)
    second_first_start = _orientation_2d(second_start, second_goal, first_start)
    second_first_goal = _orientation_2d(second_start, second_goal, first_goal)
    if first_second_start != first_second_goal and second_first_start != second_first_goal:
        return True
    return any(
        (
            first_second_start == 0
            and _point_on_segment_2d(second_start, first_start, first_goal),
            first_second_goal == 0
            and _point_on_segment_2d(second_goal, first_start, first_goal),
            second_first_start == 0
            and _point_on_segment_2d(first_start, second_start, second_goal),
            second_first_goal == 0
            and _point_on_segment_2d(first_goal, second_start, second_goal),
        )
    )


def geometric_od_interaction_score(requests: tuple[MAPFRequest, ...]) -> float:
    """Return the fraction of agent pairs whose 2D straight-line OD projections intersect."""
    if len(requests) < 2:
        return 0.0
    intersections = 0
    pair_count = 0
    for first_index, first in enumerate(requests):
        for second in requests[first_index + 1 :]:
            pair_count += 1
            if _segments_intersect_2d(first.start, first.goal, second.start, second.goal):
                intersections += 1
    return intersections / pair_count
