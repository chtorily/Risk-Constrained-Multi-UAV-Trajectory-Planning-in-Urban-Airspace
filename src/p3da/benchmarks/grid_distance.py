"""Compute exact unit-cost distances on six-connected voxel grids."""

from __future__ import annotations
import heapq
import sys
from p3da.grid import NavigationGrid
from p3da.models import VoxelIndex

NEIGHBOR_OFFSETS: tuple[VoxelIndex, ...] = (
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
)


def manhattan_distance(first: VoxelIndex, second: VoxelIndex) -> int:
    """Return the unobstructed six-neighbor distance between voxels."""
    return sum(abs(a - b) for a, b in zip(first, second))


def shortest_6n_steps(
    grid: NavigationGrid,
    start: VoxelIndex,
    goal: VoxelIndex,
    maximum_steps: int | None = None,
) -> int | None:
    """Compute exact 6-neighbor shortest path length, returning None if it exceeds maximum_steps."""
    if not grid.is_navigable(start) or not grid.is_navigable(goal):
        raise ValueError(f"Non-navigable static 3D distance endpoint: {start} -> {goal}")
    if maximum_steps is not None and maximum_steps < 0:
        raise ValueError("maximum_steps must be non-negative")
    lower = manhattan_distance(start, goal)
    if maximum_steps is not None and lower > maximum_steps:
        return None
    queue: list[tuple[int, int, VoxelIndex]] = [(lower, 0, start)]
    best: dict[VoxelIndex, int] = {start: 0}
    while queue:
        _, negative_distance, current = heapq.heappop(queue)
        distance = -negative_distance
        if best.get(current) != distance:
            continue
        if current == goal:
            return distance
        for dx, dy, dz in NEIGHBOR_OFFSETS:
            neighbor = current[0] + dx, current[1] + dy, current[2] + dz
            if not grid.is_navigable(neighbor):
                continue
            candidate = distance + 1
            estimate = candidate + manhattan_distance(neighbor, goal)
            if maximum_steps is not None and estimate > maximum_steps:
                continue
            if candidate >= best.get(neighbor, sys.maxsize):
                continue
            best[neighbor] = candidate
            heapq.heappush(queue, (estimate, -candidate, neighbor))
    return None
