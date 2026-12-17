from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

from p3da.core.lattice import VoxelBounds, VoxelLattice
from p3da.core.types import Vector3, VoxelIndex


def _segment_intersects_closed_box(
    start_m: Vector3,
    end_m: Vector3,
    bounds: VoxelBounds,
) -> bool:
    """Test intersection between a closed line segment and a closed AABB using slab clipping."""

    lower_fraction = 0.0
    upper_fraction = 1.0
    for start, end, lower, upper in zip(
        start_m,
        end_m,
        bounds.lower_m,
        bounds.upper_m,
    ):
        change = end - start
        if change == 0.0:
            if start < lower or start > upper:
                return False
            continue
        first = (lower - start) / change
        second = (upper - start) / change
        entry = min(first, second)
        exit_ = max(first, second)
        lower_fraction = max(lower_fraction, entry)
        upper_fraction = min(upper_fraction, exit_)
        if lower_fraction > upper_fraction:
            return False
    return True


class _SegmentCache:
    __slots__ = ("_cached_segment",)
    _cached_segment: Callable[[Vector3, Vector3], bool]


@dataclass(frozen=True, slots=True)
class NavigationGrid(_SegmentCache):
    """Bounded 3D voxel space with static obstacle voxels."""

    shape: tuple[int, int, int]
    lattice: VoxelLattice
    obstacles: frozenset[VoxelIndex] = frozenset()

    def __post_init__(self) -> None:
        if len(self.shape) != 3 or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in self.shape
        ):
            raise ValueError("shape must contain three positive integers.")
        object.__setattr__(self, "_cached_segment", lru_cache(maxsize=262_144)(self._segment_free))
        copied = frozenset(self.obstacles)
        if any(not self.contains(index) for index in copied):
            raise ValueError("All obstacle indices must lie inside grid bounds.")
        object.__setattr__(self, "obstacles", copied)

    def contains(self, index: VoxelIndex) -> bool:
        """Return True if index falls within the grid dimensions."""

        return all(0 <= value < bound for value, bound in zip(index, self.shape))

    def is_free(self, index: VoxelIndex) -> bool:
        """Return True if index is inside the grid and not occupied by an obstacle."""

        return self.contains(index) and index not in self.obstacles

    def is_segment_free(self, start_m: Vector3, end_m: Vector3) -> bool:
        """Return False if the closed segment [start_m, end_m] touches any obstacle voxel box."""

        return self._cached_segment(start_m, end_m)

    def _segment_free(self, start_m: Vector3, end_m: Vector3) -> bool:
        if not all(math.isfinite(value) for value in (*start_m, *end_m)):
            raise ValueError("Segment endpoints must be finite.")
        start_index = self.lattice.voxel_index_at(start_m)
        end_index = self.lattice.voxel_index_at(end_m)
        lower = tuple(min(start, end) - 1 for start, end in zip(start_index, end_index))
        upper = tuple(max(start, end) + 1 for start, end in zip(start_index, end_index))
        for x in range(max(0, lower[0]), min(self.shape[0] - 1, upper[0]) + 1):
            for y in range(max(0, lower[1]), min(self.shape[1] - 1, upper[1]) + 1):
                for z in range(max(0, lower[2]), min(self.shape[2] - 1, upper[2]) + 1):
                    index = (x, y, z)
                    if index in self.obstacles and _segment_intersects_closed_box(
                        start_m,
                        end_m,
                        self.lattice.voxel_bounds(index),
                    ):
                        return False
        return True

    is_inside = contains
    is_navigable = is_free

    segment_is_obstacle_free = is_segment_free

    def __reduce__(self) -> tuple[type[NavigationGrid], tuple[object, ...]]:
        return type(self), (self.shape, self.lattice, self.obstacles)
