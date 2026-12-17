from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

from p3da.core._validate import require_finite_vector3
from p3da.core.types import Vector3, VoxelIndex


@dataclass(frozen=True, slots=True)
class VoxelBounds:
    """Axis-aligned physical bounding box of a voxel in meters."""

    lower_m: Vector3
    upper_m: Vector3

    def __post_init__(self) -> None:
        require_finite_vector3("lower_m", self.lower_m)
        require_finite_vector3("upper_m", self.upper_m)
        if any(lower >= upper for lower, upper in zip(self.lower_m, self.upper_m)):
            raise ValueError("Lower bounds must be strictly less than upper bounds along every axis.")


@dataclass(frozen=True, slots=True)
class VoxelLattice:
    """Infinite axis-aligned regular voxel grid supporting signed integer indices."""

    origin_m: Vector3 = (0.0, 0.0, 0.0)
    voxel_size_m: Vector3 = (1.0, 1.0, 1.0)

    def __post_init__(self) -> None:
        require_finite_vector3("origin_m", self.origin_m)
        require_finite_vector3("voxel_size_m", self.voxel_size_m)
        if any(size <= 0.0 for size in self.voxel_size_m):
            raise ValueError("voxel_size_m must be strictly positive along every axis.")

    @lru_cache(maxsize=131_072)
    def voxel_bounds(self, index: VoxelIndex) -> VoxelBounds:
        """Return physical lower and upper coordinates for a voxel index."""

        lower = tuple(
            origin + cell * size
            for origin, cell, size in zip(self.origin_m, index, self.voxel_size_m)
        )
        upper = tuple(value + size for value, size in zip(lower, self.voxel_size_m))
        return VoxelBounds(
            lower_m=(float(lower[0]), float(lower[1]), float(lower[2])),
            upper_m=(float(upper[0]), float(upper[1]), float(upper[2])),
        )

    def voxel_index_at(self, position_m: Vector3) -> VoxelIndex:
        """Return the integer voxel index containing position_m."""

        require_finite_vector3("position_m", position_m)
        values = tuple(
            math.floor((position - origin) / size)
            for position, origin, size in zip(
                position_m,
                self.origin_m,
                self.voxel_size_m,
            )
        )
        return int(values[0]), int(values[1]), int(values[2])

    @lru_cache(maxsize=131_072)
    def voxel_center(self, index: VoxelIndex) -> Vector3:
        """Return physical center point of the indexed voxel."""

        bounds = self.bounds(index)
        return (
            0.5 * (bounds.lower_m[0] + bounds.upper_m[0]),
            0.5 * (bounds.lower_m[1] + bounds.upper_m[1]),
            0.5 * (bounds.lower_m[2] + bounds.upper_m[2]),
        )

    bounds = voxel_bounds
    index_of = voxel_index_at

    center = voxel_center
