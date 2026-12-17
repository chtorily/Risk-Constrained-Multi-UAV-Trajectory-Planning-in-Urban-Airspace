from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from p3da.core._validate import require_finite_vector3
from p3da.core.lattice import VoxelLattice
from p3da.core.types import Vector3


if TYPE_CHECKING:
    from p3da.core.trajectory import MotionSegment


def lerp_position(start: Vector3, end: Vector3, fraction: float) -> Vector3:
    """Linearly interpolate along a segment for normalized time fraction in [0, 1]."""

    require_finite_vector3("start", start)
    require_finite_vector3("end", end)
    if not math.isfinite(fraction) or not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must lie in [0, 1].")
    return (
        start[0] + fraction * (end[0] - start[0]),
        start[1] + fraction * (end[1] - start[1]),
        start[2] + fraction * (end[2] - start[2]),
    )


@dataclass(frozen=True, slots=True)
class ClosestApproach:
    """Closest Euclidean approach between two synchronous constant-velocity segments."""

    minimum_distance_m: float
    time_fraction: float
    first_position_m: Vector3
    second_position_m: Vector3


def closest_approach_distance(
    first_start_m: Vector3,
    first_end_m: Vector3,
    second_start_m: Vector3,
    second_end_m: Vector3,
) -> float:
    """Compute exact minimum Euclidean distance between two synchronous linear motions."""

    relative_start_x = first_start_m[0] - second_start_m[0]
    relative_start_y = first_start_m[1] - second_start_m[1]
    relative_start_z = first_start_m[2] - second_start_m[2]
    relative_change_x = (
        first_end_m[0]
        - first_start_m[0]
        - second_end_m[0]
        + second_start_m[0]
    )
    relative_change_y = (
        first_end_m[1]
        - first_start_m[1]
        - second_end_m[1]
        + second_start_m[1]
    )
    relative_change_z = (
        first_end_m[2]
        - first_start_m[2]
        - second_end_m[2]
        + second_start_m[2]
    )
    denominator = (
        relative_change_x * relative_change_x
        + relative_change_y * relative_change_y
        + relative_change_z * relative_change_z
    )
    if denominator == 0.0:
        fraction = 0.0
    else:
        numerator = -(
            relative_start_x * relative_change_x
            + relative_start_y * relative_change_y
            + relative_start_z * relative_change_z
        )
        fraction = min(1.0, max(0.0, numerator / denominator))
    closest_x = relative_start_x + fraction * relative_change_x
    closest_y = relative_start_y + fraction * relative_change_y
    closest_z = relative_start_z + fraction * relative_change_z
    squared_distance = (
        closest_x * closest_x
        + closest_y * closest_y
        + closest_z * closest_z
    )
    return math.sqrt(max(0.0, squared_distance))


def closest_approach(
    first_start_m: Vector3,
    first_end_m: Vector3,
    second_start_m: Vector3,
    second_end_m: Vector3,
) -> ClosestApproach:
    """Compute closest approach distance, time fraction, and witness positions."""

    for name, value in (
        ("first_start_m", first_start_m),
        ("first_end_m", first_end_m),
        ("second_start_m", second_start_m),
        ("second_end_m", second_end_m),
    ):
        require_finite_vector3(name, value)

    relative_start = (
        first_start_m[0] - second_start_m[0],
        first_start_m[1] - second_start_m[1],
        first_start_m[2] - second_start_m[2],
    )
    relative_change = (
        first_end_m[0] - first_start_m[0] - second_end_m[0] + second_start_m[0],
        first_end_m[1] - first_start_m[1] - second_end_m[1] + second_start_m[1],
        first_end_m[2] - first_start_m[2] - second_end_m[2] + second_start_m[2],
    )
    denominator = (
        relative_change[0] * relative_change[0]
        + relative_change[1] * relative_change[1]
        + relative_change[2] * relative_change[2]
    )
    if denominator == 0.0:
        fraction = 0.0
    else:
        numerator = -(
            relative_start[0] * relative_change[0]
            + relative_start[1] * relative_change[1]
            + relative_start[2] * relative_change[2]
        )
        fraction = min(1.0, max(0.0, numerator / denominator))

    first_position = (
        first_start_m[0] + fraction * (first_end_m[0] - first_start_m[0]),
        first_start_m[1] + fraction * (first_end_m[1] - first_start_m[1]),
        first_start_m[2] + fraction * (first_end_m[2] - first_start_m[2]),
    )
    second_position = (
        second_start_m[0] + fraction * (second_end_m[0] - second_start_m[0]),
        second_start_m[1] + fraction * (second_end_m[1] - second_start_m[1]),
        second_start_m[2] + fraction * (second_end_m[2] - second_start_m[2]),
    )
    squared_distance = (
        (first_position[0] - second_position[0]) ** 2
        + (first_position[1] - second_position[1]) ** 2
        + (first_position[2] - second_position[2]) ** 2
    )
    return ClosestApproach(
        minimum_distance_m=math.sqrt(max(0.0, squared_distance)),
        time_fraction=fraction,
        first_position_m=first_position,
        second_position_m=second_position,
    )


@dataclass(frozen=True, slots=True)
class SeparationConstraint:
    """Minimum continuous nominal Euclidean separation constraint."""

    minimum_distance_m: float = 15.0
    safety_margin_m: float = 0.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.minimum_distance_m) or self.minimum_distance_m <= 0.0:
            raise ValueError("minimum_distance_m must be finite and positive.")
        if not math.isfinite(self.safety_margin_m) or self.safety_margin_m < 0.0:
            raise ValueError("safety_margin_m must be finite and non-negative.")

    def is_satisfied_by(self, separation: ClosestApproach) -> bool:
        """Return True if separation meets minimum_distance_m + safety_margin_m."""

        return separation.minimum_distance_m >= self.threshold_m

    accepts = is_satisfied_by

    @property
    def threshold_m(self) -> float:
        return self.minimum_distance_m + self.safety_margin_m


@dataclass(frozen=True, slots=True)
class VoxelShellConstraint:
    """Discrete Chebyshev voxel-shell exclusion across sub-step checkpoints."""

    lattice: VoxelLattice
    radius_voxels: int = 1
    checks_per_step: int = 2

    def __post_init__(self) -> None:
        if (
            not isinstance(self.radius_voxels, int)
            or isinstance(self.radius_voxels, bool)
            or self.radius_voxels < 0
        ):
            raise ValueError("radius_voxels must be a non-negative non-boolean integer.")
        if (
            not isinstance(self.checks_per_step, int)
            or isinstance(self.checks_per_step, bool)
            or self.checks_per_step <= 0
        ):
            raise ValueError("checks_per_step must be a positive non-boolean integer.")

    def is_violated_by_positions(self, first: Vector3, second: Vector3) -> bool:
        """Return True if two positions occupy Chebyshev neighbor voxels within radius_voxels."""

        first_index = self.lattice.voxel_index_at(first)
        second_index = self.lattice.voxel_index_at(second)
        return max(
            abs(first_axis - second_axis)
            for first_axis, second_axis in zip(first_index, second_index)
        ) <= self.radius_voxels

    def is_violated_by_segments(self, first: MotionSegment, second: MotionSegment) -> bool:
        """Evaluate closed-interval [0, 1] sub-step voxel shell conflicts on a single edge."""

        # Closed phase loop (substep 0..checks_per_step) ensures isolated edges check t=0.0 too,
        # unlike TemporalGrid.edge_checkpoints which partitions multi-edge trajectories over (0, 1].
        return any(
            self.is_violated_by_positions(
                lerp_position(
                    first.start_position_m,
                    first.end_position_m,
                    substep / self.checks_per_step,
                ),
                lerp_position(
                    second.start_position_m,
                    second.end_position_m,
                    substep / self.checks_per_step,
                ),
            )
            for substep in range(self.checks_per_step + 1)
        )

    positions_conflict = is_violated_by_positions
    segments_conflict = is_violated_by_segments


SynchronousSeparation = ClosestApproach
minimum_synchronous_separation = closest_approach
_minimum_synchronous_distance_unchecked = closest_approach_distance
interpolate_position = lerp_position
