from p3da.core._validate import require_finite_vector3 as _validate_position
from p3da.core.geometry import (
    ClosestApproach as SynchronousSeparation,
    SeparationConstraint,
    closest_approach as minimum_synchronous_separation,
    closest_approach_distance as _minimum_synchronous_distance_unchecked,
    lerp_position as interpolate_position,
)
from p3da.core.types import Vector3


__all__ = [
    "SeparationConstraint",
    "SynchronousSeparation",
    "Vector3",
    "interpolate_position",
    "minimum_synchronous_separation",
]
