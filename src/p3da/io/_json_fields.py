from __future__ import annotations

import math
from typing import Mapping, Sequence, cast

from p3da.core.types import Vector3, VoxelIndex


def _as_mapping(value: object, name: str) -> Mapping[str, object]:
    """Validate that a parsed JSON node is a string-keyed dictionary."""

    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{name} must be a JSON object.")
    return cast(Mapping[str, object], value)


def _as_sequence(value: object, name: str, length: int | None = None) -> Sequence[object]:
    """Validate that a parsed JSON node is a list of the expected length."""

    if not isinstance(value, list):
        raise ValueError(f"{name} must be a JSON array.")
    if length is not None and len(value) != length:
        raise ValueError(f"{name} must contain {length} elements.")
    return cast(Sequence[object], value)


def _as_string(value: object, name: str) -> str:
    """Extract a non-empty JSON string."""

    if not isinstance(value, str) or not value:
        raise ValueError(f"{name} must be a non-empty string.")
    return value


def _as_int(value: object, name: str, *, minimum: int = 0) -> int:
    """Extract a non-boolean integer respecting a lower bound."""

    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return value


def _as_float(value: object, name: str, *, positive: bool = False) -> float:
    """Extract a finite JSON number."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    result = float(value)
    if not math.isfinite(result) or (positive and result <= 0.0):
        constraint = "positive finite" if positive else "finite"
        raise ValueError(f"{name} must be a {constraint} number.")
    return result


def _vector3_float(value: object, name: str, *, positive: bool = False) -> Vector3:
    """Parse a 3-element float vector from JSON."""

    items = _as_sequence(value, name, 3)
    components = tuple(
        _as_float(item, f"{name}[{index}]", positive=positive)
        for index, item in enumerate(items)
    )
    return components[0], components[1], components[2]


def _vector3_int(value: object, name: str, *, positive: bool = False) -> VoxelIndex:
    """Parse a 3-element integer voxel index from JSON."""

    items = _as_sequence(value, name, 3)
    minimum = 1 if positive else 0
    components = tuple(
        _as_int(item, f"{name}[{index}]", minimum=minimum)
        for index, item in enumerate(items)
    )
    return components[0], components[1], components[2]
