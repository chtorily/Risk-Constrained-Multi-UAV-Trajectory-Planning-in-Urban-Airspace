from __future__ import annotations

import math

from p3da.core.types import Vector3


def require_finite_vector3(name: str, value: Vector3) -> None:
    """Verify that a 3D vector consists of three finite floats."""

    if len(value) != 3 or not all(math.isfinite(component) for component in value):
        raise ValueError(f"{name} must contain three finite numbers.")


_validate_finite_vector = require_finite_vector3
_validate_position = require_finite_vector3
