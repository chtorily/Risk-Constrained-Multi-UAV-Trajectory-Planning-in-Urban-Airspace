"""Validate scalar and object fields in JSON analyses."""

from __future__ import annotations
import math
from typing import cast
JsonObject=dict[str,object]
def _object(value: object, label: str) -> JsonObject:
    """Validate a string-keyed JSON object."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a string-keyed JSON object")
    return cast(JsonObject, value)

def _string(value: object, label: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value

def _integer(value: object, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{label} must be an integer")
    return value

def _boolean(value: object, label: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{label} must be a boolean")
    return value

def _number(value: object, label: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number or null")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite")
    return numeric

def _required_number(value: object, label: str) -> float:
    number = _number(value, label)
    if number is None:
        raise ValueError(f"{label} must not be null")
    return number

require_object=_object
require_int=_integer
require_bool=_boolean
require_str=_string
require_finite=_required_number
