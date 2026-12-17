from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from p3da.core.lattice import VoxelLattice
from p3da.core.types import Vector3, VoxelIndex


class TransitionFailure(StrEnum):
    HOVER_NOT_ALLOWED = "hover_not_allowed"
    BELOW_MINIMUM_NONZERO_SPEED = "below_minimum_nonzero_speed"
    MAXIMUM_SPEED_EXCEEDED = "maximum_speed_exceeded"
    MAXIMUM_CLIMB_RATE_EXCEEDED = "maximum_climb_rate_exceeded"
    MAXIMUM_DESCENT_RATE_EXCEEDED = "maximum_descent_rate_exceeded"
    MAXIMUM_HORIZONTAL_SPEED_EXCEEDED = "maximum_horizontal_speed_exceeded"
    MAXIMUM_ACCELERATION_EXCEEDED = "maximum_acceleration_exceeded"


def _subtract(first: Vector3, second: Vector3) -> Vector3:
    """Return element-wise 3D vector difference first - second."""

    return (
        first[0] - second[0],
        first[1] - second[1],
        first[2] - second[2],
    )


def _scale(vector: Vector3, factor: float) -> Vector3:
    """Scale a 3D vector by a scalar factor."""

    return vector[0] * factor, vector[1] * factor, vector[2] * factor


def vector_norm(vector: Vector3) -> float:
    """Return Euclidean L2 norm of a 3D vector."""

    return math.sqrt(math.fsum(component * component for component in vector))


@dataclass(frozen=True, slots=True, init=False)
class KinematicLimits:
    """Speed, acceleration, and vertical rate bounds for discrete multirotor actions."""

    maximum_speed_mps: float
    maximum_acceleration_mps2: float
    maximum_climb_rate_mps: float
    minimum_nonzero_speed_mps: float = 0.0
    allow_hover: bool = True
    maximum_horizontal_speed_mps: float | None = None
    maximum_descent_rate_mps: float | None = None
    tolerance_si: float = 1.0e-9

    def __init__(
        self,
        maximum_speed_mps: float,
        maximum_acceleration_mps2: float,
        maximum_climb_rate_mps: float,
        minimum_nonzero_speed_mps: float = 0.0,
        allow_hover: bool = True,
        maximum_horizontal_speed_mps: float | None = None,
        maximum_descent_rate_mps: float | None = None,
        tolerance_si: float = 1.0e-9,
        *,
        tolerance: float | None = None,
    ) -> None:
        if tolerance is not None:
            tolerance_si = tolerance
        object.__setattr__(self, "maximum_speed_mps", maximum_speed_mps)
        object.__setattr__(self, "maximum_acceleration_mps2", maximum_acceleration_mps2)
        object.__setattr__(self, "maximum_climb_rate_mps", maximum_climb_rate_mps)
        object.__setattr__(self, "minimum_nonzero_speed_mps", minimum_nonzero_speed_mps)
        object.__setattr__(self, "allow_hover", allow_hover)
        object.__setattr__(self, "maximum_horizontal_speed_mps", maximum_horizontal_speed_mps)
        object.__setattr__(self, "maximum_descent_rate_mps", maximum_descent_rate_mps)
        object.__setattr__(self, "tolerance_si", tolerance_si)
        self.__post_init__()

    @property
    def tolerance(self) -> float:
        return self.tolerance_si

    def __post_init__(self) -> None:
        positive_names = (
            ("maximum_speed_mps", self.maximum_speed_mps),
            ("maximum_acceleration_mps2", self.maximum_acceleration_mps2),
            ("maximum_climb_rate_mps", self.maximum_climb_rate_mps),
        )
        if any(not math.isfinite(value) or value <= 0.0 for _, value in positive_names):
            raise ValueError("Speed, acceleration, and climb limits must be finite and positive.")
        if (
            not math.isfinite(self.minimum_nonzero_speed_mps)
            or self.minimum_nonzero_speed_mps < 0.0
            or self.minimum_nonzero_speed_mps > self.maximum_speed_mps
        ):
            raise ValueError("minimum_nonzero_speed_mps must lie within [0, maximum_speed_mps].")
        if not math.isfinite(self.tolerance_si) or self.tolerance_si < 0.0:
            raise ValueError("tolerance must be finite and non-negative.")
        optional_limits = (
            self.maximum_horizontal_speed_mps,
            self.maximum_descent_rate_mps,
        )
        if any(
            value is not None and (not math.isfinite(value) or value <= 0.0)
            for value in optional_limits
        ):
            raise ValueError("Optional horizontal speed and descent limits must be finite and positive.")


@dataclass(frozen=True, slots=True)
class TransitionCheck:
    """Detailed kinematic verification result for a single discrete transition."""

    accepted: bool
    speed_mps: float
    horizontal_speed_mps: float
    climb_rate_mps: float
    descent_rate_mps: float
    acceleration_mps2: float | None
    failure_reasons: tuple[str, ...]


def evaluate_transition(
    current_position_m: Vector3,
    next_position_m: Vector3,
    duration_s: float,
    limits: KinematicLimits,
    previous_velocity_mps: Vector3 | None = None,
) -> TransitionCheck:
    """Evaluate speed, vertical rate, and step-change acceleration for an edge."""

    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive.")
    displacement = _subtract(next_position_m, current_position_m)
    velocity = _scale(displacement, 1.0 / duration_s)
    speed = vector_norm(velocity)
    horizontal_speed = math.hypot(velocity[0], velocity[1])
    climb_rate = max(0.0, velocity[2])
    descent_rate = max(0.0, -velocity[2])
    acceleration: float | None = None
    reasons: list[str] = []

    if speed <= limits.tolerance_si:
        if not limits.allow_hover:
            reasons.append(TransitionFailure.HOVER_NOT_ALLOWED)
    elif speed + limits.tolerance_si < limits.minimum_nonzero_speed_mps:
        reasons.append(TransitionFailure.BELOW_MINIMUM_NONZERO_SPEED)
    if speed > limits.maximum_speed_mps + limits.tolerance_si:
        reasons.append(TransitionFailure.MAXIMUM_SPEED_EXCEEDED)
    if climb_rate > limits.maximum_climb_rate_mps + limits.tolerance_si:
        reasons.append(TransitionFailure.MAXIMUM_CLIMB_RATE_EXCEEDED)
    descent_limit = (
        limits.maximum_climb_rate_mps
        if limits.maximum_descent_rate_mps is None
        else limits.maximum_descent_rate_mps
    )
    if descent_rate > descent_limit + limits.tolerance_si:
        reasons.append(TransitionFailure.MAXIMUM_DESCENT_RATE_EXCEEDED)
    if (
        limits.maximum_horizontal_speed_mps is not None
        and horizontal_speed > limits.maximum_horizontal_speed_mps + limits.tolerance_si
    ):
        reasons.append(TransitionFailure.MAXIMUM_HORIZONTAL_SPEED_EXCEEDED)

    if previous_velocity_mps is not None:
        acceleration = vector_norm(_subtract(velocity, previous_velocity_mps)) / duration_s
        if acceleration > limits.maximum_acceleration_mps2 + limits.tolerance_si:
            reasons.append(TransitionFailure.MAXIMUM_ACCELERATION_EXCEEDED)

    return TransitionCheck(
        accepted=not reasons,
        speed_mps=speed,
        horizontal_speed_mps=horizontal_speed,
        climb_rate_mps=climb_rate,
        descent_rate_mps=descent_rate,
        acceleration_mps2=acceleration,
        failure_reasons=tuple(reasons),
    )


def transition_velocity(
    current_position_m: Vector3,
    next_position_m: Vector3,
    duration_s: float,
) -> Vector3:
    """Compute constant velocity vector over an edge of length duration_s."""

    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive.")
    return _scale(_subtract(next_position_m, current_position_m), 1.0 / duration_s)


@dataclass(frozen=True, slots=True)
class MotionPrimitive:
    """Kinematically admissible integer voxel offset action."""

    offset: VoxelIndex
    velocity_mps: Vector3
    is_wait: bool


def enumerate_motion_primitives(
    lattice: VoxelLattice,
    duration_s: float,
    limits: KinematicLimits,
) -> tuple[MotionPrimitive, ...]:
    """Enumerate all grid voxel offsets compatible with limits and step duration."""

    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError("duration_s must be finite and positive.")
    maximum_displacement = limits.maximum_speed_mps * duration_s
    maximum_offsets = tuple(
        math.ceil(maximum_displacement / size) for size in lattice.voxel_size_m
    )
    actions: list[MotionPrimitive] = []
    origin = (0.0, 0.0, 0.0)
    for dx in range(-maximum_offsets[0], maximum_offsets[0] + 1):
        for dy in range(-maximum_offsets[1], maximum_offsets[1] + 1):
            for dz in range(-maximum_offsets[2], maximum_offsets[2] + 1):
                offset = (dx, dy, dz)
                displacement = (
                    dx * lattice.voxel_size_m[0],
                    dy * lattice.voxel_size_m[1],
                    dz * lattice.voxel_size_m[2],
                )
                audit = evaluate_transition(
                    origin,
                    displacement,
                    duration_s,
                    limits,
                )
                if audit.accepted:
                    actions.append(
                        MotionPrimitive(
                            offset=offset,
                            velocity_mps=transition_velocity(
                                origin,
                                displacement,
                                duration_s,
                            ),
                            is_wait=offset == (0, 0, 0),
                        )
                    )
    return tuple(actions)


KinematicCheck = TransitionCheck
GridAction = MotionPrimitive
check_action_kinematics = evaluate_transition
action_velocity = transition_velocity
enumerate_grid_actions = enumerate_motion_primitives
