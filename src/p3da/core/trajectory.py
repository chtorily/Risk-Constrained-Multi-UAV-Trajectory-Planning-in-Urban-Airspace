from __future__ import annotations

from dataclasses import dataclass

from p3da.core._validate import require_finite_vector3
from p3da.core.geometry import lerp_position
from p3da.core.time_grid import TemporalGrid
from p3da.core.types import Vector3


@dataclass(frozen=True, slots=True)
class TimedWaypoint:
    """Spatial waypoint associated with an integer main planning step."""

    main_step: int
    position_m: Vector3

    def __post_init__(self) -> None:
        if self.main_step < 0:
            raise ValueError("main_step must be non-negative.")
        require_finite_vector3("position_m", self.position_m)


@dataclass(frozen=True, slots=True)
class MotionSegment:
    """Constant-velocity trajectory segment spanning [start_main_step, start_main_step + 1]."""

    start_main_step: int
    start_position_m: Vector3
    end_position_m: Vector3


@dataclass(frozen=True, slots=True)
class CheckpointSample:
    """Sampled continuous position at an indexed risk checkpoint."""

    check_index: int
    time_s: float
    position_m: Vector3


@dataclass(frozen=True, slots=True)
class Trajectory:
    """Strictly unit-step continuous sequence of timed 3D waypoints."""

    waypoints: tuple[TimedWaypoint, ...]

    def __post_init__(self) -> None:
        if not self.waypoints:
            raise ValueError("waypoints must be non-empty.")
        for previous, current in zip(self.waypoints, self.waypoints[1:]):
            if current.main_step != previous.main_step + 1:
                raise ValueError("Consecutive waypoints must increment main_step by 1.")

    @property
    def start_step(self) -> int:
        """Initial main time step of the trajectory."""

        return self.waypoints[0].main_step

    @property
    def end_step(self) -> int:
        """Arrival main time step of the trajectory."""

        return self.waypoints[-1].main_step

    @property
    def goal_position_m(self) -> Vector3:
        """Final goal position in meters."""

        return self.waypoints[-1].position_m

    def segments(self) -> tuple[MotionSegment, ...]:
        """Return all flight motion segments up to arrival."""

        return tuple(
            MotionSegment(
                start_main_step=start.main_step,
                start_position_m=start.position_m,
                end_position_m=end.position_m,
            )
            for start, end in zip(self.waypoints, self.waypoints[1:])
        )

    def position_at_step(
        self,
        main_step: int,
        hold_until_step: int | None = None,
    ) -> Vector3 | None:
        """Return position at main_step, holding at goal_position_m up to hold_until_step."""

        if main_step < self.start_step:
            return None
        if main_step <= self.end_step:
            return self.waypoints[main_step - self.start_step].position_m
        if hold_until_step is not None and main_step <= hold_until_step:
            return self.goal_position_m
        return None

    def segment_at_step(
        self,
        start_main_step: int,
        hold_until_step: int | None = None,
    ) -> MotionSegment | None:
        """Return the active flight or goal-hold segment starting at start_main_step."""

        start = self.position_at_step(start_main_step, hold_until_step)
        end = self.position_at_step(start_main_step + 1, hold_until_step)
        if start is None or end is None:
            return None
        return MotionSegment(start_main_step, start, end)

    def sample_checkpoints(
        self,
        temporal_grid: TemporalGrid,
        hold_until_step: int | None = None,
    ) -> tuple[CheckpointSample, ...]:
        """Sample initial position plus all edge checkpoints through hold_until_step."""

        if hold_until_step is not None and hold_until_step < self.end_step:
            raise ValueError("hold_until_step cannot precede trajectory end_step.")
        final_step = self.end_step if hold_until_step is None else hold_until_step
        initial_check = temporal_grid.checkpoint_index_at_step(self.start_step)
        samples = [
            CheckpointSample(
                check_index=initial_check,
                time_s=temporal_grid.main_time_s(self.start_step),
                position_m=self.waypoints[0].position_m,
            )
        ]
        for main_step in range(self.start_step, final_step):
            segment = self.segment_at_step(main_step, hold_until_step)
            if segment is None:
                raise RuntimeError("Missing motion segment during trajectory checkpoint sampling.")
            for checkpoint in temporal_grid.edge_checkpoints(main_step):
                samples.append(
                    CheckpointSample(
                        check_index=checkpoint.check_index,
                        time_s=checkpoint.time_s,
                        position_m=lerp_position(
                            segment.start_position_m,
                            segment.end_position_m,
                            checkpoint.edge_fraction,
                        ),
                    )
                )
        return tuple(samples)

    position_at_main_step = position_at_step
    segment_at_main_step = segment_at_step

    checkpoint_samples = sample_checkpoints

    def require_segment_at_step(self, step: int, hold_until_step: int | None = None) -> MotionSegment:
        segment = self.segment_at_step(step, hold_until_step)
        if segment is None:
            raise ValueError("Step has no motion segment.")
        return segment
