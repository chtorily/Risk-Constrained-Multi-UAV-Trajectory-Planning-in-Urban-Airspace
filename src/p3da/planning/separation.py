from __future__ import annotations

import math
from dataclasses import dataclass

from p3da.core.geometry import (
    ClosestApproach,
    SeparationConstraint,
    VoxelShellConstraint,
    closest_approach,
    closest_approach_distance,
)
from p3da.core.trajectory import MotionSegment, Trajectory
from p3da.core.types import Vector3


@dataclass(frozen=True, slots=True)
class SeparationConflict:
    """Continuous nominal separation conflict against an existing reserved agent."""

    other_agent_id: str
    start_main_step: int
    separation: ClosestApproach


@dataclass(frozen=True, slots=True)
class SeparationAudit:
    """Aggregate nominal separation audit over a point, edge, or full trajectory."""

    accepted: bool
    minimum_distance_m: float
    conflicts: tuple[SeparationConflict, ...]


@dataclass(frozen=True, slots=True)
class _Reservation:
    """Reserved trajectory and its goal-hold horizon."""

    trajectory: Trajectory
    hold_until_step: int


class SeparationReservationTable:
    """Conflict table enforcing continuous synchronous separation for committed trajectories."""

    def __init__(
        self,
        constraint: SeparationConstraint,
        voxel_shell: VoxelShellConstraint | None = None,
    ) -> None:
        self._constraint = constraint
        self._voxel_shell = voxel_shell
        self._reservations: dict[str, _Reservation] = {}
        self._points_by_step: dict[int, dict[str, Vector3]] = {}
        self._segments_by_step: dict[int, dict[str, MotionSegment]] = {}
        self._revision = 0

    @property
    def revision(self) -> int:
        """Monotonic counter incremented on each reserve or release."""

        return self._revision

    def reserve(
        self,
        agent_id: str,
        trajectory: Trajectory,
        hold_until_step: int,
    ) -> None:
        """Verify separation and reserve a trajectory through hold_until_step."""

        if not agent_id:
            raise ValueError("agent_id must be non-empty.")
        if agent_id in self._reservations:
            raise ValueError(f"agent_id is already reserved: {agent_id}")
        if hold_until_step < trajectory.end_step:
            raise ValueError("hold_until_step cannot precede trajectory.end_step.")
        audit = self.audit_trajectory(trajectory, hold_until_step)
        if not audit.accepted:
            raise ValueError("Trajectory violates continuous nominal separation hard constraint.")
        self._reservations[agent_id] = _Reservation(trajectory, hold_until_step)
        for main_step in range(trajectory.start_step, hold_until_step + 1):
            position = trajectory.position_at_step(main_step, hold_until_step)
            if position is None:
                raise RuntimeError("Missing waypoint position while indexing reservation.")
            self._points_by_step.setdefault(main_step, {})[agent_id] = position
        for main_step in range(trajectory.start_step, hold_until_step):
            segment = trajectory.segment_at_step(main_step, hold_until_step)
            if segment is None:
                raise RuntimeError("Missing motion segment while indexing reservation.")
            self._segments_by_step.setdefault(main_step, {})[agent_id] = segment
        self._revision += 1

    def release(self, agent_id: str) -> None:
        """Remove a reservation and rebuild indexed step lookups."""

        if agent_id not in self._reservations:
            raise KeyError(f"agent_id is not reserved: {agent_id}")
        del self._reservations[agent_id]
        self._points_by_step = {}
        self._segments_by_step = {}
        for reserved_id, reservation in self._reservations.items():
            trajectory = reservation.trajectory
            hold_until_step = reservation.hold_until_step
            for main_step in range(trajectory.start_step, hold_until_step + 1):
                position = trajectory.position_at_step(main_step, hold_until_step)
                if position is None:
                    raise RuntimeError("Missing waypoint position while rebuilding index.")
                self._points_by_step.setdefault(main_step, {})[reserved_id] = position
            for main_step in range(trajectory.start_step, hold_until_step):
                segment = trajectory.segment_at_step(main_step, hold_until_step)
                if segment is None:
                    raise RuntimeError("Missing motion segment while rebuilding index.")
                self._segments_by_step.setdefault(main_step, {})[reserved_id] = segment
        self._revision += 1

    def audit_point(self, main_step: int, position_m: Vector3) -> SeparationAudit:
        """Audit point clearance at integer step main_step against all reserved agents."""

        if main_step < 0:
            raise ValueError("main_step must be non-negative.")
        conflicts: list[SeparationConflict] = []
        minimum = math.inf
        threshold = (
            self._constraint.minimum_distance_m + self._constraint.safety_margin_m
        )
        for agent_id, other in self._points_by_step.get(main_step, {}).items():
            distance = math.dist(position_m, other)
            minimum = min(minimum, distance)
            shell_conflict = (
                self._voxel_shell is not None
                and self._voxel_shell.is_violated_by_positions(position_m, other)
            )
            if distance < threshold or shell_conflict:
                separation = closest_approach(
                    position_m,
                    position_m,
                    other,
                    other,
                )
                conflicts.append(SeparationConflict(agent_id, main_step, separation))
        return SeparationAudit(not conflicts, minimum, tuple(conflicts))

    def audit_segment(self, segment: MotionSegment) -> SeparationAudit:
        """Audit continuous synchronous separation of segment against reserved motions."""

        conflicts: list[SeparationConflict] = []
        minimum = math.inf
        threshold = (
            self._constraint.minimum_distance_m + self._constraint.safety_margin_m
        )
        for agent_id, other in self._segments_by_step.get(
            segment.start_main_step,
            {},
        ).items():
            distance = closest_approach_distance(
                segment.start_position_m,
                segment.end_position_m,
                other.start_position_m,
                other.end_position_m,
            )
            minimum = min(minimum, distance)
            shell_conflict = (
                self._voxel_shell is not None
                and self._voxel_shell.is_violated_by_segments(segment, other)
            )
            if distance < threshold or shell_conflict:
                separation = closest_approach(
                    segment.start_position_m,
                    segment.end_position_m,
                    other.start_position_m,
                    other.end_position_m,
                )
                conflicts.append(
                    SeparationConflict(
                        other_agent_id=agent_id,
                        start_main_step=segment.start_main_step,
                        separation=separation,
                    )
                )
        return SeparationAudit(not conflicts, minimum, tuple(conflicts))

    def audit_trajectory(
        self,
        trajectory: Trajectory,
        hold_until_step: int,
    ) -> SeparationAudit:
        """Audit start point, flight segments, and post-arrival goal-hold segments."""

        if hold_until_step < trajectory.end_step:
            raise ValueError("hold_until_step cannot precede trajectory.end_step.")
        audits = [
            self.audit_point(trajectory.start_step, trajectory.waypoints[0].position_m)
        ]
        for main_step in range(trajectory.start_step, hold_until_step):
            segment = trajectory.segment_at_step(main_step, hold_until_step)
            if segment is None:
                raise RuntimeError("Missing segment during trajectory separation audit.")
            audits.append(self.audit_segment(segment))
        conflicts = tuple(conflict for audit in audits for conflict in audit.conflicts)
        minimum = min((audit.minimum_distance_m for audit in audits), default=math.inf)
        return SeparationAudit(not conflicts, minimum, conflicts)

    def reserved_agent_ids(self) -> frozenset[str]:
        """Return the set of currently reserved agent IDs."""

        return frozenset(self._reservations)

    def clone(self) -> "SeparationReservationTable":
        """Create an independent copy for transactional staged reservations."""

        copied = SeparationReservationTable(self._constraint, self._voxel_shell)
        copied._reservations = dict(self._reservations)
        copied._points_by_step = {
            step: dict(points) for step, points in self._points_by_step.items()
        }
        copied._segments_by_step = {
            step: dict(segments) for step, segments in self._segments_by_step.items()
        }
        copied._revision = self._revision
        return copied

    def replace_with(self, validated_copy: "SeparationReservationTable") -> None:
        """Atomically replace table state from a validated working copy."""

        if not isinstance(validated_copy, SeparationReservationTable):
            raise TypeError("validated_copy must be a SeparationReservationTable instance.")
        if validated_copy._constraint != self._constraint:
            raise ValueError("Cannot swap reservation table with a different separation constraint.")
        if validated_copy._voxel_shell != self._voxel_shell:
            raise ValueError("Cannot swap reservation table with a different voxel shell constraint.")
        self._reservations = dict(validated_copy._reservations)
        self._points_by_step = {
            step: dict(points) for step, points in validated_copy._points_by_step.items()
        }
        self._segments_by_step = {
            step: dict(segments) for step, segments in validated_copy._segments_by_step.items()
        }
        self._revision = validated_copy._revision


NominalReservationTable = SeparationReservationTable
