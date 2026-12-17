"""Tests for nominal trajectory reservation tables, separation audits, and cloning."""

from __future__ import annotations

import unittest

from p3da.geometry import SeparationConstraint
from p3da.models import VoxelLattice
from p3da.reservations import NominalReservationTable, VoxelShellConstraint
from p3da.trajectory import MotionSegment, TimedWaypoint, Trajectory


class ReservationTableTests(unittest.TestCase):
    """Tests covering continuous edge reservations, terminal holds, and transactional copies."""

    def test_crossing_segments_conflict_and_release_restores_clearance(self) -> None:
        table = NominalReservationTable(SeparationConstraint(minimum_distance_m=15.0))
        first = Trajectory(
            (
                TimedWaypoint(0, (0.0, 20.0, 0.0)),
                TimedWaypoint(1, (40.0, 20.0, 0.0)),
            )
        )
        self.assertEqual(table.revision, 0)
        table.reserve("uav_1", first, hold_until_step=3)
        self.assertEqual(table.revision, 1)
        self.assertEqual(table.reserved_agent_ids(), frozenset({"uav_1"}))

        crossing = Trajectory(
            (
                TimedWaypoint(0, (20.0, 0.0, 0.0)),
                TimedWaypoint(1, (20.0, 40.0, 0.0)),
            )
        )
        crossing_audit = table.audit_trajectory(crossing, hold_until_step=3)
        self.assertFalse(crossing_audit.accepted)
        self.assertEqual(len(crossing_audit.conflicts), 1)
        self.assertAlmostEqual(crossing_audit.conflicts[0].separation.minimum_distance_m, 0.0, places=9)

        parallel = Trajectory(
            (
                TimedWaypoint(0, (0.0, 40.0, 0.0)),
                TimedWaypoint(1, (40.0, 40.0, 0.0)),
            )
        )
        parallel_audit = table.audit_trajectory(parallel, hold_until_step=3)
        self.assertTrue(parallel_audit.accepted)
        self.assertAlmostEqual(parallel_audit.minimum_distance_m, 20.0, places=9)

        table.release("uav_1")
        self.assertEqual(table.revision, 2)
        self.assertTrue(table.audit_trajectory(crossing, hold_until_step=3).accepted)
        with self.assertRaisesRegex(KeyError, "agent_id is not reserved"):
            table.release("unknown_uav")

    def test_terminal_goal_hold_blocks_late_occupants(self) -> None:
        table = NominalReservationTable(SeparationConstraint(minimum_distance_m=10.0))
        early_arrival = Trajectory(
            (
                TimedWaypoint(0, (0.0, 0.0, 0.0)),
                TimedWaypoint(1, (20.0, 0.0, 0.0)),
            )
        )
        table.reserve("leader", early_arrival, hold_until_step=5)

        point_audit = table.audit_point(4, (24.0, 0.0, 0.0))
        self.assertFalse(point_audit.accepted)
        segment_audit = table.audit_segment(
            MotionSegment(3, (20.0, -20.0, 0.0), (20.0, 20.0, 0.0))
        )
        self.assertFalse(segment_audit.accepted)

    def test_voxel_shell_constraint_rejects_adjacent_paths_and_clone_isolates_state(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        shell = VoxelShellConstraint(lattice=lattice, radius_voxels=1, checks_per_step=2)
        table = NominalReservationTable(
            SeparationConstraint(minimum_distance_m=5.0),
            voxel_shell=shell,
        )
        table.reserve(
            "leader",
            Trajectory((TimedWaypoint(0, (10.0, 10.0, 10.0)), TimedWaypoint(1, (10.0, 10.0, 10.0)))),
            hold_until_step=2,
        )

        # Separated by 20 m (> 5 m nominal distance), yet within 1-voxel shell.
        adjacent_audit = table.audit_segment(
            MotionSegment(0, (30.0, 10.0, 10.0), (30.0, 10.0, 10.0))
        )
        self.assertFalse(adjacent_audit.accepted)

        cloned = table.clone()
        cloned.reserve(
            "follower",
            Trajectory((TimedWaypoint(0, (90.0, 90.0, 10.0)), TimedWaypoint(1, (90.0, 90.0, 10.0)))),
            hold_until_step=2,
        )
        self.assertEqual(table.reserved_agent_ids(), frozenset({"leader"}))
        self.assertEqual(cloned.reserved_agent_ids(), frozenset({"leader", "follower"}))

        table.replace_with(cloned)
        self.assertEqual(table.reserved_agent_ids(), frozenset({"leader", "follower"}))


if __name__ == "__main__":
    unittest.main()
