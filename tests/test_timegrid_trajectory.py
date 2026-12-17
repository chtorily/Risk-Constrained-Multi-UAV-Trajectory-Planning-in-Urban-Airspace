"""Tests for TemporalGrid checkpoint counts, nested refinements, and goal-hold sampling."""

from __future__ import annotations

import unittest

from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint, Trajectory


class TimeGridTrajectoryTests(unittest.TestCase):
    """Verify B_i checkpoint limits, interpolated sampling geometry, and nested grid families."""

    def test_maximum_path_checks_is_precomputable(self) -> None:
        grid = TemporalGrid(step_duration_s=1.0, checks_per_step=10)
        self.assertEqual(grid.maximum_path_checks(20), 201)

    def test_checkpoint_sampling_uses_interpolated_geometry(self) -> None:
        grid = TemporalGrid(step_duration_s=1.0, checks_per_step=2)
        trajectory = Trajectory(
            (
                TimedWaypoint(0, (0.0, 0.0, 0.0)),
                TimedWaypoint(1, (10.0, 0.0, 0.0)),
            )
        )
        samples = trajectory.checkpoint_samples(grid, hold_until_step=2)
        self.assertEqual([sample.check_index for sample in samples], [0, 1, 2, 3, 4])
        self.assertEqual(samples[1].position_m, (5.0, 0.0, 0.0))
        self.assertEqual(samples[-1].position_m, (10.0, 0.0, 0.0))

    def test_declared_refinement_family_is_nested(self) -> None:
        grids = TemporalGrid.nested_family(1.0, (1, 2, 4, 8, 16))
        for coarser, finer in zip(grids, grids[1:]):
            self.assertTrue(coarser.is_nested_within(finer))
            coarse = {point.edge_fraction for point in coarser.edge_checkpoints(0)}
            fine = {point.edge_fraction for point in finer.edge_checkpoints(0)}
            self.assertTrue(coarse.issubset(fine))

    def test_non_nested_family_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TemporalGrid.nested_family(1.0, (1, 2, 3, 4))


if __name__ == "__main__":
    unittest.main()
