"""Tests for optimal continuous-separation CBS conflict resolution and deadlines."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits, check_action_kinematics
from p3da.mapf import ContinuousCBS, MAPFRequest
from p3da.mapf_core import MAPFConfig, validate_joint_solution
from p3da.models import VoxelLattice


class ContinuousCBSTests(unittest.TestCase):
    """Unit tests covering ContinuousCBS correctness, kinematics, and timeouts."""

    def test_resolves_two_agent_crossing_without_continuous_conflict(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        grid = NavigationGrid((3, 3, 1), lattice)
        limits = KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=10.0,
            maximum_climb_rate_mps=10.0,
        )
        separation = SeparationConstraint(minimum_distance_m=15.0)
        cbs = ContinuousCBS(
            navigation_grid=grid,
            kinematic_limits=limits,
            step_duration_s=2.0,
            horizon_step=6,
            separation_constraint=separation,
            maximum_wall_time_s=5.0,
        )
        requests = (
            MAPFRequest("uav_h", (0, 1, 0), (2, 1, 0)),
            MAPFRequest("uav_v", (1, 0, 0), (1, 2, 0)),
        )
        result = cbs.solve(requests)

        self.assertTrue(result.success)
        self.assertIsNone(result.failure_reason)
        self.assertEqual(set(result.paths), {"uav_h", "uav_v"})
        self.assertIsNotNone(result.sum_of_arrival_steps)
        assert result.sum_of_arrival_steps is not None
        self.assertGreaterEqual(result.sum_of_arrival_steps, 5)
        validate_joint_solution(
            requests,
            result.paths,
            MAPFConfig(
                navigation_grid=grid,
                kinematic_limits=limits,
                step_duration_s=2.0,
                horizon_step=6,
                separation_constraint=separation,
                maximum_wall_time_s=5.0,
            ),
        )

    def test_respects_obstacles_and_kinematic_limits(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        grid = NavigationGrid((4, 3, 1), lattice, obstacles=frozenset({(1, 1, 0), (2, 1, 0)}))
        limits = KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=10.0,
            maximum_climb_rate_mps=10.0,
        )
        separation = SeparationConstraint(minimum_distance_m=15.0)
        cbs = ContinuousCBS(
            navigation_grid=grid,
            kinematic_limits=limits,
            step_duration_s=2.0,
            horizon_step=10,
            separation_constraint=separation,
            maximum_wall_time_s=5.0,
        )
        requests = (
            MAPFRequest("a1", (0, 0, 0), (3, 0, 0)),
            MAPFRequest("a2", (0, 2, 0), (3, 2, 0)),
        )
        result = cbs.solve(requests)

        self.assertTrue(result.success)
        for request in requests:
            path = result.paths[request.agent_id]
            prev_vel = request.initial_velocity_mps
            for step in range(len(path.voxels) - 1):
                cur_voxel = path.voxels[step]
                nxt_voxel = path.voxels[step + 1]
                self.assertTrue(grid.is_navigable(cur_voxel))
                self.assertTrue(grid.is_navigable(nxt_voxel))
                cur_pos = lattice.center(cur_voxel)
                nxt_pos = lattice.center(nxt_voxel)
                check = check_action_kinematics(cur_pos, nxt_pos, 2.0, limits, prev_vel)
                self.assertTrue(check.accepted, check.failure_reasons)
                prev_vel = tuple((nxt_pos[i] - cur_pos[i]) / 2.0 for i in range(3))

    def test_infeasible_start_separation_fails_cleanly(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(10.0, 10.0, 10.0))
        grid = NavigationGrid((3, 3, 1), lattice)
        limits = KinematicLimits(10.0, 10.0, 10.0)
        cbs = ContinuousCBS(
            navigation_grid=grid,
            kinematic_limits=limits,
            step_duration_s=1.0,
            horizon_step=4,
            separation_constraint=SeparationConstraint(minimum_distance_m=25.0),
            maximum_wall_time_s=5.0,
        )
        result = cbs.solve(
            (
                MAPFRequest("a1", (0, 0, 0), (2, 0, 0)),
                MAPFRequest("a2", (1, 0, 0), (2, 1, 0)),
            )
        )
        self.assertFalse(result.success)
        self.assertIsNotNone(result.failure_reason)

    def test_wall_time_limit_terminates_cleanly(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        grid = NavigationGrid((4, 4, 1), lattice)
        limits = KinematicLimits(10.0, 10.0, 10.0)
        cbs = ContinuousCBS(
            navigation_grid=grid,
            kinematic_limits=limits,
            step_duration_s=2.0,
            horizon_step=8,
            separation_constraint=SeparationConstraint(minimum_distance_m=15.0),
            maximum_wall_time_s=1.0,
        )
        with patch("p3da.mapf.time.perf_counter", side_effect=(0.0, 2.0, 2.0)):
            result = cbs.solve(
                (
                    MAPFRequest("u1", (0, 0, 0), (3, 3, 0)),
                    MAPFRequest("u2", (3, 0, 0), (0, 3, 0)),
                )
            )
        self.assertFalse(result.success)
        self.assertEqual(result.paths, {})
        self.assertIsNotNone(result.failure_reason)
        self.assertIn("wall_time", result.failure_reason or "")


if __name__ == "__main__":
    unittest.main()
