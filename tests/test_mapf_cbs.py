"""Tests for bounded-suboptimality Continuous ECBS conflict resolution."""

from __future__ import annotations

from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.mapf import ContinuousCBS, MAPFRequest
from p3da.mapf_cbs import ContinuousECBS
from p3da.mapf_core import MAPFConfig, validate_joint_solution
from p3da.models import VoxelLattice


def _problem() -> tuple[MAPFConfig, tuple[MAPFRequest, ...]]:
    """Build a small 2-agent synchronous crossing benchmark shared by CBS and ECBS."""
    lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
    config = MAPFConfig(
        navigation_grid=NavigationGrid((3, 3, 1), lattice),
        kinematic_limits=KinematicLimits(10.0, 10.0, 10.0),
        step_duration_s=2.0,
        horizon_step=6,
        separation_constraint=SeparationConstraint(15.0),
        maximum_wall_time_s=5.0,
    )
    requests = (
        MAPFRequest("horizontal", (0, 1, 0), (2, 1, 0)),
        MAPFRequest("vertical", (1, 0, 0), (1, 2, 0)),
    )
    return config, requests


def test_ecbs_weight_one_matches_cbs_soc() -> None:
    """At suboptimality weight=1.0, ECBS achieves the optimal CBS sum of arrivals."""
    config, requests = _problem()
    cbs = ContinuousCBS(
        config.navigation_grid,
        config.kinematic_limits,
        config.step_duration_s,
        config.horizon_step,
        config.separation_constraint,
        maximum_wall_time_s=5.0,
    ).solve(requests)
    ecbs = ContinuousECBS(config, weight=1.0).solve(requests)

    assert cbs.success
    assert ecbs.success
    assert ecbs.sum_of_arrival_steps == cbs.sum_of_arrival_steps
    validate_joint_solution(requests, ecbs.paths, config)


def test_ecbs_respects_small_problem_suboptimality_bound() -> None:
    """ECBS sum of arrival steps does not exceed w * optimal CBS cost."""
    config, requests = _problem()
    optimum = ContinuousCBS(
        config.navigation_grid,
        config.kinematic_limits,
        config.step_duration_s,
        config.horizon_step,
        config.separation_constraint,
        maximum_wall_time_s=5.0,
    ).solve(requests)
    ecbs = ContinuousECBS(config, weight=1.5).solve(requests)

    assert optimum.success
    assert optimum.sum_of_arrival_steps is not None
    assert ecbs.success
    assert ecbs.sum_of_arrival_steps is not None
    assert ecbs.sum_of_arrival_steps <= 1.5 * optimum.sum_of_arrival_steps
