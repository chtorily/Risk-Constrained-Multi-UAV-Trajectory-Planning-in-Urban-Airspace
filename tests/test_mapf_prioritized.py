"""Regression tests for ContinuousPBS, SIPP, WHCA*, PriorityDAG, and heuristic deadlines."""

from __future__ import annotations

import pytest

from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.mapf import MAPFRequest
from p3da.mapf_core import Deadline, MAPFConfig, MAPFTimeout, validate_joint_solution
from p3da.mapf_low_level import ContinuousSpaceTimeAStar, LowLevelQuery
from p3da.mapf_prioritized import (
    ContinuousPBS,
    ContinuousWHCAStar,
    PrioritizedKinodynamicSIPP,
    PriorityDAG,
    StaticAbstractHeuristicCache,
    WHCAConfig,
)
from p3da.models import VoxelLattice


def _config() -> MAPFConfig:
    lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
    return MAPFConfig(
        navigation_grid=NavigationGrid((3, 3, 1), lattice),
        kinematic_limits=KinematicLimits(10.0, 10.0, 10.0),
        step_duration_s=2.0,
        horizon_step=6,
        separation_constraint=SeparationConstraint(15.0),
        maximum_wall_time_s=5.0,
    )


def test_priority_dag_rejects_cycle_and_orders_descendants() -> None:
    first = PriorityDAG().add("a", "b")
    assert first is not None
    second = first.add("b", "c")
    assert second is not None

    assert second.add("c", "a") is None
    assert second.ancestors("c") == ("a", "b")
    assert second.descendants("a") == ("b", "c")
    assert second.topological_suborder(("a", "b", "c")) == ("a", "b", "c")


def test_continuous_pbs_resolves_crossing_paths() -> None:
    requests = (
        MAPFRequest("horizontal", (0, 1, 0), (2, 1, 0)),
        MAPFRequest("vertical", (1, 0, 0), (1, 2, 0)),
    )
    config = _config()
    result = ContinuousPBS(config).solve(requests)

    assert result.success
    assert result.metrics.high_level_expanded is not None
    assert result.metrics.high_level_expanded >= 2
    validate_joint_solution(requests, result.paths, config)


def test_prioritized_kinodynamic_sipp_resolves_crossing_paths() -> None:
    requests = (
        MAPFRequest("horizontal", (0, 1, 0), (2, 1, 0)),
        MAPFRequest("vertical", (1, 0, 0), (1, 2, 0)),
    )
    config = _config()
    result = PrioritizedKinodynamicSIPP(config).solve(requests)

    assert result.success
    assert result.metrics.safe_interval_states is not None
    assert result.metrics.safe_interval_states > 0
    validate_joint_solution(requests, result.paths, config)


def test_continuous_whca_star_resolves_crossing_paths() -> None:
    requests = (
        MAPFRequest("horizontal", (0, 1, 0), (2, 1, 0)),
        MAPFRequest("vertical", (1, 0, 0), (1, 2, 0)),
    )
    config = _config()
    result = ContinuousWHCAStar(
        config,
        WHCAConfig(window_steps=4, commit_steps=1, rotate_priorities=False),
    ).solve(requests)

    assert result.success
    assert result.metrics.window_iterations is not None
    assert result.metrics.window_iterations > 0
    validate_joint_solution(requests, result.paths, config)


def test_whca_frontier_ties_do_not_compare_internal_states() -> None:
    """Ensure frontier priority-queue ties break without unorderable dataclass comparison."""
    lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
    config = MAPFConfig(
        navigation_grid=NavigationGrid((6, 6, 1), lattice),
        kinematic_limits=KinematicLimits(10.0, 10.0, 10.0),
        step_duration_s=2.0,
        horizon_step=12,
        separation_constraint=SeparationConstraint(15.0),
        maximum_wall_time_s=5.0,
    )
    requests = (MAPFRequest("single", (0, 0, 0), (5, 5, 0)),)

    result = ContinuousWHCAStar(
        config,
        WHCAConfig(window_steps=2, commit_steps=1, rotate_priorities=False),
    ).solve(requests)

    assert result.success
    validate_joint_solution(requests, result.paths, config)


def test_shared_low_level_static_heuristic_obeys_deadline() -> None:
    clock = iter((0.0, 2.0)).__next__
    deadline = Deadline(1.0, clock=clock)
    planner = ContinuousSpaceTimeAStar(_config())

    with pytest.raises(MAPFTimeout):
        planner.plan(
            LowLevelQuery(MAPFRequest("single", (0, 0, 0), (2, 2, 0))),
            deadline,
        )


def test_prioritized_static_heuristic_obeys_deadline() -> None:
    clock = iter((0.0, 2.0)).__next__
    deadline = Deadline(1.0, clock=clock)
    cache = StaticAbstractHeuristicCache(_config())

    with pytest.raises(MAPFTimeout):
        cache.distance((0, 0, 0), (2, 2, 0), deadline)
