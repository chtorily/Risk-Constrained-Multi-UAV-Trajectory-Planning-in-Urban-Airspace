"""Tests for single-agent P3DAPlanner search, risk avoidance, and safety gates."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.models import VoxelLattice
from p3da.occupancy import SharedOccupancyField
from p3da.planner import (
    AgentRequest,
    FailureReason,
    P3DAPlanner,
    PlannerConfig,
    PlannerWeights,
    PlanningContext,
)
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    SupportPolicy,
)
from p3da.reservations import NominalReservationTable
from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint, Trajectory


def _build_validated_certificate() -> NumericalErrorCertificate:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "e1_planner_cert.json"
        payload = {
            "schema_version": 1,
            "certificate_id": "test-e1-planner",
            "implementation_id": "direct-erf-erfc-v1",
            "error_bound_kind": "finite_discrete_domain_forward_bound",
            "reference_method": "exact rational enclosure; mpmath 100 digits",
            "reference_precision_digits": 100,
            "parameter_domain": "Unit-test cubic lattice family",
            "comparison_count": 128,
            "max_abs_voxel_mass_error": 1.0e-15,
            "risk_aggregation_validated": True,
            "maximum_prior_agents": 500,
            "recurrence_rounding_error_per_agent": 32.0 * math.ulp(1.0),
            "candidate_sum_rounding_error_per_term": 8.0 * math.ulp(1.0),
            "domain": {
                "voxel_sizes_m": [10.0, 20.0, 30.0],
                "stddevs_m": [1.0, 3.0, 5.0],
                "mean_cell_fractions": [i / 10.0 for i in range(10)],
                "maximum_support_radius_sigma": 8.0,
                "maximum_support_terms": 250000,
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")
        return NumericalErrorCertificate.from_validation_artifact(path)


class PlannerIntegrationTests(unittest.TestCase):
    """End-to-end unit tests for P3DAPlanner configuration, constraints, and search metrics."""

    def setUp(self) -> None:
        self.cert = _build_validated_certificate()
        self.lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        self.limits = KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=10.0,
            maximum_climb_rate_mps=10.0,
        )
        self.temporal = TemporalGrid(step_duration_s=2.0, checks_per_step=2)
        self.policy = SupportPolicy(max_tail_mass=1.0e-8, max_voxels=50000)

    def _make_context(
        self,
        shape: tuple[int, int, int] = (5, 3, 1),
        obstacles: frozenset[tuple[int, int, int]] = frozenset(),
    ) -> PlanningContext:
        return PlanningContext(
            navigation_grid=NavigationGrid(shape, self.lattice, obstacles=obstacles),
            temporal_grid=self.temporal,
            occupancy_field=SharedOccupancyField(),
            reservations=NominalReservationTable(SeparationConstraint(minimum_distance_m=15.0)),
            kinematic_limits=self.limits,
            support_policy=self.policy,
        )

    def test_planner_config_validation_rejects_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(ValueError, "minimum_goal_hold_steps"):
            PlannerConfig(horizon_step=6, minimum_goal_hold_steps=0)
        with self.assertRaisesRegex(ValueError, "horizon_step"):
            PlannerConfig(horizon_step=0)
        with self.assertRaisesRegex(ValueError, "risk_cost must be 0"):
            PlannerConfig(horizon_step=6, weights=PlannerWeights(time_cost_per_s=1.0, risk_cost=1.0))

    def test_routes_around_obstacle_and_avoids_high_occupancy_corridor(self) -> None:
        # Place prior static occupancy at (2, 1, 0) across early checks so center lane exceeds delta_i.
        context = self._make_context((5, 3, 1), obstacles=frozenset({(1, 0, 0)}))
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        blocker_dist = model.distribution(self.lattice.center((2, 1, 0)), self.lattice, self.policy)
        prior_map = {step: blocker_dist for step in range(25)}
        context.occupancy_field.inject_agent("prior_blocker", prior_map)

        planner = P3DAPlanner(PlannerConfig(horizon_step=10, minimum_goal_hold_steps=2))
        request = AgentRequest("follower", (0, 1, 0), (4, 1, 0), delta_i=0.05)
        result = planner.plan(request, model, context)

        self.assertTrue(result.success)
        self.assertIsNone(result.failure_reason)
        self.assertIsNotNone(result.trajectory)
        self.assertIsNotNone(result.risk_audit)
        assert result.risk_audit is not None
        self.assertTrue(result.risk_audit.accepted)
        assert result.trajectory is not None
        visited = {self.lattice.index_of(wp.position_m) for wp in result.trajectory.waypoints}
        self.assertIn((0, 1, 0), visited)
        self.assertIn((4, 1, 0), visited)
        self.assertNotIn((1, 0, 0), visited)
        self.assertNotIn((2, 1, 0), visited)

    def test_wall_time_limit_and_expansion_limit_termination(self) -> None:
        context = self._make_context((5, 5, 1))
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        request = AgentRequest("uav_timeout", (0, 0, 0), (4, 4, 0), delta_i=0.01)

        planner = P3DAPlanner(PlannerConfig(horizon_step=10))
        with patch("p3da.planner.time.perf_counter", side_effect=(0.0, 0.0, 0.0, 2.0, 2.0)):
            timeout_result = planner.plan(request, model, context, deadline_monotonic_s=1.0)
        self.assertFalse(timeout_result.success)
        self.assertEqual(timeout_result.failure_reason, FailureReason.WALL_TIME_LIMIT)

        capped_planner = P3DAPlanner(PlannerConfig(horizon_step=10, maximum_expansions=1))
        cap_result = capped_planner.plan(request, model, context)
        self.assertFalse(cap_result.success)
        self.assertEqual(cap_result.failure_reason, FailureReason.EXPANSION_LIMIT)

    def test_start_separation_infeasible_and_provisional_numerics_gate(self) -> None:
        context = self._make_context((4, 4, 1))
        context.reservations.reserve(
            "stationary",
            Trajectory((TimedWaypoint(0, self.lattice.center((1, 1, 0))),)),
            hold_until_step=4,
        )
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        planner = P3DAPlanner(PlannerConfig(horizon_step=6))
        sep_fail = planner.plan(AgentRequest("intruder", (1, 1, 0), (3, 3, 0), delta_i=0.01), model, context)
        self.assertFalse(sep_fail.success)
        self.assertEqual(sep_fail.failure_reason, FailureReason.START_SEPARATION)

        clean_context = self._make_context((4, 4, 1))
        provisional_model = DiagonalGaussianModel(
            (3.0, 3.0, 3.0),
            NumericalErrorCertificate.provisional(1.0e-15, "unvalidated unit cert"),
        )
        prov_res = planner.plan(
            AgentRequest("a1", (0, 0, 0), (2, 0, 0), delta_i=0.01),
            provisional_model,
            clean_context,
        )
        self.assertFalse(prov_res.success)
        self.assertEqual(prov_res.failure_reason, FailureReason.OPEN_EXHAUSTED)

        relaxed_planner = P3DAPlanner(PlannerConfig(horizon_step=6, require_validated_numerics=False))
        relaxed_res = relaxed_planner.plan(
            AgentRequest("a1", (0, 0, 0), (2, 0, 0), delta_i=0.01),
            provisional_model,
            clean_context,
        )
        self.assertTrue(relaxed_res.success)


if __name__ == "__main__":
    unittest.main()
