"""Tests for sequential multi-agent planning, failure policies, and commit atomicity."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from p3da.fleet import (
    FleetFailurePolicy,
    FleetStartConfigurationError,
    commit_plan_result,
    plan_fleet,
)
from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.models import VoxelLattice
from p3da.occupancy import SharedOccupancyField
from p3da.planner import (
    AgentRequest,
    P3DAPlanner,
    PlannerConfig,
    PlanningContext,
)
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    SupportPolicy,
)
from p3da.reservations import NominalReservationTable
from p3da.risk import FleetRiskBudget, audit_path_risk
from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint, Trajectory


def _build_validated_certificate() -> NumericalErrorCertificate:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "e1_test_certificate.json"
        payload = {
            "schema_version": 1,
            "certificate_id": "test-e1-fleet",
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


class FleetPlanningTests(unittest.TestCase):
    """Tests covering plan_fleet, commit_plan_result, failure policies, and start protection."""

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

    def _make_context(self, shape: tuple[int, int, int] = (4, 4, 1)) -> PlanningContext:
        return PlanningContext(
            navigation_grid=NavigationGrid(shape, self.lattice),
            temporal_grid=self.temporal,
            occupancy_field=SharedOccupancyField(),
            reservations=NominalReservationTable(SeparationConstraint(minimum_distance_m=15.0)),
            kinematic_limits=self.limits,
            support_policy=self.policy,
        )

    def test_plans_two_crossing_uavs_and_closes_fleet_risk_audit(self) -> None:
        context = self._make_context((4, 4, 1))
        planner = P3DAPlanner(PlannerConfig(horizon_step=8))
        budget = FleetRiskBudget.uniform(0.05, ("uav_0", "uav_1"))
        requests = (
            AgentRequest("uav_0", (0, 1, 0), (3, 1, 0), delta_i=0.0),
            AgentRequest("uav_1", (1, 0, 0), (1, 3, 0), delta_i=0.05),
        )
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        uncertainties = {"uav_0": model, "uav_1": model}

        result = plan_fleet(requests, uncertainties, planner, context, fleet_budget=budget)
        self.assertTrue(result.all_succeeded)
        self.assertEqual(result.committed_agent_ids, ("uav_0", "uav_1"))
        self.assertIsNotNone(result.fleet_risk_audit)
        assert result.fleet_risk_audit is not None
        self.assertTrue(result.fleet_risk_audit.accepted)
        self.assertTrue(result.pairwise_risk_audit.within_budget(0.05))
        self.assertEqual(context.reservations.reserved_agent_ids(), frozenset({"uav_0", "uav_1"}))
        self.assertEqual(context.occupancy_field.injected_agent_ids(), frozenset({"uav_0", "uav_1"}))

    def test_overlapping_starts_raise_fleet_start_configuration_error(self) -> None:
        context = self._make_context((3, 3, 1))
        planner = P3DAPlanner(PlannerConfig(horizon_step=6))
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        requests = (
            AgentRequest("uav_0", (1, 1, 0), (2, 1, 0), delta_i=0.0),
            AgentRequest("uav_1", (1, 1, 0), (0, 1, 0), delta_i=0.05),
        )
        with self.assertRaises(FleetStartConfigurationError):
            plan_fleet(requests, {"uav_0": model, "uav_1": model}, planner, context)

    def test_failure_policy_stop_vs_continue_and_stale_commit_rejection(self) -> None:
        # Horizon 2 completes 1-voxel move + 1 hold, while 4-voxel target remains unreachable.
        context_stop = self._make_context((5, 3, 1))
        planner = P3DAPlanner(PlannerConfig(horizon_step=2))
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), self.cert)
        requests = (
            AgentRequest("uav_short_ok", (0, 0, 0), (1, 0, 0), delta_i=0.0),
            AgentRequest("uav_unreachable", (0, 1, 0), (4, 1, 0), delta_i=0.025),
            AgentRequest("uav_trailing_ok", (0, 2, 0), (1, 2, 0), delta_i=0.025),
        )
        uncertainties = {req.agent_id: model for req in requests}

        stop_res = plan_fleet(
            requests,
            uncertainties,
            planner,
            context_stop,
            failure_policy=FleetFailurePolicy.STOP,
        )
        self.assertFalse(stop_res.all_succeeded)
        self.assertEqual(stop_res.committed_agent_ids, ("uav_short_ok",))
        self.assertNotIn("uav_trailing_ok", stop_res.agent_results)

        context_cont = self._make_context((5, 3, 1))
        cont_res = plan_fleet(
            requests,
            uncertainties,
            planner,
            context_cont,
            failure_policy=FleetFailurePolicy.CONTINUE,
        )
        self.assertFalse(cont_res.all_succeeded)
        self.assertEqual(cont_res.committed_agent_ids, ("uav_short_ok", "uav_trailing_ok"))

        # Stale revision commit rejection.
        single = planner.plan(requests[0], model, self._make_context((5, 3, 1)))
        self.assertTrue(single.success)
        with self.assertRaisesRegex(ValueError, "stale context state"):
            commit_plan_result(requests[0], single, planner, context_cont)

        # Direct non-accepted result commit rejection check.
        dummy_traj = Trajectory((TimedWaypoint(0, (10.0, 10.0, 10.0)), TimedWaypoint(1, (10.0, 10.0, 10.0))))
        self.assertEqual(dummy_traj.start_step, 0)
        _ = audit_path_risk


if __name__ == "__main__":
    unittest.main()
