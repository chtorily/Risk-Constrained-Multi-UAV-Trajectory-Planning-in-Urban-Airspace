"""Tests for sequential fleet risk budgets, path risk audits, and pairwise audits."""

from __future__ import annotations

import math
import unittest

from p3da.models import VoxelLattice
from p3da.occupancy import RiskEstimate
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    OccupancyDistribution,
    SupportPolicy,
)
from p3da.risk import (
    FleetRiskBudget,
    RiskBudget,
    audit_fleet_risk,
    audit_pairwise_fleet_risk,
    audit_path_risk,
    support_tail_mass_for_uniform_fleet_budget,
)


class RiskAuditTests(unittest.TestCase):
    """Tests verifying budget conservation, error-fraction rules, and pairwise closure."""

    def test_path_risk_audit_enforces_local_budget_and_tail_error_fraction(self) -> None:
        budget = RiskBudget(delta_i=0.01, max_checks=4, delta_fleet=0.05, fleet_weight=0.2)
        self.assertAlmostEqual(budget.local_limit, 0.0025, places=15)

        accepted_estimates = tuple(
            RiskEstimate(
                model_risk=0.001,
                tail_overlap_upper_bound=1.0e-7,
                numerical_error_upper_bound=1.0e-12,
                conservative_upper_bound=0.001 + 1.0e-7 + 1.0e-12,
                numerical_error_validated=True,
            )
            for _ in range(3)
        )
        audit = audit_path_risk(accepted_estimates, budget)
        self.assertTrue(audit.accepted)
        self.assertLess(audit.sum_conservative_upper_bound, budget.delta_i)
        self.assertAlmostEqual(audit.maximum_local_budget_utilization, (0.001 + 1.0e-7 + 1.0e-12) / 0.0025, places=12)

        unvalidated = (
            RiskEstimate(
                model_risk=0.001,
                tail_overlap_upper_bound=1.0e-7,
                numerical_error_upper_bound=1.0e-12,
                conservative_upper_bound=0.001 + 1.0e-7 + 1.0e-12,
                numerical_error_validated=False,
            ),
        )
        rejected_unvalidated = audit_path_risk(unvalidated, budget, require_validated_numerics=True)
        self.assertFalse(rejected_unvalidated.accepted)
        self.assertIn("numerical_error_not_validated", rejected_unvalidated.failure_reasons)

        too_many = tuple(accepted_estimates[0] for _ in range(5))
        rejected_checks = audit_path_risk(too_many, budget)
        self.assertFalse(rejected_checks.accepted)
        self.assertIn("actual_checks_exceed_B_i", rejected_checks.failure_reasons)

    def test_fleet_uniform_budget_and_tail_mass_scaling_close(self) -> None:
        tail_mass = support_tail_mass_for_uniform_fleet_budget(
            delta_fleet=0.01,
            agent_count=10,
            max_checks=20,
        )
        self.assertGreater(tail_mass, 0.0)
        self.assertLessEqual(tail_mass, 1.0e-8)

        fleet_budget = FleetRiskBudget.uniform(0.01, ("a0", "a1", "a2"))
        self.assertAlmostEqual(fleet_budget.allocated_risk("a0"), 0.0, places=15)
        self.assertAlmostEqual(fleet_budget.allocated_risk("a1"), 0.005, places=15)
        self.assertAlmostEqual(fleet_budget.allocated_risk("a2"), 0.005, places=15)

        empty_first = audit_path_risk(
            (RiskEstimate(0.0, 0.0, 0.0, 0.0, True),),
            fleet_budget.path_budget("a0", 2),
        )
        second = audit_path_risk(
            (RiskEstimate(0.001, 1.0e-9, 1.0e-13, 0.001 + 1.0e-9 + 1.0e-13, True),),
            fleet_budget.path_budget("a1", 2),
        )
        third = audit_path_risk(
            (RiskEstimate(0.002, 1.0e-9, 1.0e-13, 0.002 + 1.0e-9 + 1.0e-13, True),),
            fleet_budget.path_budget("a2", 2),
        )
        fleet_audit = audit_fleet_risk({"a0": empty_first, "a1": second, "a2": third}, fleet_budget)
        self.assertTrue(fleet_audit.accepted)
        self.assertLessEqual(fleet_audit.union_bound, fleet_audit.sum_conservative_upper_bound)

    def test_pairwise_fleet_risk_audit_counts_common_checks(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        model = DiagonalGaussianModel(
            stddev_m=(5.0, 5.0, 5.0),
            numerical_error_certificate=NumericalErrorCertificate.provisional(
                upper_bound=1.0e-15,
                rationale="pairwise unit test",
            ),
        )
        policy = SupportPolicy(max_tail_mass=1.0e-8, max_voxels=10000)
        d0: dict[int, OccupancyDistribution] = {
            0: model.distribution((10.0, 10.0, 10.0), lattice, policy),
            1: model.distribution((10.0, 10.0, 10.0), lattice, policy),
        }
        d1: dict[int, OccupancyDistribution] = {
            0: model.distribution((10.0, 10.0, 10.0), lattice, policy),
            1: model.distribution((70.0, 10.0, 10.0), lattice, policy),
        }
        pairwise = audit_pairwise_fleet_risk({"u0": d0, "u1": d1})
        self.assertEqual(len(pairwise.entries), 1)
        self.assertEqual(pairwise.entries[0].common_check_count, 2)
        self.assertGreater(pairwise.model_union_bound, 0.0)
        self.assertTrue(math.isfinite(pairwise.conservative_union_bound))


if __name__ == "__main__":
    unittest.main()
