"""Tests for SharedOccupancyField incremental updates and candidate risk evaluation."""

from __future__ import annotations

import unittest

from p3da.occupancy import SharedOccupancyField
from p3da.probability import OccupancyDistribution


def make_distribution(masses: dict[tuple[int, int, int], float]) -> OccupancyDistribution:
    """Create a validated discrete test occupancy distribution without truncation loss."""
    return OccupancyDistribution(
        masses=masses,
        retained_mass=sum(masses.values()),
        omitted_mass_upper_bound=0.0,
        numerical_error_upper_bound=0.0,
        numerical_error_validated=True,
        risk_aggregation_validated=True,
        maximum_validated_prior_agents=10_000,
        recurrence_rounding_error_per_agent=1.0e-15,
        candidate_sum_rounding_error_per_term=1.0e-15,
        numerical_certificate_id="exact-test-distribution",
    )


def make_unvalidated_distribution(masses: dict[tuple[int, int, int], float]) -> OccupancyDistribution:
    """Create a normalized test distribution with numerical validation flags set False."""
    return OccupancyDistribution(
        masses=masses,
        retained_mass=sum(masses.values()),
        omitted_mass_upper_bound=0.0,
        numerical_error_upper_bound=0.0,
        numerical_error_validated=False,
        risk_aggregation_validated=False,
        maximum_validated_prior_agents=None,
        recurrence_rounding_error_per_agent=0.0,
        candidate_sum_rounding_error_per_term=0.0,
        numerical_certificate_id="unvalidated-test-distribution",
    )


class SharedOccupancyFieldTests(unittest.TestCase):
    """Verify lead-agent zero risk, full-support summation, and atomic injection."""

    def test_empty_field_candidate_risk_is_exactly_zero(self) -> None:
        field = SharedOccupancyField()
        candidate = make_distribution({(0, 0, 0): 0.8, (1, 0, 0): 0.2})
        estimate = field.evaluate_candidate(0, candidate)
        self.assertEqual(estimate.model_risk, 0.0)
        self.assertEqual(estimate.conservative_upper_bound, 0.0)
        self.assertTrue(estimate.numerical_error_validated)
        self.assertTrue(field.is_empty_at(0))

    def test_empty_field_keeps_zero_risk_but_propagates_invalid_certificate(self) -> None:
        field = SharedOccupancyField()
        candidate = make_unvalidated_distribution({(0, 0, 0): 1.0})
        estimate = field.evaluate_candidate(0, candidate)
        self.assertEqual(estimate.model_risk, 0.0)
        self.assertEqual(estimate.tail_overlap_upper_bound, 0.0)
        self.assertEqual(estimate.numerical_error_upper_bound, 0.0)
        self.assertEqual(estimate.conservative_upper_bound, 0.0)
        self.assertFalse(estimate.numerical_error_validated)

    def test_candidate_risk_uses_complete_support_sum(self) -> None:
        field = SharedOccupancyField()
        previous = make_distribution({(0, 0, 0): 0.2, (1, 0, 0): 0.3, (-100, 0, 0): 0.5})
        field.inject_agent("uav-1", {0: previous})

        candidate = make_distribution({(0, 0, 0): 0.4, (1, 0, 0): 0.1, (100, 0, 0): 0.5})
        estimate = field.evaluate_candidate(0, candidate)
        self.assertAlmostEqual(estimate.model_risk, 0.11, places=15)

        field.inject_agent("uav-2", {0: candidate})
        self.assertAlmostEqual(field.cell(0, (0, 0, 0)).p_co, 0.08, places=15)
        self.assertAlmostEqual(field.cell(0, (1, 0, 0)).p_co, 0.03, places=15)

    def test_duplicate_agent_is_rejected_without_partial_update(self) -> None:
        field = SharedOccupancyField()
        distribution = make_distribution({(0, 0, 0): 1.0})
        field.inject_agent("uav-1", {0: distribution})
        before = field.cell(0, (0, 0, 0))
        with self.assertRaises(ValueError):
            field.inject_agent("uav-1", {0: distribution})
        self.assertEqual(field.cell(0, (0, 0, 0)), before)

    def test_incomplete_support_without_error_certificate_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            make_distribution({(0, 0, 0): 0.1})


if __name__ == "__main__":
    unittest.main()
