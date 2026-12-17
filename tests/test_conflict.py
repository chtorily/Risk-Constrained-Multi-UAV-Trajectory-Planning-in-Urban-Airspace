"""Tests for direct Q0/Q1/p_co occupancy recurrence and numerical stability."""

from __future__ import annotations

import unittest

from p3da.conflict import (
    CoOccupancyMoments,
    co_occupancy_probability,
    occupancy_moments,
)


class ConflictRecurrenceTests(unittest.TestCase):
    """Verify exact occupancy probabilities and low-probability numerical stability."""

    def test_reference_vectors(self) -> None:
        references = (
            ([], (1.0, 0.0, 0.0)),
            ([0.3], (0.7, 0.3, 0.0)),
            ([0.3, 0.4], (0.42, 0.46, 0.12)),
            ([0.1, 0.1, 0.1], (0.729, 0.243, 0.028)),
            ([1.0, 1.0], (0.0, 0.0, 1.0)),
        )
        for probabilities, expected in references:
            with self.subTest(probabilities=probabilities):
                moments = occupancy_moments(probabilities)
                self.assertAlmostEqual(moments.q0, expected[0], places=15)
                self.assertAlmostEqual(moments.q1, expected[1], places=15)
                self.assertAlmostEqual(moments.p_co, expected[2], places=15)

    def test_first_uav_is_exactly_zero(self) -> None:
        self.assertEqual(co_occupancy_probability([0.734]), 0.0)

    def test_many_tiny_probabilities_remain_positive(self) -> None:
        actual = co_occupancy_probability([1e-12] * 1000)
        expected_first_order = 4.995e-19
        self.assertGreater(actual, 0.0)
        self.assertAlmostEqual(actual / expected_first_order, 1.0, places=8)

    def test_invalid_probability_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            co_occupancy_probability([1.1])
        with self.assertRaises(ValueError):
            co_occupancy_probability([-0.1])

    def test_explicit_initializer_is_stable_under_repeated_construction(self) -> None:
        """Repeatedly instantiating CoOccupancyMoments keeps exact initial tuple state."""
        for _ in range(100_000):
            moments = CoOccupancyMoments()
        self.assertEqual((moments.q0, moments.q1, moments.p_co), (1.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
