"""Regression tests for continuous-time synchronous pairwise separation checks."""

from __future__ import annotations

import unittest

from p3da.geometry import (
    SeparationConstraint,
    _minimum_synchronous_distance_unchecked,
    minimum_synchronous_separation,
)


class ContinuousSeparationTests(unittest.TestCase):
    """Verify crossing, edge-swap, boundary acceptance, and fast-path consistency."""

    def test_mid_segment_crossing_is_detected(self) -> None:
        separation = minimum_synchronous_separation(
            (-10.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, -10.0, 0.0),
            (0.0, 10.0, 0.0),
        )
        self.assertAlmostEqual(separation.minimum_distance_m, 0.0)
        self.assertAlmostEqual(separation.time_fraction, 0.5)
        self.assertFalse(SeparationConstraint(15.0).accepts(separation))

    def test_edge_swap_is_detected(self) -> None:
        separation = minimum_synchronous_separation(
            (0.0, 0.0, 0.0),
            (20.0, 0.0, 0.0),
            (20.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
        )
        self.assertAlmostEqual(separation.minimum_distance_m, 0.0)
        self.assertAlmostEqual(separation.time_fraction, 0.5)

    def test_exact_threshold_is_accepted(self) -> None:
        separation = minimum_synchronous_separation(
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 15.0, 0.0),
            (10.0, 15.0, 0.0),
        )
        self.assertTrue(SeparationConstraint(15.0).accepts(separation))

    def test_value_below_threshold_is_not_hidden_by_tolerance(self) -> None:
        separation = minimum_synchronous_separation(
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 14.999, 0.0),
            (10.0, 14.999, 0.0),
        )
        self.assertFalse(SeparationConstraint(15.0).accepts(separation))

    def test_optional_margin_is_conservative(self) -> None:
        separation = minimum_synchronous_separation(
            (0.0, 0.0, 0.0),
            (10.0, 0.0, 0.0),
            (0.0, 15.0005, 0.0),
            (10.0, 15.0005, 0.0),
        )
        self.assertFalse(SeparationConstraint(15.0, safety_margin_m=0.001).accepts(separation))

    def test_prevalidated_fast_distance_matches_full_audit(self) -> None:
        cases = (
            ((-10.0, 0.0, 0.0), (10.0, 0.0, 0.0), (0.0, -10.0, 0.0), (0.0, 10.0, 0.0)),
            ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
            ((0.0, 0.0, 0.0), (20.0, 0.0, 0.0), (0.0, 20.0, 0.0), (20.0, 20.0, 0.0)),
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (20.0, 20.0, 0.0), (20.0, 0.0, 0.0)),
        )
        for first_start, first_end, second_start, second_end in cases:
            with self.subTest(case=(first_start, first_end, second_start, second_end)):
                full = minimum_synchronous_separation(
                    first_start, first_end, second_start, second_end
                )
                fast = _minimum_synchronous_distance_unchecked(
                    first_start, first_end, second_start, second_end
                )
                self.assertEqual(fast, full.minimum_distance_m)


if __name__ == "__main__":
    unittest.main()
