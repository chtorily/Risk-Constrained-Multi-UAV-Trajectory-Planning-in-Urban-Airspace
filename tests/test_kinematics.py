"""Tests for discrete action speed, climb, descent, and acceleration checks."""

from __future__ import annotations

import unittest

from p3da.kinematics import KinematicLimits, check_action_kinematics


class KinematicConstraintTests(unittest.TestCase):
    """Verify hover rules and speed, climb, descent, and acceleration bounds."""

    def setUp(self) -> None:
        self.limits = KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=5.0,
            maximum_climb_rate_mps=3.0,
            allow_hover=True,
        )

    def test_hover_is_allowed_for_multirotor(self) -> None:
        audit = check_action_kinematics(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            1.0,
            self.limits,
            previous_velocity_mps=(0.0, 0.0, 0.0),
        )
        self.assertTrue(audit.accepted)

    def test_speed_and_climb_violations_are_named(self) -> None:
        audit = check_action_kinematics(
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 12.0),
            1.0,
            self.limits,
        )
        self.assertFalse(audit.accepted)
        self.assertIn("maximum_speed_exceeded", audit.failure_reasons)
        self.assertIn("maximum_climb_rate_exceeded", audit.failure_reasons)

    def test_acceleration_uses_previous_action_velocity(self) -> None:
        audit = check_action_kinematics(
            (0.0, 0.0, 0.0),
            (5.0, 0.0, 0.0),
            1.0,
            self.limits,
            previous_velocity_mps=(-5.0, 0.0, 0.0),
        )
        self.assertFalse(audit.accepted)
        self.assertEqual(audit.failure_reasons, ("maximum_acceleration_exceeded",))

    def test_descent_limit_can_differ_from_climb_limit(self) -> None:
        limits = KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=20.0,
            maximum_climb_rate_mps=3.0,
            maximum_descent_rate_mps=6.0,
        )
        audit = check_action_kinematics(
            (0.0, 0.0, 10.0),
            (0.0, 0.0, 5.0),
            1.0,
            limits,
        )
        self.assertTrue(audit.accepted)


if __name__ == "__main__":
    unittest.main()
