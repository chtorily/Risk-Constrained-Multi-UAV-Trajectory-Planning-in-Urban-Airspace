"""Tests for diagonal-Gaussian voxel mass accuracy and finite support truncation."""

from __future__ import annotations

import math
import unittest

from p3da.models import VoxelBounds, VoxelLattice
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    SupportPolicy,
    gaussian_voxel_mass,
    normal_interval_probability,
    standard_normal_cdf,
)


class NormalIntervalProbabilityTests(unittest.TestCase):
    """Tests verifying cancellation-free standard normal CDF and interval calculations."""

    def test_standard_normal_cdf_symmetry_and_far_tail_stability(self) -> None:
        self.assertAlmostEqual(standard_normal_cdf(0.0), 0.5, places=15)
        self.assertAlmostEqual(standard_normal_cdf(-2.0) + standard_normal_cdf(2.0), 1.0, places=15)
        far_tail = standard_normal_cdf(-12.0)
        self.assertGreater(far_tail, 0.0)
        self.assertLess(far_tail, 1.0e-30)

    def test_normal_interval_probability_handles_positive_and_negative_tails(self) -> None:
        self.assertAlmostEqual(normal_interval_probability(-1.0, 1.0), 0.6826894921370859, places=14)
        right_tail = normal_interval_probability(8.0, 9.0)
        left_tail = normal_interval_probability(-9.0, -8.0)
        self.assertGreater(right_tail, 0.0)
        self.assertAlmostEqual(right_tail, left_tail, places=20)


class GaussianVoxelMassTests(unittest.TestCase):
    """Tests verifying 3D voxel mass partitions and SupportPolicy truncation bounds."""

    def test_axis_aligned_voxel_masses_partition_probability_close_to_one(self) -> None:
        bounds = VoxelBounds(lower_m=(0.0, 0.0, 0.0), upper_m=(20.0, 20.0, 20.0))
        centered = gaussian_voxel_mass((10.0, 10.0, 10.0), (5.0, 5.0, 5.0), bounds)
        expected_1d = normal_interval_probability(-2.0, 2.0)
        self.assertAlmostEqual(centered, expected_1d**3, places=14)

    def test_diagonal_gaussian_model_respects_tail_budget_and_voxels_cap(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        cert = NumericalErrorCertificate.provisional(1.0e-15, "probability unit test")
        model = DiagonalGaussianModel(stddev_m=(5.0, 5.0, 5.0), numerical_error_certificate=cert)
        policy = SupportPolicy(max_tail_mass=1.0e-8, max_voxels=27000)

        distribution = model.distribution((10.0, 10.0, 10.0), lattice, policy)
        self.assertLessEqual(distribution.omitted_mass_upper_bound, policy.max_tail_mass)
        self.assertAlmostEqual(
            distribution.retained_mass + distribution.omitted_mass_upper_bound,
            1.0,
            delta=1.0e-7,
        )
        self.assertTrue(all(0.0 <= mass <= 1.0 for mass in distribution.masses.values()))
        self.assertLessEqual(len(distribution.masses), policy.max_voxels)
        self.assertTrue(math.isfinite(distribution.numerical_error_upper_bound))
        self.assertFalse(distribution.numerical_error_validated)


if __name__ == "__main__":
    unittest.main()
