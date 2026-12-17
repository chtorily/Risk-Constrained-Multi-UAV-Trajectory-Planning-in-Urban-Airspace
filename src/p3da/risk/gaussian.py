from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import Mapping

from p3da.core._validate import require_finite_vector3
from p3da.core.lattice import VoxelBounds, VoxelLattice
from p3da.core.types import Vector3, VoxelIndex
from p3da.risk.certificate import NumericalErrorCertificate


_ROOT_TWO = math.sqrt(2.0)


_ROUNDING_ULPS = 16.0


def _validate_interval_bound(value: float, name: str) -> None:
    """Reject NaN while allowing +/-inf interval endpoints."""

    if math.isnan(value):
        raise ValueError(f"{name} cannot be NaN.")


def standard_normal_cdf(z: float) -> float:
    """Evaluate standard normal CDF via erfc to avoid negative-tail cancellation."""

    if math.isnan(z):
        raise ValueError("z cannot be NaN.")
    if z <= 0.0:
        return 0.5 * math.erfc(-z / _ROOT_TWO)
    return 1.0 - 0.5 * math.erfc(z / _ROOT_TWO)


def normal_interval_probability(lower_z: float, upper_z: float) -> float:
    """Compute P(lower_z <= Z <= upper_z) for standard normal Z without tail cancellation."""

    _validate_interval_bound(lower_z, "lower_z")
    _validate_interval_bound(upper_z, "upper_z")
    if lower_z > upper_z:
        raise ValueError("lower_z cannot exceed upper_z.")
    if lower_z == upper_z:
        return 0.0
    if lower_z == -math.inf and upper_z == math.inf:
        return 1.0

    if upper_z <= 0.0:
        probability = 0.5 * (
            math.erfc(-upper_z / _ROOT_TWO) - math.erfc(-lower_z / _ROOT_TWO)
        )
    elif lower_z >= 0.0:
        probability = 0.5 * (
            math.erfc(lower_z / _ROOT_TWO) - math.erfc(upper_z / _ROOT_TWO)
        )
    else:
        probability = 0.5 * (
            math.erf(upper_z / _ROOT_TWO) - math.erf(lower_z / _ROOT_TWO)
        )

    tolerance = _ROUNDING_ULPS * math.ulp(1.0)
    if -tolerance <= probability < 0.0:
        return 0.0
    if 1.0 < probability <= 1.0 + tolerance:
        return 1.0
    if not 0.0 <= probability <= 1.0:
        raise ArithmeticError("Normal interval probability exceeded [0, 1].")
    return probability


def gaussian_voxel_mass(
    mean_m: Vector3,
    stddev_m: Vector3,
    bounds: VoxelBounds,
) -> float:
    """Integrate independent axis-aligned 3D diagonal Gaussian density over bounds."""

    require_finite_vector3("mean_m", mean_m)
    if len(stddev_m) != 3 or not all(
        math.isfinite(value) and value > 0.0 for value in stddev_m
    ):
        raise ValueError("stddev_m must contain three finite positive standard deviations.")

    axis_probabilities = [
        normal_interval_probability(
            (lower - mean) / stddev,
            (upper - mean) / stddev,
        )
        for mean, stddev, lower, upper in zip(
            mean_m, stddev_m, bounds.lower_m, bounds.upper_m
        )
    ]
    return math.prod(axis_probabilities)


def cube_tail_mass_3d(radius_sigma: float) -> float:
    """Compute exact 3D Gaussian probability mass outside the [-r, r]^3 cube."""

    if not math.isfinite(radius_sigma) or radius_sigma < 0.0:
        raise ValueError("radius_sigma must be finite and non-negative.")
    one_axis_tail = math.erfc(radius_sigma / _ROOT_TWO)
    if one_axis_tail >= 1.0:
        return 1.0
    return -math.expm1(3.0 * math.log1p(-one_axis_tail))


@lru_cache(maxsize=128)
def truncation_radius_sigma(max_tail_mass: float) -> float:
    """Solve for truncation half-width in standard deviations matching max_tail_mass."""

    if not math.isfinite(max_tail_mass) or not 0.0 < max_tail_mass < 1.0:
        raise ValueError("max_tail_mass must lie strictly in (0, 1).")
    lower = 0.0
    upper = 12.0
    if cube_tail_mass_3d(upper) > max_tail_mass:
        raise ValueError("Requested max_tail_mass falls below IEEE-754 binary64 resolution.")
    for _ in range(80):
        middle = 0.5 * (lower + upper)
        if cube_tail_mass_3d(middle) <= max_tail_mass:
            upper = middle
        else:
            lower = middle
    return upper


@dataclass(frozen=True, slots=True)
class TruncationPolicy:
    """Finite spatial support truncation policy for sparse voxel distributions."""

    max_tail_mass: float
    max_voxels: int = 250_000

    def __post_init__(self) -> None:
        if not math.isfinite(self.max_tail_mass) or not 0.0 < self.max_tail_mass < 1.0:
            raise ValueError("max_tail_mass must lie strictly in (0, 1).")
        if self.max_voxels <= 0:
            raise ValueError("max_voxels must be a positive integer.")


@dataclass(frozen=True, slots=True)
class VoxelOccupancyDistribution:
    """Sparse voxel occupancy probabilities at a single trajectory checkpoint."""

    masses: Mapping[VoxelIndex, float]
    retained_mass: float
    omitted_mass_upper_bound: float
    numerical_error_upper_bound: float
    numerical_error_validated: bool
    risk_aggregation_validated: bool
    maximum_validated_prior_agents: int | None
    recurrence_rounding_error_per_agent: float
    candidate_sum_rounding_error_per_term: float
    numerical_certificate_id: str

    def __post_init__(self) -> None:
        copied = dict(self.masses)
        if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in copied.values()):
            raise ValueError("All voxel probabilities must be finite values in [0, 1].")
        calculated_mass = math.fsum(copied.values())
        tolerance = max(1e-15, self.numerical_error_upper_bound)
        if abs(calculated_mass - self.retained_mass) > tolerance:
            raise ValueError("retained_mass disagrees with the sum of voxel masses.")
        if not 0.0 <= self.retained_mass <= 1.0 + tolerance:
            raise ValueError("retained_mass exceeds valid probability bounds.")
        if not 0.0 <= self.omitted_mass_upper_bound <= 1.0:
            raise ValueError("omitted_mass_upper_bound must lie in [0, 1].")
        if not math.isfinite(self.numerical_error_upper_bound) or self.numerical_error_upper_bound < 0.0:
            raise ValueError("numerical_error_upper_bound must be finite and non-negative.")
        if not isinstance(self.numerical_error_validated, bool):
            raise TypeError("numerical_error_validated must be a boolean.")
        if not isinstance(self.risk_aggregation_validated, bool):
            raise TypeError("risk_aggregation_validated must be a boolean.")
        if self.risk_aggregation_validated:
            if self.maximum_validated_prior_agents is None or self.maximum_validated_prior_agents <= 0:
                raise ValueError("Validated aggregation requires positive maximum_validated_prior_agents.")
            if any(
                not math.isfinite(value) or value <= 0.0
                for value in (
                    self.recurrence_rounding_error_per_agent,
                    self.candidate_sum_rounding_error_per_term,
                )
            ):
                raise ValueError("Validated aggregation requires positive finite rounding bounds.")
        if not self.numerical_certificate_id.strip():
            raise ValueError("numerical_certificate_id must be non-empty.")
        coverage = (
            self.retained_mass
            + self.omitted_mass_upper_bound
            + self.numerical_error_upper_bound
        )
        if coverage < 1.0 - tolerance:
            raise ValueError("Support distribution plus error bounds fail to cover unit total mass.")
        object.__setattr__(self, "masses", MappingProxyType(copied))


@dataclass(frozen=True, slots=True)
class DiagonalGaussianModel:
    """Axis-aligned 3D diagonal Gaussian position-error model."""

    stddev_m: Vector3
    numerical_error_certificate: NumericalErrorCertificate

    def __post_init__(self) -> None:
        if len(self.stddev_m) != 3 or not all(
            math.isfinite(value) and value > 0.0 for value in self.stddev_m
        ):
            raise ValueError("stddev_m must contain three finite positive numbers.")
        if not isinstance(self.numerical_error_certificate, NumericalErrorCertificate):
            raise TypeError("numerical_error_certificate must be a NumericalErrorCertificate.")

    def voxel_mass(
        self,
        mean_m: Vector3,
        voxel: VoxelIndex,
        lattice: VoxelLattice,
    ) -> float:
        """Compute probability mass within the indexed voxel centered at mean_m."""

        return gaussian_voxel_mass(mean_m, self.stddev_m, lattice.bounds(voxel))

    def voxel_distribution(
        self,
        mean_m: Vector3,
        lattice: VoxelLattice,
        support_policy: TruncationPolicy,
    ) -> VoxelOccupancyDistribution:
        """Return an immutable truncated voxel occupancy distribution for mean_m."""

        require_finite_vector3("mean_m", mean_m)
        canonical_mean = (
            float(mean_m[0]),
            float(mean_m[1]),
            float(mean_m[2]),
        )
        return self._cached_distribution(canonical_mean, lattice, support_policy)

    @lru_cache(maxsize=65_536)
    def _cached_distribution(
        self,
        mean_m: Vector3,
        lattice: VoxelLattice,
        support_policy: TruncationPolicy,
    ) -> VoxelOccupancyDistribution:
        """Integrate and memoize sparse finite voxel support around mean_m."""

        radius_sigma = truncation_radius_sigma(support_policy.max_tail_mass)
        lower_position = tuple(
            mean - radius_sigma * stddev for mean, stddev in zip(mean_m, self.stddev_m)
        )
        upper_position = tuple(
            mean + radius_sigma * stddev for mean, stddev in zip(mean_m, self.stddev_m)
        )
        lower_index = lattice.voxel_index_at(
            (lower_position[0], lower_position[1], lower_position[2])
        )
        upper_inside = tuple(
            math.nextafter(value, -math.inf) for value in upper_position
        )
        upper_index = lattice.voxel_index_at(
            (upper_inside[0], upper_inside[1], upper_inside[2])
        )

        counts = tuple(upper - lower + 1 for lower, upper in zip(lower_index, upper_index))
        voxel_count = counts[0] * counts[1] * counts[2]
        if voxel_count > support_policy.max_voxels:
            raise ValueError(
                f"Support window requires {voxel_count} voxels, exceeding max_voxels={support_policy.max_voxels}."
            )

        masses: dict[VoxelIndex, float] = {}
        for x in range(lower_index[0], upper_index[0] + 1):
            for y in range(lower_index[1], upper_index[1] + 1):
                for z in range(lower_index[2], upper_index[2] + 1):
                    index = (x, y, z)
                    mass = self.voxel_mass(mean_m, index, lattice)
                    if mass > 0.0:
                        masses[index] = mass

        retained_mass = math.fsum(masses.values())
        configuration_validated = self.numerical_error_certificate.covers_distribution(
            self.stddev_m,
            mean_m,
            lattice,
            radius_sigma,
            voxel_count,
        )
        numerical_error = (
            voxel_count * self.numerical_error_certificate.absolute_voxel_mass_error_bound
        )
        if retained_mass > 1.0 + max(1e-15, numerical_error):
            raise ArithmeticError("Discrete support mass exceeded 1.")
        return VoxelOccupancyDistribution(
            masses=masses,
            retained_mass=retained_mass,
            omitted_mass_upper_bound=cube_tail_mass_3d(radius_sigma),
            numerical_error_upper_bound=numerical_error,
            numerical_error_validated=configuration_validated,
            risk_aggregation_validated=(
                configuration_validated
                and self.numerical_error_certificate.risk_aggregation_validated
            ),
            maximum_validated_prior_agents=(
                self.numerical_error_certificate.maximum_prior_agents
            ),
            recurrence_rounding_error_per_agent=(
                self.numerical_error_certificate.recurrence_rounding_error_per_agent
            ),
            candidate_sum_rounding_error_per_term=(
                self.numerical_error_certificate.candidate_sum_rounding_error_per_term
            ),
            numerical_certificate_id=self.numerical_error_certificate.certificate_id,
        )

    distribution = voxel_distribution


OccupancyDistribution = VoxelOccupancyDistribution
SupportPolicy = TruncationPolicy
_radius_for_tail_budget = truncation_radius_sigma
_three_dimensional_tail_mass = cube_tail_mass_3d
