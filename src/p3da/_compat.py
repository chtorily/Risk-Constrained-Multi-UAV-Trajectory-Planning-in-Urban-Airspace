from __future__ import annotations

from typing import Iterable, Mapping

from p3da.core.lattice import VoxelBounds
from p3da.core.types import Vector3
from p3da.mapf.types import CBSMetrics as CBSMetrics, CBSResult as CBSResult
from p3da.risk.co_occupancy import co_occupancy_probability
from p3da.risk.gaussian import gaussian_voxel_mass


def conflict_prob(probabilities: Iterable[float]) -> float:
    """Legacy alias for co_occupancy_probability."""

    return co_occupancy_probability(probabilities)


def voxel_probability(
    mu: Vector3,
    sigma: float | Vector3,
    bounds: Mapping[str, tuple[float, float]],
    lut: object | None = None,
) -> float:
    """Compute Gaussian probability inside voxel bounds (lut argument unused)."""

    del lut
    stddev = (sigma, sigma, sigma) if isinstance(sigma, (int, float)) else sigma
    voxel_bounds = VoxelBounds(
        lower_m=(bounds["x"][0], bounds["y"][0], bounds["z"][0]),
        upper_m=(bounds["x"][1], bounds["y"][1], bounds["z"][1]),
    )
    return gaussian_voxel_mass(
        mu,
        (float(stddev[0]), float(stddev[1]), float(stddev[2])),
        voxel_bounds,
    )
