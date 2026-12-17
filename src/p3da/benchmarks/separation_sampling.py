"""Common-random-number physical separation stress sampling across returned trajectories."""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Mapping
from typing import Sequence
import numpy as np
from numpy.typing import NDArray
from p3da.grid import NavigationGrid
from p3da.models import VoxelIndex




from enum import StrEnum
class ErrorProcess(StrEnum):
    INDEPENDENT_GAUSSIAN="independent_gaussian"
    TEMPORAL_AR1="temporal_ar1"
    VERTICAL_ANISOTROPIC="vertical_anisotropic"
    FINITE_STATE_CCF="finite_state_ccf"

ERROR_PROCESSES=tuple(ErrorProcess)

@dataclass(frozen=True, slots=True)
class SampledSeparationResult:
    """Monte Carlo physical separation event counts for one error process and fleet trajectory set."""

    error_process: str
    samples: int
    agents: int
    checkpoints: int
    separation_threshold_m: float
    any_violation_events: int
    violating_pair_intervals: int
    event_rate: float
    wilson_95_lower: float
    wilson_95_upper: float
    synthetic_error_model: bool = True


def nominal_checkpoints(
    paths: Mapping[str, Sequence[VoxelIndex]],
    grid: NavigationGrid,
    horizon_step: int,
) -> tuple[tuple[str, ...], NDArray[np.float64]]:
    """Pad trajectories to horizon_step and construct half-step linear midpoint checkpoints."""
    identifiers = tuple(sorted(paths))
    if not identifiers or horizon_step <= 0:
        raise ValueError("Sampling requires non-empty path mapping and positive horizon_step")
    nominal = np.empty((len(identifiers), 2 * horizon_step + 1, 3), dtype=np.float64)
    for index, agent_id in enumerate(identifiers):
        voxels = paths[agent_id]
        if not voxels or len(voxels) > horizon_step + 1:
            raise ValueError(f"Path length for {agent_id} exceeds horizon_step + 1")
        centers = np.asarray([grid.lattice.center(voxel) for voxel in voxels], dtype=np.float64)
        main = np.empty((horizon_step + 1, 3), dtype=np.float64)
        main[: len(centers)] = centers
        main[len(centers) :] = centers[-1]
        nominal[index, ::2] = main
        nominal[index, 1::2] = 0.5 * (main[:-1] + main[1:])
    return identifiers, nominal


def minimum_interval_distance_squared(
    relative_start: NDArray[np.float64],
    relative_end: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Compute exact minimum squared Euclidean distance along synchronized linear segments."""
    velocity = relative_end - relative_start
    norm_squared = np.einsum("...d,...d->...", velocity, velocity)
    numerator = -np.einsum("...d,...d->...", relative_start, velocity)
    fraction = np.zeros_like(norm_squared)
    np.divide(numerator, norm_squared, out=fraction, where=norm_squared > 0.0)
    np.clip(fraction, 0.0, 1.0, out=fraction)
    closest = relative_start + fraction[..., None] * velocity
    return np.einsum("...d,...d->...", closest, closest)


def wilson_interval(events: int, samples: int) -> tuple[float, float]:
    """Compute the 95% Wilson score interval for a fleet violation proportion."""
    if samples <= 0 or not 0 <= events <= samples:
        raise ValueError("events must satisfy 0 <= events <= samples with samples > 0")
    z = 1.959963984540054
    probability = events / samples
    denominator = 1.0 + z * z / samples
    center = (probability + z * z / (2.0 * samples)) / denominator
    radius = (
        z
        * math.sqrt(probability * (1.0 - probability) / samples + z * z / (4.0 * samples * samples))
        / denominator
    )
    return max(0.0, center - radius), min(1.0, center + radius)


def separation_rng(scenario_seed: int, process: str) -> np.random.Generator:
    """Derive the error process stream from both halves of the scenario seed."""
    process_code = ERROR_PROCESSES.index(process) + 1
    return np.random.default_rng(
        np.random.SeedSequence([scenario_seed & 0xFFFFFFFF, scenario_seed >> 32, process_code])
    )


def sample_separation(
    nominal: NDArray[np.float64],
    stddevs_m: NDArray[np.float64],
    *,
    scenario_seed: int,
    process: str,
    samples: int = 2000,
    separation_threshold_m: float = 15.0,
    sample_batch: int = 32,
) -> SampledSeparationResult:
    """Evaluate continuous-time separation violations across all pairs and checkpoint intervals."""
    if process not in ERROR_PROCESSES:
        raise ValueError(f"Unknown sampling error process: {process}")
    if nominal.ndim != 3 or nominal.shape[2] != 3 or nominal.shape[1] < 2:
        raise ValueError("nominal positions must have shape (agents, checkpoints, 3)")
    agents, checkpoints, _ = nominal.shape
    if stddevs_m.shape != (agents, 3) or np.any(stddevs_m <= 0.0):
        raise ValueError("stddevs_m must be strictly positive with shape (agents, 3)")
    if not np.isfinite(nominal).all() or not np.isfinite(stddevs_m).all():
        raise ValueError("Nominal positions and standard deviations must be finite")
    if samples <= 0 or sample_batch <= 0 or separation_threshold_m <= 0.0:
        raise ValueError("samples, sample_batch, and separation_threshold_m must be positive")
    generator = separation_rng(scenario_seed, process)
    scale = stddevs_m.copy()
    if process == "vertical_anisotropic":
        scale[:, 2] *= 5.0 / 3.0
    center = np.mean(nominal[:, 0, :], axis=0)
    inward = center - nominal[:, 0, :]
    length = np.linalg.norm(inward, axis=1)
    directions = np.zeros_like(inward)
    np.divide(inward, length[:, None], out=directions, where=length[:, None] > 0.0)
    any_events = 0
    interval_events = 0
    for offset in range(0, samples, sample_batch):
        count = min(sample_batch, samples - offset)
        errors = generator.standard_normal((count, agents, checkpoints, 3))
        if process == "temporal_ar1":
            rho = 0.9
            innovation_scale = math.sqrt(1.0 - rho * rho)
            for check in range(1, checkpoints):
                errors[:, :, check] = (
                    rho * errors[:, :, check - 1] + innovation_scale * errors[:, :, check]
                )
        errors *= scale[None, :, None, :]
        if process == "finite_state_ccf":
            draw = generator.random(count)
            sign = np.where(draw < 0.01, 1.0, np.where(draw < 0.02, -1.0, 0.0))
            errors += sign[:, None, None, None] * 8.0 * directions[None, :, None, :]
        positions = nominal[None, :, :, :] + errors
        fleet_events = np.zeros(count, dtype=np.bool_)
        for first in range(agents - 1):
            # Evaluate one leader against all subsequent agents to limit peak array allocation.
            relative = positions[:, first : first + 1] - positions[:, first + 1 :]
            distances = minimum_interval_distance_squared(relative[:, :, :-1], relative[:, :, 1:])
            violations = distances < separation_threshold_m * separation_threshold_m
            interval_events += int(np.count_nonzero(violations))
            fleet_events |= np.any(violations, axis=(1, 2))
        any_events += int(np.count_nonzero(fleet_events))
    lower, upper = wilson_interval(any_events, samples)
    return SampledSeparationResult(
        process,
        samples,
        agents,
        checkpoints,
        separation_threshold_m,
        any_events,
        interval_events,
        any_events / samples,
        lower,
        upper,
    )
