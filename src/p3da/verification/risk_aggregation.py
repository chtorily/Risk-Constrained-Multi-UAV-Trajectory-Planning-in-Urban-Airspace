"""Validate exact Q0/Q1/p_co recurrence and candidate risk summation against 100-digit mpmath."""

from __future__ import annotations
import argparse
import itertools
import math
from pathlib import Path
import random
import mpmath as mp
from p3da.conflict import occupancy_moments
from p3da.occupancy import SharedOccupancyField
from p3da.probability import OccupancyDistribution




def reference_moments(probabilities: list[float]) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Evaluate exact Q0, Q1, and p_co states using 100-digit decimal precision."""
    q0 = mp.mpf(1)
    q1 = mp.mpf(0)
    p_co = mp.mpf(0)
    for probability in probabilities:
        value = mp.mpf(str(probability))
        old_q0, old_q1 = q0, q1
        q0 = old_q0 * (1 - value)
        q1 = old_q1 * (1 - value) + old_q0 * value
        p_co = p_co + old_q1 * value
    return q0, q1, p_co


def probability_sequences(maximum_agents: int) -> tuple[list[float], ...]:
    """Generate deterministic boundary and random stress probability sequences."""
    sequences: list[list[float]] = [
        [],
        [0.0],
        [1.0],
        [0.3, 0.4],
        [0.1, 0.1, 0.1],
        [1.0e-12] * maximum_agents,
        [1.0 - 1.0e-12] * 100,
        [0.0, 1.0] * 250,
    ]
    generator = random.Random(20260722)
    for length in (2, 5, 10, 50, 100, maximum_agents):
        for _ in range(50):
            sequences.append([generator.random() for _ in range(length)])
    return tuple(sequences)


def brute_force_moments(probabilities: list[float]) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
    """Enumerate all 2^n Bernoulli outcomes to compute exact zero/one/multi occupancy probabilities."""
    totals = [mp.mpf(0), mp.mpf(0), mp.mpf(0)]
    values = [mp.mpf(value) for value in probabilities]
    for state in itertools.product((0, 1), repeat=len(values)):
        mass = mp.mpf(1)
        occupied = 0
        for indicator, probability in zip(state, values):
            mass *= probability if indicator else (1 - probability)
            occupied += indicator
        totals[min(occupied, 2)] += mass
    return totals[0], totals[1], totals[2]


def validate_bruteforce() -> tuple[float, int]:
    """Verify recurrence against 2^n brute-force enumeration up to n=12 agents."""
    generator = random.Random(20260724)
    maximum_error = 0.0
    comparisons = 0
    for length in range(0, 13):
        for _ in range(8):
            probabilities = [generator.random() for _ in range(length)]
            actual = occupancy_moments(probabilities)
            reference = brute_force_moments(probabilities)
            for actual_value, reference_value in zip(
                (actual.q0, actual.q1, actual.p_co),
                reference,
            ):
                maximum_error = max(
                    maximum_error,
                    float(abs(mp.mpf(actual_value) - reference_value)),
                )
                comparisons += 1
    return maximum_error, comparisons


def exact_distribution(masses: dict[tuple[int, int, int], float]) -> OccupancyDistribution:
    """Construct a synthetic normalized OccupancyDistribution for field consistency tests."""
    return OccupancyDistribution(
        masses=masses,
        retained_mass=math.fsum(masses.values()),
        omitted_mass_upper_bound=0.0,
        numerical_error_upper_bound=0.0,
        numerical_error_validated=True,
        risk_aggregation_validated=True,
        maximum_validated_prior_agents=500,
        recurrence_rounding_error_per_agent=64.0 * math.ulp(1.0) / 2.0,
        candidate_sum_rounding_error_per_term=16.0 * math.ulp(1.0) / 2.0,
        numerical_certificate_id="e1-online-offline-reference",
    )


def validate_online_offline() -> tuple[float, int]:
    """Compare incremental SharedOccupancyField updates against offline voxel recomputation."""
    generator = random.Random(20260725)
    field = SharedOccupancyField()
    records: list[dict[tuple[int, int, int], float]] = []
    voxels = [(index, 0, 0) for index in range(20)]
    for agent_index in range(10):
        raw = [generator.random() for _ in voxels]
        total = math.fsum(raw)
        masses = {voxel: value / total for voxel, value in zip(voxels, raw)}
        records.append(masses)
        field.inject_agent(f"audit-{agent_index}", {0: exact_distribution(masses)})
    maximum_error = 0.0
    comparisons = 0
    for voxel in voxels:
        offline = occupancy_moments(record[voxel] for record in records)
        online = field.cell(0, voxel)
        for online_value, offline_value in zip(
            (online.q0, online.q1, online.p_co),
            (offline.q0, offline.q1, offline.p_co),
        ):
            maximum_error = max(maximum_error, abs(online_value - offline_value))
            comparisons += 1
    return maximum_error, comparisons


def validate_recurrence(maximum_agents: int) -> tuple[float, int]:
    """Return maximum absolute recurrence error and comparison count up to maximum_agents."""
    maximum_error = 0.0
    comparisons = 0
    for probabilities in probability_sequences(maximum_agents):
        actual = occupancy_moments(probabilities)
        reference = reference_moments(probabilities)
        for actual_value, reference_value in zip(
            (actual.q0, actual.q1, actual.p_co),
            reference,
        ):
            maximum_error = max(
                maximum_error,
                float(abs(mp.mpf(actual_value) - reference_value)),
            )
            comparisons += 1
    return maximum_error, comparisons


def validate_candidate_sum(maximum_terms: int) -> tuple[float, int]:
    """Validate candidate support summation using math.fsum against 100-digit mpmath."""
    generator = random.Random(20260723)
    maximum_error = 0.0
    comparisons = 0
    lengths = (1, 2, 10, 100, 1_000, 10_000, maximum_terms)
    for length in lengths:
        repetitions = 1 if length > 50_000 else 10
        for _ in range(repetitions):
            raw = [generator.random() for _ in range(length)]
            total = math.fsum(raw)
            candidate = [value / total for value in raw]
            occupied = [generator.random() for _ in range(length)]
            actual = math.fsum(
                probability * previous for probability, previous in zip(candidate, occupied)
            )
            reference = mp.fsum(
                mp.mpf(str(probability)) * mp.mpf(str(previous))
                for probability, previous in zip(candidate, occupied)
            )
            maximum_error = max(
                maximum_error,
                float(abs(mp.mpf(actual) - reference)),
            )
            comparisons += 1
    return maximum_error, comparisons
