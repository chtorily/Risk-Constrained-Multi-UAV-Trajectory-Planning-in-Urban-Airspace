"""Single-request false-claim conditions and exact rational deposit-mechanism utilities."""

from __future__ import annotations
from dataclasses import dataclass
from dataclasses import replace
from fractions import Fraction
import math
from pathlib import Path
from typing import Literal
from p3da.benchmarks.queue_policy import PolicyName
from p3da.benchmarks.queue_policy import PolicyRequestOutcome
from p3da.benchmarks.queue_policy import PolicyScenario
from p3da.benchmarks.queue_policy import reorder_scenario
from p3da.benchmarks.queue_policy import build_policy_scenarios
from p3da.benchmarks.scenarios import FleetScenario




EXPERIMENT_SEED = 2026101306


AGENT_COUNT = 50


NORMALIZED_SERVICE_VALUES: tuple[Fraction, ...] = (Fraction(2), Fraction(4), Fraction(8))


NORMALIZED_DISTANCE_WEIGHTS: tuple[Fraction, ...] = (Fraction(0), Fraction(1, 4), Fraction(1))


NORMALIZED_AUDIT_PROBABILITIES: tuple[Fraction, ...] = (
    Fraction(0),
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(3, 4),
    Fraction(1),
)


NORMALIZED_DEPOSITS: tuple[Fraction, ...] = (
    Fraction(0),
    Fraction(1, 10),
    Fraction(1, 4),
    Fraction(1, 2),
    Fraction(1),
    Fraction(2),
    Fraction(4),
    Fraction(8),
)


BASE_NORMALIZED_CLAIM_COST = Fraction(0)


NORMALIZED_CLAIM_COST_SENSITIVITY: tuple[Fraction, ...] = (Fraction(1, 20), Fraction(1, 10))


NORMALIZED_CLAIM_COSTS: tuple[Fraction, ...] = (
    BASE_NORMALIZED_CLAIM_COST,
    *NORMALIZED_CLAIM_COST_SENSITIVITY,
)


ARRIVAL_SCALE_S = Fraction(240)


DISTANCE_SCALE_M = Fraction(2400)


ExpectedGainClass = Literal["positive", "zero", "negative"]


@dataclass(frozen=True, slots=True)
class DeclarationCondition:
    """Truthful baseline or one single-agent unilateral false-claim condition."""

    condition_id: str
    focal_agent_id: str | None
    policy_scenario: PolicyScenario


def build_declaration_conditions(source: FleetScenario) -> tuple[DeclarationCondition, ...]:
    """Generate the truthful baseline and five unilateral false-claim conditions from a 10% slice."""
    policies = build_policy_scenarios(
        source,
        experiment_seed=EXPERIMENT_SEED,
        agent_count=AGENT_COUNT,
    )
    by_policy: dict[PolicyName, PolicyScenario] = {item.policy: item for item in policies}
    verified = by_policy["verified_special_first"]
    ten_percent = by_policy["misreport_10pct"]
    base = verified.base_scenario
    original_ids = tuple(request.agent_id for request in base.requests)
    original_index = {agent_id: index for index, agent_id in enumerate(original_ids)}
    candidates = tuple(
        agent_id for agent_id in original_ids if agent_id in ten_percent.false_claim_agent_ids
    )
    if len(candidates) != 5:
        raise ValueError("N=50 10% slice must yield exactly five fixed false-claim candidates")
    if not verified.true_special_agent_ids.isdisjoint(candidates):
        raise ValueError("False-claim candidates cannot overlap with genuine special requests")

    submission_times = {
        item.agent_id: item.submission_time_s for item in verified.submission_times
    }
    fcfs_order = tuple(
        sorted(original_ids, key=lambda agent_id: (submission_times[agent_id], original_index[agent_id]))
    )
    conditions: list[DeclarationCondition] = [
        DeclarationCondition(condition_id="truthful", focal_agent_id=None, policy_scenario=verified)
    ]
    for candidate_index, focal_agent_id in enumerate(candidates, start=1):
        false_claims = frozenset((focal_agent_id,))
        claimed_special = verified.true_special_agent_ids | false_claims
        order = tuple(
            agent_id
            for tier in (True, False)
            for agent_id in fcfs_order
            if (agent_id in claimed_special) is tier
        )
        unilateral = replace(
            verified,
            policy="unilateral_false_claim",
            scenario=reorder_scenario(base, order),
            false_claim_agent_ids=false_claims,
        )
        conditions.append(
            DeclarationCondition(
                condition_id=f"single_{candidate_index:02d}",
                focal_agent_id=focal_agent_id,
                policy_scenario=unilateral,
            )
        )
    return tuple(conditions)


def normalized_utility(
    outcome: PolicyRequestOutcome,
    service_value: Fraction,
    distance_weight: Fraction,
) -> Fraction:
    """Compute exact normalized net utility: V - arrival/240s - beta * distance/2400m."""
    if not isinstance(service_value, Fraction):
        raise TypeError("service_value must be an exact Fraction")
    if not isinstance(distance_weight, Fraction):
        raise TypeError("distance_weight must be an exact Fraction")
    if service_value not in NORMALIZED_SERVICE_VALUES:
        raise ValueError("service_value must be one of the normalized constants (2, 4, 8)")
    if distance_weight not in NORMALIZED_DISTANCE_WEIGHTS:
        raise ValueError("distance_weight must be one of (0, 1/4, 1)")
    if not outcome.path_returned:
        if outcome.arrival_time_s is not None or outcome.distance_m is not None:
            raise ValueError("Unreturned path outcomes must keep arrival_time_s and distance_m as None")
        return Fraction(0)
    if outcome.accepted_path is not True:
        raise ValueError("Returned path without accepted audit cannot receive normalized utility")
    if outcome.arrival_time_s is None or outcome.distance_m is None:
        raise ValueError("Accepted path outcome is missing arrival_time_s or distance_m")
    if not math.isfinite(outcome.arrival_time_s) or not math.isfinite(outcome.distance_m):
        raise ValueError("Arrival time and distance must be finite numbers")
    if outcome.arrival_time_s < 0 or outcome.distance_m < 0:
        raise ValueError("Arrival time and distance must be non-negative")
    arrival = Fraction(str(outcome.arrival_time_s))
    distance = Fraction(str(outcome.distance_m))
    return service_value - arrival / ARRIVAL_SCALE_S - distance_weight * distance / DISTANCE_SCALE_M


def expected_false_gain(
    signed_gain: Fraction,
    audit_probability: Fraction,
    deposit: Fraction,
    claim_cost: Fraction,
) -> Fraction:
    """Evaluate expected normalized utility gain from a unilateral false claim."""
    parameters = (signed_gain, audit_probability, deposit, claim_cost)
    if any(not isinstance(value, Fraction) for value in parameters):
        raise TypeError("signed_gain, audit_probability, deposit, and claim_cost must be Fractions")
    if not Fraction(0) <= audit_probability <= Fraction(1):
        raise ValueError("audit_probability must lie in [0, 1]")
    if deposit < 0 or claim_cost < 0:
        raise ValueError("deposit and claim_cost must be non-negative")
    return (Fraction(1) - audit_probability) * signed_gain - audit_probability * deposit - claim_cost


def classify_expected_false_gain(gain: Fraction) -> ExpectedGainClass:
    """Classify exact rational expected gain into positive, zero, or negative."""
    if not isinstance(gain, Fraction):
        raise TypeError("Expected false gain must be a Fraction")
    if gain > 0:
        return "positive"
    if gain == 0:
        return "zero"
    return "negative"
