from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from p3da.io import wire
from p3da.risk.budget import FleetRiskBudget, PathRiskBudget
from p3da.risk.gaussian import VoxelOccupancyDistribution
from p3da.risk.occupancy_field import CheckpointRiskBound


@dataclass(frozen=True, slots=True)
class PathRiskAudit:
    """Independent trajectory risk audit against its allocated budget and certificate."""

    budget: PathRiskBudget
    actual_checks: int
    maximum_model_risk: float
    maximum_conservative_upper_bound: float
    sum_model_risk: float
    sum_conservative_upper_bound: float
    union_bound: float
    sum_tail_overlap_upper_bound: float
    sum_numerical_error_upper_bound: float
    maximum_local_budget_utilization: float
    incremental_budget_utilization: float
    maximum_certificate_error_fraction: float
    all_numerical_errors_validated: bool
    budget_enforced: bool
    accepted: bool
    failure_reasons: tuple[str, ...]


def audit_path_risk(
    estimates: Sequence[CheckpointRiskBound],
    budget: PathRiskBudget,
    require_validated_numerics: bool = True,
    allowed_certificate_error_fraction: float = 0.01,
    enforce_budget: bool = True,
) -> PathRiskAudit:
    """Verify per-checkpoint risk bounds, path sum closure, and certificate status."""

    if (
        not math.isfinite(allowed_certificate_error_fraction)
        or not 0.0 < allowed_certificate_error_fraction <= 1.0
    ):
        raise ValueError("allowed_certificate_error_fraction must lie in (0, 1].")
    actual_checks = len(estimates)
    model_values = [estimate.model_risk for estimate in estimates]
    upper_values = [estimate.conservative_upper_bound for estimate in estimates]
    maximum_model = max(model_values, default=0.0)
    maximum_upper = max(upper_values, default=0.0)
    sum_model = math.fsum(model_values)
    sum_upper = math.fsum(upper_values)
    union_bound = min(1.0, sum_upper)
    sum_tail = math.fsum(estimate.tail_overlap_upper_bound for estimate in estimates)
    sum_numerical = math.fsum(estimate.numerical_error_upper_bound for estimate in estimates)
    all_validated = all(estimate.numerical_error_validated for estimate in estimates)

    local_utilizations: list[float] = []
    certificate_fractions: list[float] = []

    local_limit_exceeded = False
    certificate_fraction_exceeded = False
    for ordinal, estimate in enumerate(estimates[: budget.max_checks]):
        local_limit = budget.checkpoint_limit(ordinal)
        certificate_error = (
            estimate.tail_overlap_upper_bound + estimate.numerical_error_upper_bound
        )
        if local_limit == 0.0:
            local_utilizations.append(0.0 if estimate.conservative_upper_bound == 0.0 else math.inf)
            certificate_fractions.append(0.0 if certificate_error == 0.0 else math.inf)
        else:
            local_utilizations.append(estimate.conservative_upper_bound / local_limit)
            certificate_fractions.append(certificate_error / local_limit)
        if estimate.conservative_upper_bound > local_limit:
            local_limit_exceeded = True
        if certificate_error > allowed_certificate_error_fraction * local_limit:
            certificate_fraction_exceeded = True

    incremental_utilization = (
        0.0
        if budget.delta_i == 0.0 and sum_upper == 0.0
        else math.inf
        if budget.delta_i == 0.0
        else sum_upper / budget.delta_i
    )
    reasons: list[str] = []
    if enforce_budget and actual_checks > budget.max_checks:
        reasons.append(wire.ACTUAL_CHECKS_EXCEED_B_I)
    if enforce_budget and local_limit_exceeded:
        reasons.append(wire.LOCAL_RISK_LIMIT_EXCEEDED)
    if enforce_budget and sum_upper > budget.delta_i:
        reasons.append(wire.INCREMENTAL_UNION_BOUND_EXCEEDS_ALLOCATION)
    if enforce_budget and certificate_fraction_exceeded:
        reasons.append(wire.CERTIFICATE_ERROR_FRACTION_EXCEEDED)
    if require_validated_numerics and not all_validated:
        reasons.append(wire.NUMERICAL_ERROR_NOT_VALIDATED)

    return PathRiskAudit(
        budget=budget,
        actual_checks=actual_checks,
        maximum_model_risk=maximum_model,
        maximum_conservative_upper_bound=maximum_upper,
        sum_model_risk=sum_model,
        sum_conservative_upper_bound=sum_upper,
        union_bound=union_bound,
        sum_tail_overlap_upper_bound=sum_tail,
        sum_numerical_error_upper_bound=sum_numerical,
        maximum_local_budget_utilization=max(local_utilizations, default=0.0),
        incremental_budget_utilization=incremental_utilization,
        maximum_certificate_error_fraction=max(certificate_fractions, default=0.0),
        all_numerical_errors_validated=all_validated,
        budget_enforced=enforce_budget,
        accepted=not reasons,
        failure_reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class FleetRiskAudit:
    """Fleet-wide Boole union bound closure audit across audited agent trajectories."""

    budget: FleetRiskBudget
    path_audits: Mapping[str, PathRiskAudit]
    sum_conservative_upper_bound: float
    union_bound: float
    fleet_budget_utilization: float
    budget_violation_count: int
    out_of_certificate_count: int
    accepted: bool
    failure_reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "path_audits", MappingProxyType(dict(self.path_audits)))

    @property
    def missing_agents(self) -> frozenset[str]:
        """Return budget agent IDs absent from path_audits (e.g. failed/unplanned agents)."""

        return frozenset(set(self.budget.weights) - set(self.path_audits))


def audit_fleet_risk(
    path_audits: Mapping[str, PathRiskAudit],
    budget: FleetRiskBudget,
) -> FleetRiskAudit:
    """Verify Boole union bound closure over all audited paths against budget."""

    unknown = set(path_audits) - set(budget.weights)
    reasons: list[str] = []
    if unknown:
        reasons.append(wire.PATH_AUDIT_AGENT_MISSING_FROM_FLEET_BUDGET)
    allocation_mismatches = 0
    for agent_id, audit in path_audits.items():
        if agent_id not in budget.weights:
            continue
        expected = budget.allocation_for(agent_id)
        if not math.isclose(audit.budget.delta_i, expected, rel_tol=1.0e-12, abs_tol=1.0e-15):
            allocation_mismatches += 1
    if allocation_mismatches:
        reasons.append(wire.PATH_ALLOCATION_MISMATCH)

    sum_upper = math.fsum(
        audit.sum_conservative_upper_bound for audit in path_audits.values()
    )
    path_violations = sum(not audit.accepted for audit in path_audits.values())
    if path_violations:
        reasons.append(wire.PATH_RISK_AUDIT_FAILED)
    if sum_upper > budget.delta_fleet:
        reasons.append(wire.FLEET_UNION_BOUND_EXCEEDS_DELTA_FLEET)
    out_of_certificate = sum(
        not audit.all_numerical_errors_validated for audit in path_audits.values()
    )
    if out_of_certificate:
        reasons.append(wire.OUT_OF_CERTIFICATE_PATH_PRESENT)
    utilization = (
        0.0
        if budget.delta_fleet == 0.0 and sum_upper == 0.0
        else math.inf
        if budget.delta_fleet == 0.0
        else sum_upper / budget.delta_fleet
    )
    return FleetRiskAudit(
        budget=budget,
        path_audits=path_audits,
        sum_conservative_upper_bound=sum_upper,
        union_bound=min(1.0, sum_upper),
        fleet_budget_utilization=utilization,
        budget_violation_count=path_violations + allocation_mismatches + int(
            sum_upper > budget.delta_fleet
        ),
        out_of_certificate_count=out_of_certificate,
        accepted=not reasons,
        failure_reasons=tuple(reasons),
    )


@dataclass(frozen=True, slots=True)
class PairRiskBound:
    """Order-invariant co-occupancy union bound summed over shared checkpoints for one pair."""

    first_agent_id: str
    second_agent_id: str
    common_check_count: int
    model_union_bound: float
    conservative_union_bound: float


@dataclass(frozen=True, slots=True)
class PairwiseRiskAudit:
    """Order-invariant pairwise co-occupancy bound over committed trajectories."""

    entries: tuple[PairRiskBound, ...]
    model_union_bound: float
    conservative_union_bound: float
    all_numerical_errors_validated: bool

    def within_budget(self, delta_fleet: float) -> bool:
        """Return True if conservative pairwise union bound does not exceed delta_fleet."""

        return self.all_numerical_errors_validated and self.conservative_union_bound <= delta_fleet


def _pairwise_checkpoint_overlap(
    first: VoxelOccupancyDistribution,
    second: VoxelOccupancyDistribution,
) -> tuple[float, float]:
    """Compute exact finite-support overlap and conservative error enclosure at one checkpoint."""

    if len(first.masses) <= len(second.masses):
        smaller, larger = first.masses, second.masses
    else:
        smaller, larger = second.masses, first.masses
    model = math.fsum(mass * larger.get(voxel, 0.0) for voxel, mass in smaller.items())
    error = min(
        1.0,
        first.omitted_mass_upper_bound
        + second.omitted_mass_upper_bound
        + first.numerical_error_upper_bound
        + second.numerical_error_upper_bound,
    )
    return model, min(1.0, model + error)


def audit_pairwise_risk(
    distributions_by_agent: Mapping[str, Mapping[int, VoxelOccupancyDistribution]],
) -> PairwiseRiskAudit:
    """Evaluate order-invariant pairwise co-occupancy union bounds over canonical agent pairs."""

    agent_ids = tuple(sorted(distributions_by_agent))
    entries: list[PairRiskBound] = []
    all_validated = True
    for first_index, first_id in enumerate(agent_ids):
        first_checks = distributions_by_agent[first_id]
        for second_id in agent_ids[first_index + 1 :]:
            second_checks = distributions_by_agent[second_id]
            common_checks = tuple(sorted(set(first_checks) & set(second_checks)))
            model_values: list[float] = []
            conservative_values: list[float] = []
            for check_index in common_checks:
                first = first_checks[check_index]
                second = second_checks[check_index]
                model, conservative = _pairwise_checkpoint_overlap(first, second)
                model_values.append(model)
                conservative_values.append(conservative)
                all_validated = all_validated and (
                    first.numerical_error_validated
                    and first.risk_aggregation_validated
                    and second.numerical_error_validated
                    and second.risk_aggregation_validated
                )
            entries.append(
                PairRiskBound(
                    first_agent_id=first_id,
                    second_agent_id=second_id,
                    common_check_count=len(common_checks),
                    model_union_bound=min(1.0, math.fsum(model_values)),
                    conservative_union_bound=min(1.0, math.fsum(conservative_values)),
                )
            )
    return PairwiseRiskAudit(
        entries=tuple(entries),
        model_union_bound=min(1.0, math.fsum(entry.model_union_bound for entry in entries)),
        conservative_union_bound=min(
            1.0,
            math.fsum(entry.conservative_union_bound for entry in entries),
        ),
        all_numerical_errors_validated=all_validated,
    )


PairwiseFleetRiskAudit = PairwiseRiskAudit
PairwiseRiskEntry = PairRiskBound
audit_pairwise_fleet_risk = audit_pairwise_risk
