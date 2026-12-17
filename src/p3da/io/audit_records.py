from __future__ import annotations

from dataclasses import dataclass

from p3da.risk.audit import FleetRiskAudit, PairwiseRiskAudit, PathRiskAudit


@dataclass(frozen=True, slots=True)
class AgentRiskAuditRecord:
    """Serializable per-agent sequential incremental risk audit record."""

    agent_id: str
    delta_i: float
    delta_fleet: float | None
    fleet_weight: float | None
    predeclared_max_checks_B_i: int
    actual_checks: int
    local_risk_limit: float
    minimum_local_risk_limit: float
    maximum_local_risk_limit: float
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
    maximum_support_voxels: int | None = None
    maximum_tail_overlap_upper_bound: float | None = None
    maximum_numerical_error_upper_bound: float | None = None

    @staticmethod
    def from_audit(
        agent_id: str,
        audit: PathRiskAudit,
        *,
        maximum_support_voxels: int | None = None,
        maximum_tail_overlap_upper_bound: float | None = None,
        maximum_numerical_error_upper_bound: float | None = None,
    ) -> AgentRiskAuditRecord:
        """Convert an internal PathRiskAudit into a serializable record."""

        if not agent_id:
            raise ValueError("agent_id must be non-empty.")
        return AgentRiskAuditRecord(
            agent_id=agent_id,
            delta_i=audit.budget.delta_i,
            delta_fleet=audit.budget.delta_fleet,
            fleet_weight=audit.budget.fleet_weight,
            predeclared_max_checks_B_i=audit.budget.max_checks,
            actual_checks=audit.actual_checks,
            local_risk_limit=audit.budget.maximum_local_limit,
            minimum_local_risk_limit=audit.budget.minimum_local_limit,
            maximum_local_risk_limit=audit.budget.maximum_local_limit,
            maximum_model_risk=audit.maximum_model_risk,
            maximum_conservative_upper_bound=audit.maximum_conservative_upper_bound,
            sum_model_risk=audit.sum_model_risk,
            sum_conservative_upper_bound=audit.sum_conservative_upper_bound,
            union_bound=audit.union_bound,
            sum_tail_overlap_upper_bound=audit.sum_tail_overlap_upper_bound,
            sum_numerical_error_upper_bound=audit.sum_numerical_error_upper_bound,
            maximum_local_budget_utilization=audit.maximum_local_budget_utilization,
            incremental_budget_utilization=audit.incremental_budget_utilization,
            maximum_certificate_error_fraction=audit.maximum_certificate_error_fraction,
            all_numerical_errors_validated=audit.all_numerical_errors_validated,
            budget_enforced=audit.budget_enforced,
            accepted=audit.accepted,
            failure_reasons=audit.failure_reasons,
            maximum_support_voxels=maximum_support_voxels,
            maximum_tail_overlap_upper_bound=maximum_tail_overlap_upper_bound,
            maximum_numerical_error_upper_bound=maximum_numerical_error_upper_bound,
        )


make_agent_risk_audit_record = AgentRiskAuditRecord.from_audit


@dataclass(frozen=True, slots=True)
class FleetRiskAuditRecord:
    """Serializable fleet-level budget closure audit record."""

    delta_fleet: float
    allocated_weight_sum: float
    summed_incremental_upper_bound: float
    fleet_union_bound: float
    fleet_budget_utilization: float
    budget_violation_count: int
    out_of_certificate_count: int
    accepted: bool
    failure_reasons: tuple[str, ...]

    @staticmethod
    def from_audit(audit: FleetRiskAudit) -> FleetRiskAuditRecord:
        """Convert a FleetRiskAudit into a flat record for output serialization."""

        return FleetRiskAuditRecord(
            delta_fleet=audit.budget.delta_fleet,
            allocated_weight_sum=sum(audit.budget.weights.values()),
            summed_incremental_upper_bound=audit.sum_conservative_upper_bound,
            fleet_union_bound=audit.union_bound,
            fleet_budget_utilization=audit.fleet_budget_utilization,
            budget_violation_count=audit.budget_violation_count,
            out_of_certificate_count=audit.out_of_certificate_count,
            accepted=audit.accepted,
            failure_reasons=audit.failure_reasons,
        )


make_fleet_risk_audit_record = FleetRiskAuditRecord.from_audit


@dataclass(frozen=True, slots=True)
class PairwiseFleetRiskAuditRecord:
    """Serializable summary of order-invariant pairwise final-path co-occupancy."""

    pair_count: int
    model_union_bound: float
    conservative_union_bound: float
    all_numerical_errors_validated: bool

    @staticmethod
    def from_audit(
        audit: PairwiseRiskAudit,
    ) -> PairwiseFleetRiskAuditRecord:
        """Convert a PairwiseRiskAudit into a compact serializable summary."""

        return PairwiseFleetRiskAuditRecord(
            pair_count=len(audit.entries),
            model_union_bound=audit.model_union_bound,
            conservative_union_bound=audit.conservative_union_bound,
            all_numerical_errors_validated=audit.all_numerical_errors_validated,
        )


make_pairwise_fleet_risk_audit_record = PairwiseFleetRiskAuditRecord.from_audit
