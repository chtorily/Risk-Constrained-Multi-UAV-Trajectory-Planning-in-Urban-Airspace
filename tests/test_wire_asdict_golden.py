"""Pin field names, order and canonical audit payloads."""

from dataclasses import asdict

from p3da import reporting
from p3da.verification.fingerprints import digest


def test_agentriskauditrecord() -> None:
    """Lock the AgentRiskAuditRecord wire schema."""
    record = reporting.AgentRiskAuditRecord(
        agent_id='unit',
        delta_i=0.015625,
        delta_fleet=0.03125,
        fleet_weight=0.046875,
        predeclared_max_checks_B_i=4,
        actual_checks=5,
        local_risk_limit=0.09375,
        minimum_local_risk_limit=0.109375,
        maximum_local_risk_limit=0.125,
        maximum_model_risk=0.140625,
        maximum_conservative_upper_bound=0.15625,
        sum_model_risk=0.171875,
        sum_conservative_upper_bound=0.1875,
        union_bound=0.203125,
        sum_tail_overlap_upper_bound=0.21875,
        sum_numerical_error_upper_bound=0.234375,
        maximum_local_budget_utilization=0.25,
        incremental_budget_utilization=0.265625,
        maximum_certificate_error_fraction=0.28125,
        all_numerical_errors_validated=True,
        budget_enforced=True,
        accepted=True,
        failure_reasons=('reason',),
        maximum_support_voxels=23,
        maximum_tail_overlap_upper_bound=0.375,
        maximum_numerical_error_upper_bound=0.390625,
    )
    payload = asdict(record)
    assert tuple(payload) == (
        "agent_id",
        "delta_i",
        "delta_fleet",
        "fleet_weight",
        "predeclared_max_checks_B_i",
        "actual_checks",
        "local_risk_limit",
        "minimum_local_risk_limit",
        "maximum_local_risk_limit",
        "maximum_model_risk",
        "maximum_conservative_upper_bound",
        "sum_model_risk",
        "sum_conservative_upper_bound",
        "union_bound",
        "sum_tail_overlap_upper_bound",
        "sum_numerical_error_upper_bound",
        "maximum_local_budget_utilization",
        "incremental_budget_utilization",
        "maximum_certificate_error_fraction",
        "all_numerical_errors_validated",
        "budget_enforced",
        "accepted",
        "failure_reasons",
        "maximum_support_voxels",
        "maximum_tail_overlap_upper_bound",
        "maximum_numerical_error_upper_bound",
    )
    assert digest(payload) == "f599baeedd1dbc3a736d591d24c4e78ed6d1aa9bdadedb78353d0af433da4dc4"


def test_fleetriskauditrecord() -> None:
    """Lock the FleetRiskAuditRecord wire schema."""
    record = reporting.FleetRiskAuditRecord(
        delta_fleet=0.0,
        allocated_weight_sum=0.015625,
        summed_incremental_upper_bound=0.03125,
        fleet_union_bound=0.046875,
        fleet_budget_utilization=0.0625,
        budget_violation_count=5,
        out_of_certificate_count=6,
        accepted=True,
        failure_reasons=('reason',),
    )
    payload = asdict(record)
    assert tuple(payload) == (
        "delta_fleet",
        "allocated_weight_sum",
        "summed_incremental_upper_bound",
        "fleet_union_bound",
        "fleet_budget_utilization",
        "budget_violation_count",
        "out_of_certificate_count",
        "accepted",
        "failure_reasons",
    )
    assert digest(payload) == "70f1507a15d096bbae9b376dfe29bdd706f005806eca6780df772f0733003124"


def test_pairwisefleetriskauditrecord() -> None:
    """Lock the PairwiseFleetRiskAuditRecord wire schema."""
    record = reporting.PairwiseFleetRiskAuditRecord(
        pair_count=0,
        model_union_bound=0.015625,
        conservative_union_bound=0.03125,
        all_numerical_errors_validated=True,
    )
    payload = asdict(record)
    assert tuple(payload) == (
        "pair_count",
        "model_union_bound",
        "conservative_union_bound",
        "all_numerical_errors_validated",
    )
    assert digest(payload) == "42f567bccc2a2e9a75451ed1cc578fd32f8a318b8820054ca1889719ba2ddc0b"
