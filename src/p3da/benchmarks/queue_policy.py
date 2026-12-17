"""Priority queue policy orderings, per-request outcome extraction, and paired comparisons."""

from __future__ import annotations
from dataclasses import dataclass
from dataclasses import replace
import math
import random
from statistics import mean
from statistics import median
from typing import Literal
from typing import Mapping
from typing import Protocol
from typing import Sequence
from p3da.grid import NavigationGrid
from p3da.mapf import MAPFRequest
from p3da.reporting import AgentRiskAuditRecord
from p3da.benchmarks.solver_dispatch import PathEvidence
from p3da.benchmarks.scenarios import FleetScenario




PolicyName = Literal[
    "fcfs",
    "verified_special_first",
    "misreport_10pct",
    "misreport_20pct",
    "misreport_30pct",
    "unilateral_false_claim",
]


PolicyGroup = Literal["genuine_special", "honest_routine", "false_claimant"]


POLICY_ORDER: tuple[PolicyName, ...] = (
    "fcfs",
    "verified_special_first",
    "misreport_10pct",
    "misreport_20pct",
    "misreport_30pct",
)


GROUP_ORDER: tuple[PolicyGroup, ...] = (
    "genuine_special",
    "honest_routine",
    "false_claimant",
)


FALSE_CLAIMS_PER_TEN: Mapping[PolicyName, int] = {
    "fcfs": 0,
    "verified_special_first": 0,
    "misreport_10pct": 1,
    "misreport_20pct": 2,
    "misreport_30pct": 3,
}


class PolicyPlannerResult(Protocol):
    """Read-only result protocol matching MatrixResult fields needed by policy analysis."""

    @property
    def scenario_id(self) -> str: ...

    @property
    def requested_agents(self) -> int: ...

    @property
    def status(self) -> str: ...

    @property
    def timed_out(self) -> bool: ...

    @property
    def scene_complete(self) -> bool: ...

    @property
    def risk_qualified_complete(self) -> bool: ...

    @property
    def continuous_separation_violations(self) -> int: ...

    @property
    def p3da_final_planning_order(self) -> tuple[str, ...] | None: ...

    @property
    def p3da_priority_repair_attempts(self) -> int | None: ...

    @property
    def failure_codes(self) -> tuple[str, ...]: ...

    @property
    def path_evidence(self) -> Sequence[PathEvidence]: ...

    @property
    def per_agent_risk_audits(self) -> Sequence[AgentRiskAuditRecord]: ...


@dataclass(frozen=True, slots=True)
class SubmissionTime:
    """Institutional request submission timestamp used solely for queue ordering."""

    agent_id: str
    submission_time_s: float


@dataclass(frozen=True, slots=True)
class PolicyScenario:
    """Ordered scenario wrapper binding queue discipline and ground-truth agent labels."""

    policy: PolicyName
    base_scenario: FleetScenario
    scenario: FleetScenario
    true_special_agent_ids: frozenset[str]
    false_claim_agent_ids: frozenset[str]
    submission_times: tuple[SubmissionTime, ...]


@dataclass(frozen=True, slots=True)
class PolicyRequestOutcome:
    """Per-request planning outcome, audit acceptance, route metrics, and failure codes."""

    scenario_id: str
    policy: PolicyName
    agent_id: str
    physical_request: MAPFRequest
    submission_time_s: float
    planning_position: int
    group: PolicyGroup
    genuine_special: bool
    false_claimant: bool
    path_returned: bool
    algorithm_not_returned: bool
    accepted_path: bool | None
    arrival_time_s: float | None
    waiting_time_s: float | None
    distance_m: float | None
    detour_over_static_shortest_m: float | None
    conservative_budget_utilization: float | None
    solver_status: str
    solver_timed_out: bool
    fleet_complete: bool
    fleet_risk_qualified: bool
    failure_codes: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class PairedPolicyOutcome:
    """Paired condition minus reference outcome delta for one agent in one scenario."""

    scenario_id: str
    agent_id: str
    condition_policy: PolicyName
    reference_policy: PolicyName
    group: PolicyGroup
    genuine_special: bool
    false_claimant: bool
    condition_returned: bool
    reference_returned: bool
    path_return_gain: int
    accepted_path_gain: int | None
    common_returned: bool
    arrival_reduction_s: float | None
    waiting_reduction_s: float | None
    distance_reduction_m: float | None
    detour_reduction_m: float | None


@dataclass(frozen=True, slots=True)
class PolicyGroupSummary:
    """Aggregate return rate and conditional route cost statistics by policy and agent group."""

    policy: PolicyName
    group: PolicyGroup
    requested_count: int
    returned_count: int
    algorithm_not_returned_count: int
    accepted_path_count: int
    returned_without_audit_count: int
    returned_rate: float | None
    mean_arrival_time_s_returned: float | None
    median_arrival_time_s_returned: float | None
    mean_waiting_time_s_returned: float | None
    median_waiting_time_s_returned: float | None
    mean_detour_m_returned: float | None
    median_detour_m_returned: float | None


@dataclass(frozen=True, slots=True)
class PairedPolicyGroupSummary:
    """Aggregate paired return-status transitions and common-returned route reductions."""

    condition_policy: PolicyName
    reference_policy: PolicyName
    group: PolicyGroup
    paired_requests: int
    newly_returned_count: int
    no_longer_returned_count: int
    neither_returned_count: int
    common_returned_count: int
    mean_path_return_gain: float
    mean_arrival_reduction_s_common: float | None
    median_arrival_reduction_s_common: float | None
    mean_waiting_reduction_s_common: float | None
    mean_distance_reduction_m_common: float | None
    mean_detour_reduction_m_common: float | None


def prefix_scenario(source: FleetScenario, count: int) -> FleetScenario:
    return replace(
        source,
        requests=source.requests[:count],
        independent_shortest_path_steps=source.independent_shortest_path_steps[:count],
        flow_directions=source.flow_directions[:count],
        distance_strata=source.distance_strata[:count],
    )


def reorder_scenario(source: FleetScenario, order: tuple[str, ...]) -> FleetScenario:
    index_by_id = {request.agent_id: index for index, request in enumerate(source.requests)}
    indices = tuple(index_by_id[agent_id] for agent_id in order)
    return replace(
        source,
        requests=tuple(source.requests[index] for index in indices),
        independent_shortest_path_steps=tuple(
            source.independent_shortest_path_steps[index] for index in indices
        ),
        flow_directions=(
            tuple(source.flow_directions[index] for index in indices)
            if source.flow_directions
            else ()
        ),
        distance_strata=(
            tuple(source.distance_strata[index] for index in indices)
            if source.distance_strata
            else ()
        ),
    )


from p3da.benchmarks.constants import POLICY_EXPERIMENT_SEED
QUEUE_SEED = POLICY_EXPERIMENT_SEED


def queue_rng(seed: int, experiment_seed: int) -> random.Random:
    """Return the per-scenario queue permutation stream."""
    return random.Random(seed ^ experiment_seed)


def build_policy_scenarios(
    source: FleetScenario,
    *,
    experiment_seed: int,
    agent_count: int | None = None,
    submission_times_s: Mapping[str, float] | None = None,
) -> tuple[PolicyScenario, ...]:
    """Generate the five queue-policy scenarios with block-nested special and misreport labels."""
    full_count = len(source.requests)
    count = full_count if agent_count is None else agent_count
    if full_count == 0 or full_count % 10 or count <= 0 or count % 10 or count > full_count:
        raise ValueError("Source fleet size and prefix agent_count must be positive multiples of 10")
    ids = tuple(request.agent_id for request in source.requests)
    if len(set(ids)) != full_count:
        raise ValueError("Physical request agent_id values must be unique")
    if len(source.independent_shortest_path_steps) != full_count:
        raise ValueError("independent_shortest_path_steps must align with requests")
    for values in (source.flow_directions, source.distance_strata):
        if values and len(values) != full_count:
            raise ValueError("Non-empty scenario metadata arrays must match request count")
    times = (
        {agent_id: 2.0 * index for index, agent_id in enumerate(ids)}
        if submission_times_s is None
        else dict(submission_times_s)
    )
    if set(times) != set(ids) or any(not math.isfinite(value) for value in times.values()):
        raise ValueError("submission_times_s must map every agent_id to a finite timestamp")
    generator = queue_rng(source.seed, experiment_seed)
    true_special: set[str] = set()
    false_claims: dict[PolicyName, set[str]] = {policy: set() for policy in POLICY_ORDER}
    for start in range(0, full_count, 10):
        block = list(ids[start : start + 10])
        generator.shuffle(block)
        true_special.add(block[0])
        for policy, false_count in FALSE_CLAIMS_PER_TEN.items():
            false_claims[policy].update(block[1 : 1 + false_count])
    prefix_ids = frozenset(ids[:count])
    special = frozenset(true_special & prefix_ids)
    base = prefix_scenario(source, count)
    original_index = {agent_id: index for index, agent_id in enumerate(ids)}
    fcfs_order = tuple(
        sorted(ids[:count], key=lambda agent_id: (times[agent_id], original_index[agent_id]))
    )
    submissions = tuple(SubmissionTime(agent_id, times[agent_id]) for agent_id in ids[:count])
    scenarios: list[PolicyScenario] = []
    for policy in POLICY_ORDER:
        false_ids = frozenset(false_claims[policy] & prefix_ids)
        claimed_special = special | false_ids
        order = (
            fcfs_order
            if policy == "fcfs"
            else tuple(
                agent_id
                for tier in (True, False)
                for agent_id in fcfs_order
                if (agent_id in claimed_special) == tier
            )
        )
        scenarios.append(
            PolicyScenario(
                policy=policy,
                base_scenario=base,
                scenario=reorder_scenario(base, order),
                true_special_agent_ids=special,
                false_claim_agent_ids=false_ids,
                submission_times=submissions,
            )
        )
    return tuple(scenarios)


def _failure_codes_for_agent(
    codes: tuple[str, ...],
    agent_id: str,
    all_agent_ids: frozenset[str],
) -> tuple[str, ...]:
    selected: list[str] = []
    for code in codes:
        first, separator, last = code.partition(":")
        if not separator or first == agent_id or last == agent_id:
            selected.append(code)
        elif first not in all_agent_ids and last not in all_agent_ids:
            selected.append(code)
    return tuple(selected)


def extract_policy_outcomes(
    policy_scenario: PolicyScenario,
    result: PolicyPlannerResult,
    grid: NavigationGrid,
    *,
    step_duration_s: float = 2.0,
    reference_distances_m: Mapping[str, float] | None = None,
) -> tuple[PolicyRequestOutcome, ...]:
    """Extract per-request metrics, audit flags, and missing-path records from a planner result."""
    if not math.isfinite(step_duration_s) or step_duration_s <= 0:
        raise ValueError("step_duration_s must be finite and positive")
    base = policy_scenario.base_scenario
    if result.scenario_id != base.scenario_id or result.requested_agents != len(base.requests):
        raise ValueError("Planner result scenario_id or requested_agents mismatches policy scenario")
    order = tuple(request.agent_id for request in policy_scenario.scenario.requests)
    if result.p3da_priority_repair_attempts not in (None, 0):
        raise ValueError("Policy runs require repair_attempts=0 so planning order matches policy order")
    if result.p3da_final_planning_order is not None and result.p3da_final_planning_order != order:
        raise ValueError("Recorded planning order deviates from declared policy order")
    agent_ids = frozenset(request.agent_id for request in base.requests)
    paths = {path.agent_id: path for path in result.path_evidence}
    audits = {audit.agent_id: audit for audit in result.per_agent_risk_audits}
    if len(paths) != len(result.path_evidence) or not set(paths) <= agent_ids:
        raise ValueError("Returned path_evidence contains duplicates or unknown agent IDs")
    if len(audits) != len(result.per_agent_risk_audits) or not set(audits) <= set(paths):
        raise ValueError("Per-agent risk audits contain duplicates or reference missing paths")
    if reference_distances_m is None:
        sizes = grid.lattice.voxel_size_m
        if len(set(sizes)) != 1:
            raise ValueError("Anisotropic voxels require explicit reference_distances_m")
        distances = {
            request.agent_id: steps * sizes[0]
            for request, steps in zip(base.requests, base.independent_shortest_path_steps)
        }
    else:
        distances = dict(reference_distances_m)
        if set(distances) != agent_ids:
            raise ValueError("reference_distances_m must cover all scenario requests")
    submissions = {
        item.agent_id: item.submission_time_s for item in policy_scenario.submission_times
    }
    positions = {agent_id: index + 1 for index, agent_id in enumerate(order)}
    outcomes: list[PolicyRequestOutcome] = []
    for request in base.requests:
        agent_id = request.agent_id
        path = paths.get(agent_id)
        audit = audits.get(agent_id)
        genuine = agent_id in policy_scenario.true_special_agent_ids
        false = agent_id in policy_scenario.false_claim_agent_ids
        group: PolicyGroup = (
            "genuine_special" if genuine else ("false_claimant" if false else "honest_routine")
        )
        arrival: float | None = None
        waiting: float | None = None
        distance: float | None = None
        detour: float | None = None
        if path is not None:
            if not path.voxels or path.voxels[0] != request.start or path.voxels[-1] != request.goal:
                raise ValueError(f"Returned path for {agent_id} mismatches frozen start/goal voxels")
            arrival = (len(path.voxels) - 1) * step_duration_s
            waiting = (
                sum(first == second for first, second in zip(path.voxels, path.voxels[1:]))
                * step_duration_s
            )
            distance = sum(
                math.dist(grid.lattice.center(first), grid.lattice.center(second))
                for first, second in zip(path.voxels, path.voxels[1:])
            )
            detour = distance - distances[agent_id]
        accepted: bool | None = (
            False
            if path is None
            else (
                None
                if audit is None
                else (audit.accepted and result.continuous_separation_violations == 0)
            )
        )
        utilization = (
            None
            if audit is None
            else (0.0 if audit.delta_i == 0 else audit.sum_conservative_upper_bound / audit.delta_i)
        )
        codes = _failure_codes_for_agent(result.failure_codes, agent_id, agent_ids)
        if audit is not None:
            codes = (*codes, *(f"risk_audit:{reason}" for reason in audit.failure_reasons))
        outcomes.append(
            PolicyRequestOutcome(
                scenario_id=base.scenario_id,
                policy=policy_scenario.policy,
                agent_id=agent_id,
                physical_request=request,
                submission_time_s=submissions[agent_id],
                planning_position=positions[agent_id],
                group=group,
                genuine_special=genuine,
                false_claimant=false,
                path_returned=path is not None,
                algorithm_not_returned=path is None,
                accepted_path=accepted,
                arrival_time_s=arrival,
                waiting_time_s=waiting,
                distance_m=distance,
                detour_over_static_shortest_m=detour,
                conservative_budget_utilization=utilization,
                solver_status=result.status,
                solver_timed_out=result.timed_out,
                fleet_complete=result.scene_complete,
                fleet_risk_qualified=result.risk_qualified_complete,
                failure_codes=codes,
            )
        )
    return tuple(outcomes)


def _paired_reduction(reference: float | None, condition: float | None) -> float | None:
    return None if reference is None or condition is None else reference - condition


def pair_policy_outcomes(
    condition: Sequence[PolicyRequestOutcome],
    reference: Sequence[PolicyRequestOutcome],
) -> tuple[PairedPolicyOutcome, ...]:
    """Pair individual agent outcomes between condition and reference queue policies."""
    reference_by_id = {(item.scenario_id, item.agent_id): item for item in reference}
    condition_keys = {(item.scenario_id, item.agent_id) for item in condition}
    if (
        len(reference_by_id) != len(reference)
        or len(condition_keys) != len(condition)
        or condition_keys != set(reference_by_id)
    ):
        raise ValueError("Paired policy sets must cover identical scenario-agent pairs")
    pairs: list[PairedPolicyOutcome] = []
    for item in condition:
        other = reference_by_id[item.scenario_id, item.agent_id]
        if (item.physical_request, item.submission_time_s, item.genuine_special) != (
            other.physical_request,
            other.submission_time_s,
            other.genuine_special,
        ):
            raise ValueError("Policy pairing altered physical request or ground-truth priority label")
        pairs.append(
            PairedPolicyOutcome(
                scenario_id=item.scenario_id,
                agent_id=item.agent_id,
                condition_policy=item.policy,
                reference_policy=other.policy,
                group=item.group,
                genuine_special=item.genuine_special,
                false_claimant=item.false_claimant,
                condition_returned=item.path_returned,
                reference_returned=other.path_returned,
                path_return_gain=int(item.path_returned) - int(other.path_returned),
                accepted_path_gain=(
                    None
                    if item.accepted_path is None or other.accepted_path is None
                    else int(item.accepted_path) - int(other.accepted_path)
                ),
                common_returned=item.path_returned and other.path_returned,
                arrival_reduction_s=_paired_reduction(other.arrival_time_s, item.arrival_time_s),
                waiting_reduction_s=_paired_reduction(other.waiting_time_s, item.waiting_time_s),
                distance_reduction_m=_paired_reduction(other.distance_m, item.distance_m),
                detour_reduction_m=_paired_reduction(
                    other.detour_over_static_shortest_m,
                    item.detour_over_static_shortest_m,
                ),
            )
        )
    return tuple(pairs)


def _mean(values: Sequence[float]) -> float | None:
    return mean(values) if values else None


def _median(values: Sequence[float]) -> float | None:
    return median(values) if values else None


def summarize_policy_outcomes(
    outcomes: Sequence[PolicyRequestOutcome],
) -> tuple[PolicyGroupSummary, ...]:
    """Summarize return rates and conditional route costs across policy and group."""
    summaries: list[PolicyGroupSummary] = []
    for policy in POLICY_ORDER:
        if not any(item.policy == policy for item in outcomes):
            continue
        for group in GROUP_ORDER:
            members = [item for item in outcomes if item.policy == policy and item.group == group]
            arrivals = [item.arrival_time_s for item in members if item.arrival_time_s is not None]
            waiting = [item.waiting_time_s for item in members if item.waiting_time_s is not None]
            detours = [
                item.detour_over_static_shortest_m
                for item in members
                if item.detour_over_static_shortest_m is not None
            ]
            returned_count = sum(item.path_returned for item in members)
            summaries.append(
                PolicyGroupSummary(
                    policy=policy,
                    group=group,
                    requested_count=len(members),
                    returned_count=returned_count,
                    algorithm_not_returned_count=sum(
                        item.algorithm_not_returned for item in members
                    ),
                    accepted_path_count=sum(item.accepted_path is True for item in members),
                    returned_without_audit_count=sum(
                        item.path_returned and item.accepted_path is None for item in members
                    ),
                    returned_rate=returned_count / len(members) if members else None,
                    mean_arrival_time_s_returned=_mean(arrivals),
                    median_arrival_time_s_returned=_median(arrivals),
                    mean_waiting_time_s_returned=_mean(waiting),
                    median_waiting_time_s_returned=_median(waiting),
                    mean_detour_m_returned=_mean(detours),
                    median_detour_m_returned=_median(detours),
                )
            )
    return tuple(summaries)


def summarize_policy_pairs(
    pairs: Sequence[PairedPolicyOutcome],
) -> tuple[PairedPolicyGroupSummary, ...]:
    """Summarize paired return-status transitions and route reductions across policies."""
    keys = sorted({(item.condition_policy, item.reference_policy, item.group) for item in pairs})
    summaries: list[PairedPolicyGroupSummary] = []
    for condition, reference, group in keys:
        members = [
            item
            for item in pairs
            if (item.condition_policy, item.reference_policy, item.group)
            == (condition, reference, group)
        ]
        arrivals = [
            item.arrival_reduction_s for item in members if item.arrival_reduction_s is not None
        ]
        waiting = [
            item.waiting_reduction_s for item in members if item.waiting_reduction_s is not None
        ]
        distances = [
            item.distance_reduction_m for item in members if item.distance_reduction_m is not None
        ]
        detours = [
            item.detour_reduction_m for item in members if item.detour_reduction_m is not None
        ]
        summaries.append(
            PairedPolicyGroupSummary(
                condition_policy=condition,
                reference_policy=reference,
                group=group,
                paired_requests=len(members),
                newly_returned_count=sum(item.path_return_gain == 1 for item in members),
                no_longer_returned_count=sum(item.path_return_gain == -1 for item in members),
                neither_returned_count=sum(
                    not item.condition_returned and not item.reference_returned for item in members
                ),
                common_returned_count=sum(item.common_returned for item in members),
                mean_path_return_gain=mean(item.path_return_gain for item in members),
                mean_arrival_reduction_s_common=_mean(arrivals),
                median_arrival_reduction_s_common=_median(arrivals),
                mean_waiting_reduction_s_common=_mean(waiting),
                mean_distance_reduction_m_common=_mean(distances),
                mean_detour_reduction_m_common=_mean(detours),
            )
        )
    return tuple(summaries)


