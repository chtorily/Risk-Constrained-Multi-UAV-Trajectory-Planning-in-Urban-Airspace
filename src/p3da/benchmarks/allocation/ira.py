"""Discrete Ono-Williams IRA budget allocation adapter over fixed admission order."""

from __future__ import annotations
from p3da.benchmarks.allocation.common import trajectory_objective as _objective_total,merge_metrics as _sum_metrics
from dataclasses import dataclass
from dataclasses import replace
import math
import time
from typing import TYPE_CHECKING
from typing import Mapping
from typing import Sequence
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFMetrics
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_core import summarize_paths
from p3da.occupancy import SharedOccupancyField
from p3da.probability import DiagonalGaussianModel
from p3da.probability import SupportPolicy
from p3da.risk import FleetRiskBudget
from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint
from p3da.trajectory import Trajectory
from p3da.benchmarks.allocation.reference_demand import AllocationIteration
from p3da.benchmarks.allocation.reference_demand import resolve_models_by_agent
from p3da.benchmarks.allocation.reference_demand import support_tail_mass_for_budget




if TYPE_CHECKING:
    from p3da.benchmarks.solver_dispatch import SolverOutcome


ALLOCATION_ALGORITHM = "ono_williams_2008_ira_discrete_adapter"


@dataclass(frozen=True, slots=True)
class IRAAllocationIteration(AllocationIteration):
    """Allocation trace entry recording IRA active-set state and stopping reason."""

    algorithm: str = ALLOCATION_ALGORITHM
    active_constraints: int | None = None
    inactive_constraints: int | None = None
    alpha: float | None = None
    stop_reason: str | None = None
    initialization_feasible: bool = False
    budget_updates: int = 0


@dataclass(frozen=True, slots=True)
class IRAUpdate:
    """Result of one discrete IRA slack-reallocation step."""

    limits: tuple[float, ...]
    active_indices: tuple[int, ...]
    inactive_indices: tuple[int, ...]
    alpha: float
    stop_reason: str | None


def ira_alpha(iteration: int) -> float:
    """Return the Ono-Williams relaxation factor 0.7 * 0.98**iteration."""
    if not isinstance(iteration, int) or isinstance(iteration, bool) or iteration < 0:
        raise ValueError("iteration must be a non-negative integer")
    return 0.7 * 0.98**iteration


def _is_active(risk: float, limit: float) -> bool:
    """Test constraint activity within an 8-ULP tolerance."""
    return abs(risk - limit) <= 8.0 * max(math.ulp(risk), math.ulp(limit))


def update_ira_limits(
    limits: Sequence[float],
    risks: Sequence[float],
    total_budget: float,
    iteration: int,
) -> IRAUpdate:
    """Reallocate slack from inactive to active risk constraints under fixed total_budget."""
    if len(limits) != len(risks) or not limits:
        raise ValueError("limits and risks must be non-empty sequences of equal length")
    if not math.isfinite(total_budget) or total_budget < 0.0:
        raise ValueError("total_budget must be finite and non-negative")
    if any(not math.isfinite(value) or value < 0.0 for value in (*limits, *risks)):
        raise ValueError("limits and risks must be finite and non-negative")
    if math.fsum(limits) > total_budget:
        raise ValueError("Sum of limits cannot exceed total_budget")
    if any(risk > limit for risk, limit in zip(risks, limits)):
        raise ValueError("Observed conservative risk cannot exceed its allocated limit")

    active = tuple(
        index for index, pair in enumerate(zip(risks, limits)) if _is_active(pair[0], pair[1])
    )
    active_set = set(active)
    inactive = tuple(index for index in range(len(limits)) if index not in active_set)
    alpha = ira_alpha(iteration)
    if not active:
        return IRAUpdate(tuple(limits), active, inactive, alpha, "no_active_constraints")
    if not inactive:
        return IRAUpdate(tuple(limits), active, inactive, alpha, "all_constraints_active")

    updated = list(limits)
    for index in inactive:
        updated[index] = alpha * limits[index] + (1.0 - alpha) * risks[index]
    residual = total_budget - math.fsum(updated)
    share = residual / len(active)
    for index in active:
        updated[index] += share
    # Round active limits downward only until floating summation does not exceed total_budget.
    while math.fsum(updated) > total_budget:
        index = max(active, key=lambda item: updated[item])
        reduced = math.nextafter(updated[index], 0.0)
        if reduced == updated[index]:
            raise ArithmeticError("Unable to round IRA risk limits downward within budget")
        updated[index] = reduced
    return IRAUpdate(tuple(updated), active, inactive, alpha, None)


def _budget_from_limits(
    order: Sequence[str],
    limits: Sequence[float],
    delta_fleet: float,
    checks: int,
) -> FleetRiskBudget:
    """Encode flattened per-checkpoint limits into a normalized FleetRiskBudget."""
    later = tuple(order[1:])
    if len(limits) != len(later) * checks:
        raise ValueError("Flat limit length mismatches follower agents x checks")
    rows = {
        agent_id: tuple(limits[index * checks : (index + 1) * checks])
        for index, agent_id in enumerate(later)
    }
    requested_totals = {agent_id: math.fsum(row) for agent_id, row in rows.items()}
    weight_sum = math.fsum(requested_totals.values()) / delta_fleet
    scale = math.nextafter(1.0, 0.0) if weight_sum > 1.0 else 1.0
    weights = {order[0]: 0.0}
    checkpoint_weights: dict[str, tuple[float, ...]] = {}
    for agent_id in later:
        row = tuple(value * scale for value in rows[agent_id])
        total = math.fsum(row)
        weights[agent_id] = total / delta_fleet
        if total > 0.0:
            local = tuple(value / total for value in row)
            if math.fsum(local) > 1.0:
                local_scale = math.nextafter(1.0, 0.0) / math.fsum(local)
                local = tuple(value * local_scale for value in local)
            checkpoint_weights[agent_id] = local
        else:
            checkpoint_weights[agent_id] = (0.0,) * checks
    return FleetRiskBudget(delta_fleet, weights, checkpoint_weights)


def _checkpoint_weight_trace(
    budget: FleetRiskBudget,
    order: Sequence[str],
    checks: int,
) -> tuple[tuple[str, tuple[float, ...]], ...]:
    return tuple(
        (agent_id, budget.path_budget(agent_id, checks).checkpoint_weights or ())
        for agent_id in order
    )


def _decode_budget_limits(
    budget: FleetRiskBudget,
    order: Sequence[str],
    checks: int,
) -> tuple[float, ...]:
    return tuple(
        budget.path_budget(agent_id, checks).local_limit_for_ordinal(ordinal)
        for agent_id in order[1:]
        for ordinal in range(checks)
    )


def _conservative_checkpoint_risks(
    requests: Sequence[MAPFRequest],
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    models: Mapping[str, DiagonalGaussianModel],
    support: float,
    deadline: float,
) -> tuple[float, ...]:
    """Recompute per-checkpoint conservative occupancy risk across full horizon paths."""
    field = SharedOccupancyField()
    temporal = TemporalGrid(config.step_duration_s, 2)
    risks: list[float] = []
    for request in requests:
        voxels = paths[request.agent_id].voxels
        trajectory = Trajectory(
            tuple(
                TimedWaypoint(step, config.navigation_grid.lattice.center(voxel))
                for step, voxel in enumerate(voxels)
            )
        )
        distributions = {}
        row: list[float] = []
        for sample in trajectory.checkpoint_samples(temporal, config.horizon_step):
            if time.perf_counter() >= deadline:
                raise MAPFTimeout("IRA conservative risk evaluation reached shared wall deadline")
            distribution = models[request.agent_id].distribution(
                sample.position_m,
                config.navigation_grid.lattice,
                SupportPolicy(support),
            )
            distributions[sample.check_index] = distribution
            row.append(
                field.evaluate_candidate(sample.check_index, distribution).conservative_upper_bound
            )
        if len(row) != temporal.maximum_path_checks(config.horizon_step):
            raise RuntimeError("IRA checkpoint risk reconstruction did not cover all horizon checks")
        if request != requests[0]:
            risks.extend(row)
        field.inject_agent(request.agent_id, distributions)
    return tuple(risks)


def run_ira_method(
    method: str,
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    model: DiagonalGaussianModel,
    delta_fleet: float,
    repair_attempts: int,
    *,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    maximum_certificate_error_fraction: float = 0.01,
) -> SolverOutcome:
    """Execute uniform initialization followed by iterative discrete IRA budget reallocation."""
    from p3da.benchmarks.solver_dispatch import SolverOutcome, run_p3da_fleet

    if method != "full_p3da" or repair_attempts != 0:
        raise ValueError("IRA adapter supports full_p3da with repair_attempts=0 only")
    if not requests:
        raise ValueError("IRA planning requires at least one request")
    uncertainties = resolve_models_by_agent(requests, model, models_by_agent)
    started = time.perf_counter()
    deadline = started + config.maximum_wall_time_s
    temporal = TemporalGrid(config.step_duration_s, 2)
    checks = temporal.maximum_path_checks(config.horizon_step)
    order = tuple(request.agent_id for request in requests)
    later_share = 0.0 if len(order) == 1 else math.nextafter(1.0 / (len(order) - 1), 0.0)
    checkpoint_share = math.nextafter(1.0 / checks, 0.0)
    initial_budget = FleetRiskBudget(
        delta_fleet,
        {agent_id: 0.0 if index == 0 else later_share for index, agent_id in enumerate(order)},
        {
            agent_id: ((0.0,) * checks if index == 0 else (checkpoint_share,) * checks)
            for index, agent_id in enumerate(order)
        },
    )
    support = support_tail_mass_for_budget(
        initial_budget,
        checks,
        maximum_certificate_error_fraction=maximum_certificate_error_fraction,
    )
    limits = _decode_budget_limits(initial_budget, order, checks)
    initial = run_p3da_fleet(
        requests,
        config,
        model,
        delta_fleet,
        0,
        models_by_agent=uncertainties,
        allocation_budget=initial_budget,
        maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        deadline_monotonic_s=deadline,
    )
    work = [initial]
    trace: list[IRAAllocationIteration] = [
        IRAAllocationIteration(
            iteration=0,
            stage="ira_uniform_initialization",
            delta_fleet=delta_fleet,
            uniform_budget_share=0.0,
            fleet_weights=tuple(initial_budget.weights.items()),
            checkpoint_weights=_checkpoint_weight_trace(initial_budget, order, checks),
            support_tail_mass=support,
            status=initial.status,
            planned_agents=len(initial.paths),
            objective_total=_objective_total(initial.paths, config),
            selected=initial.online_risk_qualified_complete,
            elapsed_total_s=time.perf_counter() - started,
            fleet_union_bound=initial.online_fleet_union_bound,
            risk_qualified_complete=initial.online_risk_qualified_complete,
            active_constraints=None,
            inactive_constraints=None,
            alpha=None,
            initialization_feasible=initial.online_risk_qualified_complete,
        )
    ]
    if not initial.online_risk_qualified_complete:
        trace[-1] = replace(trace[-1], stop_reason="initialization_incomplete")
        return replace(initial, allocation_budget=initial_budget, allocation_trace=tuple(trace))

    incumbent = initial
    incumbent_budget = initial_budget
    current_limits = limits
    stop_reason: str | None = None
    updates = 0
    iteration = 0
    while time.perf_counter() < deadline:
        try:
            risks = _conservative_checkpoint_risks(
                requests,
                incumbent.paths,
                config,
                uncertainties,
                support,
                deadline,
            )
        except MAPFTimeout:
            stop_reason = "optimization_deadline"
            break
        update = update_ira_limits(current_limits, risks, delta_fleet, iteration)
        if update.stop_reason is not None:
            stop_reason = update.stop_reason
            trace[-1] = replace(
                trace[-1],
                active_constraints=len(update.active_indices),
                inactive_constraints=len(update.inactive_indices),
                alpha=update.alpha,
                stop_reason=stop_reason,
                budget_updates=updates,
            )
            break
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            stop_reason = "optimization_deadline"
            break
        candidate_budget = _budget_from_limits(order, update.limits, delta_fleet, checks)
        candidate_support = support_tail_mass_for_budget(
            candidate_budget,
            checks,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
        candidate = run_p3da_fleet(
            requests,
            replace(config, maximum_wall_time_s=remaining),
            model,
            delta_fleet,
            0,
            models_by_agent=uncertainties,
            allocation_budget=candidate_budget,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            deadline_monotonic_s=deadline,
        )
        work.append(candidate)
        cost = _objective_total(candidate.paths, config)
        incumbent_cost = _objective_total(incumbent.paths, config)
        selected = (
            candidate.online_risk_qualified_complete
            and cost is not None
            and incumbent_cost is not None
            and cost < incumbent_cost
        )
        if selected:
            incumbent = candidate
            incumbent_budget = candidate_budget
        updates += 1
        trace.append(
            IRAAllocationIteration(
                iteration=iteration + 1,
                stage="ira_reallocation_replan",
                delta_fleet=delta_fleet,
                uniform_budget_share=0.0,
                fleet_weights=tuple(candidate_budget.weights.items()),
                checkpoint_weights=_checkpoint_weight_trace(candidate_budget, order, checks),
                support_tail_mass=candidate_support,
                status=candidate.status,
                planned_agents=len(candidate.paths),
                objective_total=cost,
                selected=selected,
                elapsed_total_s=time.perf_counter() - started,
                fleet_union_bound=candidate.online_fleet_union_bound,
                risk_qualified_complete=candidate.online_risk_qualified_complete,
                active_constraints=len(update.active_indices),
                inactive_constraints=len(update.inactive_indices),
                alpha=update.alpha,
                initialization_feasible=True,
                budget_updates=updates,
            )
        )
        if candidate.timed_out or time.perf_counter() >= deadline:
            stop_reason = "optimization_deadline"
            break
        if not candidate.online_risk_qualified_complete:
            stop_reason = "replan_incomplete"
            break
        if not selected:
            stop_reason = "cost_not_improved"
            break
        current_limits = _decode_budget_limits(candidate_budget, order, checks)
        support = candidate_support
        iteration += 1
    if stop_reason is None:
        stop_reason = "optimization_deadline"
    if trace:
        trace[-1] = replace(trace[-1], stop_reason=stop_reason, budget_updates=updates)
    elapsed = time.perf_counter() - started
    metrics = _sum_metrics(work, elapsed)
    return replace(
        incumbent,
        runtime_s=elapsed,
        timed_out=incumbent.timed_out,
        metrics=metrics,
        p3da_risk_queries=sum(outcome.p3da_risk_queries or 0 for outcome in work),
        p3da_risk_pruned_nodes=sum(outcome.p3da_risk_pruned_nodes or 0 for outcome in work),
        p3da_reopened_nodes=sum(outcome.p3da_reopened_nodes or 0 for outcome in work),
        p3da_obstacle_pruned_nodes=sum(outcome.p3da_obstacle_pruned_nodes or 0 for outcome in work),
        p3da_kinematic_pruned_nodes=sum(outcome.p3da_kinematic_pruned_nodes or 0 for outcome in work),
        p3da_separation_pruned_nodes=sum(outcome.p3da_separation_pruned_nodes or 0 for outcome in work),
        p3da_total_pruned_nodes=sum(outcome.p3da_total_pruned_nodes or 0 for outcome in work),
        allocation_budget=incumbent_budget,
        allocation_trace=tuple(trace),
        p3da_initial_attempt_planned_agents=sum(
            outcome.p3da_initial_attempt_planned_agents or 0 for outcome in work
        ),
        p3da_priority_repair_attempts=sum(
            outcome.p3da_priority_repair_attempts or 0 for outcome in work
        ),
    )
