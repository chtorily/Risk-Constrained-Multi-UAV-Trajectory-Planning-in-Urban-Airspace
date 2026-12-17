"""Per-agent uncertainty models, reference-demand budget iteration, and numerical certificate checks."""

from __future__ import annotations
from p3da.benchmarks.allocation.common import trajectory_objective as _objective_total,merge_metrics as _sum_metrics
from dataclasses import dataclass
from dataclasses import replace
import math
from pathlib import Path
import time
from typing import TYPE_CHECKING
from typing import Mapping
from typing import Sequence
from typing import cast
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_core import summarize_paths
from p3da.occupancy import SharedOccupancyField
from p3da.probability import DiagonalGaussianModel
from p3da.probability import OccupancyDistribution
from p3da.probability import SupportPolicy
from p3da.risk import FleetRiskBudget
from p3da.risk import support_tail_mass_for_uniform_fleet_budget
from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint
from p3da.trajectory import Trajectory




if TYPE_CHECKING:
    from p3da.benchmarks.solver_dispatch import SolverOutcome


ALLOCATION_ALGORITHM = "reference_demand_weighted_budget_iteration"


UNIFORM_BUDGET_SHARE = 0.1


MAXIMUM_BUDGET_UPDATES = 2


@dataclass(frozen=True, slots=True)
class AllocationIteration:
    """Serializable allocation trace entry for one reference or replanning iteration."""

    iteration: int
    stage: str
    delta_fleet: float
    uniform_budget_share: float
    fleet_weights: tuple[tuple[str, float], ...]
    checkpoint_weights: tuple[tuple[str, tuple[float, ...]], ...]
    support_tail_mass: float
    status: str
    planned_agents: int
    objective_total: float | None
    selected: bool
    elapsed_total_s: float
    fleet_union_bound: float | None = None
    risk_qualified_complete: bool = False


def resolve_models_by_agent(
    requests: Sequence[MAPFRequest],
    model: DiagonalGaussianModel,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None,
) -> dict[str, DiagonalGaussianModel]:
    """Bind per-agent uncertainty models to requests, defaulting to a homogeneous model."""
    identifiers = tuple(request.agent_id for request in requests)
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Request agent_id values must be unique")
    if models_by_agent is None:
        return dict.fromkeys(identifiers, model)
    if set(models_by_agent) != set(identifiers):
        raise ValueError("models_by_agent must match the exact set of request agent_ids")
    if any(not isinstance(value, DiagonalGaussianModel) for value in models_by_agent.values()):
        raise TypeError("All models_by_agent entries must be DiagonalGaussianModel instances")
    return dict(models_by_agent)


def support_tail_mass_for_budget(
    budget: FleetRiskBudget,
    maximum_checks: int,
    *,
    maximum_certificate_error_fraction: float = 0.01,
) -> float:
    """Bound Gaussian truncation tail mass from the smallest positive checkpoint risk allowance."""
    count = len(budget.weights)
    if count <= 1:
        return 1.0e-8
    positive = tuple(agent_id for agent_id, weight in budget.weights.items() if weight > 0.0)
    if not positive:
        raise ValueError("Multi-agent positive budget requires at least one follower allocation")
    # Preserve exact uniform-budget floating rounding when checkpoint weights are uniform.
    uniform_weight = 1.0 / (count - 1)
    if not budget.checkpoint_weights and all(
        budget.weights[agent_id] == uniform_weight for agent_id in positive
    ):
        return support_tail_mass_for_uniform_fleet_budget(
            budget.delta_fleet,
            count,
            maximum_checks,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            tail_error_share=0.5,
            maximum_tail_mass=1.0e-8,
        )
    smallest = min(
        budget.path_budget(agent_id, maximum_checks).minimum_local_limit for agent_id in positive
    )
    if smallest <= 0.0:
        raise ValueError("Non-lead checkpoint risk allowances must be strictly positive")
    return min(1.0e-8, 0.5 * maximum_certificate_error_fraction * smallest / count)


def build_reference_demand_budget(
    planning_order: Sequence[str],
    demands: Mapping[str, Sequence[float]],
    delta_fleet: float,
    maximum_checks: int,
    *,
    uniform_budget_share: float = UNIFORM_BUDGET_SHARE,
) -> FleetRiskBudget:
    """Normalize reference-path occupancy risk demands across follower agents and checkpoints."""
    order = tuple(planning_order)
    uniform = FleetRiskBudget.uniform(delta_fleet, order)
    if maximum_checks <= 0 or not 0.0 < uniform_budget_share <= 1.0:
        raise ValueError("maximum_checks must be positive and uniform_budget_share in (0, 1]")
    if len(order) == 1:
        return uniform
    if set(demands) != set(order):
        raise ValueError("demands must cover every agent in planning_order")
    values = {agent_id: tuple(demands[agent_id]) for agent_id in order}
    if any(len(row) != maximum_checks for row in values.values()):
        raise ValueError("Each demand vector must match maximum_checks")
    if any(not math.isfinite(value) or value < 0.0 for row in values.values() for value in row):
        raise ValueError("Reference risk demands must be finite and non-negative")
    total = math.fsum(value for agent_id in order[1:] for value in values[agent_id])
    if total == 0.0:
        return uniform
    flat_weights: dict[str, tuple[float, ...]] = {}
    baseline = uniform_budget_share / ((len(order) - 1) * maximum_checks)
    for agent_id in order[1:]:
        flat_weights[agent_id] = tuple(
            baseline + (1.0 - uniform_budget_share) * value / total for value in values[agent_id]
        )
    # Round down via nextafter so floating summation remains <= 1.0 strictly.
    weight_sum = math.fsum(value for row in flat_weights.values() for value in row)
    scale = math.nextafter(1.0, 0.0) / max(1.0, weight_sum)
    fleet_weights = {order[0]: 0.0}
    checkpoint_weights: dict[str, tuple[float, ...]] = {}
    for agent_id, row in flat_weights.items():
        scaled = tuple(value * scale for value in row)
        agent_weight = math.fsum(scaled)
        fleet_weights[agent_id] = agent_weight
        local = tuple(value / agent_weight for value in scaled)
        local_scale = math.nextafter(1.0, 0.0) / max(1.0, math.fsum(local))
        checkpoint_weights[agent_id] = tuple(value * local_scale for value in local)
    return FleetRiskBudget(delta_fleet, fleet_weights, checkpoint_weights)


def reference_risk_demands(
    requests: Sequence[MAPFRequest],
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    models_by_agent: Mapping[str, DiagonalGaussianModel],
    support_policy: SupportPolicy,
    deadline_monotonic_s: float,
) -> dict[str, tuple[float, ...]]:
    """Evaluate per-checkpoint occupancy collision risk along existing reference trajectories."""
    if set(paths) != {request.agent_id for request in requests}:
        raise ValueError("Reference paths must cover every agent in requests")
    field = SharedOccupancyField()
    temporal = TemporalGrid(config.step_duration_s, 2)
    demands: dict[str, tuple[float, ...]] = {}
    for request in requests:
        trajectory = Trajectory(
            tuple(
                TimedWaypoint(step, config.navigation_grid.lattice.center(voxel))
                for step, voxel in enumerate(paths[request.agent_id].voxels)
            )
        )
        distributions: dict[int, OccupancyDistribution] = {}
        row: list[float] = []
        for sample in trajectory.checkpoint_samples(temporal, config.horizon_step):
            if time.perf_counter() >= deadline_monotonic_s:
                raise MAPFTimeout("Reference risk demand evaluation exceeded wall deadline")
            distribution = models_by_agent[request.agent_id].distribution(
                sample.position_m,
                config.navigation_grid.lattice,
                support_policy,
            )
            distributions[sample.check_index] = distribution
            row.append(field.evaluate_candidate(sample.check_index, distribution).model_risk)
        demands[request.agent_id] = tuple(row)
        field.inject_agent(request.agent_id, distributions)
    return demands


def _is_better_outcome(
    candidate: SolverOutcome,
    incumbent: SolverOutcome | None,
    config: MAPFConfig,
) -> bool:
    """Prefer more planned paths, breaking ties by lower composite trajectory objective."""
    if incumbent is None or len(candidate.paths) > len(incumbent.paths):
        return True
    if len(candidate.paths) < len(incumbent.paths):
        return False
    candidate_cost = _objective_total(candidate.paths, config)
    incumbent_cost = _objective_total(incumbent.paths, config)
    return (
        candidate_cost is not None
        and incumbent_cost is not None
        and candidate_cost < incumbent_cost
    )


def run_adaptive_method(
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
    """Run independent reference planning followed by bounded demand-weighted budget updates."""
    from p3da.benchmarks.solver_dispatch import run_p3da_fleet, _run_sequential_astar

    if method != "full_p3da" or repair_attempts != 0:
        raise ValueError("Adaptive allocation requires method='full_p3da' and repair_attempts=0")
    uncertainties = resolve_models_by_agent(requests, model, models_by_agent)
    started = time.perf_counter()
    deadline = started + config.maximum_wall_time_s
    checks = TemporalGrid(config.step_duration_s, 2).maximum_path_checks(config.horizon_step)
    order = tuple(request.agent_id for request in requests)
    uniform = FleetRiskBudget.uniform(delta_fleet, order)
    support = support_tail_mass_for_budget(
        uniform,
        checks,
        maximum_certificate_error_fraction=maximum_certificate_error_fraction,
    )
    reference = _run_sequential_astar(
        "independent_astar",
        requests,
        config,
        coordinated=False,
        deadline_monotonic_s=deadline,
    )
    trace: list[AllocationIteration] = [
        AllocationIteration(
            -1,
            "independent_nominal_reference",
            delta_fleet,
            UNIFORM_BUDGET_SHARE,
            tuple(uniform.weights.items()),
            (),
            support,
            reference.status,
            len(reference.paths),
            _objective_total(reference.paths, config),
            False,
            time.perf_counter() - started,
        )
    ]
    if len(reference.paths) != len(requests):
        return replace(
            reference,
            method=method,
            paths={},
            failure_codes=(*reference.failure_codes, "adaptive_reference_incomplete"),
            allocation_budget=uniform,
            allocation_trace=tuple(trace),
        )
    reference_paths = dict(reference.paths)
    best: SolverOutcome | None = None
    best_budget = uniform
    work: list[SolverOutcome] = [reference]
    budget = uniform
    for iteration in range(MAXIMUM_BUDGET_UPDATES + 1):
        try:
            demands = reference_risk_demands(
                requests,
                reference_paths,
                config,
                uncertainties,
                SupportPolicy(support),
                deadline,
            )
        except MAPFTimeout:
            break
        budget = build_reference_demand_budget(order, demands, delta_fleet, checks)
        support = support_tail_mass_for_budget(
            budget,
            checks,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
        remaining = deadline - time.perf_counter()
        if remaining <= 0.0:
            break
        candidate = run_p3da_fleet(
            requests,
            replace(config, maximum_wall_time_s=remaining),
            model,
            delta_fleet,
            0,
            models_by_agent=uncertainties,
            allocation_budget=budget,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            deadline_monotonic_s=deadline,
        )
        work.append(candidate)
        qualified = candidate.online_risk_qualified_complete
        selected = _is_better_outcome(candidate, best, config)
        if selected:
            best = candidate
            best_budget = budget
        trace.append(
            AllocationIteration(
                iteration,
                "reference_demand_budget_replan",
                delta_fleet,
                UNIFORM_BUDGET_SHARE,
                tuple(budget.weights.items()),
                tuple(cast(Mapping[str, tuple[float, ...]], budget.checkpoint_weights).items()),
                support,
                candidate.status,
                len(candidate.paths),
                _objective_total(candidate.paths, config),
                selected,
                time.perf_counter() - started,
                candidate.online_fleet_union_bound,
                qualified,
            )
        )
        reference_paths.update(candidate.paths)
        if candidate.timed_out or time.perf_counter() >= deadline:
            break
    if best is None:
        return replace(
            reference,
            method=method,
            status="timeout",
            paths={},
            timed_out=True,
            runtime_s=time.perf_counter() - started,
            failure_codes=("adaptive_reference_time_limit",),
            allocation_budget=uniform,
            allocation_trace=tuple(trace),
        )
    metrics = best.metrics
    if metrics is not None:
        merged = _sum_metrics(work, time.perf_counter() - started)
        if merged is not None:
            metrics = replace(
                metrics,
                wall_time_s=merged.wall_time_s,
                low_level_generated=merged.low_level_generated,
                low_level_expanded=merged.low_level_expanded,
                replans=merged.replans,
                peak_open_size=merged.peak_open_size,
            )
    return replace(
        best,
        runtime_s=time.perf_counter() - started,
        metrics=metrics,
        p3da_risk_queries=sum(outcome.p3da_risk_queries or 0 for outcome in work),
        p3da_risk_pruned_nodes=sum(outcome.p3da_risk_pruned_nodes or 0 for outcome in work),
        p3da_reopened_nodes=sum(outcome.p3da_reopened_nodes or 0 for outcome in work),
        p3da_obstacle_pruned_nodes=sum(outcome.p3da_obstacle_pruned_nodes or 0 for outcome in work),
        p3da_kinematic_pruned_nodes=sum(outcome.p3da_kinematic_pruned_nodes or 0 for outcome in work),
        p3da_separation_pruned_nodes=sum(
            outcome.p3da_separation_pruned_nodes or 0 for outcome in work
        ),
        p3da_total_pruned_nodes=sum(outcome.p3da_total_pruned_nodes or 0 for outcome in work),
        allocation_budget=best_budget,
        allocation_trace=tuple(trace),
    )
