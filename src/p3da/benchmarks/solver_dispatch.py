"""Core 14-method MAPF evaluation matrix, P3DA* dispatch, and independent offline risk audit."""

from __future__ import annotations
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Literal
from typing import Mapping
from typing import Sequence
from p3da.fleet import FleetFailurePolicy
from p3da.fleet import FleetPlanResult
from p3da.fleet import FleetStartConfigurationError
from p3da.fleet import plan_fleet
from p3da.geometry import SeparationConstraint
from p3da.geometry import minimum_synchronous_separation
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.mapf import ContinuousCBS
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_cbs import ContinuousECBS
from p3da.mapf_core import Deadline
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFMetrics
from p3da.mapf_core import MAPFResult
from p3da.mapf_core import MAPFStatus
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_core import summarize_paths
from p3da.mapf_low_level import ContinuousSpaceTimeAStar
from p3da.mapf_low_level import LowLevelQuery
from p3da.mapf_prioritized import ContinuousPBS
from p3da.mapf_prioritized import ContinuousWHCAStar
from p3da.mapf_prioritized import PrioritizedKinodynamicSIPP
from p3da.mapf_prioritized import WHCAConfig
from p3da.occupancy import SharedOccupancyField
from p3da.planner import AgentRequest
from p3da.planner import FailureReason
from p3da.planner import P3DAPlanner
from p3da.planner import PlannerConfig
from p3da.planner import PlannerWeights
from p3da.planner import PlanningContext
from p3da.probability import DiagonalGaussianModel
from p3da.probability import OccupancyDistribution
from p3da.probability import SupportPolicy
from p3da.reporting import AgentRiskAuditRecord
from p3da.reporting import make_agent_risk_audit_record
from p3da.reservations import NominalReservationTable
from p3da.reservations import VoxelShellConstraint
from p3da.risk import FleetRiskAudit
from p3da.risk import FleetRiskBudget
from p3da.risk import PairwiseFleetRiskAudit
from p3da.risk import PathRiskAudit
from p3da.risk import audit_fleet_risk
from p3da.risk import audit_pairwise_fleet_risk
from p3da.risk import audit_path_risk
from p3da.risk import support_tail_mass_for_uniform_fleet_budget
from p3da.timegrid import TemporalGrid
from p3da.trajectory import TimedWaypoint
from p3da.trajectory import Trajectory
from p3da.benchmarks.allocation.reference_demand import AllocationIteration
from p3da.benchmarks.allocation.reference_demand import resolve_models_by_agent
from p3da.benchmarks.allocation.reference_demand import support_tail_mass_for_budget
from p3da.benchmarks.scenarios import FleetScenario




METHODS: tuple[str, ...] = (
    "independent_astar",
    "cooperative_astar",
    "continuous_whca_star",
    "prioritized_kinodynamic_sipp",
    "continuous_cbs",
    "continuous_ecbs_w1.2",
    "continuous_pbs",
    "full_p3da",
    "risk_off_p3da",
    "fixed_buffer_p3da",
    "grid_shell_p3da",
    "cooperative_astar_repair",
    "risk_aware_pbs",
    "risk_aware_cbs",
)


_MAXIMUM_CERTIFICATE_ERROR_FRACTION = 0.01


_TAIL_ERROR_SHARE_OF_CERTIFICATE = 0.5


_MAXIMUM_SUPPORT_TAIL_MASS = 1.0e-8


@dataclass(frozen=True, slots=True)
class PathEvidence:
    """Ordered voxel path and canonical SHA-256 digest for one planned UAV."""

    agent_id: str
    waypoint_count: int
    path_sha256: str
    voxels: tuple[tuple[int, int, int], ...]


@dataclass(frozen=True, slots=True)
class MatrixResult:
    """Complete solver, kinematic, separation, and risk-audit outcome for one scenario task."""

    scenario_id: str
    seed: int
    agent_count: int
    method: str
    status: str
    requested_agents: int
    planned_agents: int
    path_return_rate: float
    scene_complete: bool
    risk_qualified_complete: bool
    continuous_separation_violations: int
    minimum_nominal_separation_m: float | None
    sum_of_arrival_steps: int | None
    makespan_steps: int | None
    total_distance_m: float | None
    total_wait_steps: int | None
    solver_runtime_s: float
    offline_risk_audit_runtime_s: float
    timed_out: bool
    low_level_generated: int | None
    low_level_expanded: int | None
    high_level_generated: int | None
    high_level_expanded: int | None
    conflict_checks: int | None
    replans: int | None
    window_iterations: int | None
    safe_interval_states: int | None
    peak_open_size: int | None
    p3da_risk_queries: int | None
    p3da_risk_pruned_nodes: int | None
    p3da_initial_attempt_planned_agents: int | None
    p3da_priority_repair_attempts: int | None
    p3da_final_planning_order: tuple[str, ...] | None
    maximum_local_model_risk: float | None
    maximum_local_conservative_risk: float | None
    maximum_union_bound: float | None
    fleet_union_bound: float
    fleet_budget_utilization: float
    fleet_budget_violations: int
    out_of_certificate_paths: int
    pairwise_model_union_bound: float
    pairwise_conservative_union_bound: float
    all_offline_risk_audits_accepted: bool | None
    per_agent_risk_audits: tuple[AgentRiskAuditRecord, ...]
    path_evidence: tuple[PathEvidence, ...]
    failure_codes: tuple[str, ...]
    total_generated_nodes: int | None = None
    total_expanded_nodes: int | None = None
    p3da_reopened_nodes: int | None = None
    p3da_obstacle_pruned_nodes: int | None = None
    p3da_kinematic_pruned_nodes: int | None = None
    p3da_separation_pruned_nodes: int | None = None
    p3da_total_pruned_nodes: int | None = None
    node_count_scope: str | None = None
    maximum_support_voxels: int | None = None
    maximum_tail_overlap_upper_bound: float | None = None
    maximum_numerical_error_upper_bound: float | None = None
    maximum_certificate_error_fraction: float | None = None
    allocation_mode: str = "uniform"
    allocation_algorithm: str = "uniform_position_and_checkpoint"
    uncertainty_stddevs_m: tuple[tuple[str, tuple[float, float, float]], ...] = ()
    risk_allocation_iterations: tuple[AllocationIteration, ...] = ()


@dataclass(frozen=True, slots=True)
class SolverOutcome:
    """Unified internal solver result prior to independent offline separation and risk audits."""

    method: str
    status: str
    paths: Mapping[str, MAPFPath]
    runtime_s: float
    timed_out: bool
    metrics: MAPFMetrics | None
    p3da_risk_queries: int | None
    p3da_risk_pruned_nodes: int | None
    p3da_initial_attempt_planned_agents: int | None
    p3da_priority_repair_attempts: int | None
    p3da_final_planning_order: tuple[str, ...] | None
    failure_codes: tuple[str, ...]
    p3da_reopened_nodes: int | None = None
    p3da_obstacle_pruned_nodes: int | None = None
    p3da_kinematic_pruned_nodes: int | None = None
    p3da_separation_pruned_nodes: int | None = None
    p3da_total_pruned_nodes: int | None = None
    allocation_budget: FleetRiskBudget | None = None
    allocation_trace: tuple[AllocationIteration, ...] = ()
    online_fleet_union_bound: float | None = None
    online_risk_qualified_complete: bool = False


def make_path_evidence(paths: Mapping[str, MAPFPath]) -> tuple[PathEvidence, ...]:
    """Hash each agent's discrete waypoint sequence into a deterministic SHA-256 record."""
    records: list[PathEvidence] = []
    for agent_id in sorted(paths):
        voxels = tuple(paths[agent_id].voxels)
        payload = json.dumps(voxels, ensure_ascii=True, separators=(",", ":")).encode("ascii")
        records.append(
            PathEvidence(
                agent_id=agent_id,
                waypoint_count=len(voxels),
                path_sha256=hashlib.sha256(payload).hexdigest(),
                voxels=voxels,
            )
        )
    return tuple(records)


def build_mapf_config(
    grid: NavigationGrid,
    horizon_step: int,
    maximum_wall_time_s: float,
    maximum_low_level_expansions: int = 500_000,
    maximum_high_level_expansions: int = 20_000,
) -> MAPFConfig:
    """Build shared grid, kinematic, horizon, and continuous separation settings."""
    return MAPFConfig(
        navigation_grid=grid,
        kinematic_limits=KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=10.0,
            maximum_climb_rate_mps=10.0,
            allow_hover=True,
        ),
        step_duration_s=2.0,
        horizon_step=horizon_step,
        separation_constraint=SeparationConstraint(15.0),
        maximum_wall_time_s=maximum_wall_time_s,
        maximum_low_level_expansions=maximum_low_level_expansions,
        maximum_high_level_expansions=maximum_high_level_expansions,
    )


def _p3da_context(
    grid: NavigationGrid,
    minimum_separation_m: float = 15.0,
    grid_shell_radius_voxels: int | None = None,
    *,
    support_tail_mass: float = _MAXIMUM_SUPPORT_TAIL_MASS,
) -> PlanningContext:
    return PlanningContext(
        navigation_grid=grid,
        temporal_grid=TemporalGrid(step_duration_s=2.0, checks_per_step=2),
        occupancy_field=SharedOccupancyField(),
        reservations=NominalReservationTable(
            SeparationConstraint(minimum_separation_m),
            None
            if grid_shell_radius_voxels is None
            else VoxelShellConstraint(
                grid.lattice,
                radius_voxels=grid_shell_radius_voxels,
                checks_per_step=2,
            ),
        ),
        kinematic_limits=KinematicLimits(
            maximum_speed_mps=10.0,
            maximum_acceleration_mps2=10.0,
            maximum_climb_rate_mps=10.0,
            allow_hover=True,
        ),
        support_policy=SupportPolicy(max_tail_mass=support_tail_mass),
    )


def _p3da_planner(
    horizon_step: int,
    maximum_expansions: int,
    *,
    enforce_model_risk_constraint: bool = True,
    maximum_certificate_error_fraction: float = _MAXIMUM_CERTIFICATE_ERROR_FRACTION,
) -> P3DAPlanner:
    return P3DAPlanner(
        PlannerConfig(
            horizon_step=horizon_step,
            minimum_goal_hold_steps=1,
            maximum_expansions=maximum_expansions,
            require_validated_numerics=True,
            maximum_numerical_error_fraction=maximum_certificate_error_fraction,
            enforce_model_risk_constraint=enforce_model_risk_constraint,
            use_heuristic=True,
            weights=PlannerWeights(
                time_cost_per_s=1.0,
                distance_cost_per_m=0.001,
                risk_cost=0.0,
            ),
        )
    )


def audit_continuous_separation(
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
) -> tuple[int, float | None]:
    """Count pairwise continuous-time separation violations and return minimum clearance."""
    identifiers = sorted(paths)
    violations = 0
    minimum: float | None = None
    for step in range(config.horizon_step):
        for first_index, first_id in enumerate(identifiers):
            first_path = paths[first_id]
            for second_id in identifiers[first_index + 1 :]:
                second_path = paths[second_id]
                audit = minimum_synchronous_separation(
                    config.navigation_grid.lattice.center(first_path.voxel_at(step)),
                    config.navigation_grid.lattice.center(first_path.voxel_at(step + 1)),
                    config.navigation_grid.lattice.center(second_path.voxel_at(step)),
                    config.navigation_grid.lattice.center(second_path.voxel_at(step + 1)),
                )
                minimum = (
                    audit.minimum_distance_m
                    if minimum is None
                    else min(minimum, audit.minimum_distance_m)
                )
                if not config.separation_constraint.accepts(audit):
                    violations += 1
    return violations, minimum


def _run_sequential_astar(
    method: str,
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    coordinated: bool,
    *,
    deadline_monotonic_s: float | None = None,
) -> SolverOutcome:
    """Run independent space-time A* or sequential fixed-order Cooperative A*."""
    deadline = Deadline(config.maximum_wall_time_s, deadline_monotonic_s=deadline_monotonic_s)
    low_level = ContinuousSpaceTimeAStar(config)
    paths: dict[str, MAPFPath] = {}
    generated = 0
    expanded = 0
    peak_open_size = 0
    replans = 0
    status = MAPFStatus.SOLVED
    failures: list[str] = []
    try:
        for request in requests:
            reserved = paths if coordinated else {}
            result = low_level.plan(LowLevelQuery(request, reserved_paths=reserved), deadline)
            generated += result.generated
            expanded += result.expanded
            peak_open_size = max(peak_open_size, result.peak_open_size)
            replans += 1
            if result.path is None:
                status = result.status
                failures.append(result.failure_reason or "low_level_failed")
                if coordinated:
                    break
                continue
            paths[request.agent_id] = result.path
        if len(paths) != len(requests) and status is MAPFStatus.SOLVED:
            status = MAPFStatus.INFEASIBLE
    except MAPFTimeout:
        status = MAPFStatus.TIMEOUT
        failures.append("wall_time_limit")
    metrics = MAPFMetrics(
        wall_time_s=deadline.elapsed_s,
        low_level_generated=generated,
        low_level_expanded=expanded,
        high_level_generated=None,
        high_level_expanded=None,
        conflict_checks=0,
        replans=replans,
        peak_open_size=peak_open_size,
    )
    return SolverOutcome(
        method=method,
        status=status.value,
        paths=paths,
        runtime_s=deadline.elapsed_s,
        timed_out=status is MAPFStatus.TIMEOUT,
        metrics=metrics,
        p3da_risk_queries=None,
        p3da_risk_pruned_nodes=None,
        p3da_initial_attempt_planned_agents=None,
        p3da_priority_repair_attempts=None,
        p3da_final_planning_order=None,
        failure_codes=tuple(failures),
    )


def _from_mapf_result(result: MAPFResult) -> SolverOutcome:
    return SolverOutcome(
        method=result.algorithm,
        status=result.status.value,
        paths=result.paths,
        runtime_s=result.metrics.wall_time_s,
        timed_out=result.status is MAPFStatus.TIMEOUT,
        metrics=result.metrics,
        p3da_risk_queries=None,
        p3da_risk_pruned_nodes=None,
        p3da_initial_attempt_planned_agents=None,
        p3da_priority_repair_attempts=None,
        p3da_final_planning_order=None,
        failure_codes=() if result.failure_reason is None else (result.failure_reason,),
    )


def _run_cbs(requests: Sequence[MAPFRequest], config: MAPFConfig) -> SolverOutcome:
    """Run legacy ContinuousCBS and adapt its CBSResult into SolverOutcome."""
    solver = ContinuousCBS(
        navigation_grid=config.navigation_grid,
        kinematic_limits=config.kinematic_limits,
        step_duration_s=config.step_duration_s,
        horizon_step=config.horizon_step,
        separation_constraint=config.separation_constraint,
        maximum_low_level_expansions=config.maximum_low_level_expansions,
        maximum_high_level_expansions=config.maximum_high_level_expansions,
        maximum_wall_time_s=config.maximum_wall_time_s,
    )
    result = solver.solve(requests)
    if result.success:
        status = MAPFStatus.SOLVED
        failure_codes: tuple[str, ...] = ()
    elif result.failure_reason == "wall_time_limit":
        status = MAPFStatus.TIMEOUT
        failure_codes = (result.failure_reason,)
    elif result.failure_reason in {"low_level_expansion_limit", "high_level_expansion_limit"}:
        status = MAPFStatus.EXPANSION_LIMIT
        failure_codes = (result.failure_reason,)
    else:
        status = MAPFStatus.INFEASIBLE
        failure_codes = () if result.failure_reason is None else (result.failure_reason,)
    metrics = MAPFMetrics(
        wall_time_s=result.metrics.wall_time_s,
        low_level_generated=0,
        low_level_expanded=result.metrics.low_level_expanded,
        high_level_generated=result.metrics.generated_high_level_nodes,
        high_level_expanded=result.metrics.high_level_expanded,
        conflict_checks=result.metrics.high_level_expanded,
        replans=0,
    )
    return SolverOutcome(
        method="continuous_cbs",
        status=status.value,
        paths=result.paths,
        runtime_s=result.metrics.wall_time_s,
        timed_out=status is MAPFStatus.TIMEOUT,
        metrics=metrics,
        p3da_risk_queries=None,
        p3da_risk_pruned_nodes=None,
        p3da_initial_attempt_planned_agents=None,
        p3da_priority_repair_attempts=None,
        p3da_final_planning_order=None,
        failure_codes=failure_codes,
    )


def _trajectory_to_mapf_path(trajectory: Trajectory, grid: NavigationGrid) -> MAPFPath:
    return MAPFPath(
        tuple(grid.lattice.index_of(waypoint.position_m) for waypoint in trajectory.waypoints)
    )


def next_priority_repair_order(
    requests: Sequence[AgentRequest],
    results: Mapping[str, tuple[bool,FailureReason | None]],
    seen_orders: set[tuple[str, ...]],
    failure_counts: Mapping[str, int],
    cumulative_failure_expansions: Mapping[str, int],
) -> tuple[AgentRequest, ...] | None:
    """Compute the next deterministic priority permutation prioritizing failed agents."""
    original_index = {request.agent_id: index for index, request in enumerate(requests)}
    failure_priority = {
        FailureReason.WALL_TIME_LIMIT: 5,
        FailureReason.OPEN_EXHAUSTED: 4,
        FailureReason.EXPANSION_LIMIT: 4,
        FailureReason.START_SEPARATION: 3,
        FailureReason.START_RISK: 2,
        FailureReason.INVALID_REQUEST: 1,
    }
    currently_failed = [
        request for request in requests if not results[request.agent_id][0]
    ]
    if not currently_failed:
        return None
    ranked = sorted(
        requests,
        key=lambda request: (
            -failure_counts.get(request.agent_id, 0),
            -cumulative_failure_expansions.get(request.agent_id, 0),
            -failure_priority.get(results[request.agent_id][1], 0),
            original_index[request.agent_id],
        ),
    )

    candidates: list[tuple[AgentRequest, ...]] = [tuple(ranked)]
    currently_failed.sort(
        key=lambda request: (
            -failure_counts.get(request.agent_id, 0),
            -cumulative_failure_expansions.get(request.agent_id, 0),
            original_index[request.agent_id],
        )
    )
    for failed_request in currently_failed:
        candidates.append(
            (failed_request, *(request for request in ranked if request != failed_request))
        )

    if len(ranked) > 2:
        for offset in range(1, len(ranked) - 1):
            candidates.append(tuple((ranked[0], *ranked[offset + 1 :], *ranked[1 : offset + 1])))

    for candidate in candidates:
        candidate_ids = tuple(request.agent_id for request in candidate)
        if candidate_ids not in seen_orders:
            return candidate
    return None


def run_p3da_fleet(
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    model: DiagonalGaussianModel,
    delta_fleet: float,
    maximum_priority_repair_attempts: int,
    *,
    method: str = "full_p3da",
    enforce_model_risk_constraint: bool = True,
    minimum_separation_m: float = 15.0,
    grid_shell_radius_voxels: int | None = None,
    maximum_certificate_error_fraction: float = _MAXIMUM_CERTIFICATE_ERROR_FRACTION,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    allocation_budget: FleetRiskBudget | None = None,
    deadline_monotonic_s: float | None = None,
) -> SolverOutcome:
    """Run P3DA* sequential fleet planning with bounded failure-first priority repair."""
    started_at = time.perf_counter()
    uncertainties = resolve_models_by_agent(requests, model, models_by_agent)
    if allocation_budget is not None and maximum_priority_repair_attempts != 0:
        raise ValueError(
            "Explicit allocation_budget runs require maximum_priority_repair_attempts == 0"
        )
    fixed_order_requests = tuple(
        AgentRequest(
            request.agent_id,
            request.start,
            request.goal,
            delta_i=0.0,
            initial_velocity_mps=request.initial_velocity_mps,
        )
        for request in requests
    )
    current_requests = fixed_order_requests
    seen_orders = {tuple(request.agent_id for request in fixed_order_requests)}
    best_fleet: FleetPlanResult | None = None
    best_requests = fixed_order_requests
    best_planned_agents = -1
    initial_attempt_planned_agents = 0
    priority_repair_attempts = 0
    total_planner_calls = 0
    total_generated_nodes = 0
    total_expanded_nodes = 0
    total_reopened_nodes = 0
    peak_open_size = 0
    total_obstacle_pruned_nodes = 0
    total_kinematic_pruned_nodes = 0
    total_separation_pruned_nodes = 0
    total_risk_queries = 0
    total_risk_pruned_nodes = 0
    failure_counts = {request.agent_id: 0 for request in fixed_order_requests}
    cumulative_failure_expansions = {request.agent_id: 0 for request in fixed_order_requests}
    absolute_deadline_s = (
        started_at + config.maximum_wall_time_s
        if deadline_monotonic_s is None
        else deadline_monotonic_s
    )
    wall_time_limit_hit = False
    maximum_checks = TemporalGrid(step_duration_s=2.0, checks_per_step=2).maximum_path_checks(
        config.horizon_step
    )
    support_tail_mass = (
        support_tail_mass_for_uniform_fleet_budget(
            delta_fleet,
            len(fixed_order_requests),
            maximum_checks,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            tail_error_share=_TAIL_ERROR_SHARE_OF_CERTIFICATE,
            maximum_tail_mass=_MAXIMUM_SUPPORT_TAIL_MASS,
        )
        if enforce_model_risk_constraint
        else _MAXIMUM_SUPPORT_TAIL_MASS
    )

    for attempt_index in range(maximum_priority_repair_attempts + 1):
        fleet_budget = (
            (
                allocation_budget
                or FleetRiskBudget.uniform(
                    delta_fleet,
                    tuple(request.agent_id for request in current_requests),
                )
            )
            if enforce_model_risk_constraint
            else None
        )
        if fleet_budget is not None and allocation_budget is not None:
            support_tail_mass = support_tail_mass_for_budget(
                fleet_budget,
                maximum_checks,
                maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            )
        budgeted_requests = tuple(
            AgentRequest(
                agent_id=request.agent_id,
                start=request.start,
                goal=request.goal,
                delta_i=0.0 if fleet_budget is None else fleet_budget.allocated_risk(request.agent_id),
                start_step=request.start_step,
                initial_velocity_mps=request.initial_velocity_mps,
            )
            for request in current_requests
        )
        planner = (
            _p3da_planner(
                config.horizon_step,
                config.maximum_low_level_expansions,
                maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            )
            if enforce_model_risk_constraint
            else _p3da_planner(
                config.horizon_step,
                config.maximum_low_level_expansions,
                enforce_model_risk_constraint=False,
                maximum_certificate_error_fraction=maximum_certificate_error_fraction,
            )
        )
        context = _p3da_context(
            config.navigation_grid,
            minimum_separation_m,
            grid_shell_radius_voxels,
            support_tail_mass=support_tail_mass,
        )
        try:
            fleet = plan_fleet(
                budgeted_requests,
                uncertainties,
                planner,
                context,
                # Evaluate all requests in each permutation so repair selection compares full counts.
                failure_policy=FleetFailurePolicy.CONTINUE,
                fleet_budget=fleet_budget,
                deadline_monotonic_s=absolute_deadline_s,
            )
        except FleetStartConfigurationError as exc:
            runtime_s = time.perf_counter() - started_at
            return SolverOutcome(
                method=method,
                status=MAPFStatus.INFEASIBLE.value,
                paths={},
                runtime_s=runtime_s,
                timed_out=False,
                metrics=MAPFMetrics(
                    wall_time_s=runtime_s,
                    low_level_generated=0,
                    low_level_expanded=0,
                    high_level_generated=None,
                    high_level_expanded=None,
                    conflict_checks=0,
                    replans=0,
                    peak_open_size=0,
                ),
                p3da_risk_queries=0,
                p3da_risk_pruned_nodes=0,
                p3da_initial_attempt_planned_agents=0,
                p3da_priority_repair_attempts=0,
                p3da_final_planning_order=tuple(
                    request.agent_id for request in budgeted_requests
                ),
                failure_codes=(f"initial_configuration_separation_infeasible:{exc.agent_id}",),
                p3da_reopened_nodes=0,
                p3da_obstacle_pruned_nodes=0,
                p3da_kinematic_pruned_nodes=0,
                p3da_separation_pruned_nodes=0,
                p3da_total_pruned_nodes=0,
            )
        planned_agents = len(fleet.committed_agent_ids)
        total_planner_calls += len(fleet.agent_results)
        total_generated_nodes += sum(
            result.metrics.generated_nodes for result in fleet.agent_results.values()
        )
        total_expanded_nodes += sum(
            result.metrics.expanded_nodes for result in fleet.agent_results.values()
        )
        total_reopened_nodes += sum(
            result.metrics.reopened_nodes for result in fleet.agent_results.values()
        )
        peak_open_size = max(
            peak_open_size,
            max((result.metrics.peak_open_size for result in fleet.agent_results.values()), default=0),
        )
        total_obstacle_pruned_nodes += sum(
            result.metrics.obstacle_pruned for result in fleet.agent_results.values()
        )
        total_kinematic_pruned_nodes += sum(
            result.metrics.kinematic_pruned for result in fleet.agent_results.values()
        )
        total_separation_pruned_nodes += sum(
            result.metrics.separation_pruned for result in fleet.agent_results.values()
        )
        total_risk_queries += sum(
            result.metrics.risk_queries for result in fleet.agent_results.values()
        )
        total_risk_pruned_nodes += sum(
            result.metrics.risk_pruned for result in fleet.agent_results.values()
        )
        for agent_id, result in fleet.agent_results.items():
            if not result.success:
                failure_counts[agent_id] += 1
                cumulative_failure_expansions[agent_id] += result.metrics.expanded_nodes
        if attempt_index == 0:
            initial_attempt_planned_agents = planned_agents
        if planned_agents > best_planned_agents:
            best_fleet = fleet
            best_requests = budgeted_requests
            best_planned_agents = planned_agents
        if fleet.all_succeeded:
            break
        wall_time_limit_hit = any(
            result.failure_reason is FailureReason.WALL_TIME_LIMIT
            for result in fleet.agent_results.values()
        )
        if wall_time_limit_hit:
            break
        if attempt_index >= maximum_priority_repair_attempts:
            break
        if time.perf_counter() >= absolute_deadline_s:
            break
        reordered_requests = next_priority_repair_order(
            budgeted_requests,
            {key: (result.success,result.failure_reason) for key,result in fleet.agent_results.items()},
            seen_orders,
            failure_counts,
            cumulative_failure_expansions,
        )
        if reordered_requests is None:
            break
        reordered_ids = tuple(request.agent_id for request in reordered_requests)
        seen_orders.add(reordered_ids)
        current_requests = reordered_requests
        priority_repair_attempts += 1

    if best_fleet is None:
        raise RuntimeError("P3DA* failed to produce any fleet plan outcome")
    paths = {
        agent_id: _trajectory_to_mapf_path(result.trajectory, config.navigation_grid)
        for agent_id, result in best_fleet.agent_results.items()
        if result.success and result.trajectory is not None
    }
    failures = tuple(
        sorted(
            f"{agent_id}:{result.failure_reason.value}"
            for agent_id, result in best_fleet.agent_results.items()
            if result.failure_reason is not None
        )
    )
    runtime_s = time.perf_counter() - started_at
    timed_out = wall_time_limit_hit or runtime_s > config.maximum_wall_time_s
    if timed_out:
        failures = tuple(sorted((*failures, "wall_time_limit")))
    complete = len(paths) == len(requests) and not timed_out
    total_pruned_nodes = (
        total_obstacle_pruned_nodes
        + total_kinematic_pruned_nodes
        + total_separation_pruned_nodes
        + total_risk_pruned_nodes
    )
    return SolverOutcome(
        method=method,
        status=(
            MAPFStatus.SOLVED.value
            if complete
            else (MAPFStatus.TIMEOUT.value if timed_out else MAPFStatus.INFEASIBLE.value)
        ),
        paths=paths,
        runtime_s=runtime_s,
        timed_out=timed_out,
        metrics=MAPFMetrics(
            wall_time_s=runtime_s,
            low_level_generated=total_generated_nodes,
            low_level_expanded=total_expanded_nodes,
            high_level_generated=None,
            high_level_expanded=None,
            conflict_checks=0,
            replans=total_planner_calls,
            peak_open_size=peak_open_size,
        ),
        p3da_risk_queries=total_risk_queries,
        p3da_risk_pruned_nodes=total_risk_pruned_nodes,
        p3da_initial_attempt_planned_agents=initial_attempt_planned_agents,
        p3da_priority_repair_attempts=priority_repair_attempts,
        p3da_final_planning_order=tuple(request.agent_id for request in best_requests),
        failure_codes=failures,
        p3da_reopened_nodes=total_reopened_nodes,
        p3da_obstacle_pruned_nodes=total_obstacle_pruned_nodes,
        p3da_kinematic_pruned_nodes=total_kinematic_pruned_nodes,
        p3da_separation_pruned_nodes=total_separation_pruned_nodes,
        p3da_total_pruned_nodes=total_pruned_nodes,
        allocation_budget=allocation_budget,
        online_fleet_union_bound=(
            None if best_fleet.fleet_risk_audit is None else best_fleet.fleet_risk_audit.union_bound
        ),
        online_risk_qualified_complete=complete and best_fleet.all_succeeded,
    )


def audit_offline_risk(
    requests: Sequence[MAPFRequest],
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    model: DiagonalGaussianModel,
    delta_fleet: float,
    maximum_certificate_error_fraction: float = _MAXIMUM_CERTIFICATE_ERROR_FRACTION,
    *,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    allocation_budget: FleetRiskBudget | None = None,
) -> tuple[
    tuple[AgentRiskAuditRecord, ...],
    FleetRiskAudit,
    PairwiseFleetRiskAudit,
    float,
]:
    """Recompute incremental co-occupancy audits independently after solver completion.

    Unlike online risk pruning (evaluated only along candidate prefixes during search), this audit
    evaluates every returned path across the entire planning horizon in `requests` order using the
    solver's `allocation_budget` (or uniform fallback). Unplanned agents are skipped from occupancy
    injection but tracked in `fleet_audit` / `risk_qualified_complete`.
    """
    started_at = time.perf_counter()
    field = SharedOccupancyField()
    temporal = TemporalGrid(step_duration_s=2.0, checks_per_step=2)
    maximum_checks = temporal.maximum_path_checks(config.horizon_step)
    uncertainties = resolve_models_by_agent(requests, model, models_by_agent)
    fleet_budget = allocation_budget or FleetRiskBudget.uniform(
        delta_fleet,
        tuple(request.agent_id for request in requests),
    )
    policy = SupportPolicy(
        max_tail_mass=support_tail_mass_for_budget(
            fleet_budget,
            maximum_checks,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    )
    records: list[AgentRiskAuditRecord] = []
    audits_by_agent: dict[str, PathRiskAudit] = {}
    distributions_by_agent: dict[str, Mapping[int, OccupancyDistribution]] = {}
    for request in requests:
        path = paths.get(request.agent_id)
        if path is None:
            continue
        trajectory = Trajectory(
            tuple(
                TimedWaypoint(main_step=step, position_m=config.navigation_grid.lattice.center(voxel))
                for step, voxel in enumerate(path.voxels)
            )
        )
        estimates = []
        distributions: dict[int, OccupancyDistribution] = {}
        for sample in trajectory.checkpoint_samples(temporal, hold_until_step=config.horizon_step):
            distribution = uncertainties[request.agent_id].distribution(
                sample.position_m,
                config.navigation_grid.lattice,
                policy,
            )
            distributions[sample.check_index] = distribution
            estimates.append(field.evaluate_candidate(sample.check_index, distribution))
        budget = fleet_budget.path_budget(request.agent_id, maximum_checks)
        audit = audit_path_risk(
            estimates,
            budget,
            require_validated_numerics=True,
            allowed_certificate_error_fraction=maximum_certificate_error_fraction,
        )
        records.append(
            make_agent_risk_audit_record(
                request.agent_id,
                audit,
                maximum_support_voxels=max(
                    (len(distribution.masses) for distribution in distributions.values()),
                    default=0,
                ),
                maximum_tail_overlap_upper_bound=max(
                    (estimate.tail_overlap_upper_bound for estimate in estimates),
                    default=0.0,
                ),
                maximum_numerical_error_upper_bound=max(
                    (estimate.numerical_error_upper_bound for estimate in estimates),
                    default=0.0,
                ),
            )
        )
        audits_by_agent[request.agent_id] = audit
        distributions_by_agent[request.agent_id] = distributions
        field.inject_agent(request.agent_id, distributions)
    return (
        tuple(records),
        audit_fleet_risk(audits_by_agent, fleet_budget),
        audit_pairwise_fleet_risk(distributions_by_agent),
        time.perf_counter() - started_at,
    )


def dispatch_solver(
    method: str,
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    model: DiagonalGaussianModel,
    delta_fleet: float,
    p3da_priority_repair_attempts: int,
    fixed_buffer_distance_m: float,
    grid_shell_radius_voxels: int,
    maximum_certificate_error_fraction: float,
    *,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    allocation_mode: Literal["uniform", "adaptive", "ira"] = "uniform",
    allocation_budget: FleetRiskBudget | None = None,
) -> SolverOutcome:
    """Dispatch exactly one solver implementation by stable method identifier."""
    if allocation_mode == "ira":
        from p3da.benchmarks.allocation.ira import run_ira_method

        return run_ira_method(
            method,
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            models_by_agent=models_by_agent,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if allocation_mode == "adaptive":
        from p3da.benchmarks.allocation.reference_demand import run_adaptive_method

        return run_adaptive_method(
            method,
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            models_by_agent=models_by_agent,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if method in ("cooperative_astar_repair", "risk_aware_pbs", "risk_aware_cbs"):
        from p3da.benchmarks.baselines.dispatch import run_baseline

        return run_baseline(
            method,
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            models_by_agent=models_by_agent,
            allocation_mode=allocation_mode,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if method == "independent_astar":
        return _run_sequential_astar(method, requests, config, coordinated=False)
    if method == "cooperative_astar":
        return _run_sequential_astar(method, requests, config, coordinated=True)
    if method == "continuous_whca_star":
        return _from_mapf_result(
            ContinuousWHCAStar(
                config,
                WHCAConfig(window_steps=8, commit_steps=1, rotate_priorities=False),
            ).solve(requests)
        )
    if method == "prioritized_kinodynamic_sipp":
        return _from_mapf_result(PrioritizedKinodynamicSIPP(config).solve(requests))
    if method == "continuous_cbs":
        return _run_cbs(requests, config)
    if method == "continuous_ecbs_w1.2":
        return _from_mapf_result(ContinuousECBS(config, weight=1.2).solve(requests))
    if method == "continuous_pbs":
        return _from_mapf_result(ContinuousPBS(config).solve(requests))
    if method == "full_p3da":
        return run_p3da_fleet(
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            method=method,
            models_by_agent=models_by_agent,
            allocation_budget=allocation_budget,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if method == "risk_off_p3da":
        return run_p3da_fleet(
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            method=method,
            enforce_model_risk_constraint=False,
            models_by_agent=models_by_agent,
            minimum_separation_m=15.0,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if method == "fixed_buffer_p3da":
        return run_p3da_fleet(
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            method=method,
            enforce_model_risk_constraint=False,
            models_by_agent=models_by_agent,
            minimum_separation_m=fixed_buffer_distance_m,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    if method == "grid_shell_p3da":
        return run_p3da_fleet(
            requests,
            config,
            model,
            delta_fleet,
            p3da_priority_repair_attempts,
            method=method,
            enforce_model_risk_constraint=False,
            models_by_agent=models_by_agent,
            minimum_separation_m=15.0,
            grid_shell_radius_voxels=grid_shell_radius_voxels,
            maximum_certificate_error_fraction=maximum_certificate_error_fraction,
        )
    raise ValueError(f"Unknown method identifier: {method}")


def run_matrix_method(
    scenario: FleetScenario,
    agent_count: int,
    method: str,
    grid: NavigationGrid,
    model: DiagonalGaussianModel,
    horizon_step: int,
    maximum_wall_time_s: float,
    delta_fleet: float,
    maximum_low_level_expansions: int = 500_000,
    maximum_high_level_expansions: int = 20_000,
    p3da_priority_repair_attempts: int = 1,
    fixed_buffer_distance_m: float = 30.0,
    grid_shell_radius_voxels: int = 1,
    maximum_certificate_error_fraction: float = _MAXIMUM_CERTIFICATE_ERROR_FRACTION,
    *,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    allocation_mode: Literal["uniform", "adaptive", "ira"] = "uniform",
) -> MatrixResult:
    """Run one solver configuration on a scenario prefix, then apply continuous and risk audits."""
    if method not in METHODS:
        raise ValueError(f"Unknown method identifier: {method}")
    if not 0 < agent_count <= len(scenario.requests):
        raise ValueError("agent_count exceeds available requests in scenario")
    if p3da_priority_repair_attempts < 0:
        raise ValueError("p3da_priority_repair_attempts must be non-negative")
    if not math.isfinite(maximum_certificate_error_fraction) or not 0.0 < maximum_certificate_error_fraction <= 1.0:
        raise ValueError("maximum_certificate_error_fraction must lie in (0, 1]")
    if not math.isfinite(fixed_buffer_distance_m) or fixed_buffer_distance_m < 15.0:
        raise ValueError("fixed_buffer_distance_m must be finite and >= 15.0 m")
    if (
        not isinstance(grid_shell_radius_voxels, int)
        or isinstance(grid_shell_radius_voxels, bool)
        or grid_shell_radius_voxels < 0
    ):
        raise ValueError("grid_shell_radius_voxels must be a non-negative integer")
    requests = scenario.requests[:agent_count]
    uncertainties = resolve_models_by_agent(requests, model, models_by_agent)
    if allocation_mode not in ("uniform", "adaptive", "ira"):
        raise ValueError("allocation_mode must be 'uniform', 'adaptive', or 'ira'")
    config = build_mapf_config(
        grid,
        horizon_step,
        maximum_wall_time_s,
        maximum_low_level_expansions,
        maximum_high_level_expansions,
    )
    outcome = dispatch_solver(
        method,
        requests,
        config,
        model,
        delta_fleet,
        p3da_priority_repair_attempts,
        fixed_buffer_distance_m,
        grid_shell_radius_voxels,
        maximum_certificate_error_fraction,
        models_by_agent=uncertainties,
        allocation_mode=allocation_mode,
    )
    violations, minimum = audit_continuous_separation(outcome.paths, config)
    complete = (
        len(outcome.paths) == agent_count
        and violations == 0
        and outcome.status == MAPFStatus.SOLVED.value
    )
    if len(outcome.paths) == agent_count:
        arrivals, makespan, distance, waits = summarize_paths(outcome.paths, config)
    else:
        arrivals = None
        makespan = None
        distance = None
        waits = None
    audit_requests = requests
    if outcome.p3da_final_planning_order is not None:
        requests_by_id = {request.agent_id: request for request in requests}
        audit_requests = tuple(requests_by_id[agent_id] for agent_id in outcome.p3da_final_planning_order)
    risk_records, fleet_audit, pairwise_audit, audit_runtime = audit_offline_risk(
        audit_requests,
        outcome.paths,
        config,
        model,
        delta_fleet,
        maximum_certificate_error_fraction,
        models_by_agent=uncertainties,
        allocation_budget=outcome.allocation_budget,
    )
    metrics = outcome.metrics
    maximum_model = max((record.maximum_model_risk for record in risk_records), default=None)
    maximum_conservative = max(
        (record.maximum_conservative_upper_bound for record in risk_records),
        default=None,
    )
    maximum_union = max((record.union_bound for record in risk_records), default=None)
    risk_qualified_complete = complete and fleet_audit.accepted and all(
        record.accepted for record in risk_records
    )
    generated_components = (
        ()
        if metrics is None
        else tuple(
            value
            for value in (metrics.low_level_generated, metrics.high_level_generated)
            if value is not None
        )
    )
    expanded_components = (
        ()
        if metrics is None
        else tuple(
            value
            for value in (metrics.low_level_expanded, metrics.high_level_expanded)
            if value is not None
        )
    )
    return MatrixResult(
        scenario_id=scenario.scenario_id,
        seed=scenario.seed,
        agent_count=agent_count,
        method=method,
        status=outcome.status,
        requested_agents=agent_count,
        planned_agents=len(outcome.paths),
        path_return_rate=len(outcome.paths) / agent_count,
        scene_complete=complete,
        risk_qualified_complete=risk_qualified_complete,
        continuous_separation_violations=violations,
        minimum_nominal_separation_m=minimum,
        sum_of_arrival_steps=arrivals,
        makespan_steps=makespan,
        total_distance_m=distance,
        total_wait_steps=waits,
        solver_runtime_s=outcome.runtime_s,
        offline_risk_audit_runtime_s=audit_runtime,
        timed_out=outcome.timed_out,
        low_level_generated=None if metrics is None else metrics.low_level_generated,
        low_level_expanded=None if metrics is None else metrics.low_level_expanded,
        high_level_generated=None if metrics is None else metrics.high_level_generated,
        high_level_expanded=None if metrics is None else metrics.high_level_expanded,
        conflict_checks=None if metrics is None else metrics.conflict_checks,
        replans=None if metrics is None else metrics.replans,
        window_iterations=None if metrics is None else metrics.window_iterations,
        safe_interval_states=None if metrics is None else metrics.safe_interval_states,
        peak_open_size=None if metrics is None else metrics.peak_open_size,
        p3da_risk_queries=outcome.p3da_risk_queries,
        p3da_risk_pruned_nodes=outcome.p3da_risk_pruned_nodes,
        p3da_initial_attempt_planned_agents=outcome.p3da_initial_attempt_planned_agents,
        p3da_priority_repair_attempts=outcome.p3da_priority_repair_attempts,
        p3da_final_planning_order=outcome.p3da_final_planning_order,
        maximum_local_model_risk=maximum_model,
        maximum_local_conservative_risk=maximum_conservative,
        maximum_union_bound=maximum_union,
        fleet_union_bound=fleet_audit.union_bound,
        fleet_budget_utilization=fleet_audit.fleet_budget_utilization,
        fleet_budget_violations=fleet_audit.budget_violation_count,
        out_of_certificate_paths=fleet_audit.out_of_certificate_count,
        pairwise_model_union_bound=pairwise_audit.model_union_bound,
        pairwise_conservative_union_bound=pairwise_audit.conservative_union_bound,
        all_offline_risk_audits_accepted=(
            None if not risk_records else all(record.accepted for record in risk_records)
        ),
        per_agent_risk_audits=risk_records,
        path_evidence=make_path_evidence(outcome.paths),
        failure_codes=outcome.failure_codes,
        total_generated_nodes=None if not generated_components else sum(generated_components),
        total_expanded_nodes=None if not expanded_components else sum(expanded_components),
        p3da_reopened_nodes=outcome.p3da_reopened_nodes,
        p3da_obstacle_pruned_nodes=outcome.p3da_obstacle_pruned_nodes,
        p3da_kinematic_pruned_nodes=outcome.p3da_kinematic_pruned_nodes,
        p3da_separation_pruned_nodes=outcome.p3da_separation_pruned_nodes,
        p3da_total_pruned_nodes=outcome.p3da_total_pruned_nodes,
        node_count_scope=(
            "all_ira_initialization_and_reallocation_searches"
            if allocation_mode == "ira"
            else (
                "all_reference_and_budget_iteration_searches"
                if allocation_mode == "adaptive"
                else (
                    "all_priority_attempts_and_agent_searches"
                    if method == "full_p3da"
                    else "all_recorded_low_and_high_level_searches"
                )
            )
        ),
        maximum_support_voxels=max(
            (
                record.maximum_support_voxels
                for record in risk_records
                if record.maximum_support_voxels is not None
            ),
            default=None,
        ),
        maximum_tail_overlap_upper_bound=max(
            (
                record.maximum_tail_overlap_upper_bound
                for record in risk_records
                if record.maximum_tail_overlap_upper_bound is not None
            ),
            default=None,
        ),
        maximum_numerical_error_upper_bound=max(
            (
                record.maximum_numerical_error_upper_bound
                for record in risk_records
                if record.maximum_numerical_error_upper_bound is not None
            ),
            default=None,
        ),
        maximum_certificate_error_fraction=max(
            (record.maximum_certificate_error_fraction for record in risk_records),
            default=None,
        ),
        allocation_mode=allocation_mode,
        allocation_algorithm=(
            "ono_williams_2008_ira_discrete_adapter"
            if allocation_mode == "ira"
            else (
                "reference_demand_weighted_budget_iteration"
                if allocation_mode == "adaptive"
                else "uniform_position_and_checkpoint"
            )
        ),
        uncertainty_stddevs_m=tuple(
            (request.agent_id, uncertainties[request.agent_id].stddev_m)
            for request in requests
        ),
        risk_allocation_iterations=outcome.allocation_trace,
    )


METHOD_IDS=METHODS
TaskResult=MatrixResult
run_benchmark_method=run_matrix_method
