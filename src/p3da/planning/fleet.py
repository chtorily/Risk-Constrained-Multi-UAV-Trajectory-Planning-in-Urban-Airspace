from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Mapping, Sequence

from p3da.core.trajectory import TimedWaypoint, Trajectory
from p3da.planning.planner import P3DAPlanner, PlanningContext, PlanningRequest, PlanningResult
from p3da.risk.audit import (
    FleetRiskAudit,
    PairwiseRiskAudit,
    audit_fleet_risk,
    audit_pairwise_risk,
)
from p3da.risk.budget import FleetRiskBudget
from p3da.risk.gaussian import DiagonalGaussianModel


PENDING_START_ID_PREFIX = "__p3da_pending_start__::"


class InfeasibleStartError(ValueError):
    """Raised when initial agent positions violate continuous nominal separation."""

    def __init__(self, agent_id: str) -> None:
        self.agent_id = agent_id
        super().__init__(f"Initial agent start violates nominal separation constraint: {agent_id}")


class FleetFailurePolicy(StrEnum):
    """Handling strategy when a single agent fails to find an acceptable path."""

    STOP = "stop"
    CONTINUE = "continue"


@dataclass(frozen=True, slots=True)
class FleetPlanningResult:
    """outcome of planning a sequence of UAV requests."""

    planning_order: tuple[str, ...]
    agent_results: Mapping[str, PlanningResult]
    committed_agent_ids: tuple[str, ...]
    fleet_budget: FleetRiskBudget | None
    fleet_risk_audit: FleetRiskAudit | None
    pairwise_risk_audit: PairwiseRiskAudit

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "agent_results",
            MappingProxyType(dict(self.agent_results)),
        )

    @property
    def all_succeeded(self) -> bool:
        """Return True if all agents succeeded and sequential fleet risk closure passed.

        Pairwise order-invariant bounds are audited separately via pairwise_risk_audit.
        """

        paths_succeeded = len(self.agent_results) == len(self.planning_order) and all(
            result.success for result in self.agent_results.values()
        )
        fleet_closed = (
            self.fleet_risk_audit is None or self.fleet_risk_audit.accepted
        )
        return paths_succeeded and fleet_closed


def _validate_fleet_inputs(
    requests: Sequence[PlanningRequest],
    uncertainties: Mapping[str, DiagonalGaussianModel],
    fleet_budget: FleetRiskBudget | None,
) -> None:
    """Validate planning order uniqueness, uncertainty coverage, and fleet allocations."""

    if not requests:
        raise ValueError("requests must be non-empty.")
    identifiers = [request.agent_id for request in requests]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Agent IDs in fleet requests must be unique.")
    missing = [agent_id for agent_id in identifiers if agent_id not in uncertainties]
    if missing:
        raise ValueError(f"Missing uncertainty models for agents: {missing}")
    if fleet_budget is not None:
        if set(fleet_budget.weights) != set(identifiers):
            raise ValueError("fleet_budget weights must cover exactly the requested agents.")
        if fleet_budget.weights[identifiers[0]] != 0.0:
            raise ValueError("The first agent in planning_order must have zero incremental weight.")
        for request in requests:
            allocated = fleet_budget.allocation_for(request.agent_id)
            if not math.isclose(
                allocated,
                request.delta_i,
                rel_tol=1.0e-12,
                abs_tol=1.0e-15,
            ):
                raise ValueError("Request delta_i must match fleet_budget allocation.")


def commit_plan(
    request: PlanningRequest,
    result: PlanningResult,
    planner: P3DAPlanner,
    context: PlanningContext,
) -> None:
    """Verify reservation separation and occupancy injection in copies before committing."""

    if not result.success or result.trajectory is None or result.risk_audit is None:
        raise ValueError("Only successful plan results can be committed.")
    if not result.risk_audit.accepted:
        raise ValueError("Plan result failed independent risk audit and cannot be committed.")
    if result.context_revision != context.revision:
        raise ValueError("Plan result is based on stale context state and must be replanned.")
    if request.agent_id in context.occupancy_field.agent_ids():
        raise ValueError("agent_id is already present in OccupancyField.")
    if request.agent_id in context.reservations.reserved_agent_ids():
        raise ValueError("agent_id is already present in SeparationReservationTable.")

    reservation_copy = context.reservations.clone()
    reservation_copy.reserve(
        request.agent_id,
        result.trajectory,
        hold_until_step=planner.config.horizon_step,
    )
    field_copy = context.occupancy_field.clone()
    field_copy.inject_agent(request.agent_id, result.occupancy_distributions)
    reservations = context.reservations
    field = context.occupancy_field
    # Keep object identities stable for callers holding references to either table.
    previous = reservations.__dict__, field.__dict__
    try:
        reservations.__dict__ = reservation_copy.__dict__
        field.__dict__ = field_copy.__dict__
    except BaseException:
        reservations.__dict__, field.__dict__ = previous
        raise


def plan_fleet(
    requests: Sequence[PlanningRequest],
    uncertainties: Mapping[str, DiagonalGaussianModel],
    planner: P3DAPlanner,
    context: PlanningContext,
    failure_policy: FleetFailurePolicy = FleetFailurePolicy.STOP,
    fleet_budget: FleetRiskBudget | None = None,
    deadline_monotonic_s: float | None = None,
    protect_unplanned_starts_for_steps: int = 1,
    deadline_perf_s: float | None = None,
) -> FleetPlanningResult:
    """Plan agents sequentially in order, protecting unplanned launch positions at takeoff."""

    if deadline_perf_s is not None:
        deadline_monotonic_s = deadline_perf_s
    _validate_fleet_inputs(requests, uncertainties, fleet_budget)
    if (
        not isinstance(protect_unplanned_starts_for_steps, int)
        or isinstance(protect_unplanned_starts_for_steps, bool)
        or protect_unplanned_starts_for_steps < 0
    ):
        raise ValueError("protect_unplanned_starts_for_steps must be a non-negative integer.")
    results: dict[str, PlanningResult] = {}
    committed: list[str] = []
    order = tuple(request.agent_id for request in requests)
    pending_reservation_ids: dict[str, str] = {}
    if protect_unplanned_starts_for_steps > 0:
        existing_ids = context.reservations.reserved_agent_ids()
        pending_copy = context.reservations.clone()
        for request in requests:
            pending_id = f"{PENDING_START_ID_PREFIX}{request.agent_id}"
            if pending_id in existing_ids or pending_id in order:
                raise ValueError("Pending start reservation prefix collides with an existing agent ID.")
            start_position_m = context.navigation_grid.lattice.voxel_center(request.start)
            pending_traj = Trajectory((TimedWaypoint(request.start_step, start_position_m),))
            hold_until = request.start_step + protect_unplanned_starts_for_steps
            try:
                pending_copy.reserve(
                    pending_id,
                    pending_traj,
                    hold_until_step=hold_until,
                )
            except ValueError as exc:
                raise InfeasibleStartError(request.agent_id) from exc
            pending_reservation_ids[request.agent_id] = pending_id
        context.reservations.replace_with(pending_copy)

    try:
        for request in requests:
            pending_id = pending_reservation_ids.pop(request.agent_id, None)
            if pending_id is not None:
                context.reservations.release(pending_id)
            path_budget = None
            if fleet_budget is not None:
                maximum_motion_steps = planner.config.horizon_step - request.start_step
                path_budget = fleet_budget.path_budget_for(
                    request.agent_id,
                    context.temporal_grid.max_path_checkpoints(maximum_motion_steps),
                )
            result = planner.plan(
                request,
                uncertainties[request.agent_id],
                context,
                deadline_monotonic_s=deadline_monotonic_s,
                risk_budget=path_budget,
            )
            results[request.agent_id] = result
            if result.success:
                commit_plan(request, result, planner, context)
                committed.append(request.agent_id)
            elif failure_policy is FleetFailurePolicy.STOP:
                break
    finally:
        reserved_ids = context.reservations.reserved_agent_ids()
        for pending_id in pending_reservation_ids.values():
            if pending_id in reserved_ids:
                context.reservations.release(pending_id)

    path_audits = {
        agent_id: result.risk_audit
        for agent_id, result in results.items()
        if result.success and result.risk_audit is not None
    }
    distributions = {
        agent_id: result.occupancy_distributions
        for agent_id, result in results.items()
        if result.success
    }
    fleet_audit = (
        None
        if fleet_budget is None
        else audit_fleet_risk(path_audits, fleet_budget)
    )
    pairwise_audit = audit_pairwise_risk(distributions)
    return FleetPlanningResult(
        planning_order=order,
        agent_results=results,
        committed_agent_ids=tuple(committed),
        fleet_budget=fleet_budget,
        fleet_risk_audit=fleet_audit,
        pairwise_risk_audit=pairwise_audit,
    )


commit_plan_result = commit_plan
FleetPlanResult = FleetPlanningResult
FleetStartConfigurationError = InfeasibleStartError
_PENDING_START_PREFIX = PENDING_START_ID_PREFIX
