from __future__ import annotations
from dataclasses import dataclass
from typing import Callable
from typing import Mapping
from typing import Sequence
from typing import cast
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_core import Deadline
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFMetrics
from p3da.mapf_core import MAPFStatus
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_low_level import ContinuousSpaceTimeAStar
from p3da.mapf_low_level import LowLevelQuery
from p3da.mapf_low_level import LowLevelResult
from p3da.planner import AgentRequest
from p3da.planner import FailureReason
import p3da.benchmarks.solver_dispatch as matrix

def _failure_reason(result: LowLevelResult) -> FailureReason | None:
    if result.path is not None:
        return None
    return {
        "invalid_terminal": FailureReason.INVALID_REQUEST,
        "start_conflict": FailureReason.START_SEPARATION,
        "low_level_expansion_limit": FailureReason.EXPANSION_LIMIT,
        "open_exhausted": FailureReason.OPEN_EXHAUSTED,
    }[result.failure_reason or "open_exhausted"]


def run_cooperative_repair(
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    repair_attempts: int,
    *,
    clock: Callable[[], float] | None = None,
) -> matrix.SolverOutcome:
    """Run nominal cooperative A* with P3DA-matched priority-order repair attempts."""
    if repair_attempts < 0 or not requests:
        raise ValueError("repair_attempts must be non-negative and requests must be non-empty")
    deadline = (
        Deadline(config.maximum_wall_time_s)
        if clock is None
        else Deadline(config.maximum_wall_time_s, clock=clock)
    )
    originals = tuple(
        AgentRequest(r.agent_id, r.start, r.goal, 0.0, initial_velocity_mps=r.initial_velocity_mps)
        for r in requests
    )
    request_by_id = {r.agent_id: r for r in requests}
    if len(request_by_id) != len(requests):
        raise ValueError("Request agent_id values must be unique")
    current = originals
    best_paths: dict[str, MAPFPath] = {}
    best_order = tuple(r.agent_id for r in current)
    seen_orders = {best_order}
    failure_counts = {r.agent_id: 0 for r in requests}
    expansions = dict(failure_counts)
    generated = expanded = calls = peak = actual_repairs = initial_count = 0
    final_status = MAPFStatus.INFEASIBLE
    failure_codes: list[str] = []
    for attempt in range(repair_attempts + 1):
        paths: dict[str, MAPFPath] = {}
        results: dict[str, tuple[bool, FailureReason | None]] = {}
        planner = ContinuousSpaceTimeAStar(config)
        try:
            deadline.check()
            for request_view in current:
                deadline.check()
                request = request_by_id[request_view.agent_id]
                result = planner.plan(LowLevelQuery(request, reserved_paths=paths), deadline)
                generated += result.generated
                expanded += result.expanded
                calls += 1
                peak = max(peak, result.peak_open_size)
                reason = _failure_reason(result)
                results[request.agent_id] = (result.path is not None, reason)
                if result.path is not None:
                    paths[request.agent_id] = result.path
                else:
                    failure_counts[request.agent_id] += 1
                    expansions[request.agent_id] += result.expanded
                    failure_codes.append(f"attempt={attempt}:{request.agent_id}:{result.failure_reason}")
                    if result.status is MAPFStatus.EXPANSION_LIMIT:
                        final_status = MAPFStatus.EXPANSION_LIMIT
        except MAPFTimeout:
            final_status = MAPFStatus.TIMEOUT
            failure_codes.append(f"attempt={attempt}:wall_time_limit")
        if attempt == 0:
            initial_count = len(paths)
        if len(paths) > len(best_paths):
            best_paths = paths
            best_order = tuple(r.agent_id for r in current)
        if len(paths) == len(requests):
            final_status = MAPFStatus.SOLVED
            break
        if final_status is MAPFStatus.TIMEOUT or attempt == repair_attempts:
            break
        try:
            deadline.check()
        except MAPFTimeout:
            final_status = MAPFStatus.TIMEOUT
            failure_codes.append("repair_ranking:wall_time_limit")
            break
        next_order = matrix.next_priority_repair_order(current, results, seen_orders, failure_counts, expansions)
        if next_order is None:
            break
        seen_orders.add(tuple(r.agent_id for r in next_order))
        current = next_order
        actual_repairs += 1
    elapsed = deadline.elapsed_s
    return matrix.SolverOutcome(
        method="cooperative_astar_repair",
        status=final_status.value,
        paths=best_paths,
        runtime_s=elapsed,
        timed_out=final_status is MAPFStatus.TIMEOUT,
        metrics=MAPFMetrics(elapsed, generated, expanded, None, None, 0, calls, peak_open_size=peak),
        p3da_risk_queries=None,
        p3da_risk_pruned_nodes=None,
        p3da_initial_attempt_planned_agents=initial_count,
        p3da_priority_repair_attempts=actual_repairs,
        p3da_final_planning_order=best_order,
        failure_codes=tuple(failure_codes),
    )
