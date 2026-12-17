from __future__ import annotations

from typing import Mapping, Sequence

from p3da.io import wire
from p3da.mapf.deadline import Deadline, DeadlineExceeded
from p3da.mapf.low_level.sipp import KinodynamicSIPP
from p3da.mapf.solvers._base import _MutableSolverMetrics
from p3da.mapf.types import MAPFConfig, MAPFMetrics, MAPFPath, MAPFRequest, MAPFResult, MAPFStatus
from p3da.mapf.validation import summarize_paths, verify_joint_solution


class PrioritizedSIPP:
    """Sequential fixed-priority solver using KinodynamicSIPP under shared deadline."""

    ALGORITHM_ID = "prioritized_kinodynamic_sipp"
    algorithm_name = ALGORITHM_ID

    def __init__(self, config: MAPFConfig) -> None:
        self._config = config
        self._low_level = KinodynamicSIPP(config)

    def solve(self, requests: Sequence[MAPFRequest]) -> MAPFResult:
        if not requests:
            raise ValueError("requests must be non-empty.")
        identifiers = [request.agent_id for request in requests]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Agent IDs in requests must be unique.")
        deadline = Deadline(self._config.maximum_wall_time_s)
        metrics = _MutableSolverMetrics()
        paths: dict[str, MAPFPath] = {}
        failure_status = MAPFStatus.INFEASIBLE
        failure_reason = wire.OPEN_EXHAUSTED
        try:
            for request in requests:
                deadline.check()
                low = self._low_level.plan(request, paths, deadline)
                metrics.add_low_level(low.generated, low.expanded, low.peak_open_size)
                metrics.safe_interval_states += low.safe_interval_states
                metrics.replans += 1
                if low.path is None:
                    failure_status = low.status
                    failure_reason = low.failure_reason or wire.SIPP_LOW_LEVEL_FAILED
                    break
                paths[request.agent_id] = low.path
            else:
                verify_joint_solution(requests, paths, self._config, deadline)
                return self._result(
                    MAPFStatus.SOLVED,
                    requests,
                    paths,
                    metrics,
                    deadline,
                    None,
                )
        except DeadlineExceeded:
            failure_status = MAPFStatus.TIMEOUT
            failure_reason = wire.WALL_TIME_LIMIT
        return self._result(
            failure_status,
            requests,
            paths,
            metrics,
            deadline,
            failure_reason,
        )

    def _result(
        self,
        status: MAPFStatus,
        requests: Sequence[MAPFRequest],
        paths: Mapping[str, MAPFPath],
        metrics: _MutableSolverMetrics,
        deadline: Deadline,
        failure_reason: str | None,
    ) -> MAPFResult:
        if status is MAPFStatus.SOLVED:
            arrival_sum, makespan, distance, waits = summarize_paths(paths, self._config)
            remaining_conflicts: int | None = 0
        else:
            arrival_sum = None
            makespan = None
            distance = None
            waits = None
            remaining_conflicts = None
        return MAPFResult(
            algorithm=self.algorithm_name,
            status=status,
            paths=paths,
            requested_agents=len(requests),
            planned_agents=len(paths),
            sum_of_arrival_steps=arrival_sum,
            makespan_steps=makespan,
            total_distance_m=distance,
            total_wait_steps=waits,
            remaining_conflicts=remaining_conflicts,
            suboptimality_bound=None,
            metrics=MAPFMetrics(
                wall_time_s=deadline.elapsed_s,
                low_level_generated=metrics.low_generated,
                low_level_expanded=metrics.low_expanded,
                high_level_generated=None,
                high_level_expanded=None,
                conflict_checks=0,
                replans=metrics.replans,
                safe_interval_states=metrics.safe_interval_states,
                peak_open_size=metrics.peak_open_size,
            ),
            failure_reason=failure_reason,
        )


PrioritizedKinodynamicSIPP = PrioritizedSIPP
