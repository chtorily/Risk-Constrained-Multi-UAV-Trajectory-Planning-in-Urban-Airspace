"""Conflict-Based Search extension checking fixed-admission co-occupancy risk criteria."""

from __future__ import annotations
import heapq
import itertools
import time
from typing import Callable
from typing import Mapping
from typing import Sequence
from p3da.mapf import CBSMetrics
from p3da.mapf import CBSResult
from p3da.mapf import ContinuousCBS
from p3da.mapf import EdgeConstraint
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf import _CBSNode
from p3da.mapf_core import Deadline
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFMetrics
from p3da.mapf_core import MAPFStatus
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_core import first_continuous_conflict
from p3da.mapf_core import validate_joint_solution
from p3da.models import VoxelIndex
from p3da.benchmarks.baselines.fixed_admission import FixedAdmissionRisk
from p3da.benchmarks.baselines.fixed_admission import RiskConflict
import p3da.benchmarks.solver_dispatch as matrix




def risk_edge_constraints(
    conflict: RiskConflict,
    paths: Mapping[str, MAPFPath],
) -> tuple[EdgeConstraint, ...]:
    """Forbid each participating agent's edge covering the violating half-step or main checkpoint."""
    if conflict.check_index <= 0:
        raise ValueError("Initial state risk violations have no forward transition edge")
    step = (conflict.check_index - 1) // 2
    return tuple(
        EdgeConstraint(
            agent_id,
            step,
            paths[agent_id].voxel_at(step),
            paths[agent_id].voxel_at(step + 1),
        )
        for agent_id in conflict.participants
    )


def _low_level_status(reason: str | None) -> MAPFStatus:
    """Map low-level CBS planner failure reasons onto shared MAPFStatus codes."""
    if reason == "wall_time_limit":
        return MAPFStatus.TIMEOUT
    if reason == "low_level_expansion_limit":
        return MAPFStatus.EXPANSION_LIMIT
    if reason == "open_exhausted":
        return MAPFStatus.INFEASIBLE
    raise RuntimeError(f"Unknown low-level CBS failure reason: {reason}")


class RiskAwareCBS(ContinuousCBS):
    """Constraint-tree CBS enforcing joint nominal separation and fixed-admission co-occupancy risk."""

    def __init__(self, config: MAPFConfig, criterion: FixedAdmissionRisk) -> None:
        super().__init__(
            config.navigation_grid,
            config.kinematic_limits,
            config.step_duration_s,
            config.horizon_step,
            config.separation_constraint,
            config.maximum_low_level_expansions,
            config.maximum_high_level_expansions,
            config.maximum_wall_time_s,
        )
        self.config: MAPFConfig = config
        self.criterion: FixedAdmissionRisk = criterion
        self._deadline: Deadline | None = None
        self.low_expanded: int = 0
        self.high_expanded: int = 0
        self.high_generated: int = 0
        self.replans: int = 0
        self.risk_queries: int = 0

    def solve(self, requests: Sequence[MAPFRequest]) -> CBSResult:
        """Solve requests and adapt SolverOutcome into the public CBSResult structure."""
        outcome = self.solve_outcome(requests)
        success = outcome.status == MAPFStatus.SOLVED.value
        return CBSResult(
            success=success,
            failure_reason=None if success else outcome.failure_codes[0],
            paths=outcome.paths,
            sum_of_arrival_steps=self._path_cost(outcome.paths) if success else None,
            metrics=CBSMetrics(
                self.high_expanded,
                self.low_expanded,
                self.high_generated,
                outcome.runtime_s,
            ),
        )

    def _build_static_heuristic(
        self,
        goal: VoxelIndex,
        deadline: Callable[[], None] | None = None,
        deadline_monotonic_s: float | None = None,
    ) -> dict[VoxelIndex, int]:
        """Run backward unit-step BFS from goal while honoring the active search deadline."""
        if self._deadline is not None:
            check_fn = self._deadline.check
        elif deadline is not None:
            check_fn = deadline
        elif deadline_monotonic_s is not None:
            def check_fn() -> None:
                if time.perf_counter() >= deadline_monotonic_s:
                    raise MAPFTimeout("CBS static heuristic BFS reached wall-time deadline")
        else:
            raise RuntimeError("CBS heuristic requires an active deadline")

        check_fn()
        if not self._grid.is_navigable(goal):
            return {}
        queue: list[VoxelIndex] = [goal]
        head = 0
        distance: dict[VoxelIndex, int] = {goal: 0}
        while head < len(queue):
            check_fn()
            current = queue[head]
            head += 1
            current_position = self._grid.lattice.center(current)
            for action in self._actions:
                if action.is_wait:
                    continue
                predecessor = (
                    current[0] - action.offset[0],
                    current[1] - action.offset[1],
                    current[2] - action.offset[2],
                )
                if predecessor in distance or not self._grid.is_navigable(predecessor):
                    continue
                if not self._grid.segment_is_obstacle_free(
                    self._grid.lattice.center(predecessor),
                    current_position,
                ):
                    continue
                distance[predecessor] = distance[current] + 1
                queue.append(predecessor)
        return distance

    def _risk_conflict(
        self,
        paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> RiskConflict | None:
        """Scan all checkpoints in order for the first fixed-admission risk threshold violation."""
        for check in range(self.criterion.maximum_checks):
            deadline.check()
            self.risk_queries += 1
            conflict = self.criterion.first_violation(
                self.criterion.positions_at(paths, check),
                check,
                deadline,
            )
            if conflict is not None:
                return conflict
        return None

    def _finish(
        self,
        status: MAPFStatus,
        paths: Mapping[str, MAPFPath],
        reason: str | None,
        deadline: Deadline,
    ) -> matrix.SolverOutcome:
        elapsed = deadline.elapsed_s
        metrics = MAPFMetrics(
            wall_time_s=elapsed,
            low_level_generated=0,
            low_level_expanded=self.low_expanded,
            high_level_generated=self.high_generated,
            high_level_expanded=self.high_expanded,
            conflict_checks=self.high_expanded,
            replans=self.replans,
        )
        return matrix.SolverOutcome(
            method="risk_aware_cbs",
            status=status.value,
            paths=paths,
            runtime_s=elapsed,
            timed_out=status is MAPFStatus.TIMEOUT,
            metrics=metrics,
            p3da_risk_queries=self.risk_queries,
            p3da_risk_pruned_nodes=None,
            p3da_initial_attempt_planned_agents=None,
            p3da_priority_repair_attempts=None,
            p3da_final_planning_order=self.criterion.order,
            failure_codes=() if reason is None else (reason,),
        )

    def solve_outcome(self, requests: Sequence[MAPFRequest]) -> matrix.SolverOutcome:
        """Execute high-level CBS search under a single shared deadline across all branches."""
        started = time.perf_counter()
        expires = started + self.config.maximum_wall_time_s
        deadline = Deadline(
            self.config.maximum_wall_time_s,
            clock=time.perf_counter,
            deadline_monotonic_s=expires,
        )
        self._deadline = deadline
        self.low_expanded = self.high_expanded = self.high_generated = 0
        self.replans = self.risk_queries = 0
        request_by_id = {request.agent_id: request for request in requests}
        if not requests or len(request_by_id) != len(requests):
            raise ValueError("CBS requests must be non-empty with unique agent_ids")
        if tuple(request_by_id) != self.criterion.order:
            raise ValueError("CBS request order must match FixedAdmissionRisk admission order")
        if any(
            not self._grid.is_navigable(request.start) or not self._grid.is_navigable(request.goal)
            for request in requests
        ):
            raise ValueError("All CBS start and goal voxels must be navigable")
        try:
            deadline.check()
            starts = {
                request.agent_id: self._grid.lattice.center(request.start)
                for request in requests
            }
            self.risk_queries += 1
            if self.criterion.first_violation(starts, 0, deadline) is not None:
                return self._finish(MAPFStatus.INFEASIBLE, {}, "start_risk_infeasible", deadline)
            roots: dict[str, MAPFPath] = {}
            for request in requests:
                deadline.check()
                low = self._low_level_plan(request, frozenset(), expires)
                self.low_expanded += low.expanded
                self.replans += 1
                deadline.check()
                if low.path is None:
                    return self._finish(_low_level_status(low.failure_reason), {}, low.failure_reason, deadline)
                roots[request.agent_id] = low.path
            sequence = itertools.count()
            root = _CBSNode(frozenset(), roots)
            queue: list[tuple[int, int, _CBSNode]] = [
                (self._path_cost(roots), next(sequence), root)
            ]
            visited: set[frozenset[EdgeConstraint]] = {frozenset()}
            self.high_generated = 1
            while queue:
                deadline.check()
                if self.high_expanded >= self.config.maximum_high_level_expansions:
                    return self._finish(
                        MAPFStatus.EXPANSION_LIMIT,
                        {},
                        "high_level_expansion_limit",
                        deadline,
                    )
                _, _, node = heapq.heappop(queue)
                self.high_expanded += 1
                nominal = first_continuous_conflict(node.paths, self.config, deadline)
                if nominal is not None:
                    branches = (
                        EdgeConstraint(
                            nominal.first_agent_id,
                            nominal.main_step,
                            nominal.first_start,
                            nominal.first_end,
                        ),
                        EdgeConstraint(
                            nominal.second_agent_id,
                            nominal.main_step,
                            nominal.second_start,
                            nominal.second_end,
                        ),
                    )
                else:
                    risk = self._risk_conflict(node.paths, deadline)
                    if risk is None:
                        validate_joint_solution(requests, node.paths, self.config, deadline)
                        deadline.check()
                        return self._finish(MAPFStatus.SOLVED, node.paths, None, deadline)
                    if risk.check_index == 0:
                        return self._finish(MAPFStatus.INFEASIBLE, {}, "start_risk_infeasible", deadline)
                    branches = risk_edge_constraints(risk, node.paths)
                for constraint in branches:
                    deadline.check()
                    constraints = frozenset((*node.constraints, constraint))
                    if constraints in visited:
                        continue
                    visited.add(constraints)
                    low = self._low_level_plan(request_by_id[constraint.agent_id], constraints, expires)
                    self.low_expanded += low.expanded
                    self.replans += 1
                    deadline.check()
                    if low.path is None:
                        status = _low_level_status(low.failure_reason)
                        if status is MAPFStatus.INFEASIBLE:
                            continue
                        return self._finish(status, {}, low.failure_reason, deadline)
                    paths = dict(node.paths)
                    paths[constraint.agent_id] = low.path
                    heapq.heappush(
                        queue,
                        (self._path_cost(paths), next(sequence), _CBSNode(constraints, paths)),
                    )
                    self.high_generated += 1
            return self._finish(MAPFStatus.INFEASIBLE, {}, "open_exhausted", deadline)
        except MAPFTimeout:
            return self._finish(MAPFStatus.TIMEOUT, {}, "wall_time_limit", deadline)
