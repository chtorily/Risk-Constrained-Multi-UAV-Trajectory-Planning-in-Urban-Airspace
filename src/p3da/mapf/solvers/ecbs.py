from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Sequence

from p3da.io import wire
from p3da.mapf.conflicts import count_conflicts, find_first_conflict
from p3da.mapf.deadline import Deadline, DeadlineExceeded
from p3da.mapf.low_level.focal_astar import FocalSpaceTimeAStar
from p3da.mapf.types import (
    EdgeConstraint,
    LowLevelResult,
    MAPFConfig,
    MAPFMetrics,
    MAPFPath,
    MAPFRequest,
    MAPFResult,
    MAPFStatus,
)
from p3da.mapf.validation import summarize_paths, verify_joint_solution


@dataclass(frozen=True, slots=True)
class _ECBSNode:
    constraints: frozenset[EdgeConstraint]
    paths: Mapping[str, MAPFPath]
    path_costs: Mapping[str, int]
    path_lower_bounds: Mapping[str, float]
    cost: int
    lower_bound: float
    conflict_count: int
    stable_id: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", MappingProxyType(dict(self.paths)))
        object.__setattr__(self, "path_costs", MappingProxyType(dict(self.path_costs)))
        object.__setattr__(
            self,
            "path_lower_bounds",
            MappingProxyType(dict(self.path_lower_bounds)),
        )


@dataclass(slots=True)
class _ECBSMetrics:
    low_generated: int = 0
    low_expanded: int = 0
    high_generated: int = 0
    high_expanded: int = 0
    conflict_checks: int = 0
    replans: int = 0
    peak_open_size: int = 0

    def add_low(self, result: LowLevelResult) -> None:
        self.low_generated += result.generated
        self.low_expanded += result.expanded
        self.peak_open_size = max(self.peak_open_size, result.peak_open_size)


class ECBS:
    """High-level and low-level bounded-suboptimal focal CBS solver."""

    ALGORITHM_ID = "continuous_ecbs"
    algorithm_name = ALGORITHM_ID

    def __init__(self, config: MAPFConfig, weight: float = 1.2) -> None:
        if not math.isfinite(weight) or weight < 1.0:
            raise ValueError("ECBS weight must be finite and >= 1.0.")
        self._config = config
        self._weight = weight
        self._low_level = FocalSpaceTimeAStar(config, weight)

    def solve(self, requests: Sequence[MAPFRequest]) -> MAPFResult:
        """Find a conflict-free solution within weight of the global lower bound."""

        if not requests:
            raise ValueError("requests must be non-empty.")
        request_by_id = {request.agent_id: request for request in requests}
        if len(request_by_id) != len(requests):
            raise ValueError("Agent IDs in requests must be unique.")
        deadline = Deadline(self._config.maximum_wall_time_s)
        metrics = _ECBSMetrics()
        stable_ids = itertools.count()
        try:
            root_paths: dict[str, MAPFPath] = {}
            root_costs: dict[str, int] = {}
            root_bounds: dict[str, float] = {}
            for request in requests:
                deadline.check()
                low = self._low_level.plan(request, frozenset(), root_paths, deadline)
                metrics.add_low(low)
                metrics.replans += 1
                if low.path is None or low.path_cost is None or low.lower_bound is None:
                    return self._failure(
                        low.status,
                        len(requests),
                        metrics,
                        deadline,
                        low.failure_reason or wire.ROOT_LOW_LEVEL_FAILED,
                    )
                root_paths[request.agent_id] = low.path
                root_costs[request.agent_id] = low.path_cost
                root_bounds[request.agent_id] = low.lower_bound
            root_conflicts = count_conflicts(root_paths, self._config, deadline)
            root = _ECBSNode(
                constraints=frozenset(),
                paths=root_paths,
                path_costs=root_costs,
                path_lower_bounds=root_bounds,
                cost=sum(root_costs.values()),
                lower_bound=math.fsum(root_bounds.values()),
                conflict_count=root_conflicts,
                stable_id=next(stable_ids),
            )
            open_nodes: list[_ECBSNode] = [root]
            visited = {root.constraints}
            metrics.high_generated = 1
            while open_nodes:
                deadline.check()
                if metrics.high_expanded >= self._config.maximum_high_level_expansions:
                    return self._failure(
                        MAPFStatus.EXPANSION_LIMIT,
                        len(requests),
                        metrics,
                        deadline,
                        wire.HIGH_LEVEL_EXPANSION_LIMIT,
                    )
                global_lower_bound = min(node.lower_bound for node in open_nodes)
                focal = [
                    node
                    for node in open_nodes
                    if node.cost <= self._weight * global_lower_bound + 1.0e-12
                ]
                if not focal:
                    raise RuntimeError("Empty high-level ECBS FOCAL set.")
                node = min(
                    focal,
                    key=lambda item: (item.conflict_count, item.cost, item.stable_id),
                )
                open_nodes.remove(node)
                metrics.high_expanded += 1
                metrics.conflict_checks += 1
                conflict = find_first_conflict(node.paths, self._config, deadline)
                if conflict is None:
                    verify_joint_solution(requests, node.paths, self._config, deadline)
                    return self._success(node.paths, len(requests), metrics, deadline)
                constraints = (
                    EdgeConstraint(
                        conflict.first_agent_id,
                        conflict.main_step,
                        conflict.first_start,
                        conflict.first_end,
                    ),
                    EdgeConstraint(
                        conflict.second_agent_id,
                        conflict.main_step,
                        conflict.second_start,
                        conflict.second_end,
                    ),
                )
                for constraint in constraints:
                    child_constraints = frozenset((*node.constraints, constraint))
                    if child_constraints in visited:
                        continue
                    visited.add(child_constraints)
                    other_paths = {
                        agent_id: path
                        for agent_id, path in node.paths.items()
                        if agent_id != constraint.agent_id
                    }
                    low = self._low_level.plan(
                        request_by_id[constraint.agent_id],
                        child_constraints,
                        other_paths,
                        deadline,
                    )
                    metrics.add_low(low)
                    metrics.replans += 1
                    if low.path is None or low.path_cost is None or low.lower_bound is None:
                        continue
                    child_paths = dict(node.paths)
                    child_costs = dict(node.path_costs)
                    child_bounds = dict(node.path_lower_bounds)
                    child_paths[constraint.agent_id] = low.path
                    child_costs[constraint.agent_id] = low.path_cost
                    child_bounds[constraint.agent_id] = low.lower_bound
                    child = _ECBSNode(
                        constraints=child_constraints,
                        paths=child_paths,
                        path_costs=child_costs,
                        path_lower_bounds=child_bounds,
                        cost=sum(child_costs.values()),
                        lower_bound=math.fsum(child_bounds.values()),
                        conflict_count=count_conflicts(
                            child_paths,
                            self._config,
                            deadline,
                        ),
                        stable_id=next(stable_ids),
                    )
                    open_nodes.append(child)
                    metrics.high_generated += 1
            return self._failure(
                MAPFStatus.INFEASIBLE,
                len(requests),
                metrics,
                deadline,
                wire.CONSTRAINT_TREE_EXHAUSTED,
            )
        except DeadlineExceeded:
            return self._failure(
                MAPFStatus.TIMEOUT,
                len(requests),
                metrics,
                deadline,
                wire.WALL_TIME_LIMIT,
            )

    def _success(
        self,
        paths: Mapping[str, MAPFPath],
        requested: int,
        metrics: _ECBSMetrics,
        deadline: Deadline,
    ) -> MAPFResult:
        arrivals, makespan, distance, waits = summarize_paths(paths, self._config)
        return MAPFResult(
            algorithm=f"{self.algorithm_name}_w{self._weight:g}",
            status=MAPFStatus.SOLVED,
            paths=paths,
            requested_agents=requested,
            planned_agents=requested,
            sum_of_arrival_steps=arrivals,
            makespan_steps=makespan,
            total_distance_m=distance,
            total_wait_steps=waits,
            remaining_conflicts=0,
            suboptimality_bound=self._weight,
            metrics=self._freeze_metrics(metrics, deadline),
            failure_reason=None,
        )

    def _failure(
        self,
        status: MAPFStatus,
        requested: int,
        metrics: _ECBSMetrics,
        deadline: Deadline,
        reason: str,
    ) -> MAPFResult:
        return MAPFResult(
            algorithm=f"{self.algorithm_name}_w{self._weight:g}",
            status=status,
            paths={},
            requested_agents=requested,
            planned_agents=0,
            sum_of_arrival_steps=None,
            makespan_steps=None,
            total_distance_m=None,
            total_wait_steps=None,
            remaining_conflicts=None,
            suboptimality_bound=self._weight,
            metrics=self._freeze_metrics(metrics, deadline),
            failure_reason=reason,
        )

    @staticmethod
    def _freeze_metrics(metrics: _ECBSMetrics, deadline: Deadline) -> MAPFMetrics:
        return MAPFMetrics(
            wall_time_s=deadline.elapsed_s,
            low_level_generated=metrics.low_generated,
            low_level_expanded=metrics.low_expanded,
            high_level_generated=metrics.high_generated,
            high_level_expanded=metrics.high_expanded,
            conflict_checks=metrics.conflict_checks,
            replans=metrics.replans,
            peak_open_size=metrics.peak_open_size,
        )


ContinuousECBS = ECBS
