from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence

from p3da.io import wire
from p3da.mapf.conflicts import find_first_conflict
from p3da.mapf.deadline import Deadline, DeadlineExceeded
from p3da.mapf.low_level.space_time_astar import SpaceTimeAStar
from p3da.mapf.solvers._base import _MutableSolverMetrics
from p3da.mapf.types import (
    LowLevelQuery,
    MAPFConfig,
    MAPFMetrics,
    MAPFPath,
    MAPFRequest,
    MAPFResult,
    MAPFStatus,
)
from p3da.mapf.validation import summarize_paths, verify_joint_solution


@dataclass(frozen=True, slots=True)
class PriorityGraph:
    """Partial priority directed acyclic graph for PBS tree nodes."""

    edges: frozenset[tuple[str, str]] = frozenset()

    def add(self, higher: str, lower: str) -> "PriorityGraph | None":
        """Insert edge (higher -> lower) or return None if it creates a cycle."""

        if not higher or not lower or higher == lower:
            return None
        if higher in self.descendants(lower):
            return None
        return PriorityGraph(frozenset((*self.edges, (higher, lower))))

    def ancestors(self, agent_id: str) -> tuple[str, ...]:
        """Return sorted transitive higher-priority predecessors of agent_id."""

        discovered: set[str] = set()
        frontier = [agent_id]
        while frontier:
            current = frontier.pop()
            direct = sorted(
                higher
                for higher, lower in self.edges
                if lower == current and higher not in discovered
            )
            discovered.update(direct)
            frontier.extend(direct)
        return tuple(sorted(discovered))

    def descendants(self, agent_id: str) -> tuple[str, ...]:
        """Return sorted transitive lower-priority successors of agent_id."""

        discovered: set[str] = set()
        frontier = [agent_id]
        while frontier:
            current = frontier.pop()
            direct = sorted(
                lower
                for higher, lower in self.edges
                if higher == current and lower not in discovered
            )
            discovered.update(direct)
            frontier.extend(direct)
        return tuple(sorted(discovered))

    def topological_suborder(self, agent_ids: Iterable[str]) -> tuple[str, ...]:
        """Return a deterministic high-to-low topological ordering over agent_ids."""

        selected = set(agent_ids)
        indegree = {agent_id: 0 for agent_id in selected}
        adjacency: dict[str, list[str]] = {agent_id: [] for agent_id in selected}
        for higher, lower in self.edges:
            if higher in selected and lower in selected:
                adjacency[higher].append(lower)
                indegree[lower] += 1
        ready = sorted(agent_id for agent_id, degree in indegree.items() if degree == 0)
        order: list[str] = []
        while ready:
            current = ready.pop(0)
            order.append(current)
            for lower in sorted(adjacency[current]):
                indegree[lower] -= 1
                if indegree[lower] == 0:
                    ready.append(lower)
                    ready.sort()
        if len(order) != len(selected):
            raise ValueError("Priority graph contains a cycle.")
        return tuple(order)


@dataclass(frozen=True, slots=True)
class _PBSNode:
    priorities: PriorityGraph
    paths: Mapping[str, MAPFPath]
    cost: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "paths", MappingProxyType(dict(self.paths)))


class PBS:
    """Priority-Based Search resolving synchronous continuous segment conflicts."""

    ALGORITHM_ID = "continuous_pbs"
    algorithm_name = ALGORITHM_ID

    def __init__(self, config: MAPFConfig) -> None:
        self._config = config
        self._low_level = SpaceTimeAStar(config)

    def solve(self, requests: Sequence[MAPFRequest]) -> MAPFResult:
        """Search priority DAGs via depth-first branching over earliest conflicts."""

        deadline = Deadline(self._config.maximum_wall_time_s)
        metrics = _MutableSolverMetrics()
        requested = len(requests)
        if requested == 0:
            raise ValueError("requests must be non-empty.")
        request_by_id = {request.agent_id: request for request in requests}
        if len(request_by_id) != requested:
            raise ValueError("Agent IDs in requests must be unique.")
        saw_expansion_limit = False
        try:
            root_paths: dict[str, MAPFPath] = {}
            for request in requests:
                deadline.check()
                low = self._low_level.plan(LowLevelQuery(request), deadline)
                metrics.add_low_level(low.generated, low.expanded, low.peak_open_size)
                metrics.replans += 1
                if low.path is None:
                    return self._failure(
                        low.status,
                        requested,
                        metrics,
                        deadline,
                        low.failure_reason or wire.ROOT_LOW_LEVEL_FAILED,
                    )
                root_paths[request.agent_id] = low.path
            root = _PBSNode(
                PriorityGraph(),
                root_paths,
                sum(path.arrival_step for path in root_paths.values()),
            )
            stack = [root]
            visited = {root.priorities.edges}
            metrics.high_generated = 1
            while stack:
                deadline.check()
                if metrics.high_expanded >= self._config.maximum_high_level_expansions:
                    return self._failure(
                        MAPFStatus.EXPANSION_LIMIT,
                        requested,
                        metrics,
                        deadline,
                        wire.HIGH_LEVEL_EXPANSION_LIMIT,
                    )
                node = stack.pop()
                metrics.high_expanded += 1
                metrics.conflict_checks += 1
                conflict = find_first_conflict(node.paths, self._config, deadline)
                if conflict is None:
                    verify_joint_solution(requests, node.paths, self._config, deadline)
                    return self._success(node.paths, requested, metrics, deadline)
                branch_specs = (
                    (conflict.first_agent_id, conflict.second_agent_id),
                    (conflict.second_agent_id, conflict.first_agent_id),
                )
                children: list[_PBSNode] = []
                for higher, lower in branch_specs:
                    priorities = node.priorities.add(higher, lower)
                    if priorities is None or priorities.edges in visited:
                        continue
                    visited.add(priorities.edges)
                    child, branch_status = self._update_plan(
                        node,
                        priorities,
                        lower,
                        request_by_id,
                        deadline,
                        metrics,
                    )
                    if branch_status is MAPFStatus.EXPANSION_LIMIT:
                        saw_expansion_limit = True
                    if child is not None:
                        children.append(child)
                        metrics.high_generated += 1
                for child in sorted(children, key=lambda item: item.cost, reverse=True):
                    stack.append(child)
            return self._failure(
                MAPFStatus.EXPANSION_LIMIT if saw_expansion_limit else MAPFStatus.INFEASIBLE,
                requested,
                metrics,
                deadline,
                (
                    wire.BRANCH_LOW_LEVEL_EXPANSION_LIMIT
                    if saw_expansion_limit
                    else wire.PRIORITY_TREE_EXHAUSTED
                ),
            )
        except DeadlineExceeded:
            return self._failure(
                MAPFStatus.TIMEOUT,
                requested,
                metrics,
                deadline,
                wire.WALL_TIME_LIMIT,
            )

    def _update_plan(
        self,
        parent: _PBSNode,
        priorities: PriorityGraph,
        changed_lower_agent: str,
        request_by_id: Mapping[str, MAPFRequest],
        deadline: Deadline,
        metrics: _MutableSolverMetrics,
    ) -> tuple[_PBSNode | None, MAPFStatus]:
        """Replan the demoted agent and its topological priority descendants."""

        paths = dict(parent.paths)
        affected = {changed_lower_agent, *priorities.descendants(changed_lower_agent)}
        for agent_id in priorities.topological_suborder(affected):
            deadline.check()
            ancestors = priorities.ancestors(agent_id)
            reserved = {
                ancestor: paths[ancestor]
                for ancestor in ancestors
                if ancestor in paths
            }
            low = self._low_level.plan(
                LowLevelQuery(request=request_by_id[agent_id], reserved_paths=reserved),
                deadline,
            )
            metrics.add_low_level(low.generated, low.expanded, low.peak_open_size)
            metrics.replans += 1
            if low.path is None:
                return None, low.status
            paths[agent_id] = low.path
        return (
            _PBSNode(
                priorities,
                paths,
                sum(path.arrival_step for path in paths.values()),
            ),
            MAPFStatus.SOLVED,
        )

    def _success(
        self,
        paths: Mapping[str, MAPFPath],
        requested: int,
        metrics: _MutableSolverMetrics,
        deadline: Deadline,
    ) -> MAPFResult:
        arrival_sum, makespan, distance, waits = summarize_paths(paths, self._config)
        return MAPFResult(
            algorithm=self.algorithm_name,
            status=MAPFStatus.SOLVED,
            paths=paths,
            requested_agents=requested,
            planned_agents=len(paths),
            sum_of_arrival_steps=arrival_sum,
            makespan_steps=makespan,
            total_distance_m=distance,
            total_wait_steps=waits,
            remaining_conflicts=0,
            suboptimality_bound=None,
            metrics=self._freeze_metrics(metrics, deadline),
            failure_reason=None,
        )

    def _failure(
        self,
        status: MAPFStatus,
        requested: int,
        metrics: _MutableSolverMetrics,
        deadline: Deadline,
        reason: str,
    ) -> MAPFResult:
        return MAPFResult(
            algorithm=self.algorithm_name,
            status=status,
            paths={},
            requested_agents=requested,
            planned_agents=0,
            sum_of_arrival_steps=None,
            makespan_steps=None,
            total_distance_m=None,
            total_wait_steps=None,
            remaining_conflicts=None,
            suboptimality_bound=None,
            metrics=self._freeze_metrics(metrics, deadline),
            failure_reason=reason,
        )

    @staticmethod
    def _freeze_metrics(metrics: _MutableSolverMetrics, deadline: Deadline) -> MAPFMetrics:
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


ContinuousPBS = PBS
PriorityDAG = PriorityGraph
