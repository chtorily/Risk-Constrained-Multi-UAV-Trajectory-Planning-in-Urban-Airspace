from __future__ import annotations
from dataclasses import replace
from typing import Mapping
from typing import Sequence
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_core import Deadline
from p3da.mapf_core import MAPFConfig
from p3da.mapf_core import MAPFResult
from p3da.mapf_core import MAPFStatus
from p3da.mapf_core import MAPFTimeout
from p3da.mapf_core import first_continuous_conflict
from p3da.mapf_core import validate_joint_solution
from p3da.mapf_low_level import ContinuousSpaceTimeAStar
from p3da.mapf_low_level import LowLevelQuery
from p3da.mapf_low_level import LowLevelResult
from p3da.mapf_prioritized import ContinuousPBS
from p3da.mapf_prioritized import PriorityDAG
from p3da.mapf_prioritized import _MutableSolverMetrics
from p3da.mapf_prioritized import _PBSNode
from p3da.models import Vector3
from p3da.models import VoxelIndex
import p3da.benchmarks.solver_dispatch as matrix
from p3da.benchmarks.baselines.fixed_admission import _ReservedRiskContext
from p3da.benchmarks.baselines.fixed_admission import FixedAdmissionRisk

class _RiskSpaceTimeAStar(ContinuousSpaceTimeAStar):
    """Low-level space-time A* enforcing nominal separation and fixed-admission co-occupancy risk."""

    def __init__(self, config: MAPFConfig, criterion: FixedAdmissionRisk) -> None:
        super().__init__(config)
        self.criterion: FixedAdmissionRisk = criterion
        self.current_agent: str = ""
        self.risk_queries: int = 0
        self.risk_pruned: int = 0
        self._reserved_context: _ReservedRiskContext | None = None

    def plan(self, query: LowLevelQuery, deadline: Deadline) -> LowLevelResult:
        self.current_agent = query.request.agent_id
        self._reserved_context = _ReservedRiskContext(self.current_agent, query.reserved_paths, {})
        return super().plan(query, deadline)

    def _risk_conflicts(
        self,
        position: Vector3,
        check: int,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> bool:
        self.risk_queries += 1
        if not reserved_paths:
            conflict = self.criterion._single_violation(self.current_agent, position, check, deadline)
        else:
            context = self._reserved_context
            if (
                context is None
                or context.agent_id != self.current_agent
                or context.reserved_paths is not reserved_paths
            ):
                context = _ReservedRiskContext(self.current_agent, reserved_paths, {})
                self._reserved_context = context
            checkpoint = context.checkpoints.get(check)
            if checkpoint is None:
                checkpoint = self.criterion.reserved_checkpoint(
                    self.current_agent, reserved_paths, check, deadline
                )
                context.checkpoints[check] = checkpoint
            conflict = self.criterion.candidate_violation(
                self.current_agent, position, check, checkpoint, deadline
            )
        if conflict is not None:
            self.risk_pruned += 1
        return conflict is not None

    def _point_conflicts(
        self,
        voxel: VoxelIndex,
        main_step: int,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> bool:
        return super()._point_conflicts(voxel, main_step, reserved_paths, deadline) or (
            self._risk_conflicts(
                self._config.navigation_grid.lattice.center(voxel),
                2 * main_step,
                reserved_paths,
                deadline,
            )
        )

    def _segment_conflicts(
        self,
        start: VoxelIndex,
        end: VoxelIndex,
        main_step: int,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> bool:
        if super()._segment_conflicts(start, end, main_step, reserved_paths, deadline):
            return True
        lattice = self._config.navigation_grid.lattice
        first = lattice.center(start)
        last = lattice.center(end)
        middle: Vector3 = (
            (first[0] + last[0]) / 2.0,
            (first[1] + last[1]) / 2.0,
            (first[2] + last[2]) / 2.0,
        )
        return self._risk_conflicts(middle, 2 * main_step + 1, reserved_paths, deadline) or (
            self._risk_conflicts(last, 2 * main_step + 2, reserved_paths, deadline)
        )


class RiskAwarePBS(ContinuousPBS):
    """Priority-Based Search branching on nominal conflicts and fixed-admission risk events."""

    algorithm_name = "risk_aware_pbs"

    def __init__(self, config: MAPFConfig, criterion: FixedAdmissionRisk) -> None:
        super().__init__(config)
        self.criterion: FixedAdmissionRisk = criterion
        self.risk_low_level: _RiskSpaceTimeAStar = _RiskSpaceTimeAStar(config, criterion)
        self._low_level = self.risk_low_level

    def _branch_pair(
        self,
        node: _PBSNode,
        deadline: Deadline,
    ) -> tuple[str, str] | None:
        nominal = first_continuous_conflict(node.paths, self._config, deadline)
        if nominal is not None:
            return nominal.first_agent_id, nominal.second_agent_id
        for check in range(self.criterion.maximum_checks):
            deadline.check()
            violation = self.criterion.first_violation(
                self.criterion.positions_at(node.paths, check), check, deadline
            )
            if violation is None:
                continue
            for index, first in enumerate(violation.participants):
                for second in violation.participants[index + 1 :]:
                    if (
                        first not in node.priorities.ancestors(second)
                        and second not in node.priorities.ancestors(first)
                    ):
                        return first, second
            raise RuntimeError(
                "All risk-conflict participants are ordered in the DAG yet failed low-level checks"
            )
        return None

    def solve_outcome(self, requests: Sequence[MAPFRequest]) -> matrix.SolverOutcome:
        """Run depth-first PBS tree search under a shared deadline across all branches."""
        deadline = Deadline(self._config.maximum_wall_time_s)
        metrics = _MutableSolverMetrics()
        by_id = {r.agent_id: r for r in requests}
        if not requests or len(by_id) != len(requests):
            raise ValueError("Requests must be non-empty with unique agent_ids")
        saw_limit = False
        try:
            roots: dict[str, MAPFPath] = {}
            for request in requests:
                low = self._low_level.plan(LowLevelQuery(request), deadline)
                metrics.add_low_level(low.generated, low.expanded, low.peak_open_size)
                metrics.replans += 1
                if low.path is None:
                    result = self._failure(
                        low.status,
                        len(requests),
                        metrics,
                        deadline,
                        low.failure_reason or "root_low_level_failed",
                    )
                    return self._outcome(result)
                roots[request.agent_id] = low.path
            root = _PBSNode(PriorityDAG(), roots, sum(p.arrival_step for p in roots.values()))
            stack = [root]
            visited = {root.priorities.edges}
            metrics.high_generated = 1
            while stack:
                deadline.check()
                if metrics.high_expanded >= self._config.maximum_high_level_expansions:
                    return self._outcome(
                        self._failure(
                            MAPFStatus.EXPANSION_LIMIT,
                            len(requests),
                            metrics,
                            deadline,
                            "high_level_expansion_limit",
                        )
                    )
                node = stack.pop()
                metrics.high_expanded += 1
                metrics.conflict_checks += 1
                pair = self._branch_pair(node, deadline)
                if pair is None:
                    validate_joint_solution(requests, node.paths, self._config, deadline)
                    return self._outcome(
                        self._success(node.paths, len(requests), metrics, deadline)
                    )
                children: list[_PBSNode] = []
                for higher, lower in (pair, (pair[1], pair[0])):
                    priorities = node.priorities.add(higher, lower)
                    if priorities is None or priorities.edges in visited:
                        continue
                    visited.add(priorities.edges)
                    child, status = self._update_plan(
                        node, priorities, lower, by_id, deadline, metrics
                    )
                    saw_limit = saw_limit or status is MAPFStatus.EXPANSION_LIMIT
                    if child is not None:
                        children.append(child)
                        metrics.high_generated += 1
                stack.extend(sorted(children, key=lambda item: item.cost, reverse=True))
            return self._outcome(
                self._failure(
                    MAPFStatus.EXPANSION_LIMIT if saw_limit else MAPFStatus.INFEASIBLE,
                    len(requests),
                    metrics,
                    deadline,
                    "branch_low_level_expansion_limit" if saw_limit else "priority_tree_exhausted",
                )
            )
        except MAPFTimeout:
            return self._outcome(
                self._failure(MAPFStatus.TIMEOUT, len(requests), metrics, deadline, "wall_time_limit")
            )

    def _outcome(self, result: MAPFResult) -> matrix.SolverOutcome:
        return replace(
            matrix._from_mapf_result(result),
            p3da_risk_queries=self.risk_low_level.risk_queries,
            p3da_risk_pruned_nodes=self.risk_low_level.risk_pruned,
            p3da_final_planning_order=self.criterion.order,
        )
