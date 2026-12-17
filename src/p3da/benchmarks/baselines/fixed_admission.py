"""Cooperative priority-repair A* baseline and risk-aware Priority-Based Search (PBS)."""

from __future__ import annotations
from collections import OrderedDict
from dataclasses import dataclass
import math
from typing import Mapping
from typing import Sequence
from p3da.mapf import MAPFPath
from p3da.mapf import MAPFRequest
from p3da.mapf_core import Deadline
from p3da.mapf_core import MAPFConfig
from p3da.models import Vector3
from p3da.occupancy import RiskEstimate
from p3da.occupancy import SharedOccupancyField
from p3da.probability import DiagonalGaussianModel
from p3da.probability import OccupancyDistribution
from p3da.probability import SupportPolicy
from p3da.probability import _radius_for_tail_budget
from p3da.risk import FleetRiskBudget
from p3da.risk import RiskBudget
from p3da.risk import support_tail_mass_for_uniform_fleet_budget
from p3da.timegrid import TemporalGrid




@dataclass(frozen=True, slots=True)
class RiskConflict:
    """Risk constraint violation together with its participating agents at a checkpoint."""

    agent_id: str
    check_index: int
    participants: tuple[str, ...]
    conservative_upper_bound: float
    local_limit: float


@dataclass(frozen=True, slots=True)
class _ReservedCheckpoint:
    prefix_field: SharedOccupancyField
    prefix: tuple[str, ...]
    following: tuple[tuple[str, Vector3], ...]
    prefix_violation: RiskConflict | None


@dataclass(slots=True)
class _ReservedRiskContext:
    agent_id: str
    reserved_paths: Mapping[str, MAPFPath]
    checkpoints: dict[int, _ReservedCheckpoint]


class FixedAdmissionRisk:
    """Shared fixed-admission co-occupancy risk evaluator for baseline search methods."""

    def __init__(
        self,
        requests: Sequence[MAPFRequest],
        config: MAPFConfig,
        models: Mapping[str, DiagonalGaussianModel],
        delta_fleet: float,
        maximum_certificate_error_fraction: float,
    ) -> None:
        self.order: tuple[str, ...] = tuple(r.agent_id for r in requests)
        self.config: MAPFConfig = config
        self.models: dict[str, DiagonalGaussianModel] = dict(models)
        self.fraction: float = maximum_certificate_error_fraction
        self.temporal: TemporalGrid = TemporalGrid(config.step_duration_s, 2)
        self.maximum_checks: int = self.temporal.maximum_path_checks(config.horizon_step)
        self.budget: FleetRiskBudget = FleetRiskBudget.uniform(delta_fleet, self.order)
        self.path_budgets: dict[str, RiskBudget] = {
            agent_id: self.budget.path_budget(agent_id, self.maximum_checks)
            for agent_id in self.order
        }
        self.support: SupportPolicy = SupportPolicy(
            max_tail_mass=support_tail_mass_for_uniform_fleet_budget(
                delta_fleet,
                len(requests),
                self.maximum_checks,
                maximum_certificate_error_fraction=maximum_certificate_error_fraction,
                tail_error_share=0.5,
                maximum_tail_mass=1.0e-8,
            )
        )
        self._distributions: OrderedDict[tuple[int, Vector3], OccupancyDistribution] = OrderedDict()
        self._support_radius: float = _radius_for_tail_budget(self.support.max_tail_mass)
        self._zero_validation: OrderedDict[tuple[int, Vector3], bool] = OrderedDict()

    def _distribution(self, agent_id: str, position: Vector3) -> OccupancyDistribution:
        model = self.models[agent_id]
        key = (id(model), position)
        cached = self._distributions.get(key)
        if cached is not None:
            self._distributions.move_to_end(key)
            return cached
        distribution = model.distribution(position, self.config.navigation_grid.lattice, self.support)
        self._distributions[key] = distribution
        if len(self._distributions) > 65_536:
            self._distributions.popitem(last=False)
        return distribution

    def _zero_event_validated(self, agent_id: str, position: Vector3) -> bool:
        """Validate certificate domain coverage when an agent has zero preceding agents."""
        if len(position) != 3 or not all(math.isfinite(value) for value in position):
            raise ValueError("mean_m must contain three finite coordinates")
        model = self.models[agent_id]
        key = (id(model), position)
        cached = self._zero_validation.get(key)
        if cached is not None:
            self._zero_validation.move_to_end(key)
            return cached
        lattice = self.config.navigation_grid.lattice
        lower: Vector3 = tuple(
            mean - self._support_radius * sigma
            for mean, sigma in zip(position, model.stddev_m)
        )
        upper_inside: Vector3 = tuple(
            math.nextafter(mean + self._support_radius * sigma, -math.inf)
            for mean, sigma in zip(position, model.stddev_m)
        )
        lower_index = lattice.index_of(lower)
        upper_index = lattice.index_of(upper_inside)
        terms = math.prod(upper - lower + 1 for lower, upper in zip(lower_index, upper_index))
        if terms > self.support.max_voxels:
            raise ValueError(
                f"Gaussian support requires {terms} voxels, exceeding limit {self.support.max_voxels}"
            )
        certificate = model.numerical_error_certificate
        validated = (
            certificate.supports_distribution(
                model.stddev_m, position, lattice, self._support_radius, terms
            )
            and certificate.risk_aggregation_validated
        )
        self._zero_validation[key] = validated
        if len(self._zero_validation) > 65_536:
            self._zero_validation.popitem(last=False)
        return validated

    def _accepted(self, estimate: RiskEstimate, local: float) -> bool:
        error = estimate.tail_overlap_upper_bound + estimate.numerical_error_upper_bound
        return (
            estimate.numerical_error_validated
            and estimate.conservative_upper_bound <= local
            and error <= self.fraction * local
        )

    def _event_violation(
        self,
        agent_id: str,
        distribution: OccupancyDistribution,
        field: SharedOccupancyField,
        participants: tuple[str, ...],
        check_index: int,
    ) -> RiskConflict | None:
        estimate = field.evaluate_candidate(check_index, distribution)
        local = self.path_budgets[agent_id].local_limit_for_ordinal(check_index)
        if self._accepted(estimate, local):
            return None
        return RiskConflict(
            agent_id,
            check_index,
            (*participants, agent_id),
            estimate.conservative_upper_bound,
            local,
        )

    def _single_violation(
        self,
        agent_id: str,
        position: Vector3,
        check_index: int,
        deadline: Deadline,
    ) -> RiskConflict | None:
        deadline.check()
        local = self.path_budgets[agent_id].local_limit_for_ordinal(check_index)
        if self._zero_event_validated(agent_id, position):
            return None
        return RiskConflict(agent_id, check_index, (agent_id,), 0.0, local)

    def first_violation(
        self,
        positions: Mapping[str, Vector3],
        check_index: int,
        deadline: Deadline,
    ) -> RiskConflict | None:
        """Scan agents in fixed admission order and return the first risk violation at check_index."""
        known = tuple(agent_id for agent_id in self.order if agent_id in positions)
        if len(known) == 1:
            return self._single_violation(known[0], positions[known[0]], check_index, deadline)
        field = SharedOccupancyField()
        participants: list[str] = []
        for index, agent_id in enumerate(known):
            deadline.check()
            distribution = self._distribution(agent_id, positions[agent_id])
            violation = self._event_violation(
                agent_id, distribution, field, tuple(participants), check_index
            )
            if violation is not None:
                return violation
            if index + 1 < len(known):
                field.inject_agent(agent_id, {check_index: distribution})
            participants.append(agent_id)
        return None

    def reserved_checkpoint(
        self,
        agent_id: str,
        reserved_paths: Mapping[str, MAPFPath],
        check_index: int,
        deadline: Deadline,
    ) -> _ReservedCheckpoint:
        """Build the prefix SharedOccupancyField preceding agent_id at check_index."""
        positions = self.positions_at(reserved_paths, check_index)
        field = SharedOccupancyField()
        prefix: list[str] = []
        following: list[tuple[str, Vector3]] = []
        before_candidate = True
        for known_id in self.order:
            if known_id == agent_id:
                before_candidate = False
                continue
            if known_id not in positions:
                continue
            if not before_candidate:
                following.append((known_id, positions[known_id]))
                continue
            deadline.check()
            distribution = self._distribution(known_id, positions[known_id])
            violation = self._event_violation(
                known_id, distribution, field, tuple(prefix), check_index
            )
            if violation is not None:
                return _ReservedCheckpoint(field, tuple(prefix), (), violation)
            field.inject_agent(known_id, {check_index: distribution})
            prefix.append(known_id)
        return _ReservedCheckpoint(field, tuple(prefix), tuple(following), None)

    def candidate_violation(
        self,
        agent_id: str,
        position: Vector3,
        check_index: int,
        context: _ReservedCheckpoint,
        deadline: Deadline,
    ) -> RiskConflict | None:
        """Check whether placing agent_id at position violates its limit or any follower limit."""
        deadline.check()
        if context.prefix_violation is not None:
            return context.prefix_violation
        distribution = self._distribution(agent_id, position)
        violation = self._event_violation(
            agent_id, distribution, context.prefix_field, context.prefix, check_index
        )
        if violation is not None or not context.following:
            return violation
        field = context.prefix_field.clone()
        field.inject_agent(agent_id, {check_index: distribution})
        participants = (*context.prefix, agent_id)
        for index, (following_id, following_position) in enumerate(context.following):
            deadline.check()
            following_distribution = self._distribution(following_id, following_position)
            violation = self._event_violation(
                following_id, following_distribution, field, participants, check_index
            )
            if violation is not None:
                return violation
            if index + 1 < len(context.following):
                field.inject_agent(following_id, {check_index: following_distribution})
            participants = (*participants, following_id)
        return None

    def positions_at(
        self,
        paths: Mapping[str, MAPFPath],
        check_index: int,
    ) -> dict[str, Vector3]:
        step, half = divmod(check_index, 2)
        lattice = self.config.navigation_grid.lattice
        output: dict[str, Vector3] = {}
        for agent_id, path in paths.items():
            start = lattice.center(path.voxel_at(step))
            end = lattice.center(path.voxel_at(step + 1))
            output[agent_id] = (
                ((start[0] + end[0]) / 2.0, (start[1] + end[1]) / 2.0, (start[2] + end[2]) / 2.0)
                if half
                else start
            )
        return output
