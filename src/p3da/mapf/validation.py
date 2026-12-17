from __future__ import annotations

import math
from typing import Mapping, Sequence

from p3da.core.kinematics import evaluate_transition, transition_velocity
from p3da.mapf.conflicts import find_first_conflict
from p3da.mapf.deadline import Deadline
from p3da.mapf.types import MAPFConfig, MAPFPath, MAPFRequest, PathSummary


def summarize_paths(
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
) -> PathSummary:
    """Compute (sum_of_arrival_steps, makespan_steps, total_distance_m, total_wait_steps)."""

    arrivals = [path.arrival_step for path in paths.values()]
    total_distance = math.fsum(
        math.dist(
            config.navigation_grid.lattice.voxel_center(first),
            config.navigation_grid.lattice.voxel_center(second),
        )
        for path in paths.values()
        for first, second in zip(path.voxels, path.voxels[1:])
    )
    waits = sum(
        first == second
        for path in paths.values()
        for first, second in zip(path.voxels, path.voxels[1:])
    )
    return PathSummary(sum(arrivals), max(arrivals, default=0), total_distance, waits)


def verify_joint_solution(
    requests: Sequence[MAPFRequest],
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    deadline: Deadline | None = None,
) -> None:
    """Verify endpoints, obstacle clearance, kinematics, terminal braking, and separation."""

    request_by_id = {request.agent_id: request for request in requests}
    if len(request_by_id) != len(requests):
        raise InvalidSolutionError("Agent IDs in requests must be unique.")
    if set(paths) != set(request_by_id):
        raise InvalidSolutionError("Joint solution must contain paths for all requested agents.")
    for agent_id, path in paths.items():
        if deadline is not None:
            deadline.check()
        request = request_by_id[agent_id]
        if path.voxels[0] != request.start or path.voxels[-1] != request.goal:
            raise InvalidSolutionError(f"Path endpoints mismatch request for {agent_id}.")
        if path.arrival_step > config.horizon_step:
            raise InvalidSolutionError(f"Path arrival exceeds horizon_step for {agent_id}.")
        previous_velocity = request.initial_velocity_mps
        for step, (first, second) in enumerate(zip(path.voxels, path.voxels[1:])):
            if deadline is not None:
                deadline.check()
            if not config.navigation_grid.is_free(second):
                raise InvalidSolutionError(f"Path enters non-navigable voxel for {agent_id} at step {step + 1}.")
            first_position = config.navigation_grid.lattice.voxel_center(first)
            second_position = config.navigation_grid.lattice.voxel_center(second)
            if not config.navigation_grid.is_segment_free(first_position, second_position):
                raise InvalidSolutionError(f"Path intersects obstacle for {agent_id} at step {step}.")
            audit = evaluate_transition(
                first_position,
                second_position,
                config.step_duration_s,
                config.kinematic_limits,
                previous_velocity_mps=previous_velocity,
            )
            if not audit.accepted:
                raise InvalidSolutionError(f"Kinematics violated for {agent_id} at step {step}.")
            previous_velocity = transition_velocity(
                first_position,
                second_position,
                config.step_duration_s,
            )
        goal_position = config.navigation_grid.lattice.voxel_center(request.goal)
        braking = evaluate_transition(
            goal_position,
            goal_position,
            config.step_duration_s,
            config.kinematic_limits,
            previous_velocity_mps=previous_velocity,
        )
        if not braking.accepted:
            raise InvalidSolutionError(f"Terminal braking hover invalid at goal for {agent_id}.")
    conflict = find_first_conflict(paths, config, deadline)
    if conflict is not None:
        raise InvalidSolutionError(
            "Joint solution contains continuous separation conflict: "
            f"{conflict.first_agent_id}/{conflict.second_agent_id} at step {conflict.main_step}"
        )


class InvalidSolutionError(ValueError):
    """A joint path violates a feasibility constraint."""


validate_joint_solution = verify_joint_solution
