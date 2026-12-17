from __future__ import annotations

from typing import Iterator, Mapping

from p3da.core.geometry import closest_approach
from p3da.mapf.deadline import Deadline
from p3da.mapf.types import MAPFConfig, MAPFPath, PairConflict


def iter_conflicts(
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    deadline: Deadline | None = None,
) -> Iterator[PairConflict]:
    """Return all conflicts in step and agent order."""

    identifiers = sorted(paths)
    for step in range(config.horizon_step):
        if deadline is not None:
            deadline.check()
        for first_index, first_id in enumerate(identifiers):
            first_path = paths[first_id]
            for second_id in identifiers[first_index + 1 :]:
                second_path = paths[second_id]
                first_start = first_path.voxel_at(step)
                first_end = first_path.voxel_at(step + 1)
                second_start = second_path.voxel_at(step)
                second_end = second_path.voxel_at(step + 1)
                separation = closest_approach(
                    config.navigation_grid.lattice.voxel_center(first_start),
                    config.navigation_grid.lattice.voxel_center(first_end),
                    config.navigation_grid.lattice.voxel_center(second_start),
                    config.navigation_grid.lattice.voxel_center(second_end),
                )
                if not config.separation_constraint.is_satisfied_by(separation):
                    yield PairConflict(
                        first_agent_id=first_id,
                        second_agent_id=second_id,
                        main_step=step,
                        first_start=first_start,
                        first_end=first_end,
                        second_start=second_start,
                        second_end=second_end,
                        minimum_distance_m=separation.minimum_distance_m,
                    )


def find_first_conflict(
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    deadline: Deadline | None = None,
) -> PairConflict | None:
    """Return the lexicographically earliest synchronous separation conflict, if any."""

    return next(iter_conflicts(paths, config, deadline), None)


def count_conflicts(
    paths: Mapping[str, MAPFPath],
    config: MAPFConfig,
    deadline: Deadline | None = None,
) -> int:
    """Count total pairwise step conflicts across the joint horizon."""

    return sum(1 for _ in iter_conflicts(paths, config, deadline))


first_continuous_conflict = find_first_conflict
count_continuous_conflicts = count_conflicts
