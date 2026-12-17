from __future__ import annotations

import math
from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from p3da.core.geometry import closest_approach_distance
from p3da.core.types import VoxelIndex
from p3da.mapf.deadline import Deadline
from p3da.mapf.types import MAPFConfig, MAPFPath


@dataclass(frozen=True, slots=True)
class SafeInterval:
    """Closed main-step interval [start_step, end_step] free of reserved agent conflicts."""

    interval_id: int
    start_step: int
    end_step: int

    def contains(self, main_step: int) -> bool:
        return self.start_step <= main_step <= self.end_step


class SafeIntervalTable:
    """Lazy safe-interval generator against continuous reserved segments."""

    def __init__(
        self,
        config: MAPFConfig,
        reserved_paths: Mapping[str, MAPFPath],
        deadline: Deadline,
    ) -> None:
        self._config = config
        self._reserved_paths = MappingProxyType(dict(reserved_paths))
        self._deadline = deadline
        self._cache: dict[VoxelIndex, tuple[SafeInterval, ...]] = {}
        lattice = config.navigation_grid.lattice
        self._point_positions_by_step = tuple(
            tuple(lattice.voxel_center(path.voxel_at(step)) for path in self._reserved_paths.values())
            for step in range(config.horizon_step + 1)
        )
        self._segments_by_step = tuple(
            tuple(
                (lattice.voxel_center(path.voxel_at(step)), lattice.voxel_center(path.voxel_at(step + 1)))
                for path in self._reserved_paths.values()
            )
            for step in range(config.horizon_step)
        )
        self._segment_cache: dict[tuple[VoxelIndex, VoxelIndex, int], bool] = {}

    @property
    def generated_interval_count(self) -> int:
        return sum(len(intervals) for intervals in self._cache.values())

    def intervals(self, voxel: VoxelIndex) -> tuple[SafeInterval, ...]:
        """Compute maximal collision-free wait intervals at voxel."""

        cached = self._cache.get(voxel)
        if cached is not None:
            return cached
        if not self._config.navigation_grid.is_free(voxel):
            self._cache[voxel] = ()
            return ()
        point_safe = [
            self._point_safe(voxel, step) for step in range(self._config.horizon_step + 1)
        ]
        intervals: list[SafeInterval] = []
        start: int | None = None
        for step, safe in enumerate(point_safe):
            self._deadline.check()
            if safe and start is None:
                start = step
            should_close = False
            if start is not None:
                if step == self._config.horizon_step or (
                    not point_safe[step + 1] or not self._segment_safe(voxel, voxel, step)
                ):
                    should_close = True
            if should_close and start is not None:
                intervals.append(SafeInterval(len(intervals), start, step))
                start = None
        frozen = tuple(intervals)
        self._cache[voxel] = frozen
        return frozen

    def interval_at(self, voxel: VoxelIndex, main_step: int) -> SafeInterval | None:
        return next(
            (interval for interval in self.intervals(voxel) if interval.contains(main_step)),
            None,
        )

    def is_segment_safe(self, start: VoxelIndex, end: VoxelIndex, main_step: int) -> bool:
        return self._segment_safe(start, end, main_step)

    def _point_safe(self, voxel: VoxelIndex, main_step: int) -> bool:
        lattice = self._config.navigation_grid.lattice
        candidate = lattice.voxel_center(voxel)
        minimum_distance = (
            self._config.separation_constraint.minimum_distance_m
            + self._config.separation_constraint.safety_margin_m
        )
        for other in self._point_positions_by_step[main_step]:
            self._deadline.check()
            if math.dist(candidate, other) < minimum_distance:
                return False
        return True

    def _segment_safe(self, start: VoxelIndex, end: VoxelIndex, main_step: int) -> bool:
        key = (start, end, main_step)
        cached = self._segment_cache.get(key)
        if cached is not None:
            return cached
        lattice = self._config.navigation_grid.lattice
        candidate_start = lattice.voxel_center(start)
        candidate_end = lattice.voxel_center(end)
        minimum_distance = (
            self._config.separation_constraint.minimum_distance_m
            + self._config.separation_constraint.safety_margin_m
        )
        for other_start, other_end in self._segments_by_step[main_step]:
            self._deadline.check()
            distance = closest_approach_distance(
                candidate_start,
                candidate_end,
                other_start,
                other_end,
            )
            if distance < minimum_distance:
                self._segment_cache[key] = False
                return False
        self._segment_cache[key] = True
        return True

    containing = interval_at
    segment_safe = is_segment_safe
