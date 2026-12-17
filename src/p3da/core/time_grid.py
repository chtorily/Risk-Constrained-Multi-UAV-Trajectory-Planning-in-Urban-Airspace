from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True, slots=True)
class EdgeCheckpoint:
    """A sub-step risk evaluation point strictly inside or terminating a main step."""

    check_index: int
    time_s: float
    edge_fraction: float


@dataclass(frozen=True, slots=True)
class TemporalGrid:
    """Map main planning steps to unique global risk checkpoint indices."""

    step_duration_s: float
    checks_per_step: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.step_duration_s) or self.step_duration_s <= 0.0:
            raise ValueError("step_duration_s must be finite and positive.")
        if (
            not isinstance(self.checks_per_step, int)
            or isinstance(self.checks_per_step, bool)
            or self.checks_per_step <= 0
        ):
            raise ValueError("checks_per_step must be a positive non-boolean integer.")


    def is_refined_by(self, finer: "TemporalGrid") -> bool:
        """Return True if every checkpoint of this grid appears in finer."""

        if not math.isclose(
            self.step_duration_s,
            finer.step_duration_s,
            rel_tol=0.0,
            abs_tol=0.0,
        ):
            return False
        return finer.checks_per_step % self.checks_per_step == 0

    @classmethod
    def nested_refinements(
        cls,
        step_duration_s: float,
        checks_per_step: Sequence[int] = (1, 2, 4, 8, 16),
    ) -> tuple["TemporalGrid", ...]:
        """Build and validate a successively nested sequence of temporal grids."""

        grids = tuple(cls(step_duration_s, count) for count in checks_per_step)
        if not grids:
            raise ValueError("checks_per_step must be non-empty.")
        if any(
            not coarser.is_refined_by(finer)
            for coarser, finer in zip(grids, grids[1:])
        ):
            raise ValueError("Successive temporal grids must be nested refinements.")
        return grids

    @property
    def check_interval_s(self) -> float:
        """Physical duration between consecutive checkpoints."""

        return self.step_duration_s / self.checks_per_step

    def main_time_s(self, main_step: int) -> float:
        """Physical time in seconds at the start of main_step."""

        if main_step < 0:
            raise ValueError("main_step must be non-negative.")
        return main_step * self.step_duration_s

    def checkpoint_index_at_step(self, main_step: int) -> int:
        """Global checkpoint index corresponding to main_step."""

        if main_step < 0:
            raise ValueError("main_step must be non-negative.")
        return main_step * self.checks_per_step

    def edge_checkpoints(self, start_main_step: int) -> tuple[EdgeCheckpoint, ...]:
        """Return half-open edge checkpoints (substeps 1..checks_per_step) after start_main_step."""

        if start_main_step < 0:
            raise ValueError("start_main_step must be non-negative.")
        base = self.checkpoint_index_at_step(start_main_step)
        return tuple(
            EdgeCheckpoint(
                check_index=base + substep,
                time_s=(base + substep) * self.check_interval_s,
                edge_fraction=substep / self.checks_per_step,
            )
            for substep in range(1, self.checks_per_step + 1)
        )

    def max_path_checkpoints(self, maximum_motion_steps: int) -> int:
        """Return total checkpoints B_i including step 0 for maximum_motion_steps."""

        if maximum_motion_steps < 0:
            raise ValueError("maximum_motion_steps must be non-negative.")
        return maximum_motion_steps * self.checks_per_step + 1

    is_nested_within = is_refined_by
    nested_family = nested_refinements

    main_check_index = checkpoint_index_at_step
    maximum_path_checks = max_path_checkpoints
