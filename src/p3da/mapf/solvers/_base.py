from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class _MutableSolverMetrics:
    low_generated: int = 0
    low_expanded: int = 0
    high_generated: int = 0
    high_expanded: int = 0
    conflict_checks: int = 0
    replans: int = 0
    peak_open_size: int = 0
    safe_interval_states: int = 0
    window_iterations: int = 0

    def add_low_level(self, generated: int, expanded: int, peak_open_size: int) -> None:
        self.low_generated += generated
        self.low_expanded += expanded
        self.peak_open_size = max(self.peak_open_size, peak_open_size)
