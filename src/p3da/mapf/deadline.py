from __future__ import annotations

import math
import time
from typing import Callable


class DeadlineExceeded(RuntimeError):
    """Internal control exception raised when shared wall-clock budget expires."""


class Deadline:
    """Shared wall-clock timer enforced across high-level and low-level MAPF search."""

    def __init__(
        self,
        maximum_wall_time_s: float,
        clock: Callable[[], float] = time.perf_counter,
        *,
        deadline_monotonic_s: float | None = None,
        deadline_perf_s: float | None = None,
    ) -> None:
        if not math.isfinite(maximum_wall_time_s) or maximum_wall_time_s <= 0.0:
            raise ValueError("maximum_wall_time_s must be finite and positive.")
        if deadline_perf_s is not None:
            deadline_monotonic_s = deadline_perf_s
        if deadline_monotonic_s is not None and not math.isfinite(deadline_monotonic_s):
            raise ValueError("deadline_monotonic_s must be finite or None.")
        self._clock: Callable[[], float] = clock
        self._started_at: float = clock()
        self._expires_at: float = (
            self._started_at + maximum_wall_time_s
            if deadline_monotonic_s is None
            else deadline_monotonic_s
        )

    @property
    def elapsed_s(self) -> float:
        """Elapsed wall-clock seconds since this Deadline was constructed."""

        return self._clock() - self._started_at

    def is_expired(self) -> bool:
        """Return True once the configured wall-clock deadline has been reached."""

        return self._clock() >= self._expires_at

    def raise_if_expired(self) -> None:
        """Raise DeadlineExceeded if the shared wall-clock budget is exhausted."""

        if self.is_expired():
            raise DeadlineExceeded("MAPF wall-clock time budget exhausted.")

    expired = is_expired
    check = raise_if_expired


MAPFTimeout = DeadlineExceeded
