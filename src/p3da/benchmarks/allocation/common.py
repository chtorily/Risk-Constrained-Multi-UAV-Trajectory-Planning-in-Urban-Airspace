"""Evaluate objectives and combine planner work across allocation iterations."""

from __future__ import annotations
from typing import Mapping,Sequence,TYPE_CHECKING
from p3da.mapf import MAPFPath
from p3da.mapf_core import MAPFConfig,MAPFMetrics,summarize_paths
if TYPE_CHECKING:
    from p3da.benchmarks.solver_dispatch import SolverOutcome
def trajectory_objective(paths: Mapping[str, MAPFPath], config: MAPFConfig) -> float | None:
    """Evaluate the composite travel-time plus distance objective across planned paths."""
    if not paths:
        return None
    arrival, _, distance, _ = summarize_paths(paths, config)
    return arrival * config.step_duration_s + 0.001 * distance


def merge_metrics(outcomes: Sequence[SolverOutcome], elapsed: float) -> MAPFMetrics | None:
    metrics = [outcome.metrics for outcome in outcomes]
    present = [metric for metric in metrics if metric is not None]
    if not present:
        return None
    return MAPFMetrics(
        wall_time_s=elapsed,
        low_level_generated=sum(metric.low_level_generated or 0 for metric in present),
        low_level_expanded=sum(metric.low_level_expanded or 0 for metric in present),
        high_level_generated=None,
        high_level_expanded=None,
        conflict_checks=sum(metric.conflict_checks or 0 for metric in present),
        replans=sum(metric.replans or 0 for metric in present),
        window_iterations=None,
        safe_interval_states=None,
        peak_open_size=max((metric.peak_open_size or 0 for metric in present), default=0),
    )
