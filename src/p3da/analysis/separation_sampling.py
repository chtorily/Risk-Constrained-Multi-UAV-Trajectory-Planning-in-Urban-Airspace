"""Summarize physical separation violation rates across independent scenarios."""

from __future__ import annotations
import csv
import os
from pathlib import Path
from statistics import mean
from typing import cast
from p3da.analysis.campaign import JsonObject
from p3da.analysis.campaign import _planned_comparisons
from p3da.analysis.campaign import case_views
from p3da.analysis.campaign import exact_paired_sign
from p3da.analysis.campaign import holm_adjust
from p3da.analysis.campaign import load_observations
from p3da.benchmarks.separation_sampling import ERROR_PROCESSES
from p3da.runtime.jsonio import read_object
from p3da.runtime.progress import read_sampling_progress




def _portable_path(target: Path, anchor: Path) -> str:
    try:
        return Path(os.path.relpath(target, anchor)).as_posix()
    except ValueError:
        return target.name


def analyze_sampling(planning_path: Path, sampling_path: Path) -> JsonObject:
    """Aggregate scenario-level violation rates while preserving planned denominators."""
    _, observations = load_observations(planning_path)
    coverage = read_object(sampling_path / "coverage.json")
    covered_ids = {str(item["task_id"]) for item in cast(list[JsonObject], coverage["tasks"])}
    scoped = tuple(item for item in observations if item.task_id in covered_ids)
    views = case_views(scoped)
    by_task: dict[str, dict[str, JsonObject]] = {}
    active_groups = cast(list[str] | None, coverage.get("active_group_ids"))
    group_paths = (
        sorted((sampling_path / "groups").glob("*.json"))
        if active_groups is None
        else [sampling_path / "groups" / f"{identifier}.json" for identifier in active_groups]
    )
    pending_groups: list[str] = []
    for path in group_paths:
        if not path.exists():
            # Coverage lists are written before worker execution; unsampled groups remain pending.
            pending_groups.append(path.stem)
            continue
        record = read_object(path)
        if record.get("execution_status") != "completed":
            continue
        results = {
            str(item["error_process"]): item
            for item in cast(list[JsonObject], record["sampled_separation"])
        }
        for identifier in cast(list[str], record["source_task_ids"]):
            if identifier in by_task:
                raise ValueError(f"Duplicate sampling result recorded for task_id: {identifier}")
            by_task[identifier] = results

    summaries: list[JsonObject] = []
    for view in views:
        for process in ERROR_PROCESSES:
            measurements = [
                {"task_id": item.task_id, "scenario_index": item.scenario_index, **by_task[item.task_id][process]}
                for item in view.observations
                if item.task_id in by_task
            ]
            summaries.append(
                {
                    **view.case,
                    "error_process": process,
                    "planned_scenes": len(view.observations),
                    "sampled_scenes": len(measurements),
                    "not_sampled_scenes": len(view.observations) - len(measurements),
                    "mean_scene_event_rate": (
                        mean(cast(float, row["event_rate"]) for row in measurements)
                        if measurements
                        else None
                    ),
                    "positive_event_scenes": sum(
                        cast(int, row["any_violation_events"]) > 0 for row in measurements
                    ),
                    "statistical_unit": "scenario_not_monte_carlo_realization",
                    "subset": "all_requested_paths_returned_including_nominal_audit_failures",
                    "measurements": measurements,
                }
            )

    comparisons: list[JsonObject] = []
    unique: dict[tuple[object, ...], int] = {}
    p_values: list[float] = []
    for left, right in _planned_comparisons(views):
        left_scenes = {item.scenario_index: item for item in left.observations}
        right_scenes = {item.scenario_index: item for item in right.observations}
        declared = sorted(set(left_scenes) & set(right_scenes))
        common = [
            scene
            for scene in declared
            if left_scenes[scene].task_id in by_task and right_scenes[scene].task_id in by_task
        ]
        pairs = tuple((left_scenes[scene].task_id, right_scenes[scene].task_id) for scene in declared)
        for process in ERROR_PROCESSES:
            left_rates = [
                cast(float, by_task[left_scenes[scene].task_id][process]["event_rate"])
                for scene in common
            ]
            right_rates = [
                cast(float, by_task[right_scenes[scene].task_id][process]["event_rate"])
                for scene in common
            ]
            test = exact_paired_sign(left_rates, right_rates)
            key: tuple[object, ...] = (process, pairs)
            if key not in unique:
                unique[key] = len(p_values)
                # Keep pre-registered missing slots in the Holm family rather than shrinking family size.
                p_values.append(1.0 if test["p_exact"] is None else cast(float, test["p_exact"]))
            comparisons.append(
                {
                    "suite": left.case["suite"],
                    "left_case_id": left.case["case_id"],
                    "right_case_id": right.case["case_id"],
                    "error_process": process,
                    "declared_paired_scenes": len(declared),
                    "common_returned_paired_scenes": len(common),
                    "missing_or_not_returned_pair_count": len(declared) - len(common),
                    "subset": "both_methods_returned_all_paths",
                    "canonical_task_pairs": pairs,
                    "independent_test_index": unique[key],
                    "measurements": [
                        {
                            "scenario_index": scene,
                            "left_event_rate": a,
                            "right_event_rate": b,
                            "left_minus_right": a - b,
                        }
                        for scene, a, b in zip(common, left_rates, right_rates)
                    ],
                    **test,
                }
            )
    adjusted = holm_adjust(p_values)
    for row in comparisons:
        row["p_holm"] = (
            None if row["p_exact"] is None else adjusted[cast(int, row["independent_test_index"])]
        )
        row["holm_family_size"] = len(p_values)

    progress = read_sampling_progress(sampling_path)
    complete = (
        bool(progress["formal_planning_coverage_complete"])
        and progress.get("stopped") is not True
        and bool(progress["all_current_eligible_trajectories_sampled"])
        and not pending_groups
    )
    return {
        "analysis_status": "complete" if complete else "partial",
        "planning": _portable_path(planning_path, planning_path.parent),
        "sampling": _portable_path(sampling_path, planning_path.parent),
        "pending_group_ids": pending_groups,
        "sampling_configuration": read_object(sampling_path / "sampling_configuration.json"),
        "coverage": progress,
        "case_summaries": summaries,
        "paired_tests": comparisons,
    }


def save_csv(path: Path, rows: list[JsonObject]) -> None:
    """Write summary CSV tables omitting raw per-scenario measurement lists."""
    slim = [
        {key: value for key, value in row.items() if key not in {"measurements", "canonical_task_pairs"}}
        for row in rows
    ]
    if not slim:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(slim[0]))
        writer.writeheader()
        writer.writerows(slim)
