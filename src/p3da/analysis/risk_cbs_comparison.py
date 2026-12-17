"""Independent equal-risk CBS benchmark analysis with fixed scenario denominators and Holm families."""

from __future__ import annotations
import csv
import json
import os
from pathlib import Path
from typing import Mapping
from typing import Sequence
from typing import cast
from p3da.analysis.campaign import CaseView
from p3da.analysis.campaign import JsonObject
from p3da.analysis.campaign import TaskObservation
from p3da.analysis.campaign import _boolean
from p3da.analysis.campaign import _integer
from p3da.analysis.campaign import _number
from p3da.analysis.campaign import _object
from p3da.analysis.campaign import _objects
from p3da.analysis.campaign import _string
from p3da.analysis.campaign import case_views
from p3da.analysis.campaign import exact_mcnemar
from p3da.analysis.campaign import exact_paired_sign
from p3da.analysis.campaign import holm_adjust
from p3da.analysis.campaign import load_observations
from p3da.analysis.campaign import read_object
from p3da.analysis.campaign import summarize_case
from p3da.benchmarks.separation_sampling import ERROR_PROCESSES
from p3da.runtime.progress import read_sampling_progress




COUNTS = (10, 20, 50)


REFERENCES = ("full_p3da", "risk_aware_pbs")


METHODS = ("risk_aware_cbs", *REFERENCES)


ENDPOINTS = ("scene_complete", "risk_qualified_complete")


def _portable_path(target: Path, anchor: Path) -> str:
    try:
        return Path(os.path.relpath(target, anchor)).as_posix()
    except ValueError:
        return target.name


def _resolve_reference(input_path: Path, raw_reference: str) -> Path:
    candidate = Path(raw_reference)
    return candidate.resolve() if candidate.is_absolute() else (input_path / candidate).resolve()


def _science(case: Mapping[str, object]) -> JsonObject:
    """Return scientific parameters invariant across method labels and display aliases."""
    return {
        key: value
        for key, value in case.items()
        if key not in {"case_id", "suite", "method"}
    }


def _references(directory: Path, protocol: JsonObject) -> tuple[TaskObservation, ...]:
    """Load declared reference task records matching the frozen study protocol."""
    tasks = _objects(read_object(directory / "manifest.json")["tasks"], "tasks")
    by_id = {_string(task["task_id"], "task_id"): task for task in tasks}
    if len(by_id) != len(tasks):
        raise ValueError("Duplicate task_id entries in reference manifest")
    output: list[TaskObservation] = []
    selected: set[str] = set()
    for declaration in _objects(protocol["references"], "references"):
        identifier = _string(declaration["task_id"], "task_id")
        task = by_id[identifier]
        case = _object(declaration["case"], "case")
        cases = [
            _object(task["case"], "case"),
            *_objects(task.get("case_aliases", []), "aliases"),
        ]
        scene = _integer(task["scenario_index"], "scenario_index")
        if (
            identifier in selected
            or case not in cases
            or scene != declaration["scenario_index"]
            or case["suite"] != "risk_baseline"
            or case["method"] not in REFERENCES
        ):
            raise ValueError(
                "Reference declaration is inconsistent with the manifest or risk configuration"
            )
        selected.add(identifier)
        path = directory / "tasks" / f"{identifier}.json"
        record = read_object(path) if path.exists() else None
        status = (
            "missing"
            if record is None
            else _string(record["execution_status"], "execution_status")
        )
        if record is not None and record["task"] != task:
            raise ValueError(f"Reference task record mismatches manifest: {path.name}")
        result = None
        if record is not None and status == "completed":
            if record.get("result") is None:
                status = "missing_result"
            else:
                result = _object(record["result"], "result")
                for endpoint in ENDPOINTS:
                    _boolean(result[endpoint], endpoint)
        output.append(TaskObservation(identifier, scene, (case,), status, result, record, path))
    return tuple(output)


def _views(
    observations: Sequence[TaskObservation],
    methods: Sequence[str],
) -> dict[tuple[int, str], CaseView]:
    """Build full 30-scenario CaseViews per method and fleet size without dropping missing tasks."""
    views: dict[tuple[int, str], CaseView] = {}
    for view in case_views(observations):
        key = _integer(view.case["agent_count"], "agent_count"), _string(view.case["method"], "method")
        if key in views or key[1] not in methods or key[0] not in COUNTS:
            raise ValueError("Risk-CBS study contains duplicate or out-of-scope configuration")
        expected_suite = "risk_cbs" if key[1] == "risk_aware_cbs" else "risk_baseline"
        if view.case["suite"] != expected_suite:
            raise ValueError("Suite declaration does not match method name")
        if {item.scenario_index for item in view.observations} != set(range(30)):
            raise ValueError("Each configuration must declare all 30 scenario indices")
        views[key] = view
    if set(views) != {(count, method) for count in COUNTS for method in methods}:
        raise ValueError("Missing required configuration in Risk-CBS study")
    return views


def _scenes(directory: Path, case: JsonObject) -> list[JsonObject]:
    """Load frozen scenario records from the batch snapshot directory."""
    return _objects(
        read_object(directory / "source_snapshot" / str(case["scenario_path"]))["scenarios"],
        "scenarios",
    )


def _validate(
    views: Mapping[tuple[int, str], CaseView],
    input_path: Path,
    reference: Path,
) -> None:
    """Verify scientific pairing conditions and scenario identities across configurations."""
    for count in COUNTS:
        prototype = views[count, "risk_aware_cbs"].case
        new_scenes = _scenes(input_path, prototype)
        for method in METHODS:
            view = views[count, method]
            scenes = _scenes(input_path if method == "risk_aware_cbs" else reference, view.case)
            if _science(view.case) != _science(prototype):
                raise ValueError("CBS and reference scientific configurations do not match")
            for item in view.observations:
                expected = scenes[item.scenario_index]
                identity = expected["scenario_id"], expected["seed"]
                new = new_scenes[item.scenario_index]
                if identity != (new["scenario_id"], new["seed"]):
                    raise ValueError("Frozen scenario identity or RNG seed mismatch")
                if item.result is not None and identity != (
                    item.result["scenario_id"],
                    item.result["seed"],
                ):
                    raise ValueError("Task result scenario_id or seed mismatches frozen input")


def _adjust(rows: list[JsonObject], size: int) -> None:
    """Apply Holm correction over a fixed test family; preserve null for inestimable rows."""
    if len(rows) != size:
        raise ValueError(f"Expected Holm family size {size}, got {len(rows)}")
    adjusted = holm_adjust(
        [1.0 if row["p_exact"] is None else cast(float, row["p_exact"]) for row in rows]
    )
    for row, value in zip(rows, adjusted):
        row.update(
            {
                "family_size": size,
                "p_holm": None if row["p_exact"] is None else value,
                "test_status": "not_estimable" if row["p_exact"] is None else "estimated",
            }
        )


def _sampling(
    directory: Path,
    observations: Sequence[TaskObservation],
) -> tuple[dict[str, JsonObject], bool, JsonObject]:
    """Load physical separation sampling records using batch coverage declarations."""
    sampling = directory / "sampling"
    coverage = read_object(sampling / "coverage.json")
    settings = read_object(sampling / "sampling_configuration.json")
    expected_settings = {
        "samples_per_error_process": 2000,
        "sample_batch": 32,
        "threshold_m": 15.0,
        "error_processes": list(ERROR_PROCESSES),
    }
    if any(settings.get(key) != value for key, value in expected_settings.items()):
        raise ValueError("Physical sampling settings deviate from the 2000-sample / 15 m protocol")
    coverage_rows = _objects(coverage["tasks"], "coverage tasks")
    covered = {_string(row["task_id"], "task_id"): row for row in coverage_rows}
    if len(covered) != len(coverage_rows):
        raise ValueError("Duplicate task_id entries in sampling coverage")
    eligible: dict[str, TaskObservation] = {}
    for item in observations:
        count = _integer(item.cases[0]["agent_count"], "agent_count")
        if count > 20:
            continue
        row = covered.get(item.task_id)
        if (
            row is None
            or row["scenario_index"] != item.scenario_index
            or _science(_object(row["case"], "case")) != _science(item.cases[0])
        ):
            raise ValueError("Sampling coverage missing scheduled task or case mismatch")
        if item.result is None:
            continue
        raw = _object(read_object(item.result_path)["result"], "result")
        evidence = _objects(raw["path_evidence"], "path_evidence")
        returned = raw["planned_agents"] == count and len(evidence) == count
        if returned and len({_string(path["agent_id"], "agent_id") for path in evidence}) != count:
            raise ValueError("Duplicate agent_id in returned path_evidence")
        if returned != (row["sampling_eligibility"] == "all_paths_returned"):
            raise ValueError("Sampling eligibility contradicts returned path_evidence")
        if returned:
            eligible[item.task_id] = item
    mapped: dict[str, JsonObject] = {}
    for group_id in cast(list[str], coverage["active_group_ids"]):
        path = sampling / "groups" / f"{group_id}.json"
        if not path.exists():
            continue
        group = read_object(path)
        if group.get("execution_status") != "completed":
            continue
        measurements = _objects(group["sampled_separation"], "sampled_separation")
        processes = {_string(row["error_process"], "error_process"): row for row in measurements}
        if len(measurements) != 4 or set(processes) != set(ERROR_PROCESSES):
            raise ValueError("Completed sampling group missing one or more error processes")
        for identifier in cast(list[str], group["source_task_ids"]):
            if identifier not in eligible:
                continue
            item = eligible[identifier]
            if identifier in mapped or group["scenario_seed"] != cast(JsonObject, item.result)["seed"]:
                raise ValueError("Duplicate sampling group mapping or scenario seed mismatch")
            for measurement in measurements:
                events = _integer(measurement["any_violation_events"], "any_violation_events")
                if (
                    measurement["samples"] != 2000
                    or not 0 <= events <= 2000
                    or measurement["agents"] != item.cases[0]["agent_count"]
                    or measurement["checkpoints"] != 241
                    or measurement["separation_threshold_m"] != 15.0
                    or _number(measurement["event_rate"], "event_rate") != events / 2000
                ):
                    raise ValueError("Sampled separation measurement fails count or threshold checks")
            mapped[identifier] = {
                "group_path": _portable_path(path, directory),
                "processes": processes,
            }
    progress = read_sampling_progress(sampling)
    complete = (
        set(mapped) == set(eligible)
        and progress.get("formal_planning_coverage_complete") is True
        and progress.get("all_current_eligible_trajectories_sampled") is True
        and progress.get("stopped") is not True
    )
    return mapped, complete, settings


def analyze(input_path: Path, reference: Path, *, planning_only: bool = False) -> JsonObject:
    """Compute paired planning (Holm n=12) and physical sampling (Holm n=16) comparisons."""
    input_path, reference = input_path.resolve(), reference.resolve()
    protocol = read_object(input_path / "study_protocol.json")
    if _resolve_reference(input_path, _string(protocol["reference"], "reference")) != reference:
        raise ValueError("Reference directory disagrees with study_protocol.json")
    _, new = load_observations(input_path)
    old = _references(reference, protocol)
    views = {**_views(new, ("risk_aware_cbs",)), **_views(old, REFERENCES)}
    _validate(views, input_path, reference)
    summaries = [summarize_case(views[count, method]) for count in COUNTS for method in METHODS]
    rows: list[JsonObject] = []
    physical: list[JsonObject] = []
    physical_summaries: list[JsonObject] = []
    samples: dict[str, dict[str, JsonObject]] = {}
    sampled_complete = False
    if not planning_only:
        new_samples, new_complete, new_settings = _sampling(input_path, new)
        old_samples, old_complete, old_settings = _sampling(reference, old)
        ignored = {"workers", "resource_policy"}
        if {k: v for k, v in new_settings.items() if k not in ignored} != {
            k: v for k, v in old_settings.items() if k not in ignored
        }:
            raise ValueError("Physical sampling scientific configurations differ across batches")
        samples = {"risk_aware_cbs": new_samples, **{method: old_samples for method in REFERENCES}}
        sampled_complete = new_complete and old_complete

    for count in COUNTS:
        left = {item.scenario_index: item for item in views[count, "risk_aware_cbs"].observations}
        for method in REFERENCES:
            right = {item.scenario_index: item for item in views[count, method].observations}
            common = [
                index
                for index in range(30)
                if left[index].result is not None and right[index].result is not None
            ]
            for endpoint in ENDPOINTS:
                rows.append(
                    {
                        "agent_count": count,
                        "left_method": "risk_aware_cbs",
                        "right_method": method,
                        "endpoint": endpoint,
                        "declared_n": 30,
                        "missing_pair_n": 30 - len(common),
                        **exact_mcnemar(
                            [_boolean(cast(JsonObject, left[i].result)[endpoint], endpoint) for i in common],
                            [_boolean(cast(JsonObject, right[i].result)[endpoint], endpoint) for i in common],
                        ),
                    }
                )
            if count > 20 or planning_only:
                continue
            paired = [
                i
                for i in range(30)
                if left[i].task_id in samples["risk_aware_cbs"] and right[i].task_id in samples[method]
            ]
            for process in ERROR_PROCESSES:
                measurements: list[JsonObject] = []
                for index in paired:
                    values: list[float] = []
                    for item, name in ((left[index], "risk_aware_cbs"), (right[index], method)):
                        values.append(
                            cast(
                                float,
                                _object(
                                    _object(samples[name][item.task_id]["processes"], "processes")[process],
                                    "process",
                                )["event_rate"],
                            )
                        )
                    measurements.append(
                        {
                            "scenario_index": index,
                            "left_task_id": left[index].task_id,
                            "right_task_id": right[index].task_id,
                            "left_event_rate": values[0],
                            "right_event_rate": values[1],
                        }
                    )
                physical.append(
                    {
                        "agent_count": count,
                        "left_method": "risk_aware_cbs",
                        "right_method": method,
                        "error_process": process,
                        "declared_n": 30,
                        "missing_pair_n": 30 - len(paired),
                        **exact_paired_sign(
                            [cast(float, row["left_event_rate"]) for row in measurements],
                            [cast(float, row["right_event_rate"]) for row in measurements],
                        ),
                        "measurements": measurements,
                    }
                )

    _adjust(rows, 12)
    if not planning_only:
        _adjust(physical, 16)
        for count in (10, 20):
            for method in METHODS:
                members = views[count, method].observations
                for process in ERROR_PROCESSES:
                    values = [
                        cast(JsonObject, samples[method][item.task_id]["processes"])[process]
                        for item in members
                        if item.task_id in samples[method]
                    ]
                    physical_summaries.append(
                        {
                            "agent_count": count,
                            "method": method,
                            "error_process": process,
                            "declared_n": 30,
                            "sampled_n": len(values),
                            "mean_event_rate": (
                                sum(
                                    cast(float, _object(value, "measurement")["event_rate"])
                                    for value in values
                                )
                                / len(values)
                            )
                            if values
                            else None,
                            "measurements": values,
                        }
                    )
    complete = all(item.result is not None for item in (*new, *old))
    return {
        "analysis_status": "complete" if complete and (planning_only or sampled_complete) else "partial",
        "analysis_scope": "planning_only" if planning_only else "planning_and_physical",
        "input": input_path.name,
        "reference": _portable_path(reference, input_path),
        "statistical_unit": "scenario",
        "planning_family_size": 12,
        "physical_family_size": 16,
        "physical_analysis_status": (
            "not_started" if planning_only else ("complete" if sampled_complete else "partial")
        ),
        "runtime_interpretation": (
            "Cross-batch wall-clock runtimes are descriptive records across resource policies "
            "and are not used for cross-batch speed ranking."
        ),
        "case_summaries": summaries,
        "planning_paired_tests": rows,
        "physical_case_summaries": physical_summaries,
        "physical_paired_tests": physical,
        "source_index": [
            {
                "source": (
                    input_path.name
                    if method == "risk_aware_cbs"
                    else _portable_path(reference, input_path)
                ),
                "method": method,
                "agent_count": count,
                "task_id": item.task_id,
                "scenario_index": item.scenario_index,
                "result_path": _portable_path(
                    item.result_path,
                    input_path if method == "risk_aware_cbs" else reference,
                ),
                "execution_status": item.execution_status,
                "sampling": samples.get(method, {}).get(item.task_id),
            }
            for count in COUNTS
            for method in METHODS
            for item in views[count, method].observations
        ],
    }


def write_analysis(output: Path, summary: JsonObject) -> None:
    """Write summary.json and companion CSV tables for the Risk-CBS study."""
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    for name in (
        "case_summaries",
        "planning_paired_tests",
        "physical_case_summaries",
        "physical_paired_tests",
        "source_index",
    ):
        rows = _objects(summary[name], name)
        if not rows:
            continue
        keys = list(dict.fromkeys(key for row in rows for key in row))
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
                for row in rows
            )
