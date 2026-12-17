"""Analyze main matrix batches, paired endpoints, Holm-adjusted tests, and policy outcomes."""

from __future__ import annotations
from p3da.analysis._json_guards import _object,_integer,_boolean,_string,_number,_required_number
from collections import Counter
import csv
from dataclasses import asdict
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
from statistics import mean
from statistics import stdev
from typing import Mapping
from typing import Sequence
from typing import cast
from scipy.stats import binomtest
from p3da.mapf import MAPFRequest
from p3da.models import Vector3
from p3da.models import VoxelIndex
from p3da.benchmarks.queue_policy import GROUP_ORDER
from p3da.benchmarks.queue_policy import POLICY_ORDER
from p3da.benchmarks.queue_policy import PairedPolicyOutcome
from p3da.benchmarks.queue_policy import PolicyGroup
from p3da.benchmarks.queue_policy import PolicyName
from p3da.benchmarks.queue_policy import PolicyRequestOutcome
from p3da.benchmarks.queue_policy import pair_policy_outcomes
from p3da.benchmarks.queue_policy import summarize_policy_outcomes
from p3da.benchmarks.queue_policy import summarize_policy_pairs










JsonObject = dict[str, object]


ENDPOINTS: tuple[str, ...] = ("scene_complete", "risk_qualified_complete")


METRICS: tuple[str, ...] = (
    "planned_agents",
    "path_return_rate",
    "solver_runtime_s",
    "offline_risk_audit_runtime_s",
    "total_runtime_s",
    "total_distance_m",
    "sum_of_arrival_steps",
    "makespan_steps",
    "total_wait_steps",
    "minimum_nominal_separation_m",
    "total_generated_nodes",
    "total_expanded_nodes",
    "fleet_union_bound",
    "fleet_budget_utilization",
    "pairwise_model_union_bound",
    "p3da_risk_pruned_nodes",
    "p3da_separation_pruned_nodes",
)


CASE_ID_KEYS = frozenset({"case_id", "suite"})


COMPLETE_FLEET_METRICS = frozenset({
    "total_distance_m",
    "sum_of_arrival_steps",
    "makespan_steps",
    "total_wait_steps",
    "minimum_nominal_separation_m",
})


CONTINUOUS_METRICS: tuple[str, ...] = (
    "solver_runtime_s",
    "total_distance_m",
    "sum_of_arrival_steps",
    "makespan_steps",
    "total_wait_steps",
    "minimum_nominal_separation_m",
)


@dataclass(frozen=True, slots=True)
class TaskObservation:
    """Unique executed task record paired with one or more alias case views."""

    task_id: str
    scenario_index: int
    cases: tuple[JsonObject, ...]
    execution_status: str
    result: JsonObject | None
    record: JsonObject | None
    result_path: Path


@dataclass(frozen=True, slots=True)
class CaseView:
    """View of scheduled tasks sharing a single case configuration or display alias."""

    case: JsonObject
    observations: tuple[TaskObservation, ...]


@dataclass(frozen=True, slots=True)
class ComparisonMembers:
    """Declared and observed scenario intersection for a paired case comparison."""

    left: dict[int, TaskObservation]
    right: dict[int, TaskObservation]
    declared: tuple[int, ...]
    paired: tuple[int, ...]
    canonical_pairs: tuple[tuple[str, str], ...]
    only_left: tuple[int, ...]
    only_right: tuple[int, ...]


def _portable_path(target: Path, anchor: Path) -> str:
    try:
        return Path(os.path.relpath(target, anchor)).as_posix()
    except ValueError:
        return target.name


def _objects(value: object, label: str) -> list[JsonObject]:
    """Validate an array of string-keyed JSON objects."""
    if not isinstance(value, list):
        raise ValueError(f"{label} must be an array")
    return [_object(item, label) for item in value]

def _strings(value: object, label: str) -> tuple[str, ...]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be an array of strings")
    return tuple(_string(item, label) for item in value)

def _components(value: object, label: str) -> tuple[object, object, object]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{label} must contain three components")
    return value[0], value[1], value[2]


from p3da.runtime.jsonio import read_json_object as read_object

def _signature(case: Mapping[str, object], ignored: frozenset[str]) -> str:
    """Canonical serialization of case settings excluding specified factor keys."""
    return json.dumps(
        {key: value for key, value in case.items() if key not in ignored},
        sort_keys=True,
        ensure_ascii=False,
    )


def load_observations(input_directory: Path) -> tuple[JsonObject, tuple[TaskObservation, ...]]:
    """Load all manifest tasks and observed task results using manifest as fixed denominator."""
    manifest = read_object(input_directory / "manifest.json")
    observations: list[TaskObservation] = []
    seen_tasks: set[str] = set()
    for task in _objects(manifest.get("tasks"), "manifest.tasks"):
        task_id = _string(task.get("task_id"), "task_id")
        if task_id in seen_tasks:
            raise ValueError(f"Duplicate task_id in manifest: {task_id}")
        seen_tasks.add(task_id)
        primary = _object(task.get("case"), "task.case")
        aliases = _objects(task.get("case_aliases", []), "task.case_aliases")
        cases: list[JsonObject] = []
        seen_case_ids: set[str] = set()
        for case in (primary, *aliases):
            case_id = _string(case.get("case_id"), "case_id")
            if _signature(case, CASE_ID_KEYS) != _signature(primary, CASE_ID_KEYS):
                raise ValueError(f"Alias configuration mismatches primary case: {task_id}/{case_id}")
            if case_id not in seen_case_ids:
                cases.append(case)
                seen_case_ids.add(case_id)
        path = input_directory / "tasks" / f"{task_id}.json"
        record: JsonObject | None = read_object(path) if path.exists() else None
        status = (
            "missing"
            if record is None
            else _string(record.get("execution_status"), "execution_status")
        )
        if record is not None and record.get("task") != task:
            raise ValueError(f"Task record configuration mismatches manifest: {path.name}")
        result: JsonObject | None = None
        if status == "completed":
            if record is None or record.get("result") is None:
                status = "missing_result"
            else:
                raw_result = _object(record["result"], "result")
                # Retain source paths rather than duplicating heavy per-path arrays in summary memory.
                result = {
                    key: value
                    for key, value in raw_result.items()
                    if key not in {"path_evidence", "per_agent_risk_audits"}
                }
                record = {**record, "result": result}
                for endpoint in ENDPOINTS:
                    _boolean(result.get(endpoint), endpoint)
        observations.append(
            TaskObservation(
                task_id=task_id,
                scenario_index=_integer(task.get("scenario_index"), "scenario_index"),
                cases=tuple(cases),
                execution_status=status,
                result=result,
                record=record,
                result_path=path.resolve(),
            )
        )
    return manifest, tuple(observations)


def case_views(observations: Sequence[TaskObservation]) -> tuple[CaseView, ...]:
    """Group task observations by case_id while ensuring one observation per scenario index."""
    cases: dict[str, JsonObject] = {}
    members: dict[str, list[TaskObservation]] = {}
    for observation in observations:
        for case in observation.cases:
            case_id = _string(case["case_id"], "case_id")
            if case_id in cases and cases[case_id] != case:
                raise ValueError(f"Conflicting configurations for case_id: {case_id}")
            cases[case_id] = case
            members.setdefault(case_id, []).append(observation)
    views: list[CaseView] = []
    for case_id in sorted(cases):
        items = members[case_id]
        if len({item.scenario_index for item in items}) != len(items):
            raise ValueError(f"Duplicate scenario index within case_id: {case_id}")
        views.append(CaseView(cases[case_id], tuple(items)))
    return tuple(views)


def _metric(observation: TaskObservation, name: str) -> float | None:
    """Read a metric from the task result, or total_runtime_s from the top-level worker record."""
    source = observation.record if name == "total_runtime_s" else observation.result
    return None if source is None else _number(source.get(name), name)


def summarize_case(view: CaseView) -> JsonObject:
    """Summarize completion denominators, failure codes, and casewise metric distributions."""
    valid = [item for item in view.observations if item.result is not None]
    result: JsonObject = dict(view.case)
    result.update(
        {
            "planned_tasks": len(view.observations),
            "available_results": len(valid),
            "missing_results": len(view.observations) - len(valid),
            "execution_status_counts": dict(
                Counter(item.execution_status for item in view.observations)
            ),
            "missing_task_ids": [item.task_id for item in view.observations if item.result is None],
            "scene_complete_count": sum(
                _boolean(item.result["scene_complete"], "scene_complete")
                for item in valid
                if item.result is not None
            ),
            "risk_qualified_complete_count": sum(
                _boolean(item.result["risk_qualified_complete"], "risk_qualified_complete")
                for item in valid
                if item.result is not None
            ),
            "solver_timeout_count": sum(
                _boolean(item.result.get("timed_out"), "timed_out")
                for item in valid
                if item.result is not None
            ),
            "solver_status_counts": dict(
                Counter(
                    _string(item.result.get("status"), "status")
                    for item in valid
                    if item.result is not None
                )
            ),
        }
    )
    failure_by_task: JsonObject = {
        item.task_id: list(_strings(item.result.get("failure_codes", []), "failure_codes"))
        for item in valid
        if item.result is not None
    }
    failure_codes = Counter(
        code for values in failure_by_task.values() for code in _strings(values, "failure_codes")
    )
    result["failure_code_counts"] = dict(failure_codes)
    result["failure_codes_by_task"] = failure_by_task
    metrics: JsonObject = {}
    for name in METRICS:
        if name in COMPLETE_FLEET_METRICS:
            eligible = [
                item
                for item in valid
                if item.result is not None and _boolean(item.result["scene_complete"], "scene_complete")
            ]
            subset = "scene_complete_casewise"
        elif name == "total_runtime_s":
            eligible = [item for item in view.observations if item.record is not None]
            subset = "recorded_workers_including_execution_failures_casewise"
        else:
            eligible = valid
            subset = "available_terminated_results_casewise"
        measurements: list[JsonObject] = [
            {"task_id": item.task_id, "value": value}
            for item in eligible
            if (value := _metric(item, name)) is not None
        ]
        values: list[float] = [cast(float, item["value"]) for item in measurements]
        metrics[name] = {
            "subset": subset,
            "eligible_n": len(eligible),
            "n": len(values),
            "missing_within_subset_n": len(eligible) - len(values),
            "excluded_from_subset_n": len(view.observations) - len(eligible),
            "mean": mean(values) if values else None,
            "sample_sd": stdev(values) if len(values) > 1 else None,
            "measurements": measurements,
        }
    result["metrics"] = metrics
    result["completion_denominator"] = len(view.observations)
    result["available_result_denominator"] = len(valid)
    result["means_are_casewise_not_paired"] = True
    return result


def exact_mcnemar(left: Sequence[bool], right: Sequence[bool]) -> JsonObject:
    """Compute a two-sided exact McNemar binomial test on paired boolean outcomes."""
    if len(left) != len(right):
        raise ValueError("McNemar input sequences must have equal length")
    left_only = sum(a and not b for a, b in zip(left, right))
    right_only = sum(b and not a for a, b in zip(left, right))
    discordant = left_only + right_only
    p_value = (
        None
        if not left
        else (
            1.0
            if discordant == 0
            else float(binomtest(left_only, discordant, 0.5, alternative="two-sided").pvalue)
        )
    )
    return {
        "paired_n": len(left),
        "both_true": sum(a and b for a, b in zip(left, right)),
        "neither_true": sum(not a and not b for a, b in zip(left, right)),
        "left_only": left_only,
        "right_only": right_only,
        "discordant_n": discordant,
        "p_exact": p_value,
    }


from p3da.stats.paired_tests import exact_sign_test as exact_paired_sign

def holm_adjust(p_values: Sequence[float]) -> tuple[float, ...]:
    """Apply step-down Holm-Bonferroni correction preserving the original sequence order."""
    adjusted: list[float] = [1.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        running = max(running, (len(p_values) - rank) * p_values[index])
        adjusted[index] = min(1.0, running)
    return tuple(adjusted)


def _planned_comparisons(views: Sequence[CaseView]) -> list[tuple[CaseView, CaseView]]:
    """Enumerate planned method and allocation-mode comparison pairs within matching suites."""
    comparisons: list[tuple[CaseView, CaseView]] = []
    ignored = CASE_ID_KEYS | {"method", "buffer_m"}
    for left in views:
        for right in views:
            if left.case.get("suite") != right.case.get("suite"):
                continue
            method_pair = (
                left.case.get("method") == "full_p3da"
                and right.case.get("method")
                in ("risk_off_p3da", "fixed_buffer_p3da", "risk_aware_pbs")
                and _signature(left.case, ignored) == _signature(right.case, ignored)
            )
            allocation_pair = (
                left.case.get("suite") == "allocation"
                and left.case.get("allocation_mode") == "uniform"
                and right.case.get("allocation_mode") == "adaptive"
                and _signature(left.case, CASE_ID_KEYS | {"allocation_mode"})
                == _signature(right.case, CASE_ID_KEYS | {"allocation_mode"})
            )
            if method_pair or allocation_pair:
                comparisons.append((left, right))
    return comparisons


def _comparison_members(left: CaseView, right: CaseView) -> ComparisonMembers:
    """Match observations by scenario_index and validate scenario_id and RNG seed parity."""
    left_by_scene = {item.scenario_index: item for item in left.observations}
    right_by_scene = {item.scenario_index: item for item in right.observations}
    declared = tuple(sorted(set(left_by_scene) & set(right_by_scene)))
    paired = tuple(
        index
        for index in declared
        if left_by_scene[index].result is not None and right_by_scene[index].result is not None
    )
    for index in paired:
        a, b = left_by_scene[index].result, right_by_scene[index].result
        if a is not None and b is not None and (
            a.get("scenario_id"),
            a.get("seed"),
        ) != (b.get("scenario_id"), b.get("seed")):
            raise ValueError("Paired results at the same scenario_index differ in scenario_id or seed")
    return ComparisonMembers(
        left=left_by_scene,
        right=right_by_scene,
        declared=declared,
        paired=paired,
        canonical_pairs=tuple(
            (left_by_scene[index].task_id, right_by_scene[index].task_id) for index in declared
        ),
        only_left=tuple(sorted(set(left_by_scene) - set(right_by_scene))),
        only_right=tuple(sorted(set(right_by_scene) - set(left_by_scene))),
    )


def _comparison_metadata(left: CaseView, right: CaseView) -> JsonObject:
    return {
        "suite": left.case["suite"],
        "left_case_id": left.case["case_id"],
        "right_case_id": right.case["case_id"],
        "left_method": left.case["method"],
        "right_method": right.case["method"],
        "agent_count": left.case["agent_count"],
        "horizon_step": left.case["horizon_step"],
        "stddevs_m": left.case["stddevs_m"],
        "map_path": left.case["map_path"],
        "scenario_path": left.case["scenario_path"],
        "timeout_s": left.case["timeout_s"],
        "repair_attempts": left.case["repair_attempts"],
        "left_buffer_m": left.case.get("buffer_m"),
        "right_buffer_m": right.case.get("buffer_m"),
        "left_allocation_mode": left.case.get("allocation_mode"),
        "right_allocation_mode": right.case.get("allocation_mode"),
    }


def paired_tests(views: Sequence[CaseView]) -> list[JsonObject]:
    """Run exact McNemar tests and compute Holm-adjusted p-values across unique task-pair keys.

    The Holm family size `holm_family_size` counts distinct `(endpoint, canonical_pairs)` keys across
    all planned comparisons in the input manifest so alias views share one test in the family.
    """
    rows: list[JsonObject] = []
    unique_keys: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    unique_p: list[float | None] = []
    for left, right in _planned_comparisons(views):
        members = _comparison_members(left, right)
        for endpoint in ENDPOINTS:
            result = exact_mcnemar(
                [
                    _boolean(cast(JsonObject, members.left[index].result)[endpoint], endpoint)
                    for index in members.paired
                ],
                [
                    _boolean(cast(JsonObject, members.right[index].result)[endpoint], endpoint)
                    for index in members.paired
                ],
            )
            key = (endpoint, members.canonical_pairs)
            if key not in unique_keys:
                unique_keys[key] = len(unique_p)
                unique_p.append(cast(float | None, result["p_exact"]))
            rows.append(
                {
                    **_comparison_metadata(left, right),
                    "endpoint": endpoint,
                    "declared_paired_n": len(members.declared),
                    "missing_pair_n": len(members.declared) - len(members.paired),
                    "missing_scenario_indices": [
                        index for index in members.declared if index not in members.paired
                    ],
                    "only_left_planned_indices": list(members.only_left),
                    "only_right_planned_indices": list(members.only_right),
                    "paired_scenario_indices": list(members.paired),
                    "canonical_task_pairs": [list(pair) for pair in members.canonical_pairs],
                    "independent_test_index": unique_keys[key],
                    **result,
                }
            )
    adjusted = holm_adjust([1.0 if value is None else value for value in unique_p])
    for row in rows:
        index = cast(int, row["independent_test_index"])
        row["p_holm"] = None if unique_p[index] is None else adjusted[index]
        row["holm_family_size"] = len(unique_p)
        row["inference_status"] = (
            "partial"
            if (
                row["missing_pair_n"]
                or row["only_left_planned_indices"]
                or row["only_right_planned_indices"]
            )
            else "complete"
        )
    return rows


def paired_continuous_tests(views: Sequence[CaseView]) -> list[JsonObject]:
    """Run paired exact sign tests on common-complete route costs and runtime across unique keys."""
    rows: list[JsonObject] = []
    unique_keys: dict[tuple[str, tuple[tuple[str, str], ...]], int] = {}
    unique_p: list[float | None] = []
    for left, right in _planned_comparisons(views):
        members = _comparison_members(left, right)
        common_complete = tuple(
            index
            for index in members.paired
            if _boolean(cast(JsonObject, members.left[index].result)["scene_complete"], "scene_complete")
            and _boolean(
                cast(JsonObject, members.right[index].result)["scene_complete"],
                "scene_complete",
            )
        )
        for metric in CONTINUOUS_METRICS:
            quality_metric = metric in COMPLETE_FLEET_METRICS
            eligible = common_complete if quality_metric else members.paired
            measurements: list[JsonObject] = []
            for index in eligible:
                a, b = members.left[index], members.right[index]
                left_value, right_value = _metric(a, metric), _metric(b, metric)
                if left_value is not None and right_value is not None:
                    measurements.append(
                        {
                            "scenario_index": index,
                            "left_task_id": a.task_id,
                            "right_task_id": b.task_id,
                            "left_value": left_value,
                            "right_value": right_value,
                            "left_minus_right": left_value - right_value,
                        }
                    )
            statistics = exact_paired_sign(
                [cast(float, item["left_value"]) for item in measurements],
                [cast(float, item["right_value"]) for item in measurements],
            )
            key = (metric, members.canonical_pairs)
            if key not in unique_keys:
                unique_keys[key] = len(unique_p)
                unique_p.append(cast(float | None, statistics["p_exact"]))
            unit = "step" if metric.endswith("steps") else ("s" if metric.endswith("_s") else "m")
            rows.append(
                {
                    **_comparison_metadata(left, right),
                    "metric": metric,
                    "unit": unit,
                    "step_duration_s": 2.0 if unit == "step" else None,
                    "improvement_direction": (
                        "higher" if metric == "minimum_nominal_separation_m" else "lower"
                    ),
                    "subset": "both_scene_complete" if quality_metric else "both_terminated_results",
                    "declared_paired_n": len(members.declared),
                    "result_paired_n": len(members.paired),
                    "common_complete_n": len(common_complete),
                    "subset_eligible_n": len(eligible),
                    "missing_pair_n": len(members.declared) - len(members.paired),
                    "missing_scenario_indices": [
                        index for index in members.declared if index not in members.paired
                    ],
                    "excluded_incomplete_scenario_indices": [
                        index for index in members.paired if quality_metric and index not in eligible
                    ],
                    "missing_metric_scenario_indices": [
                        index
                        for index in eligible
                        if index not in {item["scenario_index"] for item in measurements}
                    ],
                    "only_left_planned_indices": list(members.only_left),
                    "only_right_planned_indices": list(members.only_right),
                    "measurements": measurements,
                    "canonical_task_pairs": [list(pair) for pair in members.canonical_pairs],
                    "independent_test_index": unique_keys[key],
                    **statistics,
                }
            )
    adjusted = holm_adjust([1.0 if value is None else value for value in unique_p])
    for row in rows:
        index = cast(int, row["independent_test_index"])
        row["p_holm"] = None if unique_p[index] is None else adjusted[index]
        row["holm_family_size"] = len(unique_p)
        row["inference_status"] = (
            "partial"
            if (
                row["missing_pair_n"]
                or row["only_left_planned_indices"]
                or row["only_right_planned_indices"]
                or row["missing_metric_scenario_indices"]
            )
            else "complete"
        )
        row["test_estimable"] = row["paired_n"] != 0
    return rows


def restore_policy_outcome(value: JsonObject) -> PolicyRequestOutcome:
    """Reconstruct a PolicyRequestOutcome dataclass from serialized JSON."""
    physical = _object(value.get("physical_request"), "physical_request")
    start = cast(
        VoxelIndex,
        tuple(_integer(item, "start") for item in _components(physical.get("start"), "start")),
    )
    goal = cast(
        VoxelIndex,
        tuple(_integer(item, "goal") for item in _components(physical.get("goal"), "goal")),
    )
    velocity = cast(
        Vector3,
        tuple(
            _required_number(item, "initial_velocity_mps")
            for item in _components(physical.get("initial_velocity_mps"), "initial_velocity_mps")
        ),
    )
    policy = _string(value.get("policy"), "policy")
    group = _string(value.get("group"), "group")
    if policy not in POLICY_ORDER or group not in GROUP_ORDER:
        raise ValueError(f"Unknown policy or group in saved outcome: {policy}/{group}")
    accepted_raw = value.get("accepted_path")
    return PolicyRequestOutcome(
        scenario_id=_string(value.get("scenario_id"), "scenario_id"),
        policy=cast(PolicyName, policy),
        agent_id=_string(value.get("agent_id"), "agent_id"),
        physical_request=MAPFRequest(_string(physical.get("agent_id"), "agent_id"), start, goal, velocity),
        submission_time_s=_required_number(value.get("submission_time_s"), "submission_time_s"),
        planning_position=_integer(value.get("planning_position"), "planning_position"),
        group=cast(PolicyGroup, group),
        genuine_special=_boolean(value.get("genuine_special"), "genuine_special"),
        false_claimant=_boolean(value.get("false_claimant"), "false_claimant"),
        path_returned=_boolean(value.get("path_returned"), "path_returned"),
        algorithm_not_returned=_boolean(
            value.get("algorithm_not_returned"), "algorithm_not_returned"
        ),
        accepted_path=None if accepted_raw is None else _boolean(accepted_raw, "accepted_path"),
        arrival_time_s=_number(value.get("arrival_time_s"), "arrival_time_s"),
        waiting_time_s=_number(value.get("waiting_time_s"), "waiting_time_s"),
        distance_m=_number(value.get("distance_m"), "distance_m"),
        detour_over_static_shortest_m=_number(
            value.get("detour_over_static_shortest_m"), "detour_m"
        ),
        conservative_budget_utilization=_number(
            value.get("conservative_budget_utilization"), "budget_use"
        ),
        solver_status=_string(value.get("solver_status"), "solver_status"),
        solver_timed_out=_boolean(value.get("solver_timed_out"), "solver_timed_out"),
        fleet_complete=_boolean(value.get("fleet_complete"), "fleet_complete"),
        fleet_risk_qualified=_boolean(value.get("fleet_risk_qualified"), "fleet_risk_qualified"),
        failure_codes=_strings(value.get("failure_codes"), "failure_codes"),
    )


def analyze_policy(views: Sequence[CaseView]) -> JsonObject:
    """Aggregate per-request and scenario-paired policy outcomes across queue disciplines."""
    groups: dict[str, dict[str, CaseView]] = {}
    for view in views:
        if view.case.get("suite") == "policy":
            key = _signature(view.case, CASE_ID_KEYS | {"policy"})
            policy = _string(view.case.get("policy"), "case.policy")
            if policy in groups.setdefault(key, {}):
                previous = groups[key][policy]
                if {item.task_id for item in previous.observations} != {
                    item.task_id for item in view.observations
                }:
                    raise ValueError("Duplicate physical policy configuration with distinct task IDs")
                continue
            groups[key][policy] = view
    raw_rows: list[JsonObject] = []
    pair_rows: list[JsonObject] = []
    group_rows: list[JsonObject] = []
    pair_group_rows: list[JsonObject] = []
    coverage: list[JsonObject] = []
    for policy_views in groups.values():
        representative = next(iter(policy_views.values()))
        metadata: JsonObject = {
            "agent_count": representative.case["agent_count"],
            "horizon_step": representative.case["horizon_step"],
            "map_path": representative.case["map_path"],
            "timeout_s": representative.case["timeout_s"],
        }
        by_policy: dict[str, dict[int, tuple[PolicyRequestOutcome, ...]]] = {}
        all_outcomes: list[PolicyRequestOutcome] = []
        for policy, view in policy_views.items():
            by_scene: dict[int, tuple[PolicyRequestOutcome, ...]] = {}
            for observation in view.observations:
                if observation.result is None or observation.record is None:
                    continue
                if observation.record.get("policy_outcomes") is None:
                    continue
                outcomes = tuple(
                    restore_policy_outcome(item)
                    for item in _objects(observation.record["policy_outcomes"], "policy_outcomes")
                )
                if len(outcomes) != _integer(view.case["agent_count"], "agent_count"):
                    raise ValueError("Policy task record must record all agents in the fleet")
                if any(item.policy != policy for item in outcomes):
                    raise ValueError("Policy outcome label mismatches task configuration")
                by_scene[observation.scenario_index] = outcomes
                all_outcomes.extend(outcomes)
                raw_rows.extend(
                    {
                        **metadata,
                        "case_id": view.case["case_id"],
                        "task_id": observation.task_id,
                        "scenario_index": observation.scenario_index,
                        **asdict(item),
                    }
                    for item in outcomes
                )
            by_policy[policy] = by_scene
            coverage.append(
                {
                    **metadata,
                    "policy": policy,
                    "planned_scenarios": len(view.observations),
                    "available_outcome_scenarios": len(by_scene),
                    "missing_scenario_indices": [
                        item.scenario_index
                        for item in view.observations
                        if item.scenario_index not in by_scene
                    ],
                }
            )
        group_rows.extend(
            {**metadata, **asdict(item)} for item in summarize_policy_outcomes(all_outcomes)
        )
        all_pairs: list[PairedPolicyOutcome] = []
        for policy, condition_view in policy_views.items():
            if policy == "fcfs":
                continue
            references = ("fcfs",) if policy == "verified_special_first" else (
                "fcfs",
                "verified_special_first",
            )
            for reference in references:
                if reference not in policy_views:
                    coverage.append(
                        {
                            **metadata,
                            "policy": policy,
                            "reference_policy": reference,
                            "reference_case_missing": True,
                        }
                    )
                    continue
                condition_indices = {item.scenario_index for item in condition_view.observations}
                reference_indices = {
                    item.scenario_index for item in policy_views[reference].observations
                }
                declared = sorted(condition_indices & reference_indices)
                paired = sorted(set(by_policy[policy]) & set(by_policy[reference]))
                coverage.append(
                    {
                        **metadata,
                        "policy": policy,
                        "reference_policy": reference,
                        "declared_paired_scenarios": len(declared),
                        "available_paired_scenarios": len(paired),
                        "missing_scenario_indices": [
                            index for index in declared if index not in paired
                        ],
                    }
                )
                for index in paired:
                    pairs = pair_policy_outcomes(
                        by_policy[policy][index],
                        by_policy[reference][index],
                    )
                    all_pairs.extend(pairs)
                    pair_rows.extend(
                        {**metadata, "scenario_index": index, **asdict(item)} for item in pairs
                    )
        pair_group_rows.extend(
            {**metadata, **asdict(item)} for item in summarize_policy_pairs(all_pairs)
        )
    return {
        "request_outcomes": raw_rows,
        "paired_outcomes": pair_rows,
        "group_summaries": group_rows,
        "paired_group_summaries": pair_group_rows,
        "coverage": coverage,
    }


def analyze_run(input_directory: Path) -> JsonObject:
    """Compute case summaries, paired inference tables, and policy metrics from a batch directory."""
    resolved_input = input_directory.resolve()
    manifest, observations = load_observations(resolved_input)
    views = case_views(observations)
    policy = analyze_policy(views)
    missing = [item.task_id for item in observations if item.result is None]
    missing_policy = any(
        row.get("missing_scenario_indices") or row.get("reference_case_missing")
        for row in cast(list[JsonObject], policy["coverage"])
    )
    rows: list[JsonObject] = []
    for item in observations:
        result = item.result
        rows.append(
            {
                "task_id": item.task_id,
                "scenario_index": item.scenario_index,
                "execution_status": item.execution_status,
                "case_ids": [case["case_id"] for case in item.cases],
                "suites": [case["suite"] for case in item.cases],
                "stddevs_m": item.cases[0].get("stddevs_m"),
                "stddevs_by_agent_m": (
                    None if item.record is None else item.record.get("stddevs_by_agent_m")
                ),
                "source_result_path": _portable_path(item.result_path, resolved_input),
                "scene_complete": None if result is None else result["scene_complete"],
                "risk_qualified_complete": (
                    None if result is None else result["risk_qualified_complete"]
                ),
                "solver_status": None if result is None else result.get("status"),
                "failure_codes": None if result is None else result.get("failure_codes"),
                **{name: _metric(item, name) for name in METRICS},
            }
        )
    return {
        "analysis_status": "partial" if not observations or missing or missing_policy else "complete",
        "input_directory": resolved_input.name,
        "hardware": manifest.get("hardware"),
        "planned_unique_tasks": len(observations),
        "logical_case_task_count": sum(len(item.cases) for item in observations),
        "available_unique_results": len(observations) - len(missing),
        "missing_task_ids": missing,
        "execution_status_counts": dict(Counter(item.execution_status for item in observations)),
        "case_summaries": [summarize_case(view) for view in views],
        "paired_tests": paired_tests(views),
        "paired_continuous_tests": paired_continuous_tests(views),
        "unique_task_metrics": rows,
        "policy": policy,
    }


def _write_csv(path: Path, rows: Sequence[JsonObject]) -> None:
    fields = tuple(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )


def write_analysis(output_directory: Path, analysis: JsonObject) -> None:
    """Write summary.json, companion CSV tables, and a concise markdown summary."""
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "summary.json").write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    case_rows: list[JsonObject] = []
    for case in cast(list[JsonObject], analysis["case_summaries"]):
        row = {key: value for key, value in case.items() if key != "metrics"}
        for name, raw_metric in _object(case["metrics"], "metrics").items():
            metric = _object(raw_metric, "metric")
            row.update(
                {
                    f"mean_{name}": metric["mean"],
                    f"sd_{name}": metric["sample_sd"],
                    f"n_{name}": metric["n"],
                    f"subset_{name}": metric["subset"],
                    f"eligible_n_{name}": metric["eligible_n"],
                }
            )
        case_rows.append(row)
    _write_csv(output_directory / "case_summary.csv", case_rows)
    _write_csv(
        output_directory / "exploratory_endpoint_tests.csv",
        [dict(row,holm_scope="batch_exploratory") for row in cast(list[JsonObject], analysis["paired_tests"])],
    )
    _write_csv(
        output_directory / "paired_continuous_tests.csv",
        cast(list[JsonObject], analysis["paired_continuous_tests"]),
    )
    _write_csv(
        output_directory / "task_metrics.csv",
        cast(list[JsonObject], analysis["unique_task_metrics"]),
    )
    policy = _object(analysis["policy"], "policy")
    for key, filename in (
        ("request_outcomes", "policy_request_outcomes.csv"),
        ("paired_outcomes", "policy_pairs.csv"),
        ("group_summaries", "policy_group_summary.csv"),
        ("paired_group_summaries", "policy_pair_summary.csv"),
        ("coverage", "policy_coverage.csv"),
    ):
        _write_csv(output_directory / filename, cast(list[JsonObject], policy[key]))
    endpoint_tests = cast(list[JsonObject], analysis["paired_tests"])
    continuous_tests = cast(list[JsonObject], analysis["paired_continuous_tests"])
    endpoint_family_size = (
        endpoint_tests[0]["holm_family_size"] if endpoint_tests else 0
    )
    continuous_family_size = (
        continuous_tests[0]["holm_family_size"] if continuous_tests else 0
    )
    report = (
        "# Benchmark Analysis Summary\n\n"
        f"- Analysis status: {analysis['analysis_status']}\n"
        f"- Planned unique tasks: {analysis['planned_unique_tasks']}\n"
        f"- Available unique results: {analysis['available_unique_results']}\n"
        f"- Logical case views (including aliases): {analysis['logical_case_task_count']}\n"
        f"- Endpoint Holm family size (unique comparisons): {endpoint_family_size}\n"
        f"- Continuous-metric Holm family size (unique comparisons): {continuous_family_size}\n\n"
        "Detailed summary metrics and test statistics are saved in summary.json and companion CSV files.\n"
    )
    (output_directory / "report.md").write_text(report, encoding="utf-8")
