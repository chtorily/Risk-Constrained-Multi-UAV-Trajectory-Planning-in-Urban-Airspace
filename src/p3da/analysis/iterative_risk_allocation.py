"""Analyze IRA budget allocation results paired against uniform and adaptive baselines."""

from __future__ import annotations
from collections import Counter
import csv
import json
from pathlib import Path
from typing import cast
from p3da.benchmarks.references import allocation_references
from p3da.runtime.jsonio import read_object
from p3da.runtime.jsonio import write_object




SETTINGS = tuple((count, sigma) for count in (20, 50) for sigma in (3.0, 5.0))


MODES = ("uniform", "adaptive")


IRA_STOP_REASONS = frozenset({
    "initialization_incomplete",
    "no_active_constraints",
    "all_constraints_active",
    "optimization_deadline",
    "replan_incomplete",
    "cost_not_improved",
})


TRACE_FIELDS = (
    "algorithm",
    "active_constraints",
    "inactive_constraints",
    "alpha",
    "stop_reason",
    "initialization_feasible",
    "budget_updates",
    "stage",
    "risk_qualified_complete",
    "selected",
    "elapsed_total_s",
)


def _resolve_reference(input_directory: Path, raw_reference: str) -> Path:
    candidate = Path(raw_reference)
    return candidate.resolve() if candidate.is_absolute() else (input_directory / candidate).resolve()


from p3da.analysis._json_guards import require_object as _object,require_finite,require_int

def _list(value: object, label: str) -> list[object]:
    """Validate that an external JSON value is a list."""
    if not isinstance(value, list):
        raise ValueError(f"{label} must be a JSON array")
    return cast(list[object], value)


def _int(value: object, label: str, *, nullable: bool = False) -> int | None:
    """Read an integer value excluding booleans."""
    if nullable and value is None:
        return None
    return require_int(value,label)


def _number(value: object, label: str, *, nullable: bool = False) -> float | None:
    """Read a numeric value excluding booleans."""
    if nullable and value is None:
        return None
    return require_finite(value,label)


def _failure_codes(result: dict[str, object] | None, label: str) -> tuple[str, ...]:
    """Extract explicit failure_codes strings from a task result object."""
    if result is None:
        return ()
    value = result.get("failure_codes", [])
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"{label}.failure_codes must be an array of strings")
    return tuple(cast(list[str], value))


def _endpoint(result: dict[str, object] | None, name: str) -> bool | None:
    """Read an explicit boolean endpoint flag from a task result object."""
    if result is None:
        return None
    value = result.get(name)
    if not isinstance(value, bool):
        raise ValueError(f"result.{name} must be a boolean")
    return value


def _csv(path: Path, rows: list[dict[str, object]], fields: tuple[str, ...]) -> None:
    """Write rows to CSV using a fixed column order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _scenario_identity(directory: Path, case: dict[str, object], scene: int) -> tuple[object, object]:
    """Read frozen scenario_id and RNG seed directly from source_snapshot."""
    relative = case.get("scenario_path")
    if not isinstance(relative, str):
        raise ValueError("case.scenario_path must be a string")
    payload = read_object(directory / "source_snapshot" / relative)
    scenarios = _list(payload.get("scenarios"), "scenarios")
    if scene < 0 or scene >= len(scenarios):
        raise ValueError(f"Scenario index out of bounds: {relative}/{scene}")
    value = _object(scenarios[scene], "scenario")
    return value.get("scenario_id"), value.get("seed")


def _case_key(case: dict[str, object]) -> tuple[int, float, str]:
    """Extract and validate the (agent_count, sigma, allocation_mode) setting key."""
    count = _int(case.get("agent_count"), "agent_count")
    sigma_value = case.get("stddevs_m")
    if not isinstance(sigma_value, list) or len(sigma_value) != 1:
        raise ValueError("stddevs_m must be a single-element list")
    sigma = _number(sigma_value[0], "stddevs_m[0]")
    mode = case.get("allocation_mode")
    if count not in (20, 50) or sigma not in (3.0, 5.0) or not isinstance(mode, str):
        raise ValueError("Task case falls outside the declared IRA matrix")
    return cast(int, count), cast(float, sigma), mode


def _load_tasks(
    directory: Path,
    *,
    expected_suite: str,
) -> dict[tuple[int, float, int], dict[str, object]]:
    """Load scheduled IRA task records keyed by (agent_count, sigma, scenario_index)."""
    manifest = read_object(directory / "manifest.json")
    tasks = _list(manifest.get("tasks"), "manifest.tasks")
    found: dict[tuple[int, float, int], dict[str, object]] = {}
    seen_ids: set[str] = set()
    for raw in tasks:
        task = _object(raw, "manifest task")
        task_id, scene = task.get("task_id"), _int(task.get("scenario_index"), "scenario_index")
        if not isinstance(task_id, str) or task_id in seen_ids:
            raise ValueError("Missing or duplicate task_id in manifest")
        seen_ids.add(task_id)
        case = _object(task.get("case"), "task.case")
        count, sigma, mode = _case_key(case)
        if (
            case.get("suite") != expected_suite
            or case.get("method") != "full_p3da"
            or mode != "ira"
            or case.get("case_id") != f"allocation_ira_n{count:03d}_sigma{sigma:g}"
        ):
            raise ValueError(f"Unexpected task configuration or suite for {task_id}")
        if (
            case.get("timeout_s") != 900.0
            or case.get("horizon_step") != 120
            or case.get("repair_attempts") != 0
        ):
            raise ValueError(f"Budget or timeout parameter drift for {task_id}")
        key = count, sigma, cast(int, scene)
        if key in found:
            raise ValueError(f"Duplicate scenario entry in IRA matrix: {key}")
        record_path = directory / "tasks" / f"{task_id}.json"
        record = read_object(record_path) if record_path.exists() else None
        if record is not None and record.get("task") != task:
            raise ValueError(f"Task record mismatches manifest: {record_path.name}")
        status = "missing" if record is None else record.get("execution_status")
        result = None if record is None else record.get("result")
        if status == "completed" and not isinstance(result, dict):
            status = "missing_result"
        if status != "completed":
            result = None
        found[key] = {
            "task_id": task_id,
            "scene": scene,
            "case": case,
            "record": record,
            "status": status,
            "result": result if isinstance(result, dict) else None,
        }
    expected = {(count, sigma, scene) for count, sigma in SETTINGS for scene in range(30)}
    if found.keys() != expected:
        raise ValueError(f"{expected_suite} schedule must cover all 30 scenarios per setting")
    return found


def _source_records(
    reference: Path,
    protocol: dict[str, object],
) -> dict[tuple[int, float, str, int], dict[str, object]]:
    """Verify and load the 240 baseline uniform and adaptive allocation reference records."""
    if (
        read_object(reference / "pipeline_status.json").get("state") != "complete"
        or read_object(reference / "progress.json").get("execution_status_counts")
        != {"completed": 8880}
    ):
        raise ValueError("Reference allocation batch must be a completed 8880-task archive")
    reference_manifest = read_object(reference / "manifest.json")
    declared = _list(protocol.get("references"), "protocol.references")
    expected_items = allocation_references(reference_manifest)
    if len(declared) != 240 or len(expected_items) != 240:
        raise ValueError("Reference declaration must contain all 240 paired records")
    manifest_task_list = [
        _object(item, "manifest task")
        for item in _list(reference_manifest.get("tasks"), "manifest.tasks")
    ]
    manifest_tasks = {item.get("task_id"): item for item in manifest_task_list}
    if len(manifest_tasks) != len(manifest_task_list):
        raise ValueError("Duplicate task_id entries in reference manifest")
    selected: dict[tuple[int, float, str, int], dict[str, object]] = {}
    for raw in declared:
        entry = _object(raw, "reference declaration")
        task_id, scene = entry.get("task_id"), _int(entry.get("scenario_index"), "scenario_index")
        case = _object(entry.get("case"), "reference case")
        key_count, key_sigma, mode = _case_key(case)
        if mode not in MODES or case.get("suite") != "allocation":
            raise ValueError("Reference entry must belong to uniform/adaptive allocation suite")
        task = manifest_tasks.get(task_id)
        if task is None or task.get("scenario_index") != scene:
            raise ValueError("Reference task_id or scenario_index disagrees with manifest")
        aliases = [
            _object(task.get("case"), "source task.case"),
            *[_object(item, "source alias") for item in _list(task.get("case_aliases", []), "aliases")],
        ]
        if case not in aliases:
            raise ValueError("Declared reference case missing from source manifest cases/aliases")
        key = key_count, key_sigma, mode, cast(int, scene)
        if key in selected:
            raise ValueError(f"Duplicate reference pairing entry: {key}")
        path = reference / "tasks" / f"{task_id}.json"
        record = read_object(path)
        if (
            record.get("task") != task
            or record.get("execution_status") != "completed"
            or not isinstance(record.get("result"), dict)
        ):
            raise ValueError(f"Reference result missing or incomplete: {path.name}")
        selected[key] = {
            "task_id": task_id,
            "scene": scene,
            "case": case,
            "record": record,
            "status": record["execution_status"],
            "result": cast(dict[str, object], record["result"]),
        }
    expected_keys = {
        (count, sigma, mode, scene)
        for count, sigma in SETTINGS
        for mode in MODES
        for scene in range(30)
    }
    if selected.keys() != expected_keys:
        raise ValueError("Reference pairing coverage is incomplete")
    return selected


def _trace(task_id: str, result: dict[str, object] | None) -> tuple[dict[str, object], str | None]:
    """Summarize the first and final IRA iteration records without altering raw traces."""
    row: dict[str, object] = {
        "task_id": task_id,
        "trace_status": "missing",
        "iteration_count": None,
        "initial_stage": None,
        "initialization_feasible": None,
        "initial_risk_qualified_complete": None,
        "final_stage": None,
        "final_risk_qualified_complete": None,
        "final_stop_reason": None,
        "final_budget_updates": None,
        "final_active_constraints": None,
        "final_inactive_constraints": None,
        "final_alpha": None,
    }
    if result is None:
        return row, "Missing completed task result for IRA trace extraction"
    raw_trace = result.get("risk_allocation_iterations")
    if not isinstance(raw_trace, list) or not raw_trace:
        row["trace_status"] = "invalid_or_missing"
        return row, f"{task_id}: risk_allocation_iterations is missing or empty"
    trace = [_object(item, "risk_allocation_iterations item") for item in raw_trace]
    first, last = trace[0], trace[-1]
    try:
        for index, item in enumerate(trace):
            if item.get("algorithm") != "ono_williams_2008_ira_discrete_adapter":
                raise ValueError(f"iteration {index} algorithm field mismatch")
            _int(item.get("budget_updates"), "budget_updates")
            _int(item.get("active_constraints"), "active_constraints", nullable=True)
            _int(item.get("inactive_constraints"), "inactive_constraints", nullable=True)
            _number(item.get("alpha"), "alpha", nullable=True)
            if not isinstance(item.get("initialization_feasible"), bool):
                raise ValueError("initialization_feasible must be a boolean")
            if not isinstance(item.get("risk_qualified_complete"), bool):
                raise ValueError("risk_qualified_complete must be a boolean")
            if not isinstance(item.get("stage"), str):
                raise ValueError("stage must be a string")
        if first.get("stage") != "ira_uniform_initialization":
            raise ValueError("First iteration stage must be ira_uniform_initialization")
        if last.get("stage") != "ira_reallocation_replan" and len(trace) > 1:
            raise ValueError("Final iteration stage must be ira_reallocation_replan")
        if last.get("stop_reason") not in IRA_STOP_REASONS:
            raise ValueError("Final iteration stop_reason falls outside IRA enum")
        row.update(
            {
                "trace_status": "valid",
                "iteration_count": len(trace),
                "initial_stage": first["stage"],
                "initialization_feasible": first["initialization_feasible"],
                "initial_risk_qualified_complete": first["risk_qualified_complete"],
                "final_stage": last["stage"],
                "final_risk_qualified_complete": last["risk_qualified_complete"],
                "final_stop_reason": last["stop_reason"],
                "final_budget_updates": last["budget_updates"],
                "final_active_constraints": last["active_constraints"],
                "final_inactive_constraints": last["inactive_constraints"],
                "final_alpha": last["alpha"],
            }
        )
    except ValueError as error:
        row["trace_status"] = "invalid"
        return row, f"{task_id}: invalid IRA trace payload: {error}"
    return row, None


def analyze(input_directory: Path, output_directory: Path) -> dict[str, object]:
    """Generate fixed-denominator summaries, scenario-paired outcomes, and IRA trace tables."""
    input_directory = input_directory.resolve()
    protocol = read_object(input_directory / "study_protocol.json")
    reference = _resolve_reference(input_directory, cast(str, protocol.get("reference")))
    source = _source_records(reference, protocol)
    ira = _load_tasks(input_directory, expected_suite="allocation_ira")
    errors: list[str] = []
    paired_rows: list[dict[str, object]] = []
    trace_rows: list[dict[str, object]] = []
    case_rows: list[dict[str, object]] = []
    complete_count = 0
    valid_trace_count = 0
    expected_ira_keys = {(count, sigma, scene) for count, sigma in SETTINGS for scene in range(30)}
    if ira.keys() != expected_ira_keys:
        raise ValueError("IRA schedule does not match expected 4 x 30 settings")

    for count, sigma in SETTINGS:
        for scene in range(30):
            new = ira[count, sigma, scene]
            case = cast(dict[str, object], new["case"])
            for mode in MODES:
                old = source[count, sigma, mode, scene]
                old_case = cast(dict[str, object], old["case"])
                for key in (
                    "agent_count",
                    "method",
                    "map_path",
                    "scenario_path",
                    "timeout_s",
                    "horizon_step",
                    "stddevs_m",
                    "repair_attempts",
                    "buffer_m",
                    "policy",
                ):
                    if case.get(key) != old_case.get(key):
                        raise ValueError(
                            f"IRA vs {mode} scientific setting mismatch: {count}/{sigma}/{scene}/{key}"
                        )
                if _scenario_identity(input_directory, case, scene) != _scenario_identity(
                    reference, old_case, scene
                ):
                    raise ValueError(f"IRA vs {mode} scenario identity mismatch: {count}/{sigma}/{scene}")
            new_record = cast(dict[str, object] | None, new["record"])
            result = cast(dict[str, object] | None, new["result"])
            if new["status"] == "completed" and result is not None:
                complete_count += 1
            trace_row, trace_error = _trace(cast(str, new["task_id"]), result)
            trace_row.update({"agent_count": count, "stddev_m": sigma, "scenario_index": scene})
            trace_rows.append(trace_row)
            if trace_error is not None:
                errors.append(trace_error)
            else:
                valid_trace_count += 1
            row: dict[str, object] = {
                "agent_count": count,
                "stddev_m": sigma,
                "scenario_index": scene,
                "ira_task_id": new["task_id"],
                "ira_execution_status": new["status"],
                "ira_solver_status": None if result is None else result.get("status"),
                "ira_requested_agents": count,
                "ira_returned_agents": None if result is None else result.get("planned_agents"),
                "ira_path_return_rate": None if result is None else result.get("path_return_rate"),
                "ira_scene_complete": _endpoint(result, "scene_complete"),
                "ira_failure_codes": json.dumps(_failure_codes(result, "IRA"), ensure_ascii=False),
                "ira_fleet_union_bound": None if result is None else result.get("fleet_union_bound"),
                "ira_fleet_budget_utilization": (
                    None if result is None else result.get("fleet_budget_utilization")
                ),
                "ira_total_distance_m": None if result is None else result.get("total_distance_m"),
                "ira_sum_of_arrival_steps": (
                    None if result is None else result.get("sum_of_arrival_steps")
                ),
                "ira_makespan_steps": None if result is None else result.get("makespan_steps"),
                "ira_total_wait_steps": None if result is None else result.get("total_wait_steps"),
                "ira_solver_runtime_s": None if result is None else result.get("solver_runtime_s"),
                "ira_risk_qualified_complete": (
                    None if result is None else result.get("risk_qualified_complete")
                ),
                "ira_total_runtime_s": None if new_record is None else new_record.get("total_runtime_s"),
                "ira_trace_status": trace_row["trace_status"],
            }
            for mode in MODES:
                old = source[count, sigma, mode, scene]
                old_result = cast(dict[str, object], old["result"])
                prefix = mode
                row.update(
                    {
                        f"{prefix}_task_id": old["task_id"],
                        f"{prefix}_solver_status": old_result.get("status"),
                        f"{prefix}_requested_agents": count,
                        f"{prefix}_returned_agents": old_result.get("planned_agents"),
                        f"{prefix}_path_return_rate": old_result.get("path_return_rate"),
                        f"{prefix}_scene_complete": _endpoint(old_result, "scene_complete"),
                        f"{prefix}_failure_codes": json.dumps(
                            _failure_codes(old_result, mode),
                            ensure_ascii=False,
                        ),
                        f"{prefix}_fleet_union_bound": old_result.get("fleet_union_bound"),
                        f"{prefix}_fleet_budget_utilization": old_result.get(
                            "fleet_budget_utilization"
                        ),
                        f"{prefix}_total_distance_m": old_result.get("total_distance_m"),
                        f"{prefix}_sum_of_arrival_steps": old_result.get("sum_of_arrival_steps"),
                        f"{prefix}_makespan_steps": old_result.get("makespan_steps"),
                        f"{prefix}_total_wait_steps": old_result.get("total_wait_steps"),
                        f"{prefix}_solver_runtime_s": old_result.get("solver_runtime_s"),
                        f"{prefix}_risk_qualified_complete": old_result.get(
                            "risk_qualified_complete"
                        ),
                        f"{prefix}_total_runtime_s": old["record"].get("total_runtime_s"),
                    }
                )
            paired_rows.append(row)

    methods = ("uniform", "adaptive", "ira")
    for count, sigma in SETTINGS:
        for method in methods:
            if method == "ira":
                items = [ira[count, sigma, scene] for scene in range(30)]
            else:
                items = [source[count, sigma, method, scene] for scene in range(30)]
            status_counts = Counter(cast(str, item["status"]) for item in items)
            results = [
                cast(dict[str, object], item["result"])
                for item in items
                if item.get("status") == "completed" and isinstance(item.get("result"), dict)
            ]
            returned = [
                value
                for result in results
                if isinstance((value := result.get("planned_agents")), (int, float))
            ]
            complete_results = [
                result for result in results if _endpoint(result, "scene_complete") is True
            ]
            distances = [
                value
                for result in complete_results
                if isinstance((value := result.get("total_distance_m")), (int, float))
            ]
            runtime = [
                value
                for result in results
                if isinstance((value := result.get("solver_runtime_s")), (int, float))
            ]
            solver_statuses = Counter(
                cast(str, result.get("status"))
                for result in results
                if isinstance(result.get("status"), str)
            )
            failure_counts = Counter(
                code
                for index, result in enumerate(results)
                for code in _failure_codes(result, f"{method} result {index}")
            )
            case_rows.append(
                {
                    "method": method,
                    "agent_count": count,
                    "stddev_m": sigma,
                    "planned_scenarios": 30,
                    "completed_results": len(results),
                    "execution_status_counts": json.dumps(
                        status_counts, ensure_ascii=False, sort_keys=True
                    ),
                    "solver_status_counts": json.dumps(
                        solver_statuses, ensure_ascii=False, sort_keys=True
                    ),
                    "scene_complete_count": sum(
                        _endpoint(result, "scene_complete") is True for result in results
                    ),
                    "risk_qualified_complete_count": sum(
                        _endpoint(result, "risk_qualified_complete") is True for result in results
                    ),
                    "failure_code_counts": json.dumps(
                        failure_counts, ensure_ascii=False, sort_keys=True
                    ),
                    "requested_agents": count,
                    "returned_agents_n": len(returned),
                    "mean_returned_agents": sum(returned) / len(returned) if returned else None,
                    "mean_total_distance_n": len(distances),
                    "mean_total_distance_subset": (
                        "scene_complete tasks only; descriptive within-setting mean"
                    ),
                    "mean_total_distance_m": (
                        sum(distances) / len(distances) if distances else None
                    ),
                    "mean_solver_runtime_n": len(runtime),
                    "mean_solver_runtime_s": sum(runtime) / len(runtime) if runtime else None,
                    "solver_runtime_scope": (
                        "Descriptive runtimes across separate execution batches and phases"
                    ),
                }
            )

    output_directory.mkdir(parents=True, exist_ok=True)
    case_fields = (
        "method",
        "agent_count",
        "stddev_m",
        "planned_scenarios",
        "completed_results",
        "execution_status_counts",
        "solver_status_counts",
        "scene_complete_count",
        "risk_qualified_complete_count",
        "failure_code_counts",
        "requested_agents",
        "returned_agents_n",
        "mean_returned_agents",
        "mean_total_distance_n",
        "mean_total_distance_subset",
        "mean_total_distance_m",
        "mean_solver_runtime_n",
        "mean_solver_runtime_s",
        "solver_runtime_scope",
    )
    trace_fields = (
        "agent_count",
        "stddev_m",
        "scenario_index",
        "task_id",
        "trace_status",
        "iteration_count",
        "initial_stage",
        "initialization_feasible",
        "initial_risk_qualified_complete",
        "final_stage",
        "final_risk_qualified_complete",
        "final_stop_reason",
        "final_budget_updates",
        "final_active_constraints",
        "final_inactive_constraints",
        "final_alpha",
    )
    paired_fields = tuple(dict.fromkeys(key for row in paired_rows for key in row))
    _csv(output_directory / "case_summary.csv", case_rows, case_fields)
    _csv(output_directory / "paired_outcomes.csv", paired_rows, paired_fields)
    _csv(output_directory / "ira_trace_summary.csv", trace_rows, trace_fields)
    analysis_status = (
        "complete" if complete_count == 120 and valid_trace_count == 120 and not errors else "partial"
    )
    summary: dict[str, object] = {
        "analysis_status": analysis_status,
        "planned_ira_tasks": 120,
        "completed_ira_results": complete_count,
        "paired_outcome_rows": len(paired_rows),
        "ira_trace_rows": len(trace_rows),
        "valid_ira_trace_rows": valid_trace_count,
        "source_uniform_adaptive_records": len(source),
        "scenario_denominator_per_setting": 30,
        "statistical_tests": "none",
        "runtime_interpretation": "Descriptive wall-clock values across independent batches.",
        "errors": errors,
    }
    write_object(output_directory / "summary.json", summary)
    report = [
        "# IRA Risk Allocation Comparison Summary",
        "",
        (
            f"Analysis status: {analysis_status}. Scheduled IRA tasks: 120; completed: {complete_count}; "
            f"valid traces: {valid_trace_count}/120."
        ),
        "",
        "Each setting evaluates 30 matched frozen scenarios against uniform and adaptive baselines.",
        "This analyzer records descriptive counts and iterative risk-allocation traces (ono_williams_2008_ira_discrete_adapter).",
    ]
    if errors:
        report.extend(["", "## Trace or Result Issues", "", *[f"- {message}" for message in errors]])
    (output_directory / "report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary
