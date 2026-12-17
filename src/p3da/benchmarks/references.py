"""Match iterative risk allocation cases to their frozen reference tasks."""

from __future__ import annotations
from dataclasses import asdict
from typing import cast


from dataclasses import replace
import json
from p3da.benchmarks.schema import ExperimentCase
from p3da.benchmarks.catalog import make_cases
SCENARIOS = 30


SOURCE_CASE_KEYS = frozenset({"case_id", "suite", "allocation_mode"})


def _object(value: object, label: str) -> dict[str, object]:
    """Validate that an external JSON value is a string-keyed dictionary."""
    if not isinstance(value, dict) or not all(isinstance(key, str) for key in value):
        raise ValueError(f"{label} must be a string-keyed JSON object")
    return cast(dict[str, object], value)


def ira_cases() -> tuple[ExperimentCase, ...]:
    """Clone uniform allocation configurations with allocation_mode='ira'."""
    cases = make_cases(("allocation",))
    uniform = tuple(case for case in cases if case.allocation_mode == "uniform")
    if len(uniform) != 4:
        raise ValueError("Expected exactly four uniform allocation baseline cases")
    return tuple(
        replace(
            case,
            case_id=f"allocation_ira_n{case.agent_count:03d}_sigma{case.stddevs_m[0]:g}",
            suite="allocation_ira",
            allocation_mode="ira",
        )
        for case in uniform
    )


def _case_signature(case: dict[str, object]) -> dict[str, object]:
    selected = {key: value for key, value in case.items() if key not in SOURCE_CASE_KEYS}
    return cast(dict[str, object], json.loads(json.dumps(selected, sort_keys=True)))


def locate_allocation_references(manifest: dict[str, object]) -> tuple[dict[str, object], ...]:
    """Locate the 240 paired uniform and adaptive baseline tasks in the 8880-task manifest."""
    tasks_value = manifest.get("tasks")
    if not isinstance(tasks_value, list) or len(tasks_value) != 8880:
        raise ValueError("Source manifest must contain 8880 tasks")
    selected: dict[tuple[int, float, str, int], dict[str, object]] = {}
    for raw_task in cast(list[object], tasks_value):
        task = _object(raw_task, "manifest task")
        task_id = task.get("task_id")
        scene = task.get("scenario_index")
        if not isinstance(task_id, str) or not isinstance(scene, int) or isinstance(scene, bool):
            raise ValueError("Invalid task_id or scenario_index in source manifest")
        primary = _object(task.get("case"), "task.case")
        aliases_value = task.get("case_aliases", [])
        if not isinstance(aliases_value, list):
            raise ValueError("case_aliases must be a JSON array")
        for raw_case in (primary, *cast(list[object], aliases_value)):
            case = _object(raw_case, "allocation alias")
            if case.get("suite") != "allocation":
                continue
            if (
                case.get("method") != "full_p3da"
                or case.get("timeout_s") != 900.0
                or case.get("horizon_step") != 120
                or case.get("repair_attempts") != 0
            ):
                raise ValueError(f"Unexpected scientific settings for source task {task_id}")
            stddevs = case.get("stddevs_m")
            if not isinstance(stddevs, list) or len(stddevs) != 1 or stddevs[0] not in (3.0, 5.0):
                raise ValueError(f"Unexpected stddevs_m in source task {task_id}")
            count = case.get("agent_count")
            mode = case.get("allocation_mode")
            if count not in (20, 50) or mode not in ("uniform", "adaptive"):
                raise ValueError(f"Unexpected count or allocation_mode in source task {task_id}")
            expected_id = f"allocation_n{count:03d}_sigma{stddevs[0]:g}_{mode}"
            if case.get("case_id") != expected_id:
                raise ValueError(f"Unexpected case_id in source task {task_id}")
            key = (cast(int, count), cast(float, stddevs[0]), cast(str, mode), scene)
            if key in selected:
                raise ValueError(f"Duplicate allocation reference entry: {key}")
            selected[key] = {"task_id": task_id, "scenario_index": scene, "case": case, "task": task}
    expected = {
        (count, sigma, mode, scene)
        for count in (20, 50)
        for sigma in (3.0, 5.0)
        for mode in ("uniform", "adaptive")
        for scene in range(SCENARIOS)
    }
    if selected.keys() != expected:
        raise ValueError("Source manifest does not cover all 240 allocation baseline tasks")
    ira_by_setting = {(case.agent_count, case.stddevs_m[0]): asdict(case) for case in ira_cases()}
    for key, reference in selected.items():
        source_case = cast(dict[str, object], reference["case"])
        target = ira_by_setting[key[0], key[1]]
        if _case_signature(source_case) != _case_signature(target):
            raise ValueError(f"Source configuration drifts from target IRA setting: {key}")
    return tuple(selected[key] for key in sorted(expected))



allocation_references = locate_allocation_references
