"""Serialize benchmark cases and tasks using the original wire format."""

from __future__ import annotations
from dataclasses import dataclass,asdict
import json,math
from typing import cast
from p3da.runtime.jsonio import JsonValue
@dataclass(frozen=True, slots=True)
class BenchmarkCase:
    """Scientific configuration identifying a single predeclared study cell."""

    case_id: str
    suite: str
    agent_count: int
    method: str
    map_path: str
    scenario_path: str
    timeout_s: float
    horizon_step: int = 120
    stddevs_m: tuple[float, ...] = (3.0,)
    repair_attempts: int = 5
    buffer_m: float = 30.0
    allocation_mode: str = "uniform"
    policy: str | None = None


@dataclass(frozen=True, slots=True)
class BenchmarkTask:
    """Deduplicated benchmark task binding one frozen scenario to aliased cases."""

    task_id: str
    case: BenchmarkCase
    scenario_index: int
    case_aliases: tuple[BenchmarkCase, ...] = ()


def task_to_record(task: BenchmarkTask) -> dict[str, object]:
    """Normalize BenchmarkTask to JSON primitives for restart equivalence checks."""

    return cast(dict[str, object], json.loads(json.dumps(asdict(task))))


def task_from_record(row: dict[str, JsonValue]) -> BenchmarkTask:
    """Deserialize and verify lossless round-trip of a frozen BenchmarkTask."""


    def _make_case(raw_case: dict[str, JsonValue]) -> BenchmarkCase:
        return BenchmarkCase(**{**raw_case, "stddevs_m": tuple(raw_case["stddevs_m"])})

    task = BenchmarkTask(
        row["task_id"],
        _make_case(row["case"]),
        row["scenario_index"],
        tuple(_make_case(alias) for alias in row["case_aliases"]),
    )
    if task_to_record(task) != row:
        raise ValueError(f"Task serialization round-trip failed for {row['task_id']}")
    return task


ExperimentCase = BenchmarkCase
ExperimentTask = BenchmarkTask
load_task = task_from_record
_task_configuration = task_to_record
