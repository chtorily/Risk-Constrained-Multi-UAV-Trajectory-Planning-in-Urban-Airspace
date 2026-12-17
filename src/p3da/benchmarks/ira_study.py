"""Prepare and execute the discrete IRA budget allocation comparison against frozen controls."""

from __future__ import annotations
import ast
from dataclasses import asdict
from dataclasses import replace
from datetime import datetime
from datetime import timezone
import json
import os
from pathlib import Path
import shutil
from typing import cast
from p3da.runtime.paths import PathResolver
from p3da.runtime.pipeline import command
from p3da.runtime.pipeline import phase
from p3da.runtime.cpu_affinity import pin_current_process
from p3da.runtime.resources import resource_manifest

from p3da.benchmarks.schema import ExperimentCase
from p3da.benchmarks.schema import ExperimentTask
from p3da.benchmarks.catalog import make_cases
from p3da.benchmarks.catalog import make_tasks
from p3da.runtime.jsonio import publish_new_object
from p3da.runtime.jsonio import read_object
from p3da.runtime.scheduler import run_tasks
from p3da.runtime.provenance import snapshot_sources

from p3da.runtime.jsonio import write_object
from p3da.benchmarks.references import allocation_references




from p3da.benchmarks.references import SCENARIOS, _object, ira_cases
from p3da.verification.integrity import integrity
from p3da.runtime.resources import validate_workers

def validate_task_inputs(tasks: tuple[ExperimentTask,...],repository_root: Path) -> None:
    resolver = PathResolver(repository_root)
    for path in {key for task in tasks for key in (task.case.map_path, task.case.scenario_path)}:
        resolver.resolve(path)
    resolver.certificate_path()

def _portable_reference(reference: Path, anchor: Path) -> str:
    try:
        return Path(os.path.relpath(reference, anchor)).as_posix()
    except ValueError:
        return str(reference)


def validate_reference(reference: Path,repository_root: Path) -> tuple[tuple[dict[str, object], ...], dict[str, object]]:
    """Verify completed baseline batch status and byte-identical scientific inputs."""
    if read_object(reference / "pipeline_status.json").get("state") != "complete":
        raise ValueError("Reference batch pipeline_status is not complete")
    if read_object(reference / "progress.json").get("execution_status_counts") != {"completed": 8880}:
        raise ValueError("Reference batch does not have 8880 completed tasks")
    manifest = read_object(reference / "manifest.json")
    references = allocation_references(manifest)
    identity=integrity(repository_root)
    if integrity(reference / "source_snapshot") != identity:
        raise ValueError("Reference source manifest differs from this distribution")
    return references, {"study_sha256":identity}

def prepare(reference: Path, output: Path, workers: int,repository_root: Path) -> None:
    """Bind P-cores, validate the baseline reference batch, and freeze IRA study files."""
    validate_workers(workers)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    references, audit = validate_reference(reference,repository_root)
    tasks = make_tasks(ira_cases(), SCENARIOS)
    if len(tasks) != 120 or len({task.task_id for task in tasks}) != 120:
        raise ValueError("IRA schedule must contain 120 unique tasks")
    validate_task_inputs(tasks,repository_root)
    affinity = pin_current_process()
    if affinity.status != "applied" or affinity.observed != affinity.requested:
        raise RuntimeError("CPU affinity verification failed before preparing IRA study")
    output.mkdir(parents=True)
    protocol: dict[str, object] = {
        "declared_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference": _portable_reference(reference.resolve(), output.resolve()),
        "new_tasks": 120,
        "workers": workers,
        "scenario_count": SCENARIOS,
        "cases": [asdict(case) for case in ira_cases()],
        "references": references,
        "allocation_controls": ["uniform", "adaptive"],
        "allocation_controls_scope": (
            "Matched scenario baselines; all 120 IRA tasks are executed independently."
        ),
        "scientific_conditions": {
            "method": "full_p3da",
            "agent_counts": [20, 50],
            "stddevs_m": [3.0, 5.0],
            "scenario_count_per_case": SCENARIOS,
            "timeout_s": 900.0,
            "horizon_step": 120,
            "delta_fleet": 0.02,
            "repair_attempts": 0,
        },
        "interpretation_boundary": (
            "Discrete iterative risk-allocation adapter inspired by Ono and Williams (CDC 2008, "
            "Algorithm 1) over discrete lower-level path search; alpha = 0.7 * 0.98^n and "
            "constraint activity checked within 8 ULP."
        ),
        "runtime_comparison": "Wall-clock runtimes are reported descriptively across batches.",
        "source_validation": audit,
        "resource_policy": resource_manifest(),
        "cpu_affinity": asdict(affinity),
    }
    publish_new_object(output / "study_protocol.json", protocol)
    snapshot_sources(output,repository_root)

def frozen_tasks(output: Path) -> tuple[ExperimentTask, ...]:
    """Reconstruct the 120 scheduled IRA tasks from study_protocol.json."""
    protocol = read_object(output / "study_protocol.json")
    values = protocol.get("cases")
    if not isinstance(values, list):
        raise ValueError("study_protocol.cases must be an array")
    cases: list[ExperimentCase] = []
    for raw in cast(list[object], values):
        value = _object(raw, "IRA case")
        cases.append(
            ExperimentCase(
                case_id=cast(str, value["case_id"]),
                suite=cast(str, value["suite"]),
                agent_count=cast(int, value["agent_count"]),
                method=cast(str, value["method"]),
                map_path=cast(str, value["map_path"]),
                scenario_path=cast(str, value["scenario_path"]),
                timeout_s=cast(float, value["timeout_s"]),
                horizon_step=cast(int, value["horizon_step"]),
                stddevs_m=tuple(cast(list[float], value["stddevs_m"])),
                repair_attempts=cast(int, value["repair_attempts"]),
                buffer_m=cast(float, value["buffer_m"]),
                allocation_mode=cast(str, value["allocation_mode"]),
                policy=cast(str | None, value["policy"]),
            )
        )
    tasks = make_tasks(tuple(cases), SCENARIOS)
    if len(tasks) != 120 or any(task.case.allocation_mode != "ira" for task in tasks):
        raise ValueError("Frozen IRA protocol does not resolve to 120 IRA tasks")
    return tasks


def planning(output: Path) -> int:
    """Execute the 120 IRA tasks within the frozen snapshot."""
    protocol = read_object(output / "study_protocol.json")
    workers = protocol.get("workers")
    validate_workers(cast(int, workers))
    repository_root = output / "source_snapshot"
    integrity(repository_root)
    tasks = frozen_tasks(output)
    validate_task_inputs(tasks,repository_root)
    return run_tasks(tasks, output, cast(int, workers),repository_root=repository_root)
