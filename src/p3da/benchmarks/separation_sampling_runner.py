"""Execute common-random-number physical separation stress sampling on returned trajectories."""

from __future__ import annotations
from collections import deque
import csv
from dataclasses import asdict
from dataclasses import dataclass
from datetime import datetime
from datetime import timezone
import faulthandler
import multiprocessing as mp
from multiprocessing.synchronize import Event as StartEvent
import os
from pathlib import Path
import sys
import time
import traceback
from typing import cast
from p3da.runtime.resources import ResourceLimitError
from p3da.runtime.resources import WindowsResourceJob
from p3da.runtime.resources import check_host_headroom
from p3da.runtime.resources import resource_manifest
import numpy as np
from p3da.runtime.paths import PathResolver
from p3da.models import VoxelIndex
from p3da.benchmarks.separation_sampling import ERROR_PROCESSES
from p3da.benchmarks.separation_sampling import nominal_checkpoints
from p3da.benchmarks.separation_sampling import sample_separation

from p3da.runtime.jsonio import read_object
from p3da.runtime.jsonio import write_object
from p3da.runtime.progress import SamplingProgressWriter
from p3da.benchmarks.scenarios import load_vertical_band




Process = mp.get_context("spawn").Process
Event = mp.get_context("spawn").Event


MAX_SAMPLING_WORKERS = 10


def _portable_path(target: Path, anchor: Path) -> str:
    try:
        return Path(os.path.relpath(target.resolve(), anchor.resolve())).as_posix()
    except ValueError:
        return target.name


@dataclass(frozen=True, slots=True)
class SamplingJob:
    """Unique trajectory-plus-sigma signature shared by one or more source tasks."""

    group_id: str
    record_path: Path
    source_task_ids: tuple[str, ...]
    samples: int


def path_signature(record: dict[str, object]) -> tuple[object, ...]:
    """Build a canonical content key over map, seed, horizon, paths, and per-agent stddevs."""
    task = cast(dict[str, object], record["task"])
    case = cast(dict[str, object], task["case"])
    result = cast(dict[str, object], record["result"])
    evidence = cast(list[dict[str, object]], result["path_evidence"])
    sigmas = cast(dict[str, list[float]], record["stddevs_by_agent_m"])
    paths = tuple(
        (str(item["agent_id"]), tuple(tuple(voxel) for voxel in cast(list[list[int]], item["voxels"])))
        for item in sorted(evidence, key=lambda item: str(item["agent_id"]))
    )
    return (
        str(case["map_path"]),
        int(cast(int, result["seed"])),
        int(cast(int, case["horizon_step"])),
        paths,
        tuple((identifier, tuple(sigmas[identifier])) for identifier in sorted(sigmas)),
    )


def build_jobs(
    input_path: Path,
    *,
    samples: int,
    max_agents: int,
    maximum_tasks: int | None = None,
    repository_root: Path | None = None,
) -> tuple[tuple[SamplingJob, ...], list[dict[str, object]]]:
    """Deduplicate returned fleet trajectories and construct coverage rows."""
    manifest = read_object(input_path / "manifest.json")
    tasks = cast(list[dict[str, object]], manifest["tasks"])
    grouped: dict[tuple[object, ...], tuple[Path, list[str]]] = {}
    coverage: list[dict[str, object]] = []
    for task in tasks:
        check_host_headroom()
        case = cast(dict[str, object], task["case"])
        if int(cast(int, case["agent_count"])) > max_agents:
            continue
        if maximum_tasks is not None and len(coverage) >= maximum_tasks:
            break
        task_id = str(task["task_id"])
        record_path = input_path / "tasks" / f"{task_id}.json"
        row: dict[str, object] = {
            "task_id": task_id,
            "case": case,
            "case_aliases": task.get("case_aliases", []),
            "scenario_index": task["scenario_index"],
        }
        if not record_path.exists():
            row["sampling_eligibility"] = "planning_record_missing"
        else:
            record = read_object(record_path)
            result = cast(dict[str, object], record.get("result", {}))
            if record.get("execution_status") != "completed":
                row["sampling_eligibility"] = str(record.get("execution_status"))
            elif (
                int(cast(int, result["planned_agents"])) != int(cast(int, case["agent_count"]))
                or len(cast(list[object], result["path_evidence"])) != int(cast(int, case["agent_count"]))
            ):
                row["sampling_eligibility"] = "not_all_paths_returned"
                row["planned_agents"] = result["planned_agents"]
                row["solver_status"] = result["status"]
            else:
                row["sampling_eligibility"] = "all_paths_returned"
                row["scene_complete"] = result["scene_complete"]
                row["risk_qualified_complete"] = result["risk_qualified_complete"]
                signature = path_signature(record)
                if signature not in grouped:
                    grouped[signature] = (record_path, [])
                grouped[signature][1].append(task_id)
        coverage.append(row)
    jobs = tuple(
        SamplingJob(identifiers[0], path, tuple(identifiers), samples)
        for path, identifiers in grouped.values()
    )
    return jobs, coverage


def sample_job(job: SamplingJob, output: Path, repository_root: Path | None = None) -> dict[str, object]:
    """Run all four error processes on one trajectory group and save its JSON record."""
    started = time.perf_counter()
    record = read_object(job.record_path)
    task = cast(dict[str, object], record["task"])
    case = cast(dict[str, object], task["case"])
    result = cast(dict[str, object], record["result"])
    grid, _ = load_vertical_band(PathResolver(repository_root).resolve(str(case["map_path"])), 5, 8)
    paths = {
        str(item["agent_id"]): tuple(
            cast(VoxelIndex, tuple(voxel)) for voxel in cast(list[list[int]], item["voxels"])
        )
        for item in cast(list[dict[str, object]], result["path_evidence"])
    }
    identifiers, nominal = nominal_checkpoints(paths, grid, int(cast(int, case["horizon_step"])))
    sigma_by_id = cast(dict[str, list[float]], record["stddevs_by_agent_m"])
    sigmas = np.asarray([sigma_by_id[identifier] for identifier in identifiers], dtype=np.float64)
    sampled = [
        asdict(
            sample_separation(
                nominal,
                sigmas,
                scenario_seed=int(cast(int, result["seed"])),
                process=process,
                samples=job.samples,
                separation_threshold_m=15.0,
                sample_batch=32,
            )
        )
        for process in ERROR_PROCESSES
    ]
    payload: dict[str, object] = {
        "group_id": job.group_id,
        "source_task_ids": list(job.source_task_ids),
        "source_record": _portable_path(job.record_path, output),
        "scenario_seed": result["seed"],
        "agent_ids": list(identifiers),
        "base_stddevs_m": sigmas.tolist(),
        "samples_per_error_process": job.samples,
        "execution_status": "completed",
        "sampled_separation": sampled,
        "runtime_s": time.perf_counter() - started,
    }
    write_object(output / "groups" / f"{job.group_id}.json", payload)
    return payload


def sampling_worker(job: SamplingJob, output: Path, start_event: StartEvent, repository_root: Path | None = None) -> None:
    """Worker entrypoint executing sample_job after resource guard setup."""
    start_event.wait()
    fault_path = output / "groups" / f"{job.group_id}.fault.log"
    fault_path.parent.mkdir(parents=True, exist_ok=True)
    with fault_path.open("w", encoding="utf-8") as fault_stream:
        faulthandler.enable(file=fault_stream)
        try:
            sample_job(job, output, repository_root)
        except Exception as exc:
            write_object(
                output / "groups" / f"{job.group_id}.json",
                {
                    "group_id": job.group_id,
                    "source_task_ids": list(job.source_task_ids),
                    "samples_per_error_process": job.samples,
                    "execution_status": "error",
                    "error_type": type(exc).__name__,
                    "error_message": str(exc),
                    "traceback": traceback.format_exc(),
                },
            )
            print(
                f"Sampling group {job.group_id} failed: {type(exc).__name__}: {exc}",
                file=sys.stderr,
                flush=True,
            )
        finally:
            faulthandler.disable()


def sampling_configuration(samples: int) -> dict[str, object]:
    """Return metadata describing the four synthetic perturbation processes."""
    return {
        "samples_per_error_process": samples,
        "sample_batch": 32,
        "threshold_m": 15.0,
        "error_processes": list(ERROR_PROCESSES),
        "independent_gaussian": "Independent zero-mean Gaussian per agent and checkpoint; linear segment interpolation.",
        "temporal_ar1": "Per-agent stationary AR(1) with lag-1 correlation rho = 0.9 across half-steps.",
        "vertical_anisotropic": "Vertical standard deviation scaled by 5/3 relative to base per-agent sigma.",
        "finite_state_ccf": "Shared sign draw across the fleet (98% zero, 1% inward, 1% outward +/-8 m step).",
        "physical_event": "Any agent pair closer than 15.0 m over any synchronized half-step linear interval.",
        "synthetic_errors_not_flight_calibration": True,
        "cooccupancy_audit_not_the_sampled_endpoint": True,
        "missing_or_partial_paths_are_not_zero_risk": True,
    }


def run_sampling(
    input_path: Path,
    output: Path,
    *,
    samples: int,
    workers: int,
    max_agents: int,
    maximum_tasks: int | None = None,
    repository_root: Path | None = None,
) -> int:
    """Execute physical separation sampling inside the resource-guarded job coordinator."""
    if type(workers) is not int or not 1 <= workers <= MAX_SAMPLING_WORKERS:
        raise ResourceLimitError(f"--workers must be an integer between 1 and {MAX_SAMPLING_WORKERS}.")
    try:
        resource_job = WindowsResourceJob()
    except ResourceLimitError as exc:
        print(f"Sampling not started: {exc}.", file=sys.stderr, flush=True)
        return 1
    with resource_job:
        return _run_sampling_with_job(
            input_path,
            output,
            samples=samples,
            workers=workers,
            max_agents=max_agents,
            maximum_tasks=maximum_tasks,
            resource_job=resource_job, repository_root=repository_root,
        )


def _run_sampling_with_job(
    input_path: Path,
    output: Path,
    *,
    samples: int,
    workers: int,
    max_agents: int,
    maximum_tasks: int | None = None,
    repository_root: Path | None = None,
    resource_job: WindowsResourceJob,
) -> int:
    output.mkdir(parents=True, exist_ok=True)
    settings = sampling_configuration(samples)
    settings["resource_policy"] = resource_manifest()
    settings["workers"] = workers
    settings_path = output / "sampling_configuration.json"
    if settings_path.exists() and read_object(settings_path) != settings:
        raise ValueError("Sampling configuration changed; specify a fresh output directory.")
    progress_writer = SamplingProgressWriter(output)
    try:
        check_host_headroom()
        jobs, coverage = build_jobs(
            input_path,
            samples=samples,
            max_agents=max_agents,
            maximum_tasks=maximum_tasks,
        )
    except (ResourceLimitError, KeyboardInterrupt) as exc:
        reason = (
            "Interrupted during sampling preparation"
            if isinstance(exc, KeyboardInterrupt)
            else f"{type(exc).__name__}: {exc}"
        )
        progress_writer.publish(
            {
                "stopped": True,
                "phase": "preparing",
                "reason": reason,
                "pending": None,
                "sampled_trajectory_groups": None,
                "unique_trajectory_groups": None,
                "workers": workers,
                "active": 0,
                "active_group_ids": [],
                "queued": None,
                "all_current_eligible_trajectories_sampled": False,
                "formal_planning_coverage_complete": False,
                "traceback": traceback.format_exc(),
                "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        )
        print(f"Sampling preparation stopped: {reason}.", file=sys.stderr, flush=True)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1

    write_object(settings_path, settings)
    write_object(
        output / "coverage.json",
        {
            "input": _portable_path(input_path, output),
            "tasks": coverage,
            "active_group_ids": [job.group_id for job in jobs],
            "unique_trajectory_groups": len(jobs),
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        },
    )
    records: dict[str, dict[str, object]] = {}
    pending: deque[SamplingJob] = deque()
    for job in jobs:
        path = output / "groups" / f"{job.group_id}.json"
        if path.exists():
            record = read_object(path)
            if record["samples_per_error_process"] != samples:
                raise ValueError("Resume sampling sample count disagrees with existing group file.")
            if record.get("execution_status") != "completed":
                raise ValueError(f"Group {job.group_id} failed previously; use a clean output directory.")
            if record.get("source_task_ids") != list(job.source_task_ids):
                record["source_task_ids"] = list(job.source_task_ids)
                write_object(path, record)
            records[job.group_id] = record
        else:
            pending.append(job)

    missing = sum(
        row["sampling_eligibility"] not in {"all_paths_returned", "not_all_paths_returned"}
        for row in coverage
    )
    active: dict[str, tuple[SamplingJob, Process]] = {}
    failed_groups: list[dict[str, object]] = []
    failure_reason: str | None = None
    failure_traceback: str | None = None
    telemetry_failure_traceback: str | None = None

    def write_progress(
        *,
        stopped: bool,
        reason: str | None = None,
        error_traceback: str | None = None,
    ) -> None:
        nonlocal telemetry_failure_traceback, failure_reason, failure_traceback
        if telemetry_failure_traceback is not None:
            return
        state: dict[str, object] = {
            "sampled_trajectory_groups": len(records),
            "unique_trajectory_groups": len(jobs),
            "planning_tasks_in_scope": len(coverage),
            "missing_or_execution_error_planning_tasks": missing,
            "partial_paths_excluded": sum(
                row["sampling_eligibility"] == "not_all_paths_returned" for row in coverage
            ),
            "all_current_eligible_trajectories_sampled": len(records) == len(jobs),
            "formal_planning_coverage_complete": missing == 0,
            "stopped": stopped,
            "reason": reason,
            "pending": len(jobs) - len(records),
            "workers": workers,
            "active": len(active),
            "active_group_ids": list(active),
            "queued": len(pending),
            "failed_groups": failed_groups,
            "phase": (
                "draining_after_failure"
                if stopped and active
                else ("stopped" if stopped else ("sampling" if active or pending else "complete"))
            ),
            "traceback": error_traceback,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        try:
            progress_writer.publish(state)
        except OSError as exc:
            telemetry_failure_traceback = traceback.format_exc()
            failure_reason = (
                failure_reason or f"Failed to publish sampling progress event: {type(exc).__name__}: {exc}"
            )
            failure_traceback = failure_traceback or telemetry_failure_traceback
            print(telemetry_failure_traceback, file=sys.stderr, flush=True)

    write_progress(stopped=False)
    try:
        while pending or active:
            check_host_headroom()
            for group_id, (job, process) in tuple(active.items()):
                if process.is_alive():
                    continue
                try:
                    process.join(timeout=5)
                    result_path = output / "groups" / f"{job.group_id}.json"
                    if process.exitcode != 0 or not result_path.exists():
                        raise RuntimeError(
                            f"Sampling worker {job.group_id} exited with code {process.exitcode}"
                        )
                    record = read_object(result_path)
                    if record.get("execution_status") != "completed":
                        raise RuntimeError(
                            f"Sampling group {job.group_id} failed: "
                            f"{record.get('error_type')}: {record.get('error_message')}"
                        )
                    records[job.group_id] = record
                    print(f"Physical sampling: {len(records)}/{len(jobs)} groups completed.", flush=True)
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    error_traceback = traceback.format_exc()
                    failed_groups.append(
                        {
                            "group_id": group_id,
                            "exitcode": process.exitcode,
                            "result_path": _portable_path(output / "groups" / f"{group_id}.json", output),
                            "reason": reason,
                            "traceback": error_traceback,
                        }
                    )
                    if failure_reason is None:
                        failure_reason, failure_traceback = reason, error_traceback
                finally:
                    if process.pid is not None:
                        resource_job.release(process.pid)
                    process.close()
                    del active[group_id]
                write_progress(
                    stopped=failure_reason is not None,
                    reason=failure_reason,
                    error_traceback=failure_traceback,
                )
            if failure_reason is not None:
                if not active:
                    break
            elif pending and len(active) < workers:
                job = pending.popleft()
                start_event = Event()
                process = Process(target=sampling_worker, args=(job, output, start_event, repository_root))
                active[job.group_id] = job, process
                process.start()
                if process.pid is None:
                    raise ResourceLimitError(f"Sampling group {job.group_id} did not receive a PID")
                resource_job.assign(process.pid)
                start_event.set()
                write_progress(stopped=False)
                continue
            if active:
                time.sleep(0.2)
    except KeyboardInterrupt:
        failure_reason = failure_reason or "Interrupted by user; reclaiming sampling workers."
        exit_code = 130
    except Exception as exc:
        failure_reason = failure_reason or f"{type(exc).__name__}: {exc}"
        failure_traceback = failure_traceback or traceback.format_exc()
        exit_code = 1
    else:
        exit_code = 1 if failure_reason is not None else 0

    cleanup_errors: list[str] = []
    for group_id, (_, process) in tuple(active.items()):
        try:
            if process.pid is not None:
                if process.is_alive():
                    process.terminate()
                process.join(timeout=5)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=5)
                if process.is_alive():
                    raise RuntimeError(f"Sampling group {group_id} remained alive after kill()")
                resource_job.release(process.pid)
            process.close()
            del active[group_id]
        except (OSError, RuntimeError, ValueError) as exc:
            cleanup_errors.append(f"{type(exc).__name__}: {exc}")
    if cleanup_errors:
        failure_reason = (failure_reason + "; " if failure_reason else "") + "; ".join(cleanup_errors)
        exit_code = exit_code or 1
    if exit_code != 0:
        if telemetry_failure_traceback is None:
            write_progress(stopped=True, reason=failure_reason, error_traceback=failure_traceback)
        print(f"Sampling stopped: {failure_reason}", file=sys.stderr, flush=True)
        return exit_code

    rows: list[dict[str, object]] = []
    for job in jobs:
        record = records[job.group_id]
        for sampled in cast(list[dict[str, object]], record["sampled_separation"]):
            rows.append(
                {
                    "group_id": job.group_id,
                    "source_task_ids": ";".join(job.source_task_ids),
                    **sampled,
                }
            )
    if rows:
        with (output / "sampled_separation.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_progress(stopped=False)
    return 0 if missing == 0 and telemetry_failure_traceback is None else 1
