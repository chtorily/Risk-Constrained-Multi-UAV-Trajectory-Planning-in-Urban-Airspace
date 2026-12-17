"""Frozen planning task queue, resource-guarded execution, and resumable task records."""

from __future__ import annotations
from collections import Counter
from collections import deque
from dataclasses import dataclass
from dataclasses import field
from datetime import datetime
from datetime import timezone
import json
import math
import multiprocessing as mp
from multiprocessing import Process
import os
from pathlib import Path
import platform
import sys
import time
import traceback
from typing import Mapping
from typing import cast
import psutil
from p3da.runtime.resources import DEFAULT_POLICY
from p3da.runtime.resources import EXTERNAL_TIMEOUT_GRACE_S
from p3da.runtime.resources import HEAVY_SUPPORT_ADMISSION_BYTES
from p3da.runtime.resources import HEAVY_SUPPORT_MAX_ACTIVE
from p3da.runtime.resources import HETEROGENEOUS_SUPPORT_ADMISSION_BYTES
from p3da.runtime.resources import LARGE_SUPPORT_MAX_ACTIVE
from p3da.runtime.resources import LIGHT_PROCESS_MEMORY_BYTES
from p3da.runtime.resources import MEDIUM_SUPPORT_ADMISSION_BYTES
from p3da.runtime.resources import ResourceLimitError
from p3da.runtime.resources import WindowsResourceJob
from p3da.runtime.resources import can_admit_worker
from p3da.runtime.resources import check_host_headroom
from p3da.runtime.resources import planning_admission
from p3da.runtime.resources import resource_manifest
from p3da.runtime.resources import validate_workers
from p3da.runtime.paths import PathResolver
from p3da.benchmarks.task_worker import SolverStartClock
from p3da.benchmarks.task_worker import new_solver_start_clock
from p3da.benchmarks.schema import ExperimentTask
from p3da.benchmarks.task_worker import _memory_info_fields
from p3da.runtime.jsonio import read_object
from p3da.runtime.jsonio import write_object
from p3da.runtime.jsonio import publish_new_object
from p3da.benchmarks.schema import _task_configuration
from p3da.benchmarks.task_worker import worker
from p3da.benchmarks.task_worker import guarded_worker
from p3da.runtime.provenance import hardware_manifest, HOST_IDENTITY_FIELDS, LARGE_SUPPORT_MEMORY_LIMIT_BYTES, LARGE_SUPPORT_STDDEV_THRESHOLD_M, SOLVER_CLOCK_TRANSPORT













@dataclass(slots=True)
class ActiveAttempt:
    """Parent supervisor tracking state for an in-flight worker process."""

    task: ExperimentTask
    process: Process
    result_path: Path
    started_at: float
    sampled_peak_rss_bytes: int = 0
    process_memory_bytes: int = DEFAULT_POLICY.process_memory_bytes
    attempt_number: int = 1
    dispatched_active_workers: int = 1
    serial_memory_replay: bool = False
    solver_start_clock: SolverStartClock = field(default_factory=new_solver_start_clock)
    finalization_started: bool = False


def has_large_support(task: ExperimentTask) -> bool:
    """Return True if any agent error standard deviation is at least 10 m."""

    return max(task.case.stddevs_m) >= LARGE_SUPPORT_STDDEV_THRESHOLD_M


def has_heavy_support(task: ExperimentTask) -> bool:
    """Return True if any agent error standard deviation strictly exceeds 10 m."""

    return max(task.case.stddevs_m) > LARGE_SUPPORT_STDDEV_THRESHOLD_M


def solver_watchdog_start(item: ActiveAttempt) -> float:
    """Return solver start monotonic time if ready, else worker spawn time."""

    solver_start = float(item.solver_start_clock.value)
    return solver_start if solver_start > 0.0 else item.started_at


def allowed_cpu_ids() -> tuple[int, ...]:
    """Return the logical CPU indices currently permitted for the parent process."""

    proc = psutil.Process()
    if hasattr(proc, "cpu_affinity"):
        try:
            cpus = tuple(sorted(proc.cpu_affinity()))
            if cpus:
                return cpus
        except psutil.Error as error:
            raise ResourceLimitError(f"Failed to read CPU affinity: {error}") from error
    if hasattr(os, "sched_getaffinity"):
        cpus = tuple(sorted(os.sched_getaffinity(0)))
        if cpus:
            return cpus
    count = os.cpu_count() or 1
    return tuple(range(count))


def cpu_load_percent(allowed_cpus: tuple[int, ...]) -> tuple[float, float]:
    """Sample system-wide average and allowed-CPU pool utilization percentages."""

    try:
        percentages = cast(list[float], psutil.cpu_percent(interval=None, percpu=True))
    except psutil.Error as error:
        raise ResourceLimitError(f"Failed to sample per-CPU utilization: {error}") from error
    if not percentages or not allowed_cpus or any(
        cpu < 0 or cpu >= len(percentages) for cpu in allowed_cpus
    ):
        raise ResourceLimitError("Per-CPU utilization sample does not match allowed CPU pool.")
    system_percent = math.fsum(percentages) / len(percentages)
    pool_percent = math.fsum(percentages[cpu] for cpu in allowed_cpus) / len(allowed_cpus)
    return system_percent, pool_percent


def task_memory_limit(task: ExperimentTask) -> int:
    """Return per-task startup memory reservation estimate in bytes."""

    return (
        LIGHT_PROCESS_MEMORY_BYTES
        if max(task.case.stddevs_m) <= 5.0
        else DEFAULT_POLICY.process_memory_bytes
    )


def task_admission_memory(task: ExperimentTask) -> int:
    """Return empirical peak memory estimate in bytes by support width class."""

    if task.case.stddevs_m == (3.0, 5.0, 10.0, 20.0):
        return HETEROGENEOUS_SUPPORT_ADMISSION_BYTES
    if has_heavy_support(task):
        return HEAVY_SUPPORT_ADMISSION_BYTES
    return (
        MEDIUM_SUPPORT_ADMISSION_BYTES
        if has_large_support(task)
        else LIGHT_PROCESS_MEMORY_BYTES
    )


def take_eligible_task(
    pending: deque[ExperimentTask],
    active: Mapping[str, ActiveAttempt],
    headroom: dict[str, int] | None = None,
) -> ExperimentTask | None:
    """Pop the next pending task permitted under concurrency and memory admission caps."""

    large_active = sum(has_large_support(item.task) for item in active.values())
    heavy_active = sum(has_heavy_support(item.task) for item in active.values())
    memory_samples = active_memory_samples(active) if headroom is not None else []
    admission_samples = [
        (rss, private_commit, task_memory_limit(item.task))
        for item, (rss, private_commit, _) in zip(active.values(), memory_samples)
    ]
    admission: dict[tuple[int, int], bool] = {}
    for index, task in enumerate(pending):
        if (not has_large_support(task) or large_active < LARGE_SUPPORT_MAX_ACTIVE) and (
            not has_heavy_support(task) or heavy_active < HEAVY_SUPPORT_MAX_ACTIVE
        ):
            if headroom is not None:
                reservation = task_memory_limit(task)
                soft_budget = task_memory_limit(task)
                key = (reservation, soft_budget)
                if key not in admission:
                    admission[key] = can_admit_worker(
                        headroom,
                        memory_samples,
                        requested_memory_bytes=reservation,
                    ) and planning_admission(headroom, admission_samples, soft_budget)
                if not admission[key]:
                    continue
            del pending[index]
            return task
    return None


def active_memory_samples(active: Mapping[str, ActiveAttempt]) -> list[tuple[int, int, int]]:
    """Sample active worker RSS, private commit, and reservation limit."""

    samples: list[tuple[int, int, int]] = []
    for item in active.values():
        if item.process.pid is None:
            raise ResourceLimitError("Active worker process lacks a PID.")
        try:
            memory = psutil.Process(item.process.pid).memory_info()
            rss, private_commit, _, _ = _memory_info_fields(memory)
            samples.append((rss, private_commit, item.process_memory_bytes))
        except psutil.NoSuchProcess:
            samples.append((0, 0, item.process_memory_bytes))
    return samples


def _portable_subpath(path: Path, base: Path) -> str:
    """Express path relative to base when possible so logs stay machine-independent."""

    resolved_base = base.resolve()
    resolved_path = path.resolve()
    try:
        return resolved_path.relative_to(resolved_base).as_posix()
    except ValueError:
        return resolved_path.name


def parent_attempt_record(
    item: ActiveAttempt,
    output: Path,
    terminal: dict[str, object] | None = None,
) -> dict[str, object]:
    """Assemble final task record after the worker exits."""

    if item.process.is_alive():
        raise ResourceLimitError("Cannot publish final record while worker is alive.")
    if not item.result_path.exists():
        payload = {
            "task": _task_configuration(item.task),
            "execution_status": "worker_failed",
            "exit_code": item.process.exitcode,
        }
        if terminal is not None:
            payload.update(terminal)
        publish_new_object(item.result_path, payload)
    record = read_object(item.result_path)
    if terminal is not None:
        record.update(terminal)
    elif item.process.exitcode != 0:
        record.update({"execution_status": "worker_failed", "exit_code": item.process.exitcode})
    record.update({
        "raw_result_path": _portable_subpath(item.result_path, output),
        "raw_fault_log_path": _portable_subpath(item.result_path.with_suffix(".fault.log"), output),
        "parent_sampled_peak_rss_bytes": item.sampled_peak_rss_bytes,
        "process_commit_limit_bytes": (
            item.process_memory_bytes if DEFAULT_POLICY.enforce_memory_limits else None
        ),
        "planning_memory_reservation_bytes": item.process_memory_bytes,
        "planning_admission_memory_bytes": task_memory_limit(item.task),
        "empirical_peak_memory_estimate_bytes": task_admission_memory(item.task),
        "attempt_number": item.attempt_number,
        "dispatched_active_workers": item.dispatched_active_workers,
        "serial_memory_replay": item.serial_memory_replay,
        "resource_policy": resource_manifest(),
    })
    return record


def archive_memory_attempt(output: Path, item: ActiveAttempt, record: dict[str, object]) -> None:
    """Preserve a worker MemoryError attempt record before queuing serial replay."""

    archive = output / "attempts" / item.task.task_id / f"attempt_{item.attempt_number}.json"
    if archive.exists():
        raise ValueError(f"Attempt archive already exists at {archive}")
    publish_new_object(archive, record)


def _next_raw_attempt_path(output: Path, task_id: str, min_attempt: int = 1) -> tuple[int, Path]:
    """Allocate the next unused raw attempt file path for task_id."""

    attempt = min_attempt
    while True:
        candidate = output / "raw_results" / task_id / f"attempt_{attempt}.json"
        if not candidate.exists() and not candidate.with_suffix(".fault.log").exists():
            return attempt, candidate
        attempt += 1


def run_tasks(
    tasks: tuple[ExperimentTask, ...],
    output: Path,
    workers: int,
    *,
    retry_worker_failures: bool = False,
    repository_root: Path,
    timeout_scale: float = 1.0,
) -> int:
    """Acquire batch supervision handle and execute all pending planning tasks."""

    return TaskScheduler(repository_root, workers, timeout_scale).run(tasks, output, retry_worker_failures)


@dataclass(frozen=True)
class TaskScheduler:
    """Supervise planning workers under a single resource policy."""

    repository_root: Path
    workers: int
    timeout_scale: float = 1.0

    def run(self, tasks: tuple[ExperimentTask,...], output: Path, retry_worker_failures: bool = False) -> int:
        workers, timeout_scale, repository_root = self.workers, self.timeout_scale, self.repository_root
        validate_workers(workers)
        if retry_worker_failures:
            raise ValueError("Automatic retry of native worker crashes is disabled; inspect fault logs.")
        if not math.isfinite(timeout_scale) or timeout_scale <= 0.0:
            raise ValueError("timeout_scale must be finite and positive.")
        try:
            resource_job = WindowsResourceJob()
        except ResourceLimitError as error:
            print(f"Batch aborted before start: {error}", file=sys.stderr, flush=True)
            return 1
        with resource_job:
            return _run_tasks_with_job(
                tasks, output, workers, resource_job, repository_root=repository_root, timeout_scale=timeout_scale
            )


def _run_tasks_with_job(
    tasks: tuple[ExperimentTask, ...],
    output: Path,
    workers: int,
    resource_job: WindowsResourceJob,
    *,
    repository_root: Path,
    timeout_scale: float = 1.0,
) -> int:
    """Manage task queuing, resumption, memory admission, and supervisor timeouts."""

    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        "hardware": hardware_manifest(workers),
        "tasks": [_task_configuration(task) for task in tasks],
    }
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        existing = read_object(manifest_path)
        if existing["tasks"] != manifest["tasks"]:
            raise ValueError("Existing output directory has different task definitions.")
        previous_hardware = cast(dict[str, object], existing["hardware"])
        current_hardware = cast(dict[str, object], manifest["hardware"])
        for name in HOST_IDENTITY_FIELDS:
            if previous_hardware.get(name) != current_hardware[name]:
                raise ValueError(
                    f"Host resource field {name!r} changed across runs; use a clean output directory."
                )
        if any(has_large_support(task) for task in tasks):
            for name in (
                "large_support_max_active",
                "large_support_memory_limit_bytes",
                "large_support_stddev_threshold_m",
            ):
                if previous_hardware.get(name) != current_hardware.get(name):
                    raise ValueError(
                        f"Large-support setting {name!r} changed; use a clean output directory."
                    )
    else:
        write_object(manifest_path, manifest)

    pending: deque[ExperimentTask] = deque()
    resumed_guard_stopped: set[str] = set()
    records: dict[str, str] = {}
    for task in tasks:
        path = output / "tasks" / f"{task.task_id}.json"
        if path.exists():
            record = read_object(path)
            if record.get("task") != _task_configuration(task):
                raise ValueError(f"Saved task configuration mismatch at {path}")
            status = str(record.get("execution_status"))
            if status == "guard_stopped":
                resumed_guard_stopped.add(task.task_id)
                pending.append(task)
            else:
                records[task.task_id] = status
        else:
            pending.append(task)

    active: dict[str, ActiveAttempt] = {}
    memory_replays: deque[ExperimentTask] = deque()
    unresolved_memory_errors: set[str] = set()
    unpublished_task_ids: set[str] = set()
    memory_error_events = 0
    maximum_active = 0
    memory_admission_waits = 0
    cpu_admission_waits = 0
    dispatch_interval_waits = 0
    last_dispatch = -math.inf
    last_cpu_sample = -math.inf
    system_cpu_percent = 0.0
    allowed_cpu_pool_percent = 0.0
    allowed_cpus: tuple[int, ...] = ()
    last_print = 0.0
    stop_statuses = {"error", "worker_failed", "external_memory_limit", "external_timeout", "guard_stopped"}
    blocking_prior = {"error", "worker_failed", "external_memory_limit", "external_timeout", "memory_error"}
    stop_reason = (
        "Prior unresolved failure present; inspect output directory before resuming."
        if set(records.values()) & blocking_prior
        else None
    )

    def finalize_attempt(task_id: str, item: ActiveAttempt, terminal: dict[str, object] | None) -> None:
        """Publish a terminal attempt and account for memory replays."""
        record = parent_attempt_record(item, output, terminal)
        record["observed_active_workers_at_return"] = len(active)
        status = str(record.get("execution_status"))
        if status == "memory_error":
            archive_memory_attempt(output, item, record)
        task_dest = output / "tasks" / f"{task_id}.json"
        if status != "memory_error" or item.attempt_number >= 2:
            if task_id in resumed_guard_stopped and task_dest.exists():
                write_object(task_dest, record)
            else:
                publish_new_object(task_dest, record)
        unpublished_task_ids.discard(task_id)
        records[task_id] = status

    try:
        allowed_cpus = allowed_cpu_ids()
        cpu_load_percent(allowed_cpus)
        while (pending or active or memory_replays) and stop_reason is None:
            check_host_headroom()
            now = time.perf_counter()
            if now - last_cpu_sample >= 1.0:
                system_cpu_percent, allowed_cpu_pool_percent = cpu_load_percent(allowed_cpus)
                last_cpu_sample = now

            while (pending or memory_replays) and len(active) < workers:
                if (memory_replays and active) or any(item.serial_memory_replay for item in active.values()):
                    break
                if any(not item.process.is_alive() for item in active.values()):
                    break
                if allowed_cpu_pool_percent >= DEFAULT_POLICY.cpu_dispatch_target_percent:
                    cpu_admission_waits += 1
                    break
                if time.perf_counter() - last_dispatch < DEFAULT_POLICY.dispatch_interval_s:
                    dispatch_interval_waits += 1
                    break
                headroom = check_host_headroom()
                replay = bool(memory_replays)
                task = take_eligible_task(
                    memory_replays if replay else pending,
                    active,
                    headroom=headroom,
                )
                if task is None:
                    memory_admission_waits += 1
                    break
                task_limit = task_memory_limit(task)
                attempt_num, path = _next_raw_attempt_path(
                    output, task.task_id, min_attempt=2 if replay else 1
                )
                path.parent.mkdir(parents=True, exist_ok=True)
                if replay and task.task_id in records:
                    records.pop(task.task_id)
                start_signal = mp.get_context("spawn").Event()
                solver_start_clock = new_solver_start_clock()
                process = mp.get_context("spawn").Process(
                    target=guarded_worker,
                    args=(
                        task,
                        path,
                        PathResolver(repository_root).certificate_path(),
                        start_signal,
                        solver_start_clock,
                        timeout_scale, repository_root,
                    ),
                )
                process.start()
                active[task.task_id] = ActiveAttempt(
                    task,
                    process,
                    path,
                    time.perf_counter(),
                    process_memory_bytes=task_limit,
                    attempt_number=attempt_num,
                    dispatched_active_workers=len(active) + 1,
                    serial_memory_replay=replay,
                    solver_start_clock=solver_start_clock,
                )
                if process.pid is None:
                    raise ResourceLimitError("Spawned worker has no PID.")
                resource_job.assign(process.pid, process_memory_bytes=task_limit)
                start_signal.set()
                last_dispatch = time.perf_counter()
                maximum_active = max(maximum_active, len(active))

            for task_id, item in tuple(active.items()):
                solver_start = solver_watchdog_start(item)
                elapsed = time.perf_counter() - solver_start
                observed_rss = 0
                if item.process.pid is not None:
                    try:
                        memory = psutil.Process(item.process.pid).memory_info()
                        rss, _, peak_rss, _ = _memory_info_fields(memory)
                        observed_rss = max(rss, peak_rss)
                    except psutil.NoSuchProcess:
                        observed_rss = 0
                item.sampled_peak_rss_bytes = max(item.sampled_peak_rss_bytes, observed_rss)
                terminal: dict[str, object] | None = None
                if not item.process.is_alive():
                    item.process.join(timeout=5.0)
                elif DEFAULT_POLICY.enforce_memory_limits and observed_rss >= item.process_memory_bytes:
                    item.process.terminate()
                    item.process.join(timeout=5.0)
                    terminal = {
                        "task": _task_configuration(item.task),
                        "execution_status": "external_memory_limit",
                        "observed_rss_bytes": observed_rss,
                        "memory_limit_bytes": item.process_memory_bytes,
                        "note": "Terminated at process memory guard limit.",
                    }
                elif elapsed > item.task.case.timeout_s * timeout_scale + EXTERNAL_TIMEOUT_GRACE_S:
                    item.process.terminate()
                    item.process.join(timeout=5.0)
                    terminal = {
                        "task": _task_configuration(item.task),
                        "execution_status": "external_timeout",
                        "elapsed_since_solver_ready_s": elapsed,
                        "note": f"Terminated after {EXTERNAL_TIMEOUT_GRACE_S:g} s post-deadline grace.",
                    }
                else:
                    continue

                if item.process.is_alive():
                    raise ResourceLimitError("Terminated worker failed to exit; halting batch.")
                item.finalization_started = True
                unpublished_task_ids.add(task_id)
                finalize_attempt(task_id,item,terminal)
                if item.process.pid is not None:
                    resource_job.release(item.process.pid)
                del active[task_id]
                if records[task_id] == "memory_error":
                    memory_error_events += 1
                    if item.attempt_number == 1:
                        memory_replays.append(item.task)
                        print(f"{task_id} hit MemoryError; queued for serial replay.", flush=True)
                    else:
                        unresolved_memory_errors.add(task_id)
                        print(f"{task_id} failed serial replay; recorded unresolved.", flush=True)
                elif records[task_id] in stop_statuses:
                    stop_reason = f"{task_id} exited with {records[task_id]}; halting queue."

            if time.perf_counter() - last_print > 10.0:
                write_object(output / "progress.json", {
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "total": len(tasks),
                    "finished": len(records),
                    "active": len(active),
                    "pending": len(pending),
                    "execution_status_counts": dict(Counter(records.values())),
                    "active_task_ids": list(active),
                    "maximum_active": maximum_active,
                    "memory_admission_waits": memory_admission_waits,
                    "cpu_admission_waits": cpu_admission_waits,
                    "dispatch_interval_waits": dispatch_interval_waits,
                    "memory_error_events": memory_error_events,
                    "memory_replay_pending_task_ids": [task.task_id for task in memory_replays],
                    "unresolved_memory_error_task_ids": sorted(unresolved_memory_errors),
                    "memory_recovery_state": (
                        "replaying"
                        if any(item.serial_memory_replay for item in active.values())
                        else "draining"
                        if memory_replays
                        else "normal"
                    ),
                    "system_cpu_percent": system_cpu_percent,
                    "allowed_cpu_pool_percent": allowed_cpu_pool_percent,
                    "allowed_cpu_ids": list(allowed_cpus),
                    "resource_policy": resource_manifest(),
                })
                print(
                    f"Progress {len(records)}/{len(tasks)} completed, "
                    f"{len(active)} active, {len(pending)} pending.",
                    flush=True,
                )
                last_print = time.perf_counter()
            time.sleep(0.2)
    except (ResourceLimitError, OSError) as error:
        stop_reason = f"Resource guard stopped queue: {error}"
        write_object(output / "resource_stop.json", {
            "reason": stop_reason,
            "traceback": traceback.format_exc(),
            "resource_policy": resource_manifest(),
        })
    except KeyboardInterrupt:
        stop_reason = "Interrupted by user; terminating active workers."
    finally:
        for task_id, item in active.items():
            stopped_by_guard = item.process.is_alive()
            if stopped_by_guard:
                item.process.terminate()
            item.process.join(timeout=5.0)
            if item.process.is_alive():
                item.process.kill()
                item.process.join(timeout=5.0)
            if item.finalization_started:
                continue
            item.finalization_started = True
            unpublished_task_ids.add(task_id)
            terminal = (
                {
                    "task": _task_configuration(item.task),
                    "execution_status": "guard_stopped",
                    "reason": stop_reason,
                    "exit_code": item.process.exitcode,
                }
                if stopped_by_guard
                else None
            )
            try:
                finalize_attempt(task_id,item,terminal)
            except (ResourceLimitError, OSError) as error:
                write_object(output / f"cleanup_failure_{task_id}.json", {
                    "task_id": task_id,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                    "raw_result_path": _portable_subpath(item.result_path, output),
                })
                if stop_reason is None:
                    stop_reason = f"Cleanup failure on exit: {error}"
        active.clear()

    counts = Counter(records.values())
    all_normal = (
        stop_reason is None
        and not pending
        and not memory_replays
        and set(counts) <= {"completed"}
    )
    write_object(output / "progress.json", {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total": len(tasks),
        "finished": len(records),
        "active": 0,
        "pending": len(pending),
        "execution_status_counts": dict(counts),
        "queue_finished": not pending and not memory_replays and stop_reason is None,
        "stopped": stop_reason is not None,
        "stop_reason": stop_reason,
        "maximum_active": maximum_active,
        "memory_admission_waits": memory_admission_waits,
        "cpu_admission_waits": cpu_admission_waits,
        "dispatch_interval_waits": dispatch_interval_waits,
        "memory_error_events": memory_error_events,
        "memory_replay_pending_task_ids": [task.task_id for task in memory_replays],
        "unpublished_task_ids": sorted(unpublished_task_ids),
        "unresolved_memory_error_task_ids": sorted(unresolved_memory_errors),
        "memory_recovery_state": "unresolved" if unresolved_memory_errors else "normal",
        "system_cpu_percent": system_cpu_percent,
        "allowed_cpu_pool_percent": allowed_cpu_pool_percent,
        "allowed_cpu_ids": list(allowed_cpus),
        "resource_policy": resource_manifest(),
        "all_executions_normal": all_normal,
    })
    if stop_reason is not None:
        print(stop_reason, flush=True)
    return 0 if all_normal else 1



SharedStartClock=SolverStartClock

ActiveTask=ActiveAttempt
