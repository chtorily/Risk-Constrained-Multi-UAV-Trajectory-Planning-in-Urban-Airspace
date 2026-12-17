"""Tests for append-only sampling progress events, legacy reads, and explicit I/O failure propagation."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from multiprocessing.synchronize import Event as StartEvent
import os
from pathlib import Path
import sys
from types import TracebackType
from typing import Callable, Iterator, cast

import pytest



from p3da.analysis.separation_sampling import analyze_sampling 
from p3da.benchmarks.separation_sampling import ERROR_PROCESSES 
import p3da.runtime.jsonio as runner 
import p3da.benchmarks.separation_sampling_runner as sampler 
import p3da.runtime.progress as progress 


class _FakeProcess:
    pid: int | None
    exitcode: int | None
    started: bool
    terminated: bool
    killed: bool
    closed: bool
    finished: bool
    join_timeouts: list[float | None]
    job: sampler.SamplingJob
    output: Path
    start_event: StartEvent
    status: str

    def __init__(
        self,
        *,
        target: Callable[[sampler.SamplingJob, Path, StartEvent, Path | None], None],
        args: tuple[sampler.SamplingJob, Path, StartEvent, Path | None],
        status: str = "completed",
    ) -> None:
        self.job, self.output, self.start_event, self.repository_root = args
        assert target is sampler.sampling_worker
        self.pid = 12345
        self.exitcode = None
        self.started = False
        self.terminated = False
        self.killed = False
        self.closed = False
        self.finished = False
        self.join_timeouts = []
        self.status = status

    def start(self) -> None:
        assert not self.start_event.is_set()
        self.started = True

    def is_alive(self) -> bool:
        return self.started and not self.finished and not self.terminated

    def finish(self) -> None:
        self.finished = True
        self.exitcode = 3221225477 if self.status == "native_failure" else 0

    def join(self, timeout: float | None = None) -> None:
        if not self.finished:
            assert timeout == 5
            self.join_timeouts.append(timeout)
            return
        self.join_timeouts.append(timeout)
        if self.start_event.is_set() and self.status != "native_failure":
            path = self.output / "groups" / f"{self.job.group_id}.json"
            if not path.exists():
                sampler.write_object(
                    path,
                    {
                        "group_id": self.job.group_id,
                        "samples_per_error_process": self.job.samples,
                        "execution_status": self.status,
                        "sampled_separation": [],
                        "error_type": "TestError" if self.status == "error" else None,
                        "error_message": "Simulated test error" if self.status == "error" else None,
                    },
                )

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.terminated = True

    def close(self) -> None:
        self.closed = True


class _FakeJob:
    def __init__(self, processes: list[_FakeProcess]) -> None:
        self.processes = processes
        self.assigned: list[int] = []
        self.released: list[int] = []
        self.entered = False
        self.closed = False

    def __enter__(self) -> _FakeJob:
        self.entered = True
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.closed = True

    def assign(self, pid: int) -> None:
        process = self.processes[-1]
        assert process.started and not process.start_event.is_set()
        self.assigned.append(pid)

    def release(self, pid: int) -> None:
        self.released.append(pid)


@dataclass
class _ParallelSimulation:
    output: Path
    processes: list[_FakeProcess]
    resource_job: _FakeJob
    live_counts: list[int]


def _simulate_batch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    count: int,
) -> _ParallelSimulation:
    jobs = tuple(
        sampler.SamplingJob(f"group-{index}", tmp_path / "unused.json", (f"task-{index}",), 2)
        for index in range(count)
    )
    processes: list[_FakeProcess] = []
    live_counts: list[int] = []
    resource_job = _FakeJob(processes)
    assigned = resource_job.assign

    def build_jobs(
        input_path: Path,
        *,
        samples: int,
        max_agents: int,
        maximum_tasks: int | None = None,
    ) -> tuple[tuple[sampler.SamplingJob, ...], list[dict[str, object]]]:
        assert resource_job.entered
        return jobs, [{"sampling_eligibility": "all_paths_returned"} for _ in jobs]

    def make_process(
        *,
        target: Callable[[sampler.SamplingJob, Path, StartEvent, Path | None], None],
        args: tuple[sampler.SamplingJob, Path, StartEvent, Path | None],
    ) -> _FakeProcess:
        process = _FakeProcess(target=target, args=args)
        process.pid = 10000 + len(processes)
        processes.append(process)
        return process

    def assign(pid: int) -> None:
        assigned(pid)
        live_counts.append(sum(process.is_alive() for process in processes))

    def tick(seconds: float) -> None:
        assert seconds == 0.2
        next(process for process in reversed(processes) if process.is_alive()).finish()

    monkeypatch.setattr(sampler, "build_jobs", build_jobs)
    monkeypatch.setattr(sampler, "Process", make_process)
    monkeypatch.setattr(sampler, "WindowsResourceJob", lambda: resource_job)
    monkeypatch.setattr(sampler, "check_host_headroom", lambda: None)
    monkeypatch.setattr(resource_job, "assign", assign)
    monkeypatch.setattr(sampler.time, "sleep", tick)
    return _ParallelSimulation(tmp_path / "sampling", processes, resource_job, live_counts)


def _write_json(path: Path, value: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def test_legacy_plain_progress_is_rejected_without_mutation(tmp_path: Path) -> None:
    state: dict[str, object] = {
        "sampled_trajectory_groups": 537,
        "stopped": True,
        "reason": "Preserve PermissionError detail",
    }
    path = tmp_path / "sampling_progress.json"
    runner.write_object(path, state)
    original = path.read_bytes()
    with pytest.raises(ValueError):
        progress.read_sampling_progress(tmp_path)
    assert path.read_bytes() == original
    with pytest.raises(ValueError, match="fresh resume directory"):
        progress.SamplingProgressWriter(tmp_path)
    assert path.read_bytes() == original and not (tmp_path / "progress_events").exists()


def test_events_are_monotonic_immutable_and_temporary_files_are_not_states(tmp_path: Path) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1, "active": 10})
    declaration = tmp_path / "sampling_progress.json"
    first = tmp_path / "progress_events/progress_00000001.json"
    declaration_bytes, first_bytes = declaration.read_bytes(), first.read_bytes()
    writer.publish({"sampled_trajectory_groups": 2, "active": 9})
    (tmp_path / "progress_events/progress_99999999.json.tmp").write_text("partial", encoding="utf-8")
    assert progress.read_sampling_progress(tmp_path) == {
        "sampled_trajectory_groups": 2,
        "active": 9,
        "event_index": 2,
    }
    assert declaration.read_bytes() == declaration_bytes and first.read_bytes() == first_bytes
    resumed = progress.SamplingProgressWriter(tmp_path)
    resumed.publish({"sampled_trajectory_groups": 3, "active": 0})
    assert progress.read_sampling_progress(tmp_path)["event_index"] == 3
    assert declaration.read_bytes() == declaration_bytes


@pytest.mark.parametrize("defect", ("invalid_json", "wrong_index", "bool_index"))
def test_latest_formal_event_errors_do_not_fall_back(tmp_path: Path, defect: str) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1})
    latest = tmp_path / "progress_events/progress_00000002.json"
    if defect == "invalid_json":
        latest.write_text("{", encoding="utf-8")
    else:
        runner.publish_new_object(latest, {"event_index": True if defect == "bool_index" else 7})
    with pytest.raises((json.JSONDecodeError, ValueError)):
        progress.read_sampling_progress(tmp_path)


def test_latest_event_permission_error_is_not_retried_or_hidden(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1})
    writer.publish({"sampled_trajectory_groups": 2})
    read = progress.read_object
    attempts: list[Path] = []

    def deny_latest(path: Path) -> dict[str, object]:
        attempts.append(path)
        if path.name == "progress_00000002.json":
            raise PermissionError("Simulated error: denied reading latest event")
        return read(path)

    monkeypatch.setattr(progress, "read_object", deny_latest)
    with pytest.raises(PermissionError, match="denied reading latest event"):
        progress.read_sampling_progress(tmp_path)
    assert attempts == [
        tmp_path / "sampling_progress.json",
        tmp_path / "progress_events/progress_00000002.json",
    ]


def test_event_directory_permission_error_never_falls_back_to_initial_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1})
    iterate = Path.iterdir
    attempts: list[Path] = []

    def deny_directory(path: Path) -> Iterator[Path]:
        if path == tmp_path / "progress_events":
            attempts.append(path)
            raise PermissionError("Simulated error: cannot list event directory")
        return iterate(path)

    monkeypatch.setattr(Path, "iterdir", deny_directory)
    with pytest.raises(PermissionError, match="cannot list event directory"):
        progress.read_sampling_progress(tmp_path)
    assert attempts == [tmp_path / "progress_events"]


def test_event_publication_failure_preserves_original_and_forbids_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1})
    publication = progress.publish_new_object
    attempts: list[Path] = []
    failure = PermissionError("Simulated error: publish denied")

    def fail_second(path: Path, state: dict[str, object]) -> None:
        attempts.append(path)
        if path.name == "progress_00000002.json":
            raise failure
        publication(path, state)

    monkeypatch.setattr(progress, "publish_new_object", fail_second)
    with pytest.raises(PermissionError) as first:
        writer.publish({"sampled_trajectory_groups": 2})
    assert first.value is failure
    with pytest.raises(RuntimeError, match="halted") as second:
        writer.publish({"sampled_trajectory_groups": 3})
    assert second.value.__cause__ is failure
    assert attempts == [tmp_path / "progress_events/progress_00000002.json"]
    assert progress.read_sampling_progress(tmp_path)["sampled_trajectory_groups"] == 1


@contextmanager
def _windows_read_handle_without_delete_share(path: Path) -> Iterator[None]:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    create.restype = wintypes.HANDLE
    close = kernel.CloseHandle
    close.argtypes, close.restype = (wintypes.HANDLE,), wintypes.BOOL
    handle = create(str(path), 0x80000000, 0x1, None, 3, 0x80, None)
    assert handle != wintypes.HANDLE(-1).value
    try:
        yield
    finally:
        assert close(handle)


def test_read_locks_block_old_replace_but_allow_first_publish_of_new_event(tmp_path: Path) -> None:
    writer = progress.SamplingProgressWriter(tmp_path)
    writer.publish({"sampled_trajectory_groups": 1})
    declaration = tmp_path / "sampling_progress.json"
    first = tmp_path / "progress_events/progress_00000001.json"
    declaration_bytes, first_bytes = declaration.read_bytes(), first.read_bytes()
    if sys.platform == "win32":
        with _windows_read_handle_without_delete_share(declaration), _windows_read_handle_without_delete_share(first):
            with pytest.raises(PermissionError):
                runner.write_object(declaration, {"overwrite": True})
            with pytest.raises(PermissionError):
                runner.write_object(first, {"overwrite": True})
            writer.publish({"sampled_trajectory_groups": 2})
            assert progress.read_sampling_progress(tmp_path)["sampled_trajectory_groups"] == 2
    else:
        writer.publish({"sampled_trajectory_groups": 2})
        assert progress.read_sampling_progress(tmp_path)["sampled_trajectory_groups"] == 2
    assert declaration.read_bytes() == declaration_bytes and first.read_bytes() == first_bytes


def test_ten_workers_have_only_parent_event_publication_and_unique_sequences(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    simulation = _simulate_batch(tmp_path, monkeypatch, count=13)
    publish = progress.publish_new_object
    publications: list[tuple[Path, int]] = []

    def observe(path: Path, state: dict[str, object]) -> None:
        publications.append((path, os.getpid()))
        publish(path, state)

    monkeypatch.setattr(progress, "publish_new_object", observe)
    assert sampler.run_sampling(tmp_path, simulation.output, samples=2, workers=10, max_agents=20) == 0
    assert max(simulation.live_counts) == 10
    assert all(pid == os.getpid() for _, pid in publications)
    event_paths = [path for path, _ in publications if path.parent.name == "progress_events"]
    assert len(event_paths) == len(set(event_paths))
    assert [path.name for path in event_paths] == [
        f"progress_{index:08d}.json" for index in range(1, len(event_paths) + 1)
    ]
    assert sum(path.name == "sampling_progress.json" for path, _ in publications) == 1


def test_telemetry_failure_at_ten_active_drains_all_healthy_without_second_publish(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    simulation = _simulate_batch(tmp_path, monkeypatch, count=13)
    publish = progress.publish_new_object
    attempts: list[Path] = []

    def deny_at_ten_active(path: Path, state: dict[str, object]) -> None:
        attempts.append(path)
        if state.get("active") == 10:
            raise PermissionError("Simulated telemetry permission error")
        publish(path, state)

    monkeypatch.setattr(progress, "publish_new_object", deny_at_ten_active)
    assert sampler.run_sampling(tmp_path, simulation.output, samples=2, workers=10, max_agents=20) == 1
    assert len(simulation.processes) == 10
    assert all(
        process.finished and process.closed and not process.terminated and not process.killed
        for process in simulation.processes
    )
    assert simulation.resource_job.closed
    results = [sampler.read_object(path) for path in (simulation.output / "groups").glob("*.json")]
    assert len(results) == 10 and all(result["execution_status"] == "completed" for result in results)
    assert sum(path.name == "progress_00000011.json" for path in attempts) == 1
    assert len(attempts) == 12
    stale = progress.read_sampling_progress(simulation.output)
    assert stale["active"] == 9 and stale["failed_groups"] == []
    error = capsys.readouterr().err
    assert (
        "Traceback" in error
        and "PermissionError" in error
        and "Simulated telemetry permission error" in error
    )


def test_analysis_uses_latest_event_for_current_protocol(tmp_path: Path) -> None:
    case: dict[str, object] = {
        "case_id": "full",
        "suite": "buffer",
        "agent_count": 2,
        "method": "full_p3da",
        "map_path": "fixed_map.json",
        "scenario_path": "fixed_scenarios.json",
        "timeout_s": 180.0,
        "horizon_step": 2,
        "stddevs_m": [3.0, 7.0],
        "repair_attempts": 0,
        "buffer_m": 30.0,
        "allocation_mode": "uniform",
        "policy": None,
    }
    task: dict[str, object] = {
        "task_id": "task",
        "case": case,
        "scenario_index": 0,
        "case_aliases": [],
    }
    record: dict[str, object] = {
        "task": task,
        "execution_status": "completed",
        "total_runtime_s": 1.0,
        "result": {
            "scenario_id": "scene-0",
            "seed": 42,
            "status": "solved",
            "planned_agents": 2,
            "scene_complete": True,
            "risk_qualified_complete": True,
            "timed_out": False,
            "failure_codes": [],
            "path_evidence": [
                {"agent_id": "b", "voxels": [[0, 1, 0], [1, 1, 0]]},
                {"agent_id": "a", "voxels": [[0, 0, 0], [1, 0, 0]]},
            ],
        },
        "stddevs_by_agent_m": {"b": [7.0, 7.0, 7.0], "a": [3.0, 3.0, 3.0]},
    }
    group: dict[str, object] = {
        "group_id": "group",
        "source_task_ids": ["task"],
        "execution_status": "completed",
        "samples_per_error_process": 2000,
        "sampled_separation": [
            {
                "error_process": process,
                "samples": 2000,
                "agents": 2,
                "checkpoints": 5,
                "any_violation_events": 0,
                "event_rate": 0.0,
            }
            for process in ERROR_PROCESSES
        ],
    }
    planning = tmp_path / "planning"
    sampling = tmp_path / "sampling"
    _write_json(planning / "manifest.json", {"tasks": [task]})
    _write_json(planning / "tasks/task.json", record)
    _write_json(
        sampling / "coverage.json",
        {"tasks": [{"task_id": "task"}], "active_group_ids": ["group"]},
    )
    _write_json(sampling / "sampling_configuration.json", {"samples_per_error_process": 2000})
    _write_json(sampling / "groups/group.json", group)
    writer = progress.SamplingProgressWriter(sampling)
    writer.publish(
        {
            "formal_planning_coverage_complete": False,
            "all_current_eligible_trajectories_sampled": False,
        }
    )
    writer.publish(
        {
            "formal_planning_coverage_complete": True,
            "all_current_eligible_trajectories_sampled": True,
        }
    )
    analysis = analyze_sampling(planning, sampling)
    assert analysis["analysis_status"] == "complete"
    assert cast(dict[str, object], analysis["coverage"])["event_index"] == 2
