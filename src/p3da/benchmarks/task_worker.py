"""Execute one benchmark task in an isolated process."""

from __future__ import annotations
from dataclasses import asdict
from datetime import datetime
from datetime import timezone
import faulthandler
from multiprocessing import Process
from multiprocessing import Value
from multiprocessing.synchronize import Event as StartEvent
from pathlib import Path
import random
from p3da.benchmarks.constants import HETEROGENEOUS_SIGMA_SEED_OFFSET, VERTICAL_BAND, DEFAULT_FLEET_RISK_BUDGET
import time
import traceback
from typing import Literal
from typing import Protocol
from typing import cast
import psutil
from p3da.runtime.paths import PathResolver
from p3da.probability import DiagonalGaussianModel
from p3da.probability import NumericalErrorCertificate
from p3da.benchmarks.queue_policy import QUEUE_SEED
from p3da.benchmarks.queue_policy import build_policy_scenarios
from p3da.benchmarks.queue_policy import extract_policy_outcomes
from p3da.benchmarks.queue_policy import summarize_policy_outcomes
from p3da.benchmarks.scenario_io import load_frozen_scenarios
from p3da.benchmarks.solver_dispatch import run_matrix_method
from p3da.benchmarks.scenarios import load_vertical_band
import multiprocessing as mp
from p3da.benchmarks.schema import ExperimentTask
from p3da.runtime.jsonio import publish_new_object
from p3da.benchmarks.schema import _task_configuration

class SharedStartClock(Protocol):
    """Shared double timestamp written by a worker once input setup finishes."""

    value: float


def new_solver_start_clock() -> SharedStartClock:
    """Allocate a fresh synchronized double timestamp for one task attempt."""

    return cast(SharedStartClock, mp.get_context("spawn").Value("d", 0.0))


def _memory_info_fields(memory: object) -> tuple[int, int, int, int]:
    """Extract (rss, private_commit, peak_rss, peak_commit) across Windows and POSIX."""

    rss = int(getattr(memory, "rss", 0))
    private_commit = int(getattr(memory, "private", rss))
    peak_rss = int(getattr(memory, "peak_wset", rss))
    peak_commit = int(getattr(memory, "peak_pagefile", getattr(memory, "vms", rss)))
    return rss, private_commit, peak_rss, peak_commit


def sigma_rng(seed: int) -> random.Random:
    """Return the heterogeneous uncertainty permutation stream."""
    return random.Random(seed + HETEROGENEOUS_SIGMA_SEED_OFFSET)


def execute_task(
    task: ExperimentTask,
    output: Path,
    certificate_path: Path,
    solver_start_clock: SharedStartClock,
    timeout_scale: float = 1.0,
    repository_root: Path | None = None,
) -> None:
    """Execute one frozen planning task inside an isolated subprocess."""

    started = time.perf_counter()
    payload: dict[str, object] = {
        "task": _task_configuration(task),
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    fault_path = output.with_suffix(".fault.log")
    output.parent.mkdir(parents=True, exist_ok=True)
    fault_stream = fault_path.open("w", encoding="utf-8")
    try:
        faulthandler.enable(file=fault_stream)
        try:
            case = task.case
            source = load_frozen_scenarios(PathResolver(repository_root).resolve(case.scenario_path))[task.scenario_index]
            grid, _ = load_vertical_band(PathResolver(repository_root).resolve(case.map_path), *VERTICAL_BAND)
            policy_scenario = None
            if case.policy is not None:
                conditions = build_policy_scenarios(
                    source,
                    experiment_seed=QUEUE_SEED,
                    agent_count=case.agent_count,
                )
                policy_scenario = next(cond for cond in conditions if cond.policy == case.policy)
                scenario = policy_scenario.scenario
            else:
                scenario = source
            certificate = NumericalErrorCertificate.from_validation_artifact(certificate_path)
            model = DiagonalGaussianModel((case.stddevs_m[0],) * 3, numerical_error_certificate=certificate)
            models_by_agent = None
            if len(case.stddevs_m) > 1:
                requests = source.requests[:case.agent_count]
                identifiers = sorted(request.agent_id for request in requests)
                sigmas = [case.stddevs_m[idx % len(case.stddevs_m)] for idx in range(len(identifiers))]
                sigma_rng(source.seed).shuffle(sigmas)
                models_by_agent = {
                    agent_id: DiagonalGaussianModel((sigma,) * 3, numerical_error_certificate=certificate)
                    for agent_id, sigma in zip(identifiers, sigmas)
                }
            payload["setup_runtime_s"] = time.perf_counter() - started
            solver_start_clock.value = time.perf_counter()
            payload["solver_started_at_monotonic_s"] = float(solver_start_clock.value)
            result = run_matrix_method(
                scenario,
                case.agent_count,
                case.method,
                grid,
                model,
                case.horizon_step,
                case.timeout_s * timeout_scale,
                DEFAULT_FLEET_RISK_BUDGET,
                p3da_priority_repair_attempts=case.repair_attempts,
                fixed_buffer_distance_m=case.buffer_m,
                models_by_agent=models_by_agent,
                allocation_mode=cast(Literal["uniform", "adaptive", "ira"], case.allocation_mode),
            )
            payload.update({
                "execution_status": "completed",
                "result": asdict(result),
                "stddevs_by_agent_m": {
                    request.agent_id: list(
                        model.stddev_m
                        if models_by_agent is None
                        else models_by_agent[request.agent_id].stddev_m
                    )
                    for request in scenario.requests[:case.agent_count]
                },
            })
            if policy_scenario is not None:
                outcomes = extract_policy_outcomes(policy_scenario, result, grid)
                payload["policy_outcomes"] = [asdict(outcome) for outcome in outcomes]
                payload["policy_summary"] = [
                    asdict(summary) for summary in summarize_policy_outcomes(outcomes)
                ]
        except Exception as error:
            payload.update({
                "execution_status": "memory_error" if isinstance(error, MemoryError) else "error",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            })
        _, _, peak_rss, peak_commit = _memory_info_fields(psutil.Process().memory_info())
        rss_only, priv_only, _, _ = _memory_info_fields(psutil.Process().memory_info())
        payload["worker_os_peak_rss_bytes"] = peak_rss
        payload["worker_final_rss_bytes"] = rss_only
        payload["worker_os_peak_commit_bytes"] = peak_commit
        payload["worker_final_private_commit_bytes"] = priv_only
        payload["total_runtime_s"] = time.perf_counter() - started
        publish_new_object(output, payload)
    finally:
        faulthandler.disable()
        fault_stream.close()


def run_guarded_task(
    task: ExperimentTask,
    output: Path,
    certificate_path: Path,
    start_signal: StartEvent,
    solver_start_clock: SharedStartClock,
    timeout_scale: float = 1.0,
    repository_root: Path | None = None,
) -> None:
    """Wait until the parent installs OS limits, then run worker."""

    start_signal.wait()
    execute_task(task, output, certificate_path, solver_start_clock, timeout_scale=timeout_scale, repository_root=repository_root)


worker=execute_task

guarded_worker = run_guarded_task

SolverStartClock=SharedStartClock
