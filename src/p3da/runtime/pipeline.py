"""Staged experiment coordinator: source freezing, planning, analysis, and sampling."""

from __future__ import annotations
from datetime import datetime
from datetime import timezone
import os
from pathlib import Path
import subprocess
import sys
import time
from p3da.runtime.resources import ResourceLimitError
from p3da.runtime.resources import check_host_headroom
from p3da.runtime.jsonio import read_object
from p3da.runtime.jsonio import write_object




def phase(output: Path, stage: str, state: str, details: dict[str, object]) -> None:
    """Publish pipeline stage status to pipeline_status.json without hiding incomplete work."""
    write_object(
        output / "pipeline_status.json",
        {
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
            "stage": stage,
            "state": state,
            **details,
        },
    )
    print(f"Pipeline stage={stage} state={state}.", flush=True)


def command(output: Path, stage: str, arguments: list[str], cwd: Path) -> int:
    """Execute one stage script in a child Python process under headroom monitoring."""
    log_path = output / f"{stage}.log"
    environment = dict(os.environ)
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONPATH"] = str(cwd / "src")
    creationflags = (
        subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        if os.name == "nt"
        else 0
    )
    with log_path.open("ab") as stream:
        child = subprocess.Popen(
            [sys.executable, "-B", *arguments],
            cwd=cwd,
            env=environment,
            stdout=stream,
            stderr=stream,
            creationflags=creationflags,
        )
        phase(
            output,
            stage,
            "running",
            {"pid": child.pid, "log": log_path.name, "arguments": arguments},
        )
        try:
            while child.poll() is None:
                check_host_headroom()
                time.sleep(0.5)
            code = child.wait(timeout=5.0)
        except (ResourceLimitError, KeyboardInterrupt) as error:
            child.terminate()
            try:
                child.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5.0)
            phase(
                output,
                stage,
                "stopped",
                {"reason": str(error), "exit_code": child.returncode},
            )
            return 1
    phase(output, stage, "finished" if code == 0 else "returned_nonzero", {"exit_code": code})
    return code


def wait_upstream(path: Path, output: Path) -> None:
    """Wait until an upstream batch writes progress.json with queue_finished=True."""
    started = time.perf_counter()
    phase(output, "waiting_for_upstream", "waiting", {"upstream": path.name})
    while True:
        progress_path = path / "progress.json"
        if progress_path.exists() and read_object(progress_path).get("queue_finished") is True:
            return
        if time.perf_counter() - started >= 8 * 3600:
            raise TimeoutError("Upstream queue did not finish within the 8-hour wait window")
        time.sleep(10.0)


publish_stage_status=phase
run_stage_subprocess=command
wait_for_upstream_batch=wait_upstream
