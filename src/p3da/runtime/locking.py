"""Serialize writers to a run directory."""

from __future__ import annotations
from contextlib import contextmanager
import os
from pathlib import Path
from typing import Iterator

@contextmanager
def _directory_lock(lock_path: Path) -> Iterator[None]:
    """Acquire a non-blocking cross-platform advisory lock inside the output directory."""

    from datetime import datetime, timezone
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                handle.truncate(0)
                handle.write(f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}".encode())
                handle.flush()
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                handle.truncate(0)
                handle.write(f"{os.getpid()} {datetime.now(timezone.utc).isoformat()}".encode())
                handle.flush()
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_run_lock(directory: Path) -> Iterator[None]:
    """Acquire the run lock before inspecting the output directory."""
    with _directory_lock(directory / ".run.lock"):
        if any(path.name != ".run.lock" for path in directory.iterdir()) and not (directory / "selection.json").is_file():
            raise ValueError("Selected output directory is non-empty and lacks selection.json.")
        yield
