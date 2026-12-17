"""Check the run lock, single publication and deadline classification."""
from pathlib import Path

import pytest

from p3da.runtime.jsonio import publish_json_once, read_json_object
from p3da.runtime.locking import exclusive_run_lock
from p3da.verification.fingerprints import is_deadline_boundary_drift


def test_publication_cannot_replace_an_existing_result(tmp_path: Path) -> None:
    target = tmp_path / "result.json"
    publish_json_once(target, {"attempt": 1})
    with pytest.raises(FileExistsError):
        publish_json_once(target, {"attempt": 2})
    assert read_json_object(target) == {"attempt": 1}


def test_run_lock_records_owner_before_rejecting_nonempty_directory(tmp_path: Path) -> None:
    (tmp_path / "unrelated.txt").touch()
    with pytest.raises(ValueError, match="non-empty"), exclusive_run_lock(tmp_path):
        pytest.fail("Unexpected lock acquisition")
    owner, timestamp = (tmp_path / ".run.lock").read_text().split()
    assert int(owner) > 0 and timestamp.endswith("+00:00")


def test_early_timeout_is_not_deadline_drift() -> None:
    old = {"task_hash": "a", "seed": "8", "timeout": "0", "solver_s": "15"}
    now = dict(old, timeout="1", solver_s="20", timeout_s="100")
    assert not is_deadline_boundary_drift(now, old, ["timeout"])
    now["solver_s"]="95"
    assert is_deadline_boundary_drift(now, old, ["timeout"])
