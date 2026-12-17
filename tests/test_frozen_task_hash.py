"""Compare every frozen task with the historical wire representation."""

import csv
import json

import pytest

from conftest import MANUSCRIPT_BENCHMARK_TASKS
from p3da.runtime.paths import PathResolver
from p3da.verification.fingerprints import digest


def test_all_task_hashes(path_resolver: PathResolver) -> None:
    """Match batch and task IDs, detect duplicates and verify each unique input."""
    with path_resolver.fingerprints_path().open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(row["batch"], row["task"]): row["task_hash"] for row in rows}
    assert len(rows) == len(expected) == MANUSCRIPT_BENCHMARK_TASKS
    inputs: set[str] = set()
    for batch in ("base", "cbs", "diagonal", "deposit", "ira"):
        for task in json.loads(path_resolver.task_manifest(batch).read_bytes()):
            assert digest(task) == expected.pop((batch, task["task_id"]))
            for field in ("map_path", "scenario_path"):
                inputs.add(task["case"][field])
    assert not expected
    for key in inputs:
        path = path_resolver.resolve(key, verify=True)
        assert path_resolver.resolve(path_resolver.portable_relpath(path)) == path


@pytest.mark.parametrize("key", ["../outside", "data/../data/experiment_design/task_manifests/main_benchmark_tasks.json"])
def test_traversal(path_resolver: PathResolver, key: str) -> None:
    """Reject parent components even if they reenter the repository."""
    with pytest.raises(ValueError):
        path_resolver.resolve(key)
