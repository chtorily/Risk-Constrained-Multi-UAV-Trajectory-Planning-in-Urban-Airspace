"""Check semantic suite names and their original aliases."""
import json
from p3da.benchmarks.suites import ALIASES, SUITES, task_matches_suite
from p3da.runtime.paths import PathResolver


def test_declared_suite_sizes(path_resolver: PathResolver) -> None:
    batches = {
        batch: json.loads(path_resolver.task_manifest(batch).read_bytes())
        for batch in SUITES["full"].batches
    }
    for name, suite in SUITES.items():
        if name in ALIASES:
            assert SUITES[ALIASES[name]] is suite
        selected = sum(
            task_matches_suite(name, batch, task)
            for batch in suite.batches
            for task in batches[batch]
        )
        assert selected == suite.count, name
