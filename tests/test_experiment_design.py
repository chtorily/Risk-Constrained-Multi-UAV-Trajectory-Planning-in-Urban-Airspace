"""Check the experiment index and compatibility with archived input keys."""

import pytest

from p3da.runtime.paths import PathResolver


def test_experiment_design_layout(path_resolver: PathResolver) -> None:
    """Require a unique registered file for each experiment input."""
    directory = path_resolver.root / "data" / "experiment_design"
    manifests = {
        name: path_resolver.task_manifest(name) for name in ("base", "cbs", "diagonal", "deposit", "ira")
    }
    protocols = {
        name: path_resolver.experiment_protocol(batch)
        for name, batch in (("comparison", "cbs"), ("deposit_plan", "deposit"), ("ira_plan", "ira"))
    }
    comparisons = path_resolver.primary_holm_comparisons()
    assert all(path.parent == directory / "task_manifests" for path in manifests.values())
    assert all(path.parent == directory / "protocols" for path in protocols.values())
    assert comparisons.parent == directory / "statistical_analysis"
    inputs = {**manifests, **protocols, "family": comparisons}
    assert len(set(inputs.values())) == 9
    assert set(directory.rglob("*.json")) == set(inputs.values())
    for key, path in inputs.items():
        assert path_resolver.study_file(key) == path
        assert path_resolver.resolve(f"data/study/{key}.json") == path
        assert path_resolver.resolve(path.relative_to(path_resolver.root)) == path


def test_protocol_cannot_be_loaded_as_tasks(path_resolver: PathResolver) -> None:
    with pytest.raises(ValueError, match="Unknown benchmark batch"):
        path_resolver.task_manifest("comparison")
    with pytest.raises(ValueError, match="No experiment protocol"):
        path_resolver.experiment_protocol("base")
