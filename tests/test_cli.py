"""Input verification must leave process affinity unchanged."""
from pathlib import Path
from unittest.mock import patch

import pytest

from p3da.cli.main import main


@pytest.mark.parametrize("command", ["verify-inputs", "check"])
def test_verification_does_not_pin_cpus(command: str) -> None:
    with patch("p3da.runtime.cpu_affinity.pin_current_process") as pin:
        assert main([command, "--suite", "smoke"]) == 0
        pin.assert_not_called()

def test_full_pipeline_analyzes_ira_after_sampling(tmp_path: Path) -> None:
    """Check the reporting order without running the benchmark solvers."""
    def finish_sampling(root: Path, groups: object, full: bool) -> None:
        assert full
        (root / "base").mkdir()
        (root / "base/pipeline_status.json").write_text('{"state":"complete"}', encoding="utf-8")

    with (
        patch("p3da.cli.main.bind_cpus"),
        patch("p3da.cli.main.plan"),
        patch("p3da.cli.main.analyze"),
        patch("p3da.cli.main.sample", side_effect=finish_sampling),
        patch("p3da.reporting.supplementary_studies.analyze_ira_batch") as paired,
    ):
        assert main(["reproduce", "--suite", "full", "--output", str(tmp_path)]) == 0
        paired.assert_called_once()
        assert len(paired.call_args.args[2]) == 120
