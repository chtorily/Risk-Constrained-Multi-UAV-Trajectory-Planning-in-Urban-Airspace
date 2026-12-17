"""Check exact paired tests and repository integrity boundaries."""

import hashlib
import json
from pathlib import Path

import pytest
from scipy.stats import binomtest

from p3da.stats.paired_tests import exact_mcnemar, holm
from p3da.reporting.manuscript_tables import integrity


@pytest.mark.parametrize("a,b", [(0, 1), (1, 0), (3, 4), (9, 2), (20, 20), (1, 90)])
def test_exact(a: int, b: int) -> None:
    """Compare two-sided discordance probabilities with SciPy."""
    result = exact_mcnemar([True] * a + [False] * b, [False] * a + [True] * b)
    assert result["p_exact"] == pytest.approx(binomtest(a, a + b).pvalue, abs=0)


@pytest.mark.parametrize("size", [210, 12])
def test_holm(size: int) -> None:
    """Check family size, monotonicity, ties and original order."""
    values = [0.0002, 0.0001, 0.0002] + [1.0] * (size - 3)
    adjusted = holm(values)
    assert adjusted[:3] == [0.0002 * (size - 1), 0.0001 * size, 0.0002 * (size - 1)]
    assert sorted(adjusted) == holm(sorted(values))
    assert adjusted[-1] == 1.0


def test_missing() -> None:
    """Keep unavailable hypotheses in the declared family."""
    assert holm([None, 0.01, 0.5]) == [None, 0.03, 1.0]
    assert holm([None]) == [None]
    assert holm([]) == []


def test_escape(tmp_path: Path) -> None:
    """Reject a manifest entry pointing outside its root."""
    home = tmp_path / "repo"
    home.mkdir()
    (tmp_path / "outside").write_bytes(b"")
    (home / "integrity.json").write_text(json.dumps({"../outside": hashlib.sha256(b"").hexdigest()}))
    with pytest.raises(ValueError, match="outside root"):
        integrity(home)


@pytest.mark.parametrize("suffix", [".py", ".md", ".cmd", ".json", ".csv"])
def test_checkout(tmp_path: Path, suffix: str) -> None:
    """Allow CRLF for source text only and reject changed content."""
    path = tmp_path / ("sample" + suffix)
    expected = hashlib.sha256(b"1\n").hexdigest()
    (tmp_path / "integrity.json").write_text(json.dumps({path.name: expected}))
    path.write_bytes(b"1\r\n")
    if suffix in {".json", ".csv"}:
        with pytest.raises(ValueError):
            integrity(tmp_path)
    else:
        integrity(tmp_path)
    path.write_bytes(b"2\n")
    with pytest.raises(ValueError):
        integrity(tmp_path)
