"""Check the published numerical error ceiling."""

from collections.abc import Callable
import json
from pathlib import Path

from conftest import MANUSCRIPT_MAX_VOXEL_MASS_ERROR
from p3da.probability import NumericalErrorCertificate


def test_certificate_bound(
    bundled_certificate_path: Path,
    certificate_factory: Callable[[Path], NumericalErrorCertificate],
) -> None:
    """Require a validated artifact within the manuscript bound."""
    assert certificate_factory(bundled_certificate_path).validated
    artifact = json.loads(bundled_certificate_path.read_bytes())
    assert artifact["max_abs_voxel_mass_error"] <= MANUSCRIPT_MAX_VOXEL_MASS_ERROR
