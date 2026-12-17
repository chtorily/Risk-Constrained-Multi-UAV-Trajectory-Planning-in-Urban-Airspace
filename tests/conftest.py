"""Shared manuscript invariants and fixtures."""

from collections.abc import Callable
from pathlib import Path

import pytest

from p3da.models import VoxelLattice
from p3da.probability import NumericalErrorCertificate
from p3da.runtime.paths import PathResolver

MANUSCRIPT_MAX_VOXEL_MASS_ERROR = 6.92e-16
MANUSCRIPT_BENCHMARK_TASKS = 9_510


@pytest.fixture(scope="session")
def repo_root() -> Path:
    """Return the distribution root."""
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def path_resolver(repo_root: Path) -> PathResolver:
    """Share the frozen path registry."""
    return PathResolver(repo_root)


@pytest.fixture
def bundled_certificate_path(path_resolver: PathResolver) -> Path:
    """Verify and locate the packaged certificate."""
    return path_resolver.certificate_path()


@pytest.fixture
def certificate_factory() -> Callable[[Path], NumericalErrorCertificate]:
    """Load a certificate from a validation artifact."""
    return NumericalErrorCertificate.from_validation_artifact


@pytest.fixture
def lattice_20m() -> VoxelLattice:
    """Build the manuscript voxel lattice."""
    return VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
