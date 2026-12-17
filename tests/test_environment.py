"""Tests for navigation environment JSON loading, horizontal slices, and vertical bands."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from p3da import horizontal_slice, load_grid_environment, vertical_band
from p3da.grid import NavigationGrid
from p3da.models import VoxelLattice


def _write_cache(path: Path, obstacles: list[list[int]]) -> None:
    """Write a minimal valid navigation environment JSON fixture."""
    total = 8
    unique_count = len({tuple(index) for index in obstacles})
    payload: dict[str, object] = {
        "schema_version": 1,
        "map_id": "test-map",
        "source": {
            "license_status": "test-only",
            "metric_crs": "EPSG:3857",
            "cbd_center_wgs84": {"lon": 114.1, "lat": 22.5},
        },
        "grid": {
            "origin_m": [0.0, 0.0, 0.0],
            "voxel_size_m": [20.0, 20.0, 20.0],
            "shape": [2, 2, 2],
            "maximum_altitude_m": 40.0,
            "horizontal_building_buffer_m": 0.0,
        },
        "statistics": {
            "building_count": 1,
            "obstacle_voxel_count": unique_count,
            "total_voxel_count": total,
            "obstacle_fraction": unique_count / total,
        },
        "obstacles": obstacles,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_load_grid_environment_returns_grid_and_metadata(tmp_path: Path) -> None:
    """Valid caches restore shape, voxel size, obstacle set, and map metadata."""
    cache_path = tmp_path / "grid.json"
    _write_cache(cache_path, [[0, 0, 0], [1, 1, 0]])

    grid, metadata = load_grid_environment(cache_path)

    assert grid.shape == (2, 2, 2)
    assert grid.lattice.voxel_size_m == (20.0, 20.0, 20.0)
    assert grid.obstacles == frozenset({(0, 0, 0), (1, 1, 0)})
    assert metadata.map_id == "test-map"
    assert metadata.obstacle_voxel_count == 2


def test_load_grid_environment_rejects_duplicate_obstacles(tmp_path: Path) -> None:
    """Duplicate obstacle coordinates must fail explicitly instead of being silently collapsed."""
    cache_path = tmp_path / "duplicate.json"
    _write_cache(cache_path, [[0, 0, 0], [0, 0, 0]])

    with pytest.raises(ValueError, match="Duplicate obstacle voxel indices"):
        load_grid_environment(cache_path)


def test_horizontal_slice_preserves_physical_altitude() -> None:
    """Horizontal slicing adjusts physical origin z and resets local z indices."""
    grid = NavigationGrid(
        shape=(2, 2, 3),
        lattice=VoxelLattice(origin_m=(100.0, 200.0, 20.0), voxel_size_m=(20.0, 20.0, 20.0)),
        obstacles=frozenset({(0, 0, 0), (1, 0, 1), (1, 1, 2)}),
    )

    sliced = horizontal_slice(grid, 1)

    assert sliced.shape == (2, 2, 1)
    assert sliced.lattice.origin_m == (100.0, 200.0, 40.0)
    assert sliced.lattice.center((0, 0, 0))[2] == 50.0
    assert sliced.obstacles == frozenset({(1, 0, 0)})


def test_vertical_band_preserves_physical_altitude_and_obstacles() -> None:
    """Vertical banding translates local z indices while preserving physical altitudes."""
    grid = NavigationGrid(
        shape=(2, 2, 4),
        lattice=VoxelLattice(origin_m=(100.0, 200.0, 20.0), voxel_size_m=(20.0, 20.0, 20.0)),
        obstacles=frozenset({(0, 0, 0), (1, 0, 1), (1, 1, 2), (0, 1, 3)}),
    )

    band = vertical_band(grid, 1, 2)

    assert band.shape == (2, 2, 2)
    assert band.lattice.origin_m == (100.0, 200.0, 40.0)
    assert band.lattice.center((0, 0, 0))[2] == 50.0
    assert band.lattice.center((0, 0, 1))[2] == 70.0
    assert band.obstacles == frozenset({(1, 0, 0), (1, 1, 1)})
