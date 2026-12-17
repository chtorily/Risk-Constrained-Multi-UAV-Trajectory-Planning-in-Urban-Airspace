from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from p3da.core.grid import NavigationGrid
from p3da.core.lattice import VoxelLattice
from p3da.io._json_fields import (
    _as_float,
    _as_int,
    _as_mapping,
    _as_sequence,
    _as_string,
    _vector3_float,
    _vector3_int,
)


@dataclass(frozen=True, slots=True)
class GridMapMetadata:
    """Provenance and summary statistics loaded alongside a navigation grid."""

    schema_version: int
    map_id: str
    license_status: str
    metric_crs: str
    cbd_center_wgs84: tuple[float, float]
    building_count: int
    obstacle_voxel_count: int
    total_voxel_count: int
    obstacle_fraction: float
    maximum_altitude_m: float
    horizontal_building_buffer_m: float


def extract_layer(grid: NavigationGrid, z_index: int) -> NavigationGrid:
    """Extract a single horizontal flight layer and rebase its local z-index to zero."""

    if (
        not isinstance(z_index, int)
        or isinstance(z_index, bool)
        or not 0 <= z_index < grid.shape[2]
    ):
        raise ValueError("z_index must fall within the vertical bounds of the source grid.")
    origin = grid.lattice.origin_m
    voxel_size = grid.lattice.voxel_size_m
    sliced_obstacles = frozenset(
        (x, y, 0)
        for x, y, obstacle_z in grid.obstacles
        if obstacle_z == z_index
    )
    return NavigationGrid(
        shape=(grid.shape[0], grid.shape[1], 1),
        lattice=VoxelLattice(
            origin_m=(
                origin[0],
                origin[1],
                origin[2] + z_index * voxel_size[2],
            ),
            voxel_size_m=voxel_size,
        ),
        obstacles=sliced_obstacles,
    )


def extract_layer_band(
    grid: NavigationGrid,
    minimum_z_index: int,
    maximum_z_index: int,
) -> NavigationGrid:
    """Extract an inclusive vertical band of layers and rebase its z-origin."""

    indices = (minimum_z_index, maximum_z_index)
    if any(not isinstance(value, int) or isinstance(value, bool) for value in indices):
        raise ValueError("Vertical band z-indices must be integers.")
    if not 0 <= minimum_z_index <= maximum_z_index < grid.shape[2]:
        raise ValueError("Vertical band z-indices must satisfy 0 <= min_z <= max_z < nz.")

    origin = grid.lattice.origin_m
    voxel_size = grid.lattice.voxel_size_m
    band_obstacles = frozenset(
        (x, y, obstacle_z - minimum_z_index)
        for x, y, obstacle_z in grid.obstacles
        if minimum_z_index <= obstacle_z <= maximum_z_index
    )
    return NavigationGrid(
        shape=(
            grid.shape[0],
            grid.shape[1],
            maximum_z_index - minimum_z_index + 1,
        ),
        lattice=VoxelLattice(
            origin_m=(
                origin[0],
                origin[1],
                origin[2] + minimum_z_index * voxel_size[2],
            ),
            voxel_size_m=voxel_size,
        ),
        obstacles=band_obstacles,
    )


def load_grid_map(
    path: str | Path,
) -> tuple[NavigationGrid, GridMapMetadata]:
    """Load and validate an obstacle voxel grid JSON file."""

    cache_path = Path(path)
    try:
        raw_value = cast(object, json.loads(cache_path.read_text(encoding="utf-8")))
    except OSError as error:
        raise ValueError(f"Unable to read environment cache: {cache_path}") from error
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in environment cache: {cache_path}") from error

    root = _as_mapping(raw_value, "root")
    schema_version = _as_int(root.get("schema_version"), "schema_version", minimum=1)
    if schema_version != 1:
        raise ValueError(f"Unsupported schema_version: {schema_version}")

    source = _as_mapping(root.get("source"), "source")
    center = _as_mapping(source.get("cbd_center_wgs84"), "cbd_center_wgs84")
    grid_data = _as_mapping(root.get("grid"), "grid")
    statistics = _as_mapping(root.get("statistics"), "statistics")

    origin_m = _vector3_float(grid_data.get("origin_m"), "origin_m")
    voxel_size_m = _vector3_float(
        grid_data.get("voxel_size_m"),
        "voxel_size_m",
        positive=True,
    )
    shape = _vector3_int(grid_data.get("shape"), "shape", positive=True)

    obstacle_items = _as_sequence(root.get("obstacles"), "obstacles")
    obstacle_list = [
        _vector3_int(value, f"obstacles[{index}]")
        for index, value in enumerate(obstacle_items)
    ]
    obstacles = frozenset(obstacle_list)
    if len(obstacles) != len(obstacle_list):
        raise ValueError("Duplicate obstacle voxel indices found in cache.")

    navigation_grid = NavigationGrid(
        shape=shape,
        lattice=VoxelLattice(origin_m=origin_m, voxel_size_m=voxel_size_m),
        obstacles=obstacles,
    )

    obstacle_voxel_count = _as_int(
        statistics.get("obstacle_voxel_count"),
        "obstacle_voxel_count",
    )
    total_voxel_count = _as_int(
        statistics.get("total_voxel_count"),
        "total_voxel_count",
        minimum=1,
    )
    obstacle_fraction = _as_float(
        statistics.get("obstacle_fraction"),
        "obstacle_fraction",
    )
    expected_total = math.prod(shape)
    expected_fraction = len(obstacles) / expected_total
    if obstacle_voxel_count != len(obstacles):
        raise ValueError("obstacle_voxel_count mismatches decoded obstacle set.")
    if total_voxel_count != expected_total:
        raise ValueError("total_voxel_count mismatches grid shape product.")
    if not math.isclose(
        obstacle_fraction,
        expected_fraction,
        rel_tol=0.0,
        abs_tol=1e-15,
    ):
        raise ValueError("obstacle_fraction mismatches decoded obstacle density.")

    metadata = GridMapMetadata(
        schema_version=schema_version,
        map_id=_as_string(root.get("map_id"), "map_id"),
        license_status=_as_string(
            source.get("license_status"),
            "license_status",
        ),
        metric_crs=_as_string(source.get("metric_crs"), "metric_crs"),
        cbd_center_wgs84=(
            _as_float(center.get("lon"), "cbd_center_wgs84.lon"),
            _as_float(center.get("lat"), "cbd_center_wgs84.lat"),
        ),
        building_count=_as_int(
            statistics.get("building_count"),
            "building_count",
        ),
        obstacle_voxel_count=obstacle_voxel_count,
        total_voxel_count=total_voxel_count,
        obstacle_fraction=obstacle_fraction,
        maximum_altitude_m=_as_float(
            grid_data.get("maximum_altitude_m"),
            "maximum_altitude_m",
            positive=True,
        ),
        horizontal_building_buffer_m=_as_float(
            grid_data.get("horizontal_building_buffer_m"),
            "horizontal_building_buffer_m",
        ),
    )
    return navigation_grid, metadata


load_grid_environment = load_grid_map
GridEnvironmentMetadata = GridMapMetadata
vertical_band = extract_layer_band
horizontal_slice = extract_layer
