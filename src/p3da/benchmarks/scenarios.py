"""Frozen fleet scenario models and vertical grid selection."""

from __future__ import annotations
from dataclasses import dataclass
import math
from pathlib import Path
import random
from typing import Literal
from p3da.environment import GridEnvironmentMetadata
from p3da.environment import horizontal_slice
from p3da.environment import load_grid_environment
from p3da.environment import vertical_band
from p3da.geometry import SeparationConstraint
from p3da.geometry import minimum_synchronous_separation
from p3da.grid import NavigationGrid
from p3da.mapf import MAPFRequest
from p3da.models import VoxelIndex




BoundarySide = Literal["west", "east", "south", "north"]


InteractionStratum = Literal["low", "medium", "high"]


RandomODConstruction = Literal["sampled_terminal_sets", "global_target_matching"]


@dataclass(frozen=True, slots=True)
class FleetScenario:
    """Fixed-order multi-agent OD scenario on a Shenzhen airspace grid."""

    scenario_id: str
    seed: int
    generation_attempts: int
    requests: tuple[MAPFRequest, ...]
    independent_shortest_path_steps: tuple[int, ...]
    flow_directions: tuple[str, ...] = ()
    distance_strata: tuple[int, ...] = ()
    interaction_stratum: InteractionStratum | None = None
    interaction_proxy_score: float | None = None
    candidate_rank: int | None = None


class ScenarioCapacityError(RuntimeError):
    """Raised when navigable airspace terminals cannot satisfy scenario generation constraints."""


@dataclass(frozen=True, slots=True)
class DistributedConfig:
    """Spatial-bin stratified OD master scenario configuration (100 agents)."""

    spatial_bins_per_axis: int = 5
    terminals_per_bin_per_role: int = 4
    distance_strata: int = 5
    minimum_terminal_degree: int = 2
    minimum_shortest_path_steps: int = 15
    maximum_shortest_path_steps: int = 60
    maximum_generation_attempts: int = 128
    base_seed: int = 2026072800

    def __post_init__(self) -> None:
        integer_values = (
            self.spatial_bins_per_axis,
            self.terminals_per_bin_per_role,
            self.distance_strata,
            self.minimum_terminal_degree,
            self.minimum_shortest_path_steps,
            self.maximum_shortest_path_steps,
            self.maximum_generation_attempts,
        )
        if any(value <= 0 for value in integer_values):
            raise ValueError("All integer configuration parameters must be positive")
        if self.minimum_shortest_path_steps > self.maximum_shortest_path_steps:
            raise ValueError("Invalid shortest-path step range")
        if self.master_agent_count % self.distance_strata != 0:
            raise ValueError("master_agent_count must be divisible by distance_strata")

    @property
    def master_agent_count(self) -> int:
        return (
            self.spatial_bins_per_axis
            * self.spatial_bins_per_axis
            * self.terminals_per_bin_per_role
        )


@dataclass(frozen=True, slots=True)
class RandomODConfig:
    """Stratified random OD scenario pool, distance bounds, and base seed."""

    agent_count: int = 10
    candidate_pool_size: int = 300
    distance_strata: int = 5
    minimum_terminal_degree: int = 2
    minimum_shortest_path_steps: int = 15
    maximum_shortest_path_steps: int = 60
    maximum_generation_attempts: int = 128
    construction: RandomODConstruction = "sampled_terminal_sets"
    base_seed: int = 2026072900

    def __post_init__(self) -> None:
        integer_values = (
            self.agent_count,
            self.candidate_pool_size,
            self.distance_strata,
            self.minimum_terminal_degree,
            self.minimum_shortest_path_steps,
            self.maximum_shortest_path_steps,
            self.maximum_generation_attempts,
        )
        if any(value <= 0 for value in integer_values):
            raise ValueError("All integer random-OD configuration parameters must be positive")
        if self.minimum_shortest_path_steps > self.maximum_shortest_path_steps:
            raise ValueError("Invalid shortest-path step range")
        if self.agent_count % self.distance_strata != 0:
            raise ValueError("agent_count must be divisible by distance_strata")
        if self.construction not in {"sampled_terminal_sets", "global_target_matching"}:
            raise ValueError(f"Unsupported random-OD construction mode: {self.construction}")


def load_vertical_band(
    cache_path: str | Path,
    minimum_z_index: int,
    maximum_z_index: int,
) -> tuple[NavigationGrid, GridEnvironmentMetadata]:
    """Load a 3D Shenzhen voxel map and extract an inclusive vertical layer band."""
    full_grid, metadata = load_grid_environment(cache_path)
    return vertical_band(full_grid, minimum_z_index, maximum_z_index), metadata
