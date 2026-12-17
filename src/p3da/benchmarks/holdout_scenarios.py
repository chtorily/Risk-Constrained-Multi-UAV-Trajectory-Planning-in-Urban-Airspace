"""Neutral 3D scenario construction with exact static 3D distances and geometric interaction strata."""

from __future__ import annotations
from dataclasses import replace
import heapq
import math
from pathlib import Path
import random
import sys
import time
from p3da.grid import NavigationGrid
from p3da.mapf import MAPFRequest
from p3da.models import VoxelIndex
from p3da.benchmarks.grid_distance import NEIGHBOR_OFFSETS
from p3da.benchmarks.grid_distance import manhattan_distance
from p3da.benchmarks.scenarios import FleetScenario
from p3da.benchmarks.scenarios import InteractionStratum
from p3da.benchmarks.scenarios import ScenarioCapacityError
from p3da.benchmarks.scenarios import DistributedConfig
from p3da.benchmarks.scenarios import RandomODConfig
from p3da.benchmarks.od_sampling import derive_seed
from p3da.benchmarks.od_sampling import distributed_candidate_bins
from p3da.benchmarks.od_sampling import largest_free_component
from p3da.benchmarks.od_sampling import sample_distributed_terminals
from p3da.benchmarks.od_sampling import stratify_distributed_routes
from p3da.benchmarks.od_sampling import geometric_od_interaction_score










CONSTRUCTION_ID = "round2-neutral-balanced-3d-geometric-v1"


INTERACTION_PROXY_ID = "od_xy_projection_intersection_fraction_v1"


DEFAULT_CONFIG = RandomODConfig(
    agent_count=120,
    candidate_pool_size=400,
    base_seed=2026101300,
)


from p3da.benchmarks.grid_distance import shortest_6n_steps as static_3d_distance

def _balanced_lift(
    terminals: tuple[VoxelIndex, ...],
    layers: int,
    generator: random.Random,
) -> tuple[VoxelIndex, ...]:
    """Assign exactly N/layers terminals per altitude layer using a seeded random permutation."""
    altitudes = [z for z in range(layers) for _ in range(len(terminals) // layers)]
    generator.shuffle(altitudes)
    return tuple((voxel[0], voxel[1], z) for voxel, z in zip(terminals, altitudes))


def _match_3d_terminals(
    grid: NavigationGrid,
    starts: tuple[VoxelIndex, ...],
    goals: tuple[VoxelIndex, ...],
    minimum_steps: int,
    maximum_steps: int,
    generator: random.Random,
) -> tuple[tuple[VoxelIndex, VoxelIndex, int], ...] | None:
    """Find a perfect bipartite matching between starts and goals within the exact distance band."""
    adjacency: dict[VoxelIndex, list[VoxelIndex]] = {}
    for start in starts:
        allowed = [goal for goal in goals if manhattan_distance(start, goal) <= maximum_steps]
        generator.shuffle(allowed)
        adjacency[start] = allowed
    order = list(starts)
    generator.shuffle(order)
    distances: dict[tuple[VoxelIndex, VoxelIndex], int | None] = {}
    matched: dict[VoxelIndex, VoxelIndex] = {}

    def allowed_distance(start: VoxelIndex, goal: VoxelIndex) -> int | None:
        key = start, goal
        if key not in distances:
            value = static_3d_distance(grid, start, goal, maximum_steps)
            distances[key] = value if value is not None and value >= minimum_steps else None
        return distances[key]

    def augment(start: VoxelIndex, seen: set[VoxelIndex]) -> bool:
        for goal in adjacency[start]:
            if goal in seen:
                continue
            if allowed_distance(start, goal) is None:
                continue
            seen.add(goal)
            previous = matched.get(goal)
            if previous is None or augment(previous, seen):
                matched[goal] = start
                return True
        return False

    if any(not augment(start, set()) for start in order):
        return None
    pairs: list[tuple[VoxelIndex, VoxelIndex, int]] = []
    for goal, start in matched.items():
        distance = allowed_distance(start, goal)
        if distance is None:
            raise ValueError("Unreachable matched terminals")
        pairs.append((start, goal, distance))
    return tuple(sorted(pairs))


def scenario_design(
    grid: NavigationGrid,
    count: int,
    config: RandomODConfig = DEFAULT_CONFIG,
) -> dict[str, object]:
    """Return full provenance metadata describing the neutral 3D scenario generator rules."""
    return {
        "construction_id": CONSTRUCTION_ID,
        "base_seed": config.base_seed,
        "scenario_count": count,
        "master_agent_count": config.agent_count,
        "candidate_pool_size": config.candidate_pool_size,
        "maximum_generation_attempts": config.maximum_generation_attempts,
        "map_shape_cells": list(grid.shape),
        "actual_horizontal_area_km2": (
            grid.shape[0]
            * grid.shape[1]
            * grid.lattice.voxel_size_m[0]
            * grid.lattice.voxel_size_m[1]
            / 1.0e6
        ),
        "xy_sampling_rule": "largest_free_lowest_layer_component; alternating_xy_checkerboard_parity; sampled_disjoint_terminal_sets",
        "minimum_terminal_degree": config.minimum_terminal_degree,
        "eligible_xy_columns": "all_selected_height_layers_are_navigable",
        "altitude_rule": "independent_fixed_seed_balanced_random_permutations_for_start_and_goal; same_altitude_allowed",
        "altitude_balance_scope": "master_fleet_only; prefixes_report_actual_counts",
        "static_input_acceptance_rule": "navigable_disjoint_terminals_and_perfect_matching_within_predeclared_exact_3d_distance_band",
        "height_layer_count": grid.shape[2],
        "terminals_per_layer_per_role": config.agent_count // grid.shape[2],
        "static_distance_metric": "exact_3d_six_neighbor_astar_steps",
        "static_distance_range_steps": [
            config.minimum_shortest_path_steps,
            config.maximum_shortest_path_steps,
        ],
        "distance_strata": config.distance_strata,
        "distance_strata_order": "exact_3d_distance_quantiles_interleaved",
        "interaction_proxy_id": INTERACTION_PROXY_ID,
        "interaction_proxy_ignores": ["altitude", "obstacles", "time", "planned_trajectories"],
        "interaction_strata": "candidate_pool_score_tertiles; equal_low_medium_high_samples",
        "matching_edge_order": "fixed_seed_random; no_preferred_target_distance",
        "matching_distribution": "randomized_feasible_perfect_matching; not_uniform_over_all_feasible_matchings",
        "planner_outcomes_used_for_selection": False,
        "nested_prefix_scales": True,
        "prior_unfrozen_design": {
            "construction": "sampled_terminal_sets_at_lowest_layer_only",
            "interaction_proxy": "canonical_independent_path_synchronous_conflicts_plus_soft_distance_score",
            "difference": "new_balanced_random_3d_terminals_exact_3d_distances_and_distinct_geometric_projection_proxy",
        },
        "round1_3d_construction_difference": {
            "original_altitudes": "fixed_eight_altitude_pair_cycle; all_start_goal_altitudes_differ",
            "new_altitudes": "balanced_random_start_goal_altitudes; same_altitude_allowed",
            "original_interaction_proxy": "canonical_independent_path_synchronous_conflicts_plus_soft_distance_score",
            "new_interaction_proxy": INTERACTION_PROXY_ID,
            "new_distance_order": "recomputed_3d_distance_strata_interleaved",
            "analysis_scope": "supplementary_within_new_construction_comparison; not_pooled_or_paired_with_round1_density_results",
        },
        "does_not_replace_or_reclassify_round1_scenarios": True,
    }


def prefix_diagnostics(
    scenarios: tuple[FleetScenario, ...],
    grid: NavigationGrid,
    prefix_counts: tuple[int, ...] = (10, 20, 50, 100, 110, 120),
) -> tuple[dict[str, object], ...]:
    """Summarize altitude distributions and initial pairwise distances across fleet size prefixes."""
    rows: list[dict[str, object]] = []
    for scenario in scenarios:
        for count in prefix_counts:
            if count <= 0 or count > len(scenario.requests):
                raise ValueError("Prefix size exceeds available master scenario request count")
            requests = scenario.requests[:count]
            starts = tuple(grid.lattice.center(request.start) for request in requests)
            distances = [
                math.dist(first, second)
                for index, first in enumerate(starts)
                for second in starts[index + 1 :]
            ]
            rows.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "agent_count": count,
                    "start_altitude_counts": [
                        sum(request.start[2] == z for request in requests) for z in range(grid.shape[2])
                    ],
                    "goal_altitude_counts": [
                        sum(request.goal[2] == z for request in requests) for z in range(grid.shape[2])
                    ],
                    "same_altitude_requests": sum(
                        request.start[2] == request.goal[2] for request in requests
                    ),
                    "climb_requests": sum(
                        request.start[2] < request.goal[2] for request in requests
                    ),
                    "descent_requests": sum(
                        request.start[2] > request.goal[2] for request in requests
                    ),
                    "minimum_static_3d_steps": min(scenario.independent_shortest_path_steps[:count]),
                    "maximum_static_3d_steps": max(scenario.independent_shortest_path_steps[:count]),
                    "initial_minimum_nominal_distance_m": min(distances, default=None),
                    "initial_pairs_below_15m": sum(distance < 15.0 for distance in distances),
                    "initial_pairs_below_exact_diagonal": sum(
                        distance < 20.0 * math.sqrt(2.0) for distance in distances
                    ),
                    "initial_pairs_below_28_3m": sum(distance < 28.3 for distance in distances),
                    "initial_pairs_below_30m": sum(distance < 30.0 for distance in distances),
                }
            )
    return tuple(rows)


def generate_scenarios(
    grid: NavigationGrid,
    count: int,
    *,
    config: RandomODConfig = DEFAULT_CONFIG,
) -> tuple[FleetScenario, ...]:
    """Generate candidate pools and sample balanced interaction tertiles of 120-agent 3D scenarios."""
    if count <= 0 or count % 3 != 0 or config.candidate_pool_size < count:
        raise ValueError("count must be a positive multiple of 3 within candidate_pool_size")
    if grid.shape[2] < 2 or config.agent_count % grid.shape[2] != 0:
        raise ValueError("3D scenario generation requires >= 2 layers dividing agent_count evenly")
    if config.construction != "sampled_terminal_sets":
        raise ValueError("Neutral 3D generator supports construction='sampled_terminal_sets' only")
    route_config = DistributedConfig(
        spatial_bins_per_axis=1,
        terminals_per_bin_per_role=config.agent_count,
        distance_strata=config.distance_strata,
        minimum_terminal_degree=config.minimum_terminal_degree,
        minimum_shortest_path_steps=config.minimum_shortest_path_steps,
        maximum_shortest_path_steps=config.maximum_shortest_path_steps,
        maximum_generation_attempts=config.maximum_generation_attempts,
        base_seed=config.base_seed,
    )
    component = frozenset(
        voxel
        for voxel in largest_free_component(grid)
        if all(grid.is_navigable((voxel[0], voxel[1], z)) for z in range(grid.shape[2]))
    )
    candidate_bins = {
        parity: distributed_candidate_bins(grid, component, route_config, parity)
        for parity in (0, 1)
    }
    required = 2 * config.agent_count
    if any(len(values) < required for bins in candidate_bins.values() for values in bins):
        raise ScenarioCapacityError("Insufficient navigable XY columns across all height layers")
    candidates: list[FleetScenario] = []
    started = time.perf_counter()
    for index in range(config.candidate_pool_size):
        seed = derive_seed(config.base_seed, CONSTRUCTION_ID, index)
        accepted: FleetScenario | None = None
        for attempt in range(1, config.maximum_generation_attempts + 1):
            sampled = sample_distributed_terminals(
                candidate_bins[index % 2],
                route_config,
                random.Random(derive_seed(seed, attempt, "xy-terminals")),
            )
            if sampled is None:
                raise ValueError("Missing sampled terminals")
            starts = _balanced_lift(
                sampled[0],
                grid.shape[2],
                random.Random(derive_seed(seed, attempt, "start-altitudes")),
            )
            goals = _balanced_lift(
                sampled[1],
                grid.shape[2],
                random.Random(derive_seed(seed, attempt, "goal-altitudes")),
            )
            pairs = _match_3d_terminals(
                grid,
                starts,
                goals,
                config.minimum_shortest_path_steps,
                config.maximum_shortest_path_steps,
                random.Random(derive_seed(seed, attempt, "3d-matching")),
            )
            if pairs is None:
                continue
            routes = stratify_distributed_routes(
                pairs,
                route_config,
                random.Random(derive_seed(seed, attempt, "3d-distance-order")),
            )
            requests = tuple(
                MAPFRequest(f"uav-{route_index:03d}-{route.flow}", route.start, route.goal)
                for route_index, route in enumerate(routes)
            )
            accepted = FleetScenario(
                f"r2-neutral-3d-candidate-s{index:03d}",
                seed,
                attempt,
                requests,
                tuple(route.distance for route in routes),
                tuple(route.flow for route in routes),
                tuple(route.stratum for route in routes),
            )
            break
        if accepted is None:
            raise ScenarioCapacityError(
                f"Failed to match 3D terminals within [{config.minimum_shortest_path_steps}, "
                f"{config.maximum_shortest_path_steps}] steps for candidate={index}"
            )
        candidates.append(accepted)
        if (index + 1) % 10 == 0 or index + 1 == config.candidate_pool_size:
            print(
                f"Generated {index + 1}/{config.candidate_pool_size} 3D candidates "
                f"({time.perf_counter() - started:.1f}s).",
                flush=True,
            )
    ranked = sorted(
        ((geometric_od_interaction_score(candidate.requests), candidate.seed, candidate) for candidate in candidates),
        key=lambda value: (value[0], value[1]),
    )
    labels: tuple[InteractionStratum, ...] = ("low", "medium", "high")
    per_stratum = count // 3
    selected: dict[InteractionStratum, list[tuple[int, float, FleetScenario]]] = {}
    for stratum_index, label in enumerate(labels):
        first = stratum_index * len(ranked) // 3
        last = (stratum_index + 1) * len(ranked) // 3
        values = [
            (rank, score, candidate)
            for rank, (score, _, candidate) in enumerate(ranked[first:last], first)
        ]
        sample = random.Random(derive_seed(config.base_seed, CONSTRUCTION_ID, label, "selection")).sample(
            values, per_stratum
        )
        selected[label] = sorted(sample, key=lambda value: (value[1], value[2].seed))
    output: list[FleetScenario] = []
    for sample_index in range(per_stratum):
        for label in labels:
            rank, score, candidate = selected[label][sample_index]
            output.append(
                replace(
                    candidate,
                    scenario_id=f"r2-neutral-3d-{label}-s{len(output):03d}",
                    interaction_stratum=label,
                    interaction_proxy_score=score,
                    candidate_rank=rank,
                )
            )
    print(
        f"Selected {count} neutral 3D scenarios ({config.agent_count} agents each) "
        f"from {config.candidate_pool_size} candidates.",
        flush=True,
    )
    return tuple(output)


HOLDOUT_CONSTRUCTION_ID=CONSTRUCTION_ID


_derive_seed = derive_seed
