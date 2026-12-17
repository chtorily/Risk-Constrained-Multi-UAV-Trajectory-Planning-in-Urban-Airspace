"""Serialize and load frozen fleet scenarios."""

from __future__ import annotations
from dataclasses import asdict
import json
from pathlib import Path
from typing import cast
from p3da.mapf import MAPFRequest
from p3da.benchmarks.scenarios import FleetScenario
from p3da.benchmarks.scenarios import InteractionStratum

def serialize_scenarios(scenarios: tuple[FleetScenario, ...]) -> dict[str, object]:
    """Serialize a scenario sequence without changing its order or IDs."""
    return {
        "schema_version": 1,
        "nested_prefix_scales": True,
        "scenarios": [
            {
                "scenario_id": scenario.scenario_id,
                "seed": scenario.seed,
                "generation_attempts": scenario.generation_attempts,
                "requests": [asdict(request) for request in scenario.requests],
                "independent_shortest_path_steps": scenario.independent_shortest_path_steps,
                "flow_directions": scenario.flow_directions,
                "distance_strata": scenario.distance_strata,
                "interaction_stratum": scenario.interaction_stratum,
                "interaction_proxy_score": scenario.interaction_proxy_score,
                "candidate_rank": scenario.candidate_rank,
            }
            for scenario in scenarios
        ],
    }


def _frozen_voxel(value: object) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"Voxel index must be a 3-element array: {value!r}")
    return (int(value[0]), int(value[1]), int(value[2]))


def _frozen_vector(value: object) -> tuple[float, float, float]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"Velocity vector must be a 3-element array: {value!r}")
    return (float(value[0]), float(value[1]), float(value[2]))


def _frozen_request(payload: object) -> MAPFRequest:
    if not isinstance(payload, dict):
        raise ValueError("Frozen request entry must be a JSON object")
    record = cast(dict[str, object], payload)
    return MAPFRequest(
        agent_id=str(record["agent_id"]),
        start=_frozen_voxel(record["start"]),
        goal=_frozen_voxel(record["goal"]),
        initial_velocity_mps=_frozen_vector(record["initial_velocity_mps"]),
    )


def _frozen_scenario(payload: object) -> FleetScenario:
    if not isinstance(payload, dict):
        raise ValueError("Frozen scenario entry must be a JSON object")
    record = cast(dict[str, object], payload)
    raw_requests = record["requests"]
    if not isinstance(raw_requests, list):
        raise ValueError("Frozen scenario requests must be a JSON array")
    interaction = record.get("interaction_stratum")
    if interaction not in {None, "low", "medium", "high"}:
        raise ValueError(f"Unknown interaction_stratum: {interaction!r}")
    return FleetScenario(
        scenario_id=str(record["scenario_id"]),
        seed=int(cast(int, record["seed"])),
        generation_attempts=int(cast(int, record["generation_attempts"])),
        requests=tuple(_frozen_request(item) for item in raw_requests),
        independent_shortest_path_steps=tuple(
            int(cast(int, item))
            for item in cast(list[object], record["independent_shortest_path_steps"])
        ),
        flow_directions=tuple(str(item) for item in cast(list[object], record["flow_directions"])),
        distance_strata=tuple(
            int(cast(int, item)) for item in cast(list[object], record["distance_strata"])
        ),
        interaction_stratum=cast(InteractionStratum | None, interaction),
        interaction_proxy_score=(
            None
            if record.get("interaction_proxy_score") is None
            else float(cast(float, record["interaction_proxy_score"]))
        ),
        candidate_rank=(
            None
            if record.get("candidate_rank") is None
            else int(cast(int, record["candidate_rank"]))
        ),
    )


def load_frozen_scenarios(path: Path) -> tuple[FleetScenario, ...]:
    """Load and validate a pre-frozen scenario JSON file."""
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, dict):
        raise ValueError("Frozen scenario file root must be a JSON object")
    raw_scenarios = payload.get("scenarios")
    if not isinstance(raw_scenarios, list):
        raise ValueError("Frozen scenario file missing scenarios array")
    return tuple(_frozen_scenario(item) for item in raw_scenarios)
