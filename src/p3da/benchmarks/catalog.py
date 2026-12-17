"""Build scientific cases and deduplicate repeated scenario tasks."""

from __future__ import annotations
from dataclasses import asdict
import json
import math
from typing import cast
from p3da.benchmarks.queue_policy import POLICY_ORDER
from p3da.benchmarks.schema import ExperimentCase
from p3da.benchmarks.schema import ExperimentTask

SMALL_MAP = (
    "data/shenzhen_corrected/derived_voxel_maps/"
    "shenzhen_futian_density_normalized_n010_grid_20m_300m.json"
)


LARGE_MAP = "inputs/maps/shenzhen_futian_operating_envelope_n100_3perkm2_grid_20m_300m.json"


ORIGINAL_BASELINES: tuple[str, ...] = (
    "independent_astar",
    "cooperative_astar",
    "continuous_whca_star",
    "prioritized_kinodynamic_sipp",
    "continuous_cbs",
    "continuous_ecbs_w1.2",
    "continuous_pbs",
)


BUFFER_VALUES: tuple[float, ...] = (20.0, 22.5, 25.0, 28.3, 30.0, 20.0 * math.sqrt(2.0))


SUITES: tuple[str, ...] = (
    "buffer",
    "uncertainty",
    "breakpoint",
    "fairness",
    "risk_baseline",
    "density",
    "policy",
    "allocation",
    "sampling_plans",
)


def master_scenario_path(count: int) -> str:
    """Return the frozen 3D scenario file path for fleet size count."""

    return f"inputs/scenarios/n{count:03d}_master_scenarios_3d_z5_8.json"


def envelope_map_path(count: int) -> str:
    """Return the density-normalized operating envelope map path for fleet size count."""

    return f"inputs/maps/shenzhen_futian_operating_envelope_n{count:03d}_3perkm2_grid_20m_300m.json"


def build_cases(suites: tuple[str, ...]) -> tuple[ExperimentCase, ...]:
    """Construct all predeclared experimental cases across the selected suites."""

    cases: list[ExperimentCase] = []
    if "buffer" in suites:
        for count in (10, 20, 30, 40, 50, 100):
            timeout = 900.0 if count == 100 else 180.0
            for method in ("full_p3da", "risk_off_p3da"):
                cases.append(ExperimentCase(
                    f"buffer_n{count:03d}_{method}",
                    "buffer",
                    count,
                    method,
                    envelope_map_path(count),
                    master_scenario_path(count),
                    timeout,
                ))
            for distance in BUFFER_VALUES:
                label = "diagonal_exact" if distance == BUFFER_VALUES[-1] else f"{distance:g}m"
                cases.append(ExperimentCase(
                    f"buffer_n{count:03d}_{label}",
                    "buffer",
                    count,
                    "fixed_buffer_p3da",
                    envelope_map_path(count),
                    master_scenario_path(count),
                    timeout,
                    buffer_m=distance,
                ))
    if "uncertainty" in suites:
        for count in (20, 50):
            for sigmas in ((5.0,), (10.0,), (20.0,), (3.0, 5.0, 10.0, 20.0)):
                label = "heterogeneous" if len(sigmas) > 1 else f"sigma{sigmas[0]:g}"
                for method in ("full_p3da", "risk_off_p3da", "fixed_buffer_p3da"):
                    cases.append(ExperimentCase(
                        f"uncertainty_n{count:03d}_{label}_{method}",
                        "uncertainty",
                        count,
                        method,
                        envelope_map_path(count),
                        master_scenario_path(count),
                        900.0,
                        stddevs_m=sigmas,
                        buffer_m=28.3,
                    ))
    if "breakpoint" in suites:
        for count in (100, 110, 120):
            for method in ("full_p3da", "risk_off_p3da", "fixed_buffer_p3da"):
                cases.append(ExperimentCase(
                    f"breakpoint_n{count:03d}_{method}",
                    "breakpoint",
                    count,
                    method,
                    LARGE_MAP,
                    "inputs/scenarios/large_holdout_120.json",
                    900.0,
                    buffer_m=20.0 * math.sqrt(2.0),
                ))
    if "fairness" in suites:
        for count in (10, 20, 30, 40, 50, 100):
            for timeout in (180.0, 900.0):
                for method in (*ORIGINAL_BASELINES, "full_p3da", "risk_off_p3da", "cooperative_astar_repair"):
                    cases.append(ExperimentCase(
                        f"fair_n{count:03d}_t{timeout:g}_{method}",
                        "fairness",
                        count,
                        method,
                        envelope_map_path(count),
                        master_scenario_path(count),
                        timeout,
                    ))
                for method in ("full_p3da", "risk_off_p3da", "cooperative_astar_repair"):
                    cases.append(ExperimentCase(
                        f"fair_n{count:03d}_t{timeout:g}_{method}_repair0",
                        "fairness",
                        count,
                        method,
                        envelope_map_path(count),
                        master_scenario_path(count),
                        timeout,
                        repair_attempts=0,
                    ))
    if "risk_baseline" in suites:
        for count in (10, 20, 50):
            for method in ("full_p3da", "risk_off_p3da", "risk_aware_pbs"):
                cases.append(ExperimentCase(
                    f"risk_baseline_n{count:03d}_{method}",
                    "risk_baseline",
                    count,
                    method,
                    envelope_map_path(count),
                    master_scenario_path(count),
                    900.0,
                    repair_attempts=0,
                ))
    if "density" in suites:
        for map_name, map_path in (("small", SMALL_MAP), ("large", LARGE_MAP)):
            for count in (10, 20, 50, 100):
                for method in ("full_p3da", "risk_off_p3da", "fixed_buffer_p3da", "cooperative_astar_repair"):
                    cases.append(ExperimentCase(
                        f"density_{map_name}_n{count:03d}_{method}",
                        "density",
                        count,
                        method,
                        map_path,
                        f"inputs/scenarios/{map_name}_holdout_120.json",
                        900.0,
                        buffer_m=28.3,
                    ))
    if "policy" in suites:
        for count in (20, 50, 100):
            for horizon in (80, 120):
                for policy in POLICY_ORDER:
                    cases.append(ExperimentCase(
                        f"policy_n{count:03d}_h{horizon}_{policy}",
                        "policy",
                        count,
                        "full_p3da",
                        SMALL_MAP,
                        "inputs/scenarios/small_holdout_120.json",
                        900.0,
                        horizon_step=horizon,
                        repair_attempts=0,
                        policy=policy,
                    ))
    if "allocation" in suites:
        for count in (20, 50):
            for sigma in (3.0, 5.0):
                for allocation in ("uniform", "adaptive"):
                    cases.append(ExperimentCase(
                        f"allocation_n{count:03d}_sigma{sigma:g}_{allocation}",
                        "allocation",
                        count,
                        "full_p3da",
                        envelope_map_path(count),
                        master_scenario_path(count),
                        900.0,
                        stddevs_m=(sigma,),
                        repair_attempts=0,
                        allocation_mode=allocation,
                    ))
    if "sampling_plans" in suites:
        for method in (*ORIGINAL_BASELINES, "full_p3da", "risk_off_p3da"):
            cases.append(ExperimentCase(
                f"sampling_n010_{method}",
                "sampling_plans",
                10,
                method,
                envelope_map_path(10),
                master_scenario_path(10),
                180.0,
            ))
    return tuple(cases)


def deduplicate_tasks(cases: tuple[ExperimentCase, ...], scene_count: int) -> tuple[ExperimentTask, ...]:
    """Deduplicate identical scientific configurations while recording suite aliases."""

    grouped: dict[str, list[ExperimentCase]] = {}
    for case in cases:
        configuration = asdict(case)
        del configuration["case_id"]
        del configuration["suite"]
        key = json.dumps(configuration, sort_keys=True)
        grouped.setdefault(key, []).append(case)
    groups = sorted(grouped.values(), key=lambda group: group[0].agent_count)
    tasks: list[ExperimentTask] = []
    for count in sorted({group[0].agent_count for group in groups}):
        count_groups = [group for group in groups if group[0].agent_count == count]
        for scene in range(scene_count):
            for group in count_groups:
                tasks.append(ExperimentTask(f"t{len(tasks):06d}", group[0], scene, tuple(group[1:])))
    return tuple(tasks)


def scientific_key(configuration: dict[str, object]) -> str:
    """Serialize the scientific condition and scenario index, omitting case/suite labels."""

    case = dict(cast(dict[str, object], configuration["case"]))
    del case["case_id"]
    del case["suite"]
    return json.dumps({"case": case, "scenario_index": configuration["scenario_index"]}, sort_keys=True)


REFERENCE_BASELINES=ORIGINAL_BASELINES

make_cases = build_cases


make_tasks = deduplicate_tasks


scientific_task_key = scientific_key


old_scene_path = master_scenario_path


old_map_path = envelope_map_path
