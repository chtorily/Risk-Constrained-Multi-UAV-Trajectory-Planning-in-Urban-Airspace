"""Analyze published formal results of single-request false-claim deposit experiments."""

from __future__ import annotations
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
from pathlib import Path
from typing import Iterable
from typing import Mapping
from typing import Sequence
from typing import cast
from p3da.reporting import AgentRiskAuditRecord
from p3da.benchmarks.deposit_mechanism import DeclarationCondition
from p3da.benchmarks.deposit_mechanism import NORMALIZED_AUDIT_PROBABILITIES
from p3da.benchmarks.deposit_mechanism import NORMALIZED_CLAIM_COSTS
from p3da.benchmarks.deposit_mechanism import NORMALIZED_DEPOSITS
from p3da.benchmarks.deposit_mechanism import NORMALIZED_DISTANCE_WEIGHTS
from p3da.benchmarks.deposit_mechanism import NORMALIZED_SERVICE_VALUES
from p3da.benchmarks.deposit_mechanism import classify_expected_false_gain
from p3da.benchmarks.deposit_mechanism import expected_false_gain
from p3da.benchmarks.deposit_mechanism import normalized_utility
from p3da.benchmarks.queue_policy import PolicyRequestOutcome
from p3da.benchmarks.queue_policy import extract_policy_outcomes
from p3da.benchmarks.solver_dispatch import PathEvidence
from p3da.benchmarks.scenarios import FleetScenario
from p3da.benchmarks.scenarios import load_vertical_band




EXPECTED_CONDITIONS: tuple[str, ...] = (
    "truthful",
    "single_01",
    "single_02",
    "single_03",
    "single_04",
    "single_05",
)


EXPECTED_MAP_PATH = (
    "data/shenzhen_corrected/derived_voxel_maps/"
    "shenzhen_futian_density_normalized_n010_grid_20m_300m.json"
)


def _required_bool(record: Mapping[str, object], key: str, label: str) -> bool:
    value = record.get(key)
    if not isinstance(value, bool):
        raise ValueError(f"{label}.{key} must be a JSON boolean")
    return value


@dataclass(frozen=True, slots=True)
class ResultAdapter:
    """Typed read-only adapter reconstructing published task results for policy extraction."""

    scenario_id: str
    requested_agents: int
    status: str
    timed_out: bool
    scene_complete: bool
    risk_qualified_complete: bool
    continuous_separation_violations: int
    p3da_final_planning_order: tuple[str, ...] | None
    p3da_priority_repair_attempts: int | None
    failure_codes: tuple[str, ...]
    path_evidence: tuple[PathEvidence, ...]
    per_agent_risk_audits: tuple[AgentRiskAuditRecord, ...]


from p3da.analysis._json_guards import require_object as _object

def _tuple3(value: object, label: str) -> tuple[int, int, int]:
    if not isinstance(value, list) or len(value) != 3:
        raise ValueError(f"{label} must be a 3-element array")
    return (int(value[0]), int(value[1]), int(value[2]))


def reconstruct_result(raw: object) -> ResultAdapter:
    """Restore path evidence and per-agent risk audit records from raw task result JSON."""
    record = _object(raw, "result")
    raw_paths = record.get("path_evidence")
    raw_audits = record.get("per_agent_risk_audits")
    if not isinstance(raw_paths, list) or not isinstance(raw_audits, list):
        raise ValueError("Task result is missing path_evidence or per_agent_risk_audits")
    paths: list[PathEvidence] = []
    for item in raw_paths:
        path = _object(item, "path_evidence item")
        voxels_raw = path.get("voxels")
        if not isinstance(voxels_raw, list):
            raise ValueError("path_evidence.voxels must be an array")
        voxels = tuple(_tuple3(voxel, "path voxel") for voxel in voxels_raw)
        paths.append(
            PathEvidence(
                str(path["agent_id"]),
                int(path["waypoint_count"]),
                str(path["path_sha256"]),
                voxels,
            )
        )
    audits: list[AgentRiskAuditRecord] = []
    for item in raw_audits:
        audit = _object(item, "per_agent_risk_audits item")
        values = dict(audit)
        reasons = values.get("failure_reasons")
        if not isinstance(reasons, list):
            raise ValueError("Agent risk audit failure_reasons must be an array")
        for boolean_key in ("all_numerical_errors_validated", "budget_enforced", "accepted"):
            _required_bool(values, boolean_key, "agent risk audit")
        values["failure_reasons"] = tuple(str(reason) for reason in reasons)
        audits.append(AgentRiskAuditRecord(**values))  # type: ignore[arg-type]
    order_raw = record.get("p3da_final_planning_order")
    order = (
        None
        if order_raw is None
        else tuple(str(value) for value in cast(list[object], order_raw))
    )
    failures = record.get("failure_codes")
    if not isinstance(failures, list):
        raise ValueError("failure_codes must be an array")
    return ResultAdapter(
        scenario_id=str(record["scenario_id"]),
        requested_agents=int(record["requested_agents"]),
        status=str(record["status"]),
        timed_out=_required_bool(record, "timed_out", "result"),
        scene_complete=_required_bool(record, "scene_complete", "result"),
        risk_qualified_complete=_required_bool(record, "risk_qualified_complete", "result"),
        continuous_separation_violations=int(record["continuous_separation_violations"]),
        p3da_final_planning_order=order,
        p3da_priority_repair_attempts=(
            None
            if record.get("p3da_priority_repair_attempts") is None
            else int(cast(int, record["p3da_priority_repair_attempts"]))
        ),
        failure_codes=tuple(str(value) for value in failures),
        path_evidence=tuple(paths),
        per_agent_risk_audits=tuple(audits),
    )


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _write_csv(path: Path, rows: Iterable[Mapping[str, object]]) -> int:
    iterator = iter(rows)
    try:
        first = next(iterator)
    except StopIteration:
        path.write_text("", encoding="utf-8")
        return 0
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(first))
        writer.writeheader()
        writer.writerow(first)
        count = 1
        for row in iterator:
            writer.writerow(row)
            count += 1
    return count


def _fraction(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value.numerator}/{value.denominator}"


def _outcome_row(
    item: PolicyRequestOutcome,
    condition: str,
    scenario_index: int,
) -> dict[str, object]:
    request = item.physical_request
    return {
        "scenario_index": scenario_index,
        "scenario_id": item.scenario_id,
        "condition_id": condition,
        "agent_id": item.agent_id,
        "policy": item.policy,
        "planning_position": item.planning_position,
        "group": item.group,
        "genuine_special": item.genuine_special,
        "false_claimant": item.false_claimant,
        "start": json.dumps(request.start),
        "goal": json.dumps(request.goal),
        "submission_time_s": item.submission_time_s,
        "path_returned": item.path_returned,
        "algorithm_not_returned": item.algorithm_not_returned,
        "accepted_path": item.accepted_path,
        "arrival_time_s": item.arrival_time_s,
        "waiting_time_s": item.waiting_time_s,
        "distance_m": item.distance_m,
        "detour_over_static_shortest_m": item.detour_over_static_shortest_m,
        "solver_status": item.solver_status,
        "solver_timed_out": item.solver_timed_out,
        "fleet_complete": item.fleet_complete,
        "fleet_risk_qualified": item.fleet_risk_qualified,
        "failure_codes": json.dumps(item.failure_codes, ensure_ascii=False),
    }


def build_pair_rows(
    outcomes: Mapping[tuple[int, str], tuple[PolicyRequestOutcome, ...]],
    declarations: Sequence[dict[str, object]],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Pair all 150 unilateral deviations against truthful baselines across 9 utility settings."""
    pair_rows: list[dict[str, object]] = []
    gain_rows: list[dict[str, object]] = []
    for declaration in declarations:
        condition = str(declaration["condition_id"])
        if condition == "truthful":
            continue
        index = int(cast(int, declaration["scenario_index"]))
        focal = str(declaration["focal_agent_id"])
        truth = {item.agent_id: item for item in outcomes[index, "truthful"]}[focal]
        misreport = {item.agent_id: item for item in outcomes[index, condition]}[focal]
        if (truth.physical_request, truth.submission_time_s, truth.genuine_special) != (
            misreport.physical_request,
            misreport.submission_time_s,
            misreport.genuine_special,
        ):
            raise ValueError(
                f"Scenario {index} focal agent {focal} has inconsistent physical request or label"
            )
        if truth.genuine_special or truth.false_claimant or not misreport.false_claimant:
            raise ValueError(
                f"Scenario {index} focal agent {focal} violates unilateral deviation labeling"
            )
        pair_rows.append(
            {
                "scenario_index": index,
                "scenario_id": truth.scenario_id,
                "condition_id": condition,
                "agent_id": focal,
                "truth_returned": truth.path_returned,
                "truth_accepted": truth.accepted_path,
                "truth_planning_position": truth.planning_position,
                "truth_arrival_time_s": truth.arrival_time_s,
                "truth_waiting_time_s": truth.waiting_time_s,
                "truth_distance_m": truth.distance_m,
                "false_returned": misreport.path_returned,
                "false_accepted": misreport.accepted_path,
                "false_planning_position": misreport.planning_position,
                "false_arrival_time_s": misreport.arrival_time_s,
                "false_waiting_time_s": misreport.waiting_time_s,
                "false_distance_m": misreport.distance_m,
                "common_returned": truth.path_returned and misreport.path_returned,
                "arrival_reduction_s_common": (
                    None
                    if truth.arrival_time_s is None or misreport.arrival_time_s is None
                    else truth.arrival_time_s - misreport.arrival_time_s
                ),
                "waiting_reduction_s_common": (
                    None
                    if truth.waiting_time_s is None or misreport.waiting_time_s is None
                    else truth.waiting_time_s - misreport.waiting_time_s
                ),
                "distance_reduction_m_common": (
                    None
                    if truth.distance_m is None or misreport.distance_m is None
                    else truth.distance_m - misreport.distance_m
                ),
                "path_return_gain": int(misreport.path_returned) - int(truth.path_returned),
            }
        )
        for value in NORMALIZED_SERVICE_VALUES:
            for beta in NORMALIZED_DISTANCE_WEIGHTS:
                if (truth.path_returned and truth.accepted_path is not True) or (
                    misreport.path_returned and misreport.accepted_path is not True
                ):
                    raise ValueError(
                        f"Scenario {index} focal agent {focal} returned a path without acceptance evidence"
                    )
                gain = normalized_utility(misreport, value, beta) - normalized_utility(truth, value, beta)
                gain_rows.append(
                    {
                        "scenario_index": index,
                        "scenario_id": truth.scenario_id,
                        "condition_id": condition,
                        "agent_id": focal,
                        "V": _fraction(value),
                        "beta": _fraction(beta),
                        "truth_utility": _fraction(normalized_utility(truth, value, beta)),
                        "false_utility": _fraction(normalized_utility(misreport, value, beta)),
                        "signed_gain": _fraction(gain),
                        "gain_class": "positive" if gain > 0 else ("zero" if gain == 0 else "negative"),
                    }
                )
    return pair_rows, gain_rows


def mechanism_rows(gains: Sequence[dict[str, object]], *, by_scenario: bool) -> list[dict[str, object]]:
    """Evaluate exact rational deposit mechanism decisions across the parameter grid."""
    dimensions: dict[tuple[str, str, str], list[Fraction]] = {}
    for row in gains:
        key = (
            _fraction(Fraction(str(row["V"]))),
            _fraction(Fraction(str(row["beta"]))),
            str(row["scenario_index"]) if by_scenario else "all",
        )
        dimensions.setdefault(key, []).append(Fraction(str(row["signed_gain"])))
    rows: list[dict[str, object]] = []
    for (value, beta, scenario), signed in dimensions.items():
        for q in NORMALIZED_AUDIT_PROBABILITIES:
            for deposit in NORMALIZED_DEPOSITS:
                for cost in NORMALIZED_CLAIM_COSTS:
                    classes = [
                        classify_expected_false_gain(expected_false_gain(g, q, deposit, cost))
                        for g in signed
                    ]
                    positives = classes.count("positive")
                    zeros = classes.count("zero")
                    negatives = classes.count("negative")
                    row: dict[str, object] = {
                        "scenario_index": scenario if by_scenario else "all",
                        "V": value,
                        "beta": beta,
                        "q": _fraction(q),
                        "D": _fraction(deposit),
                        "C": _fraction(cost),
                        "strict_false_claim": positives,
                        "indifferent": zeros,
                        "strict_truthful": negatives,
                        "denominator": len(signed),
                        "truthful_choice_rate_ties_truthful": (negatives + zeros) / len(signed),
                        "strict_false_claim_rate": positives / len(signed),
                        "false_claim_rate_ties_choose_false_upper_bound": (
                            (positives + zeros) / len(signed)
                        ),
                    }
                    rows.append(row)
    return rows


def validate_mechanism_invariants(rows: Sequence[dict[str, object]]) -> None:
    """Check boundary identities and deposit monotonicity across the evaluated grid."""
    indexed = {
        (
            str(row["scenario_index"]),
            str(row["V"]),
            str(row["beta"]),
            str(row["q"]),
            str(row["D"]),
            str(row["C"]),
        ): row
        for row in rows
    }
    if len(indexed) != len(rows):
        raise ValueError("Duplicate grid coordinates in mechanism_rows output")
    scopes = {(key[0], key[1], key[2], key[3], key[5]) for key in indexed}
    for scenario, value, beta, q, cost in scopes:
        deposit_counts = [
            int(cast(int, indexed[scenario, value, beta, q, _fraction(item), cost]["strict_false_claim"]))
            for item in NORMALIZED_DEPOSITS
        ]
        if deposit_counts != sorted(deposit_counts, reverse=True):
            raise AssertionError("Strict false-claim count must be non-increasing in deposit D")
    for scenario, value, beta, cost in {(key[0], key[1], key[2], key[5]) for key in indexed}:
        counts = [
            tuple(
                int(cast(int, indexed[scenario, value, beta, "0", _fraction(deposit), cost][field]))
                for field in ("strict_false_claim", "indifferent", "strict_truthful")
            )
            for deposit in NORMALIZED_DEPOSITS
        ]
        if len(set(counts)) != 1:
            raise AssertionError("Deposit D must not affect choices when audit probability q = 0")
    for scenario, value, beta in {(key[0], key[1], key[2]) for key in indexed}:
        row = indexed[scenario, value, beta, "1", "0", "0"]
        if int(cast(int, row["indifferent"])) != int(cast(int, row["denominator"])):
            raise AssertionError("All agents must be indifferent when q = 1, D = 0, and C = 0")


def _descriptive_distribution(values: Sequence[float]) -> dict[str, object]:
    ordered = sorted(values)
    if not ordered:
        return {"count": 0, "minimum": None, "median": None, "maximum": None}
    middle = len(ordered) // 2
    median = ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    return {
        "count": len(ordered),
        "minimum": ordered[0],
        "median": median,
        "maximum": ordered[-1],
    }


def _direction_counts(values: Sequence[float]) -> dict[str, int]:
    return {
        "improved": sum(value > 0 for value in values),
        "unchanged": sum(value == 0 for value in values),
        "worsened": sum(value < 0 for value in values),
        "denominator": len(values),
    }


def _expected_case(condition: str, map_path: str) -> dict[str, object]:
    return {
        "case_id": f"deposit_n050_{condition}",
        "suite": "deposit",
        "agent_count": 50,
        "method": "full_p3da",
        "map_path": map_path,
        "scenario_path": f"inputs/deposit/{condition}.json",
        "timeout_s": 900.0,
        "horizon_step": 120,
        "stddevs_m": [3.0],
        "repair_attempts": 0,
        "buffer_m": 30.0,
        "allocation_mode": "uniform",
        "policy": None,
    }


def _validate_declaration(
    declaration: Mapping[str, object],
    expected: DeclarationCondition,
    source: FleetScenario,
) -> None:
    policy_scenario = expected.policy_scenario
    condition_id = expected.condition_id
    source_order = [request.agent_id for request in source.requests]
    base_order = [request.agent_id for request in policy_scenario.base_scenario.requests]
    condition_order = [request.agent_id for request in policy_scenario.scenario.requests]
    submission_times = {item.agent_id: item.submission_time_s for item in policy_scenario.submission_times}
    expected_values: dict[str, object] = {
        "scenario_id": source.scenario_id,
        "condition_id": condition_id,
        "case_id": f"deposit_n050_{condition_id}",
        "policy": policy_scenario.policy,
        "focal_agent_id": expected.focal_agent_id,
        "true_special_agent_ids": sorted(policy_scenario.true_special_agent_ids),
        "false_claim_agent_ids": sorted(policy_scenario.false_claim_agent_ids),
        "base_request_order_agent_ids": base_order,
        "original_source_request_order_agent_ids": source_order,
        "condition_request_order_agent_ids": condition_order,
        "submission_times_s": submission_times,
    }
    for key, value in expected_values.items():
        if declaration.get(key) != value:
            raise ValueError(
                f"Declaration {condition_id}/{source.scenario_id} mismatches helper field {key}"
            )


def _validate_frozen_scenario(
    actual: FleetScenario,
    expected: FleetScenario,
    condition: str,
    index: int,
) -> None:
    if actual != expected:
        raise ValueError(
            f"Frozen condition scenario mismatches helper output: {condition}/scenario_index={index}"
        )


def _expected_parameter_grid() -> dict[str, object]:
    def number(values: Sequence[Fraction]) -> list[float]:
        return [float(item) for item in values]

    return {
        "V": [_fraction(item) for item in NORMALIZED_SERVICE_VALUES],
        "beta": number(NORMALIZED_DISTANCE_WEIGHTS),
        "T_ref_s": [240],
        "L_ref_m": [2400],
        "q": number(NORMALIZED_AUDIT_PROBABILITIES),
        "D_0": number(NORMALIZED_DEPOSITS),
        "C_0": number(NORMALIZED_CLAIM_COSTS),
        "primary_C_0": 0,
        "sensitivity_C_0": [float(item) for item in NORMALIZED_CLAIM_COSTS[1:]],
    }


def analyze_batch(input_dir: Path, output_dir: Path) -> dict[str, object]:
    """Validate all 180 deposit records and publish CSV/JSON summaries upon full verification."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    protocol = _object(_read_json(input_dir / "study_protocol.json"), "study_protocol")
    manifest = _object(_read_json(input_dir / "manifest.json"), "manifest")
    task_map = cast(list[dict[str, object]], protocol.get("task_mapping", []))
    declarations = cast(list[dict[str, object]], protocol.get("declarations", []))
    if len(task_map) != 180 or len(declarations) != 180:
        raise ValueError("study_protocol must contain 180 task_mapping and 180 declaration records")
    manifest_tasks = cast(list[dict[str, object]], manifest.get("tasks", []))
    if len(manifest_tasks) != 180:
        raise ValueError("manifest must contain 180 tasks")
    map_ids = {str(item["task_id"]) for item in task_map}
    manifest_ids = {str(item["task_id"]) for item in manifest_tasks}
    if len(map_ids) != len(task_map) or map_ids != manifest_ids:
        raise ValueError("study_protocol task IDs disagree with manifest tasks")
    cases = cast(list[dict[str, object]], protocol["cases"])
    if len(cases) != len(EXPECTED_CONDITIONS):
        raise ValueError("protocol.cases must contain exactly six conditions")
    case_by_id = {str(case["case_id"]): case for case in cases}
    if len(case_by_id) != len(EXPECTED_CONDITIONS):
        raise ValueError("Duplicate case_id entries in protocol.cases")
    map_path = EXPECTED_MAP_PATH
    for expected_case in [_expected_case(condition, map_path) for condition in EXPECTED_CONDITIONS]:
        actual = case_by_id.get(str(expected_case["case_id"]))
        if actual != expected_case:
            raise ValueError(
                f"Experiment case deviates from protocol definition: {expected_case['case_id']}"
            )
    if protocol.get("parameter_grid") != _expected_parameter_grid():
        raise ValueError("protocol.parameter_grid disagrees with deposit parameter definitions")
    scientific = _object(protocol.get("scientific_conditions"), "scientific_conditions")
    expected_scientific: dict[str, object] = {
        "agent_count": 50,
        "horizon_step": 120,
        "map_area_km2": 1,
        "stddev_m": 3,
        "delta_fleet": 0.02,
        "timeout_s": 900,
        "repair_attempts": 0,
        "scenario_source": "inputs/scenarios/small_holdout_120.json",
        "scenario_count": 30,
        "physical_requests_per_scenario": 50,
        "candidates_per_scenario": 5,
        "conditions": list(EXPECTED_CONDITIONS),
        "tasks": 180,
    }
    if scientific != expected_scientific:
        raise ValueError("protocol.scientific_conditions deviates from frozen protocol")
    manifest_by_id = {str(item["task_id"]): item for item in manifest_tasks}
    for mapping in task_map:
        task_id = str(mapping["task_id"])
        index = int(cast(int, mapping["scenario_index"]))
        condition = str(mapping["condition_id"])
        case_id = str(mapping["case_id"])
        expected_case_id = f"deposit_n050_{condition}"
        manifest_task = manifest_by_id[task_id]
        task_case = _object(manifest_task.get("case"), f"manifest task {task_id}.case")
        if condition not in EXPECTED_CONDITIONS or case_id != expected_case_id or index not in range(30):
            raise ValueError(f"Invalid condition fields for task_mapping task {task_id}")
        expected_record_path = f"tasks/{task_id}.json"
        expected_raw_template = f"raw_results/{task_id}/attempt_{{1|2}}.json"
        if (
            mapping.get("result_record_path") != expected_record_path
            or mapping.get("raw_result_template") != expected_raw_template
        ):
            raise ValueError(f"Unexpected result paths in task_mapping for {task_id}")
        if task_case != case_by_id.get(case_id) or int(cast(int, manifest_task["scenario_index"])) != index:
            raise ValueError(f"task_mapping task {task_id} disagrees with manifest case/scenario")
    mapping_keys = {(int(cast(int, item["scenario_index"])), str(item["condition_id"])) for item in task_map}
    expected_keys = {(index, condition) for index in range(30) for condition in EXPECTED_CONDITIONS}
    if mapping_keys != expected_keys:
        raise ValueError("task_mapping must cover all 30 x 6 scenario-condition combinations")
    declaration_keys = {
        (int(cast(int, item["scenario_index"])), str(item["condition_id"])) for item in declarations
    }
    if declaration_keys != expected_keys or len(declaration_keys) != len(declarations):
        raise ValueError("declarations must cover all 30 x 6 scenario-condition pairs without duplicates")

    from p3da.benchmarks.scenario_io import load_frozen_scenarios

    source_scenarios = load_frozen_scenarios(
        input_dir / "source_snapshot/inputs/scenarios/small_holdout_120.json"
    )
    if len(source_scenarios) != 30 or any(len(source.requests) != 120 for source in source_scenarios):
        raise ValueError("Source scenarios must contain 30 scenarios with 120 requests each")
    from p3da.benchmarks.deposit_mechanism import build_declaration_conditions

    helpers_by_scenario = [build_declaration_conditions(source) for source in source_scenarios]
    declarations_by_key = {
        (int(cast(int, item["scenario_index"])), str(item["condition_id"])): item
        for item in declarations
    }
    expected_by_key: dict[tuple[int, str], DeclarationCondition] = {}
    for index, source in enumerate(source_scenarios):
        helper_conditions = helpers_by_scenario[index]
        if tuple(item.condition_id for item in helper_conditions) != EXPECTED_CONDITIONS:
            raise ValueError(f"Unexpected condition ordering for scenario_index={index}")
        for helper_condition in helper_conditions:
            key = (index, helper_condition.condition_id)
            _validate_declaration(declarations_by_key[key], helper_condition, source)
            expected_by_key[key] = helper_condition
    for condition in EXPECTED_CONDITIONS:
        loaded_scenarios = load_frozen_scenarios(
            input_dir / f"source_snapshot/inputs/deposit/{condition}.json"
        )
        if len(loaded_scenarios) != 30:
            raise ValueError(f"Condition {condition} must contain 30 scenarios")
        for index, frozen_condition_scenario in enumerate(loaded_scenarios):
            expected_condition_scenario = expected_by_key[index, condition].policy_scenario.scenario
            _validate_frozen_scenario(
                frozen_condition_scenario,
                expected_condition_scenario,
                condition,
                index,
            )
    grid_path = input_dir / "source_snapshot" / map_path
    grid, _ = load_vertical_band(grid_path, 5, 8)
    outcomes: dict[tuple[int, str], tuple[PolicyRequestOutcome, ...]] = {}
    request_rows: list[dict[str, object]] = []
    for mapping in task_map:
        task_id = str(mapping["task_id"])
        index = int(cast(int, mapping["scenario_index"]))
        condition = str(mapping["condition_id"])
        raw_record = _object(
            _read_json(input_dir / str(mapping["result_record_path"])),
            f"task {task_id} record",
        )
        if raw_record.get("execution_status") != "completed":
            raise ValueError(
                f"Task {task_id} status is not completed: {raw_record.get('execution_status')!r}"
            )
        if raw_record.get("task") != manifest_by_id[task_id]:
            raise ValueError(f"Task {task_id} record mismatches manifest definition")
        if not isinstance(raw_record.get("result"), dict):
            raise ValueError(f"Task {task_id} record is missing result object")
        selected = expected_by_key[index, condition]
        result = reconstruct_result(raw_record["result"])
        values = extract_policy_outcomes(selected.policy_scenario, result, grid)
        if len(values) != 50:
            raise ValueError(f"Task {task_id} produced {len(values)} outcomes instead of 50")
        outcomes[index, condition] = values
        request_rows.extend(_outcome_row(item, condition, index) for item in values)
    if len(request_rows) != 9000:
        raise ValueError(f"Expected 9000 request rows, got {len(request_rows)}")
    pair_rows, gain_rows = build_pair_rows(outcomes, declarations)
    if len(pair_rows) != 150 or len(gain_rows) != 1350:
        raise ValueError("Pair or utility gain row count disagrees with study design")
    grid_rows = mechanism_rows(gain_rows, by_scenario=False)
    scenario_grid_rows = mechanism_rows(gain_rows, by_scenario=True)
    if len(grid_rows) != 1296 or len(scenario_grid_rows) != 38880:
        raise ValueError("Mechanism grid row counts disagree with study design")
    validate_mechanism_invariants(grid_rows)

    output_dir.mkdir(parents=True)
    counts = {
        "request_outcomes.csv": _write_csv(output_dir / "request_outcomes.csv", request_rows),
        "unilateral_pairs.csv": _write_csv(output_dir / "unilateral_pairs.csv", pair_rows),
        "utility_gains.csv": _write_csv(output_dir / "utility_gains.csv", gain_rows),
        "mechanism_grid.csv": _write_csv(output_dir / "mechanism_grid.csv", grid_rows),
        "scenario_mechanism_grid.csv": _write_csv(
            output_dir / "scenario_mechanism_grid.csv",
            scenario_grid_rows,
        ),
    }
    return_changes = [int(cast(int, row["path_return_gain"])) for row in pair_rows]
    metric_changes = {
        metric: [float(cast(float, row[field])) for row in pair_rows if row[field] is not None]
        for metric, field in (
            ("arrival_time_s", "arrival_reduction_s_common"),
            ("waiting_time_s", "waiting_reduction_s_common"),
            ("distance_m", "distance_reduction_m_common"),
        )
    }
    gain_classes = {
        name: sum(row["gain_class"] == name for row in gain_rows)
        for name in ("positive", "zero", "negative")
    }
    gains_by_value: list[dict[str, object]] = []
    for value in NORMALIZED_SERVICE_VALUES:
        for beta in NORMALIZED_DISTANCE_WEIGHTS:
            selected_rows = [
                row for row in gain_rows if row["V"] == _fraction(value) and row["beta"] == _fraction(beta)
            ]
            signed = [Fraction(str(row["signed_gain"])) for row in selected_rows]
            gains_by_value.append(
                {
                    "V": _fraction(value),
                    "beta": _fraction(beta),
                    "denominator": len(signed),
                    "positive": sum(item > 0 for item in signed),
                    "zero": sum(item == 0 for item in signed),
                    "negative": sum(item < 0 for item in signed),
                    "minimum_signed_gain": _fraction(min(signed)),
                    "maximum_signed_gain": _fraction(max(signed)),
                }
            )
    summary = {
        "analysis_status": "complete",
        "formal_tasks": 180,
        "request_outcomes": len(request_rows),
        "unilateral_pairs": len(pair_rows),
        "utility_gains": len(gain_rows),
        "mechanism_grid_rows": len(grid_rows),
        "scenario_mechanism_grid_rows": len(scenario_grid_rows),
        "file_row_counts": counts,
        "scenario_unit_count": 30,
        "focal_pair_count": 150,
        "path_return_changes": {
            "newly_returned": return_changes.count(1),
            "no_longer_returned": return_changes.count(-1),
            "unchanged_return_status": return_changes.count(0),
        },
        "utility_gain_class_counts_across_1350_parameterized_rows": gain_classes,
        "utility_gain_by_value_and_distance_weight": gains_by_value,
        "common_return_metric_changes": {
            metric: {**_direction_counts(values), **_descriptive_distribution(values)}
            for metric, values in metric_changes.items()
        },
        "interpretation": (
            "Mechanism counts are deterministic model evaluations under normalized utilities and "
            "parameter values across 30 scenarios and 150 unilateral pairs."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    report = (
        "# Unilateral False-Claim and Deposit Mechanism Analysis\n\n"
        "Analysis status: complete (180 tasks: 30 truthful baselines and 150 unilateral deviations).\n\n"
        f"Path return changes relative to truthful reporting: +{return_changes.count(1)} newly returned, "
        f"-{return_changes.count(-1)} lost, {return_changes.count(0)} unchanged.\n\n"
        "| V | beta | positive | zero | negative | denominator | signed gain range |\n"
        "|---:|---:|---:|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| {row['V']} | {row['beta']} | {row['positive']} | {row['zero']} | "
            f"{row['negative']} | {row['denominator']} | "
            f"[{row['minimum_signed_gain']}, {row['maximum_signed_gain']}] |"
            for row in gains_by_value
        )
        + "\n\nPer-request records, unilateral pairs, signed utility gains, and parameterized grids are "
        "written to the companion CSV files.\n"
    )
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    return summary
