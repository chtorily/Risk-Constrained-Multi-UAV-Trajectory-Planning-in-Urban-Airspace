"""Generate manuscript counts, matched tests, and integrity audits from task records."""

from __future__ import annotations
from collections import defaultdict
import csv
from functools import lru_cache
import json
from pathlib import Path
from p3da.runtime.jsonio import JsonValue
from p3da.runtime.paths import PathResolver
import p3da.stats.paired_tests as mt
import p3da.reporting.outcome_table as summarize
from p3da.verification.integrity import integrity as integrity




DEFAULT_FLEET_RISK_BUDGET = 0.02


METHODS = {
    "independent_astar": "Independent A*",
    "cooperative_astar": "Cooperative A*",
    "continuous_whca_star": "WHCA*",
    "prioritized_kinodynamic_sipp": "Prioritized SIPP",
    "continuous_cbs": "CBS",
    "continuous_ecbs_w1.2": "ECBS (w=1.2)",
    "continuous_pbs": "PBS",
    "full_p3da": "Full",
    "risk_off_p3da": "NoRisk",
    "cooperative_astar_repair": "Cooperative A* (repair control)",
    "risk_aware_pbs": "Risk-aware PBS",
    "risk_aware_cbs": "Risk-aware CBS",
}


from p3da.reporting.table_registry import LEGACY_NAMES, write_table_map
REPORT_FILES = (*LEGACY_NAMES, *LEGACY_NAMES.values(), "buffer_pairs.csv", "manuscript_table_map.json")


def read(path: Path) -> JsonValue:
    """Load UTF-8 JSON from disk."""

    return json.loads(path.read_text(encoding="utf-8-sig"))


def target(row: dict[str, JsonValue]) -> dict[str, JsonValue] | None:
    """Return the unique table-comparison case represented by a frozen task record."""

    selected = [
        case
        for case in (row["case"], *row["case_aliases"])
        if case["suite"] in ("fairness", "risk_cbs")
        or (case["suite"] == "risk_baseline" and case["method"] == "risk_aware_pbs")
    ]
    if len(selected) > 1:
        raise ValueError(f"Multiple table targets attached to task {row['task_id']}")
    return selected[0] if selected else None


def export(path: Path, items: list[dict[str, JsonValue]]) -> None:
    """Write a non-empty list of row mappings atomically to UTF-8 CSV."""

    if not items:
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = list(dict.fromkeys(key for row in items for key in row))
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(items)
    tmp_path.replace(path)


def _clear_stale_reports(result_dir: Path) -> None:
    """Remove stale report CSVs before regenerating a fresh report set."""

    for name in REPORT_FILES:
        candidate = result_dir / name
        if candidate.is_file():
            candidate.unlink()


@lru_cache(maxsize=16)
def seeds(file_path: Path) -> list[int]:
    """Return the ordered list of scenario seeds stored in a frozen scenario file."""

    return [int(item["seed"]) for item in read(file_path)["scenarios"]]


def _verify_risk_qualified_record(result: dict[str, JsonValue], task_path: Path) -> None:
    """Cross-check risk qualification against fleet completeness, union bound, and offline audit."""

    if result["risk_qualified_complete"]:
        if not result["scene_complete"]:
            raise ValueError(f"Qualified fleet must be scene_complete: {task_path}")
        if int(result["planned_agents"]) != int(result["agent_count"]):
            raise ValueError(f"Qualified fleet has incomplete planned_agents: {task_path}")
        if float(result["fleet_union_bound"]) > DEFAULT_FLEET_RISK_BUDGET + 1e-12:
            raise ValueError(
                f"Qualified fleet exceeds delta_fleet={DEFAULT_FLEET_RISK_BUDGET}: {task_path}"
            )
        if not bool(result["all_offline_risk_audits_accepted"]):
            raise ValueError(f"Qualified fleet lacks accepted offline audits: {task_path}")


def write_tables(root: Path, groups: dict[str, list[dict[str, JsonValue]]], home: Path, legacy_table_names: bool = False) -> None:
    """Aggregate completed planning tasks under root into manuscript CSV tables."""
    resolver = PathResolver(home)

    @lru_cache(maxsize=None)
    def scenario_seeds(key: str) -> list[int]:
        """Verify each frozen scenario file once per report."""
        return seeds(resolver.resolve(key))


    result_dir = root / "reports"
    _clear_stale_reports(result_dir)
    write_table_map(result_dir)
    outcomes: list[dict[str, JsonValue]] = []
    timings: list[dict[str, JsonValue]] = []
    bits: dict[str, dict[str, JsonValue]] = {}
    qualified_paths_by_key: dict[tuple[int, str, str, int], int] = defaultdict(int)
    executions: dict[tuple[str, str], dict[str, int]] = defaultdict(
        lambda: {"scenes": 0, "complete": 0, "qualified": 0, "timeout": 0, "returned_paths": 0}
    )

    for key, rows in groups.items():
        if not rows:
            continue
        if read(root / key / "manifest.json")["tasks"] != rows:
            raise ValueError(f"Task manifest mismatch in batch {key}")
        for task in rows:
            task_path = root / key / "tasks" / f"{task['task_id']}.json"
            record = read(task_path)
            if (
                record["task"] != task
                or record["execution_status"] != "completed"
                or not isinstance(record.get("result"), dict)
            ):
                raise ValueError(f"Unresolved or mismatched task execution: {task_path}")
            result = record["result"]
            case = task["case"]
            scene_idx = int(task["scenario_index"])
            if (
                result["method"] != case["method"]
                or result["agent_count"] != case["agent_count"]
                or result["seed"] != scenario_seeds(case["scenario_path"])[scene_idx]
                or any(
                    type(result[flag]) is not bool
                    for flag in ("scene_complete", "risk_qualified_complete", "timed_out")
                )
            ):
                raise ValueError(f"Invalid endpoint, seed, or method in {task_path}")
            _verify_risk_qualified_record(result, task_path)

            for alias in (case, *task["case_aliases"]):
                bucket = executions[(key, alias["case_id"])]
                bucket["scenes"] += 1
                bucket["complete"] += int(result["scene_complete"])
                bucket["qualified"] += int(result["risk_qualified_complete"])
                bucket["timeout"] += int(result["timed_out"])
                bucket["returned_paths"] += int(result["planned_agents"])

            if key == "base":
                bits[task["task_id"]] = {
                    field: result[field]
                    for field in ("scene_complete", "risk_qualified_complete", "seed")
                }

            selected = target(task)
            if selected is None:
                continue
            method_label = METHODS[selected["method"]]
            repairs = (
                "-" if method_label in summarize.BASELINES else str(selected["repair_attempts"])
            )
            deadline_s = int(selected["timeout_s"])
            if result["risk_qualified_complete"]:
                qualified_paths_by_key[(selected["agent_count"], method_label, repairs, deadline_s)] += int(
                    result["planned_agents"]
                )
            row_header = {
                "fleet_size": selected["agent_count"],
                "method": method_label,
                "repairs": repairs,
                "deadline_s": deadline_s,
                "scene": scene_idx,
            }
            outcomes.append({
                **row_header,
                "seed": result["seed"],
                "complete": int(result["scene_complete"]),
                "qualified": int(result["risk_qualified_complete"]),
                "timeout": int(result["timed_out"]),
            })
            timings.append({
                **row_header,
                "solver_status": result["status"],
                "returned_paths": result["planned_agents"],
                "solver_s": result["solver_runtime_s"],
                "offline_audit_s": result["offline_risk_audit_runtime_s"],
                "low_level_expanded": result["low_level_expanded"],
                "high_level_generated": result["high_level_generated"],
                "high_level_expanded": result["high_level_expanded"],
                "batch": key,
                "task_id": task["task_id"],
            })

    export(
        result_dir / "case_execution_counts.csv",
        [{"batch": batch, "case_id": case_id, **stats} for (batch, case_id), stats in sorted(executions.items())],
    )
    export(result_dir / "scene_outcomes.csv", outcomes)
    export(result_dir / "solver_timing.csv", timings)
    if outcomes:
        counts(
            result_dir,
            mt.read_csv(result_dir / "scene_outcomes.csv"),
            bits,
            home,
            qualified_paths_by_key=qualified_paths_by_key,
        )
    write_table_map(result_dir,legacy_table_names)
    print(f"Validated {sum(map(len, groups.values()))} planning records ({len(outcomes)} study rows).", flush=True)


def counts(
    dest: Path,
    rows: list[dict[str, JsonValue]],
    bits: dict[str, dict[str, JsonValue]],
    home: Path,
    *,
    qualified_paths_by_key: dict[tuple[int, str, str, int], int] | None = None,
) -> None:
    """Summarize settings, accepted paths, deadlines and prespecified Holm comparisons."""

    buckets: dict[tuple[int, str, str, int], dict[int, dict[str, JsonValue]]] = defaultdict(dict)
    for row in rows:
        key = (int(row["fleet_size"]), str(row["method"]), str(row["repairs"]), int(row["deadline_s"]))
        scene_idx = int(row["scene"])
        if scene_idx in buckets[key] or not 0 <= scene_idx < 30:
            raise ValueError(f"Repeated or invalid scene index: {scene_idx}")
        buckets[key][scene_idx] = row

    study = summarize.study_settings()
    if not set(buckets) <= study:
        raise ValueError("Outcomes contain unknown study setting.")
    complete = {key for key, bucket in buckets.items() if len(bucket) == 30}
    summary = [
        {
            "fleet_size": n,
            "method": method,
            "repairs": cap,
            "deadline_s": deadline,
            "scenes": len(bucket),
            "complete": sum(int(item["complete"]) for item in bucket.values()),
            "qualified": sum(int(item["qualified"]) for item in bucket.values()),
            "timeout": sum(int(item["timeout"]) for item in bucket.values()),
        }
        for (n, method, cap, deadline), bucket in sorted(buckets.items())
    ]
    export(dest / "setting_outcome_counts.csv", summary)
    totals = {
        (row["fleet_size"], row["method"], row["repairs"], row["deadline_s"]): row
        for row in summary
    }
    if complete == study:
        summarize.summarize(dest / "scene_outcomes.csv", False)

    scale_rows = []
    for n in (10, 20, 30, 40, 50, 100):
        target_key = (n, "Full", "5", 900 if n == 100 else 180)
        if target_key in complete:
            rec = totals[target_key]
            accepted = (
                qualified_paths_by_key[target_key]
                if qualified_paths_by_key is not None and target_key in qualified_paths_by_key
                else n * rec["qualified"]
            )
            scale_rows.append({
                "fleet_size": n,
                "deadline_s": target_key[-1],
                "scenes": rec["scenes"],
                "complete": rec["complete"],
                "qualified": rec["qualified"],
                "accepted_paths": accepted,
            })
    if len(scale_rows) == 6:
        export(dest / "full_p3da_accepted_paths.csv", scale_rows)

    if {setting for setting in study if not setting.method.startswith("Risk-aware")} <= complete:
        table19_rows = []
        for n, method, cap, deadline in sorted(complete):
            if deadline != 180:
                continue
            item: dict[str, JsonValue] = {"fleet_size": n, "method": method, "repairs": cap}
            for t_s in (180, 900):
                cell = totals[(n, method, cap, t_s)]
                for metric in ("complete", "qualified", "timeout"):
                    item[f"{metric}_{t_s}"] = cell[metric]
            table19_rows.append(item)
        if len(table19_rows) != 78:
            raise ValueError(f"Expected 78 deadline comparison rows, got {len(table19_rows)}")
        export(dest / "deadline_sensitivity_counts.csv", table19_rows)

    if not {(n, method, "0", 900) for n in mt.COUNTS for method in mt.METHODS} <= complete:
        return

    tests = mt.target_tests(rows)
    extras = read(PathResolver(home).primary_holm_comparisons())
    if all(task_id in bits for entry in extras for pair in entry["pairs"] for task_id in pair):
        for entry in extras:
            pairs = entry["pairs"]
            if len(pairs) != 30 or any(bits[left]["seed"] != bits[right]["seed"] for left, right in pairs):
                raise ValueError(f"Invalid Holm comparison pair in primary_holm_comparisons.json index {entry['index']}")
            endpoint = entry["endpoint"]
            stat = mt.exact_mcnemar(
                (bits[left][endpoint] for left, _ in pairs),
                (bits[right][endpoint] for _, right in pairs),
            )
            extra_row: dict[str, JsonValue] = {
                "family": "primary",
                "comparison_id": f"ref_{entry['index']}",
                "endpoint": endpoint,
                "pair_source": "study_family_manifest",
                **stat,
            }
            for meta_key in (
                "suite",
                "fleet_size",
                "left_case_id",
                "right_case_id",
                "left_method",
                "right_method",
                "timeout_s",
                "repair_attempts",
                "left_buffer_m",
                "right_buffer_m",
                "left_allocation_mode",
                "right_allocation_mode",
            ):
                if meta_key in entry:
                    extra_row[meta_key] = entry[meta_key]
            tests.append(extra_row)

    for family, required in mt.HOLM_FAMILY_SIZES.items():
        group = [test for test in tests if test["family"] == family]
        for test in group:
            test["family_size"] = required
            test["available"] = len(group)
        if len(group) == required:
            adjusted = mt.holm([record["p_exact"] for record in group])
            for test, q_val in zip(group, adjusted):
                test["p_holm"] = q_val

    export(dest / "preregistered_holm_tests.csv", tests)
    table27_rows = []
    for n in mt.COUNTS:
        row: dict[str, JsonValue] = {"fleet_size": n}
        for method in mt.METHODS:
            row[method] = totals[(n, method, "0", 900)]["qualified"]
        for method in ("Risk-aware PBS", "Risk-aware CBS"):
            row[f"holm_{method}"] = next(
                test["p_holm"]
                for test in tests
                if test.get("method") == method
                and test["fleet_size"] == n
                and test["endpoint"] == "qualified"
            )
        table27_rows.append(row)
    target_name = "risk_aware_baseline_counts.csv" if len(tests) == 222 else "risk_aware_baseline_counts.partial.csv"
    export(dest / target_name, table27_rows)


from p3da.verification.integrity import integrity as integrity
