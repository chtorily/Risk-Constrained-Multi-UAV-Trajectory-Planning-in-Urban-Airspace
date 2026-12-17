"""Compare fresh P3DA outputs against reference manuscript fingerprints."""

from __future__ import annotations
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
from p3da.runtime.jsonio import JsonValue
from p3da.runtime.paths import PathResolver




def canonical_sha256(obj: JsonValue) -> str:
    """Compute canonical SHA-256 hex digest of a JSON-serializable structure."""

    encoded = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def fingerprint_record(batch: str, record: dict[str, JsonValue]) -> dict[str, JsonValue]:
    """Extract deterministic fingerprint metrics from one completed task file."""

    if record["execution_status"] != "completed":
        raise ValueError("Failed or incomplete execution cannot be fingerprinted as completed.")
    task = record["task"]
    result = record["result"]
    other = {
        key: val
        for key, val in result.items()
        if key
        not in (
            "solver_runtime_s",
            "offline_risk_audit_runtime_s",
            "path_evidence",
            "per_agent_risk_audits",
        )
    }
    iterations = result.get("risk_allocation_iterations") or []
    if iterations:
        other["risk_allocation_iterations"] = [
            {key: val for key, val in item.items() if key != "elapsed_total_s"}
            for item in iterations
        ]
    return {
        "batch": batch,
        "task": task["task_id"],
        "task_hash": canonical_sha256(task),
        "seed": result["seed"],
        "method": result["method"],
        "status": result["status"],
        "complete": int(result["scene_complete"]),
        "qualified": int(result["risk_qualified_complete"]),
        "timeout": int(result["timed_out"]),
        "paths": result["planned_agents"],
        "path_hash": canonical_sha256(result["path_evidence"]),
        "audit_hash": canonical_sha256(result["per_agent_risk_audits"]),
        "other_result_hash": canonical_sha256(other),
        "timeout_s": task["case"]["timeout_s"],
        "solver_s": result["solver_runtime_s"],
        "audit_s": result["offline_risk_audit_runtime_s"],
        "iteration_times_s": json.dumps([item.get("elapsed_total_s") for item in iterations]),
    }


def read(path: Path) -> dict[str, JsonValue]:
    """Load UTF-8 JSON from path."""

    return json.loads(path.read_text(encoding="utf-8-sig"))


def is_deadline_boundary_drift(
    now: dict[str, JsonValue],
    old: dict[str, str],
    changed: list[str],
) -> bool:
    """Classify minor timeout/completion flips caused by host clock differences near deadline."""

    timeout_related = {"status", "complete", "qualified", "timeout", "paths", "path_hash", "audit_hash", "other_result_hash"}
    if not changed or not set(changed) <= timeout_related:
        return False
    if str(now["task_hash"]) != old["task_hash"] or str(now["seed"]) != old["seed"]:
        return False
    budget_s = float(now["timeout_s"])
    old_timeout = int(old["timeout"])
    new_timeout = int(now["timeout"])
    old_s = float(old["solver_s"])
    new_s = float(now["solver_s"])
    near_old = abs(old_s - budget_s) <= 0.05 * budget_s
    near_new = abs(new_s - budget_s) <= 0.05 * budget_s
    return (old_timeout == 1 or new_timeout == 1) and (near_old or near_new)


def main(argv: list[str] | None = None) -> int:
    """Compare selected completed runs against data/fingerprints/historical_fingerprints.csv."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Output directory containing selection.json")
    parser.add_argument(
        "--strict-wall-timeout",
        "--strict-deadline",
        action="store_true",
        help="Treat wall-clock boundary timeout flips as failures too.",
    )
    parser.add_argument(
        "--skip-integrity-check",
        action="store_true",
        help="Compare task fingerprints even when study_sha256 differs from integrity.json.",
    )
    args = parser.parse_args(argv)
    ref_csv = PathResolver().fingerprints_path()
    with ref_csv.open(encoding="utf-8", newline="") as handle:
        baseline = {(row["batch"], row["task"]): row for row in csv.DictReader(handle)}
    if len(baseline) != 9510:
        raise ValueError(f"Expected 9510 reference rows in {ref_csv}, found {len(baseline)}")

    changes: list[dict[str, JsonValue]] = []
    counts: Counter[str] = Counter()
    from p3da.verification.integrity import integrity
    selection=read(args.run / "selection.json")
    if (
        not args.skip_integrity_check
        and selection.get("study_sha256") != integrity(PathResolver().root)
    ):
        raise ValueError("Selection study_sha256 does not match integrity.json")
    listed=selection["task_ids"]
    ignored = {"solver_s", "audit_s", "iteration_times_s", "timeout_s"}
    for batch, tasks in listed.items():
        if batch not in ("base", "cbs", "diagonal", "deposit", "ira") or len(set(tasks)) != len(tasks):
            raise ValueError(f"Invalid selection batch entry: {batch}")
        for task in tasks:
            old = baseline.get((batch,task),dict.fromkeys(("solver_s","audit_s","iteration_times_s"),""))
            path = args.run / batch / "tasks" / f"{task}.json"
            row: dict[str, JsonValue] = {
                "batch": batch,
                "task": task,
                "reference_solver_s": old["solver_s"],
                "current_solver_s": "",
                "reference_audit_s": old["audit_s"],
                "current_audit_s": "",
                "changed_fields": "",
                "reference_iteration_times_s": old["iteration_times_s"],
                "current_iteration_times_s": "",
            }
            verdict = "missing"
            if (batch,task) not in baseline:
                verdict="unknown_task"
            elif path.is_file():
                record = read(path)
                verdict = str(record["execution_status"])
                if verdict == "completed":
                    now = fingerprint_record(batch, record)
                    row.update(
                        current_solver_s=now["solver_s"],
                        current_audit_s=now["audit_s"],
                        current_iteration_times_s=now["iteration_times_s"],
                    )
                    changed = [
                        key
                        for key, val in now.items()
                        if key not in ignored and str(val) != old[key]
                    ]
                    row["changed_fields"] = "|".join(changed)
                    if not changed:
                        verdict = "same_except_timing"
                    elif is_deadline_boundary_drift(now, old, changed):
                        verdict = "deadline_boundary_drift"
                    else:
                        verdict = "different"
            row["verdict"] = verdict
            counts[verdict] += 1
            changes.append(row)

    if not changes:
        raise ValueError("Empty selection in selection.json")
    output = args.run / "comparison.csv"
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(changes[0]))
        writer.writeheader()
        writer.writerows(changes)

    print(
        f"Compared {len(changes)} planning records against {len(baseline)} reference rows: "
        f"{dict(counts)}",
        flush=True,
    )
    print(output, flush=True)
    failures = counts["different"] + counts["missing"] + (
        counts["deadline_boundary_drift"] if args.strict_wall_timeout else 0
    )
    other_bad = sum(
        count
        for label, count in counts.items()
        if label not in ("same_except_timing", "deadline_boundary_drift")
    )
    return int((failures + other_bad) > 0)



digest = canonical_sha256


_is_deadline_boundary_flip = is_deadline_boundary_drift

if __name__ == "__main__":
    raise SystemExit(main())


values=fingerprint_record
