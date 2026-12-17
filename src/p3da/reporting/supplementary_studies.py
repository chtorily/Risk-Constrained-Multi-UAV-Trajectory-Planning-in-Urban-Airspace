"""Post-process the exact-buffer, deposit, and risk-allocation studies."""

from __future__ import annotations
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
from p3da.runtime.jsonio import JsonValue
from p3da.runtime.paths import PathResolver
from p3da.reporting.manuscript_tables import export
from p3da.reporting.manuscript_tables import read




MAP_AREA_KM2: dict[str, float] = {
    "data/maps/futian_density_normalized_n010_20m_300m.json": 1.0,
    "data/maps/futian_operating_envelope_n100_3perkm2_20m_300m.json": 33.4084,
}


def pin_file(src: Path, dst: Path) -> None:
    """Copy a frozen input snapshot file and verify byte equality."""

    dst.parent.mkdir(exist_ok=True, parents=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    if src.read_bytes() != dst.read_bytes():
        raise ValueError(f"Stale input snapshot differs from source at {dst}")


def inputs(batch: Path, home: Path, rows: list[dict[str, JsonValue]], additional: tuple[str, ...] = ()) -> None:
    """Snapshot all required scenario and map files into a batch's source_snapshot tree."""

    for rel in {row["case"]["scenario_path"] for row in rows}.union(additional):
        pin_file(PathResolver(home).resolve(rel), batch / "source_snapshot" / rel)


def _portable_reference(batch: Path, reference: Path) -> str:
    """Encode the reference batch path portably relative to batch when possible."""

    try:
        return Path(os.path.relpath(reference.resolve(), batch.resolve())).as_posix()
    except ValueError:
        return reference.resolve().as_posix()


def study(batch: Path, home: Path, reference: Path) -> None:
    """Materialize and verify study_protocol.json for a dependent analysis batch."""

    description = read(PathResolver(home).experiment_protocol(batch.name))
    if batch.name == "ira":
        description["reference"] = _portable_reference(batch, reference)
    path = batch / "study_protocol.json"
    if not path.exists():
        tmp_path = path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(description, ensure_ascii=True, indent=2) + "\n", encoding="utf-8")
        tmp_path.replace(path)
    if read(path) != description:
        raise ValueError(f"Inconsistent study protocol at {path}")


def write_diagonal_buffer_tables(root: Path, rows: list[dict[str, JsonValue]]) -> None:
    """Compare rounded 28.3 m and exact 20*sqrt(2) m fixed-buffer results (Table 20)."""

    details: list[dict[str, JsonValue]] = []
    totals: dict[tuple[float, int], list[dict[str, JsonValue]]] = defaultdict(list)
    for task in rows:
        new_rec = read(root / "diagonal/tasks" / f"{task['task_id']}.json")
        old_rec = read(root / "base/tasks" / f"{task['task_id'].removeprefix('r3_')}.json")
        left, right = old_rec["task"]["case"], new_rec["task"]["case"]
        omit = {"case_id", "buffer_m"}
        if (
            {k: v for k, v in left.items() if k not in omit}
            != {k: v for k, v in right.items() if k not in omit}
            or left["buffer_m"] != 28.3
            or right["buffer_m"] != 20 * math.sqrt(2)
            or any(rec["execution_status"] != "completed" for rec in (old_rec, new_rec))
            or old_rec["task"]["scenario_index"] != task["scenario_index"]
        ):
            raise ValueError("Unmatched fixed-buffer comparison pair")
        old_res, new_res = old_rec["result"], new_rec["result"]
        if (old_res["scenario_id"], old_res["seed"]) != (new_res["scenario_id"], new_res["seed"]):
            raise ValueError("Scenario identity mismatch between 28.3 m and exact diagonal runs")
        rejected = any(
            code.startswith("initial_configuration_separation_infeasible")
            for code in old_res["failure_codes"]
        )
        resolver = PathResolver()
        map_path = resolver.portable_relpath(resolver.resolve(left["map_path"],verify=False))
        if map_path not in MAP_AREA_KM2:
            raise ValueError(f"Unknown operating envelope map for area lookup: {map_path}")
        area = MAP_AREA_KM2[map_path]
        pair_row = {
            "area_km2": area,
            "fleet_size": left["agent_count"],
            "scene": task["scenario_index"],
            "seed": old_res["seed"],
            "initial_rejection_28_3": int(rejected),
            "complete_28_3": int(old_res["scene_complete"]),
            "qualified_28_3": int(old_res["risk_qualified_complete"]),
            "complete_exact": int(new_res["scene_complete"]),
            "qualified_exact": int(new_res["risk_qualified_complete"]),
            "recovered_complete": int(rejected and new_res["scene_complete"]),
            "recovered_qualified": int(rejected and new_res["risk_qualified_complete"]),
        }
        details.append(pair_row)
        totals[(area, left["agent_count"])].append(pair_row)

    export(root / "reports/buffer_pairs.csv", details)
    summary = [
        {
            "area_km2": area,
            "fleet_size": count,
            "scenes": len(group),
            **{
                col: sum(item[col] for item in group)
                for col in list(group[0])[4:]
            },
        }
        for (area, count), group in sorted(totals.items())
    ]
    target_name = "diagonal_buffer_counts.csv" if len(rows) == 240 else "diagonal_buffer_counts.partial.csv"
    export(root / "reports" / target_name, summary)


def deposit(root: Path, home: Path, rows: list[dict[str, JsonValue]]) -> None:
    """Analyze completed deposit-mechanism tasks into batch/analysis."""

    from p3da.analysis.false_claim_deposit import analyze_batch

    batch = root / "deposit"
    study(batch, home, root / "base")
    inputs(batch, home, rows, ("inputs/scenarios/small_holdout_120.json", rows[0]["case"]["map_path"]))
    dest = batch / "analysis"
    if dest.exists():
        shutil.rmtree(dest)
    result = analyze_batch(batch, dest)
    if result["analysis_status"] != "complete":
        raise RuntimeError("Deposit analysis incomplete")


def allocation(root: Path, home: Path, rows: list[dict[str, JsonValue]]) -> None:
    """Analyze completed iterative risk allocation (IRA) tasks into batch/analysis."""

    from p3da.analysis.iterative_risk_allocation import analyze

    batch = root / "ira"
    study(batch, home, root / "base")
    inputs(batch, home, rows)
    dest = batch / "analysis"
    if dest.exists():
        shutil.rmtree(dest)
    result = analyze(batch, dest)
    if result["analysis_status"] != "complete":
        raise RuntimeError("Allocation analysis incomplete")


snapshot_batch_inputs=inputs
materialize_study_protocol=study
analyze_deposit_batch=deposit
analyze_ira_batch=allocation

buffer_table = write_diagonal_buffer_tables
