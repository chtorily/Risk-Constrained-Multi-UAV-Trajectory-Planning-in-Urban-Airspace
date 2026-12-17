"""Cross-platform reproduction runner for P3DA planning, auditing, and statistical tables."""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys

from p3da.benchmarks.schema import task_from_record
from p3da.benchmarks.suites import SUITE_TASK_COUNTS, SUITES, task_matches_suite
import p3da.runtime.cpu_affinity as affinity
from p3da.runtime.jsonio import JsonValue, publish_json_once
from p3da.runtime.locking import exclusive_run_lock
from p3da.runtime.paths import PathResolver

HOME = Path(__file__).resolve().parents[3]


def read(path: Path) -> JsonValue:
    """Load UTF-8 JSON from disk."""

    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path: Path, value: JsonValue) -> None:
    """Atomically write a JSON artifact, verifying identity if it already exists."""

    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        if read(path) != value:
            raise ValueError(f"Output mismatch at {path}. Choose a fresh output directory.")
        return
    from p3da.runtime.jsonio import publish_json_once as _publish_once

    _publish_once(path, value)


def _parse_cpu_list(raw: str | None) -> tuple[int, ...]:
    """Resolve explicit CPU list or auto-discover eligible compute cores."""

    if raw is None or raw.strip().lower() == "auto":
        return affinity.discover_compute_cpus(
            prefer_performance_cores=True,
            allow_single_class=True,
        )
    parts = tuple(int(item.strip()) for item in raw.split(",") if item.strip())
    if not parts or any(cpu < 0 for cpu in parts):
        raise ValueError(f"Invalid CPU list specification: {raw!r}")
    return tuple(sorted(set(parts)))


def bind_cpus(cpu_spec: str | None) -> tuple[int, ...]:
    """Pin the current process to target CPUs so workers inherit the mask."""

    pool = _parse_cpu_list(cpu_spec)
    affinity.pin_current_process(pool)
    return pool


def plan(batch: Path, rows: list[dict[str, JsonValue]], workers: int, timeout_scale: float) -> None:
    """Execute all tasks in one batch directory and check completion status."""

    import p3da.runtime.scheduler as engine


    if not rows:
        return
    tasks = tuple(map(task_from_record, rows))
    if engine.run_tasks(tasks, batch, workers, repository_root=HOME, timeout_scale=timeout_scale) != 0:
        raise RuntimeError(f"Planning batch stopped before completion: {batch}")
    status = read(batch / "progress.json")
    if status.get("stopped") or status.get("execution_status_counts") != {"completed": len(rows)}:
        raise RuntimeError(f"Incomplete planning batch: {batch}")


def compare_cbs(root: Path, groups: dict[str, list[dict[str, JsonValue]]], planning: bool) -> None:
    """Run paired risk-aware CBS versus reference analysis on base and cbs batches."""

    from p3da.analysis.risk_cbs_comparison import analyze as analyze_cbs, write_analysis

    for name, rows in groups.items():
        if name not in ("base", "cbs"):
            continue
        for rel in {row["case"]["scenario_path"] for row in rows}:
            src = PathResolver(HOME).resolve(rel)
            dst = root / name / "source_snapshot" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)
            if dst.read_bytes() != src.read_bytes():
                raise ValueError(f"Scenario snapshot mismatch at {dst}")

    protocol = read(PathResolver(HOME).experiment_protocol("cbs"))
    protocol["reference"] = "../base"
    save(root / "cbs/study_protocol.json", protocol)
    result = analyze_cbs(root / "cbs", root / "base", planning_only=planning)
    write_analysis(root / "cbs" / ("planning_analysis" if planning else "analysis"), result)
    if result["analysis_status"] != "complete":
        raise RuntimeError("CBS comparison analysis did not reach complete status.")


def analyze(
    root: Path,
    groups: dict[str, list[dict[str, JsonValue]]],
    full: bool,
    *,
    legacy_table_names: bool = False,
) -> None:
    """Build manuscript CSV tables and applicable downstream study analyses."""

    import p3da.reporting.supplementary_studies as additional
    from p3da.reporting.manuscript_tables import write_tables

    write_tables(root, groups, HOME, legacy_table_names=legacy_table_names)
    if groups.get("diagonal"):
        additional.buffer_table(root, groups["diagonal"])
    deposit_rows = groups.get("deposit", [])
    if len(deposit_rows) == 180:
        additional.deposit(root, HOME, deposit_rows)
    elif deposit_rows:
        print(
            f"Notice: skipping full deposit-mechanism analysis because only "
            f"{len(deposit_rows)} of 180 deposit tasks were selected.",
            flush=True,
        )
    if not full:
        return
    from p3da.analysis.campaign import analyze_run, write_analysis

    summary = analyze_run(root / "base")
    write_analysis(root / "base/analysis", summary)
    if summary["analysis_status"] != "complete":
        raise RuntimeError("Base campaign analysis incomplete.")
    compare_cbs(root, groups, True)


def sample(root: Path, groups: dict[str, list[dict[str, JsonValue]]], full: bool) -> None:
    """Run Monte Carlo trajectory error sampling and summary statistics."""

    import p3da.analysis.separation_sampling as stats
    import p3da.runtime.scheduler as engine
    import p3da.benchmarks.separation_sampling_runner as sampling
    from p3da.runtime.progress import read_sampling_progress


    for key, rows in groups.items():
        if key not in ("base", "cbs") or not rows:
            continue
        batch = root / key
        dest = batch / "sampling"
        if (dest / "sampling_progress.json").exists():
            status = read_sampling_progress(dest)
            if not status.get("all_current_eligible_trajectories_sampled") or status.get("stopped"):
                raise RuntimeError(f"Unfinished sampling state at {dest}; inspect before resuming.")
        elif sampling.run_sampling(batch, dest, repository_root=HOME, samples=2000, workers=1, max_agents=20) != 0:
            raise RuntimeError(f"Physical error-process sampling failed at {dest}")
        if full and key == "base":
            result = stats.analyze_sampling(batch, dest)
            report = batch / "sampling_analysis"
            engine.write_object(report / "sampling_summary.json", result)
            stats.save_csv(report / "sampling_case_summary.csv", result["case_summaries"])
            stats.save_csv(report / "sampling_paired_tests.csv", result["paired_tests"])
            if result["analysis_status"] != "complete":
                raise RuntimeError("Sampling analysis incomplete.")

    if full:
        compare_cbs(root, groups, False)
        save(
            root / "base/pipeline_status.json",
            {
                "state": "complete",
                "stage": "all_stages",
                "verified_by": "reproduce.py",
                "scope": "base planning, analysis, sampling, and sampling analysis",
            },
        )


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser without triggering platform side effects."""

    parser = argparse.ArgumentParser(prog="p3da", description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--suite", choices=tuple(SUITE_TASK_COUNTS), default="smoke")
    common.add_argument("--output", type=Path)
    common.add_argument("--legacy-table-names", action="store_true")
    common.add_argument("--size", type=int)
    common.add_argument("--scene", type=int, choices=range(30))
    common.add_argument(
        "--workers",
        type=int,
        default=1,
        choices=range(1, max(1, os.cpu_count() or 1) + 1),
    )
    common.add_argument(
        "--cpus",
        default="auto",
        help="Comma-separated CPU indices or 'auto' (prefers P-cores when present).",
    )
    common.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="Optional wall-clock timeout multiplier applied to solver deadlines.",
    )
    common.add_argument(
        "--single-class",
        action="store_true",
        help="Accepted for homogeneous CPUs (enabled by default in auto discovery).",
    )
    for command, aliases in (
        ("verify-inputs", ["check"]),
        ("plan", ["run"]),
        ("report", []),
        ("sample", []),
        ("reproduce", ["pipeline"]),
    ):
        commands.add_parser(command, aliases=aliases, parents=[common])
    certificate = commands.add_parser(
        "certificate",
        help="Verify the bundled numerical error certificate or recompute it from scratch.",
    )
    certificate.add_argument("operation", choices=["verify"])
    certificate.add_argument(
        "--recompute",
        action="store_true",
        help="Recompute the 100-digit mpmath error certificate from scratch.",
    )
    certificate.add_argument(
        "--output",
        type=Path,
        default=Path("verified_certificate.json"),
        help="Destination JSON path when --recompute is passed.",
    )
    commands.add_parser("compare-fingerprints", help="Compare a run with the frozen reference records.")
    commands.add_parser("summarize-outcomes", help="Summarize a scene outcome table.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute reproduction check, planning run, report build, or full pipeline."""

    from p3da.runtime.resources import configure_thread_environment

    configure_thread_environment()
    mp.freeze_support()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "compare-fingerprints":
        from p3da.verification.fingerprints import main as compare

        return compare(argv[1:])
    if argv and argv[0] == "summarize-outcomes":
        from p3da.reporting.outcome_table import main as summarize

        summarize(argv[1:])
        return 0
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.action == "certificate":
        if args.recompute:
            from p3da.verification.certificate_builder import generate_certificate

            generate_certificate(args.output)
            return 0
        from p3da.risk.certificate import NumericalErrorCertificate

        cert = NumericalErrorCertificate.from_json(PathResolver(HOME).certificate_path())
        print(
            f"Numerical certificate verified "
            f"(max_abs_voxel_mass_error={cert.absolute_voxel_mass_error_bound:.16e}).",
            flush=True,
        )
        return 0
    args.action = {"plan": "run", "verify-inputs": "check", "reproduce": "pipeline"}.get(
        args.action,
        args.action,
    )
    args.suite = SUITES[args.suite].name
    if args.single_class:
        os.environ["P3DA_VERIFIED_SINGLE_CLASS"] = "yes"
    if args.suite == "smoke" and (args.size is not None or args.scene is not None):
        parser.error("The smoke suite uses fixed scenario 24 at N=10; use --suite tables with filters.")
    if args.suite == "paper" and (args.size is not None or args.scene is not None):
        parser.error("The full Holm families require all fleet sizes and scenes.")
    if args.action == "sample" and args.suite in ("buffers", "deposit", "ira"):
        parser.error(f"Suite {args.suite!r} is planning-only; use 'run' or 'report'.")

    from p3da.verification.integrity import integrity

    identity = integrity(HOME)
    batch_names = SUITES[args.suite].batches

    groups = {
        name: [
            row
            for row in read(PathResolver(HOME).task_manifest(name))
            if task_matches_suite(args.suite, name, row, args.size, args.scene)
        ]
        for name in batch_names
    }
    sizes = SUITE_TASK_COUNTS
    total = sum(map(len, groups.values()))
    if not total:
        parser.error("No frozen tasks matched the requested filters.")
    filtered = args.size is not None or args.scene is not None
    full = args.suite in ("campaigns", "all") and not filtered
    if not filtered and total != sizes[args.suite]:
        raise RuntimeError(f"Expected {sizes[args.suite]} tasks for suite {args.suite}, found {total}")

    if args.action in ("run", "pipeline", "sample"):
        bind_cpus(args.cpus)
        os.environ["P3DA_RUN_PARENT"] = str(os.getpid())
    print(
        f"Verified repository hashes. "
        f"Selected {total} tasks across { {k: len(v) for k, v in groups.items()} }.",
        flush=True,
    )

    if args.action == "check":
        import numpy as np
        from scipy.stats import binomtest
        import p3da.analysis.risk_cbs_comparison as analyze_risk_cbs
        import p3da.analysis.false_claim_deposit as analyze_deposit
        import p3da.analysis.iterative_risk_allocation as analyze_ira
        import p3da.analysis.separation_sampling as analyze_sampling
        from p3da.probability import NumericalErrorCertificate
        import p3da.benchmarks.allocation.ira as ira
        import p3da.benchmarks.baselines.risk_cbs as risk_cbs
        import p3da.benchmarks.separation_sampling_runner as run_sampling

        _ = (
            analyze_risk_cbs,
            analyze_deposit,
            analyze_ira,
            analyze_sampling,
            ira,
            risk_cbs,
            run_sampling,
        )
        NumericalErrorCertificate.from_validation_artifact(
            PathResolver(HOME).certificate_path()
        )
        if not np.isclose(binomtest(0, 4).pvalue, 0.125):
            raise RuntimeError("SciPy binomtest consistency check failed.")
        for rows in groups.values():
            for record in rows:
                task_from_record(record)
        print(
            "Task serialization round-trips, numerical certificate, analysis imports, "
            "and SciPy binomtest check passed.",
            flush=True,
        )
        return 0

    if args.output is None:
        parser.error(f"Action {args.action!r} requires --output <directory>.")
    root = args.output.resolve()
    protected = ("scripts", "data", "src", "tests", "verification", "LICENSES")
    if root == HOME or any(root.is_relative_to(HOME / folder) for folder in protected):
        parser.error("Choose an output directory outside repository code and input directories.")
    with exclusive_run_lock(root):
        if args.action in ("sample", "report") and not (root / "selection.json").is_file():
            raise ValueError("Run planning first before calling 'sample' or 'report'.")
    
        save(
            root / "selection.json",
            {
                "suite": args.suite,
                "scene": args.scene,
                "size": args.size,
                "study_sha256": identity,
                "task_ids": {k: [row["task_id"] for row in v] for k, v in groups.items()},
            },
        )
        if args.action in ("run", "pipeline"):
            for name, rows in groups.items():
                plan(root / name, rows, args.workers, args.timeout_scale)
        analyze(root, groups, full, legacy_table_names=args.legacy_table_names)
        if args.action == "sample" or (args.action == "pipeline" and SUITES[args.suite].sampling):
            sample(root, groups, full)
        # The paired IRA analysis reads the base pipeline status written by sample().
        if len(groups.get("ira", [])) == 120:
            from p3da.reporting.supplementary_studies import analyze_ira_batch

            if (root / "base/pipeline_status.json").is_file():
                analyze_ira_batch(root, HOME, groups["ira"])
            elif args.action == "report" or (full and args.action in ("sample", "pipeline")):
                raise RuntimeError("Paired IRA analysis requires a completed base batch. Use --suite full.")
            else:
                print("IRA planning complete. Use reproduce --suite full for the paired analysis.")
        from p3da.reporting.table_registry import write_table_map

        write_table_map(root / "reports", args.legacy_table_names)
        print(f"Completed {args.action} / {args.suite} in {root}.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
