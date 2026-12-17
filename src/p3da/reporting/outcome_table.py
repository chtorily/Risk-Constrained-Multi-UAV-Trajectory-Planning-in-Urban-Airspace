"""Aggregate scenario outcomes into complete and risk-qualified fleet counts."""

from __future__ import annotations
import argparse
import csv
from pathlib import Path
import sys
from typing import NamedTuple




class BenchmarkCell(NamedTuple):
    """Identifier for one (fleet_size, method, repairs, deadline_s) benchmark cell."""

    fleet_size: int
    method: str
    repairs: str
    deadline_s: int


class SceneOutcome(NamedTuple):
    """Binary completion, risk qualification, and solver timeout flags."""

    complete: int
    qualified: int
    timeout: int


FIELDS = (*BenchmarkCell._fields, "scene", "seed", *SceneOutcome._fields)


BASELINES = (
    "Independent A*",
    "Cooperative A*",
    "WHCA*",
    "Prioritized SIPP",
    "CBS",
    "ECBS (w=1.2)",
    "PBS",
)


CONTROLS = ("Full", "NoRisk", "Cooperative A* (repair control)")


def declared_benchmark_cells() -> set[BenchmarkCell]:
    """Return the 162 predeclared study cells across the main and CBS comparisons."""

    methods = [(name, "-") for name in BASELINES]
    methods.extend((name, cap) for name in CONTROLS for cap in ("0", "5"))
    settings = {
        BenchmarkCell(n, name, cap, seconds)
        for n in (10, 20, 30, 40, 50, 100)
        for name, cap in methods
        for seconds in (180, 900)
    }
    settings.update(
        BenchmarkCell(n, name, "0", 900)
        for n in (10, 20, 50)
        for name in ("Risk-aware PBS", "Risk-aware CBS")
    )
    return settings


def summarize(path: Path, example: bool) -> dict[BenchmarkCell, dict[int, SceneOutcome]]:
    """Validate an outcomes CSV file and index outcomes by setting and scene index."""

    expected = declared_benchmark_cells()
    if example:
        expected = {BenchmarkCell(10, "Full", "0", seconds) for seconds in (180, 900)}
    scenes = set(range(3 if example else 30))
    runs: dict[BenchmarkCell, dict[int, SceneOutcome]] = {}
    seeds: dict[tuple[int, int], int] = {}
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        if tuple(next(reader, ())) != FIELDS:
            raise ValueError(f"Expected CSV columns: {', '.join(FIELDS)}")
        for row in reader:
            try:
                n, method, cap, seconds, scene, seed, complete, qualified, timeout = row
                setting = BenchmarkCell(int(n), method, cap, int(seconds))
                index = int(scene)
                result = SceneOutcome(int(complete), int(qualified), int(timeout))
                if setting not in expected or index not in scenes:
                    raise ValueError("Unknown setting or out-of-range scene index")
                if not seed.isascii() or not seed.isdecimal():
                    raise ValueError("Expected decimal integer seed")
                if seeds.setdefault((setting.fleet_size, index), int(seed)) != int(seed):
                    raise ValueError("Seed mismatch for the same fleet size and scene")
                if result.complete and result.timeout:
                    raise ValueError("Completed fleet cannot simultaneously record timeout=1")
                if any(flag not in (0, 1) for flag in result):
                    raise ValueError("SceneOutcome flags must be 0 or 1")
                if result.qualified > result.complete:
                    raise ValueError("Risk-qualified fleet must be complete")
                group = runs.setdefault(setting, {})
                if index in group:
                    raise ValueError("Duplicate scene entry for setting")
                group[index] = result
            except ValueError as error:
                raise ValueError(f"Line {reader.line_num}: {error}") from error

    for setting in sorted(expected):
        missing = scenes.difference(runs.get(setting, {}))
        if missing:
            raise ValueError(f"{setting}: missing scenes {sorted(missing)}")
    return runs


def changes(runs: dict[BenchmarkCell, dict[int, SceneOutcome]]) -> None:
    """Print paired 180 s versus 900 s gains and losses per setting."""

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "fleet_size",
        "method",
        "repairs",
        "scenes",
        "complete_gained",
        "complete_lost",
        "qualified_gained",
        "qualified_lost",
    ])
    for setting, short in sorted(runs.items()):
        if setting.deadline_s != 180:
            continue
        long = runs[setting._replace(deadline_s=900)]
        pairs = [(short[i], long[i]) for i in short]
        writer.writerow([
            *setting[:3],
            len(pairs),
            sum(a.complete < b.complete for a, b in pairs),
            sum(a.complete > b.complete for a, b in pairs),
            sum(a.qualified < b.qualified for a, b in pairs),
            sum(a.qualified > b.qualified for a, b in pairs),
        ])


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for summarizing an outcomes CSV file."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--example", action="store_true", help="Validate the 6 synthetic example rows")
    parser.add_argument("--changes", action="store_true", help="Pair 180 s and 900 s runs by scene")
    args = parser.parse_args(argv)
    try:
        runs = summarize(args.data, args.example)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    if args.changes:
        changes(runs)
        return

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([*BenchmarkCell._fields, "scenes", "complete", "qualified", "timeouts"])
    for setting, group in sorted(runs.items()):
        totals = [sum(column) for column in zip(*group.values())]
        writer.writerow([*setting, len(group), *totals])



Setting = BenchmarkCell


Outcome = SceneOutcome


study_settings = declared_benchmark_cells

if __name__ == "__main__":
    main()


load_scene_outcomes=summarize
write_deadline_transitions=changes
