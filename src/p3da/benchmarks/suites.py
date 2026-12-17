"""Select tasks and downstream analyses for each benchmark suite."""

from __future__ import annotations
import json
from functools import lru_cache
from p3da.runtime.jsonio import JsonValue
from p3da.runtime.paths import PathResolver

@lru_cache(maxsize=1)
def _holm_tasks() -> frozenset[str]:
    """Return base task IDs referenced by the prespecified pairs."""
    family = json.loads(PathResolver().primary_holm_comparisons().read_bytes())
    return frozenset(task for entry in family for pair in entry["pairs"] for task in pair)


def task_matches_suite(suite: str, group: str, row: dict[str, JsonValue], size: int | None = None, scene: int | None = None) -> bool:
    """Filter a frozen task entry according to suite, fleet size, and scene filters."""

    from p3da.reporting.manuscript_tables import target

    suite=ALIASES.get(suite,suite)
    if group not in SUITES[suite].batches:
        return False
    if suite == "paper" and group == "base" and row["task_id"] in _holm_tasks():
        return True
    case = target(row)
    if suite not in ("campaigns", "all", "buffers", "deposit", "ira") and case is None:
        return False
    selected = case or row["case"]
    if (size is not None and size != selected["agent_count"]) or (
        scene is not None and scene != row["scenario_index"]
    ):
        return False
    if suite == "smoke":
        smoke_ids = {"t000984", "t000993", "t001013", "t001016"} if group == "base" else {"t000024"}
        return row["task_id"] in smoke_ids
    if suite == "buffers":
        return group == "diagonal" or (
            group == "base"
            and selected["suite"] == "density"
            and selected["method"] == "fixed_buffer_p3da"
            and selected["buffer_m"] == 28.3
        )
    if suite == "risk":
        return (
            selected["agent_count"] in (10, 20, 50)
            and selected["timeout_s"] == 900
            and selected["repair_attempts"] == 0
            and selected["method"] in ("full_p3da", "risk_aware_pbs", "risk_aware_cbs")
        )
    if suite == "deadlines":
        return selected["suite"] == "fairness"
    return True


from dataclasses import dataclass

@dataclass(frozen=True)
class SuiteSpec:
    name: str
    count: int
    sampling: bool
    batches: tuple[str,...]

SUITE_TASK_COUNTS = {
        "smoke": 5,
        "deadlines": 4680,
        "risk": 270,
        "tables": 4860,
        "paper": 7830,
        "campaigns": 8970,
        "buffers": 480,
        "deposit": 180,
        "ira": 120,
        "all": 9510,
    }
ALIASES=dict(zip("manuscript-tables manuscript-holm base-and-cbs diagonal-buffer false-claim-deposit iterative-risk-allocation full".split(),"tables paper campaigns buffers deposit ira all".split()))
BATCHES = {
    "all": ("base", "cbs", "diagonal", "deposit", "ira"),
    "buffers": ("base", "diagonal"),
    "deposit": ("deposit",),
    "ira": ("ira",),
}
SUITES = {
    name: SuiteSpec(name, count, name in ("all", "campaigns"), BATCHES.get(name, ("base","cbs")))
    for name, count in SUITE_TASK_COUNTS.items()
}
for alias,key in ALIASES.items():
    SUITES[alias]=SUITES[key]
    SUITE_TASK_COUNTS[alias]=SUITE_TASK_COUNTS[key]
choose=task_matches_suite
