"""Exact scene-level McNemar tests and Holm step-down multiplicity adjustment."""

from __future__ import annotations
import csv
import math
from pathlib import Path
from typing import Iterable




TARGETS = ("complete", "qualified")


COUNTS = (10, 20, 50)


METHODS = {
    "Full": "Full",
    "Risk-aware PBS": "Risk-aware PBS",
    "Risk-aware CBS": "Risk-aware CBS",
}


HOLM_FAMILY_SIZES = {"primary": 210, "risk_cbs_extension": 12}


def exact_mcnemar_test(
    left: Iterable[bool],
    right: Iterable[bool],
) -> dict[str, int | float | None]:
    """Compute the two-sided exact binomial McNemar test and discordant counts."""

    pairs = list(zip(left, right))
    if not pairs:
        return {"paired_n": 0, "left_only": 0, "right_only": 0, "p_exact": None}
    left_only = sum(x and not y for x, y in pairs)
    right_only = sum(y and not x for x, y in pairs)
    discordant = left_only + right_only
    if discordant == 0:
        p_value = 1.0
    else:
        tail = sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1))
        p_value = min(1.0, 2.0 * tail / (2**discordant))
    return {
        "paired_n": len(pairs),
        "left_only": left_only,
        "right_only": right_only,
        "p_exact": p_value,
    }


def holm_adjust(p_values: list[float | None]) -> list[float | None]:
    """Return Holm-adjusted p-values in the original input order."""

    # Missing comparisons retain their place in the prespecified family.
    values = [1.0 if p is None else p for p in p_values]
    order = sorted(range(len(values)), key=values.__getitem__)
    result: list[float | None] = [None] * len(values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * values[index]))
        if p_values[index] is not None:
            result[index] = running
    return result


def read_csv(path: Path) -> list[dict[str, str]]:
    """Load a UTF-8 CSV table into a list of string dictionaries."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def as_bool(value: str, column: str) -> bool:
    """Parse a strict '0'/'1' CSV flag into a boolean."""

    if value not in {"0", "1"}:
        raise ValueError(f"{column} must be '0' or '1', got {value!r}")
    return value == "1"


def target_tests(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    """Build same-seed 900 s zero-repair target comparisons from scenario outcomes."""

    indexed: dict[tuple[str, str, str, str], dict[int, dict[str, str]]] = {}
    allowed_counts = {str(n) for n in COUNTS}
    for row in rows:
        if row["fleet_size"] not in allowed_counts or row["deadline_s"] != "900":
            continue
        if row["method"] not in METHODS or row["repairs"] not in {"-", "0"}:
            continue
        key = (row["fleet_size"], row["method"], row["repairs"], row["deadline_s"])
        scene = int(row["scene"])
        bucket = indexed.setdefault(key, {})
        if scene in bucket:
            raise ValueError(f"Duplicate target row for {key}, scene={scene}")
        bucket[scene] = row

    output: list[dict[str, object]] = []
    expected_scenes = set(range(30))
    for n in COUNTS:
        full_candidates = [
            val for key, val in indexed.items() if key[0] == str(n) and key[1] == "Full"
        ]
        if len(full_candidates) != 1:
            raise ValueError(f"Expected exactly one Full 900 s zero-repair group for N={n}")
        full = full_candidates[0]
        if set(full) != expected_scenes:
            raise ValueError(f"Full N={n} must contain scenes 0..29")

        for method in ("Risk-aware PBS", "Risk-aware CBS"):
            candidates = [
                val for key, val in indexed.items() if key[0] == str(n) and key[1] == method
            ]
            if len(candidates) != 1:
                raise ValueError(f"Expected exactly one {method} 900 s group for N={n}")
            other = candidates[0]
            if set(other) != expected_scenes:
                raise ValueError(f"{method} N={n} must contain scenes 0..29")
            common = sorted(set(full) & set(other))
            for scene in common:
                if full[scene]["seed"] != other[scene]["seed"]:
                    raise ValueError(f"Paired seed mismatch at N={n}, scene={scene}, method={method}")
            family = "primary" if method == "Risk-aware PBS" else "risk_cbs_extension"
            for endpoint in TARGETS:
                test = exact_mcnemar_test(
                    (as_bool(full[s][endpoint], endpoint) for s in common),
                    (as_bool(other[s][endpoint], endpoint) for s in common),
                )
                output.append({
                    "family": family,
                    "fleet_size": n,
                    "method": method,
                    "endpoint": endpoint,
                    "comparison_id": f"N{n}:{method}:{endpoint}",
                    "pair_source": "generated_from_outcomes",
                    **test,
                    "p_holm": None,
                    "family_size": HOLM_FAMILY_SIZES[family],
                })

        cbs = next(
            val for key, val in indexed.items() if key[0] == str(n) and key[1] == "Risk-aware CBS"
        )
        pbs = next(
            val for key, val in indexed.items() if key[0] == str(n) and key[1] == "Risk-aware PBS"
        )
        if set(cbs) != expected_scenes or set(pbs) != expected_scenes:
            raise ValueError(f"Risk-aware CBS and PBS at N={n} must each contain scenes 0..29")
        common = sorted(set(cbs) & set(pbs))
        for scene in common:
            if cbs[scene]["seed"] != pbs[scene]["seed"]:
                raise ValueError(f"Paired seed mismatch between CBS and PBS at N={n}, scene={scene}")
        for endpoint in TARGETS:
            test = exact_mcnemar_test(
                (as_bool(cbs[s][endpoint], endpoint) for s in common),
                (as_bool(pbs[s][endpoint], endpoint) for s in common),
            )
            output.append({
                "family": "risk_cbs_extension",
                "fleet_size": n,
                "method": "Risk-aware CBS vs Risk-aware PBS",
                "endpoint": endpoint,
                "comparison_id": f"N{n}:CBS_vs_PBS:{endpoint}",
                "pair_source": "generated_from_outcomes",
                **test,
                "p_holm": None,
                "family_size": HOLM_FAMILY_SIZES["risk_cbs_extension"],
            })
    return output


from typing import Sequence
from statistics import mean,stdev
from scipy.stats import binomtest
def exact_sign_test(left: Sequence[float], right: Sequence[float]) -> dict[str,object]:
    """Compute a two-sided exact binomial sign test on paired continuous differences excluding ties."""
    if len(left) != len(right):
        raise ValueError("Paired continuous sequences must have equal length")
    differences = [a - b for a, b in zip(left, right)]
    positive = sum(value > 0.0 for value in differences)
    negative = sum(value < 0.0 for value in differences)
    nonzero = positive + negative
    p_value = (
        None
        if not differences
        else (
            1.0
            if nonzero == 0
            else float(binomtest(positive, nonzero, 0.5, alternative="two-sided").pvalue)
        )
    )
    return {
        "paired_n": len(differences),
        "positive_n": positive,
        "negative_n": negative,
        "tied_n": len(differences) - nonzero,
        "nonzero_n": nonzero,
        "left_mean": mean(left) if left else None,
        "right_mean": mean(right) if right else None,
        "mean_left_minus_right": mean(differences) if differences else None,
        "sample_sd_left_minus_right": stdev(differences) if len(differences) > 1 else None,
        "p_exact": p_value,
    }




exact_mcnemar = exact_mcnemar_test


holm = holm_adjust

# Legacy report readers may translate the historical labels before grouping.
LEGACY_FAMILY_NAMES = {"pbs": "primary", "cbs": "risk_cbs_extension"}
FAMILY_SIZES = HOLM_FAMILY_SIZES
