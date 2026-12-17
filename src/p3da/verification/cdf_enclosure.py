"""Verify exact rational physical CDF interval bounds across discrete lattice domains."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import itertools
import json
import math
from pathlib import Path
import platform
import sys
from typing import Final
from typing import cast
from p3da.runtime.paths import PathResolver
from p3da.models import VoxelLattice
from p3da.probability import _radius_for_tail_budget
from p3da.probability import normal_interval_probability







ROOT: Final[Path] = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class RationalInterval:
    """Closed exact rational interval enclosure."""

    lower: Fraction
    upper: Fraction


def arctangent_reciprocal(denominator: int, terms: int = 80) -> RationalInterval:
    """Bracket atan(1/denominator) using alternating partial sums."""
    x = Fraction(1, denominator)
    total = Fraction(0)
    for index in range(terms):
        total += (-1) ** index * x ** (2 * index + 1) / (2 * index + 1)
    following = total + (-1) ** terms * x ** (2 * terms + 1) / (2 * terms + 1)
    return RationalInterval(min(total, following), max(total, following))


@lru_cache(maxsize=1)
def normalizing_constant() -> RationalInterval:
    """Bracket 1/sqrt(2*pi) via Machin's identity and integer square-root bounds."""
    first = arctangent_reciprocal(5)
    second = arctangent_reciprocal(239)
    pi_lower = 16 * first.lower - 4 * second.upper
    pi_upper = 16 * first.upper - 4 * second.lower
    scale = 10**80
    low_square = Fraction(scale**2, 2) / pi_upper
    high_square = Fraction(scale**2, 2) / pi_lower
    low = math.isqrt(low_square.numerator // low_square.denominator)
    high = math.isqrt(high_square.numerator // high_square.denominator) + 1
    return RationalInterval(Fraction(low, scale), Fraction(high, scale))


@lru_cache(maxsize=1)
def tail_after_twelve() -> Fraction:
    """Conservative Mills tail bound for |z| > 12: exp(-72) / (12 * sqrt(2 * pi))."""
    term = Fraction(1)
    partial = term
    for index in range(1, 201):
        term *= Fraction(72, index)
        partial += term
    return normalizing_constant().upper / (12 * partial)


@lru_cache(maxsize=4096)
def cdf_enclosure(z: Fraction) -> RationalInterval:
    """Construct an exact rational enclosure of the standard-normal CDF at rational z."""
    if z < 0:
        positive = cdf_enclosure(-z)
        return RationalInterval(1 - positive.upper, 1 - positive.lower)
    if z == 0:
        return RationalInterval(Fraction(1, 2), Fraction(1, 2))
    if z > 12:
        return RationalInterval(1 - tail_after_twelve(), Fraction(1))
    square_half = z * z / 2
    term = z
    partial = term
    index = 0
    tolerance = Fraction(1, 10**45)
    while True:
        following_term = (
            -term * square_half * Fraction(2 * index + 1, (index + 1) * (2 * index + 3))
        )
        if index + 1 > square_half and abs(following_term) <= tolerance:
            following = partial + following_term
            integral_lower = min(partial, following)
            integral_upper = max(partial, following)
            constant = normalizing_constant()
            return RationalInterval(
                Fraction(1, 2) + integral_lower * constant.lower,
                Fraction(1, 2) + integral_upper * constant.upper,
            )
        partial += following_term
        term = following_term
        index += 1


def probability_enclosure(lower: Fraction, upper: Fraction) -> RationalInterval:
    """Compute a provable rational interval enclosure for P(lower <= Z <= upper)."""
    if lower > upper:
        raise ValueError("Probability interval lower bound cannot exceed upper bound")
    left = cdf_enclosure(lower)
    right = cdf_enclosure(upper)
    return RationalInterval(
        max(Fraction(0), right.lower - left.upper),
        min(Fraction(1), right.upper - left.lower),
    )


def upper_float(value: Fraction) -> float:
    """Round a non-negative rational upper bound upward to binary64."""
    result = float(value)
    return math.nextafter(result, math.inf) if Fraction(result) < value else result


@dataclass(frozen=True)
class AxisRecord:
    """Single physical axis integration case and its strict rational error enclosure."""

    fraction: float
    offset: int
    lower_z: float
    upper_z: float
    actual: float
    reference: RationalInterval
    physical_error_bound: Fraction
    standardized_input_error_bound: Fraction
    normalization_probability_bound: Fraction


def validate_axis(size: float, sigma: float) -> tuple[AxisRecord, ...]:
    """Enumerate zero/half-cell mean phases and integer offsets within +/-8 sigma."""
    maximum_offset = math.ceil(8 * sigma / size) + 1
    records: list[AxisRecord] = []
    for fraction, offset in itertools.product(
        (0.0, 0.5),
        range(-maximum_offset, maximum_offset + 1),
    ):
        mean = fraction * size
        lower = offset * size
        upper = lower + size
        exact_lower = (Fraction(lower) - Fraction(mean)) / Fraction(sigma)
        exact_upper = (Fraction(upper) - Fraction(mean)) / Fraction(sigma)
        computed_lower = (lower - mean) / sigma
        computed_upper = (upper - mean) / sigma
        actual = normal_interval_probability(computed_lower, computed_upper)
        physical = probability_enclosure(exact_lower, exact_upper)
        standardized = probability_enclosure(Fraction(computed_lower), Fraction(computed_upper))
        physical_error = max(
            abs(Fraction(actual) - physical.lower),
            abs(Fraction(actual) - physical.upper),
        )
        function_error = max(
            abs(Fraction(actual) - standardized.lower),
            abs(Fraction(actual) - standardized.upper),
        )
        normalization = max(
            abs(physical.lower - standardized.upper),
            abs(physical.upper - standardized.lower),
        )
        records.append(
            AxisRecord(
                fraction,
                offset,
                computed_lower,
                computed_upper,
                actual,
                physical,
                physical_error,
                function_error,
                normalization,
            )
        )
    return tuple(records)


def validate_geometry(
    size: float,
    origin: tuple[float, ...],
    shape: tuple[int, ...],
    sigma: float,
) -> dict[str, object]:
    """Verify exact dyadic representation of voxel bounds, centers, and half-step midpoints."""
    if origin != (0.0, 0.0, 0.0) or not size.is_integer():
        raise ValueError("Translation closure covers zero-origin integer-metre cubic lattices only")
    margin = math.ceil(8 * sigma / size) + 2
    lattice = VoxelLattice(voxel_size_m=(size,) * 3)
    checks = 0
    for axis_length in shape:
        for index in range(-margin, axis_length + margin + 1):
            bounds = lattice.bounds((index, 0, 0))
            center = lattice.center((index, 0, 0))[0]
            next_center = lattice.center((index + 1, 0, 0))[0]
            values = (
                (bounds.lower_m[0], Fraction(index) * Fraction(size)),
                (bounds.upper_m[0], Fraction(index + 1) * Fraction(size)),
                (center, Fraction(2 * index + 1, 2) * Fraction(size)),
                (center + 0.5 * (next_center - center), Fraction(index + 1) * Fraction(size)),
            )
            for actual, exact in values:
                if Fraction(actual) != exact:
                    raise ValueError("Map geometry coordinate is not an exact dyadic rational")
                checks += 1
    largest_twice_coordinate = 2 * (max(shape) + margin + 2) * int(size)
    if largest_twice_coordinate >= 2**53:
        raise ValueError("Grid coordinate exceeds 2^53 exact binary64 integer range")
    return {
        "checked_geometry_values": checks,
        "largest_twice_coordinate": largest_twice_coordinate,
        "exact_dyadic_geometry": True,
    }


from p3da.runtime.jsonio import read_json_object as read_object

def grid_record(path: Path, sigma: float) -> dict[str, object]:
    """Read voxel lattice metadata from a map JSON and verify translation closure."""
    payload = read_object(path)
    grid = payload["grid"]
    if not isinstance(grid, dict):
        raise TypeError("Map JSON missing 'grid' object")
    sizes = tuple(float(item) for item in grid["voxel_size_m"])
    origin = tuple(float(item) for item in grid["origin_m"])
    shape = tuple(int(item) for item in grid["shape"])
    if len(set(sizes)) != 1:
        raise ValueError("Physical domain check requires isotropic cubic voxels")
    return {
        "map": path.relative_to(ROOT).as_posix(),
        "size": sizes[0],
        "sigma": sigma,
        "origin": origin,
        "shape": shape,
        **validate_geometry(sizes[0], origin, shape, sigma),
    }


def support_record(tail_budget: float) -> dict[str, float]:
    radius = _radius_for_tail_budget(tail_budget)
    if radius > 8.0:
        raise ValueError("Support radius exceeds the validated +/-8 sigma domain")
    return {"tail_budget": tail_budget, "computed_support_radius_sigma": radius}


def bundled_domains(certificate: dict[str, object]) -> tuple[list[dict[str, object]], set[tuple[float, float]]]:
    """Collect bundled map grids and validated (voxel_size, sigma) pairs from the repository."""
    domain_obj = cast(dict[str, object], certificate["domain"])
    sigmas = [float(item) for item in cast(list[object], domain_obj["stddevs_m"])]
    map_paths = sorted(
        (ROOT / "data/maps").glob("*.json")
    )
    rows: list[dict[str, object]] = []
    domains: set[tuple[float, float]] = set()
    for map_path in map_paths:
        for sigma in sigmas:
            record = grid_record(map_path, sigma)
            rows.append(
                {
                    "group": "bundled_map",
                    "checks_per_step": 2,
                    **record,
                }
            )
            domains.add((float(record["size"]), sigma))
    for raw_size in cast(list[object], domain_obj["voxel_sizes_m"]):
        size = float(cast(float, raw_size))
        for sigma in sigmas:
            domains.add((size, sigma))
    return rows, domains


def domain_summary(size: float, sigma: float, old_bound: float) -> dict[str, object]:
    """Compute exact 1D and propagated 3D error bounds for one (voxel_size_m, stddev_m) pair."""
    records = validate_axis(size, sigma)
    worst = max(records, key=lambda record: record.physical_error_bound)
    error = worst.physical_error_bound
    unit = Fraction(1, 2**53)
    gamma_two = 2 * unit / (1 - 2 * unit)
    underflow = Fraction(1, 2**1074) * (1 + unit)
    product_bound = 3 * error + 3 * error**2 + error**3 + gamma_two + underflow
    return {
        "voxel_size_m": size,
        "stddev_m": sigma,
        "phases": [0.0, 0.5],
        "axis_cases": len(records),
        "max_physical_axis_error_bound": upper_float(error),
        "max_standardized_input_function_error_bound": upper_float(
            max(record.standardized_input_error_bound for record in records)
        ),
        "max_normalization_probability_error_bound": upper_float(
            max(record.normalization_probability_bound for record in records)
        ),
        "max_reference_interval_width": upper_float(
            max(record.reference.upper - record.reference.lower for record in records)
        ),
        "three_axis_forward_error_bound": upper_float(product_bound),
        "previous_allowance": old_bound,
        "previous_allowance_covers_proven_bound": product_bound <= Fraction(old_bound),
        "worst_axis": {
            "mean_fraction": worst.fraction,
            "offset": worst.offset,
            "lower_z": worst.lower_z,
            "upper_z": worst.upper_z,
            "computed_mass": worst.actual,
        },
        "computed_axis_masses": [record.actual for record in records],
    }


def write_report(
    output: Path,
    rows: list[dict[str, object]],
    summaries: list[dict[str, object]],
) -> None:
    """Write physical domain verification JSON and markdown summary to output."""
    output.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "production_code_modified": False,
        "proof_reference": (
            "exact rational CDF enclosure: Machin pi bounds, alternating integral-series remainder, "
            "Mills tail bound"
        ),
        "physical_input_definition": (
            "Each supplied binary64 mean, physical voxel boundary, and standard deviation is treated "
            "as its exact rational value prior to standardization."
        ),
        "translation_closure": (
            "Zero-origin integer-metre cubic lattices, exact dyadic centers and half-step midpoints; "
            "enumerates all integer offsets within +/-8 sigma."
        ),
        "archived_configurations": rows,
        "domains": summaries,
        "all_previous_allowances_cover_proven_bounds": all(
            bool(item["previous_allowance_covers_proven_bound"]) for item in summaries
        ),
    }
    (output / "physical_probability_domain.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Physical Probability Domain Verification",
        "",
        f"Runtime: Python {platform.python_version()} ({sys.platform}).",
        "",
        "| Voxel (m) | Sigma (m) | Axis inputs | 1D strict bound | 3D strict bound | Certificate covered |",
        "|---:|---:|---:|---:|---:|:---:|",
    ]
    for item in summaries:
        lines.append(
            f"| {item['voxel_size_m']:g} | {item['stddev_m']:g} | {item['axis_cases']} | "
            f"{item['max_physical_axis_error_bound']:.8e} | "
            f"{item['three_axis_forward_error_bound']:.8e} | "
            f"{item['previous_allowance_covers_proven_bound']} |"
        )
    lines.append("")
    (output / "physical_probability_domain.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--certificate",
        type=Path,
        default=PathResolver(ROOT).certificate_path(),
    )
    arguments = parser.parse_args()
    if (sys.float_info.radix, sys.float_info.mant_dig, sys.float_info.rounds) != (2, 53, 1):
        raise RuntimeError("IEEE-754 binary64 round-to-nearest arithmetic is required")
    certificate = read_object(arguments.certificate)
    rows, domains = bundled_domains(certificate)
    old_bound = float(cast(float, certificate["max_abs_voxel_mass_error"]))
    summaries: list[dict[str, object]] = []
    for size, sigma in sorted(domains):
        result = domain_summary(size, sigma, old_bound)
        summaries.append(result)
        print(
            f"voxel={size:g}m, sigma={sigma:g}m: axis_bound={result['max_physical_axis_error_bound']:.8e}, "
            f"voxel_bound={result['three_axis_forward_error_bound']:.8e}, "
            f"covered={result['previous_allowance_covers_proven_bound']}",
            flush=True,
        )
    write_report(arguments.output, rows, summaries)
    print(f"Completed: {len(rows)} map-domain checks across {len(domains)} domain pairs.", flush=True)
    return 0
