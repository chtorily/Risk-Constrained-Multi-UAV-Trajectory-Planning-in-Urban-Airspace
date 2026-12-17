from __future__ import annotations
from dataclasses import replace
from datetime import datetime
from datetime import timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Sequence
from typing import cast

def generate_certificate(
    output_path: Path,
    *,
    voxel_size_m: float = 20.0,
    stddevs_m: Sequence[float] = (3.0, 5.0, 10.0, 20.0),
    maximum_prior_agents: int = 120,
    maximum_support_terms: int = 20_000,
) -> None:
    """Verify voxel CDF quadrature and risk aggregation bounds and save a JSON certificate."""
    from p3da.verification.cdf_enclosure import domain_summary
    from p3da.verification.risk_aggregation import (
        validate_bruteforce,
        validate_candidate_sum,
        validate_online_offline,
        validate_recurrence,
    )
    import mpmath as mp

    if (sys.float_info.radix, sys.float_info.mant_dig, sys.float_info.rounds) != (2, 53, 1):
        raise RuntimeError("IEEE-754 binary64 round-to-nearest arithmetic is required")
    voxel_size_m = float(voxel_size_m)
    if not math.isfinite(voxel_size_m) or not voxel_size_m.is_integer() or voxel_size_m <= 0.0:
        raise ValueError("Numerical certificate covers positive integer-metre cubic voxels only")
    sigmas = tuple(sorted({float(sigma) for sigma in stddevs_m}))
    if not sigmas or any(not math.isfinite(sigma) or sigma <= 0.0 for sigma in sigmas):
        raise ValueError("Standard deviations must be finite positive numbers")
    if maximum_prior_agents <= 0 or maximum_support_terms <= 0:
        raise ValueError("Certificate bounds require positive prior agent and term limits")
    started = time.perf_counter()
    domains = [domain_summary(voxel_size_m, sigma, math.ulp(1.0) * 4.0) for sigma in sigmas]
    axis_bound = max(cast(float, domain["max_physical_axis_error_bound"]) for domain in domains)
    error = Fraction(axis_bound)
    unit = Fraction(1, 2**53)
    product_bound = (
        3 * error
        + 3 * error**2
        + error**3
        + 2 * unit / (1 - 2 * unit)
        + Fraction(1, 2**1074) * (1 + unit)
    )
    voxel_bound = math.nextafter(float(product_bound), math.inf)
    mp.mp.dps = 100
    recurrence_error, recurrence_count = validate_recurrence(maximum_prior_agents)
    brute_error, brute_count = validate_bruteforce()
    online_error, online_count = validate_online_offline()
    sum_error, sum_count = validate_candidate_sum(maximum_support_terms)
    recurrence_allowance = math.nextafter(64.0 * float(unit), math.inf)
    sum_allowance = math.nextafter(16.0 * float(unit), math.inf)
    if recurrence_error > maximum_prior_agents * recurrence_allowance:
        raise ArithmeticError("Recurrence error exceeded declared forward rounding budget")
    if sum_error > maximum_support_terms * sum_allowance:
        raise ArithmeticError("Candidate summation error exceeded declared forward rounding budget")
    payload: dict[str, object] = {
        "schema_version": 1,
        "certificate_id": "r2-physical-cdf-risk-discrete-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "implementation_id": "direct-erf-erfc-v1",
        "error_bound_kind": "finite_discrete_domain_forward_bound",
        "reference_method": "exact rational physical CDF enclosure; mpmath aggregation at 100 digits",
        "reference_precision_digits": 100,
        "parameter_domain": (
            "zero-origin integer-metre cubic voxels; mean phases 0/0.5; "
            "per-axis stddevs in domain; support radius <= 8 sigma"
        ),
        "comparison_count": (
            sum(cast(int, domain["axis_cases"]) for domain in domains)
            + recurrence_count
            + brute_count
            + online_count
            + sum_count
        ),
        "max_abs_voxel_mass_error": voxel_bound,
        "risk_aggregation_validated": True,
        "maximum_prior_agents": maximum_prior_agents,
        "maximum_candidate_support_terms": maximum_support_terms,
        "recurrence_rounding_error_per_agent": recurrence_allowance,
        "candidate_sum_rounding_error_per_term": sum_allowance,
        "max_abs_recurrence_state_error_observed": recurrence_error,
        "max_abs_candidate_sum_error_observed": sum_error,
        "max_abs_bruteforce_error_observed": brute_error,
        "max_abs_online_offline_error_observed": online_error,
        "domain": {
            "voxel_sizes_m": [voxel_size_m],
            "stddevs_m": list(sigmas),
            "mean_cell_fractions": [0.0, 0.5],
            "maximum_support_radius_sigma": 8.0,
            "maximum_support_terms": maximum_support_terms,
        },
        "physical_domain_records": domains,
        "runtime": {
            "python": platform.python_version(),
            "platform": sys.platform,
            "mpmath": mp.__version__,
            "elapsed_s": time.perf_counter() - started,
        },
        "limitations": [
            "The certificate covers the declared discrete numerical domain only.",
            "Exact half-lattice and origin prerequisites are verified per experiment input grid.",
            "Numerical verification does not replace operational or regulatory safety certification.",
        ],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Numerical certificate written: {output_path}", flush=True)
