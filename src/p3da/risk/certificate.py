from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from p3da.core.lattice import VoxelLattice
from p3da.core.types import Vector3
from p3da.io._json_fields import _as_float, _as_int, _as_mapping, _as_sequence, _as_string
from p3da.io.wire import NUMERICAL_IMPLEMENTATION_ID


@dataclass(frozen=True, slots=True, init=False)
class NumericalErrorCertificate:
    """Traceable numerical error enclosure certificate from high-precision reference validation."""

    certificate_id: str
    absolute_voxel_mass_error_bound: float
    validated: bool
    reference_method: str
    reference_precision_digits: int | None
    parameter_domain: str
    artifact_sha256: str | None
    risk_aggregation_validated: bool
    maximum_prior_agents: int | None
    recurrence_rounding_error_per_agent: float
    candidate_sum_rounding_error_per_term: float
    supported_voxel_sizes_m: tuple[float, ...] | None
    supported_stddevs_m: tuple[float, ...] | None
    supported_mean_cell_fractions: tuple[float, ...] | None
    maximum_support_radius_sigma: float | None
    maximum_support_terms: int | None
    implementation_id: str | None

    @classmethod
    def for_testing(cls, upper_bound: float, rationale: str) -> "NumericalErrorCertificate":
        """Construct an unvalidated provisional certificate strictly for unit testing."""

        if not math.isfinite(upper_bound) or upper_bound <= 0.0:
            raise ValueError("Provisional error bound must be finite and positive.")
        if not rationale.strip():
            raise ValueError("Provisional certificate requires a non-empty rationale.")
        instance = object.__new__(cls)
        object.__setattr__(instance, "certificate_id", "provisional")
        object.__setattr__(instance, "absolute_voxel_mass_error_bound", upper_bound)
        object.__setattr__(instance, "validated", False)
        object.__setattr__(instance, "reference_method", rationale.strip())
        object.__setattr__(instance, "reference_precision_digits", None)
        object.__setattr__(instance, "parameter_domain", "uncalibrated")
        object.__setattr__(instance, "artifact_sha256", None)
        object.__setattr__(instance, "risk_aggregation_validated", False)
        object.__setattr__(instance, "maximum_prior_agents", None)
        object.__setattr__(instance, "recurrence_rounding_error_per_agent", 0.0)
        object.__setattr__(instance, "candidate_sum_rounding_error_per_term", 0.0)
        object.__setattr__(instance, "supported_voxel_sizes_m", None)
        object.__setattr__(instance, "supported_stddevs_m", None)
        object.__setattr__(instance, "supported_mean_cell_fractions", None)
        object.__setattr__(instance, "maximum_support_radius_sigma", None)
        object.__setattr__(instance, "maximum_support_terms", None)
        object.__setattr__(instance, "implementation_id", None)
        return instance

    @classmethod
    def from_json(cls, path: str | Path) -> "NumericalErrorCertificate":
        """Load a machine-verified numerical certificate JSON artifact and store its SHA-256."""

        artifact_path = Path(path)
        raw = artifact_path.read_bytes()
        payload = _as_mapping(json.loads(raw.decode("utf-8")), "certificate")
        if _as_int(payload.get("schema_version"), "schema_version") != 1:
            raise ValueError("Unsupported numerical certificate schema_version.")
        required = (
            "certificate_id",
            "max_abs_voxel_mass_error",
            "reference_method",
            "reference_precision_digits",
            "parameter_domain",
            "comparison_count",
            "domain",
            "error_bound_kind",
            "implementation_id",
        )
        if any(name not in payload for name in required):
            raise ValueError("Numerical certificate JSON is missing required fields.")
        error_bound = _as_float(payload["max_abs_voxel_mass_error"], "max_abs_voxel_mass_error")
        precision = _as_int(payload["reference_precision_digits"], "reference_precision_digits")
        comparisons = _as_int(payload["comparison_count"], "comparison_count")
        if not math.isfinite(error_bound) or error_bound <= 0.0:
            raise ValueError("max_abs_voxel_mass_error must be finite and positive.")
        if precision < 50:
            raise ValueError("Reference validation requires at least 50 decimal digits.")
        if comparisons <= 0:
            raise ValueError("comparison_count must be positive.")
        if payload["error_bound_kind"] != "finite_discrete_domain_forward_bound":
            raise ValueError("Unsupported error_bound_kind in numerical certificate.")
        domain = payload["domain"]
        if not isinstance(domain, dict):
            raise ValueError("Certificate 'domain' must be a JSON object.")
        domain_fields = (
            "voxel_sizes_m",
            "stddevs_m",
            "mean_cell_fractions",
            "maximum_support_radius_sigma",
            "maximum_support_terms",
        )
        if any(name not in domain for name in domain_fields):
            raise ValueError("Certificate 'domain' is missing required parameters.")
        voxel_sizes = tuple(
            _as_float(value, "voxel_sizes_m")
            for value in _as_sequence(domain["voxel_sizes_m"], "voxel_sizes_m")
        )
        stddevs = tuple(
            _as_float(value, "stddevs_m")
            for value in _as_sequence(domain["stddevs_m"], "stddevs_m")
        )
        fractions = tuple(
            _as_float(value, "mean_cell_fractions")
            for value in _as_sequence(domain["mean_cell_fractions"], "mean_cell_fractions")
        )
        maximum_radius = _as_float(domain["maximum_support_radius_sigma"], "maximum_support_radius_sigma")
        maximum_terms = _as_int(domain["maximum_support_terms"], "maximum_support_terms")
        if any(
            not values or any(not math.isfinite(value) or value <= 0.0 for value in values)
            for values in (voxel_sizes, stddevs)
        ):
            raise ValueError("Certificate voxel sizes and standard deviations must be finite positive.")
        if not fractions or any(
            not math.isfinite(value) or not 0.0 <= value < 1.0
            for value in fractions
        ):
            raise ValueError("Certificate mean_cell_fractions must lie in [0, 1).")
        if not math.isfinite(maximum_radius) or maximum_radius <= 0.0:
            raise ValueError("maximum_support_radius_sigma must be finite and positive.")
        if maximum_terms <= 0:
            raise ValueError("maximum_support_terms must be positive.")

        instance = object.__new__(cls)
        object.__setattr__(instance, "certificate_id", _as_string(payload["certificate_id"], "certificate_id"))
        object.__setattr__(instance, "absolute_voxel_mass_error_bound", error_bound)
        object.__setattr__(instance, "validated", True)
        object.__setattr__(instance, "reference_method", _as_string(payload["reference_method"], "reference_method"))
        object.__setattr__(instance, "reference_precision_digits", precision)
        object.__setattr__(instance, "parameter_domain", _as_string(payload["parameter_domain"], "parameter_domain"))
        object.__setattr__(instance, "artifact_sha256", hashlib.sha256(raw).hexdigest())
        object.__setattr__(instance, "supported_voxel_sizes_m", voxel_sizes)
        object.__setattr__(instance, "supported_stddevs_m", stddevs)
        object.__setattr__(instance, "supported_mean_cell_fractions", fractions)
        object.__setattr__(instance, "maximum_support_radius_sigma", maximum_radius)
        object.__setattr__(instance, "maximum_support_terms", maximum_terms)
        object.__setattr__(instance, "implementation_id", _as_string(payload["implementation_id"], "implementation_id"))
        object.__setattr__(
            instance,
            "risk_aggregation_validated",
            payload.get("risk_aggregation_validated") is True,
        )
        if instance.risk_aggregation_validated:
            aggregation_fields = (
                "maximum_prior_agents",
                "recurrence_rounding_error_per_agent",
                "candidate_sum_rounding_error_per_term",
            )
            if any(name not in payload for name in aggregation_fields):
                raise ValueError("End-to-end certificate lacks risk aggregation rounding bounds.")
            maximum_prior_agents = _as_int(payload["maximum_prior_agents"], "maximum_prior_agents")
            recurrence_error = _as_float(payload["recurrence_rounding_error_per_agent"], "recurrence_rounding_error_per_agent")
            sum_error = _as_float(payload["candidate_sum_rounding_error_per_term"], "candidate_sum_rounding_error_per_term")
            if maximum_prior_agents <= 0:
                raise ValueError("maximum_prior_agents must be a positive integer.")
            if any(
                not math.isfinite(value) or value <= 0.0
                for value in (recurrence_error, sum_error)
            ):
                raise ValueError("Risk aggregation rounding bounds must be finite and positive.")
            object.__setattr__(instance, "maximum_prior_agents", maximum_prior_agents)
            object.__setattr__(
                instance,
                "recurrence_rounding_error_per_agent",
                recurrence_error,
            )
            object.__setattr__(
                instance,
                "candidate_sum_rounding_error_per_term",
                sum_error,
            )
        else:
            object.__setattr__(instance, "maximum_prior_agents", None)
            object.__setattr__(instance, "recurrence_rounding_error_per_agent", 0.0)
            object.__setattr__(instance, "candidate_sum_rounding_error_per_term", 0.0)
        return instance

    def covers_distribution(
        self,
        stddev_m: Vector3,
        mean_m: Vector3,
        lattice: VoxelLattice,
        support_radius_sigma: float,
        support_terms: int,
        tolerance: float = 1.0e-9,
    ) -> bool:
        """Return True if distribution parameters fall strictly within the certified domain."""

        if not self.validated or self.implementation_id != NUMERICAL_IMPLEMENTATION_ID:
            return False
        if (
            self.supported_voxel_sizes_m is None
            or self.supported_stddevs_m is None
            or self.supported_mean_cell_fractions is None
            or self.maximum_support_radius_sigma is None
            or self.maximum_support_terms is None
        ):
            return False

        def listed(value: float, allowed: tuple[float, ...]) -> bool:
            return any(math.isclose(value, item, rel_tol=0.0, abs_tol=tolerance) for item in allowed)

        if not all(listed(value, self.supported_stddevs_m) for value in stddev_m):
            return False
        if not all(listed(value, self.supported_voxel_sizes_m) for value in lattice.voxel_size_m):
            return False
        fractions = tuple(
            scaled - math.floor(scaled)
            for scaled in (
                (mean - origin) / size
                for mean, origin, size in zip(
                    mean_m,
                    lattice.origin_m,
                    lattice.voxel_size_m,
                )
            )
        )
        if not all(
            listed(value, self.supported_mean_cell_fractions)
            or math.isclose(value, 1.0, rel_tol=0.0, abs_tol=tolerance)
            for value in fractions
        ):
            return False
        return (
            support_radius_sigma <= self.maximum_support_radius_sigma + tolerance
            and support_terms <= self.maximum_support_terms
        )

    provisional = for_testing
    from_validation_artifact = from_json

    supports_distribution = covers_distribution
