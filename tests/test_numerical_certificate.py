"""Tests for machine-verified numerical certificates and parameter-domain enforcement."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

from p3da.runtime.paths import PathResolver
from p3da.models import VoxelLattice
from p3da.occupancy import SharedOccupancyField
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    SupportPolicy,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BUNDLED_CERT = PathResolver(_REPO_ROOT).certificate_path()


def _write_certificate_json(
    directory: Path,
    name: str,
    *,
    risk_aggregation_validated: bool,
    maximum_prior_agents: int | None = None,
) -> Path:
    payload: dict[str, object] = {
        "schema_version": 1,
        "certificate_id": f"test-cert-{name}",
        "implementation_id": "direct-erf-erfc-v1",
        "error_bound_kind": "finite_discrete_domain_forward_bound",
        "reference_method": "exact rational enclosure; mpmath 100 digits",
        "reference_precision_digits": 100,
        "parameter_domain": "Zero-origin cubic voxels; test grid",
        "comparison_count": 64,
        "max_abs_voxel_mass_error": 1.0e-15,
        "risk_aggregation_validated": risk_aggregation_validated,
        "domain": {
            "voxel_sizes_m": [20.0],
            "stddevs_m": [3.0, 5.0],
            "mean_cell_fractions": [0.0, 0.5],
            "maximum_support_radius_sigma": 8.0,
            "maximum_support_terms": 20000,
        },
    }
    if risk_aggregation_validated:
        payload["maximum_prior_agents"] = maximum_prior_agents if maximum_prior_agents is not None else 120
        payload["recurrence_rounding_error_per_agent"] = 32.0 * math.ulp(1.0)
        payload["candidate_sum_rounding_error_per_term"] = 8.0 * math.ulp(1.0)
    path = directory / f"{name}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class NumericalCertificateTests(unittest.TestCase):
    """Tests covering provisional, bundled, E0, and E1 numerical certificates."""

    def test_provisional_certificate_validation_and_rejection(self) -> None:
        cert = NumericalErrorCertificate.provisional(1.0e-15, "unit test only")
        self.assertFalse(cert.validated)
        self.assertFalse(cert.risk_aggregation_validated)
        self.assertEqual(cert.certificate_id, "provisional")

        with self.assertRaises(ValueError):
            NumericalErrorCertificate.provisional(0.0, "non-positive")
        with self.assertRaises(ValueError):
            NumericalErrorCertificate.provisional(1.0e-15, "   ")

    def test_bundled_certificate_enforces_domain_boundaries(self) -> None:
        cert = NumericalErrorCertificate.from_validation_artifact(_BUNDLED_CERT)
        self.assertTrue(cert.validated)
        self.assertTrue(cert.risk_aggregation_validated)
        self.assertEqual(cert.maximum_prior_agents, 120)
        self.assertEqual(cert.implementation_id, "direct-erf-erfc-v1")
        self.assertIsNotNone(cert.artifact_sha256)

        lattice_20 = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        lattice_30 = VoxelLattice(voxel_size_m=(30.0, 30.0, 30.0))
        self.assertTrue(
            cert.supports_distribution((3.0, 3.0, 3.0), (10.0, 0.0, 10.0), lattice_20, 6.0, 1000)
        )
        # Out-of-domain stddev (7.0 m), voxel size (30.0 m), and mean phase (0.25) must return False.
        self.assertFalse(
            cert.supports_distribution((7.0, 7.0, 7.0), (0.0, 0.0, 0.0), lattice_20, 6.0, 1000)
        )
        self.assertFalse(
            cert.supports_distribution((3.0, 3.0, 3.0), (0.0, 0.0, 0.0), lattice_30, 6.0, 1000)
        )
        self.assertFalse(
            cert.supports_distribution((3.0, 3.0, 3.0), (5.0, 0.0, 0.0), lattice_20, 6.0, 1000)
        )

    def test_e0_vs_e1_certificates_gate_end_to_end_risk_validation(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        policy = SupportPolicy(max_tail_mass=1.0e-8, max_voxels=20000)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            e0 = NumericalErrorCertificate.from_validation_artifact(
                _write_certificate_json(tmp_dir, "e0", risk_aggregation_validated=False)
            )
            e1 = NumericalErrorCertificate.from_validation_artifact(
                _write_certificate_json(
                    tmp_dir,
                    "e1",
                    risk_aggregation_validated=True,
                    maximum_prior_agents=2,
                )
            )

        self.assertTrue(e0.validated)
        self.assertFalse(e0.risk_aggregation_validated)
        self.assertTrue(e1.validated)
        self.assertTrue(e1.risk_aggregation_validated)
        self.assertEqual(e1.maximum_prior_agents, 2)

        dist_e0 = DiagonalGaussianModel((5.0, 5.0, 5.0), e0).distribution((10.0, 10.0, 10.0), lattice, policy)
        dist_e1 = DiagonalGaussianModel((5.0, 5.0, 5.0), e1).distribution((10.0, 10.0, 10.0), lattice, policy)
        self.assertTrue(dist_e0.numerical_error_validated)
        self.assertFalse(dist_e0.risk_aggregation_validated)
        self.assertTrue(dist_e1.risk_aggregation_validated)

        field = SharedOccupancyField()
        field.inject_agent("prior_0", {0: dist_e1})
        self.assertFalse(field.evaluate_candidate(0, dist_e0).numerical_error_validated)
        self.assertTrue(field.evaluate_candidate(0, dist_e1).numerical_error_validated)

        # Exceeding maximum_prior_agents=2 drops risk validation back to False.
        field.inject_agent("prior_1", {0: dist_e1})
        field.inject_agent("prior_2", {0: dist_e1})
        self.assertFalse(field.evaluate_candidate(0, dist_e1).numerical_error_validated)


if __name__ == "__main__":
    unittest.main()
