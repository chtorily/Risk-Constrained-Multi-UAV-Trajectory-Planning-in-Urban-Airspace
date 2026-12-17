"""Tests for machine-readable audit reporting records and integrity manifests."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import p3da.reporting.manuscript_tables as repo_integrity
from p3da.models import VoxelLattice
from p3da.occupancy import RiskEstimate
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    OccupancyDistribution,
    SupportPolicy,
)
from p3da.reporting import (
    AgentRiskAuditRecord,
    FleetRiskAuditRecord,
    PairwiseFleetRiskAuditRecord,
    make_agent_risk_audit_record,
    make_fleet_risk_audit_record,
    make_pairwise_fleet_risk_audit_record,
)
from p3da.risk import (
    FleetRiskBudget,
    RiskBudget,
    audit_fleet_risk,
    audit_pairwise_fleet_risk,
    audit_path_risk,
)


class AgentRiskAuditRecordTests(unittest.TestCase):
    """Tests covering structured agent, fleet, pairwise, and file-integrity reporting."""

    def test_make_agent_fleet_and_pairwise_records_preserve_metrics(self) -> None:
        budget = RiskBudget(delta_i=0.01, max_checks=2, delta_fleet=0.02, fleet_weight=0.5)
        estimates = (
            RiskEstimate(
                model_risk=0.001,
                tail_overlap_upper_bound=1.0e-9,
                numerical_error_upper_bound=2.0e-12,
                conservative_upper_bound=0.001 + 1.0e-9 + 2.0e-12,
                numerical_error_validated=True,
            ),
            RiskEstimate(
                model_risk=0.002,
                tail_overlap_upper_bound=2.0e-9,
                numerical_error_upper_bound=3.0e-12,
                conservative_upper_bound=0.002 + 2.0e-9 + 3.0e-12,
                numerical_error_validated=True,
            ),
        )
        path_audit = audit_path_risk(estimates, budget)
        record = make_agent_risk_audit_record(
            "uav_1",
            path_audit,
            maximum_support_voxels=343,
            maximum_tail_overlap_upper_bound=2.0e-9,
            maximum_numerical_error_upper_bound=3.0e-12,
        )
        self.assertIsInstance(record, AgentRiskAuditRecord)
        self.assertTrue(record.accepted)
        self.assertEqual(record.predeclared_max_checks_B_i, 2)
        self.assertEqual(record.actual_checks, 2)
        self.assertEqual(record.maximum_support_voxels, 343)
        self.assertAlmostEqual(record.sum_model_risk, 0.003, places=15)

        first_budget = RiskBudget(delta_i=0.0, max_checks=2, delta_fleet=0.02, fleet_weight=0.0)
        first_audit = audit_path_risk(
            (RiskEstimate(0.0, 0.0, 0.0, 0.0, True),),
            first_budget,
        )
        fleet_budget = FleetRiskBudget(delta_fleet=0.02, weights={"uav_0": 0.0, "uav_1": 0.5})
        fleet_audit = audit_fleet_risk({"uav_0": first_audit, "uav_1": path_audit}, fleet_budget)
        fleet_record = make_fleet_risk_audit_record(fleet_audit)
        self.assertIsInstance(fleet_record, FleetRiskAuditRecord)
        self.assertTrue(fleet_record.accepted)
        self.assertAlmostEqual(fleet_record.allocated_weight_sum, 0.5, places=12)
        self.assertEqual(fleet_record.out_of_certificate_count, 0)

        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        model = DiagonalGaussianModel(
            stddev_m=(5.0, 5.0, 5.0),
            numerical_error_certificate=NumericalErrorCertificate.provisional(
                upper_bound=1.0e-15,
                rationale="unit test reporting helper",
            ),
        )
        policy = SupportPolicy(max_tail_mass=1.0e-8, max_voxels=10000)
        dist_a: dict[int, OccupancyDistribution] = {
            0: model.distribution((10.0, 10.0, 10.0), lattice, policy),
        }
        dist_b: dict[int, OccupancyDistribution] = {
            0: model.distribution((50.0, 10.0, 10.0), lattice, policy),
        }
        pairwise_audit = audit_pairwise_fleet_risk({"uav_0": dist_a, "uav_1": dist_b})
        pairwise_record = make_pairwise_fleet_risk_audit_record(pairwise_audit)
        self.assertIsInstance(pairwise_record, PairwiseFleetRiskAuditRecord)
        self.assertEqual(pairwise_record.pair_count, 1)
        self.assertFalse(pairwise_record.all_numerical_errors_validated)
        self.assertTrue(math.isfinite(pairwise_record.conservative_union_bound))

    def test_integrity_manifest_verifies_and_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample_file = root / "src" / "example.py"
            sample_file.parent.mkdir(parents=True, exist_ok=True)
            content = b"VALUE = 42\n"
            sample_file.write_bytes(content)
            digest = hashlib.sha256(content).hexdigest()
            manifest_bytes = json.dumps({"src/example.py": digest}).encode("utf-8")
            (root / "integrity.json").write_bytes(manifest_bytes)

            expected_manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
            self.assertEqual(repo_integrity.integrity(root), expected_manifest_digest)

            sample_file.write_bytes(b"VALUE = 99\n")
            with self.assertRaisesRegex(ValueError, "Input integrity check failed"):
                repo_integrity.integrity(root)


if __name__ == "__main__":
    unittest.main()
