"""Regression tests guarding portability, atomicity, deadlines, caching, and verification."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import p3da.cli.main as reproduce
import p3da.analysis.risk_cbs_comparison as analyze_risk_cbs
import p3da.analysis.iterative_risk_allocation as analyze_ira
import p3da.runtime.cpu_affinity as aff
import p3da.benchmarks.baselines.risk_cbs as risk_cbs
from p3da.benchmarks.baselines.fixed_admission import FixedAdmissionRisk
from p3da.runtime.paths import PathResolver
from p3da.fleet import commit_plan_result
from p3da.geometry import SeparationConstraint
from p3da.grid import NavigationGrid
from p3da.kinematics import KinematicLimits
from p3da.mapf import ContinuousCBS
from p3da.mapf_core import MAPFConfig, MAPFTimeout
from p3da.mapf_prioritized import ContinuousWHCAStar, MAPFRequest, WHCAConfig
from p3da.models import VoxelLattice
from p3da.occupancy import SharedOccupancyField
from p3da.planner import AgentRequest, P3DAPlanner, PlannerConfig, PlanningContext
from p3da.probability import (
    DiagonalGaussianModel,
    NumericalErrorCertificate,
    SupportPolicy,
)
from p3da.reservations import NominalReservationTable
from p3da.timegrid import TemporalGrid
import p3da.verification.fingerprints as vcmp

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_e1_cert() -> NumericalErrorCertificate:
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "cert.json"
        path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "certificate_id": "regression-e1",
                    "implementation_id": "direct-erf-erfc-v1",
                    "error_bound_kind": "finite_discrete_domain_forward_bound",
                    "reference_method": "exact rational enclosure; mpmath 100 digits",
                    "reference_precision_digits": 100,
                    "parameter_domain": "cubic test lattice",
                    "comparison_count": 32,
                    "max_abs_voxel_mass_error": 1.0e-15,
                    "risk_aggregation_validated": True,
                    "maximum_prior_agents": 120,
                    "recurrence_rounding_error_per_agent": 32.0 * math.ulp(1.0),
                    "candidate_sum_rounding_error_per_term": 8.0 * math.ulp(1.0),
                    "domain": {
                        "voxel_sizes_m": [20.0],
                        "stddevs_m": [3.0],
                        "mean_cell_fractions": [0.0, 0.5],
                        "maximum_support_radius_sigma": 8.0,
                        "maximum_support_terms": 50000,
                    },
                }
            ),
            encoding="utf-8",
        )
        return NumericalErrorCertificate.from_validation_artifact(path)


class ReproducibilityRegressionTests(unittest.TestCase):
    """Six targeted regressions preventing silent drift across platforms and refactors."""

    def test_single_class_cpu_discovery_and_reproduce_cpu_binding(self) -> None:
        with (
            patch("p3da.runtime.cpu_affinity.os.name", "posix"),
            patch("os.sched_getaffinity", create=True, return_value={0, 2, 4}),
            patch("p3da.runtime.cpu_affinity.psutil.Process"),
        ):
            cpus = aff.discover_compute_cpus(allow_single_class=True)
        self.assertEqual(cpus, (0, 2, 4))

        self.assertEqual(reproduce._parse_cpu_list("3,1,2"), (1, 2, 3))
        with self.assertRaises(ValueError):
            reproduce._parse_cpu_list(" , ")

        applied: list[tuple[int, ...]] = []
        with patch("p3da.cli.main.affinity.pin_current_process", side_effect=lambda c: applied.append(tuple(c))):
            bound = reproduce.bind_cpus("2,0")
        self.assertEqual(bound, (0, 2))
        self.assertEqual(applied, [(0, 2)])

    def test_whca_post_loop_checks_exact_goal_lock_and_rejects_off_goal_finish(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        grid = NavigationGrid((4, 1, 1), lattice)
        limits = KinematicLimits(10.0, 10.0, 10.0)
        separation = SeparationConstraint(minimum_distance_m=15.0)
        whca_cfg = WHCAConfig(window_steps=2, commit_steps=1)

        # Two steps to reach (2, 0, 0) within horizon_step=2: final commit hits goal-lock.
        reachable_cfg = MAPFConfig(grid, limits, 2.0, 2, separation, maximum_wall_time_s=5.0)
        solved = ContinuousWHCAStar(reachable_cfg, whca_cfg).solve(
            (MAPFRequest("u0", (0, 0, 0), (2, 0, 0)),)
        )
        self.assertTrue(solved.success)
        self.assertEqual(solved.paths["u0"].voxels[-1], (2, 0, 0))

        # Distance 3 cannot complete within horizon_step=2: must report infeasible horizon_exhausted.
        short_cfg = MAPFConfig(grid, limits, 2.0, 2, separation, maximum_wall_time_s=5.0)
        failed = ContinuousWHCAStar(short_cfg, whca_cfg).solve(
            (MAPFRequest("u0", (0, 0, 0), (3, 0, 0)),)
        )
        self.assertFalse(failed.success)
        self.assertEqual(failed.failure_reason, "horizon_exhausted")

    def test_cbs_and_risk_cbs_static_heuristic_honor_expired_deadline(self) -> None:
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        grid = NavigationGrid((3, 3, 1), lattice)
        limits = KinematicLimits(10.0, 10.0, 10.0)
        sep = SeparationConstraint(15.0)

        cbs = ContinuousCBS(grid, limits, 2.0, 6, sep, maximum_wall_time_s=5.0)
        with patch("p3da.mapf.time.perf_counter", return_value=10.0):
            with self.assertRaises(TimeoutError):
                cbs._build_static_heuristic((2, 2, 0), deadline_monotonic_s=5.0)

        cfg = MAPFConfig(grid, limits, 2.0, 6, sep, maximum_wall_time_s=5.0)
        criterion = FixedAdmissionRisk(
            requests=(MAPFRequest("u0", (0, 0, 0), (2, 2, 0)),),
            config=cfg,
            models={"u0": DiagonalGaussianModel((3.0, 3.0, 3.0), _make_e1_cert())},
            delta_fleet=0.05,
            maximum_certificate_error_fraction=0.01,
        )
        rcbs = risk_cbs.RiskAwareCBS(cfg, criterion)
        with patch("p3da.benchmarks.baselines.risk_cbs.time.perf_counter", return_value=10.0):
            with self.assertRaises(MAPFTimeout):
                rcbs._build_static_heuristic((2, 2, 0), deadline_monotonic_s=5.0)

    def test_commit_plan_result_is_atomic_if_occupancy_injection_fails(self) -> None:
        cert = _make_e1_cert()
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        limits = KinematicLimits(10.0, 10.0, 10.0)
        temporal = TemporalGrid(2.0, 2)
        policy = SupportPolicy(1.0e-8, 50000)
        planner = P3DAPlanner(PlannerConfig(horizon_step=4))
        context = PlanningContext(
            navigation_grid=NavigationGrid((3, 3, 1), lattice),
            temporal_grid=temporal,
            occupancy_field=SharedOccupancyField(),
            reservations=NominalReservationTable(SeparationConstraint(15.0)),
            kinematic_limits=limits,
            support_policy=policy,
        )
        request = AgentRequest("u0", (0, 0, 0), (2, 0, 0), delta_i=0.01)
        result = planner.plan(request, DiagonalGaussianModel((3.0, 3.0, 3.0), cert), context)
        self.assertTrue(result.success)

        initial_revision = context.revision
        with (
            patch.object(SharedOccupancyField, "inject_agent", side_effect=RuntimeError("synthetic injection failure")),
            self.assertRaisesRegex(RuntimeError, "synthetic injection failure"),
        ):
            commit_plan_result(request, result, planner, context)

        self.assertEqual(context.revision, initial_revision)
        self.assertEqual(context.reservations.reserved_agent_ids(), frozenset())
        self.assertEqual(context.occupancy_field.injected_agent_ids(), frozenset())

    def test_relative_reference_resolution_and_planner_cache_key_isolation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            batch_cbs = root / "cbs"
            batch_ira = root / "ira"
            base_dir = root / "base"
            batch_cbs.mkdir()
            batch_ira.mkdir()
            base_dir.mkdir()
            self.assertEqual(
                analyze_risk_cbs._resolve_reference(batch_cbs, "../base").resolve(),
                base_dir.resolve(),
            )
            self.assertEqual(
                analyze_ira._resolve_reference(batch_ira, "../base").resolve(),
                base_dir.resolve(),
            )

        # Ensure P3DAPlanner isolates static graphs when reused across grids with different obstacles.
        cert = _make_e1_cert()
        lattice = VoxelLattice(voxel_size_m=(20.0, 20.0, 20.0))
        limits = KinematicLimits(10.0, 10.0, 10.0)
        temporal = TemporalGrid(2.0, 2)
        policy = SupportPolicy(1.0e-8, 50000)
        model = DiagonalGaussianModel((3.0, 3.0, 3.0), cert)
        shared_planner = P3DAPlanner(PlannerConfig(horizon_step=6))

        open_ctx = PlanningContext(
            navigation_grid=NavigationGrid((3, 3, 1), lattice),
            temporal_grid=temporal,
            occupancy_field=SharedOccupancyField(),
            reservations=NominalReservationTable(SeparationConstraint(15.0)),
            kinematic_limits=limits,
            support_policy=policy,
        )
        blocked_middle = NavigationGrid((3, 3, 1), lattice, obstacles=frozenset({(1, 0, 0)}))
        blocked_ctx = PlanningContext(
            navigation_grid=blocked_middle,
            temporal_grid=temporal,
            occupancy_field=SharedOccupancyField(),
            reservations=NominalReservationTable(SeparationConstraint(15.0)),
            kinematic_limits=limits,
            support_policy=policy,
        )
        req = AgentRequest("u0", (0, 0, 0), (2, 0, 0), delta_i=0.01)
        open_res = shared_planner.plan(req, model, open_ctx)
        blocked_res = shared_planner.plan(req, model, blocked_ctx)
        self.assertTrue(open_res.success)
        self.assertTrue(blocked_res.success)
        assert open_res.trajectory is not None and blocked_res.trajectory is not None
        open_cells = {lattice.index_of(wp.position_m) for wp in open_res.trajectory.waypoints}
        blocked_cells = {lattice.index_of(wp.position_m) for wp in blocked_res.trajectory.waypoints}
        self.assertIn((1, 0, 0), open_cells)
        self.assertNotIn((1, 0, 0), blocked_cells)

    def test_verification_compare_classifies_match_boundary_drift_and_mismatch(self) -> None:
        csv_path = PathResolver(_REPO_ROOT).fingerprints_path()
        with csv_path.open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 9510)
        sample_row = next(r for r in rows if r["batch"] == "base" and int(r["complete"]) == 1)

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run"
            task_dir = run_dir / "base" / "tasks"
            task_dir.mkdir(parents=True, exist_ok=True)
            task_id = sample_row["task"]
            (run_dir / "selection.json").write_text(
                json.dumps({"study_sha256": hashlib.sha256((_REPO_ROOT / "integrity.json").read_bytes()).hexdigest(), "task_ids": {"base": [task_id]}}),
                encoding="utf-8",
            )

            # Build synthetic completed record matching values() contract and mock vcmp.values cleanly.
            record = {
                "execution_status": "completed",
                "task": {"task_id": task_id, "case": {"timeout_s": float(sample_row["timeout_s"])}},
                "result": {"seed": int(sample_row["seed"])},
            }
            (task_dir / f"{task_id}.json").write_text(json.dumps(record), encoding="utf-8")

            # 1) Exact non-timing match -> same_except_timing, rc=0.
            exact_values = dict(sample_row)
            exact_values["solver_s"] = str(float(sample_row["solver_s"]) + 0.05)
            with patch("p3da.verification.fingerprints.fingerprint_record", return_value=exact_values):
                self.assertEqual(vcmp.main([str(run_dir)]), 0)
            with (run_dir / "comparison.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["verdict"], "same_except_timing")

            # 2) Deadline boundary timeout flip -> rc=0 default, rc=1 with --strict-wall-timeout.
            boundary_values = dict(sample_row)
            budget = float(sample_row["timeout_s"])
            boundary_values["timeout"] = str(1 - int(sample_row["timeout"]))
            boundary_values["status"] = "timeout" if boundary_values["timeout"] == "1" else "complete"
            boundary_values["solver_s"] = str(budget)
            with patch("p3da.verification.fingerprints.fingerprint_record", return_value=boundary_values):
                self.assertEqual(vcmp.main([str(run_dir)]), 0)
                with (run_dir / "comparison.csv").open(encoding="utf-8", newline="") as handle:
                    self.assertEqual(list(csv.DictReader(handle))[0]["verdict"], "deadline_boundary_drift")
                self.assertEqual(vcmp.main([str(run_dir), "--strict-wall-timeout"]), 1)

            # 3) Substantive divergence -> different, rc=1.
            mismatch_values = dict(sample_row)
            mismatch_values["path_hash"] = "0" * 64
            with patch("p3da.verification.fingerprints.fingerprint_record", return_value=mismatch_values):
                self.assertEqual(vcmp.main([str(run_dir)]), 1)
            with (run_dir / "comparison.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual(list(csv.DictReader(handle))[0]["verdict"], "different")


if __name__ == "__main__":
    unittest.main()
