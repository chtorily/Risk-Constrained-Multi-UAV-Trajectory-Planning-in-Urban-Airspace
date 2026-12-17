from __future__ import annotations
from typing import Mapping
from typing import Sequence
from p3da.mapf import MAPFRequest
from p3da.mapf_core import MAPFConfig
from p3da.probability import DiagonalGaussianModel
import p3da.benchmarks.solver_dispatch as matrix
from p3da.benchmarks.baselines.cooperative_repair import run_cooperative_repair
from p3da.benchmarks.baselines.fixed_admission import FixedAdmissionRisk
from p3da.benchmarks.baselines.risk_pbs import RiskAwarePBS

def run_baseline(
    method: str,
    requests: Sequence[MAPFRequest],
    config: MAPFConfig,
    model: DiagonalGaussianModel,
    delta_fleet: float,
    repair_attempts: int,
    *,
    models_by_agent: Mapping[str, DiagonalGaussianModel] | None = None,
    allocation_mode: str = "uniform",
    maximum_certificate_error_fraction: float = 0.01,
) -> matrix.SolverOutcome:
    """Dispatch cooperative_astar_repair, risk_aware_pbs, or risk_aware_cbs."""
    if method == "cooperative_astar_repair":
        return run_cooperative_repair(requests, config, repair_attempts)
    if method not in ("risk_aware_pbs", "risk_aware_cbs"):
        raise ValueError(f"Unknown baseline method: {method}")
    if allocation_mode != "uniform":
        raise ValueError("Risk-aware baselines require allocation_mode='uniform'")
    if method == "risk_aware_cbs" and delta_fleet <= 0.0:
        raise ValueError("risk_aware_cbs requires a strictly positive fleet risk budget")
    models = (
        {r.agent_id: model for r in requests}
        if models_by_agent is None
        else dict(models_by_agent)
    )
    if set(models) != {r.agent_id for r in requests}:
        raise ValueError("models_by_agent must match every request agent_id")
    criterion = FixedAdmissionRisk(
        requests,
        config,
        models,
        delta_fleet,
        maximum_certificate_error_fraction,
    )
    if method == "risk_aware_cbs":
        from p3da.benchmarks.baselines.risk_cbs import RiskAwareCBS

        return RiskAwareCBS(config, criterion).solve_outcome(requests)
    return RiskAwarePBS(config, criterion).solve_outcome(requests)
