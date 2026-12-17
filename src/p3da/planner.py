import time

from p3da.core.geometry import lerp_position as interpolate_position
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import (
    KinematicLimits,
    enumerate_motion_primitives as enumerate_grid_actions,
    evaluate_transition as check_action_kinematics,
    transition_velocity as action_velocity,
)
from p3da.core.time_grid import TemporalGrid
from p3da.core.trajectory import MotionSegment, TimedWaypoint, Trajectory
from p3da.core.types import Vector3, VoxelIndex
from p3da.planning.planner import (
    ObjectiveWeights as PlannerWeights,
    P3DAPlanner,
    PlannerConfig,
    PlanningContext,
    PlanningFailure as FailureReason,
    PlanningRequest as AgentRequest,
    PlanningResult as PlanResult,
    SearchMetrics,
    _EMPTY_FIELD_RISK_ESTIMATE,
    _FinalCandidate,
    _MAX_GRAPH_CACHE_ENTRIES,
    _MAX_HEURISTIC_CACHE_ENTRIES,
    _MutableMetrics,
    _SearchState,
    _deadline_reached,
)
from p3da.planning.separation import SeparationReservationTable as NominalReservationTable
from p3da.risk.audit import PathRiskAudit, audit_path_risk
from p3da.risk.budget import PathRiskBudget as RiskBudget
from p3da.risk.gaussian import (
    DiagonalGaussianModel,
    TruncationPolicy as SupportPolicy,
    VoxelOccupancyDistribution as OccupancyDistribution,
)
from p3da.risk.occupancy_field import (
    CheckpointRiskBound as RiskEstimate,
    OccupancyField as SharedOccupancyField,
)


__all__ = [
    "AgentRequest",
    "DiagonalGaussianModel",
    "FailureReason",
    "KinematicLimits",
    "MotionSegment",
    "NavigationGrid",
    "NominalReservationTable",
    "OccupancyDistribution",
    "P3DAPlanner",
    "PathRiskAudit",
    "PlanResult",
    "PlannerConfig",
    "PlannerWeights",
    "PlanningContext",
    "RiskBudget",
    "RiskEstimate",
    "SearchMetrics",
    "SharedOccupancyField",
    "SupportPolicy",
    "TemporalGrid",
    "TimedWaypoint",
    "Trajectory",
    "Vector3",
    "VoxelIndex",
    "action_velocity",
    "audit_path_risk",
    "check_action_kinematics",
    "enumerate_grid_actions",
    "interpolate_position",
]
