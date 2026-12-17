__version__ = "1.1.0"

from p3da._compat import CBSMetrics, CBSResult, voxel_probability
from p3da.core.geometry import (
    ClosestApproach,
    ClosestApproach as SynchronousSeparation,
    SeparationConstraint,
    VoxelShellConstraint,
    closest_approach,
    closest_approach as minimum_synchronous_separation,
)
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import (
    KinematicLimits,
    MotionPrimitive,
    MotionPrimitive as GridAction,
    TransitionCheck,
    TransitionCheck as KinematicCheck,
    enumerate_motion_primitives,
    enumerate_motion_primitives as enumerate_grid_actions,
    evaluate_transition,
    evaluate_transition as check_action_kinematics,
)
from p3da.core.lattice import VoxelBounds, VoxelLattice
from p3da.core.time_grid import EdgeCheckpoint, TemporalGrid
from p3da.core.trajectory import CheckpointSample, MotionSegment, TimedWaypoint, Trajectory
from p3da.core.types import Vector3, VoxelIndex
from p3da.io.grid_map import (
    GridMapMetadata,
    GridMapMetadata as GridEnvironmentMetadata,
    extract_layer,
    extract_layer as horizontal_slice,
    extract_layer_band,
    extract_layer_band as vertical_band,
    load_grid_map,
    load_grid_map as load_grid_environment,
)
from p3da.mapf.solvers.cbs import CBS, CBS as ContinuousCBS
from p3da.mapf.solvers.ecbs import ECBS, ECBS as ContinuousECBS
from p3da.mapf.solvers.pbs import PBS, PBS as ContinuousPBS
from p3da.mapf.solvers.prioritized_sipp import (
    PrioritizedSIPP,
    PrioritizedSIPP as PrioritizedKinodynamicSIPP,
)
from p3da.mapf.solvers.whca_star import (
    WHCAStar,
    WHCAStar as ContinuousWHCAStar,
    WHCAStarConfig,
    WHCAStarConfig as WHCAConfig,
)
from p3da.mapf.types import MAPFConfig, MAPFMetrics, MAPFPath, MAPFRequest, MAPFResult, MAPFStatus
from p3da.planning.fleet import (
    FleetFailurePolicy,
    FleetPlanningResult,
    FleetPlanningResult as FleetPlanResult,
    commit_plan,
    commit_plan as commit_plan_result,
    plan_fleet,
)
from p3da.planning.planner import (
    ObjectiveWeights,
    ObjectiveWeights as PlannerWeights,
    P3DAPlanner,
    PlannerConfig,
    PlanningContext,
    PlanningFailure,
    PlanningFailure as FailureReason,
    PlanningRequest,
    PlanningRequest as AgentRequest,
    PlanningResult,
    PlanningResult as PlanResult,
    SearchMetrics,
)
from p3da.risk.audit import (
    FleetRiskAudit,
    PairRiskBound,
    PairRiskBound as PairwiseRiskEntry,
    PairwiseRiskAudit,
    PairwiseRiskAudit as PairwiseFleetRiskAudit,
    PathRiskAudit,
    audit_fleet_risk,
    audit_pairwise_risk,
    audit_pairwise_risk as audit_pairwise_fleet_risk,
    audit_path_risk,
)
from p3da.risk.budget import FleetRiskBudget, PathRiskBudget, PathRiskBudget as RiskBudget
from p3da.risk.certificate import NumericalErrorCertificate
from p3da.risk.co_occupancy import (
    CoOccupancyMoments,
    accumulate_moments,
    accumulate_moments as occupancy_moments,
    co_occupancy_probability,
)
from p3da.risk.gaussian import (
    DiagonalGaussianModel,
    TruncationPolicy,
    TruncationPolicy as SupportPolicy,
    VoxelOccupancyDistribution,
    VoxelOccupancyDistribution as OccupancyDistribution,
    gaussian_voxel_mass,
    normal_interval_probability,
    standard_normal_cdf,
)
from p3da.risk.occupancy_field import (
    CheckpointRiskBound,
    CheckpointRiskBound as RiskEstimate,
    OccupancyField,
    OccupancyField as SharedOccupancyField,
)


__all__ = [
    "CBS",
    "CheckpointRiskBound",
    "CheckpointSample",
    "ClosestApproach",
    "CoOccupancyMoments",
    "DiagonalGaussianModel",
    "ECBS",
    "EdgeCheckpoint",
    "FleetFailurePolicy",
    "FleetPlanningResult",
    "FleetRiskAudit",
    "FleetRiskBudget",
    "GridMapMetadata",
    "KinematicLimits",
    "MAPFConfig",
    "MAPFMetrics",
    "MAPFPath",
    "MAPFRequest",
    "MAPFResult",
    "MAPFStatus",
    "MotionPrimitive",
    "MotionSegment",
    "NavigationGrid",
    "NumericalErrorCertificate",
    "ObjectiveWeights",
    "OccupancyField",
    "P3DAPlanner",
    "PBS",
    "PairRiskBound",
    "PairwiseRiskAudit",
    "PathRiskAudit",
    "PathRiskBudget",
    "PlannerConfig",
    "PlanningContext",
    "PlanningFailure",
    "PlanningRequest",
    "PlanningResult",
    "PrioritizedSIPP",
    "SearchMetrics",
    "SeparationConstraint",
    "TemporalGrid",
    "TimedWaypoint",
    "Trajectory",
    "TransitionCheck",
    "TruncationPolicy",
    "Vector3",
    "VoxelBounds",
    "VoxelIndex",
    "VoxelLattice",
    "VoxelOccupancyDistribution",
    "VoxelShellConstraint",
    "WHCAStar",
    "WHCAStarConfig",
    "accumulate_moments",
    "audit_fleet_risk",
    "audit_pairwise_risk",
    "audit_path_risk",
    "closest_approach",
    "co_occupancy_probability",
    "commit_plan",
    "enumerate_motion_primitives",
    "evaluate_transition",
    "extract_layer",
    "extract_layer_band",
    "gaussian_voxel_mass",
    "load_grid_map",
    "normal_interval_probability",
    "plan_fleet",
    "standard_normal_cdf",
]
