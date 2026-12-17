from p3da.core.geometry import (
    closest_approach as minimum_synchronous_separation,
    closest_approach_distance as _minimum_synchronous_distance_unchecked,
)
from p3da.core.kinematics import (
    enumerate_motion_primitives as enumerate_grid_actions,
    evaluate_transition as check_action_kinematics,
    transition_velocity as action_velocity,
)
from p3da.core.types import Vector3, VoxelIndex
from p3da.mapf.conflicts import find_first_conflict as first_continuous_conflict
from p3da.mapf.deadline import Deadline, DeadlineExceeded as MAPFTimeout
from p3da.mapf.heuristics import StaticDistanceHeuristic as StaticAbstractHeuristicCache
from p3da.mapf.low_level.safe_intervals import SafeInterval, SafeIntervalTable
from p3da.mapf.low_level.sipp import (
    KinodynamicSIPP,
    SIPPResult as _SIPPResult,
    _SIPPParent,
    _SIPPState,
)
from p3da.mapf.low_level.space_time_astar import SpaceTimeAStar as ContinuousSpaceTimeAStar
from p3da.mapf.solvers._base import _MutableSolverMetrics
from p3da.mapf.solvers.pbs import PBS as ContinuousPBS, PriorityGraph as PriorityDAG, _PBSNode
from p3da.mapf.solvers.prioritized_sipp import PrioritizedSIPP as PrioritizedKinodynamicSIPP
from p3da.mapf.solvers.whca_star import (
    WHCAStar as ContinuousWHCAStar,
    WHCAStarConfig as WHCAConfig,
    _WindowAgentState,
    _WindowSearchResult,
)
from p3da.mapf.types import (
    KinematicState as _WindowSearchState,
    LowLevelQuery,
    MAPFConfig,
    MAPFMetrics,
    MAPFPath,
    MAPFRequest,
    MAPFResult,
    MAPFStatus,
)
from p3da.mapf.validation import summarize_paths, verify_joint_solution as validate_joint_solution


__all__ = [
    "ContinuousPBS",
    "ContinuousSpaceTimeAStar",
    "ContinuousWHCAStar",
    "Deadline",
    "KinodynamicSIPP",
    "LowLevelQuery",
    "MAPFConfig",
    "MAPFMetrics",
    "MAPFPath",
    "MAPFRequest",
    "MAPFResult",
    "MAPFStatus",
    "MAPFTimeout",
    "PrioritizedKinodynamicSIPP",
    "PriorityDAG",
    "SafeInterval",
    "SafeIntervalTable",
    "StaticAbstractHeuristicCache",
    "Vector3",
    "VoxelIndex",
    "WHCAConfig",
    "action_velocity",
    "check_action_kinematics",
    "enumerate_grid_actions",
    "first_continuous_conflict",
    "minimum_synchronous_separation",
    "summarize_paths",
    "validate_joint_solution",
]
