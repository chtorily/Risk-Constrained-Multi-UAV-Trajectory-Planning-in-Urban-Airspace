import time

from p3da.core.geometry import (
    SeparationConstraint,
    closest_approach as minimum_synchronous_separation,
)
from p3da.core.grid import NavigationGrid
from p3da.core.kinematics import (
    KinematicLimits,
    enumerate_motion_primitives as enumerate_grid_actions,
    evaluate_transition as check_action_kinematics,
    transition_velocity as action_velocity,
)
from p3da.core.types import Vector3, VoxelIndex
from p3da.mapf.conflicts import count_conflicts, find_first_conflict, iter_conflicts
from p3da.mapf.deadline import Deadline, DeadlineExceeded
from p3da.mapf.heuristics import StaticDistanceHeuristic
from p3da.mapf.low_level.focal_astar import FocalSpaceTimeAStar
from p3da.mapf.low_level.safe_intervals import SafeInterval, SafeIntervalTable
from p3da.mapf.low_level.sipp import KinodynamicSIPP, SIPPResult
from p3da.mapf.low_level.space_time_astar import SpaceTimeAStar
from p3da.mapf.solvers.cbs import (
    CBS,
    CBS as ContinuousCBS,
    _CBSNode,
    _DeadlineCheck,
    _LowLevelPlanResult,
    _MAX_PATH_COST,
)
from p3da.mapf.solvers.ecbs import ECBS
from p3da.mapf.solvers.pbs import PBS, PriorityGraph
from p3da.mapf.solvers.prioritized_sipp import PrioritizedSIPP
from p3da.mapf.solvers.whca_star import WHCAStar, WHCAStarConfig
from p3da.mapf.types import (
    CBSMetrics,
    CBSResult,
    EdgeConstraint,
    KinematicState,
    KinematicState as _LowLevelState,
    LowLevelQuery,
    LowLevelResult,
    MAPFConfig,
    MAPFMetrics,
    MAPFPath,
    MAPFRequest,
    MAPFResult,
    MAPFSolver,
    MAPFStatus,
    PairConflict,
    PairConflict as _Conflict,
    PathSummary,
)
from p3da.mapf.validation import InvalidSolutionError, summarize_paths, verify_joint_solution


__all__ = [
    "CBS",
    "CBSMetrics",
    "CBSResult",
    "ContinuousCBS",
    "Deadline",
    "DeadlineExceeded",
    "ECBS",
    "EdgeConstraint",
    "FocalSpaceTimeAStar",
    "InvalidSolutionError",
    "KinematicLimits",
    "KinematicState",
    "KinodynamicSIPP",
    "LowLevelQuery",
    "LowLevelResult",
    "MAPFConfig",
    "MAPFMetrics",
    "MAPFPath",
    "MAPFRequest",
    "MAPFResult",
    "MAPFSolver",
    "MAPFStatus",
    "NavigationGrid",
    "PBS",
    "PairConflict",
    "PathSummary",
    "PrioritizedSIPP",
    "PriorityGraph",
    "SIPPResult",
    "SafeInterval",
    "SafeIntervalTable",
    "SeparationConstraint",
    "SpaceTimeAStar",
    "StaticDistanceHeuristic",
    "Vector3",
    "VoxelIndex",
    "WHCAStar",
    "WHCAStarConfig",
    "action_velocity",
    "check_action_kinematics",
    "count_conflicts",
    "enumerate_grid_actions",
    "find_first_conflict",
    "iter_conflicts",
    "minimum_synchronous_separation",
    "summarize_paths",
    "verify_joint_solution",
]
