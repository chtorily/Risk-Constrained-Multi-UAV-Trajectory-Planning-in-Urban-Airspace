from __future__ import annotations


NUMERICAL_IMPLEMENTATION_ID = "direct-erf-erfc-v1"


METHOD_IDS = (
    "independent_astar",
    "cooperative_astar",
    "continuous_whca_star",
    "prioritized_kinodynamic_sipp",
    "continuous_cbs",
    "continuous_ecbs_w1.2",
    "continuous_pbs",
    "full_p3da",
    "risk_off_p3da",
    "fixed_buffer_p3da",
    "grid_shell_p3da",
    "cooperative_astar_repair",
    "risk_aware_pbs",
    "risk_aware_cbs",
)


SOLVED = "solved"
INFEASIBLE = "infeasible"
TIMEOUT = "timeout"
EXPANSION_LIMIT = "expansion_limit"
DEADLOCK = "deadlock"
INVALID_REQUEST = "invalid_request"
START_SEPARATION_INFEASIBLE = "start_separation_infeasible"
START_RISK_INFEASIBLE = "start_risk_infeasible"
OPEN_EXHAUSTED = "open_exhausted"
WALL_TIME_LIMIT = "wall_time_limit"
LOW_LEVEL_EXPANSION_LIMIT = "low_level_expansion_limit"
HIGH_LEVEL_EXPANSION_LIMIT = "high_level_expansion_limit"
INITIAL_LOW_LEVEL_INFEASIBLE = "initial_low_level_infeasible"
INVALID_TERMINAL = "invalid_terminal"
START_CONFLICT = "start_conflict"
ROOT_LOW_LEVEL_FAILED = "root_low_level_failed"
CONSTRAINT_TREE_EXHAUSTED = "constraint_tree_exhausted"
PRIORITY_TREE_EXHAUSTED = "priority_tree_exhausted"
BRANCH_LOW_LEVEL_EXPANSION_LIMIT = "branch_low_level_expansion_limit"
START_HAS_NO_SAFE_INTERVAL = "start_has_no_safe_interval"
SIPP_LOW_LEVEL_FAILED = "sipp_low_level_failed"
LOCKED_GOAL_CONFLICT = "locked_goal_conflict"
WINDOW_LOW_LEVEL_FAILED = "window_low_level_failed"
HORIZON_EXHAUSTED = "horizon_exhausted"
ACTUAL_CHECKS_EXCEED_B_I = "actual_checks_exceed_B_i"
LOCAL_RISK_LIMIT_EXCEEDED = "local_risk_limit_exceeded"
INCREMENTAL_UNION_BOUND_EXCEEDS_ALLOCATION = "incremental_union_bound_exceeds_allocation"
CERTIFICATE_ERROR_FRACTION_EXCEEDED = "certificate_error_fraction_exceeded"
NUMERICAL_ERROR_NOT_VALIDATED = "numerical_error_not_validated"
PATH_AUDIT_AGENT_MISSING_FROM_FLEET_BUDGET = "path_audit_agent_missing_from_fleet_budget"
PATH_ALLOCATION_MISMATCH = "path_allocation_mismatch"
PATH_RISK_AUDIT_FAILED = "path_risk_audit_failed"
FLEET_UNION_BOUND_EXCEEDS_DELTA_FLEET = "fleet_union_bound_exceeds_delta_fleet"
OUT_OF_CERTIFICATE_PATH_PRESENT = "out_of_certificate_path_present"


STATUS_VALUES = (
    SOLVED,
    INFEASIBLE,
    TIMEOUT,
    EXPANSION_LIMIT,
    DEADLOCK,
)


PLANNING_FAILURE_CODES = (
    INVALID_REQUEST,
    START_SEPARATION_INFEASIBLE,
    START_RISK_INFEASIBLE,
    EXPANSION_LIMIT,
    OPEN_EXHAUSTED,
    WALL_TIME_LIMIT,
)


MAPF_FAILURE_CODES = (
    OPEN_EXHAUSTED,
    WALL_TIME_LIMIT,
    LOW_LEVEL_EXPANSION_LIMIT,
    HIGH_LEVEL_EXPANSION_LIMIT,
    INITIAL_LOW_LEVEL_INFEASIBLE,
    INVALID_TERMINAL,
    START_CONFLICT,
    ROOT_LOW_LEVEL_FAILED,
    CONSTRAINT_TREE_EXHAUSTED,
    PRIORITY_TREE_EXHAUSTED,
    BRANCH_LOW_LEVEL_EXPANSION_LIMIT,
    START_HAS_NO_SAFE_INTERVAL,
    SIPP_LOW_LEVEL_FAILED,
    LOCKED_GOAL_CONFLICT,
    WINDOW_LOW_LEVEL_FAILED,
    HORIZON_EXHAUSTED,
)


PATH_AUDIT_FAILURE_CODES = (
    ACTUAL_CHECKS_EXCEED_B_I,
    LOCAL_RISK_LIMIT_EXCEEDED,
    INCREMENTAL_UNION_BOUND_EXCEEDS_ALLOCATION,
    CERTIFICATE_ERROR_FRACTION_EXCEEDED,
    NUMERICAL_ERROR_NOT_VALIDATED,
)


FLEET_AUDIT_FAILURE_CODES = (
    PATH_AUDIT_AGENT_MISSING_FROM_FLEET_BUDGET,
    PATH_ALLOCATION_MISMATCH,
    PATH_RISK_AUDIT_FAILED,
    FLEET_UNION_BOUND_EXCEEDS_DELTA_FLEET,
    OUT_OF_CERTIFICATE_PATH_PRESENT,
)


_NUMERICAL_IMPLEMENTATION_ID = NUMERICAL_IMPLEMENTATION_ID
